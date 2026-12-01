"""Benchmark-Runner für Experiment 29: Real-Pixel Kamera-Frontend, C99 Live-DLL & ROS2-Bridge."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.camera_frontend import HexRetinaConfig, HexRetinaFrontend, render_real_pixel_camera_frame
from src.export import measure_c_object_size
from src.realtime_c99 import RealtimeProveNetEngine, export_realtime_servo_c99
from src.ros2_bridge import HexapodServoBridge, MockRos2Image, Ros2HexapodConfig
from src.topology import HexGrid2D
from src.vision_tasks import _AdamOptimizer
from src.visual_servo import VisualServoConfig, VisionServoCNN, _generate_episodes_initial_states, _interior_quadrant_pool


def _train_cnn_on_real_pixels(
    fe: HexRetinaFrontend,
    n_samples: int = 500,
    epochs: int = 120,
    seed: int = 19,
) -> VisionServoCNN:
    """Trainiert das Pixel->Motor CNN fair auf `clean_rgb` ID-Quadranten (0, 3) der 12x12 Saliency-Retina."""
    rng = np.random.default_rng(seed)
    h, w = fe.h, fe.w
    pool = _interior_quadrant_pool(h, w, (0, 3))
    model = VisionServoCNN(height=h, width=w, channels=8, rng=rng)

    imgs = np.zeros((n_samples, h, w), dtype=np.float32)
    r_state = np.zeros((n_samples, 3), dtype=np.float64)
    y_idx = np.zeros((n_samples, 3), dtype=np.int32)
    for i in range(n_samples):
        tr, tc = pool[int(rng.integers(0, len(pool)))]
        to = int(rng.integers(0, 4))
        rgb, _ = render_real_pixel_camera_frame(tr, tc, to, h, w, 120, 160, regime="clean_rgb", rng=rng)
        sal = fe.compute_saliency_map(rgb, mode="color_red", color_order="rgb")
        hv = fe.sample_hex_cells(sal)
        imgs[i] = hv / max(float(np.max(hv)), 1.0)
        rr = int(rng.integers(1, h - 1))
        rc = int(rng.integers(1, w - 1))
        ro = int(rng.integers(0, 4))
        r_state[i] = (rr / float(h - 1), rc / float(w - 1), ro / 3.0)
        y_idx[i, 0] = int(np.sign(tr - rr)) + 1
        y_idx[i, 1] = int(np.sign(tc - rc)) + 1
        y_idx[i, 2] = int(np.sign(to - ro)) + 1

    opt = _AdamOptimizer(model.params_list(), lr=5e-3, wd=1e-4)
    idx_b = np.arange(n_samples)
    for _ in range(epochs):
        out = model.forward(imgs, r_state)
        dy = np.zeros_like(out)
        for ax in range(3):
            logits = out[:, ax * 3 : (ax + 1) * 3]
            sh = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(sh)
            pr = ex / np.sum(ex, axis=1, keepdims=True)
            grad_ax = pr.copy()
            grad_ax[idx_b, y_idx[:, ax]] -= 1.0
            dy[:, ax * 3 : (ax + 1) * 3] = grad_ax / float(n_samples)
        opt.step(model.backward(dy))
    return model


def _eval_real_pixel_regime(
    regime: str,
    quadrants: tuple[int, ...],
    n_episodes: int,
    steps: int,
    fe_peak: HexRetinaFrontend,
    fe_raw: HexRetinaFrontend,
    eng: RealtimeProveNetEngine,
    cnn: VisionServoCNN,
    seed: int,
) -> dict[str, dict[str, float]]:
    cfg = VisualServoConfig(
        name=regime, height=12, width=12, quadrants=quadrants, n_noise=0,
        steps=steps, move_every=4, n_episodes=n_episodes, vision_ticks=67,
    )
    episodes = _generate_episodes_initial_states(cfg, seed=seed)

    def _run_provenet(fe: HexRetinaFrontend) -> dict[str, float]:
        caps = 0
        final_l1s: list[float] = []
        ori_hits: list[float] = []
        latent_hits: list[float] = []
        action_hits: list[float] = []

        for ep in episodes:
            rr, rc, ro = ep["robot_init"]
            exact_reached = False
            ep_l1s: list[float] = []
            ep_oris: list[float] = []
            rng_ep = np.random.default_rng(ep["noise_seeds"][0])
            for t in range(steps):
                tr, tc, to = ep["target_traj"][t]
                rgb, _ = render_real_pixel_camera_frame(tr, tc, to, 12, 12, 120, 160, regime=regime, rng=rng_ep)
                f_out = fe.process_frame(rgb, color_order="rgb")
                res = eng.step(f_out["sensor_words"], rr, rc, ro)
                lat_ok = bool(res["valid"] and res["target_r"] == tr and res["target_c"] == tc and res["target_ori"] == to)
                latent_hits.append(1.0 if lat_ok else 0.0)

                if res["valid"] and res["target_ori"] >= 0:
                    cr, cc, co = int(res["cmd_r"]), int(res["cmd_c"]), int(res["cmd_ori"])
                else:
                    cr, cc, co = 0, 0, 0

                oracle = (int(np.sign(tr - rr)), int(np.sign(tc - rc)), int(np.sign(to - ro)))
                action_hits.append(1.0 if (cr, cc, co) == oracle else 0.0)
                rr = int(np.clip(rr + cr, 1, 10))
                rc = int(np.clip(rc + cc, 1, 10))
                ro = int(np.clip(ro + co, 0, 3))
                l1 = abs(tr - rr) + abs(tc - rc)
                ori_ok = (ro == to)
                exact_reached |= (l1 == 0 and ori_ok)
                ep_l1s.append(float(l1))
                ep_oris.append(1.0 if ori_ok else 0.0)

            tail = max(1, min(6, steps // 3))
            m_l1 = float(np.mean(ep_l1s[-tail:]))
            m_ori = float(np.mean(ep_oris[-tail:]))
            final_l1s.append(m_l1)
            ori_hits.append(m_ori)
            if exact_reached and all(v <= 1.0 for v in ep_l1s[-tail:]) and all(v > 0.5 for v in ep_oris[-tail:]):
                caps += 1

        return {
            "capture_rate": float(caps / len(episodes)),
            "mean_final_l1": float(np.mean(final_l1s)),
            "ori_lock_acc": float(np.mean(ori_hits)),
            "latent_exact_acc": float(np.mean(latent_hits)),
            "action_acc": float(np.mean(action_hits)),
        }

    def _run_cnn() -> dict[str, float]:
        caps = 0
        final_l1s: list[float] = []
        ori_hits: list[float] = []
        action_hits: list[float] = []

        for ep in episodes:
            rr, rc, ro = ep["robot_init"]
            exact_reached = False
            ep_l1s: list[float] = []
            ep_oris: list[float] = []
            rng_ep = np.random.default_rng(ep["noise_seeds"][0])
            for t in range(steps):
                tr, tc, to = ep["target_traj"][t]
                rgb, _ = render_real_pixel_camera_frame(tr, tc, to, 12, 12, 120, 160, regime=regime, rng=rng_ep)
                sal = fe_peak.compute_saliency_map(rgb, mode="color_red", color_order="rgb")
                hv = fe_peak.sample_hex_cells(sal)
                norm_hv = (hv / max(float(np.max(hv)), 1.0))[None, :, :]
                rs = np.array([[rr / 11.0, rc / 11.0, ro / 3.0]], dtype=np.float64)
                logits = cnn.forward(norm_hv, rs)[0]
                cr = int(np.argmax(logits[0:3])) - 1
                cc = int(np.argmax(logits[3:6])) - 1
                co = int(np.argmax(logits[6:9])) - 1

                oracle = (int(np.sign(tr - rr)), int(np.sign(tc - rc)), int(np.sign(to - ro)))
                action_hits.append(1.0 if (cr, cc, co) == oracle else 0.0)
                rr = int(np.clip(rr + cr, 1, 10))
                rc = int(np.clip(rc + cc, 1, 10))
                ro = int(np.clip(ro + co, 0, 3))
                l1 = abs(tr - rr) + abs(tc - rc)
                ori_ok = (ro == to)
                exact_reached |= (l1 == 0 and ori_ok)
                ep_l1s.append(float(l1))
                ep_oris.append(1.0 if ori_ok else 0.0)

            tail = max(1, min(6, steps // 3))
            m_l1 = float(np.mean(ep_l1s[-tail:]))
            m_ori = float(np.mean(ep_oris[-tail:]))
            final_l1s.append(m_l1)
            ori_hits.append(m_ori)
            if exact_reached and all(v <= 1.0 for v in ep_l1s[-tail:]) and all(v > 0.5 for v in ep_oris[-tail:]):
                caps += 1

        return {
            "capture_rate": float(caps / len(episodes)),
            "mean_final_l1": float(np.mean(final_l1s)),
            "ori_lock_acc": float(np.mean(ori_hits)),
            "latent_exact_acc": 0.0,
            "action_acc": float(np.mean(action_hits)),
        }

    return {
        "provenet_peak": _run_provenet(fe_peak),
        "provenet_raw": _run_provenet(fe_raw),
        "vision_cnn": _run_cnn(),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 29: Real-Pixel Kamera-Frontend, C99 Live-DLL & ROS2-Bridge ===")

    export_c = ROOT / "exports" / "hexapod_visual_servo_rt.c"
    export_realtime_servo_c99(height=12, width=12, out_path=export_c)
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_c = Path(tmp_d) / "hexapod_visual_servo_rt.c"
        tmp_c.write_text(export_c.read_text(encoding="utf-8"), encoding="utf-8")
        obj_size = measure_c_object_size(tmp_c)

    fe_peak = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode="color_red", extraction="peak_skeleton"))
    fe_raw = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode="color_red", extraction="raw_threshold"))
    cnn = _train_cnn_on_real_pixels(fe_peak, n_samples=500, epochs=120, seed=19)

    with RealtimeProveNetEngine(height=12, width=12, prefer_c99=True) as eng:
        dll_report = eng.verify_bit_exact(n_samples=64, seed=123)
        print(
            f"[C99 DLL ] backend={dll_report['backend']} mismatches={dll_report['mismatches']}/64 | "
            f"C99={dll_report['mean_c_us']:.1f} us ({dll_report['fps_cap']:.0f} FPS) vs "
            f"NumPy={dll_report['mean_py_us']:.1f} us ({dll_report['speedup']:.1f}x) | "
            f"Flash={obj_size['flash_total_bytes']} B (.text={obj_size['text_bytes']} B)"
        )

        regimes = [
            ("clean_rgb", (0, 3), 501),
            ("gauss_noise_blur", (0, 3), 502),
            ("low_contrast_grad", (0, 3), 503),
            ("clutter_distractors", (0, 3), 504),
            ("ood_quad_dark_noise", (1, 2), 505),
        ]
        regime_results: dict[str, Any] = {}
        for r_name, quads, seed in regimes:
            res = _eval_real_pixel_regime(r_name, quads, 30, 24, fe_peak, fe_raw, eng, cnn, seed=seed)
            regime_results[r_name] = res
            p = res["provenet_peak"]
            rw = res["provenet_raw"]
            cn = res["vision_cnn"]
            print(
                f"[{r_name:20s}] Peak={p['capture_rate']*100:5.1f}% (lat={p['latent_exact_acc']*100:5.1f}%, L1={p['mean_final_l1']:.2f}) | "
                f"Raw={rw['capture_rate']*100:5.1f}% | CNN={cn['capture_rate']*100:5.1f}% (L1={cn['mean_final_l1']:.2f})"
            )

    # ROS2 Offline Loopback + Dead-Man Safety Verification
    with HexapodServoBridge(Ros2HexapodConfig(detector_mode="color_red", deadman_stop=True), prefer_c99=True) as bridge:
        rng_r = np.random.default_rng(999)
        valid_locks = 0
        for _ in range(20):
            tr, tc = int(rng_r.integers(2, 10)), int(rng_r.integers(2, 10))
            to = int(rng_r.integers(0, 4))
            rgb, _ = render_real_pixel_camera_frame(tr, tc, to, 12, 12, 120, 160, regime="clutter_distractors", rng=rng_r)
            out = bridge.process_image_msg(MockRos2Image(120, 160, "rgb8", rgb.tobytes()))
            if out["active_lock"] and out["engine"]["target_r"] == tr and out["engine"]["target_c"] == tc:
                valid_locks += 1
        deadman_stops = 0
        for _ in range(10):
            blank_noise = np.clip(rng_r.normal(25.0, 12.0, size=(120, 160, 3)), 0, 255).astype(np.uint8)
            out = bridge.process_image_msg(MockRos2Image(120, 160, "bgr8", blank_noise.tobytes()))
            tw = out["twist"]
            if (not out["active_lock"]) and tw.angular_y == 0.0 and tw.angular_z == 0.0:
                deadman_stops += 1

    ros2_rep = {
        "valid_object_locks": valid_locks,
        "valid_object_total": 20,
        "deadman_safe_stops": deadman_stops,
        "deadman_total": 10,
    }
    print(f"[ROS2 Br.] ValidLocks={valid_locks}/20 | DeadManStops={deadman_stops}/10")

    payload = {
        "experiment": 29,
        "title": "Real-Pixel Kamera-Frontend, C99 Live-DLL & ROS2-Bridge",
        "elapsed_sec": time.perf_counter() - t0,
        "c99_dll": dll_report,
        "c99_obj_size": obj_size,
        "cnn_params": int(cnn.num_params),
        "cnn_size_bytes": int(cnn.size_bytes),
        "regimes": regime_results,
        "ros2_loopback": ros2_rep,
    }
    out_json = ROOT / "experiments" / "brains" / "exp29_camera_servo.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
