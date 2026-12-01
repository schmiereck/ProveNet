"""Tests für Experiment 29: Real-Pixel Kamera-Frontend, C99 Live-DLL, ROS2-Bridge & Webcam-GUI."""

from __future__ import annotations

import numpy as np

from src.camera_frontend import HexRetinaConfig, HexRetinaFrontend, render_real_pixel_camera_frame
from src.realtime_c99 import RealtimeProveNetEngine
from src.ros2_bridge import HexapodServoBridge, MockRos2Image, Ros2HexapodConfig
from src.webcam_servo_gui import run_headless_smoke


def test_hex_retina_frontend_modes_and_sensor_word_encoding() -> None:
    fe = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode="color_red", extraction="peak_skeleton"))
    rgb, _ = render_real_pixel_camera_frame(5, 7, 2, 12, 12, 120, 160, regime="clean_rgb", rng=np.random.default_rng(7))
    res = fe.process_frame(rgb, color_order="rgb")
    assert res["sensor_words"].shape == (144,)
    assert res["hex_vals"].shape == (12, 12)
    assert res["active_mask"][5, 7]
    expected_word = (1 << 15) | (5 << 8) | (7 << 4) | 1
    assert int(res["sensor_words"][5 * 12 + 7]) == expected_word

    # Bewegungsmodus reagiert auf Verschiebung im Folgebild
    fe_mot = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode="motion"))
    f0 = np.full((120, 160, 3), 40, dtype=np.uint8)
    _ = fe_mot.process_frame(f0, color_order="rgb")
    r_mv = fe_mot.process_frame(rgb, color_order="rgb")
    assert r_mv["peak_val"] > 20.0
    assert np.any(r_mv["active_mask"])


def test_realtime_c99_dll_bit_exact_with_layerstack() -> None:
    for h, w in ((12, 12), (8, 8)):
        with RealtimeProveNetEngine(height=h, width=w, prefer_c99=True) as eng:
            assert eng.backend == "c99_dll"
            rep = eng.verify_bit_exact(n_samples=20, seed=42 + h)
            assert rep["mismatches"] == 0
            assert rep["mean_c_us"] > 0.0


def test_real_pixel_closed_loop_robustness_against_noise_and_blur() -> None:
    fe = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode="color_red", extraction="peak_skeleton"))
    with RealtimeProveNetEngine(height=12, width=12, prefer_c99=True) as eng:
        for regime in ("clean_rgb", "gauss_noise_blur"):
            captures = 0
            rng = np.random.default_rng(101 if regime == "clean_rgb" else 202)
            n_ep = 12
            for _ in range(n_ep):
                tr = int(rng.integers(2, 10))
                tc = int(rng.integers(2, 10))
                to = int(rng.integers(0, 4))
                rr, rc, ro = 2, 2, 0
                reached = False
                for st in range(20):
                    rgb, _ = render_real_pixel_camera_frame(tr, tc, to, 12, 12, 120, 160, regime=regime, rng=rng)
                    out = fe.process_frame(rgb, color_order="rgb")
                    res = eng.step(out["sensor_words"], rr, rc, ro)
                    if res["valid"] and res["target_ori"] >= 0:
                        rr = int(np.clip(rr + int(res["cmd_r"]), 1, 10))
                        rc = int(np.clip(rc + int(res["cmd_c"]), 1, 10))
                        ro = int(np.clip(ro + int(res["cmd_ori"]), 0, 3))
                    if rr == tr and rc == tc and ro == to:
                        reached = True
                        break
                if reached:
                    captures += 1
            assert captures / n_ep >= 0.95, f"{regime}: {captures}/{n_ep}"


def test_ros2_bridge_offline_loopback_and_deadman_safety() -> None:
    cfg = Ros2HexapodConfig(grid_height=12, grid_width=12, detector_mode="color_red", deadman_stop=True)
    with HexapodServoBridge(cfg, prefer_c99=True) as bridge:
        rgb, _ = render_real_pixel_camera_frame(9, 9, 2, 12, 12, 120, 160, regime="clean_rgb", rng=np.random.default_rng(5))
        msg_ok = MockRos2Image(height=120, width=160, encoding="rgb8", data=rgb.tobytes())
        out_ok = bridge.process_image_msg(msg_ok, integrate_head_pose=False)
        assert out_ok["active_lock"] is True
        assert out_ok["engine"]["target_r"] == 9
        assert out_ok["engine"]["target_c"] == 9
        assert out_ok["twist"].angular_y > 0.0
        assert out_ok["twist"].angular_z < 0.0
        assert out_ok["packed_latent"] != 0

        # Nur Rauschen / leeres Bild -> Dead-Man Stop (Twist == 0)
        blank = np.full((120, 160, 3), 25, dtype=np.uint8)
        msg_stop = MockRos2Image(height=120, width=160, encoding="bgr8", data=blank.tobytes())
        out_stop = bridge.process_image_msg(msg_stop, integrate_head_pose=False)
        assert out_stop["active_lock"] is False
        assert out_stop["twist"].angular_y == 0.0
        assert out_stop["twist"].angular_z == 0.0


def test_webcam_gui_headless_frame_pipeline_smoke() -> None:
    stats = run_headless_smoke(frames=4)
    assert len(stats) == 4
    assert all(s["valid"] for s in stats)
    assert stats[-1]["target"] == (7, 8, 1)
