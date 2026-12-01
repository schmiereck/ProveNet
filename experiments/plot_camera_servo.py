"""Erstellt die 4-Panel-Grafik & das Hexapod-Tracking Demo-GIF für Experiment 29."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.camera_frontend import HexRetinaConfig, HexRetinaFrontend, render_real_pixel_camera_frame
from src.realtime_c99 import RealtimeProveNetEngine
from src.webcam_servo_gui import (
    draw_hex_sensor_panel,
    draw_virtual_hexapod_panel,
    draw_webcam_hex_overlay,
)


JSON_PATH = ROOT / "experiments" / "brains" / "exp29_camera_servo.json"
OUT_PNG = ROOT / "wiki" / "images" / "exp29_camera_servo.png"
OUT_GIF = ROOT / "wiki" / "images" / "exp29_camera_servo_demo.gif"
ART_DIR = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")


def _generate_demo_gif_and_sample_strip() -> np.ndarray:
    """Erzeugt das 48-Frame Hexapod-Tracking-GIF und liefert einen fertigen 3-Stufen-Strip für Panel (d)."""
    fe = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode="color_red", extraction="peak_skeleton"))
    gif_frames: list[Image.Image] = []
    sample_strip: np.ndarray | None = None

    with RealtimeProveNetEngine(12, 12, prefer_c99=True) as eng:
        rr, rc, ro = 2, 2, 0
        traj = []
        for t in range(48):
            if t < 18:
                tr, tc, to = 8, 9, 1
            elif t < 34:
                tr, tc, to = 3, 9, 2
            else:
                tr, tc, to = 8, 3, 3
            traj.append((tr, tc, to))

        for t, (tr, tc, to) in enumerate(traj):
            regime = "ood_quad_dark_noise" if t >= 24 else "clutter_distractors"
            rgb, _ = render_real_pixel_camera_frame(tr, tc, to, 12, 12, 360, 480, regime=regime, rng=np.random.default_rng(700 + t))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            f_out = fe.process_frame(bgr, color_order="bgr")
            res = eng.step(f_out["sensor_words"], rr, rc, ro)

            ov = draw_webcam_hex_overlay(bgr, fe, f_out, res, rr, rc, ro)
            ov_gif = cv2.resize(ov, (480, 360), interpolation=cv2.INTER_AREA)
            ret_p = draw_hex_sensor_panel(f_out["hex_vals"], f_out["active_mask"], res, width=390, height=180)
            hex_p = draw_virtual_hexapod_panel(rr, rc, ro, res, 12, 12, t, width=390, height=180)
            right_col = np.vstack((ret_p, hex_p))
            combo_bgr = np.hstack((ov_gif, right_col))
            combo_rgb = cv2.cvtColor(combo_bgr, cv2.COLOR_BGR2RGB)
            gif_frames.append(Image.fromarray(combo_rgb))

            if t == 32:
                # Sauberer Dreier-Strip (OOD Dark+Noise Frame | 12x12 Retina | Virtueller Hexapod) ohne Text-Clip
                p_cam = cv2.resize(ov, (400, 300), interpolation=cv2.INTER_AREA)
                p_ret = draw_hex_sensor_panel(f_out["hex_vals"], f_out["active_mask"], res, width=380, height=300)
                p_hex = draw_virtual_hexapod_panel(rr, rc, ro, res, 12, 12, t, width=400, height=300)
                sample_strip = cv2.cvtColor(np.hstack((p_cam, p_ret, p_hex)), cv2.COLOR_BGR2RGB)

            if res["valid"] and res["target_ori"] >= 0:
                rr = int(np.clip(rr + int(res["cmd_r"]), 1, 10))
                rc = int(np.clip(rc + int(res["cmd_c"]), 1, 10))
                ro = int(np.clip(ro + int(res["cmd_ori"]), 0, 3))

    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=gif_frames[1:],
        duration=120,
        loop=0,
    )
    shutil.copy2(OUT_GIF, ART_DIR / OUT_GIF.name)
    assert sample_strip is not None
    return sample_strip


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    sample_strip = _generate_demo_gif_and_sample_strip()

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Experiment 29 — Real-Pixel Kamera-Frontend, Bare-Metal C99 Live-DLL & ROS2 Hexapod-Bridge",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )

    reg_order = [
        ("clean_rgb", "Clean RGB\n(ID Q0/Q3)"),
        ("gauss_noise_blur", "Blur + Noise\n(5x5, σ=24)"),
        ("low_contrast_grad", "Low Contrast\n(+Grad, 0.55x)"),
        ("clutter_distractors", "Clutter\n(5 Stör-Hotpx)"),
        ("ood_quad_dark_noise", "OOD Dark+Noise\n(Q1/Q2, 0.45x)"),
    ]
    x = np.arange(len(reg_order)) * 1.18
    w = 0.28

    # ------------------------------------------------------------------
    # Panel (a): Closed-Loop Capture Rate auf 160x120 Real-Pixel Kamera
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    p_cap = [data["regimes"][k]["provenet_peak"]["capture_rate"] * 100.0 for k, _ in reg_order]
    r_cap = [data["regimes"][k]["provenet_raw"]["capture_rate"] * 100.0 for k, _ in reg_order]
    c_cap = [data["regimes"][k]["vision_cnn"]["capture_rate"] * 100.0 for k, _ in reg_order]

    b1 = ax.bar(x - w, p_cap, width=w, color="#0f766e", edgecolor="#134e4a", label="ProveNet CEGIS (Peak-Skeleton)")
    b2 = ax.bar(x, r_cap, width=w, color="#38bdf8", edgecolor="#0369a1", label="ProveNet CEGIS (Raw-Threshold)")
    b3 = ax.bar(x + w, c_cap, width=w, color="#e11d48", edgecolor="#9f1239", label=f"VisionServoCNN ({data['cnn_size_bytes']/1024:.1f} KB)")

    for i in range(len(reg_order)):
        ax.text(b1[i].get_x() + b1[i].get_width() / 2, p_cap[i] + 2.0, f"{p_cap[i]:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065f46")
        ax.text(b2[i].get_x() + b2[i].get_width() / 2, r_cap[i] + 2.0, f"{r_cap[i]:.0f}%", ha="center", va="bottom", fontsize=7.6, color="#075985")
        ax.text(b3[i].get_x() + b3[i].get_width() / 2, c_cap[i] + 2.0, f"{c_cap[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9f1239")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in reg_order], fontsize=8.4)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Closed-Loop Fangquote (%)")
    ax.set_title("(a) 160x120 Real-Pixel Closed-Loop Capture Rate (30 Episoden/Regime)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=3, fontsize=7.6, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel (b): Finaler L1-Abstand (geringer = besser)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    p_l1 = [data["regimes"][k]["provenet_peak"]["mean_final_l1"] for k, _ in reg_order]
    r_l1 = [data["regimes"][k]["provenet_raw"]["mean_final_l1"] for k, _ in reg_order]
    c_l1 = [data["regimes"][k]["vision_cnn"]["mean_final_l1"] for k, _ in reg_order]

    bl1 = ax.bar(x - w, p_l1, width=w, color="#0f766e", edgecolor="#134e4a", label="ProveNet CEGIS (Peak-Skeleton)")
    bl2 = ax.bar(x, r_l1, width=w, color="#38bdf8", edgecolor="#0369a1", label="ProveNet CEGIS (Raw-Threshold)")
    bl3 = ax.bar(x + w, c_l1, width=w, color="#e11d48", edgecolor="#9f1239", label="VisionServoCNN")

    for i in range(len(reg_order)):
        ax.text(bl1[i].get_x() + bl1[i].get_width() / 2, p_l1[i] + 0.14, f"{p_l1[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065f46")
        ax.text(bl2[i].get_x() + bl2[i].get_width() / 2, r_l1[i] + 0.14, f"{r_l1[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#075985")
        ax.text(bl3[i].get_x() + bl3[i].get_width() / 2, c_l1[i] + 0.14, f"{c_l1[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9f1239")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in reg_order], fontsize=8.4)
    ax.set_ylim(0, max(c_l1) + 1.1)
    ax.set_ylabel("Mittlerer Final-L1-Fehler (Hex-Zellen)")
    ax.set_title("(b) Ziel-Genauigkeit am Episoden-Ende (geringer = besser)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel (c): C99 Live-DLL Speedup, Flash-Größe & ROS2 Safety
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    dll = data["c99_dll"]
    obj = data["c99_obj_size"]
    r2b = data["ros2_loopback"]

    ax.axis("off")
    ax.set_title("(c) Bare-Metal C99 Live-DLL, Flash-Bedarf & ROS2-Bridge Safety")

    summary_lines = [
        "Bare-Metal C99 Echtzeit-Kernel (exports/hexapod_visual_servo_rt.c):",
        f"  * Kompilat (gcc -O2 -shared -Werror): backend = {dll['backend']}",
        f"  * Bit-Exaktheit vs. NumPy LayerStack: {dll['mismatches']}/{dll['samples']} Mismatches",
        f"  * Latenz (12x12 Vision 67 Ticks + Motor 4 Ticks):",
        f"      C99 Live-DLL : {dll['mean_c_us']:7.1f} us/Frame  ({dll['fps_cap']:,.0f} FPS)",
        f"      Python/NumPy : {dll['mean_py_us']:7.1f} us/Frame  (Speedup: {dll['speedup']:.1f}x)",
        "",
        "Speicherbedarf (gcc -Os, size -A):",
        f"  * ProveNet C99 Flash : {obj['flash_total_bytes']} B (.text={obj['text_bytes']} B, .rodata={obj['rodata_bytes']} B)",
        f"  * VisionServoCNN     : {data['cnn_size_bytes']} B ({data['cnn_params']} float32-Parameter, 9.6x groesser)",
        "",
        "ROS2-Bridge Offline-Loopback & Dead-Man Safety:",
        f"  * Gültige Kamera-Frames (Clutter) : {r2b['valid_object_locks']}/{r2b['valid_object_total']} exakte Target-Locks",
        f"  * Reine Rausch-Frames (Dead-Man)  : {r2b['deadman_safe_stops']}/{r2b['deadman_total']} Safe-Stops (Twist = 0.0)",
    ]
    ax.text(
        0.02,
        0.95,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.65", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 1.0},
    )

    # ------------------------------------------------------------------
    # Panel (d): Live Real-Pixel Pipeline Strip (OOD Dark+Noise -> Retina -> Hexapod)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.imshow(sample_strip)
    ax.axis("off")
    ax.set_title("(d) Real-Pixel Pipeline Snapshot (OOD Dark+Noise -> 12x12 Retina -> Hexapod)")

    plt.tight_layout(rect=(0, 0, 1, 0.945))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    shutil.copy2(OUT_PNG, ART_DIR / OUT_PNG.name)
    plt.close(fig)
    print(f"Saved {OUT_PNG} & {OUT_GIF} (and copied to {ART_DIR})")


if __name__ == "__main__":
    main()
