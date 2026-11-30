"""Experiment 25 Visualisierung: 4-Panel End-to-End Visual-Servoing Benchmark & Live-Duell GIF."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.compression_tasks import _ORIENT_NAMES
from src.visual_servo import (
    VisualServoConfig,
    VisionServoCNN,
    rollout_visual_servo_episode,
    train_vision_servo_nn,
)


def _render_duel_gif(out_gif: Path, artifact_gif: Path) -> None:
    """Zeigt ein verrauschtes OOD-(Q1)-Duell: ProveNet L2_mod+Motor vs. VisionServoCNN."""
    cnn = VisionServoCNN(8, 8, channels=8, rng=np.random.default_rng(12))
    train_vision_servo_nn(cnn, n_samples=480, quadrants=(0, 3), epochs=140, lr=5e-3, seed=23)

    cfg_ood = VisualServoConfig(
        "ood_quad", height=8, width=8, quadrants=(1, 2),
        n_noise=3, steps=20, move_every=4, n_episodes=20, vision_ticks=44,
    )
    # Episode wählen, bei der Roboter erkennbar Abstand hat
    best_ep = 0
    best_dist = -1
    for ep_cand in range(12):
        fr0 = rollout_visual_servo_episode(cfg_ood, cnn, ep_idx=ep_cand, seed=707)[0]
        tr, tc, _ = fr0["target"]
        rr, rc, _ = fr0["provenet_robot_before"]
        dist = abs(tr - rr) + abs(tc - rc)
        if dist > best_dist:
            best_dist = dist
            best_ep = ep_cand

    frames = rollout_visual_servo_episode(cfg_ood, cnn, ep_idx=best_ep, seed=707)
    pil_imgs: list[Image.Image] = []
    pn_path_r: list[int] = []
    pn_path_c: list[int] = []
    nn_path_r: list[int] = []
    nn_path_c: list[int] = []

    for fr in frames:
        step_i = int(fr["step"])
        tr, tc, to = fr["target"]
        rr_p, rc_p, ro_p = fr["provenet_robot_before"]
        rr_n, rc_n, ro_n = fr["nn_robot_before"]
        pn_path_r.append(rr_p)
        pn_path_c.append(rc_p)
        nn_path_r.append(rr_n)
        nn_path_c.append(rc_n)

        img = fr["image"]
        l0_mask = (fr["o_l0_grid"] != 0).astype(np.float32)

        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=115)
        # Panel 0: Verrauschte Hex-Kamera + Latent Readout
        axes[0].imshow(img, cmap="Greys", vmin=0.0, vmax=1.2)
        axes[0].imshow(l0_mask, cmap="Blues", alpha=0.38, vmin=0.0, vmax=1.2)
        axes[0].scatter([tc], [tr], c="#dc2626", s=90, marker="+", linewidths=2.2, label="Ziel")
        axes[0].scatter([0], [0], c="#f59e0b", s=80, marker="*", edgecolors="#0f172a", label="Zelle (0,0)")
        pr, pc_v, pcls = fr["latent_decoded"]
        cls_s = _ORIENT_NAMES[pcls] if 0 <= pcls <= 3 else "---"
        axes[0].set_title(
            f"OOD-Kamera + Rauschen (Q1/Q2)\nLatent(0,0)=({pr},{pc_v}) {cls_s}",
            fontsize=8.5, fontweight="bold",
        )
        axes[0].legend(loc="lower right", fontsize=6.5, framealpha=0.88)

        # Panel 1: ProveNet End-to-End (142.5 B)
        axes[1].imshow(img * 0.45, cmap="Greys", vmin=0.0, vmax=1.2)
        axes[1].plot(pn_path_c, pn_path_r, color="#10b981", lw=1.6, alpha=0.8)
        axes[1].scatter([tc], [tr], c="#dc2626", s=95, marker="X", edgecolors="#ffffff", linewidths=0.7, label="Ziel", zorder=4)
        axes[1].scatter([rc_p], [rr_p], c="#059669", s=110, marker="o", edgecolors="#0f172a", label="ProveNet", zorder=5)
        l1_p = abs(tr - rr_p) + abs(tc - rc_p)
        axes[1].set_title(
            f"ProveNet End-to-End (142.5 B)\nL1={l1_p} | Ori={_ORIENT_NAMES[ro_p]} (Ziel {_ORIENT_NAMES[to]})",
            fontsize=8.5, fontweight="bold",
            color="#059669" if (l1_p == 0 and ro_p == to) else "#0f172a",
        )
        axes[1].legend(loc="lower right", fontsize=6.5, framealpha=0.88)

        # Panel 2: VisionServoCNN Baseline
        axes[2].imshow(img * 0.45, cmap="Greys", vmin=0.0, vmax=1.2)
        axes[2].plot(nn_path_c, nn_path_r, color="#f97316", lw=1.6, alpha=0.8)
        axes[2].scatter([tc], [tr], c="#dc2626", s=95, marker="X", edgecolors="#ffffff", linewidths=0.7, label="Ziel", zorder=4)
        axes[2].scatter([rc_n], [rr_n], c="#ea580c", s=110, marker="s", edgecolors="#0f172a", label="Conv-CNN", zorder=5)
        l1_n = abs(tr - rr_n) + abs(tc - rc_n)
        axes[2].set_title(
            f"VisionServoCNN (Train Q0/Q3)\nL1={l1_n} | Ori={_ORIENT_NAMES[ro_n]} (Ziel {_ORIENT_NAMES[to]})",
            fontsize=8.5, fontweight="bold", color="#b91c1c" if l1_n > 1 else "#0f172a",
        )
        axes[2].legend(loc="lower right", fontsize=6.5, framealpha=0.88)

        for ax in axes:
            ax.set_xticks(range(8))
            ax.set_yticks(range(8))
            ax.tick_params(labelsize=6.5)

        fig.suptitle(
            f"Closed-Loop Visual Servoing (OOD + 3px Rauschen) | Schritt {step_i + 1}/{cfg_ood.steps}",
            fontsize=10.0, fontweight="bold",
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_imgs.append(Image.fromarray(buf))
        plt.close(fig)

    durations = [260] * (len(pil_imgs) - 1) + [1500]
    pil_imgs[0].save(out_gif, save_all=True, append_images=pil_imgs[1:], duration=durations, loop=0)
    shutil.copy2(out_gif, artifact_gif)


def main() -> None:
    json_path = _PROJECT_ROOT / "experiments" / "brains" / "exp25_visual_servo.json"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads(json_path.read_text(encoding="utf-8"))
    pn = d["provenet"]
    mlp = d["baselines"]["mlp"]
    cnn = d["baselines"]["cnn"]
    hw = d["hardware_export"]
    proof = d["formal_proof"]

    reg_keys = ["id_clean", "id_noisy3", "ood_quad", "zs_12x12"]
    reg_labels = ["ID Clean\n(8x8 Q0/Q3)", "ID Noise-3\n(8x8 Q0/Q3)", "OOD Unseen\n(8x8 Q1/Q2)", "Zero-Shot\n(12x12 All)"]

    plt.rcParams.update({"font.size": 8.8, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=180)
    ax0, ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel (a): Capture Rate (%)
    x = np.arange(len(reg_keys))
    bw = 0.25
    pn_caps = [pn["regimes"][k]["capture_rate"] * 100.0 for k in reg_keys]
    cnn_caps = [cnn["regimes"][k]["capture_rate"] * 100.0 for k in reg_keys]
    mlp_caps = [mlp["regimes"][k]["capture_rate"] * 100.0 for k in reg_keys]

    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)
    b1 = ax0.bar(x - bw, pn_caps, width=bw, color="#059669", label=f"ProveNet E2E ({pn['total_rom_bytes']:.1f} B ROM)")
    b2 = ax0.bar(x, cnn_caps, width=bw, color="#2563eb", label=f"VisionServoCNN ({cnn['size_bytes']/1024:.1f} KB)")
    b3 = ax0.bar(x + bw, mlp_caps, width=bw, color="#f97316", label=f"VisionServoMLP ({mlp['size_bytes']/1024:.1f} KB)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h_val = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2.0, h_val + 1.8, f"{h_val:.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(reg_labels)
    ax0.set_ylim(0, 136)
    ax0.set_ylabel("Closed-Loop Ziel-Capture (%)")
    ax0.set_title("(a) End-to-End Visual-Servoing Capture Rate (60 Episoden/Regime)", fontweight="bold")
    ax0.legend(loc="upper right", ncol=1, fontsize=7.5, framealpha=0.92)

    # Panel (b): Finaler L1 Tracking-Fehler & Orientierungs-Lock
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    pn_l1 = [pn["regimes"][k]["mean_final_l1"] for k in reg_keys]
    cnn_l1 = [cnn["regimes"][k]["mean_final_l1"] for k in reg_keys]
    mlp_l1 = [mlp["regimes"][k]["mean_final_l1"] for k in reg_keys]
    b1 = ax1.bar(x - bw, pn_l1, width=bw, color="#059669", label="ProveNet E2E")
    b2 = ax1.bar(x, cnn_l1, width=bw, color="#2563eb", label="VisionServoCNN")
    b3 = ax1.bar(x + bw, mlp_l1, width=bw, color="#f97316", label="VisionServoMLP")
    max_l1 = max(pn_l1 + cnn_l1 + mlp_l1)
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.08, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylim(0, max(3.5, max_l1 * 1.25))
    ax1.set_ylabel("Finaler L1-Abstand (Zellen, kleiner = besser)")
    ax1.set_title("(b) Finaler Positions-Trackingfehler im Ziel-Regime", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.6)

    # Panel (c): Pareto Modellgröße (Bytes) vs. OOD-Capture (%)
    ax2.set_facecolor("#f8fafc")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    pts = [
        ("ProveNet E2E\n(142.5 B ROM)", pn["total_rom_bytes"], pn["regimes"]["ood_quad"]["capture_rate"] * 100.0, "#059669", "o", (12, -20)),
        ("ProveNet C99 Flash\n(GCC -Os)", hw["e2e_c99"]["flash_total_bytes"], pn["regimes"]["ood_quad"]["capture_rate"] * 100.0, "#0d9488", "D", (-15, -30)),
        ("VisionServoCNN\n(FP32 Weights)", cnn["size_bytes"], cnn["regimes"]["ood_quad"]["capture_rate"] * 100.0, "#2563eb", "s", (-115, 22)),
        ("VisionServoMLP\n(FP32 Weights)", mlp["size_bytes"], mlp["regimes"]["ood_quad"]["capture_rate"] * 100.0, "#f97316", "^", (-115, 52)),
    ]
    for lbl, bx, by, col, mk, off in pts:
        ax2.scatter([bx], [by], c=col, s=110, marker=mk, edgecolors="#0f172a", zorder=5)
        ax2.annotate(
            lbl, (bx, by), xytext=off, textcoords="offset points", fontsize=7.8, fontweight="bold",
            color=col, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.75),
        )
    ax2.set_xscale("log")
    ax2.set_xlim(70, 50000)
    ax2.set_ylim(-10, 115)
    ax2.set_xlabel("Speicher-Footprint in Bytes (log-Skala)")
    ax2.set_ylabel("OOD Capture Rate (Q1/Q2 + 3px Noise, %)")
    ax2.set_title("(c) Speicher-Effizienz vs. OOD-Generalisierung", fontweight="bold")

    # Panel (d): Formale Beweise & Bare-Metal C99 Hardware-Zertifikat
    ax3.axis("off")
    ax3.set_facecolor("#f8fafc")
    e2e_c = hw["e2e_c99"]
    v_c = hw["vision_c99"]
    m_c = hw["motor_c99"]
    summary_lines = [
        "EXPERIMENT 25 — END-TO-END HARDWARE & FORMALVERIFIKATION",
        "─" * 58,
        f"Vision Chip (L2_mod):   {pn['vision_active_words']}W ({pn['vision_active_words']*1.5:.1f} B ROM) | 5/5 PROVED",
        f"Motor Chip  (L1_hom):    {pn['motor_active_words']}W ({pn['motor_active_words']*1.5:.1f} B ROM) | 4/4 PROVED",
        "  • Thm-VS-1: Noise-Rejection + 4-Klassen-Pose (all (r,c))",
        f"  • Thm-VS-2..4: Signum exakt ({proof['motor']['thm2_gt_pos1']['tier']}, {proof['motor']['thm2_gt_pos1']['time_sec']:.3f}s)",
        f"  • Thm-VS-5: Lyapunov |t-(r+u)| = |t-r|-1 ({proof['motor']['thm5_lyapunov_contraction']['tier']})",
        "─" * 58,
        "Bare-Metal C99 Export (GCC -Os / -O2 -Wall -Wextra -Werror):",
        f"  • Vision-Only: {v_c['flash_total_bytes']} B Flash | {v_c['ns_per_step']:.0f} ns/Frame | {v_c['mismatches']}/{v_c['vectors_checked']} Mismatches",
        f"  • Motor-Only:  {m_c['flash_total_bytes']} B Flash | {m_c['ns_per_step']:.0f} ns/Step  | {m_c['mismatches']}/{m_c['vectors_checked']} Mismatches",
        f"  • Kombiniert E2E: {e2e_c['flash_total_bytes']} B Flash | {e2e_c['us_per_frame']:.2f} us/Frame | {e2e_c['mismatches']}/{e2e_c['frames_checked']} Bit-Fehler",
        f"  • Verilog-2001: 0 Multiplier / 0 FPU (LUT4 est: {hw['vision_hw']['est_lut4_total'] + hw['motor_hw']['est_lut4_total']})",
    ]
    ax3.text(
        0.03, 0.95, "\n".join(summary_lines),
        transform=ax3.transAxes, va="top", ha="left",
        fontfamily="monospace", fontsize=8.0, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="#334155", linewidth=1.0),
    )
    ax3.set_title("(d) Zertifikat & C99/Verilog Hardware-Kenndaten", fontweight="bold")

    fig.suptitle(
        "Experiment 25: End-to-End Visual Servoing (Hex-Kamera -> 16-Bit Latent -> Zertifizierter Motor-Servo)",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_png = img_dir / "exp25_visual_servo_benchmark.png"
    fig.savefig(out_png, dpi=180)
    shutil.copy2(out_png, artifact_dir / "exp25_visual_servo_benchmark.png")
    plt.close(fig)

    _render_duel_gif(img_dir / "exp25_visual_servo_duel.gif", artifact_dir / "exp25_visual_servo_duel.gif")
    print("Plots generated:", out_png, img_dir / "exp25_visual_servo_duel.gif", flush=True)


if __name__ == "__main__":
    main()
