"""Experiment 27 Visualisierung: 3D-FCC End-to-End Visual Servoing Benchmark & 3D-Duell GIF."""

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

from src.fcc_tasks import _FCC_CLS_NAMES
from src.visual_servo_3d import (
    VisualServo3DConfig,
    VisionServo3DMLP,
    rollout_visual_servo_3d_episode,
    train_vision_servo_3d_nn,
)


def _render_3d_duel_gif(out_gif: Path, artifact_gif: Path) -> None:
    """3D-Duell im ungesehenen OOD-Oktanten + 4 Rauschvoxel: ProveNet (14+12 Bit) vs. 3D-MLP."""
    mlp = VisionServo3DMLP(in_cells=108, hidden=96, rng=np.random.default_rng(17))
    train_vision_servo_3d_nn(mlp, n_samples=480, octants=(0, 3, 5, 6), epochs=140, lr=5e-3, seed=61)
    cfg = VisualServo3DConfig(
        "ood_octants_6", nx=6, octants=(1, 2, 4, 7),
        n_noise=4, steps=20, move_every=4, n_episodes=16, vision_ticks=119,
    )

    best_ep, best_d = 0, -1
    for cand in range(12):
        fr0 = rollout_visual_servo_3d_episode(cfg, mlp, ep_idx=cand, seed=909)[0]
        tx, ty, tz, _ = fr0["target"]
        rx, ry, rz, _ = fr0["provenet_robot"]
        d = abs(tx - rx) + abs(ty - ry) + abs(tz - rz)
        if d > best_d:
            best_d, best_ep = d, cand

    frames = rollout_visual_servo_3d_episode(cfg, mlp, ep_idx=best_ep, seed=909)
    pil_imgs: list[Image.Image] = []
    pn_tr: list[tuple[int, int, int]] = []
    nn_tr: list[tuple[int, int, int]] = []

    for fr in frames:
        topo = fr["topo"]
        coords = topo.coords
        vox_pts = coords[fr["voxels"] > 0.5]
        tx, ty, tz, to = fr["target"]
        rx_p, ry_p, rz_p, ro_p = fr["provenet_robot"]
        rx_n, ry_n, rz_n, ro_n = fr["nn_robot"]
        pn_tr.append((rx_p, ry_p, rz_p))
        nn_tr.append((rx_n, ry_n, rz_n))

        fig = plt.figure(figsize=(10.8, 4.5), dpi=115)
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")

        # ProveNet 3D
        ax1.scatter(vox_pts[:, 0], vox_pts[:, 1], vox_pts[:, 2], c="#94a3b8", s=28, alpha=0.55, label="3D Kamera + 4 Noise")
        pa = np.array(pn_tr)
        ax1.plot(pa[:, 0], pa[:, 1], pa[:, 2], color="#10b981", lw=2.0)
        ax1.scatter([tx], [ty], [tz], c="#dc2626", s=130, marker="X", label="Ziel")
        ax1.scatter([rx_p], [ry_p], [rz_p], c="#059669", s=130, marker="o", edgecolors="#0f172a", label="ProveNet 3D")
        l1_p = abs(tx - rx_p) + abs(ty - ry_p) + abs(tz - rz_p)
        ax1.set_title(
            f"ProveNet 14+12 Bit (437.8 B)\nL1={l1_p} | {_FCC_CLS_NAMES[ro_p]} (Ziel {_FCC_CLS_NAMES[to]})",
            fontsize=8.6, fontweight="bold", color="#059669" if (l1_p == 0 and ro_p == to) else "#0f172a",
        )

        # 3D-MLP
        ax2.scatter(vox_pts[:, 0], vox_pts[:, 1], vox_pts[:, 2], c="#94a3b8", s=28, alpha=0.55, label="3D Kamera + 4 Noise")
        na = np.array(nn_tr)
        ax2.plot(na[:, 0], na[:, 1], na[:, 2], color="#f97316", lw=2.0)
        ax2.scatter([tx], [ty], [tz], c="#dc2626", s=130, marker="X", label="Ziel")
        ax2.scatter([rx_n], [ry_n], [rz_n], c="#ea580c", s=130, marker="s", edgecolors="#0f172a", label="3D-MLP")
        l1_n = abs(tx - rx_n) + abs(ty - ry_n) + abs(tz - rz_n)
        ax2.set_title(
            f"VisionServo3DMLP (48.0 KB)\nL1={l1_n} | {_FCC_CLS_NAMES[ro_n]} (Ziel {_FCC_CLS_NAMES[to]})",
            fontsize=8.6, fontweight="bold", color="#b91c1c" if l1_n > 2 else "#0f172a",
        )

        for ax in (ax1, ax2):
            ax.set_xlim(0, 5)
            ax.set_ylim(0, 5)
            ax.set_zlim(0, 5)
            ax.set_xlabel("x", fontsize=7.5)
            ax.set_ylabel("y", fontsize=7.5)
            ax.set_zlabel("z", fontsize=7.5)
            ax.tick_params(labelsize=6.8)
            ax.view_init(elev=22, azim=32 + fr["step"] * 1.6)
            ax.legend(loc="upper left", fontsize=6.6)

        fig.suptitle(
            f"Experiment 27: 3D-FCC Closed-Loop Servoing (OOD-Oktant + 4 Noise) | Schritt {fr['step'] + 1}/{cfg.steps}",
            fontsize=10.2, fontweight="bold",
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_imgs.append(Image.fromarray(buf))
        plt.close(fig)

    durations = [280] * (len(pil_imgs) - 1) + [1600]
    pil_imgs[0].save(out_gif, save_all=True, append_images=pil_imgs[1:], duration=durations, loop=0)
    shutil.copy2(out_gif, artifact_gif)


def main() -> None:
    json_path = _PROJECT_ROOT / "experiments" / "brains" / "exp27_visual_servo_3d.json"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads(json_path.read_text(encoding="utf-8"))
    pn = d["provenet_3d"]
    mlp = d["mlp_3d"]
    hw = d["hardware_export"]

    reg_keys = ["id_clean_6", "id_noisy4_6", "ood_octants_6", "zs_8x8x8"]
    reg_labels = ["ID Clean\n(6^3 Oct 0,3,5,6)", "ID Noise-4\n(6^3 Oct 0,3,5,6)", "OOD Unseen\n(6^3 Oct 1,2,4,7)", "Zero-Shot\n(8^3 Alle 8 Oct)"]

    plt.rcParams.update({"font.size": 8.8, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=180)
    ax0, ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    x = np.arange(len(reg_keys))
    bw = 0.33
    pn_caps = [pn["regimes"][k]["capture_rate"] * 100.0 for k in reg_keys]
    mlp_caps = [mlp["regimes"][k]["capture_rate"] * 100.0 for k in reg_keys]

    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)
    b1 = ax0.bar(x - 0.19, pn_caps, width=bw, color="#059669", label=f"ProveNet 3D E2E ({pn['total_rom_bytes']:.2f} B ROM)")
    b2 = ax0.bar(x + 0.19, mlp_caps, width=bw, color="#f97316", label=f"VisionServo3DMLP ({mlp['size_bytes']/1024:.1f} KB)")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2.0, hv + 1.8, f"{hv:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(reg_labels, fontsize=8.0)
    ax0.set_ylim(0, 134)
    ax0.set_ylabel("3D Closed-Loop Ziel-Capture (%)")
    ax0.set_title("(a) 3D-FCC End-to-End Capture Rate (50 Episoden/Regime)", fontweight="bold")
    ax0.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Panel (b): Finaler 3D L1 Fehler
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    pn_l1 = [pn["regimes"][k]["mean_final_l1"] for k in reg_keys]
    mlp_l1 = [mlp["regimes"][k]["mean_final_l1"] for k in reg_keys]
    b1 = ax1.bar(x - 0.19, pn_l1, width=bw, color="#059669", label="ProveNet 3D E2E")
    b2 = ax1.bar(x + 0.19, mlp_l1, width=bw, color="#f97316", label="VisionServo3DMLP")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.08, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels, fontsize=8.0)
    ax1.set_ylim(0, max(4.0, max(pn_l1 + mlp_l1) * 1.25))
    ax1.set_ylabel("Finaler 3D L1-Abstand (kleiner = besser)")
    ax1.set_title("(b) Finaler 3D-Trackingfehler (Position x, y, z)", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.8)

    # Panel (c): 2D vs 3D Scaling (ROM Bytes vs OOD Capture)
    ax2.set_facecolor("#f8fafc")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    exp25_path = _PROJECT_ROOT / "experiments" / "brains" / "exp25_visual_servo.json"
    e25 = json.loads(exp25_path.read_text(encoding="utf-8")) if exp25_path.exists() else None
    pts = [
        ("ProveNet 3D E2E\n(437.75 B ROM)", pn["total_rom_bytes"], pn["regimes"]["ood_octants_6"]["capture_rate"] * 100.0, "#059669", "o", (12, -24)),
        ("ProveNet 3D C99 Flash\n(GCC -Os)", hw["e2e_c99"]["flash_total_bytes"], pn["regimes"]["ood_octants_6"]["capture_rate"] * 100.0, "#0d9488", "D", (-35, -32)),
        ("VisionServo3DMLP\n(FP32 Weights)", mlp["size_bytes"], mlp["regimes"]["ood_octants_6"]["capture_rate"] * 100.0, "#f97316", "^", (-115, 22)),
    ]
    if e25 is not None:
        pts.append((
            "ProveNet 2D E2E\n(142.5 B, Exp. 25)",
            e25["provenet"]["total_rom_bytes"],
            e25["provenet"]["regimes"]["ood_quad"]["capture_rate"] * 100.0,
            "#0284c7", "s", (-4, -52),
        ))
    for lbl, bx, by, col, mk, off in pts:
        ax2.scatter([bx], [by], c=col, s=110, marker=mk, edgecolors="#0f172a", zorder=5)
        ax2.annotate(
            lbl, (bx, by), xytext=off, textcoords="offset points", fontsize=7.7, fontweight="bold",
            color=col, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.75),
        )
    ax2.set_xscale("log")
    ax2.set_xlim(90, 90000)
    ax2.set_ylim(-10, 115)
    ax2.set_xlabel("Speicher-Footprint in Bytes (log-Skala)")
    ax2.set_ylabel("OOD Capture Rate (ungesehene Quadranten/Oktanten, %)")
    ax2.set_title("(c) 2D -> 3D Skalierung & Speicher-Effizienz", fontweight="bold")

    # Panel (d): Zertifikat
    ax3.axis("off")
    e2e = hw["e2e_c99"]
    lines = [
        "EXPERIMENT 27 — 3D-FCC VISUAL SERVOING ZERTIFIKAT",
        "─" * 58,
        f"Vision Chip 3D (14-Bit L2_mod): {pn['vision_words_14bit']}W ({pn['vision_bytes_14bit']:.2f} B ROM)",
        f"Motor Chip 4-Achs (12-Bit L1):   {pn['motor_words_12bit']}W ({pn['motor_bytes_12bit']:.2f} B ROM, Exp. 25 Reuse!)",
        f"Formale Gesamtgarantie:          {d['formal_proof']['proved_count']}/12 Theoreme PROVED",
        "  • 8/8 3D-FCC Latent (Noise + 7 Klassen, 512 Posen)",
        "  • 4/4 Motor Servo (2^32 Signum + 4-Bit Lyapunov)",
        "─" * 58,
        "Kombiniertes Bare-Metal C99 (14-Bit + 12-Bit, gcc -Werror):",
        f"  • Flash (-Os):  {e2e['flash_total_bytes']} B ({e2e['text_bytes']}B .text + {e2e['rodata_bytes']}B .rodata)",
        f"  • Bit-Fehler:   {e2e['mismatches']}/{e2e['frames_checked']} End-to-End 3D Kamera->Motor",
        f"  • Latenz (-O2): {e2e['us_per_frame']:.1f} us/3D-Frame",
        f"  • Motor 4-Achs Verilog-2001: 0 DSPs / 0 FPU",
    ]
    ax3.text(
        0.02, 0.95, "\n".join(lines),
        transform=ax3.transAxes, va="top", ha="left",
        fontfamily="monospace", fontsize=8.0, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="#334155", linewidth=1.0),
    )
    ax3.set_title("(d) 12/12 Zertifikat & Kombinierter C99-Build", fontweight="bold")

    fig.suptitle(
        "Experiment 27: Rückkehr zu Option 1 im 3D-FCC Raum (3D-Kamera -> 3D-Latent -> 4-Achsen Motor)",
        fontsize=11.4, fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_png = img_dir / "exp27_visual_servo_3d_benchmark.png"
    fig.savefig(out_png, dpi=180)
    shutil.copy2(out_png, artifact_dir / "exp27_visual_servo_3d_benchmark.png")
    plt.close(fig)

    _render_3d_duel_gif(img_dir / "exp27_visual_servo_3d_duel.gif", artifact_dir / "exp27_visual_servo_3d_duel.gif")
    print("Plots generated:", out_png, img_dir / "exp27_visual_servo_3d_duel.gif", flush=True)


if __name__ == "__main__":
    main()
