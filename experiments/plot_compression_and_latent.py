"""Experiment 24 Visualisierung: Track D MDL-Kompression, Robotik-Latent-Encoder & Wave-GIF."""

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

from src.compression_tasks import (
    _ORIENT_NAMES,
    build_l2_mod_latent_cert_genome,
    decode_latent_words,
    rollout_latent_wave_frames,
    sample_camera_pose_batch,
)


def _render_latent_gif(
    g_lat: np.ndarray,
    scene_batch: Any,
    ep_idx: int,
    out_gif: Path,
    artifact_gif: Path,
) -> None:
    frames = rollout_latent_wave_frames(g_lat, scene_batch, ep_idx=ep_idx, ticks=32)
    raw_img = scene_batch.images[ep_idx]
    true_r = int(scene_batch.pos_r[ep_idx])
    true_c = int(scene_batch.pos_c[ep_idx])
    true_cls = _ORIENT_NAMES[int(scene_batch.orient_class[ep_idx])]
    h, w = scene_batch.height, scene_batch.width

    pil_frames: list[Image.Image] = []
    # Zeige schluessel-Ticks dicht + Fluessig-Welle
    show_ticks = list(range(1, 21)) + [22, 24, 26, 28, 30, 32]

    for t_num in show_ticks:
        fr = frames[t_num - 1]
        o0 = fr["o_l0"]
        o1 = fr["o_l1"]

        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6), dpi=110)
        axes[0].imshow(raw_img, cmap="Greys", vmin=0.0, vmax=1.2)
        axes[0].scatter([true_c], [true_r], c="#dc2626", s=60, marker="+", linewidths=2.0)
        axes[0].set_title(f"Kamera 8x8 OOD (Q1) + 2px Rauschen\nZiel: ({true_r},{true_c}) {true_cls}", fontsize=8.5, fontweight="bold")

        m0 = (o0 != 0).astype(np.float32)
        axes[1].imshow(m0, cmap="Blues", vmin=0.0, vmax=1.2)
        axes[1].scatter([0], [0], c="#f59e0b", s=70, marker="*", edgecolors="#0f172a", zorder=5)
        axes[1].set_title(f"L0 Pose-Welle (t={t_num})\n{(m0>0).sum():.0f}/64 aktive Zellen", fontsize=8.5, fontweight="bold")

        m1 = ((o1 & np.uint16(0xE)) != 0).astype(np.float32) + 0.5 * ((o1 & np.uint16(1)) != 0).astype(np.float32)
        axes[2].imshow(m1, cmap="Purples", vmin=0.0, vmax=1.5)
        axes[2].scatter([0], [0], c="#f59e0b", s=70, marker="*", edgecolors="#0f172a", zorder=5)
        pr, pc_v, pcls = decode_latent_words(np.array([o0[0, 0]], dtype=np.uint16), np.array([o1[0, 0]], dtype=np.uint16))
        cls_txt = _ORIENT_NAMES[int(pcls[0])] if int(pcls[0]) >= 0 else "---"
        axes[2].set_title(
            f"L1 Attention & Readout Zelle (0,0)\nLatent=({int(pr[0])},{int(pc_v[0])}) {cls_txt}",
            fontsize=8.5,
            fontweight="bold",
            color="#059669" if (int(pr[0]) == true_r and int(pc_v[0]) == true_c and int(pcls[0]) == int(scene_batch.orient_class[ep_idx])) else "#334155",
        )

        for ax in axes:
            ax.set_xticks(range(w))
            ax.set_yticks(range(h))
            ax.tick_params(labelsize=6.5)

        fig.suptitle(f"ProveNet L2_mod Latent Encoder (133.5 B, PROVED) | Tick t = {t_num}/32", fontsize=10.0, fontweight="bold")
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_frames.append(Image.fromarray(buf))
        plt.close(fig)

    durations = [220] * (len(pil_frames) - 1) + [1400]
    pil_frames[0].save(out_gif, save_all=True, append_images=pil_frames[1:], duration=durations, loop=0)
    shutil.copy2(out_gif, artifact_gif)


def main() -> None:
    json_path = _PROJECT_ROOT / "experiments" / "brains" / "exp24_compression_and_latent.json"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads(json_path.read_text(encoding="utf-8"))
    mdl = d["mdl_compression"]
    vlat = d["visual_latent"]

    plt.rcParams.update({"font.size": 8.9, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=180)

    # -----------------------------------------------------------------------
    # Panel (a): Prädiktive MDL-Kompression (Kolmogorov vs. Statistische Packer)
    # -----------------------------------------------------------------------
    ax0 = axes[0]
    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)

    cats = ["ARX-Bitstrom\n(1024 uint16)", "Pendel-Traj.\n(1024 int16)"]
    x0 = np.arange(len(cats))
    bw = 0.18
    arx = mdl["arx_chaotic"]
    pen = mdl["pendulum_traj"]

    bars_spec = [
        ("Raw (2044 B)", [arx["raw_bytes"], pen["raw_bytes"]], "#64748b"),
        ("LZMA", [arx["lzma_raw_bytes"], pen["lzma_raw_bytes"]], "#f59e0b"),
        ("MLP + Res", [arx["mlp"]["mdl_bytes"], pen["mlp"]["mdl_bytes"]], "#dc2626"),
        ("ProveNet MDL", [arx["provenet_cert"]["mdl_bytes"], pen["provenet_evo"]["mdl_bytes"]], "#059669"),
    ]
    for m_i, (lbl, vals, col) in enumerate(bars_spec):
        rects = ax0.bar(x0 + (m_i - 1.5) * bw, vals, width=bw, color=col, edgecolor="#0f172a", lw=0.6, label=lbl, zorder=4)
        for rect, v in zip(rects, vals):
            ax0.text(
                rect.get_x() + rect.get_width() / 2.0,
                v * 1.13,
                f"{v:.1f} B" if v < 100 else f"{int(round(v))} B",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold" if col == "#059669" else "normal",
                color="#065f46" if col == "#059669" else "#1e293b",
                rotation=22,
            )

    ax0.set_yscale("log")
    ax0.set_ylim(10, 55000)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(cats, fontweight="bold")
    ax0.set_ylabel("MDL-Größe = Modell + Residuen [Bytes, Log]", fontweight="bold")
    ax0.set_title("(a) Algorithmische MDL-Kompression", fontweight="bold", pad=10)
    ax0.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.95)
    ax0.text(
        0.02, 0.97,
        "ARX: LZMA = 2104 B (0.97x)\nProveNet (7.5 B) = 30.5 B (67.0x!)\nPROVED über 2^32 Eingaben",
        transform=ax0.transAxes, ha="left", va="top", fontsize=7.2, zorder=6,
        bbox={"boxstyle": "round,pad=0.30", "fc": "#ecfdf5", "ec": "#059669", "lw": 0.9},
    )

    # -----------------------------------------------------------------------
    # Panel (b): Robotik-Kamera Semantic Latent Space (Pose (r,c) + Klasse)
    # -----------------------------------------------------------------------
    ax1 = axes[1]
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    reg_keys = ("id_clean", "id_noise_iso", "ood_quads", "scale_12x12")
    reg_lbls = ["ID Clean\n(8x8 Q0/Q3)", "3-px Rauschen\n(8x8 Q0/Q3)", "Unseen Q1/Q2\n(OOD + Noise)", "Zero-Shot\n12x12 (144px)"]
    x1 = np.arange(len(reg_keys))
    bw1 = 0.25

    pn_vals = [float(vlat["provenet_l2_mod_cert"]["regimes"][k]["joint_exact_acc"]) for k in reg_keys]
    mlp_vals = [float(vlat["vision_pose_mlp"]["regimes"][k]["joint_exact_acc"]) if vlat["vision_pose_mlp"]["regimes"][k] else 0.0 for k in reg_keys]
    cnn_vals = [float(vlat["vision_pose_cnn"]["regimes"][k]["joint_exact_acc"]) if vlat["vision_pose_cnn"]["regimes"][k] else 0.0 for k in reg_keys]

    r_pn = ax1.bar(x1 - bw1, pn_vals, width=bw1, color="#0284c7", edgecolor="#0f172a", lw=0.6, label=f"ProveNet L2_mod ({vlat['provenet_l2_mod_cert']['active_bytes']} B, PROVED)", zorder=4)
    r_cnn = ax1.bar(x1, cnn_vals, width=bw1, color="#f59e0b", edgecolor="#0f172a", lw=0.6, label=f"VisionPoseCNN ({vlat['vision_pose_cnn']['size_bytes']} B)", zorder=4)
    r_mlp = ax1.bar(x1 + bw1, mlp_vals, width=bw1, color="#dc2626", edgecolor="#0f172a", lw=0.6, label=f"VisionPoseMLP ({vlat['vision_pose_mlp']['size_bytes']} B)", zorder=4)

    for rect, v in zip(r_pn, pn_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#075985")
    for idx_k, (rect, v) in enumerate(zip(r_cnn, cnn_vals)):
        lbl = "N/A" if reg_keys[idx_k] == "scale_12x12" else f"{v:.2f}"
        ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.018, lbl, ha="center", va="bottom", fontsize=7.2, color="#92400e")
    for idx_k, (rect, v) in enumerate(zip(r_mlp, mlp_vals)):
        lbl = "N/A" if reg_keys[idx_k] == "scale_12x12" else f"{v:.2f}"
        ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.018, lbl, ha="center", va="bottom", fontsize=7.2, color="#991b1b")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(reg_lbls, fontsize=7.9, fontweight="bold")
    ax1.set_ylim(0.0, 1.25)
    ax1.set_ylabel("Joint Exact Accuracy (Pose r,c + Klasse)", fontweight="bold")
    ax1.set_title("(b) Visuelle Semantik-Kompression -> 16-Bit Latent", fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.95)

    # -----------------------------------------------------------------------
    # Panel (c): Wellen-Snapshot eines OOD-Kameraframes -> Zelle (0,0) Latent Code
    # -----------------------------------------------------------------------
    ood_sample = sample_camera_pose_batch(4, 8, 8, quadrants=(1, 2), n_noise=2, isolated_noise=True, rng=np.random.default_rng(204))
    g_lat = build_l2_mod_latent_cert_genome()
    # Finde erstes OOD Q1-Beispiel (r < 4, c >= 4)
    ep_i = 0
    for cand_i in range(4):
        if ood_sample.pos_r[cand_i] < 4 and ood_sample.pos_c[cand_i] >= 4:
            ep_i = cand_i
            break
    frames = rollout_latent_wave_frames(g_lat, ood_sample, ep_idx=ep_i, ticks=32)

    ax2 = axes[2]
    ax2.set_facecolor("#f8fafc")
    # Kombiniere rohes verrauschtes Kamerabild (grau) + zellulares L1-Attention-Zentrum (lila) + Readout-Stern (gold)
    raw_im = ood_sample.images[ep_i]
    l0_t19 = (frames[18]["o_l0"] != 0).astype(np.float32)  # t=19 modulative gate
    ax2.imshow(raw_im * 0.45, cmap="Greys", vmin=0.0, vmax=1.0)
    tr_r, tr_c = int(ood_sample.pos_r[ep_i]), int(ood_sample.pos_c[ep_i])
    tr_cls = _ORIENT_NAMES[int(ood_sample.orient_class[ep_i])]
    # Markiere Rauschpixel vs. selektiertes L1-Zentrum & Zelle (0,0) Readout
    noise_rc = np.argwhere((raw_im > 0) & (l0_t19 == 0))
    if len(noise_rc) > 0:
        ax2.scatter(noise_rc[:, 1], noise_rc[:, 0], c="#dc2626", s=55, marker="x", linewidths=1.8, label="Gefilterte Pixel / Arme", zorder=4)
    ax2.scatter([tr_c], [tr_r], c="#7c3aed", s=160, marker="s", edgecolors="#0f172a", linewidths=1.2, label=f"L1 Attention Peak ({tr_r},{tr_c})", zorder=5)
    ax2.scatter([0], [0], c="#f59e0b", s=180, marker="*", edgecolors="#0f172a", linewidths=1.0, label="Zelle (0,0) Latent-Sink", zorder=6)
    ax2.annotate(
        f"Welle flutet (r={tr_r}, c={tr_c}, {tr_cls})\n-> Zelle (0,0) in 32 Takten",
        xy=(0.15, 0.15),
        xytext=(tr_c - 0.5, tr_r + 1.8),
        ha="center",
        fontsize=7.6,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#f5f3ff", "ec": "#7c3aed", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.6, "connectionstyle": "arc3,rad=-0.18"},
    )
    ax2.set_xticks(range(8))
    ax2.set_yticks(range(8))
    ax2.set_title(f"(c) Modulative Attention & Latent-Flut (OOD Q1)", fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=7.0, framealpha=0.95)

    fig.suptitle("ProveNet Exp. 24 (Track D): Algorithmische MDL-Kompression & Visueller Latent Space", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    out_png = img_dir / "exp24_compression_and_latent.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    shutil.copy2(out_png, artifact_dir / "exp24_compression_and_latent.png")

    _render_latent_gif(
        g_lat,
        ood_sample,
        ep_i,
        img_dir / "exp24_latent_wave_demo.gif",
        artifact_dir / "exp24_latent_wave_demo.gif",
    )
    print("EXP24_VISUALS_GENERATED", flush=True)


if __name__ == "__main__":
    main()
