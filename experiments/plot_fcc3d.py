"""Experiment 26 Visualisierung: 3D-FCC Topologie, 14-Bit ISA & 3D Latent-Wellen-GIF."""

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

from src.fcc_tasks import (
    _FCC_CLS_NAMES,
    build_l2_mod_fcc_latent_cert_genome,
    decode_fcc_latent_words,
    rollout_fcc_wave_frames,
)


def _render_fcc_wave_gif(out_gif: Path, artifact_gif: Path) -> None:
    """3D-Scatter-Animation der verrauschten 3D-FCC-Szene -> Attention-Gate -> 3D-Wellenflutung."""
    g_lat = build_l2_mod_fcc_latent_cert_genome()
    ro = rollout_fcc_wave_frames(
        g_lat, nx=6, center_xyz=(4, 3, 3), orient_cls=6, n_noise=3, ticks=105, seed=77
    )
    topo = ro["topo"]
    coords = topo.coords
    vox_on = ro["voxels"] > 0.5
    frames = ro["frames"]

    # Wichtige Takte: 1..42 (6 Achsen), 43..48 (Attention-Gate), Wellenflutung bis 105
    show_ticks = [1, 7, 14, 21, 28, 35, 42, 44, 45, 46, 47, 52, 58, 65, 75, 85, 95, 105]
    pil_frames: list[Image.Image] = []

    for t_num in show_ticks:
        fr = frames[t_num - 1]
        o0 = fr["o_l0"]
        o1 = fr["o_l1"]
        act0 = o0 != 0
        px, py, pz, pcls = decode_fcc_latent_words(o0[:1], o1[:1])
        cls_txt = _FCC_CLS_NAMES[int(pcls[0])] if int(pcls[0]) >= 0 else "---"

        fig = plt.figure(figsize=(10.4, 4.4), dpi=115)
        ax_in = fig.add_subplot(1, 2, 1, projection="3d")
        ax_w = fig.add_subplot(1, 2, 2, projection="3d")

        # Links: 3D-Eingangsvoxel + Ursprung (0,0,0)
        on_pts = coords[vox_on]
        ax_in.scatter(on_pts[:, 0], on_pts[:, 1], on_pts[:, 2], c="#2563eb", s=65, depthshade=True, label="Eingang ON (Cluster13 + 3 Noise)")
        cx, cy, cz = ro["center"]
        ax_in.scatter([cx], [cy], [cz], c="#dc2626", s=130, marker="*", label=f"Zentrum ({cx},{cy},{cz})")
        ax_in.scatter([0], [0], [0], c="#f59e0b", s=110, marker="D", label="Readout (0,0,0)")
        ax_in.set_title("3D-FCC Eingang (6x6x6 = 108 Voxel)\nFCC_Cluster13 + 3 Rauschvoxel", fontsize=8.8, fontweight="bold")

        # Rechts: L0 Zustandswelle
        if np.any(act0):
            w_pts = coords[act0]
            ax_w.scatter(w_pts[:, 0], w_pts[:, 1], w_pts[:, 2], c="#059669", s=70, alpha=0.82, depthshade=True, label=f"L0 aktiv ({int(act0.sum())}/108)")
        ax_w.scatter([0], [0], [0], c="#f59e0b", s=120, marker="D", edgecolors="#0f172a", label="Zelle 0")
        ok = (int(px[0]) == cx and int(py[0]) == cy and int(pz[0]) == cz and int(pcls[0]) == ro["orient_cls"])
        phase_lbl = "6-Achsen-Scan" if t_num <= 45 else ("Attention Gate!" if t_num <= 48 else "12-Nachbar-3D-Flut")
        ax_w.set_title(
            f"t={t_num} ({phase_lbl})\nLatent(0)=({int(px[0])},{int(py[0])},{int(pz[0])}) {cls_txt}",
            fontsize=8.8, fontweight="bold", color="#059669" if ok else "#0f172a",
        )

        for ax in (ax_in, ax_w):
            ax.set_xlim(-0.3, 5.3)
            ax.set_ylim(-0.3, 5.3)
            ax.set_zlim(-0.3, 5.3)
            ax.set_xlabel("x", fontsize=7.5)
            ax.set_ylabel("y", fontsize=7.5)
            ax.set_zlabel("z", fontsize=7.5)
            ax.tick_params(labelsize=6.8)
            ax.view_init(elev=22, azim=35 + t_num * 0.4)
            ax.legend(loc="upper left", fontsize=6.6)

        fig.suptitle(f"Experiment 26: 14-Bit 3D-FCC L2_mod Latent Encoder | Tick {t_num}/105", fontsize=10.2, fontweight="bold")
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_frames.append(Image.fromarray(buf))
        plt.close(fig)

    durations = [320] * (len(pil_frames) - 1) + [1600]
    pil_frames[0].save(out_gif, save_all=True, append_images=pil_frames[1:], duration=durations, loop=0)
    shutil.copy2(out_gif, artifact_gif)


def main() -> None:
    json_path = _PROJECT_ROOT / "experiments" / "brains" / "exp26_fcc3d.json"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads(json_path.read_text(encoding="utf-8"))
    ws = d["wave_scaling"]
    lat = d["latent_3d"]
    hw = d["hardware_export"]

    plt.rcParams.update({"font.size": 8.9, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=180)
    ax0, ax1, ax2 = axes

    # Panel (a): 3D-FCC Wave Scaling
    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)
    grid_keys = ["4x4x4", "6x6x6", "8x8x8"]
    grid_lbls = [f"{k}\n({int(ws['regimes'][k]['num_cells'])} Zellen)" for k in grid_keys]
    accs = [ws["regimes"][k]["acc"] * 100.0 for k in grid_keys]
    bars = ax0.bar(np.arange(len(grid_keys)), accs, width=0.48, color="#0284c7", edgecolor="#0f172a")
    for b in bars:
        hv = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2.0, hv + 1.8, f"{hv:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax0.set_xticks(np.arange(len(grid_keys)))
    ax0.set_xticklabels(grid_lbls)
    ax0.set_ylim(0, 118)
    ax0.set_ylabel("3D BFS-Übereinstimmung (%)")
    ax0.set_title(f"(a) 3D-FCC Hindernis-Welle ({ws['active_words']}W = {ws['active_bytes_14bit']:.1f} B)\n12 Nachbarn + 13/13 PROVED", fontweight="bold")

    # Panel (b): 3D Semantic Latent Encoder vs. 3D-MLP
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    r_keys = ["id_clean", "id_noisy3", "ood_octants", "zs_8x8x8"]
    r_lbls = ["ID Clean\n(6x6x6)", "ID Noise-3\n(6x6x6)", "OOD Oktanten\n(6x6x6)", "Zero-Shot\n(8x8x8)"]
    x1 = np.arange(len(r_keys))
    bw = 0.34
    pn_vals = [lat["provenet_regimes"][k]["joint_exact_acc"] * 100.0 for k in r_keys]
    mlp_vals = [
        lat["mlp_3d"]["regimes"][k]["joint_exact_acc"] * 100.0 if k in lat["mlp_3d"]["regimes"] else 0.0
        for k in r_keys
    ]
    b_pn = ax1.bar(x1 - 0.19, pn_vals, width=0.33, color="#059669", label=f"ProveNet 14-Bit L2_mod ({lat['active_bytes_14bit']:.1f} B)")
    b_mlp = ax1.bar(x1 + 0.19, mlp_vals, width=0.33, color="#f97316", label=f"VisionPose3DMLP ({lat['mlp_3d']['size_bytes']/1024:.1f} KB)")
    for b in b_pn:
        hv = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, hv + 1.8, f"{hv:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for idx_b, b in enumerate(b_mlp):
        hv = b.get_height()
        txt = "N/A" if r_keys[idx_b] == "zs_8x8x8" else f"{hv:.0f}%" if hv >= 99.5 else f"{hv:.1f}%"
        ax1.text(b.get_x() + b.get_width() / 2.0, hv + 1.8, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9a3412")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(r_lbls, fontsize=8.0)
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Joint Exact (x,y,z + 7 Klassen) (%)")
    ax1.set_title("(b) 3D-FCC Semantik-Latent vs. 3D-MLP", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.5)

    # Panel (c): Formal & 14-Bit Hardware Zusammenfassung
    ax2.axis("off")
    c99 = hw["c99"]
    lines = [
        "EXPERIMENT 26 — 3D-FCC & 14-BIT ISA ZERTIFIKAT",
        "─" * 52,
        "Topologie: FCCGrid3D (12 Nachbarn, N0..N11 reziprok)",
        "ISA:       14-Bit Wortbreite (4-Bit src_a/src_b, +14/15 total)",
        "  • 100% Rückwärtskompatibel mit 12-Bit (79+ Tests)",
        "─" * 52,
        f"1) 3D-FCC Hindernis-Welle: {ws['active_words']}W ({ws['active_bytes_14bit']:.2f} B)",
        "   • Zero-Shot 4^3 -> 6^3 -> 8^3: 100.0% exakt",
        "   • Formal: Wall-Isolation + 12 Richtungen PROVED",
        f"2) 3D-FCC Latent Encoder:  {lat['active_words']}W ({lat['active_bytes_14bit']:.2f} B)",
        "   • Thm-FCC-1: 3D-Noise-Auslöschung PROVED (512 Posen)",
        "   • Thm-FCC-2: 7/7 3D-Klassen PROVED (tier1_aig_const)",
        "─" * 52,
        "14-Bit Bare-Metal C99 (FCCGrid3D 6x6x6, gcc -Werror):",
        f"   • Flash (-Os): {c99['flash_total_bytes']} B ({c99['text_bytes']}B + {c99['rodata_bytes']}B)",
        f"   • Bit-Fehler:  {c99['mismatches']}/{c99['vectors_checked']} | Latenz: {c99['ns_per_step']/1000:.1f} us/Frame",
        f"   • FPGA Verilog: 0 DSPs / 0 FPU (~{hw['hw_resources']['est_lut4_total']} LUT4)",
    ]
    ax2.text(
        0.02, 0.96, "\n".join(lines),
        transform=ax2.transAxes, va="top", ha="left",
        fontfamily="monospace", fontsize=7.9, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f1f5f9", edgecolor="#334155", linewidth=1.0),
    )
    ax2.set_title("(c) 14-Bit 3D-FCC Spezifikation & Hardware-Export", fontweight="bold")

    fig.suptitle(
        "Experiment 26: Natives 3D-FCC Gitter (12 Nachbarn) & 14-Bit ISA-Erweiterung",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_png = img_dir / "exp26_fcc3d_benchmark.png"
    fig.savefig(out_png, dpi=180)
    shutil.copy2(out_png, artifact_dir / "exp26_fcc3d_benchmark.png")
    plt.close(fig)

    _render_fcc_wave_gif(img_dir / "exp26_fcc3d_wave_demo.gif", artifact_dir / "exp26_fcc3d_wave_demo.gif")
    print("Plots generated:", out_png, img_dir / "exp26_fcc3d_wave_demo.gif", flush=True)


if __name__ == "__main__":
    main()
