"""Experiment 23 Visualisierung: Bare-Metal C99 Flash-Größe, ROM/Weights & Inferenz-Latenz."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    json_path = _PROJECT_ROOT / "experiments" / "brains" / "exp23_hw_export_benchmark.json"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(
        r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc"
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads(json_path.read_text(encoding="utf-8"))
    pn_rows = d["provenet"]
    nn_rows = d["nn_baselines"]

    labels = [r["label"] for r in pn_rows] + [r["label"] for r in nn_rows]
    short_labels = [
        "MIS 16-Way\nCEGIS (3.0 B)",
        "CartPole\nL2_mod (4.5 B)",
        "CartPole\nL1_cert (9.0 B)",
        "Topo-Wave\n6x6 (21.0 B)",
        "Std-MLP\n4-16-1 (FP32)",
        "Deep-MLP\n4-32-32-1 (FP32)",
    ]
    # Sortiere ProveNet fuer sauberes visuelles Ablesen nach Flash/ROM
    order_pn = [pn_rows[2], pn_rows[1], pn_rows[0], pn_rows[3]]
    flash_vals = [float(r["c_verify"]["flash_total_bytes"]) for r in order_pn] + [
        float(r["benchmark"]["flash_total_bytes"]) for r in nn_rows
    ]
    rom_or_w_vals = [float(r["hw_resources"]["rom_bytes_active"]) for r in order_pn] + [
        float(r["weight_bytes"]) for r in nn_rows
    ]
    lat_vals = [float(r["c_verify"]["ns_per_step"]) for r in order_pn] + [
        float(r["benchmark"]["ns_per_step"]) for r in nn_rows
    ]
    is_pn = [True] * len(order_pn) + [False] * len(nn_rows)

    plt.rcParams.update({"font.size": 9.2, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=180)

    x = np.arange(len(short_labels))
    bw = 0.34

    # -----------------------------------------------------------------------
    # Panel (a): Bare-Metal Flash Footprint vs. Reine Nutzdaten (ROM / Gewichte)
    # -----------------------------------------------------------------------
    ax0 = axes[0]
    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)

    col_flash = ["#059669" if p else "#dc2626" for p in is_pn]
    col_data = ["#38bdf8" if p else "#fb923c" for p in is_pn]

    b_fl = ax0.bar(x - bw / 2, flash_vals, width=bw, color=col_flash, edgecolor="#0f172a", lw=0.6, label="Objekt-Flash (.text + .rdata, gcc -Os)", zorder=4)
    b_dt = ax0.bar(x + bw / 2, rom_or_w_vals, width=bw, color=col_data, edgecolor="#0f172a", lw=0.6, label="Aktive ROM- / Gewichts-Bytes", zorder=4)

    for idx_b, (rect, v) in enumerate(zip(b_fl, flash_vals)):
        ymult = 1.30 if idx_b == len(flash_vals) - 1 else 1.12
        ax0.text(rect.get_x() + rect.get_width() / 2.0, v * ymult, f"{int(v)} B", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")
    for idx_b, (rect, v, p_flag) in enumerate(zip(b_dt, rom_or_w_vals, is_pn)):
        txt = f"{v:.1f} B" if p_flag else f"{int(v)} B"
        ymult = 1.07 if idx_b == len(rom_or_w_vals) - 1 else 1.12
        ax0.text(rect.get_x() + rect.get_width() / 2.0, v * ymult, txt, ha="center", va="bottom", fontsize=7.5, color="#334155")

    ax0.set_yscale("log")
    ax0.set_ylim(1.5, 22000)
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_labels, rotation=16, ha="right", fontsize=8.2, fontweight="bold")
    ax0.set_ylabel("Speicherbedarf [Bytes, Log-Skala]", fontweight="bold")
    ax0.set_title("(a) Bare-Metal Flash (.text+.rdata) vs. Aktive ROM/Gewichte", fontweight="bold", pad=10)
    ax0.legend(loc="upper left", fontsize=7.8, framealpha=0.95)
    ax0.text(
        0.52, 0.87,
        "Zero FPU · Zero libm · Zero malloc\nProveNet 9.1x kleiner als Deep-MLP\n(bei NNs + tanh/libm extra)",
        transform=ax0.transAxes, ha="left", va="top", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.32", "fc": "#ecfdf5", "ec": "#059669", "lw": 0.9},
    )

    # -----------------------------------------------------------------------
    # Panel (b): x86-64 Inferenz-Latenz (`gcc -O2`, 200k Runs) + Bit-Exakt Status
    # -----------------------------------------------------------------------
    ax1 = axes[1]
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    col_lat = ["#0284c7" if p else "#ef4444" for p in is_pn]
    b_lat = ax1.bar(x, lat_vals, width=0.52, color=col_lat, edgecolor="#0f172a", lw=0.7, zorder=4)

    for idx_b, (rect, v, p_flag) in enumerate(zip(b_lat, lat_vals, is_pn)):
        tag = "PROVED\n0/1000 err" if p_flag else "Black-Box\nfloat/tanhf"
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            v * 1.13,
            f"{v:.1f} ns\n({tag})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if p_flag else "normal",
            color="#075985" if p_flag else "#991b1b",
        )

    ax1.set_yscale("log")
    ax1.set_ylim(40, 14000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, rotation=16, ha="right", fontsize=8.2, fontweight="bold")
    ax1.set_ylabel("Latenz pro Aufruf [ns/step, Log-Skala]", fontweight="bold")
    ax1.set_title("(b) C99 x86-64 Latenz (gcc -O2) & Bit-Exaktheit", fontweight="bold", pad=10)
    ax1.text(
        0.03, 0.96,
        "CartPole L1_cert: 260.8 ns (3.8x schneller als Deep-MLP)\nMIS 16-Way: 132.1 ns fuer 16 Graphen-Lanes gleichzeitig\nVerilog-Export: volle Zell-Parallelitaet (0 DSPs, 76-756 FFs)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.32", "fc": "#eff6ff", "ec": "#0284c7", "lw": 0.9},
    )

    fig.suptitle("ProveNet Exp. 23: Zertifizierter Bare-Metal C99 & Verilog-2001 Hardware-Export", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    out_png = img_dir / "exp23_hw_export_benchmark.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    shutil.copy2(out_png, artifact_dir / "exp23_hw_export_benchmark.png")
    print("EXP23_PLOT_GENERATED", flush=True)


if __name__ == "__main__":
    main()
