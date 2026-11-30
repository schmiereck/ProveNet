"""Experiment 21 Visualisierung: Layer-Tiefe L1..L3, Bootstrap & Modulative Multi-ROM-Hierarchie."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    json_path = _PROJECT_ROOT / "experiments" / "brains" / "exp21_architecture_levers.json"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    rows = data["results"]
    prov_map = {r["name"]: r for r in data.get("provability", [])}

    names = [r["name"] for r in rows]
    metrics = (
        ("sum2_eq_test", "sum2_eq (Test400)", "#0284c7"),
        ("tmaze_test_succ", "tmaze_mem (Test200)", "#059669"),
        ("cartpole_ood", "cartpole_full (OOD)", "#d97706"),
        ("blind_id", "cartpole_blind (ID)", "#9333ea"),
    )

    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=180)

    # Panel (a): Gruppierte Balken ueber die 7 Architekturen x 4 Aufgaben
    ax0 = axes[0]
    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)
    x = np.arange(len(names))
    bw = 0.19
    for m_i, (key, lbl, col) in enumerate(metrics):
        vals = [float(r[key]) for r in rows]
        xs = x + (m_i - 1.5) * bw
        bars = ax0.bar(xs, vals, width=bw, color=col, edgecolor="#0f172a", linewidth=0.5, label=lbl, zorder=4)
        for rect, v in zip(bars, vals):
            ax0.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
                color="#0f172a",
            )
    ax0.set_xticks(x)
    ax0.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5, fontweight="bold")
    ax0.set_ylim(0.0, 1.24)
    ax0.set_ylabel("Test-Leistung [0..1]", fontweight="bold")
    ax0.set_title("(a) Benchmark-Vergleich: L1..L3, Bootstrap & Modulative Multi-ROM", fontweight="bold", pad=10)
    ax0.legend(loc="upper left", fontsize=7.6, framealpha=0.95, ncol=2)

    # Panel (b): Mean-Score vs ROM-Groesse + AIG-Beweiskomplexitaet (gates)
    ax1 = axes[1]
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, linestyle="--", alpha=0.35)
    for idx_r, r in enumerate(rows):
        nm = str(r["name"])
        rb = float(r["rom_bytes"])
        ms = float(r["mean_score"])
        cm = str(r["coupling_mode"])
        col = "#9333ea" if cm == "modulative" else ("#059669" if r["boot"] else "#0284c7")
        mk = "s" if cm == "modulative" else ("*" if nm == "L1_op" else ("^" if r["boot"] else "o"))
        sz = 200 if mk == "*" else 110
        ax1.scatter(rb + (idx_r - 3) * 0.9 if rb == 24.0 else rb, ms, color=col, marker=mk, s=sz, edgecolors="#0f172a", linewidths=0.8, zorder=5)

        p_info = prov_map.get(nm)
        gate_str = f" | {p_info['thm1_gates']}G" if p_info else ""
        x_pt = rb + (idx_r - 3) * 0.9 if rb == 24.0 else rb
        # Saubere getrennte Offsets je Modell
        offs = {
            "L1_op": (12, 18),
            "L2_op_raw": (-14, -48),
            "L2_op_boot": (26, 28),
            "L3_op_raw": (36, -34),
            "L3_op_boot": (42, -2),
            "L2_mod": (-32, 22),
            "L3_mod": (-78, -36),
        }
        dx_o, dy_o = offs.get(nm, (8, 4))
        ax1.annotate(
            f"{nm} ({rb:.0f} B{gate_str})\nMean={ms:.3f}",
            (x_pt, ms),
            xytext=(dx_o, dy_o),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if nm in ("L1_op", "L2_mod", "L3_mod") else "normal",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.7},
        )
    ax1.set_xlim(14.0, 82.0)
    ax1.set_ylim(-0.02, 0.92)
    ax1.set_xlabel("Gesamt-ROM-Speicher [Bytes] (Single-Top 24 B vs. Multi-ROM 48/72 B)", fontweight="bold")
    ax1.set_ylabel("Mittlerer Score ueber alle 4 Aufgaben", fontweight="bold")
    ax1.set_title("(b) Multi-ROM vs. Single-Top-ROM & AIG-Gatterzahl (CartPole)", fontweight="bold", pad=10)

    fig.suptitle("ProveNet Exp. 21: Architektur-Hebel (Tiefe, Bootstrap & Modulative Hierarchie)", fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    out_png = img_dir / "exp21_architecture_levers.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    shutil.copy2(out_png, artifact_dir / "exp21_architecture_levers.png")
    print("EXP21_PLOT_GENERATED", flush=True)


if __name__ == "__main__":
    main()
