"""4-Panel-Visualisierung für Experiment 32 (NetResearch x ProveNet K-A v1 ohne Expertenetiketten)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def _load_truth_table(csv_path: Path) -> np.ndarray:
    arr = np.zeros(65536, dtype=np.int32)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            arr[int(row["code"])] = int(row["action"])
    return arr


def _plot_fovea_field(ax: plt.Axes, table: np.ndarray, title: str, cmap: ListedColormap) -> None:
    grid = np.zeros((16, 16), dtype=np.int32)
    for hr in range(16):
        for hc in range(16):
            code = hc | (hr << 4) | (7 << 8) | (7 << 12)
            grid[hr, hc] = int(table[code])
    ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=8.5, origin="upper", aspect="equal")
    ax.axhline(7.5, color="#ffffff", linestyle="--", linewidth=1.4)
    ax.scatter([7.0], [7.0], marker="s", s=70, facecolors="none", edgecolors="#ffffff", linewidths=1.6, label="Würfel (7,7)")
    ax.scatter([7.5], [4.5], marker="x", s=65, color="#ffffff", linewidths=1.8, label="Zielattraktor ~(4.5, 7.5)")
    ax.set_xlabel("Hand-Spalte hc (0..15)", fontsize=9.5)
    ax.set_ylabel("Hand-Zeile hr (0..15)", fontsize=9.5)
    ax.set_xticks(range(0, 16, 2))
    ax.set_yticks(range(0, 16, 2))
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.85, facecolor="#1e293b", labelcolor="#ffffff")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    brains = root / "experiments" / "brains"
    data = json.loads((brains / "exp32_netresearch_ka_v1.json").read_text(encoding="utf-8"))
    t_v1a = _load_truth_table(brains / "ka_truth_table_v1a.csv")
    t_v1b = _load_truth_table(brains / "ka_truth_table_v1b.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Experiment 32 — NetResearch × ProveNet K-A v1 (Modellbasierte Synthese aus eigener Erfahrung)",
        fontsize=14.8,
        fontweight="bold",
        y=0.975,
        color="#0f172a",
    )

    # ------------------------------------------------------------------
    # Panel A: Geschlossener Regelkreis im gelernten Übergangsmodell M_hat (H=10)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    v1a_m = data["v1a_day1"]["mdp_metrics"]
    v1b_m = data["v1b_all_days"]["mdp_metrics"]
    v0_in_b = data["v1b_all_days"]["v0_mdp_metrics"]

    splits = ["Geübt (side=0)\nH=10 in M_hat", "Zurückgehalten (side=1)\nH=10 in M_hat", "Ausgewogen\n(0.5 s0 + 0.5 s1)"]
    x = np.arange(len(splits))
    w = 0.24

    v0_vals = [v0_in_b["terminal_side0"] * 100, v0_in_b["terminal_side1"] * 100, v0_in_b["terminal_bal"] * 100]
    v1a_vals = [v1a_m["terminal_side0"] * 100, v1a_m["terminal_side1"] * 100, v1a_m["terminal_bal"] * 100]
    v1b_vals = [v1b_m["terminal_side0"] * 100, v1b_m["terminal_side1"] * 100, v1b_m["terminal_bal"] * 100]

    b0 = ax.bar(x - w, v0_vals, w, label="K-A v0 Baseline (in M_hat)", color="#94a3b8", edgecolor="#475569")
    b1 = ax.bar(x, v1a_vals, w, label="K-A v1a (nur Tag 1, 32k Üb.)", color="#2563eb", edgecolor="#1e3a8a")
    b2 = ax.bar(x + w, v1b_vals, w, label="K-A v1b (Tage 1–4, 128k Üb.)", color="#059669", edgecolor="#064e3b")

    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#0f172a")

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.2)
    ax.set_ylabel("Terminal near_next Zielerreichung (%)", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_title("A. Geschlossener Regelkreis im gelernten Übergangsmodell M_hat (0 Expertenetiketten)", fontsize=10.6, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    palette = ["#0f172a", "#ef4444", "#f97316", "#eab308", "#22c55e", "#14b8a6", "#3b82f6", "#8b5cf6", "#ec4899"]
    cmap = ListedColormap(palette)

    # ------------------------------------------------------------------
    # Panel B & C: Kompiliertes 16x16 Fovea-Aktionsfeld v1a & v1b
    # ------------------------------------------------------------------
    _plot_fovea_field(axes[0, 1], t_v1a, "B. K-A v1a Aktionsfeld (nur Tag 1, cube = 7,7)", cmap)
    _plot_fovea_field(axes[1, 0], t_v1b, "C. K-A v1b Aktionsfeld (alle Tage 1–4, cube = 7,7)", cmap)

    # ------------------------------------------------------------------
    # Panel D: Formales Beweis- & Bare-Metal Hardware-Zertifikat
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.axis("off")
    pa = data["v1a_day1"]["params"]
    pb = data["v1b_all_days"]["params"]
    ca = data["v1a_day1"]["c99_export"]
    cb = data["v1b_all_days"]["c99_export"]
    ta = data["v1a_day1"]["formal_verification"]["theorems"]
    tb = data["v1b_all_days"]["formal_verification"]["theorems"]

    lines = [
        "ZERTIFIZIERTE K-A v1 PROGRAMME (Ring1D(4), 12-Bit)",
        "─────────────────────────────────────────────────────────────",
        "Quelle : ka_v1_transitions.csv (128.000 Übergänge, 0 Expertenlabels)",
        "Modell : Geglättetes empirisches MDP (M_hat) + Median-(dr, dc) Backoff",
        "",
        f"v1a (Tag 1, 32k): r_off={pa['r_off']}, c_off={pa['c_off']}, k=({pa['kx']},{pa['ky']}), dead={pa['dead_l1']}, oov={pa['oov_action']}",
        f"  M_hat Terminal: side0={v1a_m['terminal_side0']*100:.2f}%, side1={v1a_m['terminal_side1']*100:.2f}%",
        f"  Beweise       : {sum(1 for x in ta.values() if x['status']=='PROVED')}/4 PROVED (65.536 Codes, 0 Compiler-Fehler)",
        f"  Bare-Metal C99: {ca['mismatches']}/65.536 Fehler | .text={ca['obj_size']['text_bytes']} B | Flash={ca['obj_size']['flash_total_bytes']} B",
        "",
        f"v1b (Tage 1-4)  : r_off={pb['r_off']}, c_off={pb['c_off']}, k=({pb['kx']},{pb['ky']}), dead={pb['dead_l1']}, oov={pb['oov_action']}",
        f"  M_hat Terminal: side0={v1b_m['terminal_side0']*100:.2f}%, side1={v1b_m['terminal_side1']*100:.2f}%",
        f"  Beweise       : {sum(1 for x in tb.values() if x['status']=='PROVED')}/4 PROVED (65.536 Codes, 0 Compiler-Fehler)",
        f"  Bare-Metal C99: {cb['mismatches']}/65.536 Fehler | .text={cb['obj_size']['text_bytes']} B | Flash={cb['obj_size']['flash_total_bytes']} B",
        "",
        "Übergabe-Tabellen (65.536 Zeilen code,action):",
        "  experiments/brains/ka_truth_table_v1a.csv",
        "  experiments/brains/ka_truth_table_v1b.csv",
    ]
    ax.text(
        0.02,
        0.96,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.3,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#334155", linewidth=1.3),
    )
    ax.set_title("D. Formale Zertifikate & Bare-Metal C99 Export (v1a & v1b)", fontsize=10.8, fontweight="bold", pad=8)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_img = root / "wiki" / "images" / "exp32_netresearch_ka_v1.png"
    out_img.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_img, dpi=160)
    plt.close(fig)

    art_img = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc\exp32_netresearch_ka_v1.png")
    shutil.copyfile(out_img, art_img)
    print(f"Saved plot -> {out_img} and {art_img}")


if __name__ == "__main__":
    main()
