"""4-Panel-Visualisierung für Experiment 30 (NetResearch x ProveNet K-A)."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def _load_truth_table(csv_path: Path) -> np.ndarray:
    arr = np.zeros(65536, dtype=np.int32)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            arr[int(row["code"])] = int(row["action"])
    return arr


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "experiments" / "brains" / "exp30_netresearch_ka.json").read_text(encoding="utf-8"))
    table = _load_truth_table(root / "experiments" / "brains" / "exp30_ka_arm_truth_table.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Experiment 30 — NetResearch × ProveNet Kopplung Stufe A (K-A: Zertifizierter 12-Bit Arm-Servo)",
        fontsize=15,
        fontweight="bold",
        y=0.975,
        color="#0f172a",
    )

    # ------------------------------------------------------------------
    # Panel A: Blinde Test-Genauigkeit (Practised side=0 vs Held side=1)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    splits = ["Geübt\n(side=0)", "Zurückgehalten\n(side=1, blind)", "Gesamt\n(All Test)"]
    x = np.arange(len(splits))
    w = 0.20

    te = data["test_eval"]
    ceil = data["ceiling"]["test"]
    lut_v = [te["Side0_MemorizedLUT"]["acc_practised_side0"] * 100, te["Side0_MemorizedLUT"]["acc_held_side1"] * 100, te["Side0_MemorizedLUT"]["acc_all"] * 100]
    nw_v = [te["ProveNet_NoWarp"]["acc_practised_side0"] * 100, te["ProveNet_NoWarp"]["acc_held_side1"] * 100, te["ProveNet_NoWarp"]["acc_all"] * 100]
    fov_v = [te["ProveNet_Fovea"]["acc_practised_side0"] * 100, te["ProveNet_Fovea"]["acc_held_side1"] * 100, te["ProveNet_Fovea"]["acc_all"] * 100]
    cel_v = [ceil["ceiling_practised"] * 100, ceil["ceiling_held"] * 100, ceil["ceiling_all"] * 100]

    b1 = ax.bar(x - 1.5 * w, lut_v, w, label="Side0-LUT (memorisiert)", color="#94a3b8", edgecolor="#475569", linewidth=0.7)
    b2 = ax.bar(x - 0.5 * w, nw_v, w, label="ProveNet No-Warp (Ablation)", color="#f59e0b", edgecolor="#b45309", linewidth=0.7)
    b3 = ax.bar(x + 0.5 * w, fov_v, w, label="ProveNet Fovea (12-Bit Ring1D(4))", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7)
    b4 = ax.bar(x + 1.5 * w, cel_v, w, label="Bayes-Obergrenze", color="#10b981", alpha=0.35, edgecolor="#047857", linewidth=1.1, hatch="//")

    near1_s1 = te["ProveNet_Fovea"]["near1_held_side1"] * 100
    ax.scatter([1 + 0.5 * w], [near1_s1], marker="*", s=180, color="#dc2626", zorder=6, label="Fovea ±1 Oktant (±45°)")
    ax.annotate(f"{near1_s1:.1f}%\n(±45°)", xy=(1 + 0.5 * w, near1_s1), xytext=(1 + 0.95 * w, near1_s1 - 5.0), fontsize=8.5, fontweight="bold", color="#991b1b")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1e293b")

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.5)
    ax.set_ylabel("Genauigkeit (%)", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_title("A. Blinde Test-Generalisierung (nur aus side=0 synthetisiert)", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: 16x16 Fovea-Aktionsfeld für cube=(7,7) über side=0 & side=1
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    grid = np.zeros((16, 16), dtype=np.int32)
    for hr in range(16):
        for hc in range(16):
            code = hc | (hr << 4) | (7 << 8) | (7 << 12)
            grid[hr, hc] = int(table[code])

    palette = [
        "#0f172a",  # 0: Stay
        "#ef4444",  # 1: 0 deg
        "#f97316",  # 2: 45 deg
        "#eab308",  # 3: 90 deg
        "#22c55e",  # 4: 135 deg
        "#14b8a6",  # 5: 180 deg
        "#3b82f6",  # 6: 225 deg
        "#8b5cf6",  # 7: 270 deg
        "#ec4899",  # 8: 315 deg
    ]
    cmap = ListedColormap(palette)
    im = ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=8.5, origin="upper", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, ticks=list(range(9)), fraction=0.046, pad=0.04)
    cbar.ax.set_yticklabels(["0:Stop", "1:0°", "2:45°", "3:90°", "4:135°", "5:180°", "6:225°", "7:270°", "8:315°"], fontsize=7.8)

    ax.axhline(7.5, color="#ffffff", linestyle="--", linewidth=1.8)
    ax.scatter([7.0], [7.0], marker="s", s=75, facecolors="none", edgecolors="#ffffff", linewidths=1.8, label="Würfel (7,7)")
    ax.scatter([7.5], [4.5], marker="x", s=70, color="#ffffff", linewidths=2.0, label="Parallaxe-Nullpunkt (~7.5, 4.5)")
    ax.text(0.4, 1.0, "side=0 (geübt)", color="#ffffff", fontsize=8.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="#00000088", ec="none"))
    ax.text(0.4, 14.3, "side=1 (blind gehalten)", color="#ffffff", fontsize=8.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="#00000088", ec="none"))

    ax.set_xlabel("Hand-Spalte hc (0..15)", fontsize=10)
    ax.set_ylabel("Hand-Zeile hr (0..15)", fontsize=10)
    ax.set_xticks(range(0, 16, 2))
    ax.set_yticks(range(0, 16, 2))
    ax.set_title("B. Kompiliertes 16×16 Fovea-Aktionsfeld (cube = 7,7)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.85, facecolor="#1e293b", labelcolor="#ffffff")

    # ------------------------------------------------------------------
    # Panel C: Pro-Aktion Genauigkeit auf blindem side=1 (Exact vs +-1)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    pa = te["ProveNet_Fovea"]["per_action_held_side1"]
    active_acts = [a for a in range(9) if pa[str(a)]["count"] > 0]
    x_a = np.arange(len(active_acts))
    exact_v = [pa[str(a)]["exact_acc"] * 100 for a in active_acts]
    near1_v = [pa[str(a)]["near1_acc"] * 100 for a in active_acts]
    cnts_v = [pa[str(a)]["count"] for a in active_acts]

    w_a = 0.34
    b_ex = ax.bar(x_a - w_a / 2, exact_v, w_a, label="Exakte Aktion (%)", color="#2563eb", edgecolor="#1e3a8a")
    b_n1 = ax.bar(x_a + w_a / 2, near1_v, w_a, label="±1 Oktant / ±45° (%)", color="#10b981", edgecolor="#065f46")

    for bar in b_ex:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    for bar in b_n1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

    ax.set_xticks(x_a)
    ax.set_xticklabels([f"Aktion {a}\n(n={c})" for a, c in zip(active_acts, cnts_v)], fontsize=8.8)
    ax.set_ylabel("Genauigkeit auf Held (side=1) (%)", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_title("C. Richtungs-Treue je Aktion auf blindem side=1 Test-Split", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Formales AIG-Zertifikat & Bare-Metal C99 Karte
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.axis("off")
    th = data["formal_verification"]["theorems"]
    ginfo = data["genome"]
    c99 = data["c99_export"]
    unseen = data["blind_protocol"]["test_held_unseen_in_train_side0_share"] * 100
    oov_s1 = te["ProveNet_Fovea"]["oov_share_held_side1"] * 100
    vis_s1 = te["ProveNet_Fovea"]["acc_held_visible_side1"] * 100

    card_lines = [
        "ZERTIFIZIERTES 12-BIT RING1D(4) GEHIRN (K-A)",
        "─────────────────────────────────────────────────────────",
        f"Topologie / ISA : Ring1D(4), L1_het (4 × 1 × {ginfo['fovea_shape'][2]}), {ginfo['fovea_ticks']} Ticks",
        f"Compiler-Check  : {ginfo['fovea_compiler_mismatches']}/65.536 Abweichungen vs. Integer-Spezifikation",
        f"Blind-Protokoll : Synthese NUR auf side=0 ({unseen:.1f}% Held-Codes ungesehen!)",
        f"Sichtbare Held  : {vis_s1:.2f}% exakt (0xFFFF OOV={oov_s1:.2f}%, ±45°={near1_s1:.2f}%)",
        "",
        "FORMALE VERIFIKATION (AIG + SAT über ALLE 65.536 Codes):",
        f"  1. valid_action_range       : {th['valid_action_range']['status']:6s} ({th['valid_action_range']['gates']:4d} Gates, {th['valid_action_range']['time_sec']*1000:5.1f} ms)",
        f"  2. oov_safe_recovery        : {th['oov_safe_recovery']['status']:6s} ({th['oov_safe_recovery']['gates']:4d} Gates, {th['oov_safe_recovery']['time_sec']*1000:5.1f} ms)",
        f"  3. strict_metric_contraction: {th['strict_metric_contraction']['status']:6s} ({th['strict_metric_contraction']['gates']:4d} Gates, {th['strict_metric_contraction']['time_sec']*1000:5.1f} ms)",
        f"  4. exact_geometry_65536     : {th['exact_geometry_65536']['status']:6s} ({th['exact_geometry_65536']['gates']:4d} Gates, {th['exact_geometry_65536']['time_sec']*1000:5.1f} ms)",
        "",
        "BARE-METAL C99 EXPORT (gcc -O2 / -Os -Werror):",
        f"  Bit-Exaktheit : {c99['mismatches']}/65.536 Fehler  |  .text = {c99['obj_size']['text_bytes']} B (Flash {c99['obj_size']['flash_total_bytes']} B)",
        f"  Inferenzzeit  : {c99['ns_per_call']:.1f} ns / Tick-Block ({ginfo['fovea_ticks']} Ticks)",
        "  Übergabe-CSV  : experiments/brains/exp30_ka_arm_truth_table.csv (65.536 Zeilen)",
    ]
    ax.text(
        0.02,
        0.96,
        "\n".join(card_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.6,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#334155", linewidth=1.3),
    )
    ax.set_title("D. Formales Beweis- & Bare-Metal Hardware-Zertifikat", fontsize=11, fontweight="bold", pad=8)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_img = root / "wiki" / "images" / "exp30_netresearch_ka.png"
    out_img.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_img, dpi=160)
    plt.close(fig)

    art_img = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc\exp30_netresearch_ka.png")
    shutil.copyfile(out_img, art_img)
    print(f"Saved plot -> {out_img} and {art_img}")


if __name__ == "__main__":
    main()
