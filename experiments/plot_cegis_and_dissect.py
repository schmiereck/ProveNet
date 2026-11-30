"""Experiment 22 Visualisierung: CEGIS (MIS & CartPole L2_mod) und Multi-ROM-Sezierung (L3_mod)."""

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
    json_path = _PROJECT_ROOT / "experiments" / "brains" / "exp22_cegis_and_dissect.json"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(
        r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc"
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads(json_path.read_text(encoding="utf-8"))
    mis_std = d["mis_cegis"]["standard"]
    mis_ceg = d["mis_cegis"]["cegis"]
    cp_std = d["cartpole_cegis"]["standard"]
    cp_ceg = d["cartpole_cegis"]["cegis"]
    tm_dis = d["dissect_l3_mod"]["tmaze_mem"]
    bl_dis = d["dissect_l3_mod"]["cartpole_blind_vel"]

    plt.rcParams.update({"font.size": 9.0, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2), dpi=180)

    # -----------------------------------------------------------------------
    # Panel (a): MIS 16-Way Scaling (Standard-Evo vs. CEGIS-Evo)
    # -----------------------------------------------------------------------
    ax0 = axes[0]
    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, linestyle="--", alpha=0.35)
    sizes = [10, 20, 40, 80, 160]
    x_pos = np.arange(len(sizes))
    std_vals = [float(mis_std["scaling"][str(n)]["best_mean"]) for n in sizes]
    ceg_vals = [float(mis_ceg["scaling"][str(n)]["best_mean"]) for n in sizes]

    ax0.plot(
        x_pos, std_vals, "o--", color="#dc2626", lw=2.0, ms=7,
        label=f"Standard-Evo ({mis_std['active_bytes']} B, REFUTED)", zorder=4,
    )
    ax0.plot(
        x_pos, ceg_vals, "s-", color="#059669", lw=2.3, ms=7,
        label=f"CEGIS-Evo ({mis_ceg['active_bytes']} B, PROVED @ Gen {mis_ceg['proved_at_gen']})", zorder=5,
    )
    for xi, sv, cv in zip(x_pos, std_vals, ceg_vals):
        ax0.text(xi, cv + 0.020, f"{cv:.3f}", ha="center", va="bottom", fontsize=7.8, color="#065f46", fontweight="bold")
        if xi == 0:
            ax0.text(xi, sv - 0.024, f"{sv:.3f}", ha="center", va="top", fontsize=7.6, color="#991b1b")
        elif xi >= 2:
            ax0.text(xi, sv - 0.024, f"{sv:.3f}", ha="center", va="top", fontsize=7.6, color="#991b1b")

    ax0.annotate(
        "Skalenfalle durch 11 ROBDD-\nGegenbeispiele eliminiert\n(100 % konfliktfreie Lanes)",
        xy=(4, ceg_vals[-1]),
        xytext=(0.15, 0.06),
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#ecfdf5", "ec": "#059669", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.1, "connectionstyle": "arc3,rad=-0.12"},
    )
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels([f"N={n}" for n in sizes], fontweight="bold")
    ax0.set_ylim(-0.08, 0.54)
    ax0.set_ylabel("Valid MIS Fraction (Best-of-16 Lanes)", fontweight="bold")
    ax0.set_title("(a) Track C MIS: CEGIS bricht Skalenfalle", fontweight="bold", pad=10)
    ax0.legend(loc="upper right", fontsize=7.4, framealpha=0.95)

    # -----------------------------------------------------------------------
    # Panel (b): L2_mod CartPole (Standard-Evo vs. CEGIS-Evo)
    # -----------------------------------------------------------------------
    ax1 = axes[1]
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    cats = ["Test60 ID\nScore", "Test60 OOD\nScore", "Zertifikate\n(PROVED / 3)"]
    bx = np.arange(len(cats))
    bw = 0.33

    def _cert_cnt(d_cp: dict) -> float:
        p = d_cp["proof"]
        cnt = sum(1 for k in ("thm1", "thm2", "origin0") if p[k]["status"] == "PROVED")
        return cnt / 3.0

    std_cp_vals = [float(cp_std["id_score"]), float(cp_std["ood_score"]), _cert_cnt(cp_std)]
    ceg_cp_vals = [float(cp_ceg["pruned_id_score"]), float(cp_ceg["pruned_ood_score"]), _cert_cnt(cp_ceg)]

    b1 = ax1.bar(bx - bw / 2, std_cp_vals, width=bw, color="#64748b", edgecolor="#0f172a", lw=0.6, label="Standard-Evo L2_mod", zorder=4)
    b2 = ax1.bar(bx + bw / 2, ceg_cp_vals, width=bw, color="#7c3aed", edgecolor="#0f172a", lw=0.6, label=f"CEGIS L2_mod (Pruned {cp_ceg['pruned_active_words']}W = {cp_ceg['pruned_active_words']*1.5:.1f} B)", zorder=4)

    for rect, v, is_cert in zip(b1, std_cp_vals, (False, False, True)):
        txt = "2/3\n(Orig REF)" if is_cert else f"{v:.3f}"
        ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.02, txt, ha="center", va="bottom", fontsize=7.4, color="#334155")
    for rect, v, is_cert in zip(b2, ceg_cp_vals, (False, False, True)):
        txt = "3/3\nPROVED" if is_cert else f"{v:.3f}"
        ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.02, txt, ha="center", va="bottom", fontsize=7.6, color="#4c1d95", fontweight="bold")

    ax1.text(
        0.5, 0.85,
        f"Pruned Multi-ROM: {cp_ceg['pruned_per_layer']} Wörter\n(L1 mod0 schaltet L0->mod1)",
        ha="center", va="center", transform=ax1.transAxes, fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.32", "fc": "#f5f3ff", "ec": "#7c3aed", "lw": 0.9},
    )
    ax1.set_xticks(bx)
    ax1.set_xticklabels(cats, fontweight="bold")
    ax1.set_ylim(0.0, 1.24)
    ax1.set_ylabel("Score / Beweisquote [0..1]", fontweight="bold")
    ax1.set_title("(b) L2_mod CartPole: Zertifizierung + Pruning", fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=7.4, framealpha=0.95)

    # -----------------------------------------------------------------------
    # Panel (c): L3_mod Multi-ROM Layer-Ablation & Aktive Bytes je Schicht
    # -----------------------------------------------------------------------
    ax2 = axes[2]
    ax2.set_facecolor("#f8fafc")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    abl_cats = ["Baseline\n(3 Layer)", "silence L1 /\nfreeze_mod L0", "silence L2 /\nfreeze_mod L1"]
    ax_x = np.arange(len(abl_cats))
    tm_a = tm_dis["ablation_test200"]
    bl_a = bl_dis["ablation_id60"]

    tm_vals = [float(tm_a["baseline"]["success_rate"]), float(tm_a["silence_L1"]["success_rate"]), float(tm_a["silence_L2"]["success_rate"])]
    bl_vals = [float(bl_a["baseline"]), float(bl_a["silence_L1"]), float(bl_a["silence_L2"])]

    r_tm = ax2.bar(ax_x - bw / 2, tm_vals, width=bw, color="#0284c7", edgecolor="#0f172a", lw=0.6,
                   label=f"L3_mod tmaze_mem ({tm_dis['pruned_per_layer']} = {tm_dis['pruned_active_bytes']} B)", zorder=4)
    r_bl = ax2.bar(ax_x + bw / 2, bl_vals, width=bw, color="#d97706", edgecolor="#0f172a", lw=0.6,
                   label=f"L3_mod blind_vel ({bl_dis['pruned_per_layer']} = {bl_dis['pruned_active_bytes']} B)", zorder=4)

    for rect, v in zip(r_tm, tm_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color="#075985", fontweight="bold")
    for rect, v in zip(r_bl, bl_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color="#92400e", fontweight="bold")

    ax2.text(
        0.56, 0.72,
        "silence_L(m+1) == freeze_mod_L(m)\nTop-Down wirkt rein über L_m-Modulwechsel!",
        ha="center", va="center", transform=ax2.transAxes, fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.32", "fc": "#fffbeb", "ec": "#d97706", "lw": 0.9},
    )
    ax2.set_xticks(ax_x)
    ax2.set_xticklabels(abl_cats, fontweight="bold", fontsize=8.3)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("Test-Leistung [0..1]", fontweight="bold")
    ax2.set_title("(c) L3_mod Sezierung: Kausale 3-Layer-Hierarchie", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.2, framealpha=0.95)

    fig.suptitle("ProveNet Exp. 22: CEGIS (Beweisgeführte Evolution) & Multi-ROM-Sezierung", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    out_png = img_dir / "exp22_cegis_and_dissect.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    shutil.copy2(out_png, artifact_dir / "exp22_cegis_and_dissect.png")
    print("EXP22_PLOT_GENERATED", flush=True)


if __name__ == "__main__":
    main()
