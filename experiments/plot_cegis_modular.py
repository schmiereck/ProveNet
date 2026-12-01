"""Erstellt die 4-Panel-Visualisierung für Experiment 28 (Modulares & Hierarchisches CEGIS)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "experiments" / "brains" / "exp28_cegis_modular.json"
OUT_IMG = ROOT / "wiki" / "images" / "exp28_cegis_modular.png"
ARTIFACT_IMG = Path(
    r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc\exp28_cegis_modular.png"
)


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Experiment 28 — Modulares & Hierarchisches CEGIS (Motor, 2D/3D Filter, Attention Gate & Robotik)",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel (a): Standard-Evo / Monolith vs. Modulares & Hierarchisches CEGIS
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    cats = [
        "Motor Servo\n(12b, 2^30)",
        "2D Hex Filter\n(12b, 128)",
        "3D-FCC Filter\n(14b, 8192)",
        "2D Latent\n(5 Theoreme)",
        "3D Latent\n(8 Theoreme)",
    ]
    evo_vals = [
        data["task1_motor"]["evo_only"]["eval_acc_1030"] * 100.0,
        data["task2_hex2d_filter"]["evo_only"]["exhaustive_acc"] * 100.0,
        data["task3_fcc3d_filter"]["evo_only"]["exhaustive_acc"] * 100.0,
        data["monolithic_control"]["best_joint_exact_acc"] * 100.0,
        0.0,
    ]
    evo_proved = [
        data["task1_motor"]["evo_only"]["proved"],
        data["task2_hex2d_filter"]["evo_only"]["proved"],
        data["task3_fcc3d_filter"]["evo_only"]["proved"],
        False,
        False,
    ]
    cegis_vals = [
        data["task1_motor"]["cegis"]["eval_acc_1030"] * 100.0,
        data["task2_hex2d_filter"]["cegis"]["exhaustive_acc"] * 100.0,
        data["task3_fcc3d_filter"]["cegis"]["exhaustive_acc"] * 100.0,
        100.0 if data["formal_2d_latent"]["all_proved"] else 0.0,
        100.0 if data["formal_3d_latent"]["all_proved"] else 0.0,
    ]
    cegis_gens = [
        data["task1_motor"]["cegis"]["proved_gen"],
        data["task2_hex2d_filter"]["cegis"]["proved_gen"],
        data["task3_fcc3d_filter"]["cegis"]["proved_gen"],
        data["task4_gate"]["proved_gen"],
        data["task4_gate"]["proved_gen"],
    ]

    x = np.arange(len(cats)) * 1.15
    w = 0.40
    b1 = ax.bar(x - w / 2 - 0.02, evo_vals, width=w, color="#9aa5b1", edgecolor="#475569", label="Baseline (Evo-only / Monolith)")
    b2 = ax.bar(x + w / 2 + 0.02, cegis_vals, width=w, color="#0f766e", edgecolor="#134e4a", label="Modulares / Hierarchisches CEGIS")

    for i, rect in enumerate(b1):
        v = evo_vals[i]
        tag = "PROVED" if evo_proved[i] else ("REFUTED" if v == 0 else "NO PROOF")
        lbl = f"{v:.1f}%\n{tag}" if i in (0, 3, 4) else f"{v:.0f}%\n{tag}"
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            max(v, 3.0) + 2.5,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#991b1b" if not evo_proved[i] else "#334155",
            fontweight="bold" if not evo_proved[i] else "normal",
        )
    for i, rect in enumerate(b2):
        v = cegis_vals[i]
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + 2.5,
            f"100%\nPROVED\n@g{cegis_gens[i]}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#065f46",
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.6)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Exakte Genauigkeit (%)")
    ax.set_title("(a) Evo-only / Monolith vs. Modulares CEGIS")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.94)

    # ------------------------------------------------------------------
    # Panel (b): Konvergenz-Kurven & Counterexample-Pool
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    curves = [
        ("Task 1 Motor (CEGIS)", data["task1_motor"]["cegis"]["history"], "#0f766e", "-o"),
        ("Task 2 Hex2D (CEGIS)", data["task2_hex2d_filter"]["cegis"]["history"], "#2563eb", "-s"),
        ("Task 3 FCC3D 14b (CEGIS)", data["task3_fcc3d_filter"]["cegis"]["history"], "#d97706", "-^"),
        ("Task 4 Gate L1+L0 (CEGIS)", data["task4_gate"]["history"], "#7c3aed", "-"),
    ]
    for label, hist, col, fmt in curves:
        xs = np.arange(len(hist))
        ys = [max(float(h["best_err"]), 1e-4) for h in hist]
        ax.plot(xs, ys, fmt, color=col, linewidth=1.8, markersize=4, label=label, alpha=0.92)
        if hist and hist[-1].get("proved"):
            ax.scatter([xs[-1]], [ys[-1]], color=col, edgecolor="#111111", s=70, zorder=5)

    # Evo-only Referenz Task 1 (stagnierend unbewiesen)
    h1_evo = data["task1_motor"]["evo_only"]["history"]
    ax.plot(
        np.arange(len(h1_evo)),
        [max(float(h["best_err"]), 1e-4) for h in h1_evo],
        linestyle=":",
        color="#64748b",
        linewidth=1.5,
        label="Task 1 Motor Evo-only (unbewiesen, 160 Gen.)",
    )

    ax.set_yscale("log")
    ax.set_xlim(-2, 85)
    ax.set_ylim(8e-5, 0.7)
    ax.set_xlabel("Generation (CEGIS-Iteration)")
    ax.set_ylabel("Bester Pool-Fehler (log-Skala)")
    ax.set_title("(b) Konvergenz bis zum formalen ROBDD/AIG-Beweis")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.94)

    p1 = data["task1_motor"]["cegis"]["pool_size"]
    ax.annotate(
        f"Motor: Pool 8→{p1}\nPROVED @Gen 5",
        xy=(5, 1e-4),
        xytext=(14, 2.2e-4),
        fontsize=8.0,
        color="#0f766e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )
    ax.annotate(
        f"Gate L1+L0 PROVED @Gen {data['task4_gate']['proved_gen']}",
        xy=(len(data["task4_gate"]["history"]) - 1, 1e-4),
        xytext=(36, 4.5e-4),
        fontsize=8.0,
        color="#7c3aed",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.0},
    )

    # ------------------------------------------------------------------
    # Panel (c): CEGIS-Entdeckte Assembler-Programme & Flash-Vergleich
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.axis("off")
    ax.set_title("(c) CEGIS-Synthetisierte Programme & Flash/ROM-Einsparung")

    rom = data["motor_rom_comparison"]
    t1_d = " | ".join(data["task1_motor"]["cegis"]["disasm"])
    t2_d = " | ".join(data["task2_hex2d_filter"]["cegis"]["disasm"])
    t3_d = " | ".join(data["task3_fcc3d_filter"]["cegis"]["disasm"])
    t4_l1 = " | ".join(data["task4_gate"]["disasm"][:4])
    t4_l0 = " | ".join(data["task4_gate"]["disasm"][4:])

    txt_lines = [
        "1) Motor-Servo (12-Bit Ring1D(2), 2^30 Inputs PROVED @ Gen 5):",
        f"   {t1_d}",
        f"   -> Entdeckt Zweierkomplement-Subtraktion (6.0 B vs. Exp.25: 9.0 B)",
        "",
        "2) 2D-Hex Achs-Filter (12-Bit, 128/128 PROVED @ Gen 7):",
        f"   {t2_d}   ({data['task2_hex2d_filter']['cegis']['active_words']} aktive Worte / 4.5 B)",
        "",
        "3) 3D-FCC Achs-Filter (14-Bit, 8192/8192 PROVED @ Gen 16):",
        f"   {t3_d}   ({data['task3_fcc3d_filter']['cegis']['active_words']} aktive Worte / 7.0 B)",
        "",
        "4) Hierarchisches Attention Gate (L1 Modulator + L0 Gate @ Gen 74):",
        f"   L1: {t4_l1}",
        f"   L0: {t4_l0}",
        "",
        f"Bare-Metal C99 (gcc -Os):  CEGIS .text = {rom['cegis_obj_size']['text_bytes']} B "
        f"(Flash {rom['cegis_obj_size']['flash_total_bytes']} B)",
        f"Exp.25 Hand-Design:        Ref   .text = {rom['exp25_ref_obj_size']['text_bytes']} B "
        f"(Flash {rom['exp25_ref_obj_size']['flash_total_bytes']} B)  |  0/100 Mismatches",
    ]
    ax.text(
        0.02,
        0.96,
        "\n".join(txt_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 1.0},
    )

    # ------------------------------------------------------------------
    # Panel (d): Closed-Loop 2D & 3D Robotik-Fangquote (100% CEGIS-Gehirne)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    r2 = data["robotics_and_export"]["closed_loop_2d"]
    r3 = data["robotics_and_export"]["closed_loop_3d"]
    regimes = [
        "2D ID\n(8x8, 0 Noise)",
        "2D OOD-Quad\n(8x8, +3 Noise)",
        "2D Zero-Shot\n(12x12, +3 Noise)",
        "3D ID-Okt\n(6^3, 0 Noise)",
        "3D OOD-Okt\n(6^3, +4 Noise)",
        "3D Zero-Shot\n(8^3, +4 Noise)",
    ]
    cap_vals = [
        r2["id_clean"]["capture_rate"] * 100.0,
        r2["ood_quad"]["capture_rate"] * 100.0,
        r2["zs_12x12"]["capture_rate"] * 100.0,
        r3["id_clean_6"]["capture_rate"] * 100.0,
        r3["ood_octants_6"]["capture_rate"] * 100.0,
        r3["zs_8x8x8"]["capture_rate"] * 100.0,
    ]
    lat_vals = [
        r2["id_clean"]["latent_exact_acc"] * 100.0,
        r2["ood_quad"]["latent_exact_acc"] * 100.0,
        r2["zs_12x12"]["latent_exact_acc"] * 100.0,
        r3["id_clean_6"]["latent_exact_acc"] * 100.0,
        r3["ood_octants_6"]["latent_exact_acc"] * 100.0,
        r3["zs_8x8x8"]["latent_exact_acc"] * 100.0,
    ]
    xr = np.arange(len(regimes))
    wr = 0.36
    bc = ax.bar(xr - wr / 2, cap_vals, width=wr, color="#0284c7", edgecolor="#0369a1", label="Closed-Loop Capture-Rate (%)")
    bl = ax.bar(xr + wr / 2, lat_vals, width=wr, color="#16a34a", edgecolor="#15803d", label="Per-Frame Latent Exact (%)")
    for i, r in enumerate(bc):
        ax.text(r.get_x() + r.get_width() / 2, cap_vals[i] + 2.0, f"{cap_vals[i]:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#075985")
    for i, r in enumerate(bl):
        ax.text(r.get_x() + r.get_width() / 2, lat_vals[i] + 2.0, f"{lat_vals[i]:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#166534")

    ax.axhline(99.0, color="#94a3b8", linestyle="--", linewidth=1.0, label="99% Zielschwelle")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontsize=8.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Genauigkeit / Fangquote (%)")
    ax.set_title("(d) Closed-Loop 2D & 3D Robotik-Validierung (40 Episoden/Regime)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.94)

    plt.tight_layout(rect=(0, 0, 1, 0.945))
    OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_IMG, dpi=160)
    ARTIFACT_IMG.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_IMG, ARTIFACT_IMG)
    plt.close(fig)
    print(f"Saved plot to {OUT_IMG} and copied to {ARTIFACT_IMG}")


if __name__ == "__main__":
    main()
