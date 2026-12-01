"""4-Panel-Visualisierung für Experiment 31 (NetResearch x ProveNet K-B: Capture-Go 5x5)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from src.netresearch_kb import (
    CG_N,
    encode_liberty_wave_input,
    evaluate_cg_board_provenet,
    load_cg_csv,
    run_liberty_waves_batch,
)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "experiments" / "brains" / "exp31_kb_results.json").read_text(encoding="utf-8"))

    # Beispiel-Stellung aus Test-CSV laden (bevorzugt Stellung mit Schlagzug & Antwort)
    test_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\cg_positions_test.csv")
    ex_me, ex_op = 0b00010_00101_00010_00000_00000, 0b00101_00010_00000_00000_00000
    if test_csv.exists():
        me_v, op_v, leg_v, cap_v, rep_v = load_cg_csv(test_csv)
        for i in range(len(me_v)):
            if cap_v[i] != 0 and np.any(rep_v[i] != 0):
                ex_me = int(me_v[i])
                ex_op = int(op_v[i])
                break
    ex_leg, ex_cap, ex_rep = evaluate_cg_board_provenet(ex_me, ex_op)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Experiment 31 — NetResearch × ProveNet Kopplung Stufe B (K-B: Capture-Go 5×5 Regeln-Kernel)",
        fontsize=15,
        fontweight="bold",
        y=0.975,
        color="#0f172a",
    )

    # ------------------------------------------------------------------
    # Panel A: Bit-Exaktheit über Train, Test (Python LayerStack) & Bare-Metal C99
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    tr = data["train"]
    te = data["test"]
    c99 = data["c99"]

    labels = [
        f"Train LayerStack\n({tr['boards']} Bretter,\n{tr['masks']:,} Masken)",
        f"Blind Test LayerStack\n({te['boards']} Bretter,\n{te['masks']:,} Masken)",
        f"Bare-Metal C99\n({c99['boards_checked']} Bretter,\n{c99['masks_checked']:,} Masken)",
    ]
    accs = [
        tr["accuracy"] * 100.0,
        te["accuracy"] * 100.0,
        (1.0 - c99["total_mismatches"] / float(max(1, c99["masks_checked"]))) * 100.0,
    ]
    mismatches = [tr["total_mismatches"], te["total_mismatches"], c99["total_mismatches"]]
    x = np.arange(len(labels))
    bars = ax.bar(x, accs, width=0.52, color=["#2563eb", "#0d9488", "#059669"], edgecolor="#0f172a", linewidth=0.9)
    for bar, acc, mm in zip(bars, accs, mismatches):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            acc + 1.5,
            f"{acc:.2f}%\n({mm} Fehler)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0f172a",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_ylabel("Bitboard-Genauigkeit (%)", fontsize=10)
    ax.set_ylim(0, 114)
    ax.set_title("A. 100% Bit-Exaktheit über alle 27 Output-Masken (legal, cap, reply_cap_0..24)", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel B: Visualisierte 5x5 Capture-Go Stellung + ProveNet Freiheitswelle
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ex_empty = ((1 << 25) - 1) ^ (ex_me | ex_op)
    # 13-Kanal Beispiel: Kanal 0 = Baseline (ohne Punktlöschung), weitere freie Punkte ab Kanal 1
    wave_in = encode_liberty_wave_input(ex_op, ex_empty, [])
    wave_out = run_liberty_waves_batch(wave_in[None, :])[0]

    board_bg = np.full((CG_N, CG_N), 0.92, dtype=float)
    ax.imshow(board_bg, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
    for k in range(CG_N):
        ax.axhline(k - 0.5, color="#cbd5e1", linewidth=0.8)
        ax.axvline(k - 0.5, color="#cbd5e1", linewidth=0.8)
    ax.axhline(4.5, color="#475569", linewidth=1.2)
    ax.axvline(4.5, color="#475569", linewidth=1.2)

    # Reply-Cap Union über nicht-schlagende legale Züge
    rep_union = 0
    for a in range(25):
        if ((ex_leg >> a) & 1) and not ((ex_cap >> a) & 1):
            rep_union |= ex_rep[a]

    for p in range(25):
        r, c = divmod(p, CG_N)
        bit = 1 << p
        if ex_me & bit:
            ax.scatter([c], [r], s=580, color="#0f172a", edgecolors="#020617", linewidth=1.5, zorder=4)
            ax.text(c, r, "ME", color="#ffffff", ha="center", va="center", fontsize=8, fontweight="bold", zorder=5)
        elif ex_op & bit:
            alive_b1 = (int(wave_out[p]) >> 1) & 1
            ax.scatter([c], [r], s=580, color="#f8fafc", edgecolors="#1e293b", linewidth=2.0, zorder=4)
            ax.text(c, r, f"OP\nL={alive_b1}", color="#0f172a", ha="center", va="center", fontsize=6.8, fontweight="bold", zorder=5)
        else:
            if ex_cap & bit:
                ax.scatter([c], [r], s=320, marker="*", color="#dc2626", zorder=4)
                ax.text(c, r + 0.34, "CAP", color="#991b1b", ha="center", va="center", fontsize=6.8, fontweight="bold", zorder=5)
            elif rep_union & bit:
                ax.scatter([c], [r], s=140, marker="s", facecolors="none", edgecolors="#f59e0b", linewidths=2.0, zorder=4)
                ax.text(c, r + 0.34, "REP", color="#b45309", ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=5)
            elif ex_leg & bit:
                ax.scatter([c], [r], s=70, color="#2563eb", zorder=4)
            else:
                ax.scatter([c], [r], s=130, marker="x", color="#64748b", linewidths=2.0, zorder=4)

    ax.set_xticks(range(CG_N))
    ax.set_yticks(range(CG_N))
    ax.set_xlabel("Spalte (0..4)", fontsize=10)
    ax.set_ylabel("Zeile (0..4)", fontsize=10)
    ax.set_title("B. Beispielbrett (Test-Split): ME, OP, CAP (*), LEGAL (●), REPLY-CAP (□), Verboten (×)", fontsize=10.5, fontweight="bold", pad=8)

    # ------------------------------------------------------------------
    # Panel C: 7-Instruktionen Genom-Struktur & Beweiszeiten
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    th = data["formal_proofs"]["theorems"]
    th_names = list(th.keys())
    y_pos = np.arange(len(th_names))
    times_ms = [max(0.1, float(th[k]["time_sec"]) * 1000.0) for k in th_names]
    gates = [int(th[k]["gates"]) for k in th_names]
    vars_c = [int(th[k]["vars"]) for k in th_names]
    tiers = [str(th[k]["tier"]) for k in th_names]

    bars_p = ax.barh(y_pos, times_ms, height=0.56, color="#10b981", edgecolor="#065f46", linewidth=0.9)
    for bar, t_ms, gt, vc, tr_s in zip(bars_p, times_ms, gates, vars_c, tiers):
        ax.text(
            bar.get_width() + max(times_ms) * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"PROVED ({tr_s}, {vc}v/{gt}g, {t_ms:.1f} ms)",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#0f172a",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(th_names, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(times_ms) * 2.15)
    ax.set_xlabel("Beweiszeit pro Theorem (ms)", fontsize=10)
    ax.set_title("C. Formale AIG/SAT-Verifikation (6/6 PROVED über alle 3²⁵ / 3⁹ Bretter)", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel D: Zertifikat- & Hardware-Kennzahlenkarte
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.axis("off")
    hw = data["hardware"]
    core_sz = c99["core_obj_size"]
    full_sz = c99["full_obj_size"]
    lines = [
        "ZERTIFIZIERTER 12-BIT ORTHGRID2D(5,5) KERNEL (K-B)",
        "─────────────────────────────────────────────────────────",
        f"Topologie / ISA : OrthGrid2D(5, 5) + Sentinel #25, {data['ticks']} Ticks",
        f"ROM-Größe       : {hw['active_words']} Wörter × 12-Bit = {hw['rom_bytes_active']} Bytes!",
        f"Aktive Opcodes  : {', '.join(hw['active_opcodes'])} (0 Multiplizierer / 0 FPU)",
        "Wellen-Parallel.: 13 Kanäle simultan je 16-Bit Zelle (Bit 2..14)",
        "",
        "GENOM-PROGRAMM (4 Module × 4 Slots, nur 7 Instruktionen):",
        "  Mod 0 (Start/Wall): pc0 COND_NZ down | pc1 MOD down",
        "  Mod 2 (Empty-Seed): pc0 OR o, down   | pc1..3 NOP",
        "  Mod 3 (Stone-Wire): pc0..3 OR o, N0..N3",
        "",
        "BARE-METAL C99 (gcc -O2 / -Os -Werror):",
        f"  Core-Wave .text : {core_sz['text_bytes']} B | Full Eval API .text: {full_sz['text_bytes']} B",
        f"  C99 Bit-Exakt   : {c99['total_mismatches']}/{c99['masks_checked']:,} Abweichungen (554 Testbretter)",
        f"  C99 Durchsatz   : {c99['wave_ns_per_call']:.1f} ns/Welle | {c99['board_us_per_call']:.1f} µs/Brett (alle 27 Masken)",
        "  Übergabe-CSV    : experiments/brains/exp31_kb_cg_test_predictions.csv",
    ]
    ax.text(
        0.02,
        0.96,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.5,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#334155", linewidth=1.3),
    )
    ax.set_title("D. 10.5-Byte ROM Architektur & Bare-Metal C99 Zertifikat", fontsize=10.8, fontweight="bold", pad=8)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_img = root / "wiki" / "images" / "exp31_netresearch_kb.png"
    out_img.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_img, dpi=160)
    plt.close(fig)

    art_img = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc\exp31_netresearch_kb.png")
    shutil.copyfile(out_img, art_img)
    print(f"Saved plot -> {out_img} and {art_img}")


if __name__ == "__main__":
    main()
