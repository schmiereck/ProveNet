"""Experiment 31: NetResearch K-B (Capture-Go 5x5) — Bit-exakter ProveNet-Kernel, 6/6 Beweise & C99-Export."""

from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.export import estimate_hardware_resources
from src.netresearch_kb import (
    KB_TICKS,
    OrthGrid2D,
    build_kb_liberty_wave_genome,
    evaluate_cg_boards_provenet,
    evaluate_kb_queries_csv,
    export_kb_c99_and_verify,
    export_kb_predictions_csv,
    load_cg_csv,
    save_kb_summary_json,
    verify_kb_provenet_formal,
)


def _count_mask_mismatches(
    leg_pred: np.ndarray,
    cap_pred: np.ndarray,
    rep_pred: np.ndarray,
    leg_true: np.ndarray,
    cap_true: np.ndarray,
    rep_true: np.ndarray,
) -> dict[str, int]:
    leg_err = int(np.count_nonzero(leg_pred != leg_true))
    cap_err = int(np.count_nonzero(cap_pred != cap_true))
    rep_err = int(np.count_nonzero(rep_pred != rep_true))
    return {
        "legal_mismatches": leg_err,
        "cap_mismatches": cap_err,
        "reply_cap_mismatches": rep_err,
        "total_mismatches": leg_err + cap_err + rep_err,
        "boards_with_any_error": int(
            np.count_nonzero((leg_pred != leg_true) | (cap_pred != cap_true) | np.any(rep_pred != rep_true, axis=1))
        ),
    }


def main() -> None:
    nr_dir = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
    train_csv = nr_dir / "cg_positions_train.csv"
    test_csv = nr_dir / "cg_positions_test.csv"

    brains_dir = Path(__file__).resolve().parent / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    genome_path = brains_dir / "exp31_kb_genome.npy"
    pred_csv_path = brains_dir / "exp31_kb_cg_test_predictions.csv"
    c99_path = brains_dir / "exp31_kb_capturego_c99.c"
    results_path = brains_dir / "exp31_kb_results.json"

    genome = build_kb_liberty_wave_genome()
    np.save(genome_path, genome)
    topo = OrthGrid2D(5, 5, periodic=False)
    hw_res = estimate_hardware_resources(
        genome, topo, num_layers=1, coupling_mode="opcode", isa_bits=12
    )

    print("=== Experiment 31: NetResearch x ProveNet K-B (Capture-Go 5x5) ===")
    print(
        f"Genom: shape={genome.shape}, active_words={hw_res['active_words']}, "
        f"ROM={hw_res['rom_bytes_active']} B, opcodes={hw_res['active_opcodes']}, ticks={KB_TICKS}"
    )

    # 1) Train-Split vollständig über ProveNet LayerStack verifizieren
    t0 = time.perf_counter()
    tr_me, tr_op, tr_leg, tr_cap, tr_rep = load_cg_csv(train_csv)
    tr_leg_p, tr_cap_p, tr_rep_p = evaluate_cg_boards_provenet(tr_me, tr_op, genome=genome, ticks=KB_TICKS)
    tr_err = _count_mask_mismatches(tr_leg_p, tr_cap_p, tr_rep_p, tr_leg, tr_cap, tr_rep)
    tr_time = time.perf_counter() - t0
    print(
        f"Train ({len(tr_me)} Stellungen, {len(tr_me) * 27} Masken) in {tr_time:.2f} s: "
        f"mismatches={tr_err['total_mismatches']}"
    )

    # 2) Blind-Test-Split vollständig über ProveNet LayerStack verifizieren & CSV exportieren
    t1 = time.perf_counter()
    te_me, te_op, te_leg, te_cap, te_rep = load_cg_csv(test_csv)
    te_leg_p, te_cap_p, te_rep_p = evaluate_cg_boards_provenet(te_me, te_op, genome=genome, ticks=KB_TICKS)
    te_err = _count_mask_mismatches(te_leg_p, te_cap_p, te_rep_p, te_leg, te_cap, te_rep)
    te_time = time.perf_counter() - t1
    export_kb_predictions_csv(te_me, te_op, te_leg_p, te_cap_p, te_rep_p, pred_csv_path)
    print(
        f"Test  ({len(te_me)} Stellungen, {len(te_me) * 27} Masken) in {te_time:.2f} s: "
        f"mismatches={te_err['total_mismatches']} -> {pred_csv_path}"
    )

    # 3) Formale 6-Theorem AIG/SAT-Beweise
    t2 = time.perf_counter()
    proofs = verify_kb_provenet_formal(genome)
    proof_time = time.perf_counter() - t2
    proved_cnt = sum(1 for v in proofs["theorems"].values() if v["status"] == "PROVED")
    print(f"Formale Beweise ({proved_cnt}/{len(proofs['theorems'])} PROVED) in {proof_time:.2f} s:")
    for name, info in proofs["theorems"].items():
        print(
            f"  - {name}: {info['status']} ({info['tier']}, vars={info['vars']}, gates={info['gates']}, {info['time_sec']:.3f}s)"
        )

    # 4) Bare-Metal C99 Export & Verifikation über ALLE 554 Blind-Test-Stellungen
    c99_report = export_kb_c99_and_verify(
        genome, te_me, te_op, te_leg, te_cap, te_rep, c99_path, ticks=KB_TICKS, bench_iters=200
    )
    print(
        f"C99 Export ({c99_path}): boards={c99_report['boards_checked']}, "
        f"masks={c99_report['masks_checked']}, mismatches={c99_report['total_mismatches']}, "
        f"board_us={c99_report['board_us_per_call']:.1f} us, wave_ns={c99_report['wave_ns_per_call']:.1f} ns"
    )

    # 5) Optional: NetResearch Live-Lookahead-Abfragen (kb_queries_v0.csv)
    queries_csv = nr_dir / "kb_queries_v0.csv"
    queries_report = None
    if queries_csv.exists():
        q_out_csv = brains_dir / "exp31_kb_queries_v0_predictions.csv"
        queries_report = evaluate_kb_queries_csv(
            queries_csv, q_out_csv, genome=genome, ticks=KB_TICKS
        )
        print(
            f"Queries v0 ({queries_report['boards']} Bretter, {queries_report['masks']} Masken) "
            f"in {queries_report['time_sec']:.2f} s: ref_mismatches={queries_report['ref_mismatches']} "
            f"-> {q_out_csv}"
        )
        assert queries_report["ref_mismatches"] == 0, f"Queries mismatch: {queries_report}"

    summary = {
        "experiment": "Exp. 31: NetResearch x ProveNet K-B (Capture-Go 5x5)",
        "ticks": KB_TICKS,
        "hardware": hw_res,
        "train": {
            "boards": int(len(tr_me)),
            "masks": int(len(tr_me) * 27),
            "time_sec": round(tr_time, 3),
            **tr_err,
            "accuracy": 1.0 - tr_err["total_mismatches"] / float(max(1, len(tr_me) * 27)),
        },
        "test": {
            "boards": int(len(te_me)),
            "masks": int(len(te_me) * 27),
            "time_sec": round(te_time, 3),
            **te_err,
            "accuracy": 1.0 - te_err["total_mismatches"] / float(max(1, len(te_me) * 27)),
        },
        "kb_queries_v0": queries_report,
        "formal_proofs": proofs,
        "c99": c99_report,
        "outputs": {
            "genome_npy": str(genome_path),
            "test_predictions_csv": str(pred_csv_path),
            "c99_kernel": str(c99_path),
        },
    }
    save_kb_summary_json(summary, results_path)

    assert tr_err["total_mismatches"] == 0, f"Train mismatches: {tr_err}"
    assert te_err["total_mismatches"] == 0, f"Test mismatches: {te_err}"
    assert proofs["all_proved"], f"Not all theorems proved: {proofs}"
    assert c99_report["total_mismatches"] == 0, f"C99 mismatches: {c99_report}"


if __name__ == "__main__":
    main()
