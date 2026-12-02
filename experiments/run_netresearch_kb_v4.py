"""Experiment 35: NetResearch x ProveNet K-B v4 Bit-Prüfung (11.453 queries + 4.068 uncertain + 4.177 prob)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.netresearch_kb import (
    KB_TICKS,
    build_kb_liberty_wave_genome,
    evaluate_kb_prob_v3_csv,
    evaluate_kb_queries_csv,
    evaluate_kb_uncertain_csv,
)


def main() -> None:
    nr_dir = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
    queries_csv = nr_dir / "kb_queries_v4.csv"
    queries_exp_csv = nr_dir / "kb_queries_v4_expected.csv"
    unc_csv = nr_dir / "kb_uncertain_v4_expected.csv"
    prob_csv = nr_dir / "kb_prob_v4_expected.csv"

    brains_dir = Path(__file__).resolve().parent / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    q_out = brains_dir / "exp35_kb_queries_v4_predictions.csv"
    unc_out = brains_dir / "exp35_kb_uncertain_v4_predictions.csv"
    prob_out = brains_dir / "exp35_kb_prob_v4_predictions.csv"
    res_json = brains_dir / "exp35_kb_v4_results.json"

    genome = build_kb_liberty_wave_genome()
    print("=== Experiment 35: K-B v4 Bit-Prüfung (10.5-B ProveNet LayerStack + ROTDD-WMC) ===")

    q_rep = evaluate_kb_queries_csv(
        queries_csv, q_out, genome=genome, ticks=KB_TICKS, expected_csv=queries_exp_csv
    )
    print(
        f"(1) kb_queries_v4: {q_rep['boards']} Bretter ({q_rep['masks']} Masken) "
        f"in {q_rep['time_sec']:.2f} s -> ref_mismatches={q_rep['ref_mismatches']}, "
        f"expected_mismatches={q_rep['expected_mismatches']} -> {q_out}"
    )

    unc_rep = evaluate_kb_uncertain_csv(unc_csv, unc_out, genome=genome, ticks=KB_TICKS)
    print(
        f"(2) kb_uncertain_v4: {unc_rep['rows']} Zeilen ({unc_rep['masks']} Masken) "
        f"in {unc_rep['time_sec']:.2f} s -> expected_mismatches={unc_rep['expected_mismatches']} "
        f"(leg={unc_rep['legal_mismatches']}, pess={unc_rep['legal_pess_mismatches']}, "
        f"opt={unc_rep['legal_opt_mismatches']}, safe={unc_rep['safe_legal_mismatches']}) -> {unc_out}"
    )

    prob_rep = evaluate_kb_prob_v3_csv(prob_csv, prob_out, genome=genome, ticks=KB_TICKS, tol=1e-8)
    print(
        f"(3) kb_prob_v4: {prob_rep['rows']} Zeilen ({prob_rep['prob_entries']} Einträge) "
        f"in {prob_rep['time_sec']:.2f} s -> tol_mismatches={prob_rep['tol_mismatches']} "
        f"(cap={prob_rep['cap_tol_mismatches']}, rep={prob_rep['rep_tol_mismatches']}, "
        f"ill={prob_rep['ill_tol_mismatches']}), max_abs_err={prob_rep['max_abs_err']:.3e}, "
        f"layerstack_cert_mm={prob_rep['layerstack_cert_mismatches']}, "
        f"ROTDD={prob_rep['total_tdd_nodes']} Knoten ({prob_rep['compression_ratio']}x Kompression) "
        f"-> {prob_out}"
    )

    summary = {"kb_queries_v4": q_rep, "kb_uncertain_v4": unc_rep, "kb_prob_v4": prob_rep}
    res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    assert q_rep["ref_mismatches"] == 0, f"K-B v4 queries ref mismatch: {q_rep}"
    assert q_rep["expected_mismatches"] == 0, f"K-B v4 queries expected mismatch: {q_rep}"
    assert unc_rep["expected_mismatches"] == 0, f"K-B v4 uncertain mismatch: {unc_rep}"
    assert prob_rep["tol_mismatches"] == 0, f"K-B v4 prob mismatch: {prob_rep}"
    assert prob_rep["layerstack_cert_mismatches"] == 0, f"LayerStack cert mismatch: {prob_rep}"


if __name__ == "__main__":
    main()
