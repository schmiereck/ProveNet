"""Experiment 32b: NetResearch x ProveNet K-B v1 Bit-Prüfung (11.486 Queries + 3.980 uncertain-Tripel)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.netresearch_kb import (
    KB_TICKS,
    build_kb_liberty_wave_genome,
    evaluate_kb_queries_csv,
    evaluate_kb_uncertain_csv,
)


def main() -> None:
    nr_dir = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
    queries_csv = nr_dir / "kb_queries_v1.csv"
    uncertain_csv = nr_dir / "kb_uncertain_v1_expected.csv"

    brains_dir = Path(__file__).resolve().parent / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    q_out = brains_dir / "exp32_kb_queries_v1_predictions.csv"
    u_out = brains_dir / "exp32_kb_uncertain_v1_predictions.csv"
    res_json = brains_dir / "exp32_kb_v1_results.json"

    genome = build_kb_liberty_wave_genome()
    print("=== K-B v1 Bit-Prüfung (10.5-B ProveNet-LayerStack) ===")

    q_rep = evaluate_kb_queries_csv(queries_csv, q_out, genome=genome, ticks=KB_TICKS)
    print(
        f"(1) kb_queries_v1: {q_rep['boards']} Bretter ({q_rep['masks']} Masken) in {q_rep['time_sec']:.2f} s "
        f"-> ref_mismatches={q_rep['ref_mismatches']} -> {q_out}"
    )

    u_rep = evaluate_kb_uncertain_csv(uncertain_csv, u_out, genome=genome, ticks=KB_TICKS)
    print(
        f"(2) kb_uncertain_v1: {u_rep['rows']} Tripel ({u_rep['masks']} Masken) in {u_rep['time_sec']:.2f} s "
        f"-> expected_mismatches={u_rep['expected_mismatches']} "
        f"(l={u_rep['legal_mismatches']}, lp={u_rep['legal_pess_mismatches']}, "
        f"lo={u_rep['legal_opt_mismatches']}, sl={u_rep['safe_legal_mismatches']}) -> {u_out}"
    )

    summary = {"kb_queries_v1": q_rep, "kb_uncertain_v1": u_rep}
    res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    assert q_rep["ref_mismatches"] == 0, f"Queries mismatch: {q_rep}"
    assert u_rep["expected_mismatches"] == 0, f"Uncertain mismatch: {u_rep}"


if __name__ == "__main__":
    main()
