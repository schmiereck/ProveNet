"""Experiment 36: NetResearch x ProveNet K1 Bit-Prüfung (4.352 kb_queries_k1)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.netresearch_kb import (
    KB_TICKS,
    build_kb_liberty_wave_genome,
    evaluate_kb_queries_csv,
)


def main() -> None:
    nr_dir = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
    queries_csv = nr_dir / "kb_queries_k1.csv"
    queries_exp_csv = nr_dir / "kb_queries_k1_expected.csv"

    brains_dir = Path(__file__).resolve().parent / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    q_out = brains_dir / "exp36_kb_queries_k1_predictions.csv"
    res_json = brains_dir / "exp36_kb_k1_results.json"

    genome = build_kb_liberty_wave_genome()
    print("=== Experiment 36: K1 Bit-Prüfung (10.5-B ProveNet LayerStack) ===")

    q_rep = evaluate_kb_queries_csv(
        queries_csv, q_out, genome=genome, ticks=KB_TICKS, expected_csv=queries_exp_csv
    )
    print(
        f"(1) kb_queries_k1: {q_rep['boards']} Bretter ({q_rep['masks']} Masken) "
        f"in {q_rep['time_sec']:.2f} s -> ref_mismatches={q_rep['ref_mismatches']}, "
        f"expected_mismatches={q_rep['expected_mismatches']} -> {q_out}"
    )

    summary = {"kb_queries_k1": q_rep}
    res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    assert q_rep["ref_mismatches"] == 0, f"K1 queries ref mismatch: {q_rep}"
    assert q_rep["expected_mismatches"] == 0, f"K1 queries expected mismatch: {q_rep}"


if __name__ == "__main__":
    main()
