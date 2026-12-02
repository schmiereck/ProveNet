"""Experiment 33: NetResearch x ProveNet K-B v2 Bit-Prüfung (3.556 kb_pess_v2 + 14.192 kb_queries_v2)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.netresearch_kb import (
    KB_TICKS,
    build_kb_liberty_wave_genome,
    evaluate_kb_pess_v2_csv,
    evaluate_kb_queries_csv,
)


def main() -> None:
    nr_dir = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
    pess_csv = nr_dir / "kb_pess_v2_expected.csv"
    queries_csv = nr_dir / "kb_queries_v2.csv"

    brains_dir = Path(__file__).resolve().parent / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    pess_out = brains_dir / "exp33_kb_pess_v2_predictions.csv"
    q_out = brains_dir / "exp33_kb_queries_v2_predictions.csv"
    res_json = brains_dir / "exp33_kb_v2_results.json"

    genome = build_kb_liberty_wave_genome()
    print("=== Experiment 33: K-B v2 Bit-Prüfung (10.5-B ProveNet-LayerStack + Fixpunkt-Zeuge) ===")

    pess_rep = evaluate_kb_pess_v2_csv(pess_csv, pess_out, genome=genome, ticks=KB_TICKS)
    print(
        f"(1) kb_pess_v2: {pess_rep['rows']} Zeilen ({pess_rep['masks']} Masken) in {pess_rep['time_sec']:.2f} s "
        f"-> total_mismatches={pess_rep['total_mismatches']} "
        f"(moves={pess_rep['moves_mismatches']}, cc={pess_rep['cap_certain_mismatches']}, "
        f"rep_fp={pess_rep['reply_cap_any_fp']}, rep_fn={pess_rep['reply_cap_any_fn']}) -> {pess_out}"
    )

    q_rep = evaluate_kb_queries_csv(queries_csv, q_out, genome=genome, ticks=KB_TICKS)
    print(
        f"(2) kb_queries_v2: {q_rep['boards']} Bretter ({q_rep['masks']} Masken) in {q_rep['time_sec']:.2f} s "
        f"-> ref_mismatches={q_rep['ref_mismatches']} -> {q_out}"
    )

    summary = {"kb_pess_v2": pess_rep, "kb_queries_v2": q_rep}
    res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    assert pess_rep["total_mismatches"] == 0, f"K-B v2 pess mismatch: {pess_rep}"
    assert q_rep["ref_mismatches"] == 0, f"K-B v2 queries mismatch: {q_rep}"


if __name__ == "__main__":
    main()
