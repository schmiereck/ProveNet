"""Experiment 32: NetResearch x ProveNet K-A v1 — Selbstlernende 12-Bit Arm-Synthese aus R6-Tagesdaten."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.netresearch_ka import export_ka_c99_and_verify, export_ka_truth_table_csv
from src.netresearch_ka_v1 import (
    load_ka_v1_transitions_csv,
    save_ka_v1_summary_json,
    synthesize_ka_v1_params,
)


def _run_variant(
    arr: np.ndarray,
    label: str,
    csv_out: Path,
    genome_out: Path,
    c99_out: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = synthesize_ka_v1_params(arr, label=label)
    synth_sec = time.perf_counter() - t0

    np.save(genome_out, res["genome"])
    export_ka_truth_table_csv(res["table"], csv_out)
    c99_report = export_ka_c99_and_verify(res["genome"], res["ticks"], res["table"], c99_out)

    assert res["compiler_mismatches"] == 0, f"{label} compiler mismatches: {res['compiler_mismatches']}"
    assert res["formal_verification"]["all_proved"] is True, f"{label} proofs failed"
    assert c99_report["mismatches"] == 0, f"{label} C99 mismatches: {c99_report}"

    m = res["mdp_metrics"]
    v0m = res["v0_mdp_metrics"]
    print(
        f"[{label}] transitions={res['transitions']}, synth={synth_sec:.2f}s | "
        f"params={res['params']}\n"
        f"  M_hat H=10 terminal near: s0={m['terminal_side0']:.4f}, s1={m['terminal_side1']:.4f} "
        f"(v0 in M_hat: s0={v0m['terminal_side0']:.4f}, s1={v0m['terminal_side1']:.4f})\n"
        f"  Ring1D(4) shape={res['genome'].shape}, ticks={res['ticks']}, "
        f"4/4 PROVED, C99 .text={c99_report['obj_size']['text_bytes']} B, "
        f"c99_mm={c99_report['mismatches']}/65536 -> {csv_out}"
    )

    return {
        "label": label,
        "transitions": res["transitions"],
        "synth_time_sec": round(synth_sec, 3),
        "params": asdict(res["params"]),
        "med_dr": res["med_dr"],
        "med_dc": res["med_dc"],
        "mdp_metrics": res["mdp_metrics"],
        "v0_mdp_metrics": res["v0_mdp_metrics"],
        "genome_shape": list(res["genome"].shape),
        "ticks": res["ticks"],
        "compiler_mismatches": res["compiler_mismatches"],
        "formal_verification": res["formal_verification"],
        "c99_export": c99_report,
        "outputs": {
            "truth_table_csv": str(csv_out),
            "genome_npy": str(genome_out),
            "c99_kernel": str(c99_out),
        },
    }


def main() -> None:
    trans_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\ka_v1_transitions.csv")
    arr = load_ka_v1_transitions_csv(trans_csv)

    brains_dir = Path(__file__).resolve().parent / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)

    print("=== Experiment 32: NetResearch x ProveNet K-A v1 (ohne Expertenetiketten) ===")
    rep_v1a = _run_variant(
        arr[arr[:, 0] == 1],
        label="v1a_day1",
        csv_out=brains_dir / "ka_truth_table_v1a.csv",
        genome_out=brains_dir / "exp32_ka_v1a_genome.npy",
        c99_out=brains_dir / "exp32_ka_v1a_c99.c",
    )
    rep_v1b = _run_variant(
        arr,
        label="v1b_all_days",
        csv_out=brains_dir / "ka_truth_table_v1b.csv",
        genome_out=brains_dir / "exp32_ka_v1b_genome.npy",
        c99_out=brains_dir / "exp32_ka_v1b_c99.c",
    )

    summary = {
        "experiment": "Exp. 32: NetResearch x ProveNet K-A v1 (Self-Experience MDP Synthesis)",
        "source_csv": str(trans_csv),
        "total_transitions": int(len(arr)),
        "v1a_day1": rep_v1a,
        "v1b_all_days": rep_v1b,
    }
    save_ka_v1_summary_json(summary, brains_dir / "exp32_netresearch_ka_v1.json")


if __name__ == "__main__":
    main()
