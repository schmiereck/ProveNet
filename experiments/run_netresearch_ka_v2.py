"""Experiment 37: NetResearch x ProveNet K-A v2 — Kontraktions-bewiesene Synthese auf geschriebenen Codes."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.netresearch_ka import (
    export_ka_c99_and_verify,
    export_ka_truth_table_csv,
)
from src.netresearch_ka_v1 import (
    build_empirical_transition_model,
    evaluate_policy_in_mdp,
    load_ka_v2_transitions_csv,
    save_ka_v1_summary_json,
    synthesize_ka_v2_params,
)


def _run_seed_cv(arr: np.ndarray, seeds: np.ndarray, writer: str) -> list[dict[str, Any]]:
    """2-fach Seed-Kreuzvalidierung (seed=0 <-> seed=1) auf ungesehenen Episoden."""
    folds: list[dict[str, Any]] = []
    for tr_seed, te_seed in ((0, 1), (1, 0)):
        arr_tr = arr[seeds == tr_seed]
        arr_te = arr[seeds == te_seed]
        res_tr = synthesize_ka_v2_params(arr_tr, label=f"{writer}_cv_{tr_seed}_to_{te_seed}", min_n=40, margin=0.025)
        mdp_te = build_empirical_transition_model(arr_te, alpha=1.0)

        from src.netresearch_ka import KAParams, eval_ka_integer_spec
        from src.netresearch_ka_v1 import _CODES_257

        v1b_ref = KAParams(t1=7, s1=0, t2=11, s2=0, r_off=-6, c_off=1, kx=1, ky=1, dead_l1=1, oov_action=5)
        pi_v1b = eval_ka_integer_spec(_CODES_257, v1b_ref)
        pi_base = eval_ka_integer_spec(_CODES_257, res_tr["params"])
        pi_res = res_tr["table"][_CODES_257].astype(np.int32)

        folds.append({
            "train_seed": tr_seed,
            "test_seed": te_seed,
            "num_patches": res_tr["num_patches"],
            "v1b_h8": evaluate_policy_in_mdp(pi_v1b, mdp_te, horizon=8),
            "base_h8": evaluate_policy_in_mdp(pi_base, mdp_te, horizon=8),
            "residual_h8": evaluate_policy_in_mdp(pi_res, mdp_te, horizon=8),
            "v1b_h10": evaluate_policy_in_mdp(pi_v1b, mdp_te, horizon=10),
            "base_h10": evaluate_policy_in_mdp(pi_base, mdp_te, horizon=10),
            "residual_h10": evaluate_policy_in_mdp(pi_res, mdp_te, horizon=10),
        })
    return folds


def _run_writer(
    trans_csv: Path,
    writer: str,
    brains_dir: Path,
) -> dict[str, Any]:
    arr, seeds = load_ka_v2_transitions_csv(trans_csv, writer=writer)
    cv_folds = _run_seed_cv(arr, seeds, writer)

    t0 = time.perf_counter()
    res = synthesize_ka_v2_params(arr, label=f"v2_{writer}", min_n=60, margin=0.025)
    synth_sec = time.perf_counter() - t0

    csv_out = brains_dir / f"ka_truth_table_v2_{writer}.csv"
    genome_out = brains_dir / f"exp37_ka_v2_{writer}_genome.npy"
    c99_out = brains_dir / f"exp37_ka_v2_{writer}_c99.c"

    np.save(genome_out, res["genome"])
    export_ka_truth_table_csv(res["table"], csv_out)
    c99_report = export_ka_c99_and_verify(res["genome"], res["ticks"], res["table"], c99_out)

    assert res["compiler_mismatches"] == 0, f"{writer} compiler mismatches: {res['compiler_mismatches']}"
    assert res["formal_verification"]["all_proved"] is True, f"{writer} proofs failed: {res['formal_verification']}"
    assert c99_report["mismatches"] == 0, f"{writer} C99 mismatches: {c99_report}"

    m8 = res["mdp_metrics_h8"]
    v8 = res["v1b_mdp_metrics_h8"]
    m10 = res["mdp_metrics_h10"]
    v10 = res["v1b_mdp_metrics_h10"]
    cv_h8_res_s0 = 0.5 * (cv_folds[0]["residual_h8"]["terminal_side0"] + cv_folds[1]["residual_h8"]["terminal_side0"])
    cv_h8_res_s1 = 0.5 * (cv_folds[0]["residual_h8"]["terminal_side1"] + cv_folds[1]["residual_h8"]["terminal_side1"])
    cv_h8_v1b_s0 = 0.5 * (cv_folds[0]["v1b_h8"]["terminal_side0"] + cv_folds[1]["v1b_h8"]["terminal_side0"])
    cv_h8_v1b_s1 = 0.5 * (cv_folds[0]["v1b_h8"]["terminal_side1"] + cv_folds[1]["v1b_h8"]["terminal_side1"])

    print(
        f"[v2_{writer}] transitions={res['transitions']}, patches={res['num_patches']}, synth={synth_sec:.2f}s | "
        f"params={res['params']}\n"
        f"  M_hat H=8 : res=({m8['terminal_side0']:.4f}/{m8['terminal_side1']:.4f}, obj={m8['objective']:.4f}) vs "
        f"v1b=({v8['terminal_side0']:.4f}/{v8['terminal_side1']:.4f}, obj={v8['objective']:.4f})\n"
        f"  M_hat H=10: res=({m10['terminal_side0']:.4f}/{m10['terminal_side1']:.4f}, obj={m10['objective']:.4f}) vs "
        f"v1b=({v10['terminal_side0']:.4f}/{v10['terminal_side1']:.4f}, obj={v10['objective']:.4f})\n"
        f"  2-Fold CV H=8: res=({cv_h8_res_s0:.4f}/{cv_h8_res_s1:.4f}) vs v1b=({cv_h8_v1b_s0:.4f}/{cv_h8_v1b_s1:.4f})\n"
        f"  Ring1D(4) shape={res['genome'].shape}, ticks={res['ticks']}, 4/4 PROVED, "
        f"C99 .text={c99_report['obj_size']['text_bytes']} B, c99_mm={c99_report['mismatches']}/65536 -> {csv_out}"
    )

    return {
        "writer": writer,
        "transitions": res["transitions"],
        "synth_time_sec": round(synth_sec, 3),
        "params": asdict(res["params"]),
        "num_patches": res["num_patches"],
        "residual_patches": {str(k): int(v) for k, v in sorted(res["residual_patches"].items())},
        "med_dr": res["med_dr"],
        "med_dc": res["med_dc"],
        "mdp_metrics_h8": m8,
        "mdp_metrics_h10": m10,
        "base_mdp_metrics_h8": res["base_mdp_metrics_h8"],
        "base_mdp_metrics_h10": res["base_mdp_metrics_h10"],
        "v1b_mdp_metrics_h8": v8,
        "v1b_mdp_metrics_h10": v10,
        "seed_cv_2fold": cv_folds,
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
    nr_dir = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
    trans_csv = nr_dir / "ka_v2_transitions.csv"
    brains_dir = Path(__file__).resolve().parent / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)

    print("=== Experiment 37: NetResearch x ProveNet K-A v2 (Synthese auf geschriebenen Codes) ===")
    rep_enc = _run_writer(trans_csv, "enc", brains_dir)
    rep_long = _run_writer(trans_csv, "long", brains_dir)

    summary = {
        "experiment": "Exp. 37: NetResearch x ProveNet K-A v2 (Written-Code Residual MDP Synthesis)",
        "source_csv": str(trans_csv),
        "v2_enc": rep_enc,
        "v2_long": rep_long,
    }
    save_ka_v1_summary_json(summary, brains_dir / "exp37_netresearch_ka_v2.json")


if __name__ == "__main__":
    main()
