"""Experiment 38: NetResearch x ProveNet K-A v3 — Zeitkontext-Synthese (cur + Konsens-Bewegungspatches)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.netresearch_ka import (
    eval_ka_ctx_integer_spec,
    export_ka_c99_and_verify,
    export_ka_truth_table_csv,
)
from src.netresearch_ka_v1 import (
    _code_to_motion_key,
    build_motion_context_mdp,
    evaluate_policy_in_motion_mdp,
    load_ka_v3_transitions_csv,
    save_ka_v1_summary_json,
    synthesize_ka_v3_ctx_params,
)


def _table_to_motion_policy(table_65536: np.ndarray, sample_codes: dict[int, int]) -> np.ndarray:
    pi = np.empty(2305, dtype=np.int32)
    for mk in range(2304):
        pi[mk] = int(table_65536[sample_codes[mk]])
    pi[2304] = int(table_65536[0xFFFF])
    return pi


def _build_rep_codes() -> dict[int, int]:
    """Repräsentativer 16-Bit Code je Motion-State `0..2303` zum schnellen Policy-Mapping."""
    reps: dict[int, int] = {}
    for c in range(65536):
        if c == 0xFFFF:
            continue
        mk = _code_to_motion_key(c)
        if mk not in reps:
            reps[mk] = c
    for mk in range(2304):
        if mk not in reps:
            # Randfälle wo z.B. hr==0 und hr<pr nicht existiert: nutze beliebigen cur_s Code
            reps[mk] = (7 << 12) | (7 << 8) | (mk & 0xFF)
    return reps


def _run_seed_cv(arr: np.ndarray, seeds: np.ndarray) -> list[dict[str, Any]]:
    """Leckfreie 2-fach Seed-Kreuzvalidierung (`seed=0 <-> seed=1`)."""
    reps = _build_rep_codes()
    folds: list[dict[str, Any]] = []
    for tr_seed, te_seed in ((0, 1), (1, 0)):
        arr_tr = arr[seeds == tr_seed]
        res_tr = synthesize_ka_v3_ctx_params(
            arr_tr,
            seeds=None,
            label=f"v3_cv_{tr_seed}_to_{te_seed}",
            cur_min_n=40,
            cur_margin=0.025,
            motion_min_n_half=10,
            motion_margin=0.03,
        )
        mdp_te = build_motion_context_mdp(arr[seeds == te_seed])
        tbl_cur = eval_ka_ctx_integer_spec(
            np.arange(65536, dtype=np.uint16),
            res_tr["params"],
            cur_patches=res_tr["cur_patches"],
            motion_patches=None,
        )
        pi_cur = _table_to_motion_policy(tbl_cur, reps)
        pi_ctx = _table_to_motion_policy(res_tr["table"], reps)
        folds.append({
            "train_seed": tr_seed,
            "test_seed": te_seed,
            "num_cur_patches": res_tr["num_cur_patches"],
            "num_motion_patches": res_tr["num_motion_patches"],
            "cur_only_h8": evaluate_policy_in_motion_mdp(pi_cur, mdp_te, horizon=8),
            "ctx_h8": evaluate_policy_in_motion_mdp(pi_ctx, mdp_te, horizon=8),
            "cur_only_h10": evaluate_policy_in_motion_mdp(pi_cur, mdp_te, horizon=10),
            "ctx_h10": evaluate_policy_in_motion_mdp(pi_ctx, mdp_te, horizon=10),
        })
    return folds


def _fmt_motion_key(mk: int) -> str:
    cur_s = mk & 0xFF
    mbin = mk >> 8
    dr_s = (mbin // 3) - 1
    dc_s = (mbin % 3) - 1
    return f"cur=({cur_s >> 4},{cur_s & 0xF}),dir=({dr_s:+d},{dc_s:+d})"


def main() -> None:
    nr_dir = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
    trans_csv = nr_dir / "ka_v3_transitions.csv"
    brains_dir = Path(__file__).resolve().parent / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)

    arr, seeds = load_ka_v3_transitions_csv(trans_csv)
    print("=== Experiment 38: NetResearch x ProveNet K-A v3 (Code mit Zeitkontext) ===")

    cv_folds = _run_seed_cv(arr, seeds)
    t0 = time.perf_counter()
    res = synthesize_ka_v3_ctx_params(
        arr,
        seeds=seeds,
        label="v3_ctx_all",
        cur_min_n=60,
        cur_margin=0.025,
        motion_min_n_half=15,
        motion_margin=0.03,
    )
    synth_sec = time.perf_counter() - t0

    csv_out = brains_dir / "ka_truth_table_v3.csv"
    genome_out = brains_dir / "exp38_ka_v3_genome.npy"
    c99_out = brains_dir / "exp38_ka_v3_c99.c"
    np.save(genome_out, res["genome"])
    export_ka_truth_table_csv(res["table"], csv_out)
    c99_report = export_ka_c99_and_verify(res["genome"], res["ticks"], res["table"], c99_out)

    assert res["compiler_mismatches"] == 0, f"K-A v3 compiler mismatches: {res['compiler_mismatches']}"
    assert res["formal_verification"]["all_proved"] is True, f"K-A v3 proofs failed: {res['formal_verification']}"
    assert c99_report["mismatches"] == 0, f"K-A v3 C99 mismatches: {c99_report}"

    c8 = res["cur_motion_metrics_h8"]
    m8 = res["ctx_motion_metrics_h8"]
    c10 = res["cur_motion_metrics_h10"]
    m10 = res["ctx_motion_metrics_h10"]
    cv_cur_h8_s0 = 0.5 * (cv_folds[0]["cur_only_h8"]["terminal_side0"] + cv_folds[1]["cur_only_h8"]["terminal_side0"])
    cv_cur_h8_s1 = 0.5 * (cv_folds[0]["cur_only_h8"]["terminal_side1"] + cv_folds[1]["cur_only_h8"]["terminal_side1"])
    cv_ctx_h8_s0 = 0.5 * (cv_folds[0]["ctx_h8"]["terminal_side0"] + cv_folds[1]["ctx_h8"]["terminal_side0"])
    cv_ctx_h8_s1 = 0.5 * (cv_folds[0]["ctx_h8"]["terminal_side1"] + cv_folds[1]["ctx_h8"]["terminal_side1"])

    print(
        f"[v3_ctx] transitions={res['transitions']}, cur_patches={res['num_cur_patches']}, "
        f"motion_patches={res['num_motion_patches']}, synth={synth_sec:.2f}s | params={res['params']}\n"
        f"  M_motion H=8 : ctx=({m8['terminal_side0']:.4f}/{m8['terminal_side1']:.4f}, obj={m8['objective']:.4f}) vs "
        f"cur_only=({c8['terminal_side0']:.4f}/{c8['terminal_side1']:.4f}, obj={c8['objective']:.4f})\n"
        f"  M_motion H=10: ctx=({m10['terminal_side0']:.4f}/{m10['terminal_side1']:.4f}, obj={m10['objective']:.4f}) vs "
        f"cur_only=({c10['terminal_side0']:.4f}/{c10['terminal_side1']:.4f}, obj={c10['objective']:.4f})\n"
        f"  2-Fold CV H=8: ctx=({cv_ctx_h8_s0:.4f}/{cv_ctx_h8_s1:.4f}) vs cur_only=({cv_cur_h8_s0:.4f}/{cv_cur_h8_s1:.4f})\n"
        f"  Ring1D(4) shape={res['genome'].shape}, ticks={res['ticks']}, 4/4 PROVED, "
        f"C99 .text={c99_report['obj_size']['text_bytes']} B, c99_mm={c99_report['mismatches']}/65536 -> {csv_out}"
    )
    print("  Consensus motion_patches:")
    for mk, act in sorted(res["motion_patches"].items()):
        print(f"    {_fmt_motion_key(mk)} -> action={act}")

    summary = {
        "experiment": "Exp. 38: NetResearch x ProveNet K-A v3 (Temporal-Context MDP Synthesis)",
        "source_csv": str(trans_csv),
        "transitions": res["transitions"],
        "synth_time_sec": round(synth_sec, 3),
        "params": asdict(res["params"]),
        "num_cur_patches": res["num_cur_patches"],
        "cur_patches": {str(k): int(v) for k, v in sorted(res["cur_patches"].items())},
        "num_motion_patches": res["num_motion_patches"],
        "motion_patches": {str(k): int(v) for k, v in sorted(res["motion_patches"].items())},
        "motion_patches_human": {_fmt_motion_key(mk): int(act) for mk, act in sorted(res["motion_patches"].items())},
        "base_motion_metrics_h8": res["base_motion_metrics_h8"],
        "base_motion_metrics_h10": res["base_motion_metrics_h10"],
        "cur_motion_metrics_h8": c8,
        "cur_motion_metrics_h10": c10,
        "ctx_motion_metrics_h8": m8,
        "ctx_motion_metrics_h10": m10,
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
    save_ka_v1_summary_json(summary, brains_dir / "exp38_netresearch_ka_v3.json")


if __name__ == "__main__":
    main()
