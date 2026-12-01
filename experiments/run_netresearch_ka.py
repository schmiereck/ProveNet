"""Experiment 30: NetResearch x ProveNet Kopplung Stufe A (K-A: Zertifizierter 12-Bit Arm-Servo)."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.netresearch_ka import (
    compile_ka_to_provenet_genome,
    eval_ka_integer_spec,
    evaluate_ka_provenet_all_65536,
    export_ka_c99_and_verify,
    export_ka_truth_table_csv,
    load_ka_csv,
    synthesize_ka_params_side0,
    verify_ka_provenet_formal,
)


def _octant_near1_acc(pred: np.ndarray, truth: np.ndarray) -> float:
    """Genauigkeit mit +-1 Oktant Toleranz auf Bewegungsaktionen 1..8 (exakt für Stop 0)."""
    exact = pred == truth
    both_move = (pred >= 1) & (truth >= 1)
    diff = np.abs(pred - truth)
    circ = np.minimum(diff, 8 - diff)
    near1 = exact | (both_move & (circ <= 1))
    return float(np.mean(near1))


def _eval_split(
    table: np.ndarray,
    codes: np.ndarray,
    actions: np.ndarray,
    sides: np.ndarray,
    ceil_all: float,
    ceil_pract: float,
    ceil_held: float,
) -> dict[str, Any]:
    pred = table[codes]
    m0 = sides == 0
    m1 = sides == 1
    m1_vis = m1 & (codes != np.uint16(0xFFFF))

    acc_all = float(np.mean(pred == actions))
    acc_0 = float(np.mean(pred[m0] == actions[m0]))
    acc_1 = float(np.mean(pred[m1] == actions[m1]))
    acc_1_vis = float(np.mean(pred[m1_vis] == actions[m1_vis])) if np.any(m1_vis) else 0.0
    oov_share_1 = float(np.mean(codes[m1] == np.uint16(0xFFFF))) if np.any(m1) else 0.0

    per_action_held: dict[str, dict[str, float | int]] = {}
    for a in range(9):
        ma = m1 & (actions == a)
        cnt = int(np.sum(ma))
        if cnt == 0:
            per_action_held[str(a)] = {"count": 0, "exact_acc": 0.0, "near1_acc": 0.0}
        else:
            p_a = pred[ma]
            t_a = actions[ma]
            per_action_held[str(a)] = {
                "count": cnt,
                "exact_acc": float(np.mean(p_a == t_a)),
                "near1_acc": _octant_near1_acc(p_a, t_a),
            }

    return {
        "n_all": int(codes.size),
        "n_practised_side0": int(np.sum(m0)),
        "n_held_side1": int(np.sum(m1)),
        "acc_all": acc_all,
        "acc_practised_side0": acc_0,
        "acc_held_side1": acc_1,
        "acc_held_visible_side1": acc_1_vis,
        "oov_share_held_side1": oov_share_1,
        "near1_all": _octant_near1_acc(pred, actions),
        "near1_practised_side0": _octant_near1_acc(pred[m0], actions[m0]),
        "near1_held_side1": _octant_near1_acc(pred[m1], actions[m1]),
        "pct_ceiling_all": 100.0 * acc_all / ceil_all,
        "pct_ceiling_practised_side0": 100.0 * acc_0 / ceil_pract,
        "pct_ceiling_held_side1": 100.0 * acc_1 / ceil_held,
        "per_action_held_side1": per_action_held,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    nr_dir = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
    train_csv = nr_dir / "arm_codes_train.csv"
    test_csv = nr_dir / "arm_codes_test.csv"
    ceiling_json = nr_dir / "arm_ceiling.json"

    ceil = json.loads(ceiling_json.read_text(encoding="utf-8"))

    print("=== Experiment 30: NetResearch x ProveNet K-A (Strict Blind side=0 -> side=1) ===")
    synth = synthesize_ka_params_side0(train_csv)
    params = synth["params"]
    nowarp_params = synth["no_warp_params"]
    lut_side0 = synth["lut_side0"]
    print(f"Synthesised purely from side==0 ({synth['train_side0_samples']} samples, {synth['train_side0_unique_codes']} unique codes):")
    print(f"  ProveNet_Fovea  params : {params}")
    print(f"  ProveNet_NoWarp params : {nowarp_params}")
    print(f"  Train side==0 accuracy : Fovea={synth['train_side0_acc']:.4f}, NoWarp={synth['no_warp_train_side0_acc']:.4f}")

    # 1. Compile 12-Bit Ring1D(4) genomes and verify 0/65536 mismatches vs integer spec
    genome_fovea, ticks_fovea = compile_ka_to_provenet_genome(params)
    table_fovea = evaluate_ka_provenet_all_65536(genome_fovea, ticks_fovea)
    spec_fovea = eval_ka_integer_spec(np.arange(65536, dtype=np.uint16), params)
    mism_fovea = int(np.sum(table_fovea != spec_fovea))
    if mism_fovea != 0:
        raise RuntimeError(f"ProveNet_Fovea mismatch count: {mism_fovea}")

    genome_nowarp, ticks_nowarp = compile_ka_to_provenet_genome(nowarp_params)
    table_nowarp = evaluate_ka_provenet_all_65536(genome_nowarp, ticks_nowarp)
    spec_nowarp = eval_ka_integer_spec(np.arange(65536, dtype=np.uint16), nowarp_params)
    mism_nowarp = int(np.sum(table_nowarp != spec_nowarp))
    if mism_nowarp != 0:
        raise RuntimeError(f"ProveNet_NoWarp mismatch count: {mism_nowarp}")

    print(f"Compiled Ring1D(4) 12-Bit Fovea : shape={genome_fovea.shape}, ticks={ticks_fovea}, mismatches={mism_fovea}/65536")
    print(f"Compiled Ring1D(4) 12-Bit NoWarp: shape={genome_nowarp.shape}, ticks={ticks_nowarp}, mismatches={mism_nowarp}/65536")

    # 2. Formal AIG verification across ALL 65536 codes
    formal_res = verify_ka_provenet_formal(genome_fovea, ticks_fovea, params)
    print(f"Formal AIG Verification: all_proved={formal_res['all_proved']}")
    for name, info in formal_res["theorems"].items():
        print(f"  {name:28s}: {info['status']} ({info['tier']}, vars={info['vars']}, gates={info['gates']}, {info['time_sec']*1000:.2f} ms)")

    # 3. Export 65,536-row truth table CSV + Bare-Metal C99 verification
    csv_out = root / "experiments" / "brains" / "exp30_ka_arm_truth_table.csv"
    c_out = root / "exports" / "ka_arm_provenet.c"
    export_ka_truth_table_csv(table_fovea, csv_out)
    c_res = export_ka_c99_and_verify(genome_fovea, ticks_fovea, table_fovea, c_out)
    print(
        f"Exported CSV -> {csv_out} (65536 rows)\n"
        f"Exported C99 -> {c_out}: mismatches={c_res['mismatches']}/65536, "
        f"ns/call={c_res['ns_per_call']:.1f}, .text={c_res['obj_size']['text_bytes']} B, "
        f"flash={c_res['obj_size']['flash_total_bytes']} B"
    )

    # 4. Blind Evaluation on Train (full) and Held-out Test
    tr_codes, tr_actions, tr_sides = load_ka_csv(train_csv)
    te_codes, te_actions, te_sides = load_ka_csv(test_csv)

    tr_s0_unique = set(np.unique(tr_codes[tr_sides == 0]).tolist())
    te_s1_codes = te_codes[te_sides == 1]
    te_s1_unseen_mask = np.array([int(c) not in tr_s0_unique for c in te_s1_codes], dtype=bool)
    te_s1_unseen_share = float(np.mean(te_s1_unseen_mask))

    models = {
        "ProveNet_Fovea": table_fovea,
        "ProveNet_NoWarp": table_nowarp,
        "Side0_MemorizedLUT": lut_side0,
    }
    eval_train: dict[str, Any] = {}
    eval_test: dict[str, Any] = {}
    for mname, mtable in models.items():
        eval_train[mname] = _eval_split(
            mtable,
            tr_codes,
            tr_actions,
            tr_sides,
            ceil["train"]["ceiling_all"],
            ceil["train"]["ceiling_practised"],
            ceil["train"]["ceiling_held"],
        )
        eval_test[mname] = _eval_split(
            mtable,
            te_codes,
            te_actions,
            te_sides,
            ceil["test"]["ceiling_all"],
            ceil["test"]["ceiling_practised"],
            ceil["test"]["ceiling_held"],
        )

    print("\n--- BLIND TEST RESULTS (arm_codes_test.csv) ---")
    print(f"Held (side==1) codes unseen in train side==0: {te_s1_unseen_share*100:.2f}%")
    print(f"{'Model':22s} | {'Pract (s=0)':11s} | {'Held (s=1)':11s} | {'All':11s} | {'Held %Ceil':10s} | {'Held +-1':9s}")
    print("-" * 86)
    for mname in ("Side0_MemorizedLUT", "ProveNet_NoWarp", "ProveNet_Fovea"):
        r = eval_test[mname]
        print(
            f"{mname:22s} | {r['acc_practised_side0']:11.4f} | {r['acc_held_side1']:11.4f} | "
            f"{r['acc_all']:11.4f} | {r['pct_ceiling_held_side1']:9.2f}% | {r['near1_held_side1']:9.4f}"
        )
    print(
        f"{'Bayes_Ceiling':22s} | {ceil['test']['ceiling_practised']:11.4f} | "
        f"{ceil['test']['ceiling_held']:11.4f} | {ceil['test']['ceiling_all']:11.4f} | {'100.00%':10s} | {'-':9s}"
    )

    out_json = root / "experiments" / "brains" / "exp30_netresearch_ka.json"
    payload = {
        "experiment": "Exp 30 - NetResearch x ProveNet Kopplung Stufe A (K-A)",
        "blind_protocol": {
            "synthesized_strictly_on": "arm_codes_train.csv where side == 0",
            "train_side0_samples": synth["train_side0_samples"],
            "train_side0_unique_codes": synth["train_side0_unique_codes"],
            "test_held_unseen_in_train_side0_share": te_s1_unseen_share,
        },
        "params_fovea": asdict(params),
        "params_nowarp": asdict(nowarp_params),
        "genome": {
            "fovea_shape": list(genome_fovea.shape),
            "fovea_ticks": ticks_fovea,
            "fovea_compiler_mismatches": mism_fovea,
            "nowarp_shape": list(genome_nowarp.shape),
            "nowarp_ticks": ticks_nowarp,
            "nowarp_compiler_mismatches": mism_nowarp,
            "isa_bits": 12,
            "topology": "Ring1D(4)",
            "coupling_mode": "opcode",
        },
        "formal_verification": formal_res,
        "c99_export": {
            "path": str(c_out.relative_to(root)),
            "csv_truth_table_path": str(csv_out.relative_to(root)),
            **c_res,
        },
        "ceiling": ceil,
        "train_eval": eval_train,
        "test_eval": eval_test,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {out_json}")


if __name__ == "__main__":
    main()
