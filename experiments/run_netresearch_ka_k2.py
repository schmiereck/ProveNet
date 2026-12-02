"""Experiment 39 (NetResearch x ProveNet K2.1): Synthese auf dem freien Code (`b16` & `b8`).

Erzeugt die vier größenbeschränkten Bit-Entscheidungsbaum-Programme (`tiny <= 16`,
`small <= 32` innere Knoten x `b16`, `b8`), kompiliert sie bit-exakt auf `Ring1D(4)`,
verifiziert sie formal über alle 65.536 Codes (`4/4 PROVED` inkl. Bit-Träger-Invarianz)
und per Bare-Metal C99 (`0/65.536` Fehler) und exportiert die vier CSV-Wahrheitstabellen:
- `experiments/brains/k2_T_tiny_b16.csv`
- `experiments/brains/k2_T_small_b16.csv`
- `experiments/brains/k2_T_tiny_b8.csv`
- `experiments/brains/k2_T_small_b8.csv`
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.netresearch_ka_k2 import (
    K2TreeBranch,
    K2TreeLeaf,
    K2TreeNode,
    load_k2_tuples_csv,
    synthesize_and_verify_k2_model,
)

NETRESEARCH_DIR = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
B16_TUPLES_CSV = NETRESEARCH_DIR / "k2_k20_b16_tuples.csv"
B8_TUPLES_CSV = NETRESEARCH_DIR / "k2_k20_b8_tuples.csv"

BRAINS_DIR = ROOT / "experiments" / "brains"
GENOMES_DIR = ROOT / "experiments" / "genomes"


def _tree_to_dict(node: K2TreeNode) -> dict[str, Any]:
    if isinstance(node, K2TreeLeaf):
        return {"action": int(node.action)}
    assert isinstance(node, K2TreeBranch)
    return {
        "bit": int(node.bit),
        "lo": _tree_to_dict(node.lo),
        "hi": _tree_to_dict(node.hi),
    }


def main() -> None:
    BRAINS_DIR.mkdir(parents=True, exist_ok=True)
    GENOMES_DIR.mkdir(parents=True, exist_ok=True)

    ds_b16 = load_k2_tuples_csv(B16_TUPLES_CSV, n_bits=16)
    ds_b8 = load_k2_tuples_csv(B8_TUPLES_CSV, n_bits=8)

    configs = [
        ("k2_T_tiny_b16", ds_b16, 16),
        ("k2_T_small_b16", ds_b16, 32),
        ("k2_T_tiny_b8", ds_b8, 16),
        ("k2_T_small_b8", ds_b8, 32),
    ]

    results_json: dict[str, Any] = {
        "experiment": 39,
        "task": "NetResearch x ProveNet K2.1 (K2.0 free-code tree/ROBDD synthesis)",
        "datasets": {
            "b16": {
                "path": str(B16_TUPLES_CSV),
                "total_rows": ds_b16.total_rows,
                "unique_codes": ds_b16.unique_codes,
                "lut_ceiling_overall": ds_b16.hist.lut_ceiling_overall,
                "lut_ceiling_side0": ds_b16.hist.lut_ceiling_side0,
                "lut_ceiling_side1": ds_b16.hist.lut_ceiling_side1,
            },
            "b8": {
                "path": str(B8_TUPLES_CSV),
                "total_rows": ds_b8.total_rows,
                "unique_codes": ds_b8.unique_codes,
                "lut_ceiling_overall": ds_b8.hist.lut_ceiling_overall,
                "lut_ceiling_side0": ds_b8.hist.lut_ceiling_side0,
                "lut_ceiling_side1": ds_b8.hist.lut_ceiling_side1,
            },
        },
        "models": {},
    }

    for label, ds, max_nodes in configs:
        csv_path = BRAINS_DIR / f"{label}.csv"
        c_path = BRAINS_DIR / f"{label}.c"
        genome_path = GENOMES_DIR / f"exp39_{label}_genome.npy"

        res = synthesize_and_verify_k2_model(
            dataset=ds,
            max_nodes=max_nodes,
            label=label,
            csv_out_path=csv_path,
            c_out_path=c_path,
        )
        np.save(genome_path, res["genome"])

        assert res["synthesis"]["internal_nodes"] <= max_nodes
        assert res["compile"]["compile_mismatches_65536"] == 0
        assert res["formal_verification"]["all_proved"] is True
        assert res["c99"] is not None and res["c99"]["mismatches"] == 0
        if ds.n_bits == 8:
            assert res["formal_verification"]["b8_upper_byte_invariant"] is True
            assert all(b in res["formal_verification"]["unused_bits_proved_zero_effect"] for b in range(8, 16))

        ag = res["agreement"]
        syn = res["synthesis"]
        comp = res["compile"]
        cv = res["cv_2fold"]
        c99 = res["c99"]
        print(
            f"[{label}] nodes={syn['internal_nodes']}/{max_nodes} robdd={syn['robdd_nodes']} "
            f"overall={ag['overall_acc']:.4f} (LUT={ag['lut_ceiling_overall']:.4f}) "
            f"side0={ag['side0_acc']:.4f} side1={ag['side1_acc']:.4f} "
            f"cv2={cv['mean_cv_acc']:.4f} "
            f"treeROM={syn['tree_rom_bytes']}B pnROM={comp['provenet_rom_bytes']:.1f}B "
            f"c99_text={c99['obj_size'].get('text_bytes')}B "
            f"formal={res['formal_verification']['all_proved']} c99_err={c99['mismatches']}/65536"
        )

        results_json["models"][label] = {
            "n_bits": res["n_bits"],
            "max_nodes": res["max_nodes"],
            "synthesis": syn,
            "compile": comp,
            "formal_verification": res["formal_verification"],
            "agreement": ag,
            "cv_2fold": cv,
            "hamming1_stability_pct": res["hamming1_stability_pct"],
            "c99": c99,
            "csv_path": str(csv_path.relative_to(ROOT)),
            "c_path": str(c_path.relative_to(ROOT)),
            "genome_path": str(genome_path.relative_to(ROOT)),
            "tree": _tree_to_dict(res["tree"]),
        }

    out_json = BRAINS_DIR / "exp39_netresearch_ka_k2.json"
    out_json.write_text(json.dumps(results_json, indent=2), encoding="utf-8")
    print(f"Saved Experiment 39 summary -> {out_json}")


if __name__ == "__main__":
    main()
