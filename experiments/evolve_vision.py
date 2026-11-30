"""Experiment 19 (Track A): Evolution & NN-Training fuer 8x8 Ziffern und skalierende 2D-Pfadtopologie."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.topology import HexGrid2D
from src.vision_tasks import (
    DIGITS_TOPO,
    VisionCNNBaseline,
    VisionMLPBaseline,
    count_active_instructions,
    evaluate_vision_genome,
    evolve_vision_genome,
    format_vision_rom,
    prune_vision_genome_exact,
    sample_digits_batch,
    sample_topo_reach_batch,
    train_vision_nn,
)


def _serialize_nn(model: VisionMLPBaseline | VisionCNNBaseline) -> list[list[Any]]:
    return [p.tolist() for p in model.params_list()]


def _run_digits_experiment(brains_dir: Path) -> dict[str, Any]:
    print("=== AUFGABE A1: digits_8x8 (0, 1, 3, 7 | ID & OOD-Rauschen) ===", flush=True)
    tr = sample_digits_batch(1200, np.random.default_rng(100), ood=False)
    val = sample_digits_batch(200, np.random.default_rng(200), ood=False)
    te_id = sample_digits_batch(400, np.random.default_rng(300), ood=False)
    te_ood = sample_digits_batch(400, np.random.default_rng(400), ood=True)

    x_tr = tr.images[:, None, :, :]
    x_id = te_id.images[:, None, :, :]
    x_ood = te_ood.images[:, None, :, :]

    nn_specs: list[VisionMLPBaseline | VisionCNNBaseline] = [
        VisionMLPBaseline(64, None, 4, "Linear-Probe (64->4)", np.random.default_rng(11)),
        VisionMLPBaseline(64, 8, 4, "Tiny-MLP 64-8-4", np.random.default_rng(12)),
        VisionCNNBaseline(1, (4, 4), 4, "global_avg", "Tiny-CNN (c4, 2L)", np.random.default_rng(13)),
        VisionCNNBaseline(1, (12, 12), 4, "global_avg", "Std-CNN (c12, 2L)", np.random.default_rng(14)),
    ]

    results: list[dict[str, Any]] = []
    saved_nns: dict[str, Any] = {}

    for m_i, model in enumerate(nn_specs):
        t0 = time.perf_counter()
        train_vision_nn(model, x_tr, tr.labels, epochs=80, batch_size=64, lr=4e-3, seed=50 + m_i)
        acc_id = float(np.mean(model.predict(x_id) == te_id.labels))
        acc_ood = float(np.mean(model.predict(x_ood) == te_ood.labels))
        dt = time.perf_counter() - t0
        print(
            f"  [NN] {model.name:22s} | Params={model.num_params:4d} ({model.size_bytes:5d} B fp32) | "
            f"ID={acc_id:.4f} | OOD={acc_ood:.4f} | t={dt:.1f}s",
            flush=True,
        )
        results.append({
            "name": model.name,
            "category": "NN",
            "params": model.num_params,
            "bytes": float(model.size_bytes),
            "bytes_int8": float(model.num_params),
            "id_acc": acc_id,
            "ood_acc": acc_ood,
            "train_sec": round(dt, 2),
        })
        saved_nns[model.name] = _serialize_nn(model)

    pn_payload: dict[str, Any] = {}
    configs = (
        ("L1_hom", True, 1),
        ("L2_hom", True, 2),
        ("L1_het", False, 1),
    )
    for idx, (mode_name, is_hom, n_layers) in enumerate(configs):
        t0 = time.perf_counter()
        best_g, info = evolve_vision_genome(
            task="digits_8x8",
            topo=DIGITS_TOPO,
            homogeneous=is_hom,
            num_layers=n_layers,
            num_mods=1,
            mod_len=16,
            pop_size=48,
            generations=110,
            batch_size=80,
            ticks=8,
            seed=42 + idx * 17,
            val_batch=val,
        )
        pruned_g = prune_vision_genome_exact(
            best_g, DIGITS_TOPO, "digits_8x8", val.i_down, val.labels, ticks=8, num_layers=n_layers
        )
        r_id = evaluate_vision_genome(
            pruned_g, DIGITS_TOPO, "digits_8x8", te_id.i_down, te_id.labels, ticks=8, num_layers=n_layers
        )
        r_ood = evaluate_vision_genome(
            pruned_g, DIGITS_TOPO, "digits_8x8", te_ood.i_down, te_ood.labels, ticks=8, num_layers=n_layers
        )
        active_w = count_active_instructions(pruned_g)
        active_b = 1.5 * active_w
        dt = time.perf_counter() - t0
        acc_id = float(r_id["acc"])
        acc_ood = float(r_ood["acc"])
        print(
            f"  [ProveNet] {mode_name:10s} | Words={active_w:4d} ({active_b:5.1f} B aktiv) | "
            f"Val={info['best_val_acc']:.4f} | ID={acc_id:.4f} | OOD={acc_ood:.4f} | t={dt:.1f}s",
            flush=True,
        )
        print(f"    ROM:\n{format_vision_rom(pruned_g, max_lines=6)}", flush=True)
        row = {
            "name": f"ProveNet {mode_name} ({active_w}W)",
            "category": "ProveNet",
            "mode": mode_name,
            "active_words": active_w,
            "bytes": active_b,
            "rom_bytes": float(pruned_g.size * 1.5),
            "val_acc": float(info["best_val_acc"]),
            "id_acc": acc_id,
            "ood_acc": acc_ood,
            "train_sec": round(dt, 2),
        }
        results.append(row)
        pn_payload[mode_name] = {**row, "genome": pruned_g.tolist()}

    out = {"task": "digits_8x8", "results": results, **pn_payload, "nns": saved_nns}
    (brains_dir / "exp19_vision_digits8x8.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _run_topo_experiment(brains_dir: Path) -> dict[str, Any]:
    print("\n=== AUFGABE A2: topo_reach (Training 6x6 -> Zero-Shot 10x10 & 14x14) ===", flush=True)
    topo6 = HexGrid2D(6, 6)
    topo10 = HexGrid2D(10, 10)
    topo14 = HexGrid2D(14, 14)

    tr6 = sample_topo_reach_batch(1200, 6, 6, np.random.default_rng(1100))
    val6 = sample_topo_reach_batch(160, 6, 6, np.random.default_rng(1200))
    te6 = sample_topo_reach_batch(200, 6, 6, np.random.default_rng(1300))
    te10 = sample_topo_reach_batch(200, 10, 10, np.random.default_rng(1400))
    te14 = sample_topo_reach_batch(200, 14, 14, np.random.default_rng(1500))

    results: list[dict[str, Any]] = []
    saved_nns: dict[str, Any] = {}

    mlp = VisionMLPBaseline(3 * 36, 16, 2, "Tiny-MLP (6x6 flat)", np.random.default_rng(21))
    t0 = time.perf_counter()
    train_vision_nn(mlp, tr6.nn_inputs, tr6.labels, epochs=80, batch_size=64, lr=4e-3, seed=71)
    acc6 = float(np.mean(mlp.predict(te6.nn_inputs) == te6.labels))
    dt = time.perf_counter() - t0
    print(f"  [NN] {mlp.name:24s} | Params={mlp.num_params:4d} ({mlp.size_bytes:5d} B) | 6x6={acc6:.4f} | 10x10=N/A | 14x14=N/A | t={dt:.1f}s", flush=True)
    results.append({
        "name": mlp.name,
        "category": "NN",
        "params": mlp.num_params,
        "bytes": float(mlp.size_bytes),
        "bytes_int8": float(mlp.num_params),
        "acc_6x6": acc6,
        "acc_10x10": None,
        "acc_14x14": None,
        "train_sec": round(dt, 2),
    })

    cnn_specs = [
        VisionCNNBaseline(3, (8, 8), 2, "target_plus_avg", "Tiny-CNN (2L, RF=2)", np.random.default_rng(22)),
        VisionCNNBaseline(3, (16, 12, 10, 8), 2, "target_plus_avg", "Deep-CNN (4L, RF=4)", np.random.default_rng(23)),
    ]
    for c_i, cnn in enumerate(cnn_specs):
        t0 = time.perf_counter()
        train_vision_nn(
            cnn, tr6.nn_inputs, tr6.labels, dst_train=tr6.dst_idx,
            epochs=80, batch_size=64, lr=4e-3, seed=72 + c_i,
        )
        acc_6 = float(np.mean(cnn.predict(te6.nn_inputs, dst_idx=te6.dst_idx) == te6.labels))
        acc_10 = float(np.mean(cnn.predict(te10.nn_inputs, dst_idx=te10.dst_idx) == te10.labels))
        acc_14 = float(np.mean(cnn.predict(te14.nn_inputs, dst_idx=te14.dst_idx) == te14.labels))
        dt = time.perf_counter() - t0
        print(
            f"  [NN] {cnn.name:24s} | Params={cnn.num_params:4d} ({cnn.size_bytes:5d} B) | "
            f"6x6={acc_6:.4f} | 10x10={acc_10:.4f} | 14x14={acc_14:.4f} | t={dt:.1f}s",
            flush=True,
        )
        results.append({
            "name": cnn.name,
            "category": "NN",
            "params": cnn.num_params,
            "bytes": float(cnn.size_bytes),
            "bytes_int8": float(cnn.num_params),
            "acc_6x6": acc_6,
            "acc_10x10": acc_10,
            "acc_14x14": acc_14,
            "train_sec": round(dt, 2),
        })
        saved_nns[cnn.name] = {
            "channels": [8, 8] if c_i == 0 else [16, 12, 10, 8],
            "params_data": _serialize_nn(cnn),
        }

    pn_payload: dict[str, Any] = {}
    configs = (
        ("L1_hom", True, 1),
        ("L2_hom", True, 2),
        ("L1_het", False, 1),
    )
    for idx, (mode_name, is_hom, n_layers) in enumerate(configs):
        t0 = time.perf_counter()
        best_g, info = evolve_vision_genome(
            task="topo_reach",
            topo=topo6,
            homogeneous=is_hom,
            num_layers=n_layers,
            num_mods=1,
            mod_len=16,
            pop_size=48,
            generations=90,
            batch_size=48,
            ticks=48,
            seed=1042 + idx * 19,
            val_batch=val6,
        )
        pruned_g = prune_vision_genome_exact(
            best_g, topo6, "topo_reach", val6.i_down, val6.labels,
            ticks=96, num_layers=n_layers, dst_idx=val6.dst_idx,
        )
        r6 = evaluate_vision_genome(
            pruned_g, topo6, "topo_reach", te6.i_down, te6.labels,
            ticks=96, num_layers=n_layers, dst_idx=te6.dst_idx,
        )
        acc_6 = float(r6["acc"])
        if is_hom:
            r10 = evaluate_vision_genome(
                pruned_g, topo10, "topo_reach", te10.i_down, te10.labels,
                ticks=224, num_layers=n_layers, dst_idx=te10.dst_idx,
            )
            r14 = evaluate_vision_genome(
                pruned_g, topo14, "topo_reach", te14.i_down, te14.labels,
                ticks=384, num_layers=n_layers, dst_idx=te14.dst_idx,
            )
            acc_10: float | None = float(r10["acc"])
            acc_14: float | None = float(r14["acc"])
        else:
            acc_10 = None
            acc_14 = None

        active_w = count_active_instructions(pruned_g)
        active_b = 1.5 * active_w
        dt = time.perf_counter() - t0
        s10 = f"{acc_10:.4f}" if acc_10 is not None else "N/A"
        s14 = f"{acc_14:.4f}" if acc_14 is not None else "N/A"
        print(
            f"  [ProveNet] {mode_name:10s} | Words={active_w:4d} ({active_b:5.1f} B aktiv) | "
            f"6x6={acc_6:.4f} | 10x10={s10} | 14x14={s14} | t={dt:.1f}s",
            flush=True,
        )
        print(f"    ROM:\n{format_vision_rom(pruned_g, max_lines=6)}", flush=True)
        row = {
            "name": f"ProveNet {mode_name} ({active_w}W)",
            "category": "ProveNet",
            "mode": mode_name,
            "active_words": active_w,
            "bytes": active_b,
            "rom_bytes": float(pruned_g.size * 1.5),
            "val_acc": float(info["best_val_acc"]),
            "acc_6x6": acc_6,
            "acc_10x10": acc_10,
            "acc_14x14": acc_14,
            "train_sec": round(dt, 2),
        }
        results.append(row)
        pn_payload[mode_name] = {**row, "genome": pruned_g.tolist()}

    out = {"task": "topo_reach", "results": results, **pn_payload, "nns": saved_nns}
    (brains_dir / "exp19_vision_topo_reach.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    _run_digits_experiment(brains_dir)
    _run_topo_experiment(brains_dir)
    print(f"\nEXPERIMENT 19 COMPLETE in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
