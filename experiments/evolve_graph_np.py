"""Experiment 20 (Track C): Evolution & PI-GNN Training auf N=10 -> Zero-Shot Skalierung N=10..160."""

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

from src.graph_np import (
    GraphPIGNN,
    baseline_maxcut_greedy_1pass,
    baseline_maxcut_random_best7,
    baseline_maxcut_spectral,
    baseline_mis_greedy_mindeg,
    baseline_mis_random_best16,
    count_graph_active_words,
    eval_pignn_maxcut,
    eval_pignn_mis,
    evaluate_graph_genome,
    evolve_graph_genome,
    exact_maxcut_3reg,
    exact_mis_3reg,
    format_graph_rom,
    prune_graph_genome_exact,
    sample_3regular_graphs,
    train_graph_pignn,
)

SIZES = (10, 20, 40, 80, 160)


def _rounds_for_size(n: int) -> int:
    return 24 if n <= 40 else 32


def _run_task(task: str, brains_dir: Path, out_name: str) -> dict[str, Any]:
    print(f"\n=== AUFGABE {task} (Training N=10 -> Zero-Shot N=10, 20, 40, 80, 160) ===", flush=True)
    tr_graphs = sample_3regular_graphs(120, 10, np.random.default_rng(100 if task == "maxcut_3reg" else 200))
    val_graphs = sample_3regular_graphs(30, 10, np.random.default_rng(150 if task == "maxcut_3reg" else 250))

    test_suites: dict[int, np.ndarray] = {
        n: sample_3regular_graphs(30, n, np.random.default_rng((1000 if task == "maxcut_3reg" else 2000) + n))
        for n in SIZES
    }

    rows: list[dict[str, Any]] = []

    # 1. Exact-OPT auf N=10, N=20
    opt_scores: dict[str, float | None] = {}
    for n in SIZES:
        if n <= 20:
            denom = 1.5 * n if task == "maxcut_3reg" else float(n)
            fn = exact_maxcut_3reg if task == "maxcut_3reg" else exact_mis_3reg
            vals = [fn(test_suites[n][i]) / denom for i in range(30)]
            opt_scores[str(n)] = float(np.mean(vals))
        else:
            opt_scores[str(n)] = None
    print(f"  [Exact-OPT]      10={opt_scores['10']:.4f} | 20={opt_scores['20']:.4f}", flush=True)
    rows.append({"name": "Exact-OPT", "category": "Exact", "bytes": None, "scores": opt_scores})

    # 2. Random & Greedy & Spectral
    rand_scores: dict[str, float] = {}
    greedy_scores: dict[str, float] = {}
    spec_scores: dict[str, float] = {}
    for n in SIZES:
        gs = test_suites[n]
        r_rng = np.random.default_rng(3000 + n)
        if task == "maxcut_3reg":
            rand_scores[str(n)] = float(np.mean([baseline_maxcut_random_best7(gs[i], r_rng) for i in range(30)]))
            greedy_scores[str(n)] = float(np.mean([baseline_maxcut_greedy_1pass(gs[i]) for i in range(30)]))
            spec_scores[str(n)] = float(np.mean([baseline_maxcut_spectral(gs[i]) for i in range(30)]))
        else:
            rand_scores[str(n)] = float(np.mean([baseline_mis_random_best16(gs[i], r_rng) for i in range(30)]))
            greedy_scores[str(n)] = float(np.mean([baseline_mis_greedy_mindeg(gs[i]) for i in range(30)]))

    rows.append({"name": "Random (Best-of-K)", "category": "Baseline", "bytes": 0.0, "scores": rand_scores})
    rows.append({"name": "Greedy (1-Pass / MinDeg)", "category": "Baseline", "bytes": 0.0, "scores": greedy_scores})
    print("  [Random]         " + " | ".join(f"{n}={rand_scores[str(n)]:.4f}" for n in SIZES), flush=True)
    print("  [Greedy]         " + " | ".join(f"{n}={greedy_scores[str(n)]:.4f}" for n in SIZES), flush=True)
    if task == "maxcut_3reg":
        rows.append({"name": "Spectral-Cut (Eig min A)", "category": "Baseline", "bytes": 0.0, "scores": spec_scores})
        print("  [Spectral]       " + " | ".join(f"{n}={spec_scores[str(n)]:.4f}" for n in SIZES), flush=True)

    # 3. PI-GNN (2-Layer Message-Passing, 689 Params = 2756 B fp32)
    t0 = time.perf_counter()
    pignn = GraphPIGNN(4, 16, f"PI-GNN ({task})", np.random.default_rng(77 if task == "maxcut_3reg" else 88))
    train_graph_pignn(pignn, tr_graphs, task, epochs=120, lr=4e-3, seed=77 if task == "maxcut_3reg" else 88)
    gnn_scores: dict[str, float] = {}
    for n in SIZES:
        gs = test_suites[n]
        g_rng = np.random.default_rng(4000 + n)
        if task == "maxcut_3reg":
            gnn_scores[str(n)] = float(np.mean([eval_pignn_maxcut(pignn, gs[i], g_rng, restarts=7)[0] for i in range(30)]))
        else:
            gnn_scores[str(n)] = float(np.mean([eval_pignn_mis(pignn, gs[i], g_rng, restarts=16)[0] for i in range(30)]))
    dt = time.perf_counter() - t0
    print(f"  [PI-GNN {pignn.size_bytes}B]  " + " | ".join(f"{n}={gnn_scores[str(n)]:.4f}" for n in SIZES) + f" | t={dt:.1f}s", flush=True)
    rows.append({
        "name": "PI-GNN (2L MP)",
        "category": "NN",
        "params": pignn.num_params,
        "bytes": float(pignn.size_bytes),
        "bytes_int8": float(pignn.num_params),
        "scores": gnn_scores,
        "train_sec": round(dt, 2),
    })

    # 4. ProveNet Evolution (L1_hom & L2_hom auf N=10)
    pn_payload: dict[str, Any] = {}
    for idx, (mode_name, n_layers) in enumerate((("L1_hom", 1), ("L2_hom", 2))):
        t0 = time.perf_counter()
        best_g, info = evolve_graph_genome(
            task=task,
            num_layers=n_layers,
            num_mods=1,
            mod_len=4,
            pop_size=64,
            generations=110,
            batch_size=24,
            rounds=18,
            seed=(500 if task == "maxcut_3reg" else 600) + idx * 31,
        )
        pruned_g = prune_graph_genome_exact(
            best_g, val_graphs, task, rounds=22, num_layers=n_layers, seed=900 + idx
        )
        pn_scores: dict[str, float] = {}
        for n in SIZES:
            ev_r = evaluate_graph_genome(
                pruned_g, test_suites[n], task, rounds=_rounds_for_size(n),
                num_layers=n_layers, rng=np.random.default_rng(7000 + n),
            )
            pn_scores[str(n)] = float(ev_r["best_mean"])
        aw = count_graph_active_words(pruned_g)
        ab = 1.5 * aw
        dt = time.perf_counter() - t0
        print(
            f"  [ProveNet {mode_name} {aw}W={ab:.1f}B] "
            + " | ".join(f"{n}={pn_scores[str(n)]:.4f}" for n in SIZES)
            + f" | t={dt:.1f}s",
            flush=True,
        )
        print(f"    ROM:\n{format_graph_rom(pruned_g)}", flush=True)
        row = {
            "name": f"ProveNet {mode_name} ({aw}W)",
            "category": "ProveNet",
            "mode": mode_name,
            "active_words": aw,
            "bytes": ab,
            "rom_bytes": float(pruned_g.size * 1.5),
            "val_score": float(info["best_val_score"]),
            "scores": pn_scores,
            "train_sec": round(dt, 2),
        }
        rows.append(row)
        pn_payload[mode_name] = {**row, "genome": pruned_g.tolist()}

    payload = {
        "task": task,
        "sizes": list(SIZES),
        "results": rows,
        **pn_payload,
        "pignn_params": [p.tolist() for p in pignn.params_list()],
    }
    (brains_dir / out_name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _run_task("maxcut_3reg", brains_dir, "exp20_graph_maxcut.json")
    _run_task("mis_3reg", brains_dir, "exp20_graph_mis.json")
    print(f"\nEXPERIMENT 20 COMPLETE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
