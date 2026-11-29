"""Prio 2 (Stufe 1): Evolutionäre Benchmarks auf 4 Rechenaufgaben (Homogen vs. Heterogen)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.compute_tasks import (
    DEFAULT_BASE_TOPO,
    TaskResult,
    eval_compress_4to1,
    eval_parity4,
    eval_predict_fib,
    eval_subset_sum4,
)


def _mutate_array(genome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    child = genome.copy()
    flat = child.ravel()
    n_words = flat.size
    max_flips = max(2, min(8, n_words // 32 + 2))
    num_flips = int(rng.integers(1, max_flips + 1))
    for _ in range(num_flips):
        idx = int(rng.integers(0, n_words))
        bit = int(rng.integers(0, 12))
        flat[idx] ^= np.uint16(1 << bit)
    if rng.random() < 0.20:
        idx = int(rng.integers(0, n_words))
        flat[idx] = np.uint16(rng.integers(0, 4096))
    return child


def _crossover_arrays(
    parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    child = parent_a.copy()
    mask = rng.random(parent_a.shape) < 0.5
    child[mask] = parent_b[mask]
    return child


def evolve_task(
    task_name: str,
    mode_name: str,
    genome_shape: tuple[int, ...],
    eval_fn: Callable[[np.ndarray], TaskResult],
    final_eval_fn: Callable[[np.ndarray], TaskResult] | None,
    pop_size: int,
    generations: int,
    seed: int,
    out_dir: Path,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    population = [
        rng.integers(0, 4096, size=genome_shape, dtype=np.uint16)
        for _ in range(pop_size)
    ]

    best_genome = population[0].copy()
    best_res = eval_fn(best_genome)
    t0 = time.perf_counter()

    print(
        f"\n--- {task_name} [{mode_name}] | shape={genome_shape} | Pop={pop_size}, Gen={generations} ---",
        flush=True,
    )
    for gen in range(1, generations + 1):
        results = [eval_fn(g) for g in population]
        scores = [r.fitness for r in results]
        order = np.argsort(scores)[::-1]
        top_idx = int(order[0])

        if results[top_idx].fitness > best_res.fitness:
            best_res = results[top_idx]
            best_genome = population[top_idx].copy()

        if gen == 1 or gen % 15 == 0 or gen == generations:
            r_top = results[top_idx]
            print(
                f"  Gen {gen:3d}: Fit={r_top.fitness:.4f} | Mean={np.mean(scores):.4f} | "
                f"Train={r_top.train_metric:.3f} | {r_top.details}",
                flush=True,
            )

        if gen == generations:
            break

        next_pop: list[np.ndarray] = [
            population[int(order[i])].copy() for i in range(min(3, pop_size))
        ]
        while len(next_pop) < pop_size:
            ca = rng.choice(pop_size, size=min(3, pop_size), replace=False)
            pa = population[int(ca[int(np.argmax([scores[c] for c in ca]))])]
            if rng.random() < 0.30:
                cb = rng.choice(pop_size, size=min(3, pop_size), replace=False)
                pb = population[int(cb[int(np.argmax([scores[c] for c in cb]))])]
                child = _crossover_arrays(pa, pb, rng)
            else:
                child = pa
            next_pop.append(_mutate_array(child, rng))
        population = next_pop

    dt = time.perf_counter() - t0
    final_res = final_eval_fn(best_genome) if final_eval_fn is not None else best_res

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{task_name}_{mode_name}.json"
    out_file.write_text(
        json.dumps(
            {
                "task": task_name,
                "mode": mode_name,
                "shape": list(genome_shape),
                "fitness": final_res.fitness,
                "train_metric": final_res.train_metric,
                "test_metric": final_res.test_metric,
                "baseline_metric": final_res.baseline_metric,
                "details": final_res.details,
                "runtime_sec": round(dt, 2),
                "genome": best_genome.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"  => Ergebnis [{mode_name}]: Train={final_res.train_metric:.3f}, "
        f"Test={final_res.test_metric:.3f}, Baseline={final_res.baseline_metric:.3f} ({dt:.1f}s)",
        flush=True,
    )
    return {
        "task": task_name,
        "mode": mode_name,
        "train": final_res.train_metric,
        "test": final_res.test_metric,
        "baseline": final_res.baseline_metric,
        "time": dt,
        "details": final_res.details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prio 2 (Stufe 1): Zelluläre Rechenaufgaben-Benchmarks."
    )
    parser.add_argument("--pop", type=int, default=40, help="Populationsgröße")
    parser.add_argument("--gens", type=int, default=60, help="Generationen")
    parser.add_argument("--seed", type=int, default=42, help="RNG-Seed")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "brains",
        help="Ausgabeverzeichnis",
    )
    args = parser.parse_args()

    n_cells = DEFAULT_BASE_TOPO.num_cells  # 16 (Tri 4x4)
    num_mods, mod_len = 2, 8
    summary: list[dict[str, object]] = []

    runs = (
        ("parity4", "hom", (num_mods, mod_len), eval_parity4, None),
        ("parity4", "het", (n_cells, num_mods, mod_len), eval_parity4, None),
        (
            "parity4",
            "het_clock",
            (n_cells, num_mods, mod_len),
            lambda g: eval_parity4(g, use_clocking=True),
            None,
        ),
        ("compress_4to1", "hom", (2, num_mods, mod_len), eval_compress_4to1, None),
        (
            "compress_4to1",
            "het",
            (2, n_cells, num_mods, mod_len),
            eval_compress_4to1,
            None,
        ),
        ("predict_fib", "hom", (num_mods, mod_len), eval_predict_fib, None),
        ("predict_fib", "het", (n_cells, num_mods, mod_len), eval_predict_fib, None),
        (
            "subset_sum4",
            "hom",
            (num_mods, mod_len),
            lambda g: eval_subset_sum4(g, evaluate_test=False),
            lambda g: eval_subset_sum4(g, evaluate_test=True),
        ),
        (
            "subset_sum4",
            "het",
            (n_cells, num_mods, mod_len),
            lambda g: eval_subset_sum4(g, evaluate_test=False),
            lambda g: eval_subset_sum4(g, evaluate_test=True),
        ),
        (
            "subset_sum4",
            "het_clock",
            (n_cells, num_mods, mod_len),
            lambda g: eval_subset_sum4(g, use_clocking=True, evaluate_test=False),
            lambda g: eval_subset_sum4(g, use_clocking=True, evaluate_test=True),
        ),
    )

    for task_name, mode_name, shape, train_fn, test_fn in runs:
        summary.append(
            evolve_task(
                task_name=task_name,
                mode_name=mode_name,
                genome_shape=shape,
                eval_fn=train_fn,
                final_eval_fn=test_fn,
                pop_size=args.pop,
                generations=args.gens,
                seed=args.seed,
                out_dir=args.out_dir,
            )
        )

    print("\n=== ZUSAMMENFASSUNG PRIO 2 (Stufe 1) ===", flush=True)
    header = f"{'Aufgabe':<14} | {'Modus':<10} | {'Train':>6} | {'Test':>6} | {'Baseline':>8} | {'Zeit':>6} | Details"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for row in summary:
        print(
            f"{row['task']:<14} | {row['mode']:<10} | {row['train']:6.3f} | "
            f"{row['test']:6.3f} | {row['baseline']:8.3f} | {row['time']:5.1f}s | {row['details']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
