"""Experiment 5: Statistische Ablationsstudie zu Energy-Clocking als Regularisierer auf subset_sum4."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.evolve_compute import _crossover_arrays, _mutate_array
from src.compute_tasks import (
    DEFAULT_BASE_TOPO,
    _run_subset_sum_split,
    build_subset_sum_dataset,
)


@dataclass(frozen=True)
class ConditionSpec:
    """Konfiguration einer Ablationsbedingung."""

    name: str
    shape: tuple[int, ...]
    use_clocking: bool
    alpha: float = 0.05
    p_max: float = 0.25
    beta: float = 0.01


def _eval_train_fitness(
    genome: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    ticks: int,
    cond: ConditionSpec,
) -> tuple[float, float]:
    """Berechnet Fitness und Trainings-Accuracy strikt auf dem Trainingssplit."""
    train_acc, train_pred = _run_subset_sum_split(
        genome,
        DEFAULT_BASE_TOPO,
        x_train,
        y_train,
        ticks=ticks,
        use_clocking=cond.use_clocking,
        alpha=cond.alpha,
        p_max=cond.p_max,
        beta=cond.beta,
    )
    diverse = 1.0 if float(np.std(train_pred)) > 0.0 else 0.0
    fitness = float(0.92 * train_acc + 0.08 * diverse)
    return fitness, train_acc


def _run_seed(
    cond: ConditionSpec,
    seed: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    pop_size: int = 32,
    generations: int = 40,
    ticks: int = 10,
) -> dict[str, float | int]:
    """Führt einen einzelnen evolutionären Lauf für eine Bedingung und einen Seed aus."""
    rng = np.random.default_rng(seed)
    population = [
        rng.integers(0, 4096, size=cond.shape, dtype=np.uint16)
        for _ in range(pop_size)
    ]

    best_genome = population[0].copy()
    best_fit = -1.0
    best_train_acc = 0.0

    for gen in range(1, generations + 1):
        evals = [
            _eval_train_fitness(g, x_train, y_train, ticks, cond) for g in population
        ]
        scores = [e[0] for e in evals]
        order = np.argsort(scores)[::-1]
        top_idx = int(order[0])

        if evals[top_idx][0] > best_fit:
            best_fit = evals[top_idx][0]
            best_train_acc = evals[top_idx][1]
            best_genome = population[top_idx].copy()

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

    test_acc, test_pred = _run_subset_sum_split(
        best_genome,
        DEFAULT_BASE_TOPO,
        x_test,
        y_test,
        ticks=ticks,
        use_clocking=cond.use_clocking,
        alpha=cond.alpha,
        p_max=cond.p_max,
        beta=cond.beta,
    )
    pred1 = int(np.sum(test_pred))
    return {
        "seed": seed,
        "train_acc": best_train_acc,
        "test_acc": test_acc,
        "pred1": pred1,
        "fitness": best_fit,
    }


def _evaluate_exp4_brains(
    brains_dir: Path,
    x_test: np.ndarray,
    y_test: np.ndarray,
    ticks: int = 10,
) -> None:
    """Re-evaluiert gespeicherte Experiment-4-Gehirne auf dem frischen 200er-Testsplit."""
    print("\n=== Re-Evaluation gespeicherter Exp-4-Gehirne auf Test200 ===", flush=True)
    files = [
        ("subset_sum4_hom.json", False),
        ("subset_sum4_het.json", False),
        ("subset_sum4_het_clock.json", True),
    ]
    n_test = int(y_test.shape[0])
    se = math.sqrt(0.25 / n_test)
    for fname, use_clocking in files:
        fpath = brains_dir / fname
        if not fpath.exists():
            print(f"  {fname}: nicht gefunden", flush=True)
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        genome = np.array(data["genome"], dtype=np.uint16)
        acc200, pred200 = _run_subset_sum_split(
            genome,
            DEFAULT_BASE_TOPO,
            x_test,
            y_test,
            ticks=ticks,
            use_clocking=use_clocking,
        )
        pred1 = int(np.sum(pred200))
        z_val = (acc200 - 0.50) / se
        print(
            f"  {fname:28s}: Exp4 Train={data['train_metric']:.3f}, "
            f"Exp4 Test24={data['test_metric']:.3f} -> "
            f"Test200={acc200:.3f} ({int(round(acc200 * n_test))}/{n_test}, "
            f"pred1={pred1}/{n_test}, z={z_val:+.2f})",
            flush=True,
        )


def main() -> None:
    t_start = time.perf_counter()
    x_train, y_train, x_test, y_test = build_subset_sum_dataset(
        n_train=60, n_test=200, seed=2026
    )
    print(
        f"Dataset: train={x_train.shape[0]} (pos={float(np.mean(y_train)):.3f}), "
        f"test={x_test.shape[0]} (pos={float(np.mean(y_test)):.3f})",
        flush=True,
    )

    # Triviale Schwellen-Heuristik: T <= sum(w)
    heur_pred = (x_test[:, 4] <= np.sum(x_test[:, :4], axis=1)).astype(np.uint16)
    heur_acc = float(np.mean(heur_pred == y_test))
    heur_z = (heur_acc - 0.50) / math.sqrt(0.25 / y_test.shape[0])
    print(
        f"Baseline (T <= sum(w)) auf Test200: Acc={heur_acc:.3f} "
        f"(pred1={int(np.sum(heur_pred))}/{y_test.shape[0]}, z={heur_z:+.2f})",
        flush=True,
    )

    _evaluate_exp4_brains(_PROJECT_ROOT / "experiments" / "brains", x_test, y_test)

    conditions = [
        ConditionSpec("hom", (2, 8), use_clocking=False, alpha=0.0, p_max=0.0, beta=0.0),
        ConditionSpec(
            "hom_clock", (2, 8), use_clocking=True, alpha=0.05, p_max=0.25, beta=0.01
        ),
        ConditionSpec(
            "het", (16, 2, 8), use_clocking=False, alpha=0.0, p_max=0.0, beta=0.0
        ),
        ConditionSpec(
            "het_clock_static",
            (16, 2, 8),
            use_clocking=True,
            alpha=0.0,
            p_max=0.0,
            beta=0.0,
        ),
        ConditionSpec(
            "het_clock",
            (16, 2, 8),
            use_clocking=True,
            alpha=0.05,
            p_max=0.25,
            beta=0.01,
        ),
    ]
    seeds = (11, 22, 33, 44, 55)
    all_results: dict[str, list[dict[str, float | int]]] = {}

    print(
        "\n=== 5-Seed x 5-Condition Ablation (Pop=32, Gen=40, Ticks=10, Train=60, Test=200) ===",
        flush=True,
    )
    for cond in conditions:
        t_cond = time.perf_counter()
        print(
            f"\nCondition: {cond.name} (shape={cond.shape}, clocking={cond.use_clocking}, "
            f"alpha={cond.alpha}, p_max={cond.p_max}, beta={cond.beta})",
            flush=True,
        )
        rows: list[dict[str, float | int]] = []
        for s in seeds:
            res = _run_seed(cond, s, x_train, y_train, x_test, y_test)
            rows.append(res)
            print(
                f"  seed={s:2d}: Train={res['train_acc']:.3f} | "
                f"Test200={res['test_acc']:.3f} | Gap={res['train_acc'] - res['test_acc']:+.3f} | "
                f"pred1={res['pred1']}/200",
                flush=True,
            )
        all_results[cond.name] = rows
        dt_cond = time.perf_counter() - t_cond
        print(f"  -> Dauer {cond.name}: {dt_cond:.2f}s", flush=True)

    print("\n=== Aggregierte Ergebnisse (5 Seeds, N_test=200 pro Seed -> N_pooled=1000) ===", flush=True)
    header = (
        f"{'Condition':18s} | {'Train (mean+-std)':17s} | {'Test200 (mean+-std)':19s} | "
        f"{'Gap':7s} | {'Best Test200':12s} | {'Pooled z vs 0.50':16s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    n_pooled = len(seeds) * int(y_test.shape[0])
    se_pooled = math.sqrt(0.25 / n_pooled)
    for cond in conditions:
        rows = all_results[cond.name]
        tr = np.array([float(r["train_acc"]) for r in rows], dtype=np.float64)
        te = np.array([float(r["test_acc"]) for r in rows], dtype=np.float64)
        gaps = tr - te
        z_pooled = (float(np.mean(te)) - 0.50) / se_pooled
        print(
            f"{cond.name:18s} | "
            f"{np.mean(tr):.3f} +- {np.std(tr):.3f}   | "
            f"{np.mean(te):.3f} +- {np.std(te):.3f}     | "
            f"{np.mean(gaps):+.3f}  | "
            f"{np.max(te):.3f}        | "
            f"{z_pooled:+6.2f}",
            flush=True,
        )

    # Paarweiser Vergleich innerhalb von hom und het
    for base_name, clock_name in [("hom", "hom_clock"), ("het", "het_clock")]:
        te_base = np.array([float(r["test_acc"]) for r in all_results[base_name]])
        te_clk = np.array([float(r["test_acc"]) for r in all_results[clock_name]])
        diff = te_clk - te_base
        print(
            f"\nPaarweise Test200-Differenz ({clock_name} - {base_name}): "
            f"mean={np.mean(diff):+.4f} +- {np.std(diff):.4f} "
            f"(per seed: {[round(float(x), 4) for x in diff]})",
            flush=True,
        )

    print(f"\nGesamtlaufzeit: {time.perf_counter() - t_start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
