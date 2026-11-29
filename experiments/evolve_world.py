"""Experiment 9: Agentenzentrierte Mini-Welt (forage, obstacles, tmaze_mem)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.continuous_tasks import epsilon_lexicase_select
from src.ladder_tasks import DEFAULT_BASE_TOPO, crossover_genomes, mutate_genome
from src.mini_world import (
    WORLD_TASKS,
    WorldEvaluator,
    evaluate_scripted_baseline,
    render_episode_ascii,
    sample_world_batch,
)


def _parse_mode(mode_name: str) -> tuple[int, bool]:
    mapping = {
        "L1_het": (1, True),
        "L2_het": (2, True),
        "L1_hom": (1, False),
        "L2_hom": (2, False),
    }
    if mode_name not in mapping:
        raise ValueError(
            f"Unknown mode {mode_name!r}; expected one of {tuple(mapping)}"
        )
    return mapping[mode_name]


def run_mode_world_tasks(
    mode_name: str,
    tasks: list[str],
    pop_size: int,
    generations: int,
    batch_size: int,
    ticks_per_step: int,
    base_seed: int,
    brains_dir: Path,
) -> list[dict[str, object]]:
    num_layers, is_het = _parse_mode(mode_name)
    n_cells = DEFAULT_BASE_TOPO.num_cells
    num_mods, mod_len = 2, 8
    genome_shape = (n_cells, num_mods, mod_len) if is_het else (num_mods, mod_len)

    train_eval = WorldEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=pop_size,
        batch_size=batch_size,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )
    val_eval = WorldEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=pop_size,
        batch_size=100,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )
    test_eval = WorldEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=1,
        batch_size=200,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )

    print(
        f"\n================ Mode {mode_name} (layers={num_layers}, het={is_het}) ================",
        flush=True,
    )
    rows: list[dict[str, object]] = []

    for task_name in tasks:
        task_idx = WORLD_TASKS.index(task_name)
        t0 = time.perf_counter()

        evo_rng = np.random.default_rng(base_seed + 100 * task_idx + num_layers)
        train_rng = np.random.default_rng(base_seed + 3000 + task_idx)
        val_rng = np.random.default_rng(5000 + task_idx)
        test_rng = np.random.default_rng(9000 + task_idx)
        base_rng = np.random.default_rng(7000 + task_idx)

        val_batch = sample_world_batch(task_name, 100, val_rng)
        test_batch = sample_world_batch(task_name, 200, test_rng)
        rand_base = evaluate_scripted_baseline("random", test_batch, base_rng)
        greedy_base = evaluate_scripted_baseline("greedy_scent", test_batch, base_rng)

        population = evo_rng.integers(
            0, 4096, size=(pop_size,) + genome_shape, dtype=np.uint16
        )
        best_val_score = -1.0
        best_val_succ = 0.0
        best_val_genome = population[0].copy()

        print(
            f"\n--- {task_name} [{mode_name}] | shape={genome_shape} | "
            f"Pop={pop_size}, Gen={generations}, Batch={batch_size}, Ticks/Step={ticks_per_step} ---",
            flush=True,
        )

        for gen in range(1, generations + 1):
            tr_batch = sample_world_batch(task_name, batch_size, train_rng)
            scores_tr, info_tr = train_eval.evaluate(
                population, tr_batch, ticks_per_step=ticks_per_step
            )
            mean_tr = np.mean(scores_tr, axis=1)
            order_tr = np.argsort(mean_tr)[::-1]

            if gen % 50 == 0 or gen == generations:
                scores_v, info_v = val_eval.evaluate(
                    population, val_batch, ticks_per_step=ticks_per_step
                )
                mean_v = np.mean(scores_v, axis=1)
                v_top = int(np.argmax(mean_v))
                if float(mean_v[v_top]) > best_val_score:
                    best_val_score = float(mean_v[v_top])
                    best_val_succ = float(np.mean(info_v["success"][v_top]))
                    best_val_genome = population[v_top].copy()
                tr_top_succ = float(np.mean(info_tr["success"][order_tr[0]]))
                print(
                    f"  Gen {gen:3d}: BatchTop={float(mean_tr[order_tr[0]]):.3f} (succ={tr_top_succ:.2f}) | "
                    f"ValTop={float(mean_v[v_top]):.3f} (BestVal={best_val_score:.3f}, succ={best_val_succ:.2f}) | "
                    f"t={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

            if gen == generations:
                break

            n_elites = min(4, pop_size)
            next_pop = [population[int(order_tr[i])].copy() for i in range(n_elites)]
            n_offspring = pop_size - n_elites
            pa_idx = epsilon_lexicase_select(-scores_tr, n_offspring, evo_rng)
            pb_idx = epsilon_lexicase_select(-scores_tr, n_offspring, evo_rng)

            for i in range(n_offspring):
                pa = population[int(pa_idx[i])]
                if evo_rng.random() < 0.40:
                    pb = population[int(pb_idx[i])]
                    child = mutate_genome(crossover_genomes(pa, pb, evo_rng), evo_rng)
                else:
                    child = mutate_genome(pa, evo_rng)
                next_pop.append(child)
            population = np.stack(next_pop, axis=0)

        # Einmalige unvoreingenommene Test200-Evaluation
        scores_te, info_te = test_eval.evaluate(
            best_val_genome[None, ...], test_batch, ticks_per_step=ticks_per_step
        )
        test_score = float(np.mean(scores_te[0]))
        test_succ = float(np.mean(info_te["success"][0]))
        test_foods = (
            float(np.mean(info_te["foods"][0])) if "foods" in info_te else None
        )
        dt_task = time.perf_counter() - t0

        foods_str = f", Foods/Ep={test_foods:.2f}" if test_foods is not None else ""
        greedy_foods_str = (
            f"/{greedy_base['foods']:.2f}" if "foods" in greedy_base else ""
        )
        print(
            f"  => Result {task_name}: ValScore={best_val_score:.3f} | "
            f"Test200 Score={test_score:.3f}, Success={test_succ:.3f}{foods_str} | "
            f"Random={rand_base['success']:.3f}, GreedyScent={greedy_base['success']:.3f}{greedy_foods_str} | "
            f"{dt_task:.2f}s",
            flush=True,
        )

        if mode_name == "L1_het":
            if task_name == "tmaze_mem":
                idx_left = int(np.flatnonzero(test_batch.cue_values == 1)[0])
                idx_right = int(np.flatnonzero(test_batch.cue_values == 255)[0])
                print(
                    "\n"
                    + render_episode_ascii(
                        best_val_genome,
                        test_batch,
                        ep_idx=idx_left,
                        num_layers=num_layers,
                        ticks_per_step=ticks_per_step,
                    ),
                    flush=True,
                )
                print(
                    "\n"
                    + render_episode_ascii(
                        best_val_genome,
                        test_batch,
                        ep_idx=idx_right,
                        num_layers=num_layers,
                        ticks_per_step=ticks_per_step,
                    ),
                    flush=True,
                )
            else:
                print(
                    "\n"
                    + render_episode_ascii(
                        best_val_genome,
                        test_batch,
                        ep_idx=0,
                        num_layers=num_layers,
                        ticks_per_step=ticks_per_step,
                    ),
                    flush=True,
                )

        brains_dir.mkdir(parents=True, exist_ok=True)
        out_path = brains_dir / f"world_{mode_name}_{task_name}.json"
        payload: dict[str, object] = {
            "mode": mode_name,
            "task": task_name,
            "num_layers": num_layers,
            "is_het": is_het,
            "shape": list(genome_shape),
            "pop_size": pop_size,
            "generations": generations,
            "batch_size": batch_size,
            "ticks_per_step": ticks_per_step,
            "seed": base_seed,
            "val100_score": round(best_val_score, 4),
            "val100_success": round(best_val_succ, 4),
            "test200_score": round(test_score, 4),
            "test200_success": round(test_succ, 4),
            "baseline_random": rand_base,
            "baseline_greedy_scent": greedy_base,
            "runtime_sec": round(dt_task, 2),
            "genome": best_val_genome.tolist(),
        }
        if test_foods is not None:
            payload["test200_foods"] = round(test_foods, 4)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        rows.append(
            {
                "mode": mode_name,
                "task": task_name,
                "val_score": best_val_score,
                "test_score": test_score,
                "test_succ": test_succ,
                "test_foods": test_foods,
                "rand_succ": rand_base["success"],
                "greedy_succ": greedy_base["success"],
                "greedy_foods": greedy_base.get("foods"),
                "time": dt_task,
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 9: Agentenzentrierte Mini-Welt mit L1_het, L1_hom, L2_het."
    )
    parser.add_argument("--modes", type=str, default="L1_het,L1_hom,L2_het")
    parser.add_argument("--tasks", type=str, default=",".join(WORLD_TASKS))
    parser.add_argument("--pop", type=int, default=64)
    parser.add_argument("--gens", type=int, default=150)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--ticks-per-step", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in WORLD_TASKS:
            raise ValueError(f"Unknown world task {t!r}; valid: {WORLD_TASKS}")

    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    all_rows: list[dict[str, object]] = []
    t_all = time.perf_counter()

    for mode_name in modes:
        all_rows.extend(
            run_mode_world_tasks(
                mode_name=mode_name,
                tasks=tasks,
                pop_size=args.pop,
                generations=args.gens,
                batch_size=args.batch,
                ticks_per_step=args.ticks_per_step,
                base_seed=args.seed,
                brains_dir=brains_dir,
            )
        )

    print("\n=== Zusammenfassung Mini-Welt (Test200) ===", flush=True)
    header = (
        f"{'Mode':8s} | {'Task':10s} | {'ValSc':6s} | {'TestSc':6s} | "
        f"{'Succ':6s} | {'Foods':5s} | {'Rand':6s} | {'Greedy':6s} | {'Time':7s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in all_rows:
        foods_cell = f"{float(r['test_foods']):5.2f}" if r["test_foods"] is not None else "  —  "
        print(
            f"{str(r['mode']):8s} | {str(r['task']):10s} | "
            f"{float(r['val_score']):6.3f} | {float(r['test_score']):6.3f} | "
            f"{float(r['test_succ']):6.3f} | {foods_cell} | "
            f"{float(r['rand_succ']):6.3f} | {float(r['greedy_succ']):6.3f} | "
            f"{float(r['time']):6.2f}s",
            flush=True,
        )
    print(f"\nGesamtlaufzeit: {time.perf_counter() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
