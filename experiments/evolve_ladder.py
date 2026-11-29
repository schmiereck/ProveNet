"""Experiment 6: Curriculum Generalization Ladder mit Rolling Batches, Lexicase Selection & L1 vs L2."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.isa import disassemble_instruction
from src.ladder_tasks import (
    DEFAULT_BASE_TOPO,
    LADDER_TASKS,
    PopulationEvaluator,
    compute_trivial_baselines,
    crossover_genomes,
    lexicase_select,
    mutate_genome,
    sample_ladder_batch,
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


def _compute_fitness(preds: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    accs = np.mean(correct, axis=1)
    diverse = (np.std(preds, axis=1) > 0.0).astype(np.float64)
    fitness = 0.92 * accs + 0.08 * diverse
    return fitness, accs


def _print_disassembly_snippet(genome: np.ndarray) -> None:
    print("    Disassembly Snippet (Mod 0):", flush=True)
    if genome.ndim == 3:
        for cell_idx in (0, 15):
            instrs = [disassemble_instruction(int(w)) for w in genome[cell_idx, 0]]
            print(f"      Cell {cell_idx:2d}: " + " | ".join(instrs), flush=True)
    else:
        instrs = [disassemble_instruction(int(w)) for w in genome[0]]
        print("      Shared : " + " | ".join(instrs), flush=True)


def run_mode(
    mode_name: str,
    pop_size: int,
    generations: int,
    batch_size: int,
    ticks: int,
    base_seed: int,
    use_curriculum: bool,
    brains_dir: Path,
    tasks: list[str] | None = None,
) -> list[dict[str, object]]:
    num_layers, is_het = _parse_mode(mode_name)
    selected_tasks = list(LADDER_TASKS) if tasks is None else tasks
    n_cells = DEFAULT_BASE_TOPO.num_cells
    num_mods, mod_len = 2, 8
    genome_shape = (
        (n_cells, num_mods, mod_len) if is_het else (num_mods, mod_len)
    )

    train_eval = PopulationEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=pop_size,
        batch_size=batch_size,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )
    val_eval = PopulationEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=pop_size,
        batch_size=200,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )
    test_eval = PopulationEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=1,
        batch_size=400,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )

    mode_rows: list[dict[str, object]] = []
    prev_best_val_genome: np.ndarray | None = None
    prev_val_ranked: np.ndarray | None = None

    print(
        f"\n================ Mode {mode_name} (layers={num_layers}, het={is_het}, "
        f"curriculum={use_curriculum}) ================",
        flush=True,
    )

    for task_name in selected_tasks:
        rung_idx = LADDER_TASKS.index(task_name)
        t_rung = time.perf_counter()
        evo_rng = np.random.default_rng(base_seed + 100 * rung_idx + (1 if num_layers == 2 else 0))
        train_rng = np.random.default_rng(base_seed + 1000 + rung_idx)
        val_rng = np.random.default_rng(5555 + rung_idx)
        test_rng = np.random.default_rng(9999 + rung_idx)

        x_val, y_val = sample_ladder_batch(task_name, 200, val_rng)
        x_test, y_test = sample_ladder_batch(task_name, 400, test_rng)
        baselines = compute_trivial_baselines(task_name, x_test, y_test)

        # Population initialisieren (ggf. mit Curriculum Warm-Start)
        pop_list: list[np.ndarray] = []
        if use_curriculum and prev_best_val_genome is not None and prev_val_ranked is not None:
            pop_list.append(prev_best_val_genome.copy())
            for g in prev_val_ranked[:15]:
                pop_list.append(g.copy())
            for i in range(32):
                src_g = prev_val_ranked[i % min(16, len(prev_val_ranked))]
                pop_list.append(mutate_genome(src_g, evo_rng))
            while len(pop_list) < pop_size:
                pop_list.append(
                    evo_rng.integers(0, 4096, size=genome_shape, dtype=np.uint16)
                )
            population = np.stack(pop_list[:pop_size], axis=0)
        else:
            population = evo_rng.integers(
                0, 4096, size=(pop_size,) + genome_shape, dtype=np.uint16
            )

        best_val_score = -1.0
        best_val_acc = 0.0
        best_val_genome = population[0].copy()
        last_val_order = np.arange(pop_size, dtype=np.intp)

        print(
            f"\n--- Rung {rung_idx + 1}/4: {task_name} [{mode_name}] "
            f"(Pop={pop_size}, Gen={generations}, Batch={batch_size}, Ticks={ticks}) ---",
            flush=True,
        )

        for gen in range(1, generations + 1):
            x_tr, y_tr = sample_ladder_batch(task_name, batch_size, train_rng)
            preds_tr, corr_tr = train_eval.evaluate(population, x_tr, y_tr, ticks=ticks)
            fit_tr, acc_tr = _compute_fitness(preds_tr, corr_tr)
            order_tr = np.argsort(fit_tr)[::-1]

            if gen % 50 == 0 or gen == generations:
                preds_v, corr_v = val_eval.evaluate(population, x_val, y_val, ticks=ticks)
                fit_v, acc_v = _compute_fitness(preds_v, corr_v)
                last_val_order = np.argsort(fit_v)[::-1]
                v_top = int(last_val_order[0])
                if float(fit_v[v_top]) > best_val_score:
                    best_val_score = float(fit_v[v_top])
                    best_val_acc = float(acc_v[v_top])
                    best_val_genome = population[v_top].copy()
                dt_now = time.perf_counter() - t_rung
                print(
                    f"  Gen {gen:3d}: BatchTop={float(acc_tr[order_tr[0]]):.3f} | "
                    f"ValTop={float(acc_v[v_top]):.3f} (BestVal={best_val_acc:.3f}) | "
                    f"t={dt_now:.1f}s",
                    flush=True,
                )

            if gen == generations:
                break

            n_elites = min(4, pop_size)
            next_pop = [population[int(order_tr[i])].copy() for i in range(n_elites)]
            n_offspring = pop_size - n_elites
            pa_idx = lexicase_select(corr_tr, n_offspring, evo_rng)
            pb_idx = lexicase_select(corr_tr, n_offspring, evo_rng)

            for i in range(n_offspring):
                pa = population[int(pa_idx[i])]
                if evo_rng.random() < 0.40:
                    pb = population[int(pb_idx[i])]
                    child = mutate_genome(crossover_genomes(pa, pb, evo_rng), evo_rng)
                else:
                    child = mutate_genome(pa, evo_rng)
                next_pop.append(child)
            population = np.stack(next_pop, axis=0)

        prev_best_val_genome = best_val_genome.copy()
        prev_val_ranked = population[last_val_order].copy()

        # Einmalige unvoreingenommene Test400-Evaluation
        preds_te, corr_te = test_eval.evaluate(
            best_val_genome[None, ...], x_test, y_test, ticks=ticks
        )
        test_acc = float(np.mean(corr_te[0]))
        pred1 = int(np.sum(preds_te[0]))
        z_val = (test_acc - 0.50) / math.sqrt(0.25 / 400.0)
        dt_rung = time.perf_counter() - t_rung

        print(
            f"  => Result {task_name}: Val200={best_val_acc:.3f} | "
            f"Test400={test_acc:.3f} ({int(round(test_acc * 400))}/400, "
            f"pred1={pred1}/400, z={z_val:+.2f}) | "
            f"Base(T<=sum={baselines['le_sum']:.3f}, LSB={baselines['parity_lsb']:.3f}) | "
            f"{dt_rung:.2f}s",
            flush=True,
        )

        if test_acc >= 0.85:
            _print_disassembly_snippet(best_val_genome)

        brains_dir.mkdir(parents=True, exist_ok=True)
        out_path = brains_dir / f"ladder_{mode_name}_{task_name}.json"
        out_path.write_text(
            json.dumps(
                {
                    "mode": mode_name,
                    "task": task_name,
                    "num_layers": num_layers,
                    "is_het": is_het,
                    "curriculum": use_curriculum,
                    "shape": list(genome_shape),
                    "pop_size": pop_size,
                    "generations": generations,
                    "batch_size": batch_size,
                    "ticks": ticks,
                    "seed": base_seed,
                    "val200_acc": best_val_acc,
                    "test400_acc": test_acc,
                    "test400_pred1": pred1,
                    "test400_z": round(z_val, 3),
                    "baseline_le_sum": baselines["le_sum"],
                    "baseline_parity_lsb": baselines["parity_lsb"],
                    "runtime_sec": round(dt_rung, 2),
                    "genome": best_val_genome.tolist(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        mode_rows.append(
            {
                "mode": mode_name,
                "task": task_name,
                "val200": best_val_acc,
                "test400": test_acc,
                "z": z_val,
                "le_sum": baselines["le_sum"],
                "lsb": baselines["parity_lsb"],
                "time": dt_rung,
            }
        )

    return mode_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 6: Generalisierungs-Leiter mit Rolling Batches & Lexicase Selection."
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="L1_het,L2_het",
        help="Komma-getrennte Modi aus L1_het,L2_het,L1_hom,L2_hom",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=",".join(LADDER_TASKS),
        help="Komma-getrennte Aufgaben aus sum2_eq,subset_sum2,subset_sum3,subset_sum4",
    )
    parser.add_argument("--pop", type=int, default=64)
    parser.add_argument("--gens", type=int, default=250)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--ticks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-curriculum", action="store_true")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in LADDER_TASKS:
            raise ValueError(f"Unknown task {t!r}; valid: {LADDER_TASKS}")

    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    all_rows: list[dict[str, object]] = []
    t_all = time.perf_counter()

    for mode_name in modes:
        rows = run_mode(
            mode_name=mode_name,
            pop_size=args.pop,
            generations=args.gens,
            batch_size=args.batch,
            ticks=args.ticks,
            base_seed=args.seed,
            use_curriculum=not args.no_curriculum,
            brains_dir=brains_dir,
            tasks=tasks,
        )
        all_rows.extend(rows)

    print("\n=== Zusammenfassung Generalisierungs-Leiter ===", flush=True)
    header = (
        f"{'Mode':8s} | {'Task':12s} | {'Val200':6s} | {'Test400':7s} | "
        f"{'z vs 0.50':9s} | {'Base(T<=sum)':12s} | {'Base(LSB)':9s} | {'Time':7s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in all_rows:
        print(
            f"{str(r['mode']):8s} | {str(r['task']):12s} | "
            f"{float(r['val200']):6.3f} | {float(r['test400']):7.3f} | "
            f"{float(r['z']):+9.2f} | {float(r['le_sum']):12.3f} | "
            f"{float(r['lsb']):9.3f} | {float(r['time']):6.2f}s",
            flush=True,
        )
    print(f"\nGesamtlaufzeit: {time.perf_counter() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
