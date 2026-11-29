"""Experiment 7: Kontinuierliche Aufgaben mit Rolling Batches, Epsilon-Lexicase & L1 vs. L2."""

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

from src.continuous_tasks import (
    CONTINUOUS_TASKS,
    ContinuousEvaluator,
    compute_continuous_baselines,
    compute_regression_metrics,
    crossover_autoenc_genomes,
    epsilon_lexicase_select,
    mutate_autoenc_genome,
    sample_continuous_batch,
)
from src.isa import disassemble_instruction
from src.ladder_tasks import DEFAULT_BASE_TOPO, crossover_genomes, mutate_genome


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


def _print_disassembly_snippet(genome: np.ndarray, is_autoenc: bool) -> None:
    print("    Disassembly Snippet (Mod 0):", flush=True)
    if is_autoenc:
        for label, part in (("Enc", genome[0]), ("Dec", genome[1])):
            if part.ndim == 3:
                for cell_idx in (0, 15):
                    instrs = [disassemble_instruction(int(w)) for w in part[cell_idx, 0]]
                    print(f"      {label} Cell {cell_idx:2d}: " + " | ".join(instrs), flush=True)
            else:
                instrs = [disassemble_instruction(int(w)) for w in part[0]]
                print(f"      {label} Shared : " + " | ".join(instrs), flush=True)
    elif genome.ndim == 3:
        for cell_idx in (0, 15):
            instrs = [disassemble_instruction(int(w)) for w in genome[cell_idx, 0]]
            print(f"      Cell {cell_idx:2d}: " + " | ".join(instrs), flush=True)
    else:
        instrs = [disassemble_instruction(int(w)) for w in genome[0]]
        print("      Shared : " + " | ".join(instrs), flush=True)


def run_mode_tasks(
    mode_name: str,
    tasks: list[str],
    pop_size: int,
    generations: int,
    batch_size: int,
    ticks: int,
    base_seed: int,
    brains_dir: Path,
) -> list[dict[str, object]]:
    num_layers, is_het = _parse_mode(mode_name)
    n_cells = DEFAULT_BASE_TOPO.num_cells
    num_mods, mod_len = 2, 8

    train_eval = ContinuousEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=pop_size,
        batch_size=batch_size,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )
    val_eval = ContinuousEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=pop_size,
        batch_size=200,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )
    test_eval = ContinuousEvaluator(
        DEFAULT_BASE_TOPO,
        pop_size=1,
        batch_size=400,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )

    print(
        f"\n================ Mode {mode_name} (layers={num_layers}, het={is_het}) ================",
        flush=True,
    )
    rows: list[dict[str, object]] = []

    for task_idx, task_name in enumerate(tasks):
        t0 = time.perf_counter()
        is_autoenc = task_name == "autoenc_4to1"
        base_shape = (n_cells, num_mods, mod_len) if is_het else (num_mods, mod_len)
        genome_shape = ((2,) + base_shape) if is_autoenc else base_shape

        evo_rng = np.random.default_rng(base_seed + 100 * task_idx + (1 if num_layers == 2 else 0))
        train_rng = np.random.default_rng(base_seed + 2000 + task_idx)
        val_rng = np.random.default_rng(6666 + task_idx)
        test_rng = np.random.default_rng(8888 + task_idx)

        x_val, y_val = sample_continuous_batch(task_name, 200, val_rng)
        x_test, y_test = sample_continuous_batch(task_name, 400, test_rng)
        baselines = compute_continuous_baselines(task_name, x_test, y_test)

        # Spezifische Baseline neben const_mean ermitteln
        spec_name = next(k for k in baselines.keys() if k != "const_mean")
        spec_metrics = baselines[spec_name]
        const_metrics = baselines["const_mean"]

        population = evo_rng.integers(
            0, 4096, size=(pop_size,) + genome_shape, dtype=np.uint16
        )

        best_val_mae = float("inf")
        best_val_genome = population[0].copy()

        print(
            f"\n--- {task_name} [{mode_name}] | shape={genome_shape} | "
            f"Pop={pop_size}, Gen={generations}, Batch={batch_size} ---",
            flush=True,
        )

        mut_fn = mutate_autoenc_genome if is_autoenc else mutate_genome
        cross_fn = crossover_autoenc_genomes if is_autoenc else crossover_genomes

        for gen in range(1, generations + 1):
            x_tr, y_tr = sample_continuous_batch(task_name, batch_size, train_rng)
            _, err_tr, _ = train_eval.evaluate(
                task_name, population, x_tr, y_tr, ticks=ticks
            )
            mae_tr = np.mean(err_tr, axis=1)
            order_tr = np.argsort(mae_tr)

            if gen % 50 == 0 or gen == generations:
                _, err_v, _ = val_eval.evaluate(
                    task_name, population, x_val, y_val, ticks=ticks
                )
                mae_v = np.mean(err_v, axis=1)
                v_top = int(np.argmin(mae_v))
                if float(mae_v[v_top]) < best_val_mae:
                    best_val_mae = float(mae_v[v_top])
                    best_val_genome = population[v_top].copy()
                print(
                    f"  Gen {gen:3d}: BatchTopMAE={float(mae_tr[order_tr[0]]):6.2f} | "
                    f"ValTopMAE={float(mae_v[v_top]):6.2f} (BestVal={best_val_mae:6.2f}) | "
                    f"t={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

            if gen == generations:
                break

            n_elites = min(4, pop_size)
            next_pop = [population[int(order_tr[i])].copy() for i in range(n_elites)]
            n_offspring = pop_size - n_elites
            pa_idx = epsilon_lexicase_select(err_tr, n_offspring, evo_rng)
            pb_idx = epsilon_lexicase_select(err_tr, n_offspring, evo_rng)

            for i in range(n_offspring):
                pa = population[int(pa_idx[i])]
                if evo_rng.random() < 0.40:
                    pb = population[int(pb_idx[i])]
                    child = mut_fn(cross_fn(pa, pb, evo_rng), evo_rng)
                else:
                    child = mut_fn(pa, evo_rng)
                next_pop.append(child)
            population = np.stack(next_pop, axis=0)

        # Einmalige unvoreingenommene Test400-Evaluation
        preds_te, _, extra_te = test_eval.evaluate(
            task_name, best_val_genome[None, ...], x_test, y_test, ticks=ticks
        )
        m_te = compute_regression_metrics(preds_te[0], y_test)
        dt_task = time.perf_counter() - t0
        z_uniq_str = ""
        z_uniq = None
        if is_autoenc and "z" in extra_te:
            z_uniq = int(np.unique(extra_te["z"][0]).size)
            z_uniq_str = f" | z_uniq={z_uniq}/256"

        print(
            f"  => Result {task_name}: ValMAE={best_val_mae:6.2f} | "
            f"TestMAE={m_te['mae']:6.2f}, R2={m_te['r2']:+.3f}, Close5={m_te['close5']:.3f}"
            f"{z_uniq_str} | "
            f"ConstMAE={const_metrics['mae']:.2f}, {spec_name}(MAE={spec_metrics['mae']:.2f}, R2={spec_metrics['r2']:+.3f}) | "
            f"{dt_task:.2f}s",
            flush=True,
        )

        if m_te["r2"] >= 0.80:
            _print_disassembly_snippet(best_val_genome, is_autoenc=is_autoenc)

        brains_dir.mkdir(parents=True, exist_ok=True)
        out_path = brains_dir / f"cont_{mode_name}_{task_name}.json"
        payload: dict[str, object] = {
            "mode": mode_name,
            "task": task_name,
            "num_layers": num_layers,
            "is_het": is_het,
            "shape": list(genome_shape),
            "pop_size": pop_size,
            "generations": generations,
            "batch_size": batch_size,
            "ticks": ticks,
            "seed": base_seed,
            "val200_mae": round(best_val_mae, 4),
            "test400_mae": round(m_te["mae"], 4),
            "test400_mse": round(m_te["mse"], 4),
            "test400_r2": round(m_te["r2"], 4),
            "test400_close5": round(m_te["close5"], 4),
            "baseline_const": const_metrics,
            "baseline_specific_name": spec_name,
            "baseline_specific": spec_metrics,
            "runtime_sec": round(dt_task, 2),
            "genome": best_val_genome.tolist(),
        }
        if z_uniq is not None:
            payload["z_uniq"] = z_uniq
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        rows.append(
            {
                "mode": mode_name,
                "task": task_name,
                "val_mae": best_val_mae,
                "test_mae": m_te["mae"],
                "test_r2": m_te["r2"],
                "close5": m_te["close5"],
                "base_desc": f"{spec_name}({spec_metrics['mae']:.1f}/{spec_metrics['r2']:+.2f})",
                "time": dt_task,
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 7: Kontinuierliche 8-Bit-Aufgaben mit Epsilon-Lexicase."
    )
    parser.add_argument("--modes", type=str, default="L1_het,L2_het")
    parser.add_argument(
        "--tasks",
        type=str,
        default=",".join(CONTINUOUS_TASKS),
    )
    parser.add_argument("--pop", type=int, default=64)
    parser.add_argument("--gens", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--ticks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in CONTINUOUS_TASKS:
            raise ValueError(f"Unknown task {t!r}; valid: {CONTINUOUS_TASKS}")

    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    all_rows: list[dict[str, object]] = []
    t_all = time.perf_counter()

    for mode_name in modes:
        all_rows.extend(
            run_mode_tasks(
                mode_name=mode_name,
                tasks=tasks,
                pop_size=args.pop,
                generations=args.gens,
                batch_size=args.batch,
                ticks=args.ticks,
                base_seed=args.seed,
                brains_dir=brains_dir,
            )
        )

    print("\n=== Zusammenfassung Kontinuierliche Aufgaben ===", flush=True)
    header = (
        f"{'Mode':8s} | {'Task':18s} | {'ValMAE':7s} | {'TestMAE':7s} | "
        f"{'TestR2':7s} | {'Close5':6s} | {'BaseName(MAE/R2)':22s} | {'Time':7s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in all_rows:
        print(
            f"{str(r['mode']):8s} | {str(r['task']):18s} | "
            f"{float(r['val_mae']):7.2f} | {float(r['test_mae']):7.2f} | "
            f"{float(r['test_r2']):+7.3f} | {float(r['close5']):6.3f} | "
            f"{str(r['base_desc']):22s} | {float(r['time']):6.2f}s",
            flush=True,
        )
    print(f"\nGesamtlaufzeit: {time.perf_counter() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
