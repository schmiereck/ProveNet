"""Prio 1: Evolutionäre Universen-Suche (homogenes ROM) nach Edge-of-Chaos- & Soliton-Physik."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.isa import disassemble_instruction
from src.physics_eval import UniverseMetrics, evaluate_universe, save_universe_genome
from src.topology import HexGrid2D, Ring1D, Topology


def _mutate_genome(genome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    child = genome.copy()
    num_mods, mod_len = child.shape
    num_flips = int(rng.integers(1, 4))
    for _ in range(num_flips):
        m = int(rng.integers(0, num_mods))
        p = int(rng.integers(0, mod_len))
        b = int(rng.integers(0, 12))
        child[m, p] ^= np.uint16(1 << b)
    if rng.random() < 0.15:
        m = int(rng.integers(0, num_mods))
        p = int(rng.integers(0, mod_len))
        child[m, p] = np.uint16(rng.integers(0, 4096))
    return child


def _crossover_genomes(
    parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    child = parent_a.copy()
    mask = rng.random(parent_a.shape) < 0.5
    child[mask] = parent_b[mask]
    return child


def _eval_multi_seed(
    genome: np.ndarray,
    topology: Topology,
    warmup: int,
    window: int,
    seed: int,
    mode: str,
    alpha: float,
    beta: float,
    p_max: float,
) -> tuple[float, UniverseMetrics]:
    m1 = evaluate_universe(
        genome,
        topology,
        warmup=warmup,
        window=window,
        seed=seed,
        alpha=alpha,
        beta=beta,
        p_max=p_max,
        mode=mode,
    )
    m2 = evaluate_universe(
        genome,
        topology,
        warmup=warmup,
        window=window,
        seed=seed + 101,
        alpha=alpha,
        beta=beta,
        p_max=p_max,
        mode=mode,
    )
    avg_fit = 0.5 * (m1.fitness + m2.fitness)
    rep = m1 if m1.fitness <= m2.fitness else m2
    return float(avg_fit), rep


def run_evolution(
    label: str,
    topology: Topology,
    scale_up_topology: Topology,
    topology_hint: str,
    out_path: Path,
    mode: str = "edge_of_chaos",
    pop_size: int = 24,
    generations: int = 25,
    warmup: int = 60,
    window: int = 140,
    alpha: float = 0.10,
    beta: float = 0.02,
    p_max: float = 0.25,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    num_mods, mod_len = 4, 16
    population = [
        rng.integers(0, 4096, size=(num_mods, mod_len), dtype=np.uint16)
        for _ in range(pop_size)
    ]

    print(
        f"\n=== Prio 1 Evolution ({mode}): {label} | Pop={pop_size} | Gen={generations} | "
        f"alpha={alpha}, beta={beta}, p_max={p_max} | Warmup={warmup}, Window={window} | Seed={seed} ===",
        flush=True,
    )
    is_transport = mode in ("soliton", "soliton_strict")
    if is_transport:
        header = (
            f"{'Gen':>3} | {'BestFit':>7} | {'MeanFit':>7} | {'Struct':>6} | "
            f"{'Act':>6} | {'Comp':>6} | {'Crit':>6} | {'Motion':>6} | {'ShCorr':>6} | {'Shift':>7}"
        )
    else:
        header = (
            f"{'Gen':>3} | {'BestFit':>7} | {'MeanFit':>7} | {'Struct':>6} | "
            f"{'Act':>6} | {'Comp':>6} | {'Crit':>6} | {'Pers':>6} | {'max(R)':>7}"
        )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    best_genome = population[0].copy()
    best_fit = -1.0
    best_metrics: UniverseMetrics | None = None
    t_start = time.perf_counter()

    for gen in range(1, generations + 1):
        scores: list[float] = []
        reps: list[UniverseMetrics] = []
        for g in population:
            fit, rep = _eval_multi_seed(
                g, topology, warmup, window, seed, mode, alpha, beta, p_max
            )
            scores.append(fit)
            reps.append(rep)

        order = np.argsort(scores)[::-1]
        top_idx = int(order[0])
        if scores[top_idx] > best_fit:
            best_fit = scores[top_idx]
            best_genome = population[top_idx].copy()
            best_metrics = reps[top_idx]

        top_rep = reps[top_idx]
        mean_fit = float(np.mean(scores))
        if is_transport:
            shift_lbl = (
                f"N{top_rep.shift_dir}*{top_rep.shift_dist}"
                if top_rep.shift_dir >= 0
                else "  none"
            )
            print(
                f"{gen:3d} | {scores[top_idx]:7.4f} | {mean_fit:7.4f} | {top_rep.structure:6.3f} | "
                f"{top_rep.activity:6.3f} | {top_rep.complexity:6.3f} | "
                f"{top_rep.criticality:6.3f} | {top_rep.motion:6.3f} | "
                f"{top_rep.shifted_corr:6.3f} | {shift_lbl:>7}",
                flush=True,
            )
        else:
            print(
                f"{gen:3d} | {scores[top_idx]:7.4f} | {mean_fit:7.4f} | {top_rep.structure:6.3f} | "
                f"{top_rep.activity:6.3f} | {top_rep.complexity:6.3f} | "
                f"{top_rep.criticality:6.3f} | {top_rep.persistence:6.3f} | {top_rep.max_r:7.3f}",
                flush=True,
            )

        if gen == generations:
            break

        next_pop: list[np.ndarray] = [
            population[int(order[i])].copy() for i in range(min(3, pop_size))
        ]
        while len(next_pop) < pop_size:
            cand_a = rng.choice(pop_size, size=min(3, pop_size), replace=False)
            pa = population[int(cand_a[int(np.argmax([scores[c] for c in cand_a]))])]
            if rng.random() < 0.30:
                cand_b = rng.choice(pop_size, size=min(3, pop_size), replace=False)
                pb = population[int(cand_b[int(np.argmax([scores[c] for c in cand_b]))])]
                child = _crossover_genomes(pa, pb, rng)
            else:
                child = pa
            next_pop.append(_mutate_genome(child, rng))
        population = next_pop

    elapsed = time.perf_counter() - t_start
    assert best_metrics is not None
    save_universe_genome(
        path=out_path,
        genome=best_genome,
        name=f"Best {mode} {label} (Fit={best_fit:.3f})",
        topology_hint=topology_hint,
        metrics=best_metrics,
        physics={"alpha": alpha, "beta": beta, "p_max": p_max},
    )
    print(f"\nGespeichert: {out_path} (Laufzeit: {elapsed:.1f}s)", flush=True)

    print("--- Disassembly Bestes Genom ---", flush=True)
    for m in range(num_mods):
        instrs = [
            f"{pos:02d}:{disassemble_instruction(int(best_genome[m, pos]))}"
            for pos in range(mod_len)
        ]
        print(f"Mod {m}: " + " | ".join(instrs), flush=True)

    scaled = evaluate_universe(
        best_genome,
        scale_up_topology,
        warmup=80,
        window=160,
        seed=seed + 777,
        alpha=alpha,
        beta=beta,
        p_max=p_max,
        mode=mode,
    )
    print(
        f"Skalierungs-Check ({scale_up_topology.num_cells} Zellen): "
        f"Fit={scaled.fitness:.4f} | Struct={scaled.structure:.3f} | Act={scaled.activity:.3f} | "
        f"Comp={scaled.complexity:.3f} (ratio={scaled.comp_ratio:.3f}) | "
        f"Crit={scaled.criticality:.3f} (dmg={scaled.damage:.4f}) | "
        f"Pers={scaled.persistence:.3f} | Motion={scaled.motion:.3f} "
        f"(ShCorr={scaled.shifted_corr:.3f} @ N{scaled.shift_dir}*{scaled.shift_dist}) | "
        f"max(R)={scaled.max_r:.3f} | drift={scaled.drift:.1e}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prio 1: Evolutionäre Universen-Suche (homogenes ROM) für ProveNet."
    )
    parser.add_argument(
        "--topology",
        choices=("ring", "tri", "both"),
        default="both",
        help="Ziel-Topologie",
    )
    parser.add_argument(
        "--mode",
        choices=("edge_of_chaos", "soliton", "soliton_strict"),
        default="edge_of_chaos",
        help="Bewertungsmodus (edge_of_chaos, soliton oder soliton_strict)",
    )
    parser.add_argument("--pop", type=int, default=24, help="Populationsgröße")
    parser.add_argument("--gens", type=int, default=25, help="Generationen")
    parser.add_argument("--warmup", type=int, default=60, help="Warmup-Takte")
    parser.add_argument("--window", type=int, default=140, help="Messfenster-Takte")
    parser.add_argument("--alpha", type=float, default=0.10, help="Diffusionsrate")
    parser.add_argument("--beta", type=float, default=0.02, help="Stoffwechselrate")
    parser.add_argument("--p-max", type=float, default=0.25, help="Max. Pumpstärke")
    parser.add_argument("--seed", type=int, default=42, help="RNG-Seed")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "genomes",
        help="Ausgabeverzeichnis für JSON-Genome",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prefix = {
        "edge_of_chaos": "best",
        "soliton": "soliton",
        "soliton_strict": "strict_soliton",
    }[args.mode]
    if args.topology in ("ring", "both"):
        run_evolution(
            label="Ring1D(32)",
            topology=Ring1D(32),
            scale_up_topology=Ring1D(64),
            topology_hint="Ring 64",
            out_path=args.out_dir / f"{prefix}_ring1d.json",
            mode=args.mode,
            pop_size=args.pop,
            generations=args.gens,
            warmup=args.warmup,
            window=args.window,
            alpha=args.alpha,
            beta=args.beta,
            p_max=args.p_max,
            seed=args.seed,
        )
    if args.topology in ("tri", "both"):
        run_evolution(
            label="Tri2D(8x8)",
            topology=HexGrid2D(8, 8),
            scale_up_topology=HexGrid2D(32, 32),
            topology_hint="Tri 32x32",
            out_path=args.out_dir / f"{prefix}_tri2d.json",
            mode=args.mode,
            pop_size=args.pop,
            generations=args.gens,
            warmup=args.warmup,
            window=args.window,
            alpha=args.alpha,
            beta=args.beta,
            p_max=args.p_max,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
