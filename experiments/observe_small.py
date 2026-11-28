"""Kleine Beobachtungsexperimente für ProveNet (geringer RAM-Bedarf)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.env import Environment
from src.stack import LayerStack
from src.topology import HexGrid2D, Ring1D, Topology


def shannon_entropy_field(R: np.ndarray) -> float:
    total = float(R.sum())
    if total <= 0.0:
        return 0.0
    p = R[R > 0.0] / total
    return float(-np.sum(p * np.log2(p)))


def shannon_entropy_states(states: np.ndarray) -> float:
    if states.size == 0:
        return 0.0
    _, counts = np.unique(states, return_counts=True)
    p = counts.astype(np.float64) / float(states.size)
    return float(-np.sum(p * np.log2(p)))


def gini_coefficient(values: np.ndarray) -> float:
    arr = np.sort(np.asarray(values, dtype=np.float64))
    total = float(arr.sum())
    n = arr.size
    if n == 0 or total <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * total) - (n + 1.0) / n)


def run_scenario(
    label: str,
    topo: Topology,
    steps: int = 1200,
    seed: int = 42,
    init_mode: str = "random",
    r_starve: float = 0.25,
    gamma: float = 2.0,
    copy_mutation_rate: float = 0.1,
    mutation_rate: float = 1e-4,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    stack = LayerStack(
        topology=topo,
        num_layers=2,
        autonomous_top=True,
        num_mods=4,
        mod_len=16,
        init_mode=init_mode,
        rng=rng,
    )
    env = Environment(
        topology=topo,
        stack=stack,
        alpha=0.10,
        p_max=0.25,
        clock_threshold=1.0,
        beta=0.02,
        mutation_rate=mutation_rate,
        sensor_scale=1000.0,
        r_starve=r_starve,
        gamma=gamma,
        copy_mutation_rate=copy_mutation_rate,
        rng=rng,
    )
    initial_sum = float(env.R.sum())

    for _ in range(steps):
        env.step()

    h_max = float(np.log2(topo.num_cells))
    h_r_ratio = shannon_entropy_field(env.R) / h_max
    seeded_cells = (
        int(np.sum(np.isin(env.lineage, stack.seed_positions)))
        if stack.seed_positions
        else 0
    )
    metrics: dict[str, float] = {
        "h_r_ratio": h_r_ratio,
        "r_max": float(env.R.max()),
        "r_min": float(env.R.min()),
        "r_var": float(env.R.var()),
        "gini_r": gini_coefficient(env.R),
        "t_min": float(env.total_ticks.min()),
        "t_avg": float(env.total_ticks.mean()),
        "t_max": float(env.total_ticks.max()),
        "gini_t": gini_coefficient(env.total_ticks),
        "h_l0": shannon_entropy_states(stack.o[0]),
        "h_l1": shannon_entropy_states(stack.o[1]),
        "takeovers": float(env.total_takeovers),
        "lineages": float(np.unique(env.lineage).size),
        "seeded_cells": float(seeded_cells),
        "drift": abs(float(env.R.sum()) - initial_sum),
    }

    print(
        f"{label:<36} | H/Hm={metrics['h_r_ratio']:.4f} | "
        f"var={metrics['r_var']:.3f} | Rmax={metrics['r_max']:.3f} | "
        f"GiniR={metrics['gini_r']:.3f} | Takte={metrics['t_min']:.0f}/{metrics['t_avg']:.0f}/{metrics['t_max']:.0f} | "
        f"Üb={int(metrics['takeovers']):3d} | Lin={int(metrics['lineages']):2d} | "
        f"SeedZ={int(metrics['seeded_cells']):2d} | drift={metrics['drift']:.1e}"
    )
    return metrics


def main() -> None:
    steps = 1200
    seed = 42
    for topo_name, topo in (("Ring1D(32)", Ring1D(32)), ("HexGrid2D(8, 8)", HexGrid2D(8, 8))):
        print(f"\n=== Beobachtung: {topo_name} über {steps} Takte (Seed={seed}) ===")
        run_scenario("A. Random, ohne Selektion", topo, steps=steps, seed=seed, init_mode="random", r_starve=0.0)
        run_scenario("B. Random, mit Selektion", topo, steps=steps, seed=seed, init_mode="random", r_starve=0.25)
        run_scenario("C. Seeded, ohne Selektion", topo, steps=steps, seed=seed, init_mode="seeded", r_starve=0.0)
        run_scenario("D. Seeded, mit Selektion", topo, steps=steps, seed=seed, init_mode="seeded", r_starve=0.25)


if __name__ == "__main__":
    main()
