"""Kleine Beobachtungsexperimente für ProveNet (geringer RAM-Bedarf)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.env import Environment
from src.isa import Op, encode_instruction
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
    steps: int = 2000,
    seed: int = 42,
    mutation_rate: float = 1e-4,
    homogeneous_genome: bool = False,
    seed_harvester: bool = False,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    stack = LayerStack(
        topology=topo,
        num_layers=2,
        autonomous_top=True,
        num_mods=4,
        mod_len=16,
        rng=rng,
    )
    assert stack.memory is not None

    if homogeneous_genome:
        stack.memory[:] = stack.memory[0:1]

    if seed_harvester:
        # Zelle 0 erhält einen statischen Max-Pull-Zustand:
        # L0.o[0] = 0xFFF7 (Bit 3 = 0 PULL, Bits 4..7 = 15 max p_max, dir = 7 % deg)
        # L1 führt dauerhaft NOP aus -> L1.o[0] = 0 (NOP für L0) -> L0.o[0] bleibt 0xFFF7
        stack.o[0, 0] = np.uint16(0xFFF7)
        stack.o[1, 0] = encode_instruction(Op.NOP)
        stack.memory[0, :, :] = encode_instruction(Op.NOP)

    env = Environment(
        topology=topo,
        stack=stack,
        alpha=0.10,
        p_max=0.25,
        clock_threshold=1.0,
        beta=0.02,
        mutation_rate=mutation_rate,
        sensor_scale=1000.0,
        rng=rng,
    )
    initial_sum = float(env.R.sum())

    for _ in range(steps):
        env.step()

    h_max = float(np.log2(topo.num_cells))
    h_r_ratio = shannon_entropy_field(env.R) / h_max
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
        "drift": abs(float(env.R.sum()) - initial_sum),
    }

    if seed_harvester:
        rank = int(np.sum(env.R > env.R[0])) + 1
        others_ticks = float(env.total_ticks[1:].mean())
        metrics["harv_r0"] = float(env.R[0])
        metrics["harv_rank"] = float(rank)
        metrics["harv_t0"] = float(env.total_ticks[0])
        metrics["harv_t_others"] = others_ticks

    print(
        f"{label:<36} | H/Hm={metrics['h_r_ratio']:.4f} | "
        f"R=[{metrics['r_min']:.3f}, {metrics['r_max']:.3f}] | "
        f"GiniR={metrics['gini_r']:.3f} | "
        f"Takte={metrics['t_min']:.0f}/{metrics['t_avg']:.1f}/{metrics['t_max']:.0f} | "
        f"GiniT={metrics['gini_t']:.3f} | H0={metrics['h_l0']:.2f} H1={metrics['h_l1']:.2f} | "
        f"drift={metrics['drift']:.1e}"
    )
    if seed_harvester:
        print(
            f"   -> Harvester Zelle 0: R[0]={metrics['harv_r0']:.4f} "
            f"(Rang {int(metrics['harv_rank'])}/{topo.num_cells}), "
            f"Takte[0]={int(metrics['harv_t0'])} vs. Rest-Ø={metrics['harv_t_others']:.1f}"
        )
    return metrics


def main() -> None:
    steps = 2000
    seed = 42
    for topo_name, topo in (("Ring1D(32)", Ring1D(32)), ("HexGrid2D(8, 8)", HexGrid2D(8, 8))):
        print(f"\n=== Beobachtung: {topo_name} über {steps} Takte (Seed={seed}) ===")
        run_scenario("A. Random Soup (mut=1e-4)", topo, steps=steps, seed=seed, mutation_rate=1e-4)
        run_scenario("B. Random Soup (mut=0.0)", topo, steps=steps, seed=seed, mutation_rate=0.0)
        run_scenario(
            "C. Homogenes Genom (mut=0.0)",
            topo,
            steps=steps,
            seed=seed,
            mutation_rate=0.0,
            homogeneous_genome=True,
        )
        run_scenario(
            "D. Seeded Harvester vs Soup (mut=0)",
            topo,
            steps=steps,
            seed=seed,
            mutation_rate=0.0,
            seed_harvester=True,
        )


if __name__ == "__main__":
    main()
