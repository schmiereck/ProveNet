"""Baseline-Experiment: 2-Ebenen-System (L0, L1) auf Ring1D(64) und HexGrid2D(16, 16)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

# Ermöglicht sowohl `python experiments/baseline.py` als auch `python -m experiments.baseline`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.env import Environment
from src.stack import LayerStack
from src.topology import HexGrid2D, Ring1D, Topology


def shannon_entropy_field(R: np.ndarray) -> float:
    """Berechnet die Shannon-Entropie (in Bit) der normierten Energieverteilung R."""
    total = float(R.sum())
    if total <= 0.0:
        return 0.0
    p = R[R > 0.0] / total
    return float(-np.sum(p * np.log2(p)))


def shannon_entropy_states(states: np.ndarray) -> float:
    """Berechnet die Shannon-Entropie (in Bit) der empirischen Zustandsverteilung."""
    if states.size == 0:
        return 0.0
    _, counts = np.unique(states, return_counts=True)
    p = counts.astype(np.float64) / float(states.size)
    return float(-np.sum(p * np.log2(p)))


def run_baseline(
    name: str,
    topology: Topology,
    epochs: int,
    steps_per_epoch: int,
    seed: int,
    init_mode: str = "random",
    r_starve: float = 0.25,
    gamma: float = 2.0,
    copy_mutation_rate: float = 0.1,
) -> None:
    """Führt ein 2-Ebenen-Baseline-Experiment mit thermodynamischer & genetischer Selektion aus."""
    rng = np.random.default_rng(seed)
    stack = LayerStack(
        topology=topology,
        num_layers=2,
        autonomous_top=True,
        num_mods=4,
        mod_len=16,
        init_mode=init_mode,
        rng=rng,
    )
    env = Environment(
        topology=topology,
        stack=stack,
        alpha=0.10,
        p_max=0.25,
        clock_threshold=1.0,
        beta=0.02,
        mutation_rate=1e-4,
        sensor_scale=1000.0,
        r_starve=r_starve,
        gamma=gamma,
        copy_mutation_rate=copy_mutation_rate,
        rng=rng,
    )
    initial_sum = float(env.R.sum())

    print(
        f"\n=== {name} | Zellen={topology.num_cells} | init={init_mode} | "
        f"Epochen={epochs} x {steps_per_epoch} Takte | Seed={seed} ==="
    )
    header = (
        f"{'Epoche':>6} | {'H(R) [Bit]':>10} | {'max(R)':>8} | {'var(R)':>10} | "
        f"{'Takte/Zelle (avg/min/max)':>25} | {'H(L0)':>7} | {'H(L1)':>7} | "
        f"{'Übern.':>7} | {'Linien':>6} | {'|sum(R)-N|':>11}"
    )
    print(header)
    print("-" * len(header))

    for epoch in range(1, epochs + 1):
        for _ in range(steps_per_epoch):
            env.step()

        h_r = shannon_entropy_field(env.R)
        r_max = float(env.R.max())
        r_var = float(env.R.var())
        t_mean = float(env.total_ticks.mean())
        t_min = int(env.total_ticks.min())
        t_max = int(env.total_ticks.max())
        h_l0 = shannon_entropy_states(stack.o[0])
        h_l1 = shannon_entropy_states(stack.o[1])
        n_lin = int(np.unique(env.lineage).size)
        drift = abs(float(env.R.sum()) - initial_sum)

        ticks_str = f"{t_mean:6.1f} / {t_min:4d} / {t_max:5d}"
        print(
            f"{epoch:6d} | {h_r:10.4f} | {r_max:8.4f} | {r_var:10.6f} | "
            f"{ticks_str:>25} | {h_l0:7.3f} | {h_l1:7.3f} | "
            f"{env.total_takeovers:7d} | {n_lin:6d} | {drift:11.3e}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baseline-Experiment für die ProveNet-Zellulararchitektur."
    )
    parser.add_argument("--epochs", type=int, default=10, help="Anzahl der Epochen")
    parser.add_argument(
        "--steps-per-epoch", type=int, default=100, help="Realitäts-Takte pro Epoche"
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG-Seed")
    parser.add_argument(
        "--init-mode",
        choices=("random", "seeded"),
        default="random",
        help="Initialisierungsmodus",
    )
    parser.add_argument("--r-starve", type=float, default=0.25, help="Hungerschwelle")
    parser.add_argument("--gamma", type=float, default=2.0, help="Übernahme-Faktor")
    parser.add_argument(
        "--copy-mut", type=float, default=0.1, help="Kopier-Mutationsrate"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_baseline(
        name="Ring1D(64)",
        topology=Ring1D(64),
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        seed=args.seed,
        init_mode=args.init_mode,
        r_starve=args.r_starve,
        gamma=args.gamma,
        copy_mutation_rate=args.copy_mut,
    )
    run_baseline(
        name="HexGrid2D(16, 16)",
        topology=HexGrid2D(16, 16),
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        seed=args.seed,
        init_mode=args.init_mode,
        r_starve=args.r_starve,
        gamma=args.gamma,
        copy_mutation_rate=args.copy_mut,
    )


if __name__ == "__main__":
    main()
