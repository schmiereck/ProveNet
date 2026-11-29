"""Mechanistische Analyse eines evolvierten homogenen Universums-Genoms."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.env import Environment
from src.isa import Op
from src.physics_eval import _shifted_lag_correlation, load_universe_genome
from src.stack import LayerStack
from src.topology import HexGrid2D, Ring1D, Topology


def _make_topology(name: str) -> Topology:
    if name == "ring64":
        return Ring1D(64)
    if name == "ring32":
        return Ring1D(32)
    if name == "tri32":
        return HexGrid2D(32, 32)
    if name == "tri64":
        return HexGrid2D(64, 64)
    return HexGrid2D(8, 8)


def analyze_genome(
    json_path: Path | str,
    topo: Topology,
    steps: int = 300,
    warmup: int = 100,
    lag: int = 6,
    seed: int = 42,
) -> None:
    data = load_universe_genome(json_path)
    g = data["genome"]
    phys = data.get("physics", {})

    rng = np.random.default_rng(seed)
    stack = LayerStack(
        topo,
        num_layers=2,
        num_mods=g.shape[0],
        mod_len=g.shape[1],
        init_mode="zero",
        shared_genome=g,
        rng=rng,
    )
    env = Environment(
        topo,
        stack,
        alpha=float(phys.get("alpha", 0.10)),
        p_max=float(phys.get("p_max", 0.25)),
        clock_threshold=float(phys.get("clock_threshold", 1.0)),
        beta=float(phys.get("beta", 0.02)),
        mutation_rate=0.0,
        r_starve=0.0,
        copy_mutation_rate=0.0,
        rng=rng,
    )
    init_sum = float(env.R.sum())

    mod_counts = np.zeros(g.shape[0], dtype=np.int64)
    l0_op_counts = np.zeros(16, dtype=np.int64)
    dir_pull = np.zeros(topo.num_neighbors, dtype=np.int64)
    dir_push = np.zeros(topo.num_neighbors, dtype=np.int64)
    p_hi_pull = p_hi_push = p_lo_pull = p_lo_push = 0
    r_snaps: list[np.ndarray] = []

    for t in range(steps):
        active = env.step()
        if t >= warmup:
            assert stack.mod is not None
            for m in range(g.shape[0]):
                mod_counts[m] += int(np.sum(stack.mod == m))
            ops = stack.o[1] & np.uint16(0x0F)
            for k in range(16):
                l0_op_counts[k] += int(np.sum(ops == k))

            o0 = stack.o[0]
            strength = (o0 >> np.uint16(4)) & np.uint16(0x0F)
            moving = active & (strength > 0)
            if np.any(moving):
                d = (o0[moving] & np.uint16(0x07)) % topo.num_neighbors
                is_push = ((o0[moving] >> np.uint16(3)) & np.uint16(0x01)) == 1
                r_m = env.R[moving]
                for k in range(topo.num_neighbors):
                    dir_pull[k] += int(np.sum((d == k) & (~is_push)))
                    dir_push[k] += int(np.sum((d == k) & is_push))
                p_hi_pull += int(np.sum((r_m >= 1.2) & (~is_push)))
                p_hi_push += int(np.sum((r_m >= 1.2) & is_push))
                p_lo_pull += int(np.sum((r_m <= 0.8) & (~is_push)))
                p_lo_push += int(np.sum((r_m <= 0.8) & is_push))
            r_snaps.append(env.R.copy())

    r_arr = np.array(r_snaps)
    r_last = r_arr[-1]
    nbr_max = r_last[topo.neighbors].max(axis=1)
    peaks = np.flatnonzero((r_last > nbr_max) & (r_last > 1.5))

    corr_0, sh_corr, sh_dir, sh_dist = _shifted_lag_correlation(
        r_arr, topo, lag=lag, max_steps=6
    )

    print(
        f"=== Analyse: {data.get('name', json_path)} auf {topo.__class__.__name__}({topo.num_cells} Zellen) ==="
    )
    print(
        f"R stats: min={r_last.min():.3f}, mean={r_last.mean():.3f}, "
        f"std={r_last.std():.3f}, p95={np.percentile(r_last, 95):.3f}, "
        f"max={r_last.max():.3f}, drift={abs(float(r_last.sum()) - init_sum):.1e}"
    )
    top_peaks = np.round(np.sort(r_last[peaks])[-5:], 2).tolist() if len(peaks) else []
    print(f"Lokale Peaks (> alle Nachbarn & > 1.5): {len(peaks)} | Top 5: {top_peaks}")
    print(
        "Aktive Module (%):",
        np.round(100.0 * mod_counts / max(1, mod_counts.sum()), 1).tolist(),
    )
    top_ops = np.argsort(l0_op_counts)[::-1][:5]
    print(
        "Top L0-Opcodes von L1:",
        [
            (Op(int(k)).name, round(100.0 * l0_op_counts[k] / max(1, l0_op_counts.sum()), 1))
            for k in top_ops
        ],
    )
    print("Pump PULL pro Richtung N0..:", dir_pull.tolist())
    print("Pump PUSH pro Richtung N0..:", dir_push.tolist())
    tot_hi = max(1, p_hi_pull + p_hi_push)
    tot_lo = max(1, p_lo_pull + p_lo_push)
    print(
        f"Energie-Schaltung: R>=1.2 -> {100*p_hi_pull/tot_hi:.1f}% PULL / {100*p_hi_push/tot_hi:.1f}% PUSH | "
        f"R<=0.8 -> {100*p_lo_pull/tot_lo:.1f}% PULL / {100*p_lo_push/tot_lo:.1f}% PUSH"
    )
    speed = sh_dist / float(lag) if sh_dist > 0 else 0.0
    print(
        f"Transport (Lag={lag}): corr_0={corr_0:.3f} | max_shifted_corr={sh_corr:.3f} "
        f"@ Richtung N{sh_dir}, Distanz={sh_dist} Zellen ({speed:.2f} Zellen/Takt)"
    )
    pcell = int(np.argmax(r_arr.mean(axis=0)))
    series = r_arr[:, pcell]
    print(
        f"Hotspot-Zelle {pcell}: min={series.min():.2f}, mean={series.mean():.2f}, "
        f"max={series.max():.2f}, std={series.std():.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mechanistische Analyse eines gespeicherten Universums-Genoms."
    )
    parser.add_argument("genome_path", type=Path, help="Pfad zur Genom-JSON")
    parser.add_argument(
        "--topology",
        choices=("ring32", "ring64", "tri8", "tri32", "tri64"),
        default="tri32",
        help="Topologie für die Analyse",
    )
    parser.add_argument("--steps", type=int, default=300, help="Gesamttakte")
    parser.add_argument("--warmup", type=int, default=100, help="Warmup-Takte")
    parser.add_argument("--lag", type=int, default=6, help="Zeit-Lag für Transport-Korrelation")
    parser.add_argument("--seed", type=int, default=42, help="RNG-Seed")
    args = parser.parse_args()
    analyze_genome(
        args.genome_path,
        _make_topology(args.topology),
        steps=args.steps,
        warmup=args.warmup,
        lag=args.lag,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
