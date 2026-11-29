"""Edge-of-Chaos- und Soliton-Evaluator sowie JSON-Genom-I/O für Richtung B."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import zlib

import numpy as np

from src.env import Environment
from src.isa import disassemble_instruction
from src.stack import LayerStack
from src.topology import Topology


@dataclass(frozen=True)
class UniverseMetrics:
    """Quantitative Bewertung eines homogenen Universums (Edge-of-Chaos & Transport)."""

    fitness: float
    structure: float
    activity: float
    complexity: float
    criticality: float
    persistence: float
    mean_std: float
    mean_dR: float
    comp_ratio: float
    damage: float
    autocorr_lag: float
    max_r: float
    drift: float
    motion: float = 0.0
    shifted_corr: float = 0.0
    shift_dir: int = -1
    shift_dist: int = 0


def _lag_correlation(r_hist: np.ndarray, lag: int = 8) -> float:
    """Berechnet die mittlere Pearson-Korrelation zwischen R(t) und R(t + lag)."""
    if r_hist.shape[0] <= lag:
        return 0.0
    a = r_hist[:-lag].ravel()
    b = r_hist[lag:].ravel()
    std_a = float(np.std(a))
    std_b = float(np.std(b))
    if std_a < 1e-12 or std_b < 1e-12:
        return 0.0
    corr = float(
        np.mean((a - float(np.mean(a))) * (b - float(np.mean(b)))) / (std_a * std_b)
    )
    return float(max(-1.0, min(1.0, corr)))


def _geodesic_shifts(
    topology: Topology, max_steps: int = 6
) -> list[tuple[int, int, np.ndarray]]:
    """Erzeugt (Richtung k, Schrittweite d, Permutations-Array)-Tupel entlang des Gitters."""
    shifts: list[tuple[int, int, np.ndarray]] = []
    base = np.arange(topology.num_cells, dtype=np.intp)
    for k in range(topology.num_neighbors):
        perm = base.copy()
        for d in range(1, max_steps + 1):
            perm = topology.neighbors[perm, k]
            shifts.append((k, d, perm.copy()))
    return shifts


def _shifted_lag_correlation(
    r_hist: np.ndarray,
    topology: Topology,
    lag: int = 6,
    max_steps: int = 6,
    shifts: list[tuple[int, int, np.ndarray]] | None = None,
) -> tuple[float, float, int, int]:
    """Misst ortsfeste (corr_0) vs. verschobene Raum-Zeit-Korrelation über `lag` Takte."""
    if r_hist.shape[0] <= lag:
        return 0.0, 0.0, -1, 0

    a = r_hist[:-lag]
    b = r_hist[lag:]
    a_flat = a.ravel()
    std_a = float(np.std(a_flat))
    if std_a < 1e-12:
        return 0.0, 0.0, -1, 0
    a_centered = a_flat - float(np.mean(a_flat))

    b_flat = b.ravel()
    std_b = float(np.std(b_flat))
    if std_b < 1e-12:
        return 0.0, 0.0, -1, 0
    b_mean = float(np.mean(b_flat))

    corr_0 = float(np.mean(a_centered * (b_flat - b_mean)) / (std_a * std_b))
    corr_0 = float(max(-1.0, min(1.0, corr_0)))

    shift_list = _geodesic_shifts(topology, max_steps=max_steps) if shifts is None else shifts
    best_corr = -1.0
    best_dir = -1
    best_dist = 0

    for k, d, perm in shift_list:
        b_shift = b[:, perm].ravel()
        c = float(np.mean(a_centered * (b_shift - b_mean)) / (std_a * std_b))
        if c > best_corr:
            best_corr = c
            best_dir = k
            best_dist = d

    best_corr = float(max(-1.0, min(1.0, best_corr)))
    return corr_0, best_corr, best_dir, best_dist


def evaluate_universe(
    genome: np.ndarray,
    topology: Topology,
    warmup: int = 60,
    window: int = 140,
    seed: int = 42,
    num_layers: int = 2,
    alpha: float = 0.10,
    p_max: float = 0.25,
    beta: float = 0.02,
    clock_threshold: float = 1.0,
    sensor_scale: float = 1000.0,
    mode: str = "edge_of_chaos",
) -> UniverseMetrics:
    """Simuliert ein homogenes Universum und bewertet Struktur, Dynamik, Komplexität & Transport."""
    if mode not in ("edge_of_chaos", "soliton", "soliton_strict"):
        raise ValueError(
            f"mode must be 'edge_of_chaos', 'soliton', or 'soliton_strict', got {mode!r}"
        )

    g_arr = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    num_mods, mod_len = g_arr.shape
    n = topology.num_cells

    rng = np.random.default_rng(seed)
    raw = 1.0 + rng.uniform(-0.15, 0.15, size=n)
    r_init = raw * (float(n) / float(raw.sum()))

    stack = LayerStack(
        topology=topology,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        shared_genome=g_arr,
        rng=np.random.default_rng(seed),
    )
    env = Environment(
        topology=topology,
        stack=stack,
        alpha=alpha,
        p_max=p_max,
        clock_threshold=clock_threshold,
        beta=beta,
        mutation_rate=0.0,
        sensor_scale=sensor_scale,
        r_starve=0.0,
        gamma=2.0,
        copy_mutation_rate=0.0,
        R_init=r_init,
        rng=np.random.default_rng(seed),
    )
    initial_sum = float(env.R.sum())

    for _ in range(warmup):
        env.step()

    r_hist = np.empty((window, n), dtype=np.float64)
    for t in range(window):
        env.step()
        r_hist[t] = env.R

    drift = abs(float(env.R.sum()) - initial_sum)
    max_r = float(r_hist.max())
    mean_std = float(np.mean(np.std(r_hist, axis=1)))
    structure = float(1.0 - np.exp(-mean_std / 0.5))

    mean_dR = float(np.mean(np.abs(np.diff(r_hist, axis=0))))
    activity = float(
        np.exp(-0.5 * ((np.log10(max(mean_dR, 1e-6)) - (-1.0)) / 0.75) ** 2)
    )

    quant = np.clip(np.floor(r_hist * 4.0), 0, 15).astype(np.uint8)
    raw_bytes = quant.tobytes()
    comp_bytes = zlib.compress(raw_bytes, level=6)
    comp_ratio = float(len(comp_bytes)) / float(max(1, len(raw_bytes)))
    complexity = float(np.exp(-0.5 * ((comp_ratio - 0.24) / 0.14) ** 2))

    autocorr_lag = _lag_correlation(r_hist, lag=8)
    persistence = float(max(0.0, autocorr_lag))

    # Frühabbruch bei toten/eingefrorenen Universen spart Transport- & Zwillingslauf
    if structure < 0.05 or activity < 0.05:
        return UniverseMetrics(
            fitness=0.0,
            structure=structure,
            activity=activity,
            complexity=complexity,
            criticality=0.0,
            persistence=persistence,
            mean_std=mean_std,
            mean_dR=mean_dR,
            comp_ratio=comp_ratio,
            damage=0.0,
            autocorr_lag=autocorr_lag,
            max_r=max_r,
            drift=drift,
        )

    lag = 8 if mode == "soliton_strict" else 6
    corr_0, shifted_corr, shift_dir, shift_dist = _shifted_lag_correlation(
        r_hist, topology, lag=lag, max_steps=6
    )
    coherent_transport = max(0.0, shifted_corr)
    net_gain = max(0.0, shifted_corr - max(0.0, corr_0))
    if mode == "soliton_strict":
        motion = float(coherent_transport * (1.0 - np.exp(-net_gain / 0.15)))
        early_stop = motion < 1e-4
    else:
        motion = float(
            coherent_transport * (0.15 + 0.85 * (1.0 - np.exp(-net_gain / 0.20)))
        )
        early_stop = mode == "soliton" and motion < 0.05

    if early_stop:
        return UniverseMetrics(
            fitness=0.0,
            structure=structure,
            activity=activity,
            complexity=complexity,
            criticality=0.0,
            persistence=persistence,
            mean_std=mean_std,
            mean_dR=mean_dR,
            comp_ratio=comp_ratio,
            damage=0.0,
            autocorr_lag=autocorr_lag,
            max_r=max_r,
            drift=drift,
            motion=motion,
            shifted_corr=shifted_corr,
            shift_dir=shift_dir,
            shift_dist=shift_dist,
        )

    # Zwillingslauf für Damage Spreading (winzige konservative Störung an Zelle 0)
    r_twin = r_init.copy()
    nbr0 = int(topology.neighbors[0, 0])
    delta = min(0.05, float(r_twin[0]) * 0.5)
    r_twin[0] -= delta
    r_twin[nbr0] += delta

    stack_twin = LayerStack(
        topology=topology,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        shared_genome=g_arr,
        rng=np.random.default_rng(seed),
    )
    env_twin = Environment(
        topology=topology,
        stack=stack_twin,
        alpha=alpha,
        p_max=p_max,
        clock_threshold=clock_threshold,
        beta=beta,
        mutation_rate=0.0,
        sensor_scale=sensor_scale,
        r_starve=0.0,
        gamma=2.0,
        copy_mutation_rate=0.0,
        R_init=r_twin,
        rng=np.random.default_rng(seed),
    )

    total_steps = warmup + window
    tail = min(20, window)
    r_twin_tail = np.empty((tail, n), dtype=np.float64)
    for t in range(total_steps):
        env_twin.step()
        if t >= total_steps - tail:
            r_twin_tail[t - (total_steps - tail)] = env_twin.R

    damage = float(np.mean(np.abs(r_hist[-tail:] - r_twin_tail)))
    criticality = float(
        np.exp(-0.5 * ((np.log10(max(damage, 1e-6)) - (-0.82)) / 0.80) ** 2)
    )

    if mode in ("soliton", "soliton_strict"):
        core = structure * activity * complexity * criticality * motion
        fitness = float(core ** 0.20)
    else:
        core = structure * activity * complexity * criticality * (0.2 + 0.8 * persistence)
        fitness = float(core ** 0.25)

    return UniverseMetrics(
        fitness=fitness,
        structure=structure,
        activity=activity,
        complexity=complexity,
        criticality=criticality,
        persistence=persistence,
        mean_std=mean_std,
        mean_dR=mean_dR,
        comp_ratio=comp_ratio,
        damage=damage,
        autocorr_lag=autocorr_lag,
        max_r=max_r,
        drift=drift,
        motion=motion,
        shifted_corr=shifted_corr,
        shift_dir=shift_dir,
        shift_dist=shift_dist,
    )


def save_universe_genome(
    path: Path | str,
    genome: np.ndarray,
    name: str,
    topology_hint: str,
    metrics: UniverseMetrics,
    physics: dict[str, float] | None = None,
) -> None:
    """Speichert ein geteiltes Universums-Genom inkl. Metriken und Disassembly als JSON."""
    g_arr = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    num_mods, mod_len = g_arr.shape
    phys = {
        "alpha": 0.10,
        "p_max": 0.25,
        "beta": 0.02,
        "clock_threshold": 1.0,
        "sensor_scale": 1000.0,
        "mutation_rate": 0.0,
        "r_starve": 0.0,
        "gamma": 2.0,
        "copy_mutation_rate": 0.0,
    }
    if physics:
        phys.update({k: float(v) for k, v in physics.items()})

    disasm = {
        f"mod_{m}": [
            f"{pos:02d}: 0x{int(g_arr[m, pos]):03X} {disassemble_instruction(int(g_arr[m, pos]))}"
            for pos in range(mod_len)
        ]
        for m in range(num_mods)
    }

    payload = {
        "name": name,
        "topology_hint": topology_hint,
        "num_mods": int(num_mods),
        "mod_len": int(mod_len),
        "init_mode": "zero",
        "physics": phys,
        "metrics": asdict(metrics),
        "genome": g_arr.tolist(),
        "disassembly": disasm,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_universe_genome(path: Path | str) -> dict:
    """Lädt ein Universums-Genom aus JSON und validiert Form und 12-Bit-Maske."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    g_arr = np.asarray(raw["genome"], dtype=np.uint16) & np.uint16(0x0FFF)
    if g_arr.ndim != 2:
        raise ValueError(f"Expected 2D genome array, got shape {g_arr.shape}")
    num_mods = int(raw.get("num_mods", g_arr.shape[0]))
    mod_len = int(raw.get("mod_len", g_arr.shape[1]))
    if g_arr.shape != (num_mods, mod_len):
        raise ValueError(
            f"Genome shape {g_arr.shape} does not match ({num_mods}, {mod_len})"
        )
    raw["genome"] = g_arr
    return raw
