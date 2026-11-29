"""Edge-of-Chaos-Evaluator und JSON-Genom-I/O für Richtung B (Universen-Suche)."""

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
    """Quantitative Edge-of-Chaos-Bewertung eines homogenen Universums."""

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
    corr = float(np.mean((a - float(np.mean(a))) * (b - float(np.mean(b)))) / (std_a * std_b))
    return float(max(-1.0, min(1.0, corr)))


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
) -> UniverseMetrics:
    """Simuliert ein homogenes Universum und bewertet Struktur, Dynamik, Komplexität & Kritikalität."""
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

    # Frühabbruch bei toten/eingefrorenen Universen spart Zwillingslauf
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
