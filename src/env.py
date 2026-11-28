"""Konservative Realitäts-Ebene mit Diffusion, aktivem Pumpen und Energy-Clocking."""

import numpy as np

from src.stack import LayerStack
from src.topology import Topology


class Environment:
    """Konservatives Skalarfeld R(x) >= 0 gekoppelt an einen LayerStack.

    Pro Realitäts-Takt laufen streng massenerhaltend ab:
    1. Diffusion (natürliche Entropie)
    2. Energy-Clocking (max. 1 Rechentakt pro Position bei clock_acc >= threshold)
    3. Aktives Pumpen durch aktive L0-Zellen (mit proportionaler Konfliktskalierung)
    4. Stoffwechsel-Dissipation (Wärmeverlust aktiver Zellen an ihre Nachbarn)
    5. Quantisierte Sensor-Einspeisung in L0 und synchroner Rechentakt des Stacks
    """

    def __init__(
        self,
        topology: Topology,
        stack: LayerStack,
        alpha: float = 0.10,
        p_max: float = 0.25,
        clock_threshold: float = 1.0,
        beta: float = 0.02,
        mutation_rate: float = 1e-4,
        sensor_scale: float = 1000.0,
        R_init: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not (0.0 <= alpha < 1.0):
            raise ValueError(f"alpha must be in [0, 1), got {alpha}")
        if not (0.0 <= p_max <= 1.0):
            raise ValueError(f"p_max must be in [0, 1], got {p_max}")
        if clock_threshold <= 0.0:
            raise ValueError(f"clock_threshold must be > 0, got {clock_threshold}")
        if not (0.0 <= beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        if not (0.0 <= mutation_rate <= 1.0):
            raise ValueError(f"mutation_rate must be in [0, 1], got {mutation_rate}")
        if sensor_scale <= 0.0:
            raise ValueError(f"sensor_scale must be > 0, got {sensor_scale}")

        self.topology = topology
        self.stack = stack
        self.alpha = float(alpha)
        self.p_max = float(p_max)
        self.clock_threshold = float(clock_threshold)
        self.beta = float(beta)
        self.mutation_rate = float(mutation_rate)
        self.sensor_scale = float(sensor_scale)
        self.rng = np.random.default_rng() if rng is None else rng

        n = topology.num_cells
        if R_init is None:
            raw = 1.0 + self.rng.uniform(-0.1, 0.1, size=n)
            self.R = raw * (float(n) / raw.sum())
        else:
            r_arr = np.asarray(R_init, dtype=np.float64).copy()
            if r_arr.shape != (n,):
                raise ValueError(f"R_init must have shape ({n},), got {r_arr.shape}")
            if np.any(r_arr < 0.0) or not np.all(np.isfinite(r_arr)):
                raise ValueError("R_init must contain finite non-negative values")
            self.R = r_arr

        self.clock_acc = np.zeros(n, dtype=np.float64)
        self.total_ticks = np.zeros(n, dtype=np.int64)

    def quantize_reality(self) -> np.ndarray:
        """Quantisiert R(x) mit sensor_scale auf uint16 für i_down von L0."""
        return np.clip(np.round(self.R * self.sensor_scale), 0, 65535).astype(
            np.uint16
        )

    def apply_diffusion(self) -> None:
        """Gleichmäßige konservative Diffusion eines Anteils alpha an alle Nachbarn."""
        if self.alpha <= 0.0:
            return
        n = self.topology.num_cells
        deg = self.topology.num_neighbors
        outflow = self.alpha * self.R
        per_nbr = outflow / deg
        inflow = np.bincount(
            self.topology.neighbors.ravel(),
            weights=np.repeat(per_nbr, deg),
            minlength=n,
        )
        self.R = self.R - outflow + inflow

    def apply_pumping(self, o_l0: np.ndarray, active_mask: np.ndarray) -> None:
        """Gerichtetes Pumpen durch aktive L0-Zellen mit proportionaler Konfliktskalierung."""
        idx = np.flatnonzero(active_mask)
        if idx.size == 0 or self.p_max <= 0.0:
            return

        n = self.topology.num_cells
        deg = self.topology.num_neighbors
        o_act = np.asarray(o_l0, dtype=np.uint16)[idx]

        dir_slot = (o_act & np.uint16(0x07)) % deg
        nbr = self.topology.neighbors[idx, dir_slot]
        is_push = ((o_act >> np.uint16(3)) & np.uint16(0x01)) == 1
        p = (
            ((o_act >> np.uint16(4)) & np.uint16(0x0F)).astype(np.float64)
            / 15.0
            * self.p_max
        )

        src = np.where(is_push, idx, nbr)
        dst = np.where(is_push, nbr, idx)

        req_flow = p * self.R[src]
        total_req_out = np.bincount(src, weights=req_flow, minlength=n)

        scale = np.ones(n, dtype=np.float64)
        safe_cap = self.R * (1.0 - 1e-12)
        over = (total_req_out > 0.0) & (total_req_out > safe_cap)
        scale[over] = safe_cap[over] / total_req_out[over]

        actual_flow = req_flow * scale[src]
        outflow = np.bincount(src, weights=actual_flow, minlength=n)
        inflow = np.bincount(dst, weights=actual_flow, minlength=n)
        self.R = self.R - outflow + inflow

    def apply_metabolism(self, active_mask: np.ndarray) -> None:
        """Dissipiert Anteil beta * R[x] aktiver Zellen gleichmäßig an deren Nachbarn."""
        if self.beta <= 0.0 or not np.any(active_mask):
            return
        n = self.topology.num_cells
        deg = self.topology.num_neighbors
        idx = np.flatnonzero(active_mask)

        out_vals = self.beta * self.R[idx]
        per_nbr = out_vals / deg
        outflow = np.zeros(n, dtype=np.float64)
        outflow[idx] = out_vals
        inflow = np.bincount(
            self.topology.neighbors[idx].ravel(),
            weights=np.repeat(per_nbr, deg),
            minlength=n,
        )
        self.R = self.R - outflow + inflow

    def step(self, override_l0_output: np.ndarray | None = None) -> np.ndarray:
        """Führt einen vollständigen Realitäts-Takt aus und liefert active_mask."""
        self.apply_diffusion()

        self.clock_acc += self.R
        active_mask = self.clock_acc >= self.clock_threshold
        self.clock_acc[active_mask] -= self.clock_threshold
        self.total_ticks[active_mask] += 1

        o_l0 = self.stack.o[0] if override_l0_output is None else override_l0_output
        self.apply_pumping(o_l0, active_mask)
        self.apply_metabolism(active_mask)

        i_down_l0 = self.quantize_reality()
        self.stack.step(
            i_down_bottom=i_down_l0,
            active_mask=active_mask,
            mutation_rate=self.mutation_rate,
            rng=self.rng,
        )
        return active_mask
