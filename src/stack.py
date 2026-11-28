"""Vertikale Kopplung gestapelter Ebenen L0..L_{K-1} mit optionalem PC/MOD-Modus."""

import numpy as np

from src.isa import step_layer
from src.topology import Topology


class LayerStack:
    """Stapel aus K homogenen Zell-Ebenen über einer gemeinsamen Topologie.

    - Aufwärts (Feedback): ``i_down`` von L_m erhält ``o`` von L_{m-1}
      (für L_0: übergebenes ``i_down_bottom``).
    - Abwärts (Steuerung): ``i_up`` von L_m erhält ``o`` von L_{m+1}.
    - Oberste Ebene L_{K-1}: arbeitet im autonomen PC/MOD-Modus auf
      schreibgeschütztem ``memory[num_cells, num_mods, mod_len]`` (außer
      Mutationen via ``mutation_rate``) oder optional extern gesteuert.
    """

    def __init__(
        self,
        topology: Topology,
        num_layers: int = 2,
        autonomous_top: bool = True,
        num_mods: int = 4,
        mod_len: int = 16,
        rng: np.random.Generator | None = None,
    ) -> None:
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if num_mods < 1 or mod_len < 1:
            raise ValueError(
                f"num_mods and mod_len must be >= 1, got {num_mods}, {mod_len}"
            )

        self.topology = topology
        self.num_layers = int(num_layers)
        self.autonomous_top = bool(autonomous_top)
        self.num_mods = int(num_mods)
        self.mod_len = int(mod_len)
        self.rng = np.random.default_rng() if rng is None else rng

        n = topology.num_cells
        self.o = np.zeros((self.num_layers, n), dtype=np.uint16)
        self.cond = np.zeros((self.num_layers, n), dtype=np.bool_)

        if self.autonomous_top:
            self.pc: np.ndarray | None = np.zeros(n, dtype=np.uint16)
            self.mod: np.ndarray | None = np.zeros(n, dtype=np.uint16)
            self.memory: np.ndarray | None = self.rng.integers(
                0, 4096, size=(n, self.num_mods, self.mod_len), dtype=np.uint16
            )
        else:
            self.pc = None
            self.mod = None
            self.memory = None

    def step(
        self,
        i_down_bottom: np.ndarray,
        active_mask: np.ndarray | None = None,
        top_i_up: np.ndarray | None = None,
        mutation_rate: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Führt einen synchronen Double-Buffering-Schritt über alle Ebenen aus."""
        n = self.topology.num_cells
        o_prev = self.o
        cond_prev = self.cond
        pc_prev = self.pc
        mod_prev = self.mod

        new_o = np.empty_like(o_prev)
        new_cond = np.empty_like(cond_prev)
        new_pc = pc_prev
        new_mod = mod_prev

        cell_idx = np.arange(n, dtype=np.intp)

        for m in range(self.num_layers):
            i_down = i_down_bottom if m == 0 else o_prev[m - 1]
            is_top = m == self.num_layers - 1

            if not is_top:
                i_up = o_prev[m + 1]
            elif self.autonomous_top:
                assert self.memory is not None
                assert mod_prev is not None and pc_prev is not None
                i_up = self.memory[cell_idx, mod_prev, pc_prev]
            elif top_i_up is not None:
                i_up = top_i_up
            else:
                i_up = np.zeros(n, dtype=np.uint16)

            use_pc = is_top and self.autonomous_top
            layer_o, layer_cond, layer_pc, layer_mod = step_layer(
                o=o_prev[m],
                cond=cond_prev[m],
                i_down=i_down,
                i_up=i_up,
                topology=self.topology,
                active_mask=active_mask,
                pc=pc_prev if use_pc else None,
                mod=mod_prev if use_pc else None,
                num_mods=self.num_mods,
                mod_len=self.mod_len,
            )
            new_o[m] = layer_o
            new_cond[m] = layer_cond
            if use_pc:
                new_pc = layer_pc
                new_mod = layer_mod

        self.o = new_o
        self.cond = new_cond
        if self.autonomous_top:
            self.pc = new_pc
            self.mod = new_mod

        # Persistente Bit-Flip-Mutation im Modulspeicher aktiver Zellen von L_{K-1}
        if self.autonomous_top and mutation_rate > 0.0:
            assert self.memory is not None
            candidates = (
                cell_idx if active_mask is None else np.flatnonzero(active_mask)
            )
            if candidates.size > 0:
                active_rng = self.rng if rng is None else rng
                mutate_flags = active_rng.random(candidates.size) < mutation_rate
                mut_cells = candidates[mutate_flags]
                if mut_cells.size > 0:
                    rand_mod = active_rng.integers(0, self.num_mods, size=mut_cells.size)
                    rand_pos = active_rng.integers(0, self.mod_len, size=mut_cells.size)
                    rand_bit = active_rng.integers(
                        0, 12, size=mut_cells.size, dtype=np.uint16
                    )
                    self.memory[mut_cells, rand_mod, rand_pos] ^= (
                        np.uint16(1) << rand_bit
                    )

        return self.o[0]
