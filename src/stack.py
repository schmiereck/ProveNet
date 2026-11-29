"""Vertikale Kopplung gestapelter Ebenen L0..L_{K-1} mit optionalem PC/MOD-Modus."""

import numpy as np

from src.isa import Op, Src, encode_instruction, step_layer
from src.topology import Topology


def build_harvester_genome(num_mods: int = 4, mod_len: int = 16) -> np.ndarray:
    """Erzeugt ein reines Zero-Immediate-Minimalgenom zum Energie-Pumpen (PULL N0).

    Modul 0 treibt ``L0.o`` in 16 Takten unabhängig vom Vorzustand auf ``0xFFF0``
    (Bit 3 = 0 PULL, Bits 4..7 = 15 max. Stärke, Bits 0..2 = 0 -> N0) und
    springt via ``MOD(~0x0004)`` in Modul ``65531 % num_mods != 0``, das ``L1.o``
    auf ``0x0000`` (``NOP``) hält, sodass ``L0.o = 0xFFF0`` dauerhaft stabil bleibt.
    """
    if num_mods < 2 or mod_len < 16:
        raise ValueError(
            f"Harvester genome requires num_mods >= 2 and mod_len >= 16, got {num_mods}, {mod_len}"
        )
    if 65531 % num_mods == 0:
        raise ValueError(
            f"num_mods={num_mods} divides 65531; cannot tail-call out of module 0"
        )

    genome = np.full(
        (num_mods, mod_len), encode_instruction(Op.NOP), dtype=np.uint16
    )

    # Modul 0: Bootstrap 0x0001 -> 0x0010 -> 0xFFDE -> 0x0021 -> 0x0084 (ADD(~o, o))
    # -> L0.o wird 0xFFFF -> 4x ADD(o, o) (0x0004) liefert L0.o = 0xFFF0 + MOD(~4)
    mod0_prog = (
        encode_instruction(Op.SET_ONE),                      # 00: L1.o = 0x0001
        encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),      # 01: L1.o = 0x0002
        encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),      # 02: L1.o = 0x0004
        encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),      # 03: L1.o = 0x0008
        encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),      # 04: L1.o = 0x0010
        encode_instruction(Op.ADD, Src.O, 1, Src.O, 1),      # 05: L1.o = 0xFFDE
        encode_instruction(Op.OR, Src.O, 1, Src.O, 1),       # 06: L1.o = 0x0021
        encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),      # 07: L1.o = 0x0042
        encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),      # 08: L1.o = 0x0084 = ADD(~o, o)
        encode_instruction(Op.SET_ONE),                      # 09: L1.o = 0x0001 (L0.o -> 0xFFFF)
        encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),      # 10: L1.o = 0x0002
        encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),      # 11: L1.o = 0x0004 = ADD(o, o)
        encode_instruction(Op.COND_NZ, Src.O, 0),            # 12: cond = True (L0.o -> 0xFFFE)
        encode_instruction(Op.NOP),                          # 13: (L0.o -> 0xFFFC)
        encode_instruction(Op.MOD, Src.O, 1),                # 14: MOD(65531) (L0.o -> 0xFFF8)
    )
    genome[0, : len(mod0_prog)] = mod0_prog

    # Ziel-Module 1..num_mods-1: L1.o sofort auf 0 (NOP) setzen und halten
    hold_instr = encode_instruction(Op.AND, Src.O, 0, Src.O, 1)
    genome[1:, 0] = hold_instr
    return genome


class LayerStack:
    """Stapel aus K homogenen Zell-Ebenen über einer gemeinsamen Topologie.

    - Aufwärts (Feedback): ``i_down`` von L_m erhält ``o`` von L_{m-1}
      (für L_0: übergebenes ``i_down_bottom``).
    - Abwärts (Steuerung): ``i_up`` von L_m erhält ``o`` von L_{m+1}.
    - Oberste Ebene L_{K-1}: arbeitet im autonomen PC/MOD-Modus auf
      ``memory[num_cells, num_mods, mod_len]`` (schreibgeschützt bzgl. ISA,
      veränderbar nur über Mutationen und horizontale Übernahmen).
    """

    def __init__(
        self,
        topology: Topology,
        num_layers: int = 2,
        autonomous_top: bool = True,
        num_mods: int = 4,
        mod_len: int = 16,
        init_mode: str = "random",
        seed_positions: tuple[int, ...] | list[int] | None = None,
        shared_genome: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if num_mods < 1 or mod_len < 1:
            raise ValueError(
                f"num_mods and mod_len must be >= 1, got {num_mods}, {mod_len}"
            )
        if init_mode not in ("random", "seeded", "zero", "homogeneous"):
            raise ValueError(
                f"init_mode must be 'random', 'seeded', 'zero', or 'homogeneous', got {init_mode!r}"
            )

        self.topology = topology
        self.num_layers = int(num_layers)
        self.autonomous_top = bool(autonomous_top)
        self.num_mods = int(num_mods)
        self.mod_len = int(mod_len)
        self.init_mode = init_mode
        self.rng = np.random.default_rng() if rng is None else rng

        n = topology.num_cells
        if init_mode in ("zero", "homogeneous"):
            self.o = np.zeros((self.num_layers, n), dtype=np.uint16)
        else:
            self.o = self.rng.integers(
                0, 65536, size=(self.num_layers, n), dtype=np.uint16
            )
        self.cond = np.zeros((self.num_layers, n), dtype=np.bool_)

        if self.autonomous_top:
            self.pc: np.ndarray | None = np.zeros(n, dtype=np.uint16)
            self.mod: np.ndarray | None = np.zeros(n, dtype=np.uint16)
            if shared_genome is not None:
                g_arr = np.asarray(shared_genome, dtype=np.uint16) & np.uint16(0x0FFF)
                if g_arr.shape != (self.num_mods, self.mod_len):
                    raise ValueError(
                        f"shared_genome shape must be ({self.num_mods}, {self.mod_len}), got {g_arr.shape}"
                    )
                self.memory: np.ndarray | None = np.broadcast_to(
                    g_arr[None, :, :], (n, self.num_mods, self.mod_len)
                ).copy()
            elif init_mode == "homogeneous":
                one_genome = self.rng.integers(
                    0, 4096, size=(1, self.num_mods, self.mod_len), dtype=np.uint16
                )
                self.memory = np.broadcast_to(
                    one_genome, (n, self.num_mods, self.mod_len)
                ).copy()
            else:
                self.memory = self.rng.integers(
                    0, 4096, size=(n, self.num_mods, self.mod_len), dtype=np.uint16
                )
        else:
            self.pc = None
            self.mod = None
            self.memory = None

        if init_mode == "seeded":
            if seed_positions is None:
                positions = (0,) if n < 8 else (0, n // 2)
            else:
                positions = tuple(int(p) for p in seed_positions)
            for p in positions:
                if not (0 <= p < n):
                    raise ValueError(f"seed position {p} out of range [0, {n})")
            self.seed_positions: tuple[int, ...] = positions
            if self.autonomous_top and self.memory is not None:
                harvester = build_harvester_genome(self.num_mods, self.mod_len)
                assert self.pc is not None and self.mod is not None
                for p in positions:
                    self.memory[p] = harvester
                    self.o[-1, p] = np.uint16(0)
                    self.pc[p] = np.uint16(0)
                    self.mod[p] = np.uint16(0)
                    self.cond[:, p] = False
        else:
            self.seed_positions = ()

    def apply_horizontal_takeovers(
        self,
        target_cells: np.ndarray,
        parent_cells: np.ndarray,
        copy_mutation_rate: float = 0.1,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Kopiert Genome von parent_cells nach target_cells und setzt Zustand zurück."""
        if not self.autonomous_top or self.memory is None:
            return 0
        targets = np.asarray(target_cells, dtype=np.intp)
        parents = np.asarray(parent_cells, dtype=np.intp)
        if targets.size == 0:
            return 0

        copied = self.memory[parents].copy()
        if copy_mutation_rate > 0.0:
            active_rng = self.rng if rng is None else rng
            mut_mask = active_rng.random(targets.size) < copy_mutation_rate
            mut_idx = np.flatnonzero(mut_mask)
            if mut_idx.size > 0:
                rand_mod = active_rng.integers(0, self.num_mods, size=mut_idx.size)
                rand_pos = active_rng.integers(0, self.mod_len, size=mut_idx.size)
                rand_bit = active_rng.integers(
                    0, 12, size=mut_idx.size, dtype=np.uint16
                )
                copied[mut_idx, rand_mod, rand_pos] ^= np.uint16(1) << rand_bit

        self.memory[targets] = copied
        assert self.pc is not None and self.mod is not None
        self.pc[targets] = np.uint16(0)
        self.mod[targets] = np.uint16(0)
        self.cond[:, targets] = False
        self.o[-1, targets] = np.uint16(0)
        return int(targets.size)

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
