"""Symbolischer Bitvektor-Compiler (16-Bit AIG) & Exakter Formaler Beweiser für ProveNet."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np

from src.isa import Op, Src
from src.topology import Topology

CONST_FALSE = 0
CONST_TRUE = 1
BV16 = tuple[int, ...]


class AIGManager:
    """Strukturell gehashter And-Inverter-Graph (AIG) mit 2-Ebenen-Vereinfachung."""

    def __init__(self) -> None:
        # nodes[0] = Konstante 0; Eingabevariablen haben None; Gates haben (a, b) mit a <= b.
        self.nodes: list[tuple[int, int] | None] = [None]
        self.var_names: dict[int, str] = {}
        self.unique: dict[tuple[int, int], int] = {}

    @staticmethod
    def neg(lit: int) -> int:
        return lit ^ 1

    @staticmethod
    def is_const(lit: int) -> bool:
        return lit <= 1

    def new_var(self, name: str) -> int:
        nid = len(self.nodes)
        self.nodes.append(None)
        self.var_names[nid] = name
        return nid << 1

    def new_bv16(self, prefix: str) -> BV16:
        return tuple(self.new_var(f"{prefix}[{i}]") for i in range(16))

    @staticmethod
    def bv_const(val: int, width: int = 16) -> tuple[int, ...]:
        v = int(val)
        return tuple(CONST_TRUE if ((v >> i) & 1) else CONST_FALSE for i in range(width))

    def and_(self, a: int, b: int) -> int:
        if a == CONST_FALSE or b == CONST_FALSE:
            return CONST_FALSE
        if a == CONST_TRUE:
            return b
        if b == CONST_TRUE:
            return a
        if a == b:
            return a
        if a == (b ^ 1):
            return CONST_FALSE
        if a > b:
            a, b = b, a

        existing = self.unique.get((a, b))
        if existing is not None:
            return existing

        # 2-Ebenen-AIG-Kürzung: Subsumtion & Widerspruch
        if (a & 1) == 0:
            ga = self.nodes[a >> 1]
            if ga is not None:
                if b == ga[0] or b == ga[1]:
                    return a
                if b == (ga[0] ^ 1) or b == (ga[1] ^ 1):
                    return CONST_FALSE
        else:
            ga = self.nodes[a >> 1]
            if ga is not None and (b == (ga[0] ^ 1) or b == (ga[1] ^ 1)):
                return b

        if (b & 1) == 0:
            gb = self.nodes[b >> 1]
            if gb is not None:
                if a == gb[0] or a == gb[1]:
                    return b
                if a == (gb[0] ^ 1) or a == (gb[1] ^ 1):
                    return CONST_FALSE
        else:
            gb = self.nodes[b >> 1]
            if gb is not None and (a == (gb[0] ^ 1) or a == (gb[1] ^ 1)):
                return a

        nid = len(self.nodes)
        self.nodes.append((a, b))
        lit = nid << 1
        self.unique[(a, b)] = lit
        return lit

    def or_(self, a: int, b: int) -> int:
        return self.and_(a ^ 1, b ^ 1) ^ 1

    def xor_(self, a: int, b: int) -> int:
        if a == CONST_FALSE:
            return b
        if a == CONST_TRUE:
            return b ^ 1
        if b == CONST_FALSE:
            return a
        if b == CONST_TRUE:
            return a ^ 1
        if a == b:
            return CONST_FALSE
        if a == (b ^ 1):
            return CONST_TRUE
        both = self.and_(a, b)
        neither = self.and_(a ^ 1, b ^ 1)
        return self.and_(both ^ 1, neither ^ 1)

    def mux(self, cond: int, t_lit: int, f_lit: int) -> int:
        if cond == CONST_TRUE:
            return t_lit
        if cond == CONST_FALSE:
            return f_lit
        if t_lit == f_lit:
            return t_lit
        if t_lit == CONST_TRUE and f_lit == CONST_FALSE:
            return cond
        if t_lit == CONST_FALSE and f_lit == CONST_TRUE:
            return cond ^ 1
        if t_lit == CONST_TRUE:
            return self.or_(cond, f_lit)
        if t_lit == CONST_FALSE:
            return self.and_(cond ^ 1, f_lit)
        if f_lit == CONST_TRUE:
            return self.or_(cond ^ 1, t_lit)
        if f_lit == CONST_FALSE:
            return self.and_(cond, t_lit)
        return self.or_(self.and_(cond, t_lit), self.and_(cond ^ 1, f_lit))

    # --- Bitvektor-Operationen (16-Bit exakt gemäss src/isa.py) ---

    def bv_not(self, a: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(x ^ 1 for x in a)

    def bv_and(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(self.and_(x, y) for x, y in zip(a, b))

    def bv_or(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(self.or_(x, y) for x, y in zip(a, b))

    def bv_xor(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(self.xor_(x, y) for x, y in zip(a, b))

    def bv_mux(
        self, cond: int, t_bv: tuple[int, ...], f_bv: tuple[int, ...]
    ) -> tuple[int, ...]:
        if cond == CONST_TRUE:
            return t_bv
        if cond == CONST_FALSE:
            return f_bv
        return tuple(self.mux(cond, x, y) for x, y in zip(t_bv, f_bv))

    def bv_add(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        carry = CONST_FALSE
        out: list[int] = []
        for i in range(len(a)):
            ai, bi = a[i], b[i]
            axb = self.xor_(ai, bi)
            out.append(self.xor_(axb, carry))
            if i + 1 < len(a):
                carry = self.or_(self.and_(ai, bi), self.and_(axb, carry))
        return tuple(out)

    def bv_shl(self, a: BV16, b: BV16) -> BV16:
        cur = list(a)
        for stage in range(4):
            dist = 1 << stage
            sbit = b[stage]
            if sbit == CONST_FALSE:
                continue
            nxt = [CONST_FALSE if i < dist else cur[i - dist] for i in range(16)]
            cur = [self.mux(sbit, nxt[i], cur[i]) for i in range(16)]
        return tuple(cur)

    def bv_shr(self, a: BV16, b: BV16) -> BV16:
        cur = list(a)
        for stage in range(4):
            dist = 1 << stage
            sbit = b[stage]
            if sbit == CONST_FALSE:
                continue
            nxt = [CONST_FALSE if i + dist >= 16 else cur[i + dist] for i in range(16)]
            cur = [self.mux(sbit, nxt[i], cur[i]) for i in range(16)]
        return tuple(cur)

    def bv_rol(self, a: BV16, b: BV16) -> BV16:
        cur = list(a)
        for stage in range(4):
            dist = 1 << stage
            sbit = b[stage]
            if sbit == CONST_FALSE:
                continue
            nxt = [cur[(i - dist) & 0x0F] for i in range(16)]
            cur = [self.mux(sbit, nxt[i], cur[i]) for i in range(16)]
        return tuple(cur)

    def bv_ror(self, a: BV16, b: BV16) -> BV16:
        cur = list(a)
        for stage in range(4):
            dist = 1 << stage
            sbit = b[stage]
            if sbit == CONST_FALSE:
                continue
            nxt = [cur[(i + dist) & 0x0F] for i in range(16)]
            cur = [self.mux(sbit, nxt[i], cur[i]) for i in range(16)]
        return tuple(cur)

    def bv_eq(self, a: tuple[int, ...], b: tuple[int, ...]) -> int:
        res = CONST_TRUE
        for x, y in zip(a, b):
            eq_bit = self.xor_(x, y) ^ 1
            res = self.and_(res, eq_bit)
            if res == CONST_FALSE:
                return CONST_FALSE
        return res

    def bv_eq_const(self, a: tuple[int, ...], val: int) -> int:
        return self.bv_eq(a, self.bv_const(val, len(a)))

    def bv_nz(self, a: tuple[int, ...]) -> int:
        res = CONST_FALSE
        for x in a:
            res = self.or_(res, x)
            if res == CONST_TRUE:
                return CONST_TRUE
        return res

    def bv_ult(self, a: tuple[int, ...], b: tuple[int, ...]) -> int:
        borrow = CONST_FALSE
        for x, y in zip(a, b):
            nx = x ^ 1
            borrow = self.or_(self.and_(nx, y), self.and_(self.or_(nx, y), borrow))
        return borrow

    def bv_sext(self, a: tuple[int, ...], width: int) -> tuple[int, ...]:
        if len(a) >= width:
            return a[:width]
        sign = a[-1]
        return a + (sign,) * (width - len(a))

    def bv_zext(self, a: tuple[int, ...], width: int) -> tuple[int, ...]:
        if len(a) >= width:
            return a[:width]
        return a + (CONST_FALSE,) * (width - len(a))

    def bv_slt(self, a: tuple[int, ...], b: tuple[int, ...]) -> int:
        # Vorzeichenbehaftet a < b <=> (a ^ MSB_MASK) <u (b ^ MSB_MASK)
        a_flip = a[:-1] + (a[-1] ^ 1,)
        b_flip = b[:-1] + (b[-1] ^ 1,)
        return self.bv_ult(a_flip, b_flip)

    def bv_add_many(self, bvs: Sequence[tuple[int, ...]], width: int, signed: bool) -> tuple[int, ...]:
        ext = [self.bv_sext(bv, width) if signed else self.bv_zext(bv, width) for bv in bvs]
        if not ext:
            return self.bv_const(0, width)
        acc = ext[0]
        for bv in ext[1:]:
            acc = self.bv_add(acc, bv)
        return acc

    def bv_sums_slt(
        self,
        lhs_terms: Sequence[tuple[int, ...]],
        rhs_terms: Sequence[tuple[int, ...]],
        width: int,
        signed: bool = True,
    ) -> int:
        """Exakter Summenvergleich sum(lhs) < sum(rhs) nach Multiset-Kürzung gleicher Summanden."""
        lhs_counts = Counter(lhs_terms)
        rhs_counts = Counter(rhs_terms)
        common = lhs_counts & rhs_counts
        lhs_rem = list((lhs_counts - common).elements())
        rhs_rem = list((rhs_counts - common).elements())
        lhs_sum = self.bv_add_many(lhs_rem, width=width, signed=signed)
        rhs_sum = self.bv_add_many(rhs_rem, width=width, signed=signed)
        return self.bv_slt(lhs_sum, rhs_sum) if signed else self.bv_ult(lhs_sum, rhs_sum)

    def cone_of_influence(
        self, root_lit: int
    ) -> tuple[list[int], list[tuple[int, int, int]]]:
        """Liefert topologisch sortierte Primärvariablen-NodeIDs und (nid, a, b)-Gates."""
        if self.is_const(root_lit):
            return [], []
        visited: set[int] = set()
        topo_gates: list[tuple[int, int, int]] = []
        cone_vars: list[int] = []

        # Iterative Post-Order-Traversierung
        stack: list[tuple[int, bool]] = [(root_lit >> 1, False)]
        while stack:
            nid, expanded = stack.pop()
            if nid == 0 or nid in visited:
                continue
            node = self.nodes[nid]
            if node is None:
                visited.add(nid)
                cone_vars.append(nid)
            elif not expanded:
                stack.append((nid, True))
                a_nid, b_nid = node[0] >> 1, node[1] >> 1
                if b_nid not in visited and b_nid != 0:
                    stack.append((b_nid, False))
                if a_nid not in visited and a_nid != 0:
                    stack.append((a_nid, False))
            else:
                visited.add(nid)
                topo_gates.append((nid, node[0], node[1]))
        cone_vars.sort()
        return cone_vars, topo_gates


@dataclass
class SymbolicTrace:
    """Symbolischer Zustand über alle Schichten nach `ticks` Takten."""

    o_layers: list[list[BV16]]
    cond_layers: list[list[int]]
    pc_states: list[dict[tuple[int, int], int]]


def _apply_symbolic_instruction(
    mgr: AIGManager,
    instr_word: int,
    o_cur: BV16,
    cond_cur: int,
    down_bv: BV16,
    neighbor_bvs: Sequence[BV16],
    isa_bits: int = 12,
) -> tuple[BV16, int, BV16]:
    """Wendet eine konkrete 12- oder 14-Bit-Instruktion symbolisch an und gibt (o', cond', a_bv) zurück."""
    if isa_bits == 12:
        w = int(instr_word) & 0x0FFF
        op = Op(w & 0x0F)
        src_a = (w >> 4) & 0x07
        neg_a = bool((w >> 7) & 0x01)
        src_b = (w >> 8) & 0x07
        neg_b = bool((w >> 11) & 0x01)
        chans = (o_cur, down_bv, *neighbor_bvs)
    elif isa_bits == 14:
        w = int(instr_word) & 0x3FFF
        op = Op(w & 0x0F)
        src_a = (w >> 4) & 0x0F
        neg_a = bool((w >> 8) & 0x01)
        src_b = (w >> 9) & 0x0F
        neg_b = bool((w >> 13) & 0x01)
        chans = (o_cur, down_bv, *neighbor_bvs, o_cur, down_bv)
    else:
        raise ValueError(f"isa_bits must be 12 or 14, got {isa_bits}")

    a_bv = chans[src_a]
    b_bv = chans[src_b]
    if neg_a:
        a_bv = mgr.bv_not(a_bv)
    if neg_b:
        b_bv = mgr.bv_not(b_bv)

    if op == Op.NOP:
        return o_cur, cond_cur, a_bv
    if op == Op.AND:
        return mgr.bv_and(a_bv, b_bv), cond_cur, a_bv
    if op == Op.OR:
        return mgr.bv_or(a_bv, b_bv), cond_cur, a_bv
    if op == Op.XOR:
        return mgr.bv_xor(a_bv, b_bv), cond_cur, a_bv
    if op == Op.ADD:
        return mgr.bv_add(a_bv, b_bv), cond_cur, a_bv
    if op == Op.SHL:
        return mgr.bv_shl(a_bv, b_bv), cond_cur, a_bv
    if op == Op.SHR:
        return mgr.bv_shr(a_bv, b_bv), cond_cur, a_bv
    if op == Op.ROL:
        return mgr.bv_rol(a_bv, b_bv), cond_cur, a_bv
    if op == Op.ROR:
        return mgr.bv_ror(a_bv, b_bv), cond_cur, a_bv
    if op == Op.SET_ONE:
        return mgr.bv_const(1), cond_cur, a_bv
    if op == Op.SELECT:
        return mgr.bv_mux(cond_cur, a_bv, b_bv), cond_cur, a_bv
    if op == Op.COND_NZ:
        return o_cur, mgr.bv_nz(a_bv), a_bv
    if op == Op.COND_EQ:
        return o_cur, mgr.bv_eq(a_bv, b_bv), a_bv
    if op == Op.COND_LT:
        return o_cur, mgr.bv_ult(a_bv, b_bv), a_bv
    # JUMP / MOD verändern o und cond nicht
    return o_cur, cond_cur, a_bv


def _bv_to_const(bv: BV16) -> int | None:
    val = 0
    for i, lit in enumerate(bv):
        if lit == CONST_TRUE:
            val |= 1 << i
        elif lit != CONST_FALSE:
            return None
    return val


def unroll_stack_symbolic(
    mgr: AIGManager,
    topology: Topology,
    genome: np.ndarray,
    num_layers: int,
    ticks: int,
    i_down_per_tick: Sequence[Sequence[BV16]],
    o_init_mode: str = "zero",
    o_init_concrete: np.ndarray | None = None,
    coupling_mode: str = "opcode",
    isa_bits: int = 12,
) -> SymbolicTrace:
    """Rollt einen LayerStack symbolisch über `ticks` Takte exakt aus."""
    if isa_bits not in (12, 14):
        raise ValueError(f"isa_bits must be 12 or 14, got {isa_bits}")
    if coupling_mode not in ("opcode", "modulative"):
        raise ValueError(f"coupling_mode must be 'opcode' or 'modulative', got {coupling_mode!r}")
    n = topology.num_cells
    mask = np.uint16(0x0FFF if isa_bits == 12 else 0x3FFF)
    g = np.asarray(genome, dtype=np.uint16) & mask
    if coupling_mode == "opcode":
        if g.ndim == 2:
            mem = np.broadcast_to(g[None, :, :], (n, g.shape[0], g.shape[1])).copy()
        elif g.ndim == 3:
            mem = g.copy()
        else:
            raise ValueError(f"Expected 2D or 3D genome, got {g.shape}")
        layer_mems = [mem] * (max(0, num_layers - 1)) + [mem]
        num_mods, mod_len = mem.shape[1], mem.shape[2]
    else:
        if g.ndim == 3:
            if g.shape[0] != num_layers:
                raise ValueError(f"Expected {num_layers} layer ROMs, got {g.shape}")
            layer_mems = [
                np.broadcast_to(g[m][None, :, :], (n, g.shape[1], g.shape[2])).copy()
                for m in range(num_layers)
            ]
        elif g.ndim == 4:
            if g.shape[0] != num_layers or g.shape[1] != n:
                raise ValueError(f"Expected ({num_layers}, {n}, M, L), got {g.shape}")
            layer_mems = [g[m].copy() for m in range(num_layers)]
        else:
            raise ValueError(f"Expected 3D or 4D genome for modulative mode, got {g.shape}")
        num_mods, mod_len = layer_mems[0].shape[1], layer_mems[0].shape[2]

    if o_init_concrete is not None:
        o_cur: list[list[BV16]] = [
            [mgr.bv_const(int(o_init_concrete[m, c])) for c in range(n)]
            for m in range(num_layers)
        ]
    elif o_init_mode == "zero":
        z = mgr.bv_const(0)
        o_cur = [[z for _ in range(n)] for _ in range(num_layers)]
    elif o_init_mode == "symbolic":
        o_cur = [
            [mgr.new_bv16(f"o_init_L{m}_c{c}") for c in range(n)]
            for m in range(num_layers)
        ]
    else:
        raise ValueError(f"o_init_mode must be 'zero' or 'symbolic', got {o_init_mode!r}")

    cond_cur: list[list[int]] = [[CONST_FALSE for _ in range(n)] for _ in range(num_layers)]
    pc_states_layers: list[list[dict[tuple[int, int], int]]] = [
        [{(0, 0): CONST_TRUE} for _ in range(n)] for _ in range(num_layers)
    ]
    nb_table = topology.neighbor_table_6 if isa_bits == 12 else topology.neighbor_table_12
    n_nbr = 6 if isa_bits == 12 else 12

    for t in range(ticks):
        i_down_bottom = i_down_per_tick[t]
        o_nxt: list[list[BV16]] = []
        cond_nxt: list[list[int]] = []
        pc_nxt_layers: list[list[dict[tuple[int, int], int]]] = [
            [dict() for _ in range(n)] for _ in range(num_layers)
        ]

        for m in range(num_layers):
            is_top = m == num_layers - 1
            mem = layer_mems[m]
            layer_o: list[BV16] = []
            layer_c: list[int] = []
            pc_nxt = pc_nxt_layers[m]

            for c in range(n):
                down_bv = i_down_bottom[c] if m == 0 else o_cur[m - 1][c]
                nbs = [o_cur[m][int(nb_table[c, k])] for k in range(n_nbr)]
                o_c = o_cur[m][c]
                c_c = cond_cur[m][c]

                if not is_top and coupling_mode == "opcode":
                    # Gesteuert durch L_{m+1}.o: hier muss i_up symbolisch (mux über Bits/konstant) wirken
                    up_bv = o_cur[m + 1][c]
                    up_const = _bv_to_const(up_bv)
                    if up_const is not None:
                        out_o, out_c, _ = _apply_symbolic_instruction(
                            mgr, up_const, o_c, c_c, down_bv, nbs, isa_bits=isa_bits
                        )
                    else:
                        # Generischer symbolischer Befehlswort-Decoder für dynamische L1->L0-Kompilierung
                        out_o, out_c = _apply_symbolic_opcode_word(
                            mgr, up_bv, o_c, c_c, down_bv, nbs, isa_bits=isa_bits
                        )
                    layer_o.append(out_o)
                    layer_c.append(out_c)
                else:
                    if is_top:
                        smap = pc_states_layers[m][c]
                    else:
                        up_bv = o_cur[m + 1][c]
                        up_const = _bv_to_const(up_bv)
                        if up_const is not None:
                            mod_hits = {up_const % num_mods: CONST_TRUE}
                        else:
                            if (num_mods & (num_mods - 1)) != 0:
                                raise NotImplementedError(
                                    "Symbolic modulative coupling requires power-of-2 num_mods"
                                )
                            kbits = num_mods.bit_length() - 1
                            mod_hits = {
                                cm: (
                                    mgr.bv_eq(up_bv[:kbits], mgr.bv_const(cm, kbits))
                                    if kbits > 0
                                    else CONST_TRUE
                                )
                                for cm in range(num_mods)
                            }
                        smap = {}
                        for (_old_m, pc_i), pc_act in pc_states_layers[m][c].items():
                            for cm, m_hit in mod_hits.items():
                                comb = mgr.and_(pc_act, m_hit)
                                if comb != CONST_FALSE:
                                    key_cm = (cm, pc_i)
                                    smap[key_cm] = mgr.or_(smap.get(key_cm, CONST_FALSE), comb)

                    if len(smap) == 1:
                        (mod_i, pc_i), act = next(iter(smap.items()))
                        assert act == CONST_TRUE
                        word = int(mem[c, mod_i, pc_i])
                        out_o, out_c, a_bv = _apply_symbolic_instruction(
                            mgr, word, o_c, c_c, down_bv, nbs, isa_bits=isa_bits
                        )
                        layer_o.append(out_o)
                        layer_c.append(out_c)

                        op = Op(word & 0x0F)
                        def_pc = (pc_i + 1) % mod_len
                        def_mod = mod_i if is_top else 0
                        if op == Op.JUMP and c_c != CONST_FALSE:
                            a_const = _bv_to_const(a_bv)
                            if c_c == CONST_TRUE and a_const is not None:
                                off = np.int16(np.uint16(a_const)).item()
                                pc_nxt[c][(def_mod, (pc_i + off) % mod_len)] = CONST_TRUE
                            elif a_const is not None:
                                off = np.int16(np.uint16(a_const)).item()
                                t_key = (def_mod, (pc_i + off) % mod_len)
                                f_key = (def_mod, def_pc)
                                if t_key == f_key:
                                    pc_nxt[c][t_key] = CONST_TRUE
                                else:
                                    pc_nxt[c][t_key] = c_c
                                    pc_nxt[c][f_key] = c_c ^ 1
                            else:
                                pc_nxt[c][(def_mod, def_pc)] = c_c ^ 1
                                for cand_p in range(mod_len):
                                    hit = _symbolic_jump_hit(mgr, a_bv, pc_i, mod_len, cand_p)
                                    act_hit = mgr.and_(c_c, hit)
                                    if act_hit != CONST_FALSE:
                                        key = (def_mod, cand_p)
                                        pc_nxt[c][key] = mgr.or_(
                                            pc_nxt[c].get(key, CONST_FALSE), act_hit
                                        )
                        elif op == Op.MOD and c_c != CONST_FALSE:
                            a_const = _bv_to_const(a_bv)
                            if c_c == CONST_TRUE and a_const is not None:
                                tk_m = (a_const % num_mods) if is_top else 0
                                pc_nxt[c][(tk_m, 0)] = CONST_TRUE
                            elif a_const is not None:
                                tk_m = (a_const % num_mods) if is_top else 0
                                t_key = (tk_m, 0)
                                f_key = (def_mod, def_pc)
                                if t_key == f_key:
                                    pc_nxt[c][t_key] = CONST_TRUE
                                else:
                                    pc_nxt[c][t_key] = c_c
                                    pc_nxt[c][f_key] = c_c ^ 1
                            else:
                                pc_nxt[c][(def_mod, def_pc)] = c_c ^ 1
                                for cand_m in range(num_mods):
                                    if num_mods & (num_mods - 1) == 0:
                                        kbits = num_mods.bit_length() - 1
                                        hit = mgr.bv_eq(a_bv[:kbits], mgr.bv_const(cand_m, kbits))
                                    else:
                                        raise NotImplementedError("Symbolic MOD requires power-of-2 num_mods")
                                    act_hit = mgr.and_(c_c, hit)
                                    if act_hit != CONST_FALSE:
                                        key = (cand_m if is_top else 0, 0)
                                        pc_nxt[c][key] = mgr.or_(
                                            pc_nxt[c].get(key, CONST_FALSE), act_hit
                                        )
                        else:
                            pc_nxt[c][(def_mod, def_pc)] = CONST_TRUE
                    else:
                        word_acts: dict[int, int] = {}
                        for (mod_i, pc_i), act in smap.items():
                            w = int(mem[c, mod_i, pc_i])
                            word_acts[w] = mgr.or_(word_acts.get(w, CONST_FALSE), act)

                        acc_o: BV16 | None = None
                        acc_c = CONST_FALSE
                        first = True
                        for w, w_act in word_acts.items():
                            oo, cc, _ = _apply_symbolic_instruction(
                                mgr, w, o_c, c_c, down_bv, nbs, isa_bits=isa_bits
                            )
                            if first:
                                acc_o = oo
                                acc_c = cc
                                first = False
                            else:
                                assert acc_o is not None
                                acc_o = mgr.bv_mux(w_act, oo, acc_o)
                                acc_c = mgr.mux(w_act, cc, acc_c)
                        assert acc_o is not None
                        layer_o.append(acc_o)
                        layer_c.append(acc_c)

                        for (mod_i, pc_i), act in smap.items():
                            w = int(mem[c, mod_i, pc_i])
                            op = Op(w & 0x0F)
                            def_pc = (pc_i + 1) % mod_len
                            def_mod = mod_i if is_top else 0
                            if op in (Op.JUMP, Op.MOD) and c_c != CONST_FALSE:
                                _, _, a_bv = _apply_symbolic_instruction(
                                    mgr, w, o_c, c_c, down_bv, nbs, isa_bits=isa_bits
                                )
                                a_const = _bv_to_const(a_bv)
                                not_cond = mgr.and_(act, c_c ^ 1)
                                if not_cond != CONST_FALSE:
                                    fk = (def_mod, def_pc)
                                    pc_nxt[c][fk] = mgr.or_(
                                        pc_nxt[c].get(fk, CONST_FALSE), not_cond
                                    )
                                yes_cond = mgr.and_(act, c_c)
                                if yes_cond != CONST_FALSE:
                                    if a_const is not None:
                                        if op == Op.JUMP:
                                            off = np.int16(np.uint16(a_const)).item()
                                            tk = (def_mod, (pc_i + off) % mod_len)
                                        else:
                                            tk = ((a_const % num_mods) if is_top else 0, 0)
                                        pc_nxt[c][tk] = mgr.or_(
                                            pc_nxt[c].get(tk, CONST_FALSE), yes_cond
                                        )
                                    elif op == Op.JUMP:
                                        for cand_p in range(mod_len):
                                            hit = _symbolic_jump_hit(mgr, a_bv, pc_i, mod_len, cand_p)
                                            ah = mgr.and_(yes_cond, hit)
                                            if ah != CONST_FALSE:
                                                tk = (def_mod, cand_p)
                                                pc_nxt[c][tk] = mgr.or_(
                                                    pc_nxt[c].get(tk, CONST_FALSE), ah
                                                )
                                    else:
                                        kbits = num_mods.bit_length() - 1
                                        assert (num_mods & (num_mods - 1)) == 0
                                        for cand_m in range(num_mods):
                                            hit = mgr.bv_eq(a_bv[:kbits], mgr.bv_const(cand_m, kbits))
                                            ah = mgr.and_(yes_cond, hit)
                                            if ah != CONST_FALSE:
                                                tk = (cand_m if is_top else 0, 0)
                                                pc_nxt[c][tk] = mgr.or_(
                                                    pc_nxt[c].get(tk, CONST_FALSE), ah
                                                )
                            else:
                                fk = (def_mod, def_pc)
                                pc_nxt[c][fk] = mgr.or_(
                                    pc_nxt[c].get(fk, CONST_FALSE), act
                                )

            o_nxt.append(layer_o)
            cond_nxt.append(layer_c)

        o_cur = o_nxt
        cond_cur = cond_nxt
        pc_states_layers = pc_nxt_layers

    return SymbolicTrace(o_layers=o_cur, cond_layers=cond_cur, pc_states=pc_states_layers[-1])


def _symbolic_jump_hit(
    mgr: AIGManager, a_bv: BV16, pc_i: int, mod_len: int, cand_p: int
) -> int:
    if mod_len & (mod_len - 1) == 0:
        kbits = mod_len.bit_length() - 1
        target_diff = (cand_p - pc_i) % mod_len
        return mgr.bv_eq(a_bv[:kbits], mgr.bv_const(target_diff, kbits))
    raise NotImplementedError("Symbolic JUMP requires power-of-2 mod_len")


def _bv_mux_8(mgr: AIGManager, sel3: tuple[int, ...], items: Sequence[BV16]) -> BV16:
    s0, s1, s2 = sel3[0], sel3[1], sel3[2]
    l0 = [mgr.bv_mux(s0, items[2 * i + 1], items[2 * i]) for i in range(4)]
    l1 = [mgr.bv_mux(s1, l0[2 * i + 1], l0[2 * i]) for i in range(2)]
    return mgr.bv_mux(s2, l1[1], l1[0])


def _bv_mux_16(mgr: AIGManager, sel4: tuple[int, ...], items: Sequence[BV16]) -> BV16:
    lo = _bv_mux_8(mgr, sel4[:3], items[:8])
    hi = _bv_mux_8(mgr, sel4[:3], items[8:16])
    return mgr.bv_mux(sel4[3], hi, lo)


def _apply_symbolic_opcode_word(
    mgr: AIGManager,
    up_bv: BV16,
    o_cur: BV16,
    cond_cur: int,
    down_bv: BV16,
    neighbor_bvs: Sequence[BV16],
    isa_bits: int = 12,
) -> tuple[BV16, int]:
    """Vollständig symbolische ALU-Dekodierung eines 12-/14-Bit-Steuerworts L_{m+1}.o."""
    if isa_bits == 12:
        chans = (o_cur, down_bv, *neighbor_bvs)
        raw_a = _bv_mux_8(mgr, up_bv[4:7], chans)
        raw_b = _bv_mux_8(mgr, up_bv[8:11], chans)
        a_bv = mgr.bv_mux(up_bv[7], mgr.bv_not(raw_a), raw_a)
        b_bv = mgr.bv_mux(up_bv[11], mgr.bv_not(raw_b), raw_b)
    else:
        chans = (o_cur, down_bv, *neighbor_bvs, o_cur, down_bv)
        raw_a = _bv_mux_16(mgr, up_bv[4:8], chans)
        raw_b = _bv_mux_16(mgr, up_bv[9:13], chans)
        a_bv = mgr.bv_mux(up_bv[8], mgr.bv_not(raw_a), raw_a)
        b_bv = mgr.bv_mux(up_bv[13], mgr.bv_not(raw_b), raw_b)

    op4 = up_bv[0:4]
    op_eq = [mgr.bv_eq(op4, mgr.bv_const(k, 4)) for k in range(16)]

    # Nur ALU/Cond-Effekte berechnen, deren Opcode-Bedingung überhaupt erfüllbar (!= CONST_FALSE) ist
    res_o = o_cur
    if op_eq[Op.AND] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.AND], mgr.bv_and(a_bv, b_bv), res_o)
    if op_eq[Op.OR] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.OR], mgr.bv_or(a_bv, b_bv), res_o)
    if op_eq[Op.XOR] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.XOR], mgr.bv_xor(a_bv, b_bv), res_o)
    if op_eq[Op.ADD] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.ADD], mgr.bv_add(a_bv, b_bv), res_o)
    if op_eq[Op.SHL] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.SHL], mgr.bv_shl(a_bv, b_bv), res_o)
    if op_eq[Op.SHR] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.SHR], mgr.bv_shr(a_bv, b_bv), res_o)
    if op_eq[Op.ROL] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.ROL], mgr.bv_rol(a_bv, b_bv), res_o)
    if op_eq[Op.ROR] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.ROR], mgr.bv_ror(a_bv, b_bv), res_o)
    if op_eq[Op.SET_ONE] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.SET_ONE], mgr.bv_const(1), res_o)
    if op_eq[Op.SELECT] != CONST_FALSE:
        res_o = mgr.bv_mux(op_eq[Op.SELECT], mgr.bv_mux(cond_cur, a_bv, b_bv), res_o)

    res_c = cond_cur
    if op_eq[Op.COND_NZ] != CONST_FALSE:
        res_c = mgr.mux(op_eq[Op.COND_NZ], mgr.bv_nz(a_bv), res_c)
    if op_eq[Op.COND_EQ] != CONST_FALSE:
        res_c = mgr.mux(op_eq[Op.COND_EQ], mgr.bv_eq(a_bv, b_bv), res_c)
    if op_eq[Op.COND_LT] != CONST_FALSE:
        res_c = mgr.mux(op_eq[Op.COND_LT], mgr.bv_ult(a_bv, b_bv), res_c)

    return res_o, res_c


@dataclass(frozen=True)
class ProofResult:
    """Ergebnis einer exakten formalen Prüfung auf einem ProveNet-AIG."""

    status: str  # "PROVED" | "REFUTED" | "UNKNOWN"
    tier: str
    cone_vars: int
    cone_gates: int
    time_sec: float
    counterexample: dict[str, int] | None = None


def _verify_witness(
    mgr: AIGManager,
    root_lit: int,
    cone_vars: list[int],
    topo_gates: list[tuple[int, int, int]],
    var_bits: dict[int, int],
) -> bool:
    vals: dict[int, int] = {0: 0}
    for v in cone_vars:
        vals[v] = int(var_bits.get(v, 0))
    for nid, a, b in topo_gates:
        va = vals[a >> 1] ^ (a & 1)
        vb = vals[b >> 1] ^ (b & 1)
        vals[nid] = va & vb
    out = vals[root_lit >> 1] ^ (root_lit & 1)
    return out == 1


def _solve_dpll_tseitin(
    mgr: AIGManager,
    bad_lit: int,
    cone_vars: list[int],
    topo_gates: list[tuple[int, int, int]],
    max_conflicts: int = 50_000,
) -> tuple[str, dict[int, int] | None]:
    """Tier-3 Tseitin-CNF + 2-Watched-Literal DPLL über die Primärvariablen des Kegels."""
    # Kompaktindizierung aller im Kegel genutzten Nodes
    active_nids = sorted(set(cone_vars) | {nid for nid, _, _ in topo_gates} | {bad_lit >> 1})
    nid_to_idx = {nid: i + 1 for i, nid in enumerate(active_nids)}
    n_nodes = len(active_nids) + 1  # Index 0 = Konstante

    def _to_sat(lit: int) -> int:
        nid = lit >> 1
        if nid == 0:
            return lit & 1
        return (nid_to_idx[nid] << 1) | (lit & 1)

    target_sat = _to_sat(bad_lit)
    if target_sat <= 1:
        return ("SAT", {}) if target_sat == 1 else ("UNSAT", None)

    clauses: list[list[int]] = [[target_sat]]
    for nid, a, b in topo_gates:
        g = _to_sat(nid << 1)
        sa = _to_sat(a)
        sb = _to_sat(b)
        clauses.append([g ^ 1, sa])
        clauses.append([g ^ 1, sb])
        clauses.append([g, sa ^ 1, sb ^ 1])

    assign = np.full(n_nodes, -1, dtype=np.int8)
    assign[0] = 0
    watches: list[list[int]] = [[] for _ in range(2 * n_nodes)]
    unit_queue: list[int] = []

    def _lit_val(slit: int) -> int:
        av = int(assign[slit >> 1])
        if av < 0:
            return -1
        return av ^ (slit & 1)

    for ci, cl in enumerate(clauses):
        if len(cl) == 1:
            unit_queue.append(cl[0])
        else:
            watches[cl[0]].append(ci)
            watches[cl[1]].append(ci)

    # Sortiere Entscheidungsvariablen: MSB (groesster Bit-Index) zuerst fuer schnelle Carry-/Schranken-Propagation
    fanout = {v: 0 for v in cone_vars}
    for _, a, b in topo_gates:
        va, vb = a >> 1, b >> 1
        if va in fanout:
            fanout[va] += 1
        if vb in fanout:
            fanout[vb] += 1

    def _var_priority(v: int) -> tuple[int, int]:
        name = mgr.var_names.get(v, "")
        bit_idx = -1
        if name.endswith("]") and "[" in name:
            try:
                bit_idx = int(name[name.rfind("[") + 1 : -1])
            except ValueError:
                bit_idx = -1
        elif "_b" in name:
            try:
                bit_idx = int(name[name.rfind("_b") + 2 :])
            except ValueError:
                bit_idx = -1
        return (-bit_idx, -fanout[v])

    dec_vars = [nid_to_idx[v] for v in sorted(cone_vars, key=_var_priority)]
    dec_cone_map = {nid_to_idx[v]: v for v in cone_vars}

    trail: list[int] = []

    def _assign_true(slit: int) -> bool:
        var = slit >> 1
        want = 1 ^ (slit & 1)
        cur = int(assign[var])
        if cur != -1:
            return cur == want
        assign[var] = want
        trail.append(var)
        return True

    def _propagate() -> bool:
        q_idx = 0
        while q_idx < len(unit_queue):
            u = unit_queue[q_idx]
            q_idx += 1
            if not _assign_true(u):
                unit_queue.clear()
                return False
            false_lit = u ^ 1
            wlist = watches[false_lit]
            i = 0
            while i < len(wlist):
                ci = wlist[i]
                cl = clauses[ci]
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                other = cl[0]
                if _lit_val(other) == 1:
                    i += 1
                    continue
                found_rep = False
                for k in range(2, len(cl)):
                    if _lit_val(cl[k]) != 0:
                        cl[1], cl[k] = cl[k], cl[1]
                        watches[cl[1]].append(ci)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found_rep = True
                        break
                if found_rep:
                    continue
                ov = _lit_val(other)
                if ov == 0:
                    unit_queue.clear()
                    return False
                unit_queue.append(other)
                i += 1
        unit_queue.clear()
        return True

    if not _propagate():
        return "UNSAT", None

    # Iterativer DPLL-Backtracking-Stack: (trail_mark, dec_sat_lit, tried_alt)
    frames: list[tuple[int, int, bool]] = []
    conflicts = 0

    while True:
        next_var = 0
        for dv in dec_vars:
            if assign[dv] == -1:
                next_var = dv
                break
        if next_var == 0:
            witness = {
                orig_nid: int(assign[sat_idx])
                for sat_idx, orig_nid in dec_cone_map.items()
            }
            return "SAT", witness

        mark = len(trail)
        slit = next_var << 1  # zuerst 0/false oder 1/true egal -> teste 1 (positiv)
        frames.append((mark, slit, False))
        unit_queue.append(slit)
        if _propagate():
            continue

        # Konflikt -> Backtrack
        while True:
            conflicts += 1
            if conflicts >= max_conflicts:
                return "UNKNOWN", None
            if not frames:
                return "UNSAT", None
            f_mark, f_slit, tried_alt = frames.pop()
            while len(trail) > f_mark:
                assign[trail.pop()] = -1
            if not tried_alt:
                alt = f_slit ^ 1
                frames.append((f_mark, alt, True))
                unit_queue.append(alt)
                if _propagate():
                    break
        continue


class _BDDLimitExceeded(Exception):
    """Wird ausgelöst, wenn der ROBDD das Knotenbudget überschreitet."""


def _parse_bit_index(name: str) -> int:
    """Extrahiert den Bit-Index (`foo[k]` oder `foo_bk`) für Interleaved-Ordering."""
    if name.endswith("]") and "[" in name:
        try:
            return int(name[name.rfind("[") + 1 : -1])
        except ValueError:
            return 999
    if "_b" in name:
        try:
            return int(name[name.rfind("_b") + 2 :])
        except ValueError:
            return 999
    return 999


def _solve_robdd(
    mgr: AIGManager,
    bad_lit: int,
    cone_vars: list[int],
    topo_gates: list[tuple[int, int, int]],
    max_bdd_nodes: int = 200_000,
) -> tuple[str, dict[int, int] | None]:
    """Exakter Tier-2.5 ROBDD-Solver (ideal für Arithmetik / Ripple-Carry).

    Verwendet ein verschränktes LSB-zuerst Bit-Slice-Ordering `(bit_idx, var_nid)`,
    sodass Carry-Ketten konstante Schnittweite besitzen.
    """
    if len(cone_vars) > 400:
        raise _BDDLimitExceeded()

    ordered_vars = sorted(
        cone_vars, key=lambda v: (_parse_bit_index(mgr.var_names.get(v, "")), v)
    )
    # Knoten: 0 = FALSE, 1 = TRUE, >= 2: (level, low, high)
    nodes: list[tuple[int, int, int]] = [(-1, 0, 0), (-1, 1, 1)]
    unique_table: dict[tuple[int, int, int], int] = {}
    not_cache: dict[int, int] = {0: 1, 1: 0}
    and_cache: dict[tuple[int, int], int] = {}

    def mk(level: int, lo: int, hi: int) -> int:
        if lo == hi:
            return lo
        key = (level, lo, hi)
        res = unique_table.get(key)
        if res is not None:
            return res
        idx = len(nodes)
        if idx >= max_bdd_nodes:
            raise _BDDLimitExceeded()
        nodes.append(key)
        unique_table[key] = idx
        return idx

    def bdd_not(u: int) -> int:
        res = not_cache.get(u)
        if res is not None:
            return res
        lv, lo, hi = nodes[u]
        res = mk(lv, bdd_not(lo), bdd_not(hi))
        not_cache[u] = res
        return res

    def bdd_and(u: int, v: int) -> int:
        if u == 0 or v == 0:
            return 0
        if u == 1:
            return v
        if v == 1:
            return u
        if u == v:
            return u
        if u > v:
            u, v = v, u
        key = (u, v)
        res = and_cache.get(key)
        if res is not None:
            return res
        lu = nodes[u][0]
        lv = nodes[v][0]
        top = lu if (lv == -1 or (lu != -1 and lu < lv)) else lv
        if lu == top:
            lo_u, hi_u = nodes[u][1], nodes[u][2]
        else:
            lo_u, hi_u = u, u
        if lv == top:
            lo_v, hi_v = nodes[v][1], nodes[v][2]
        else:
            lo_v, hi_v = v, v
        res = mk(top, bdd_and(lo_u, lo_v), bdd_and(hi_u, hi_v))
        and_cache[key] = res
        return res

    bdd_env: dict[int, int] = {0: 0}
    for lv, nid in enumerate(ordered_vars):
        bdd_env[nid] = mk(lv, 0, 1)

    for nid, a, b in topo_gates:
        ba = bdd_env[a >> 1]
        if a & 1:
            ba = bdd_not(ba)
        bb = bdd_env[b >> 1]
        if b & 1:
            bb = bdd_not(bb)
        bdd_env[nid] = bdd_and(ba, bb)

    root = bdd_env[bad_lit >> 1]
    if bad_lit & 1:
        root = bdd_not(root)

    if root == 0:
        return "UNSAT", None

    # Beliebigen Pfad zum Terminal 1 als exaktes Gegenbeispiel extrahieren
    cur = root
    chosen: dict[int, int] = {}
    while cur != 1:
        lv, lo, hi = nodes[cur]
        if hi != 0:
            chosen[lv] = 1
            cur = hi
        else:
            chosen[lv] = 0
            cur = lo
    witness = {nid: chosen.get(lv, 0) for lv, nid in enumerate(ordered_vars)}
    return "SAT", witness


def check_unsat(
    mgr: AIGManager, bad_lit: int, max_conflicts: int = 50_000
) -> ProofResult:
    """Beweist, dass `bad_lit == 0` für alle Belegungen gilt (sonst Gegenbeispiel)."""
    t0 = time.perf_counter()
    if bad_lit == CONST_FALSE:
        return ProofResult(
            status="PROVED",
            tier="tier1_aig_const",
            cone_vars=0,
            cone_gates=0,
            time_sec=round(time.perf_counter() - t0, 4),
        )
    if bad_lit == CONST_TRUE:
        return ProofResult(
            status="REFUTED",
            tier="tier1_aig_const",
            cone_vars=0,
            cone_gates=0,
            time_sec=round(time.perf_counter() - t0, 4),
            counterexample={},
        )

    cone_vars, topo_gates = mgr.cone_of_influence(bad_lit)
    k = len(cone_vars)

    if k <= 20:
        n_assign = 1 << k
        # Bit-parallele uint64 Auswertung in Blöcken von 64 Belegungen
        n_words = max(1, (n_assign + 63) // 64)
        mask_last = (1 << (n_assign % 64)) - 1 if (n_assign % 64) != 0 else 0xFFFFFFFFFFFFFFFF
        vals: dict[int, np.ndarray] = {0: np.zeros(n_words, dtype=np.uint64)}
        all_ones = np.full(n_words, 0xFFFFFFFFFFFFFFFF, dtype=np.uint64)

        idx_arr = np.arange(n_words, dtype=np.uint64)
        lane_shifts = np.arange(64, dtype=np.uint64)
        for v_pos, nid in enumerate(cone_vars):
            bit_pos = k - 1 - v_pos
            if bit_pos < 6:
                pat = np.uint64(0)
                stride = 1 << bit_pos
                for b_i in range(64):
                    if (b_i // stride) & 1:
                        pat |= np.uint64(1) << lane_shifts[b_i]
                vals[nid] = np.full(n_words, pat, dtype=np.uint64)
            else:
                shift = np.uint64(bit_pos - 6)
                mask_hi = ((idx_arr >> shift) & np.uint64(1)) != 0
                vals[nid] = np.where(mask_hi, all_ones, np.uint64(0))

        for nid, a, b in topo_gates:
            va = vals[a >> 1]
            if a & 1:
                va = ~va
            vb = vals[b >> 1]
            if b & 1:
                vb = ~vb
            vals[nid] = va & vb

        out = vals[bad_lit >> 1]
        if bad_lit & 1:
            out = ~out
        out = out.copy()
        out[-1] &= np.uint64(mask_last)

        nz_words = np.flatnonzero(out)
        if nz_words.size == 0:
            return ProofResult(
                status="PROVED",
                tier="tier2_bitparallel",
                cone_vars=k,
                cone_gates=len(topo_gates),
                time_sec=round(time.perf_counter() - t0, 4),
            )
        w_i = int(nz_words[0])
        word = int(out[w_i])
        bit_in_word = (word & -word).bit_length() - 1
        row_idx = (w_i << 6) + bit_in_word
        cex = {
            mgr.var_names[nid]: (row_idx >> (k - 1 - v_pos)) & 1
            for v_pos, nid in enumerate(cone_vars)
        }
        return ProofResult(
            status="REFUTED",
            tier="tier2_bitparallel",
            cone_vars=k,
            cone_gates=len(topo_gates),
            time_sec=round(time.perf_counter() - t0, 4),
            counterexample=cex,
        )

    try:
        bdd_status, bdd_witness = _solve_robdd(mgr, bad_lit, cone_vars, topo_gates)
        if bdd_status == "UNSAT":
            return ProofResult(
                status="PROVED",
                tier="tier2_5_robdd",
                cone_vars=k,
                cone_gates=len(topo_gates),
                time_sec=round(time.perf_counter() - t0, 4),
            )
        if bdd_status == "SAT" and bdd_witness is not None:
            assert _verify_witness(mgr, bad_lit, cone_vars, topo_gates, bdd_witness)
            cex = {mgr.var_names[nid]: bit for nid, bit in bdd_witness.items()}
            return ProofResult(
                status="REFUTED",
                tier="tier2_5_robdd",
                cone_vars=k,
                cone_gates=len(topo_gates),
                time_sec=round(time.perf_counter() - t0, 4),
                counterexample=cex,
            )
    except _BDDLimitExceeded:
        pass

    sat_status, witness = _solve_dpll_tseitin(
        mgr, bad_lit, cone_vars, topo_gates, max_conflicts=max_conflicts
    )
    if sat_status == "UNSAT":
        return ProofResult(
            status="PROVED",
            tier="tier3_dpll",
            cone_vars=k,
            cone_gates=len(topo_gates),
            time_sec=round(time.perf_counter() - t0, 4),
        )
    if sat_status == "SAT" and witness is not None:
        assert _verify_witness(mgr, bad_lit, cone_vars, topo_gates, witness)
        cex = {mgr.var_names[nid]: bit for nid, bit in witness.items()}
        return ProofResult(
            status="REFUTED",
            tier="tier3_dpll",
            cone_vars=k,
            cone_gates=len(topo_gates),
            time_sec=round(time.perf_counter() - t0, 4),
            counterexample=cex,
        )
    return ProofResult(
        status="UNKNOWN",
        tier="tier3_dpll",
        cone_vars=k,
        cone_gates=len(topo_gates),
        time_sec=round(time.perf_counter() - t0, 4),
    )


def prove_always_true(
    mgr: AIGManager, prop_lit: int, max_conflicts: int = 50_000
) -> ProofResult:
    """Beweist `prop_lit == 1` für alle Eingaben (äquivalent zu `check_unsat(~prop_lit)`)."""
    return check_unsat(mgr, mgr.neg(prop_lit), max_conflicts=max_conflicts)
