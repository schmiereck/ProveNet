"""12-Bit totale ISA, Decoder und vollständig vektorisierte ALU."""

from enum import IntEnum
import numpy as np

from src.topology import Topology


class Op(IntEnum):
    """Die 16 totalen Opcodes der 12-Bit-ISA."""

    NOP = 0
    AND = 1
    OR = 2
    XOR = 3
    ADD = 4
    SHL = 5
    SHR = 6
    ROL = 7
    ROR = 8
    SET_ONE = 9
    COND_NZ = 10
    COND_EQ = 11
    COND_LT = 12
    SELECT = 13
    JUMP = 14
    MOD = 15


class Src(IntEnum):
    """3-Bit Quell-Selektoren für SRC_A und SRC_B (12-Bit-ISA)."""

    O = 0
    DOWN = 1
    N0 = 2
    N1 = 3
    N2 = 4
    N3 = 5
    N4 = 6
    N5 = 7


class Src14(IntEnum):
    """4-Bit Quell-Selektoren für SRC_A und SRC_B (14-Bit-ISA mit 12 Nachbarn, e.g. 3D-FCC)."""

    O = 0
    DOWN = 1
    N0 = 2
    N1 = 3
    N2 = 4
    N3 = 5
    N4 = 6
    N5 = 7
    N6 = 8
    N7 = 9
    N8 = 10
    N9 = 11
    N10 = 12
    N11 = 13


def encode_instruction(
    op: int,
    src_a: int = 0,
    neg_a: int = 0,
    src_b: int = 0,
    neg_b: int = 0,
) -> np.uint16:
    """Packt ein 12-Bit-Befehlswort in ein uint16."""
    word = (
        (int(op) & 0x0F)
        | ((int(src_a) & 0x07) << 4)
        | ((1 if neg_a else 0) << 7)
        | ((int(src_b) & 0x07) << 8)
        | ((1 if neg_b else 0) << 11)
    )
    return np.uint16(word)


def encode_instruction_14(
    op: int,
    src_a: int = 0,
    neg_a: int = 0,
    src_b: int = 0,
    neg_b: int = 0,
) -> np.uint16:
    """Packt ein 14-Bit-Befehlswort (4-Bit src_a/src_b für 12 Nachbarn) in ein uint16."""
    word = (
        (int(op) & 0x0F)
        | ((int(src_a) & 0x0F) << 4)
        | ((1 if neg_a else 0) << 8)
        | ((int(src_b) & 0x0F) << 9)
        | ((1 if neg_b else 0) << 13)
    )
    return np.uint16(word)


def decode_instructions(
    raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dekodiert die unteren 12 Bit eines uint16-Arrays in Befehlsfelder.

    Returns:
        Tuple (op, src_a, neg_a, src_b, neg_b) jeweils mit Länge des Eingabe-Arrays.
    """
    instr = np.asarray(raw, dtype=np.uint16) & np.uint16(0x0FFF)
    op = instr & np.uint16(0x000F)
    src_a = (instr >> np.uint16(4)) & np.uint16(0x0007)
    neg_a = ((instr >> np.uint16(7)) & np.uint16(0x0001)) != 0
    src_b = (instr >> np.uint16(8)) & np.uint16(0x0007)
    neg_b = ((instr >> np.uint16(11)) & np.uint16(0x0001)) != 0
    return op, src_a, neg_a, src_b, neg_b


def decode_instructions_14(
    raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dekodiert die unteren 14 Bit eines uint16-Arrays (3D-FCC / 12 Nachbarn)."""
    instr = np.asarray(raw, dtype=np.uint16) & np.uint16(0x3FFF)
    op = instr & np.uint16(0x000F)
    src_a = (instr >> np.uint16(4)) & np.uint16(0x000F)
    neg_a = ((instr >> np.uint16(8)) & np.uint16(0x0001)) != 0
    src_b = (instr >> np.uint16(9)) & np.uint16(0x000F)
    neg_b = ((instr >> np.uint16(13)) & np.uint16(0x0001)) != 0
    return op, src_a, neg_a, src_b, neg_b


_SRC_NAMES: tuple[str, ...] = ("o", "down", "N0", "N1", "N2", "N3", "N4", "N5")
_SRC_NAMES_14: tuple[str, ...] = (
    "o", "down",
    "N0", "N1", "N2", "N3", "N4", "N5",
    "N6", "N7", "N8", "N9", "N10", "N11",
    "o", "down",
)
_ZERO_ARG_OPS = {Op.NOP, Op.SET_ONE}
_ONE_ARG_OPS = {Op.COND_NZ, Op.JUMP, Op.MOD}


def disassemble_instruction(word: int) -> str:
    """Dekodiert ein einzelnes 12-Bit-Befehlswort in lesbaren Assembler-Text."""
    instr = int(word) & 0x0FFF
    op = Op(instr & 0x0F)
    src_a = (instr >> 4) & 0x07
    neg_a = bool((instr >> 7) & 0x01)
    src_b = (instr >> 8) & 0x07
    neg_b = bool((instr >> 11) & 0x01)

    if op in _ZERO_ARG_OPS:
        return op.name
    arg_a = f"{'~' if neg_a else ''}{_SRC_NAMES[src_a]}"
    if op in _ONE_ARG_OPS:
        return f"{op.name}({arg_a})"
    arg_b = f"{'~' if neg_b else ''}{_SRC_NAMES[src_b]}"
    return f"{op.name}({arg_a}, {arg_b})"


def disassemble_instruction_14(word: int) -> str:
    """Dekodiert ein einzelnes 14-Bit-Befehlswort in lesbaren Assembler-Text."""
    instr = int(word) & 0x3FFF
    op = Op(instr & 0x0F)
    src_a = (instr >> 4) & 0x0F
    neg_a = bool((instr >> 8) & 0x01)
    src_b = (instr >> 9) & 0x0F
    neg_b = bool((instr >> 13) & 0x01)

    if op in _ZERO_ARG_OPS:
        return op.name
    arg_a = f"{'~' if neg_a else ''}{_SRC_NAMES_14[src_a]}"
    if op in _ONE_ARG_OPS:
        return f"{op.name}({arg_a})"
    arg_b = f"{'~' if neg_b else ''}{_SRC_NAMES_14[src_b]}"
    return f"{op.name}({arg_a}, {arg_b})"


def step_layer(
    o: np.ndarray,
    cond: np.ndarray,
    i_down: np.ndarray,
    i_up: np.ndarray,
    topology: Topology,
    active_mask: np.ndarray | None = None,
    pc: np.ndarray | None = None,
    mod: np.ndarray | None = None,
    num_mods: int = 1,
    mod_len: int = 1,
    isa_bits: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Führt einen synchronen, double-buffered Takt auf einer Zell-Ebene aus.

    Alle aktiven Zellen lesen ausschließlich aus den übergebenen Arrays zum
    Zeitpunkt t und schreiben in neue Ausgabepuffer für t + 1. Inaktive Zellen
    behalten ihren bisherigen Zustand bei.
    """
    if isa_bits not in (12, 14):
        raise ValueError(f"isa_bits must be 12 or 14, got {isa_bits}")
    n = topology.num_cells
    has_pc = pc is not None and mod is not None
    if has_pc and (num_mods < 1 or mod_len < 1):
        raise ValueError(
            f"num_mods and mod_len must be >= 1 in PC mode, got {num_mods}, {mod_len}"
        )

    new_o = np.array(o, dtype=np.uint16, copy=True)
    new_cond = np.array(cond, dtype=np.bool_, copy=True)
    new_pc = np.array(pc, dtype=np.uint16, copy=True) if has_pc else None
    new_mod = np.array(mod, dtype=np.uint16, copy=True) if has_pc else None

    if active_mask is None:
        idx = np.arange(n, dtype=np.intp)
    else:
        idx = np.flatnonzero(active_mask)

    if idx.size == 0:
        return new_o, new_cond, new_pc, new_mod

    o_act = o[idx]
    cond_act = cond[idx]
    if isa_bits == 12:
        op, src_a, neg_a, src_b, neg_b = decode_instructions(i_up[idx])
        channels = np.empty((idx.size, 8), dtype=np.uint16)
        channels[:, 0] = o_act
        channels[:, 1] = i_down[idx]
        channels[:, 2:8] = o[topology.neighbor_table_6[idx]]
    else:
        op, src_a, neg_a, src_b, neg_b = decode_instructions_14(i_up[idx])
        channels = np.empty((idx.size, 16), dtype=np.uint16)
        channels[:, 0] = o_act
        channels[:, 1] = i_down[idx]
        channels[:, 2:14] = o[topology.neighbor_table_12[idx]]
        channels[:, 14] = o_act
        channels[:, 15] = channels[:, 1]

    rows = np.arange(idx.size, dtype=np.intp)
    a = channels[rows, src_a]
    b = channels[rows, src_b]
    a = np.where(neg_a, ~a, a)
    b = np.where(neg_b, ~b, b)

    a32 = a.astype(np.uint32)
    b32 = b.astype(np.uint32)
    shift = b32 & np.uint32(0x0F)
    inv_shift = (np.uint32(16) - shift) & np.uint32(0x0F)

    res_o = o_act.copy()
    res_cond = cond_act.copy()

    # Arithmetik-, Bit- und Logik-Opcodes (verändern o)
    m = op == Op.AND
    if np.any(m):
        res_o[m] = a[m] & b[m]

    m = op == Op.OR
    if np.any(m):
        res_o[m] = a[m] | b[m]

    m = op == Op.XOR
    if np.any(m):
        res_o[m] = a[m] ^ b[m]

    m = op == Op.ADD
    if np.any(m):
        res_o[m] = ((a32[m] + b32[m]) & np.uint32(0xFFFF)).astype(np.uint16)

    m = op == Op.SHL
    if np.any(m):
        res_o[m] = ((a32[m] << shift[m]) & np.uint32(0xFFFF)).astype(np.uint16)

    m = op == Op.SHR
    if np.any(m):
        res_o[m] = (a32[m] >> shift[m]).astype(np.uint16)

    m = op == Op.ROL
    if np.any(m):
        res_o[m] = (
            ((a32[m] << shift[m]) | (a32[m] >> inv_shift[m])) & np.uint32(0xFFFF)
        ).astype(np.uint16)

    m = op == Op.ROR
    if np.any(m):
        res_o[m] = (
            ((a32[m] >> shift[m]) | (a32[m] << inv_shift[m])) & np.uint32(0xFFFF)
        ).astype(np.uint16)

    m = op == Op.SET_ONE
    if np.any(m):
        res_o[m] = np.uint16(1)

    m = op == Op.SELECT
    if np.any(m):
        res_o[m] = np.where(cond_act[m], a[m], b[m])

    # Bedingungs-Opcodes (verändern nur cond, o bleibt unverändert)
    m = op == Op.COND_NZ
    if np.any(m):
        res_cond[m] = a[m] != np.uint16(0)

    m = op == Op.COND_EQ
    if np.any(m):
        res_cond[m] = a[m] == b[m]

    m = op == Op.COND_LT
    if np.any(m):
        res_cond[m] = a[m] < b[m]

    new_o[idx] = res_o
    new_cond[idx] = res_cond

    # Kontrollfluss (nur wenn PC/MOD-Modus aktiv; JUMP/MOD lassen o unverändert)
    if has_pc:
        assert new_pc is not None and new_mod is not None
        pc_act = pc[idx]
        mod_act = mod[idx]

        res_pc = ((pc_act.astype(np.int32) + 1) % mod_len).astype(np.uint16)
        res_mod = mod_act.copy()

        m_jump = (op == Op.JUMP) & cond_act
        if np.any(m_jump):
            offset = a[m_jump].view(np.int16).astype(np.int32)
            res_pc[m_jump] = (
                (pc_act[m_jump].astype(np.int32) + offset) % mod_len
            ).astype(np.uint16)

        m_mod = (op == Op.MOD) & cond_act
        if np.any(m_mod):
            res_mod[m_mod] = (a[m_mod].astype(np.int32) % num_mods).astype(np.uint16)
            res_pc[m_mod] = np.uint16(0)

        new_pc[idx] = res_pc
        new_mod[idx] = res_mod

    return new_o, new_cond, new_pc, new_mod
