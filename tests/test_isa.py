"""Vollständigkeits-, Determinismus- und Funktions-Tests für die 12-Bit-ISA."""

import numpy as np

from src.isa import (
    Op,
    Src,
    decode_instructions,
    disassemble_instruction,
    encode_instruction,
    step_layer,
)
from src.topology import HexGrid2D, Ring1D


def test_all_4096_opcodes_total_and_deterministic() -> None:
    """Jedes der 4096 12-Bit-Muster läuft absturzfrei und deterministisch."""
    all_instr = np.arange(4096, dtype=np.uint16)
    rng = np.random.default_rng(12345)

    for topo in (Ring1D(64), HexGrid2D(8, 8)):
        n = topo.num_cells
        edge_vals = np.array(
            [0x0000, 0x0001, 0x7FFF, 0x8000, 0xFFFF], dtype=np.uint16
        )
        o0 = rng.integers(0, 65536, size=n, dtype=np.uint16)
        o0[: len(edge_vals)] = edge_vals
        cond0 = rng.integers(0, 2, size=n, dtype=np.bool_)
        i_down = rng.integers(0, 65536, size=n, dtype=np.uint16)
        i_down[: len(edge_vals)] = edge_vals[::-1]
        pc0 = rng.integers(0, 16, size=n, dtype=np.uint16)
        mod0 = rng.integers(0, 4, size=n, dtype=np.uint16)

        for start in range(0, 4096, n):
            chunk = all_instr[start : start + n]
            if chunk.size < n:
                chunk = np.pad(chunk, (0, n - chunk.size), mode="wrap")

            # Nicht-PC-Modus
            res1 = step_layer(o0, cond0, i_down, chunk, topo)
            res2 = step_layer(o0, cond0, i_down, chunk, topo)
            assert res1[0].dtype == np.uint16
            assert res1[1].dtype == np.bool_
            assert res1[2] is None and res1[3] is None
            np.testing.assert_array_equal(res1[0], res2[0])
            np.testing.assert_array_equal(res1[1], res2[1])

            # Obere 4 Bit werden ignoriert
            chunk_upper = chunk | np.uint16(0xA000)
            res_upper = step_layer(o0, cond0, i_down, chunk_upper, topo)
            np.testing.assert_array_equal(res1[0], res_upper[0])
            np.testing.assert_array_equal(res1[1], res_upper[1])

            # PC/MOD-Modus
            res_pc1 = step_layer(
                o0, cond0, i_down, chunk, topo, pc=pc0, mod=mod0, num_mods=4, mod_len=16
            )
            res_pc2 = step_layer(
                o0, cond0, i_down, chunk, topo, pc=pc0, mod=mod0, num_mods=4, mod_len=16
            )
            assert res_pc1[2] is not None and res_pc1[3] is not None
            assert np.all(res_pc1[2] < 16)
            assert np.all(res_pc1[3] < 4)
            np.testing.assert_array_equal(res_pc1[0], res_pc2[0])
            np.testing.assert_array_equal(res_pc1[1], res_pc2[1])
            np.testing.assert_array_equal(res_pc1[2], res_pc2[2])
            np.testing.assert_array_equal(res_pc1[3], res_pc2[3])


def test_encode_decode_roundtrip() -> None:
    raw = encode_instruction(Op.ADD, Src.N1, 1, Src.DOWN, 0) | np.uint16(0xF000)
    op, sa, na, sb, nb = decode_instructions(np.array([raw], dtype=np.uint16))
    assert op[0] == Op.ADD
    assert sa[0] == Src.N1
    assert bool(na[0]) is True
    assert sb[0] == Src.DOWN
    assert bool(nb[0]) is False


def test_disassemble_instruction() -> None:
    assert disassemble_instruction(encode_instruction(Op.NOP) | 0xF000) == "NOP"
    assert disassemble_instruction(encode_instruction(Op.SET_ONE)) == "SET_ONE"
    assert (
        disassemble_instruction(encode_instruction(Op.COND_NZ, Src.DOWN, 1))
        == "COND_NZ(~down)"
    )
    assert (
        disassemble_instruction(encode_instruction(Op.JUMP, Src.N2, 0))
        == "JUMP(N2)"
    )
    assert (
        disassemble_instruction(encode_instruction(Op.MOD, Src.N5, 1))
        == "MOD(~N5)"
    )
    assert (
        disassemble_instruction(encode_instruction(Op.ADD, Src.O, 0, Src.N1, 1))
        == "ADD(o, ~N1)"
    )
    for op in Op:
        text = disassemble_instruction(encode_instruction(op, Src.N0, 0, Src.N3, 0))
        assert text.startswith(op.name)


def test_all_16_opcodes_semantics() -> None:
    topo = Ring1D(4)
    n = topo.num_cells
    zeros_cond = np.zeros(n, dtype=np.bool_)
    trues_cond = np.ones(n, dtype=np.bool_)

    # Testwerte: o = [0x000F, 0x0003, 0x8000, 0xFFFF], i_down = [0x00F0, 0x0002, 0x0001, 0x0004]
    o = np.array([0x000F, 0x0003, 0x8000, 0xFFFF], dtype=np.uint16)
    i_down = np.array([0x00F0, 0x0002, 0x0001, 0x0004], dtype=np.uint16)

    def run_single(op_code: Op, cond_in: np.ndarray | None = None, **kwargs):
        instr = encode_instruction(op_code, Src.O, 0, Src.DOWN, 0)
        i_up = np.full(n, instr, dtype=np.uint16)
        return step_layer(
            o,
            zeros_cond if cond_in is None else cond_in,
            i_down,
            i_up,
            topo,
            **kwargs,
        )

    # NOP
    no, nc, _, _ = run_single(Op.NOP)
    np.testing.assert_array_equal(no, o)
    np.testing.assert_array_equal(nc, zeros_cond)

    # AND, OR, XOR, ADD (inkl. Wraparound bei Zelle 3: 0xFFFF + 4 = 3)
    np.testing.assert_array_equal(run_single(Op.AND)[0], o & i_down)
    np.testing.assert_array_equal(run_single(Op.OR)[0], o | i_down)
    np.testing.assert_array_equal(run_single(Op.XOR)[0], o ^ i_down)
    np.testing.assert_array_equal(
        run_single(Op.ADD)[0],
        np.array([0x00FF, 0x0005, 0x8001, 0x0003], dtype=np.uint16),
    )

    # Subtraktion via NEG_B + 1: 10 - 3 = (10 + (~3) + 1) & 0xFFFF = 7
    o_sub = np.array([10, 5, 0, 100], dtype=np.uint16)
    d_sub = np.array([3, 8, 1, 100], dtype=np.uint16)
    sub_instr = np.full(n, encode_instruction(Op.ADD, Src.O, 0, Src.DOWN, 1), dtype=np.uint16)
    step1_o, _, _, _ = step_layer(o_sub, zeros_cond, d_sub, sub_instr, topo)
    add_one = np.full(n, encode_instruction(Op.ADD, Src.O, 0, Src.DOWN, 0), dtype=np.uint16)
    step2_o, _, _, _ = step_layer(step1_o, zeros_cond, np.ones(n, dtype=np.uint16), add_one, topo)
    np.testing.assert_array_equal(
        step2_o, np.array([7, 0xFFFD, 0xFFFF, 0], dtype=np.uint16)
    )

    # SHL, SHR, ROL, ROR (inkl. Shift-Weiten 0, 1, 2, 4 und >15 maskiert mit & 0x0F)
    o_rot = np.array([0x8001, 0x8001, 0x1234, 0xABCD], dtype=np.uint16)
    d_rot = np.array([0x0010, 0x0001, 0x0004, 0x0014], dtype=np.uint16)  # shifts: 0, 1, 4, 4
    i_shl = np.full(n, encode_instruction(Op.SHL, Src.O, 0, Src.DOWN, 0), dtype=np.uint16)
    i_shr = np.full(n, encode_instruction(Op.SHR, Src.O, 0, Src.DOWN, 0), dtype=np.uint16)
    i_rol = np.full(n, encode_instruction(Op.ROL, Src.O, 0, Src.DOWN, 0), dtype=np.uint16)
    i_ror = np.full(n, encode_instruction(Op.ROR, Src.O, 0, Src.DOWN, 0), dtype=np.uint16)
    np.testing.assert_array_equal(
        step_layer(o_rot, zeros_cond, d_rot, i_shl, topo)[0],
        np.array([0x8001, 0x0002, 0x2340, 0xBCD0], dtype=np.uint16),
    )
    np.testing.assert_array_equal(
        step_layer(o_rot, zeros_cond, d_rot, i_shr, topo)[0],
        np.array([0x8001, 0x4000, 0x0123, 0x0ABC], dtype=np.uint16),
    )
    np.testing.assert_array_equal(
        step_layer(o_rot, zeros_cond, d_rot, i_rol, topo)[0],
        np.array([0x8001, 0x0003, 0x2341, 0xBCDA], dtype=np.uint16),
    )
    np.testing.assert_array_equal(
        step_layer(o_rot, zeros_cond, d_rot, i_ror, topo)[0],
        np.array([0x8001, 0xC000, 0x4123, 0xDABC], dtype=np.uint16),
    )

    # SET_ONE
    np.testing.assert_array_equal(
        run_single(Op.SET_ONE)[0], np.ones(n, dtype=np.uint16)
    )

    # COND_NZ, COND_EQ, COND_LT (unsigned!): o bleibt unverändert
    o_cmp = np.array([0x0000, 0x8000, 0x0005, 0xFFFF], dtype=np.uint16)
    d_cmp = np.array([0xFFFF, 0x0001, 0x0005, 0x0000], dtype=np.uint16)
    nz_o, nz_c, _, _ = step_layer(
        o_cmp, zeros_cond, d_cmp, np.full(n, encode_instruction(Op.COND_NZ, Src.O), dtype=np.uint16), topo
    )
    np.testing.assert_array_equal(nz_o, o_cmp)
    np.testing.assert_array_equal(nz_c, np.array([False, True, True, True]))

    eq_o, eq_c, _, _ = step_layer(
        o_cmp, zeros_cond, d_cmp, np.full(n, encode_instruction(Op.COND_EQ, Src.O, 0, Src.DOWN, 0), dtype=np.uint16), topo
    )
    np.testing.assert_array_equal(eq_o, o_cmp)
    np.testing.assert_array_equal(eq_c, np.array([False, False, True, False]))

    lt_o, lt_c, _, _ = step_layer(
        o_cmp, zeros_cond, d_cmp, np.full(n, encode_instruction(Op.COND_LT, Src.O, 0, Src.DOWN, 0), dtype=np.uint16), topo
    )
    np.testing.assert_array_equal(lt_o, o_cmp)
    # 0x0000 < 0xFFFF (True), 0x8000 < 0x0001 (False -> unsigned!)
    np.testing.assert_array_equal(lt_c, np.array([True, False, False, False]))

    # SELECT
    sel_cond = np.array([True, False, True, False], dtype=np.bool_)
    np.testing.assert_array_equal(
        run_single(Op.SELECT, cond_in=sel_cond)[0],
        np.array([o[0], i_down[1], o[2], i_down[3]], dtype=np.uint16),
    )

    # JUMP / MOD auf Nicht-PC-Ebene wie NOP
    jo, jc, jpc, jmod = run_single(Op.JUMP, cond_in=trues_cond)
    np.testing.assert_array_equal(jo, o)
    np.testing.assert_array_equal(jc, trues_cond)
    assert jpc is None and jmod is None

    # JUMP im PC-Modus (signed int16 Offset -2 = 0xFFFE) und MOD Tail-Call
    pc = np.array([1, 5, 15, 3], dtype=np.uint16)
    mod = np.array([0, 1, 2, 3], dtype=np.uint16)
    offset_a = np.array([0xFFFE, 0x0003, 0x0001, 0x0006], dtype=np.uint16)  # -2, +3, +1, +6
    jump_cond = np.array([True, False, True, True], dtype=np.bool_)
    jump_instr = np.full(n, encode_instruction(Op.JUMP, Src.DOWN, 0, Src.O, 0), dtype=np.uint16)
    j_o, _, j_pc, j_mod = step_layer(
        o, jump_cond, offset_a, jump_instr, topo, pc=pc, mod=mod, num_mods=4, mod_len=16
    )
    np.testing.assert_array_equal(j_o, o)
    # Zelle 0: (1 - 2) % 16 = 15; Zelle 1: cond False -> (5 + 1) % 16 = 6;
    # Zelle 2: (15 + 1) % 16 = 0; Zelle 3: (3 + 6) % 16 = 9
    np.testing.assert_array_equal(j_pc, np.array([15, 6, 0, 9], dtype=np.uint16))
    np.testing.assert_array_equal(j_mod, mod)

    mod_instr = np.full(n, encode_instruction(Op.MOD, Src.DOWN, 0, Src.O, 0), dtype=np.uint16)
    target_mods = np.array([7, 2, 0, 5], dtype=np.uint16)  # % 4 -> [3, 2, 0, 1]
    m_o, _, m_pc, m_mod = step_layer(
        o, jump_cond, target_mods, mod_instr, topo, pc=pc, mod=mod, num_mods=4, mod_len=16
    )
    np.testing.assert_array_equal(m_o, o)
    np.testing.assert_array_equal(m_pc, np.array([0, 6, 0, 0], dtype=np.uint16))
    np.testing.assert_array_equal(m_mod, np.array([3, 1, 0, 1], dtype=np.uint16))


def test_active_mask_and_double_buffering() -> None:
    topo = Ring1D(4)
    o = np.array([10, 20, 30, 40], dtype=np.uint16)
    o_orig = o.copy()
    cond = np.array([False, True, False, True], dtype=np.bool_)
    i_down = np.zeros(4, dtype=np.uint16)
    # Alle Zellen kopieren N0 (links) via OR(N0, N0)
    i_up = np.full(4, encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0), dtype=np.uint16)
    active_mask = np.array([True, False, True, False], dtype=np.bool_)

    new_o, new_cond, _, _ = step_layer(
        o, cond, i_down, i_up, topo, active_mask=active_mask
    )
    # Eingangs-Arrays unverändert (Double-Buffering)
    np.testing.assert_array_equal(o, o_orig)
    # Aktive Zellen (0, 2) lesen N0 von Zeitpunkt t (Zelle 3=40, Zelle 1=20);
    # Inaktive Zellen (1, 3) behalten alten Zustand
    np.testing.assert_array_equal(new_o, np.array([40, 20, 20, 40], dtype=np.uint16))
    np.testing.assert_array_equal(new_cond, cond)


def test_constants_counter_and_signal_transport_in_ring1d() -> None:
    topo = Ring1D(8)
    n = topo.num_cells
    cond = np.zeros(n, dtype=np.bool_)
    i_down = np.zeros(n, dtype=np.uint16)

    # 1) Konstanten ohne Immediates: 0 = A & ~A, 0xFFFF = A | ~A, 1 = SET_ONE
    o_rand = np.array([0, 1, 42, 1234, 9999, 32768, 54321, 65535], dtype=np.uint16)
    instr_zero = np.full(n, encode_instruction(Op.AND, Src.O, 0, Src.O, 1), dtype=np.uint16)
    instr_ones = np.full(n, encode_instruction(Op.OR, Src.O, 0, Src.O, 1), dtype=np.uint16)
    instr_one = np.full(n, encode_instruction(Op.SET_ONE), dtype=np.uint16)

    np.testing.assert_array_equal(
        step_layer(o_rand, cond, i_down, instr_zero, topo)[0],
        np.zeros(n, dtype=np.uint16),
    )
    np.testing.assert_array_equal(
        step_layer(o_rand, cond, i_down, instr_ones, topo)[0],
        np.full(n, 0xFFFF, dtype=np.uint16),
    )
    np.testing.assert_array_equal(
        step_layer(o_rand, cond, i_down, instr_one, topo)[0],
        np.ones(n, dtype=np.uint16),
    )

    # 2) Einfacher Zähler: 0 -> 1 -> 2 -> 3 ...
    o_cnt = np.zeros(n, dtype=np.uint16)
    # i_down liefert konstante 1, Befehle machen ADD(o, i_down)
    ones_down = np.ones(n, dtype=np.uint16)
    instr_inc = np.full(n, encode_instruction(Op.ADD, Src.O, 0, Src.DOWN, 0), dtype=np.uint16)
    for expected in range(1, 11):
        o_cnt, cond, _, _ = step_layer(o_cnt, cond, ones_down, instr_inc, topo)
        np.testing.assert_array_equal(o_cnt, np.full(n, expected, dtype=np.uint16))

    # 3) Gerichteter Signaltransport in Ring1D:
    # Nach rechts (N0 lesen): Impuls wandert 0 -> 1 -> 2 -> ... -> 7 -> 0
    o_sig = np.zeros(n, dtype=np.uint16)
    o_sig[0] = np.uint16(0xCAFE)
    shift_right = np.full(n, encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0), dtype=np.uint16)
    for step_idx in range(1, n + 2):
        o_sig, cond, _, _ = step_layer(o_sig, cond, i_down, shift_right, topo)
        expected_pos = step_idx % n
        assert o_sig[expected_pos] == np.uint16(0xCAFE)
        assert np.count_nonzero(o_sig) == 1

    # Nach links (N1 lesen): Impuls wandert 0 -> 7 -> 6 -> ...
    o_sig = np.zeros(n, dtype=np.uint16)
    o_sig[0] = np.uint16(0xBEEF)
    shift_left = np.full(n, encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0), dtype=np.uint16)
    for step_idx in range(1, n + 2):
        o_sig, cond, _, _ = step_layer(o_sig, cond, i_down, shift_left, topo)
        expected_pos = (-step_idx) % n
        assert o_sig[expected_pos] == np.uint16(0xBEEF)
        assert np.count_nonzero(o_sig) == 1
