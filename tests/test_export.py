"""Tests für den C99- & Verilog-Hardware-Export (`src/export.py`)."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from src.export import (
    analyze_active_opcodes,
    compile_and_verify_c99,
    estimate_hardware_resources,
    export_to_c99,
    export_to_verilog,
    export_verilog_testbench,
    measure_c_object_size,
)
from src.graph_np import build_mis_cert_genome
from src.isa import Op, Src, encode_instruction
from src.robot_control import CONTROL_TOPO, MOTOR_CELL
from src.topology import Ring1D


def test_c99_all_16_opcodes_bit_exact_with_layerstack() -> None:
    topo = Ring1D(8)
    # 2 Module x 16 Wörter: deckt alle 16 Opcodes inkl. Shift=0, neg. JUMP & MOD ab
    g = np.zeros((2, 16), dtype=np.uint16)
    g[0, 0] = encode_instruction(Op.ADD, Src.DOWN, 0, Src.N0, 0)
    g[0, 1] = encode_instruction(Op.AND, Src.O, 1, Src.N1, 0)
    g[0, 2] = encode_instruction(Op.OR, Src.O, 0, Src.N2, 1)
    g[0, 3] = encode_instruction(Op.XOR, Src.O, 0, Src.N3, 0)
    g[0, 4] = encode_instruction(Op.SHL, Src.O, 0, Src.DOWN, 0)
    g[0, 5] = encode_instruction(Op.SHR, Src.O, 0, Src.N0, 0)
    g[0, 6] = encode_instruction(Op.ROL, Src.O, 0, Src.N4, 0)
    g[0, 7] = encode_instruction(Op.ROR, Src.O, 0, Src.N5, 0)
    g[0, 8] = encode_instruction(Op.COND_LT, Src.O, 0, Src.N0, 0)
    g[0, 9] = encode_instruction(Op.SELECT, Src.DOWN, 0, Src.O, 0)
    g[0, 10] = encode_instruction(Op.COND_EQ, Src.O, 0, Src.O, 0)
    g[0, 11] = encode_instruction(Op.MOD, Src.DOWN, 0, Src.O, 0)
    g[0, 12] = encode_instruction(Op.SET_ONE, Src.O, 0, Src.O, 0)
    g[0, 13] = encode_instruction(Op.COND_NZ, Src.O, 0, Src.O, 0)
    g[0, 14] = encode_instruction(Op.JUMP, Src.N1, 1, Src.O, 0)  # negativer Offset möglich
    g[0, 15] = encode_instruction(Op.NOP, Src.O, 0, Src.O, 0)

    g[1, 0] = encode_instruction(Op.XOR, Src.O, 0, Src.DOWN, 1)
    g[1, 1] = encode_instruction(Op.ROL, Src.O, 0, Src.O, 0)
    g[1, 2] = encode_instruction(Op.ROR, Src.O, 0, Src.O, 0)
    g[1, 3] = encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0)

    rng = np.random.default_rng(2026)
    test_in = rng.integers(0, 65536, size=(64, topo.num_cells), dtype=np.uint16)
    # Testvektor 0 mit exakt 0-Shift erzwingen
    test_in[0] = 0

    c_src = export_to_c99(
        "all16_kernel", g, topo, num_layers=1, coupling_mode="opcode", ticks=18, out_cell=0
    )
    res = compile_and_verify_c99(
        c_src,
        "all16_kernel",
        g,
        topo,
        test_in,
        num_layers=1,
        coupling_mode="opcode",
        ticks=18,
        stateful=False,
        bench_iters=5_000,
    )
    assert res["mismatches"] == 0
    assert res["vectors_checked"] == 64


def test_c99_modulative_multi_rom_bit_exact_with_layerstack() -> None:
    topo = Ring1D(6)
    rng = np.random.default_rng(77)
    g2 = rng.integers(0, 4096, size=(2, 2, 8), dtype=np.uint16)
    g3 = rng.integers(0, 4096, size=(3, 2, 8), dtype=np.uint16)
    test_in = rng.integers(0, 65536, size=(80, topo.num_cells), dtype=np.uint16)

    for k_l, g_arr, stateful in ((2, g2, False), (3, g3, True)):
        name = f"mod_l{k_l}_{'st' if stateful else 'sl'}"
        c_src = export_to_c99(name, g_arr, topo, num_layers=k_l, coupling_mode="modulative", ticks=5)
        res = compile_and_verify_c99(
            c_src,
            name,
            g_arr,
            topo,
            test_in,
            num_layers=k_l,
            coupling_mode="modulative",
            ticks=5,
            stateful=stateful,
            bench_iters=3_000,
        )
        assert res["mismatches"] == 0
        assert res["vectors_checked"] == 80


def test_verilog_export_and_testbench_structure() -> None:
    # 1) Single-layer Control L1
    g1 = np.zeros((2, 8), dtype=np.uint16)
    g1[0, 0] = encode_instruction(Op.ADD, Src.DOWN, 0, Src.N0, 0)
    g1[0, 1] = encode_instruction(Op.ADD, Src.O, 0, Src.O, 0)
    v1 = export_to_verilog(
        "cp_l1", g1, CONTROL_TOPO, num_layers=1, coupling_mode="opcode", out_cell=MOTOR_CELL
    )
    assert v1.count("module ") == 1 and v1.count("endmodule") == 1
    assert v1.count("case ") + v1.count("case(") == v1.count("endcase")
    assert "logic " not in v1 and "always_ff" not in v1
    assert "<=" in v1 and "4'd4:" in v1  # ADD case

    # 2) L2_mod modulative Verilog + Testbench
    g2 = np.zeros((2, 2, 8), dtype=np.uint16)
    g2[1, 0, 1] = encode_instruction(Op.SHR, Src.DOWN, 1, Src.N5, 1)
    g2[0, 1, 3] = encode_instruction(Op.SET_ONE, Src.O, 0, Src.O, 0)
    g2[0, 1, 4] = encode_instruction(Op.ROR, Src.DOWN, 0, Src.N4, 1)
    v2 = export_to_verilog(
        "cp_l2_mod", g2, CONTROL_TOPO, num_layers=2, coupling_mode="modulative", out_cell=MOTOR_CELL
    )
    assert "mod_reg" in v2 and "% 2" in v2
    assert "4'd6:" in v2 and "4'd8:" in v2 and "4'd9:" in v2

    tb = export_verilog_testbench(
        "cp_l2_mod",
        CONTROL_TOPO,
        np.zeros((4, CONTROL_TOPO.num_cells), dtype=np.uint16),
        np.zeros(4, dtype=np.uint16),
        ticks=5,
    )
    assert "module cp_l2_mod_tb;" in tb and "golden vectors matched bit-exact" in tb


def test_hardware_resource_estimator_and_c_object_size() -> None:
    mis_cert = build_mis_cert_genome(1, 4)
    ops = analyze_active_opcodes(mis_cert, num_layers=1, coupling_mode="opcode")
    assert ops == ["AND"]

    hw = estimate_hardware_resources(mis_cert, Ring1D(4), num_layers=1, coupling_mode="opcode")
    assert hw["active_words"] == 2
    assert hw["rom_bits_active"] == 24
    assert hw["rom_bytes_active"] == 3.0
    assert hw["flip_flops"] > 0
    assert hw["uses_multiplier"] is False
    assert hw["uses_fpu"] is False

    c_src = export_to_c99("mis_mini", mis_cert, Ring1D(4), num_layers=1, ticks=4)
    with tempfile.TemporaryDirectory() as tmp_d:
        p = Path(tmp_d) / "mis_mini.c"
        p.write_text(c_src, encoding="utf-8")
        sz = measure_c_object_size(p)
        assert sz["text_bytes"] > 0
        assert sz["flash_total_bytes"] > 0
