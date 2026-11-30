"""Zertifizierter Hardware- & Bare-Metal-Export: Freestanding C99 + Synthetisierbares Verilog-2001."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Sequence

import numpy as np

from src.isa import Op
from src.stack import LayerStack
from src.topology import Topology

_ALL_OP_NAMES: list[str] = [op.name for op in Op]
_SHIFT_OPS = {Op.SHL.name, Op.SHR.name, Op.ROL.name, Op.ROR.name}

# Grobe LUT4-Schaetzung pro aktivem Opcode-Typ (nur analytisch fuer FPGA-Ressourcenbericht)
_OP_LUT_COST: dict[str, int] = {
    "NOP": 0,
    "AND": 16,
    "OR": 16,
    "XOR": 16,
    "ADD": 32,
    "SHL": 64,
    "SHR": 64,
    "ROL": 64,
    "ROR": 64,
    "SET_ONE": 4,
    "SELECT": 16,
    "COND_NZ": 6,
    "COND_EQ": 12,
    "COND_LT": 20,
    "JUMP": 24,
    "MOD": 12,
}


def _sanitize_c_ident(name: str) -> str:
    clean = re.sub(r"[^0-9a-zA-Z_]", "_", str(name).strip())
    if not clean or clean[0].isdigit():
        clean = "pn_" + clean
    return clean


def _unpack_genome(
    genome: np.ndarray,
    topology: Topology,
    num_layers: int,
    coupling_mode: str,
    isa_bits: int = 12,
) -> tuple[np.ndarray, int, int, bool]:
    """Normalisiert Genom -> `(array, num_mods, mod_len, is_per_cell)`."""
    if isa_bits not in (12, 14):
        raise ValueError(f"isa_bits must be 12 or 14, got {isa_bits}")
    if coupling_mode not in ("opcode", "modulative"):
        raise ValueError(f"Unsupported coupling_mode {coupling_mode!r}")
    mask = np.uint16(0x0FFF if isa_bits == 12 else 0x3FFF)
    g = np.asarray(genome, dtype=np.uint16) & mask
    n_cells = topology.num_cells

    if coupling_mode == "opcode":
        if g.ndim == 2:
            return g, int(g.shape[0]), int(g.shape[1]), False
        if g.ndim == 3:
            if g.shape[0] != n_cells:
                raise ValueError(f"Expected {n_cells} cells in 3D opcode genome, got {g.shape[0]}")
            return g, int(g.shape[1]), int(g.shape[2]), True
        raise ValueError(f"Expected 2D or 3D opcode genome, got shape {g.shape}")

    # modulative: (K, num_mods, mod_len)
    if g.ndim != 3 or g.shape[0] != num_layers:
        raise ValueError(
            f"Expected modulative genome shape ({num_layers}, num_mods, mod_len), got {g.shape}"
        )
    return g, int(g.shape[1]), int(g.shape[2]), False


def analyze_active_opcodes(
    genome: np.ndarray,
    num_layers: int = 1,
    coupling_mode: str = "opcode",
    isa_bits: int = 12,
) -> list[str]:
    """Bestimmt die exakt benötigte Opcode-Menge (alle 16 bei dynamischem Multi-Layer-Opcode)."""
    if coupling_mode == "opcode" and num_layers > 1:
        return list(_ALL_OP_NAMES)
    mask = np.uint16(0x0FFF if isa_bits == 12 else 0x3FFF)
    g = np.asarray(genome, dtype=np.uint16) & mask
    active_ids = sorted({int(w) & 0x0F for w in g.ravel() if int(w) != 0})
    return [Op(op_i).name for op_i in active_ids]


def estimate_hardware_resources(
    genome: np.ndarray,
    topology: Topology,
    num_layers: int = 1,
    coupling_mode: str = "opcode",
    isa_bits: int = 12,
) -> dict[str, Any]:
    """Berechnet exakte ROM-Bits, Flip-Flops, aktive Opcodes & geschätzte FPGA-LUT4s."""
    g_arr, num_mods, mod_len, is_per_cell = _unpack_genome(
        genome, topology, num_layers, coupling_mode, isa_bits=isa_bits
    )
    active_words = int(np.count_nonzero(g_arr))
    active_ops = analyze_active_opcodes(
        g_arr, num_layers=num_layers, coupling_mode=coupling_mode, isa_bits=isa_bits
    )
    n_cells = topology.num_cells

    pc_bits = max(1, (mod_len - 1).bit_length()) if mod_len > 1 else 0
    mod_bits = max(1, (num_mods - 1).bit_length()) if num_mods > 1 else 0
    ff_cells = num_layers * n_cells * (16 + 1)
    if coupling_mode == "opcode":
        ff_ctrl = n_cells * (pc_bits + mod_bits)
    else:
        ff_ctrl = num_layers * n_cells * pc_bits + n_cells * mod_bits
    flip_flops = ff_cells + ff_ctrl

    alu_luts_per_cell = max(16, sum(_OP_LUT_COST.get(op_n, 16) for op_n in active_ops))
    mux_overhead = 64 if isa_bits == 12 else 96
    est_lut4_total = n_cells * num_layers * (alu_luts_per_cell + mux_overhead)

    return {
        "isa_bits": int(isa_bits),
        "num_layers": int(num_layers),
        "num_cells": int(n_cells),
        "coupling_mode": coupling_mode,
        "is_heterogeneous": bool(is_per_cell),
        "num_mods": int(num_mods),
        "mod_len": int(mod_len),
        "active_words": active_words,
        "rom_bits_active": active_words * int(isa_bits),
        "rom_bytes_active": round(active_words * (isa_bits / 8.0), 2),
        "flip_flops": int(flip_flops),
        "active_opcodes": active_ops,
        "uses_multiplier": False,
        "uses_fpu": False,
        "est_lut4_total": int(est_lut4_total),
    }


def _c_switch_body(active_ops: Sequence[str], mod_len: int, num_mods: int) -> str:
    """Erzeugt minimalen, warnungsfreien C99-Switch für die aktiven Opcodes."""
    op_set = set(active_ops)
    lines: list[str] = ["switch (op) {"]
    if "AND" in op_set:
        lines.append("    case 1u:  out_o = (uint16_t)(a & b); break;")
    if "OR" in op_set:
        lines.append("    case 2u:  out_o = (uint16_t)(a | b); break;")
    if "XOR" in op_set:
        lines.append("    case 3u:  out_o = (uint16_t)(a ^ b); break;")
    if "ADD" in op_set:
        lines.append("    case 4u:  out_o = (uint16_t)((uint32_t)a + (uint32_t)b); break;")
    if "SHL" in op_set:
        lines.append("    case 5u:  out_o = (uint16_t)((uint32_t)a << sh); break;")
    if "SHR" in op_set:
        lines.append("    case 6u:  out_o = (uint16_t)((uint32_t)a >> sh); break;")
    if "ROL" in op_set:
        lines.append(
            "    case 7u:  out_o = (uint16_t)(((uint32_t)a << sh) | ((uint32_t)a >> inv_sh)); break;"
        )
    if "ROR" in op_set:
        lines.append(
            "    case 8u:  out_o = (uint16_t)(((uint32_t)a >> sh) | ((uint32_t)a << inv_sh)); break;"
        )
    if "SET_ONE" in op_set:
        lines.append("    case 9u:  out_o = 1u; break;")
    if "COND_NZ" in op_set:
        lines.append("    case 10u: out_c = (uint8_t)(a != 0u); break;")
    if "COND_EQ" in op_set:
        lines.append("    case 11u: out_c = (uint8_t)(a == b); break;")
    if "COND_LT" in op_set:
        lines.append("    case 12u: out_c = (uint8_t)(a < b); break;")
    if "SELECT" in op_set:
        lines.append("    case 13u: out_o = c_prev ? a : b; break;")
    if "JUMP" in op_set:
        lines.append("    case 14u:")
        lines.append("        if (use_pc && c_prev) {")
        lines.append(
            f"            int32_t npc = ((int32_t)pc_cur + (int32_t)(int16_t)a) % {mod_len};"
        )
        lines.append(f"            if (npc < 0) npc += {mod_len};")
        lines.append("            out_pc = (uint16_t)npc;")
        lines.append("        }")
        lines.append("        break;")
    if "MOD" in op_set:
        lines.append("    case 15u:")
        lines.append("        if (use_pc && c_prev) {")
        lines.append(f"            out_mod = (uint16_t)((uint32_t)a % {num_mods}u);")
        lines.append("            out_pc = 0u;")
        lines.append("        }")
        lines.append("        break;")
    lines.append("    default: break;")
    lines.append("}")
    return "\n    ".join(lines)


def export_to_c99(
    name: str,
    genome: np.ndarray,
    topology: Topology,
    num_layers: int = 1,
    coupling_mode: str = "opcode",
    ticks: int = 6,
    out_cell: int = 0,
    o_init: np.ndarray | None = None,
    certificate_summary: str = "",
    isa_bits: int = 12,
) -> str:
    """Exportiert ein ProveNet-Gehirn in abhängigkeitsfreies C99 (integer-only, zero FPU/malloc)."""
    ident = _sanitize_c_ident(name)
    upper = ident.upper()
    g_arr, num_mods, mod_len, is_per_cell = _unpack_genome(
        genome, topology, num_layers, coupling_mode, isa_bits=isa_bits
    )
    n_cells = topology.num_cells
    n_nbr = 6 if isa_bits == 12 else 12
    n_chan = 8 if isa_bits == 12 else 16
    nbrs = topology.neighbor_table_6 if isa_bits == 12 else topology.neighbor_table_12
    hex_digits = 3 if isa_bits == 12 else 4
    active_ops = analyze_active_opcodes(
        g_arr, num_layers=num_layers, coupling_mode=coupling_mode, isa_bits=isa_bits
    )
    needs_shift = bool(set(active_ops) & _SHIFT_OPS)
    needs_jump_or_mod = bool({"JUMP", "MOD"} & set(active_ops))

    if o_init is not None:
        oi = np.asarray(o_init, dtype=np.uint16)
        if oi.shape != (num_layers, n_cells):
            raise ValueError(f"Expected o_init shape ({num_layers}, {n_cells}), got {oi.shape}")

    nbr_rows = ",\n    ".join(
        "{" + ", ".join(f"{int(v)}u" for v in nbrs[c]) + "}" for c in range(n_cells)
    )

    if coupling_mode == "modulative":
        rom_blocks = []
        for l_i in range(num_layers):
            m_rows = ",\n        ".join(
                "{" + ", ".join(f"0x{int(g_arr[l_i, m_i, p]):0{hex_digits}X}u" for p in range(mod_len)) + "}"
                for m_i in range(num_mods)
            )
            rom_blocks.append("    {\n        " + m_rows + "\n    }")
        rom_decl = (
            f"static const uint16_t {ident}_rom[{num_layers}][{num_mods}][{mod_len}] = {{\n"
            + ",\n".join(rom_blocks)
            + "\n};"
        )
    elif is_per_cell:
        c_blocks = []
        for c_i in range(n_cells):
            m_rows = ",\n        ".join(
                "{" + ", ".join(f"0x{int(g_arr[c_i, m_i, p]):0{hex_digits}X}u" for p in range(mod_len)) + "}"
                for m_i in range(num_mods)
            )
            c_blocks.append("    {\n        " + m_rows + "\n    }")
        rom_decl = (
            f"static const uint16_t {ident}_rom[{n_cells}][{num_mods}][{mod_len}] = {{\n"
            + ",\n".join(c_blocks)
            + "\n};"
        )
    else:
        m_rows = ",\n    ".join(
            "{" + ", ".join(f"0x{int(g_arr[m_i, p]):0{hex_digits}X}u" for p in range(mod_len)) + "}"
            for m_i in range(num_mods)
        )
        rom_decl = (
            f"static const uint16_t {ident}_rom[{num_mods}][{mod_len}] = {{\n    "
            + m_rows
            + "\n};"
        )

    if o_init is not None:
        oi_rows = ",\n    ".join(
            "{" + ", ".join(f"0x{int(oi[l_i, c_i]):04X}u" for c_i in range(n_cells)) + "}"
            for l_i in range(num_layers)
        )
        o_init_decl = (
            f"static const uint16_t {ident}_o_init[{num_layers}][{n_cells}] = {{\n    "
            + oi_rows
            + "\n};\n\n"
        )
        reset_o_stmt = f"            st->o[m][c] = {ident}_o_init[m][c];"
    else:
        o_init_decl = ""
        reset_o_stmt = "            st->o[m][c] = 0u;"

    needs_rot = bool(set(active_ops) & {"ROL", "ROR"})
    shift_decls = ""
    if needs_shift:
        shift_decls = "    const uint32_t sh = (uint32_t)(b & 0x0Fu);\n"
        if needs_rot:
            shift_decls += "    const uint32_t inv_sh = (16u - sh) & 0x0Fu;\n"
    suppress_pc = "" if needs_jump_or_mod else "    (void)pc_cur;\n    (void)use_pc;\n"

    if coupling_mode == "modulative":
        fetch_block = (
            f"            const uint8_t use_pc = 1u;\n"
            f"            const uint16_t pc_cur = st->pc[m][c];\n"
            f"            const uint16_t mod_cur = (uint16_t)((m == ({upper}_LAYERS - 1u)) "
            f"? st->mod[m][c] : (uint16_t)(st->o[m + 1u][c] % {upper}_NUM_MODS));\n"
            f"            const uint16_t instr = {ident}_rom[m][mod_cur][pc_cur];"
        )
        pc_commit = (
            f"                st->pc[m][c] = nxt_pc[m][c];\n"
            f"                st->mod[m][c] = nxt_mod[m][c];"
        )
    else:
        rom_fetch = (
            f"{ident}_rom[c][mod_cur][pc_cur]"
            if is_per_cell
            else f"{ident}_rom[mod_cur][pc_cur]"
        )
        fetch_block = (
            f"            const uint8_t is_top = (uint8_t)(m == ({upper}_LAYERS - 1u));\n"
            f"            const uint8_t use_pc = is_top;\n"
            f"            const uint16_t pc_cur = st->pc[m][c];\n"
            f"            const uint16_t mod_cur = st->mod[m][c];\n"
            f"            const uint16_t instr = is_top ? {rom_fetch} : st->o[m + 1u][c];"
        )
        pc_commit = (
            f"                if (m == ({upper}_LAYERS - 1u)) {{\n"
            f"                    st->pc[m][c] = nxt_pc[m][c];\n"
            f"                    st->mod[m][c] = nxt_mod[m][c];\n"
            f"                }}"
        )

    switch_code = _c_switch_body(active_ops, mod_len, num_mods)
    cert_line = f"/* Certificate: {certificate_summary} */\n" if certificate_summary else ""
    active_ops_str = ", ".join(active_ops) if active_ops else "NOP"

    if isa_bits == 12:
        decode_block = (
            "    const uint16_t w = instr & 0x0FFFu;\n"
            "    const uint16_t op = w & 0x0Fu;\n"
            "    const uint16_t src_a = (w >> 4u) & 0x07u;\n"
            "    const uint16_t neg_a = (w >> 7u) & 0x01u;\n"
            "    const uint16_t src_b = (w >> 8u) & 0x07u;\n"
            "    const uint16_t neg_b = (w >> 11u) & 0x01u;"
        )
        extra_chans = ""
    else:
        decode_block = (
            "    const uint16_t w = instr & 0x3FFFu;\n"
            "    const uint16_t op = w & 0x0Fu;\n"
            "    const uint16_t src_a = (w >> 4u) & 0x0Fu;\n"
            "    const uint16_t neg_a = (w >> 8u) & 0x01u;\n"
            "    const uint16_t src_b = (w >> 9u) & 0x0Fu;\n"
            "    const uint16_t neg_b = (w >> 13u) & 0x01u;"
        )
        extra_chans = "    chans[14] = o_prev;\n    chans[15] = i_down;\n"

    return f"""/* Auto-generated by ProveNet src/export.py (C99 Integer-Only, Zero FPU / Zero Malloc) */
/* Kernel: {ident} | ISA: {isa_bits}-bit | Layers: {num_layers} | Mode: {coupling_mode} | Ticks: {ticks} | Active Opcodes: {active_ops_str} */
{cert_line}#include <stdint.h>

#define {upper}_LAYERS   {num_layers}u
#define {upper}_CELLS    {n_cells}u
#define {upper}_NUM_MODS {num_mods}u
#define {upper}_MOD_LEN  {mod_len}u
#define {upper}_TICKS    {ticks}u
#define {upper}_OUT_CELL {out_cell}u

typedef struct {{
    uint16_t o[{num_layers}][{n_cells}];
    uint8_t  cond[{num_layers}][{n_cells}];
    uint16_t pc[{num_layers}][{n_cells}];
    uint16_t mod[{num_layers}][{n_cells}];
}} {ident}_state_t;

static const uint16_t {ident}_nbrs[{n_cells}][{n_nbr}] = {{
    {nbr_rows}
}};

{rom_decl}

{o_init_decl}static void {ident}_exec_cell(
    uint16_t instr,
    uint16_t o_prev,
    uint8_t c_prev,
    uint16_t i_down,
    const uint16_t layer_o[{n_cells}],
    uint16_t cell_id,
    uint16_t pc_cur,
    uint16_t mod_cur,
    uint8_t use_pc,
    uint16_t *res_o,
    uint8_t *res_c,
    uint16_t *res_pc,
    uint16_t *res_mod
) {{
{decode_block}

    uint16_t chans[{n_chan}];
    chans[0] = o_prev;
    chans[1] = i_down;
    for (uint16_t nb = 0u; nb < {n_nbr}u; ++nb) {{
        chans[2u + nb] = layer_o[{ident}_nbrs[cell_id][nb]];
    }}
{extra_chans}

    uint16_t a = chans[src_a];
    uint16_t b = chans[src_b];
    if (neg_a) a = (uint16_t)(~a);
    if (neg_b) b = (uint16_t)(~b);
{shift_decls}
    uint16_t out_o = o_prev;
    uint8_t  out_c = c_prev;
    uint16_t out_pc = use_pc ? (uint16_t)((pc_cur + 1u) % {upper}_MOD_LEN) : pc_cur;
    uint16_t out_mod = mod_cur;

    (void)a;
    (void)b;
{suppress_pc}    {switch_code}

    *res_o = out_o;
    *res_c = out_c;
    *res_pc = out_pc;
    *res_mod = out_mod;
}}

void {ident}_reset({ident}_state_t *st) {{
    for (uint16_t m = 0u; m < {upper}_LAYERS; ++m) {{
        for (uint16_t c = 0u; c < {upper}_CELLS; ++c) {{
{reset_o_stmt}
            st->cond[m][c] = 0u;
            st->pc[m][c] = 0u;
            st->mod[m][c] = 0u;
        }}
    }}
}}

void {ident}_step({ident}_state_t *st, const uint16_t i_down_bottom[{n_cells}]) {{
    uint16_t nxt_o[{num_layers}][{n_cells}];
    uint8_t  nxt_c[{num_layers}][{n_cells}];
    uint16_t nxt_pc[{num_layers}][{n_cells}];
    uint16_t nxt_mod[{num_layers}][{n_cells}];

    for (uint16_t m = 0u; m < {upper}_LAYERS; ++m) {{
        const uint16_t *down_ptr = (m == 0u) ? i_down_bottom : st->o[m - 1u];
        for (uint16_t c = 0u; c < {upper}_CELLS; ++c) {{
{fetch_block}
            {ident}_exec_cell(
                instr,
                st->o[m][c],
                st->cond[m][c],
                down_ptr[c],
                st->o[m],
                c,
                pc_cur,
                mod_cur,
                use_pc,
                &nxt_o[m][c],
                &nxt_c[m][c],
                &nxt_pc[m][c],
                &nxt_mod[m][c]
            );
        }}
    }}

    for (uint16_t m = 0u; m < {upper}_LAYERS; ++m) {{
        for (uint16_t c = 0u; c < {upper}_CELLS; ++c) {{
            st->o[m][c] = nxt_o[m][c];
            st->cond[m][c] = nxt_c[m][c];
{pc_commit}
        }}
    }}
}}

uint16_t {ident}_run_ticks({ident}_state_t *st, const uint16_t i_down_bottom[{n_cells}], uint16_t ticks) {{
    for (uint16_t t = 0u; t < ticks; ++t) {{
        {ident}_step(st, i_down_bottom);
    }}
    return st->o[0][{upper}_OUT_CELL];
}}
"""


def export_to_verilog(
    name: str,
    genome: np.ndarray,
    topology: Topology,
    num_layers: int = 1,
    coupling_mode: str = "opcode",
    out_cell: int = 0,
    certificate_summary: str = "",
    isa_bits: int = 12,
) -> str:
    """Exportiert ein ProveNet-Gehirn in synthetisierbares Verilog-2001 (Zero Multiplier / Zero FPU)."""
    ident = _sanitize_c_ident(name)
    g_arr, num_mods, mod_len, is_per_cell = _unpack_genome(
        genome, topology, num_layers, coupling_mode, isa_bits=isa_bits
    )
    n_cells = topology.num_cells
    n_nbr = 6 if isa_bits == 12 else 12
    nbrs = topology.neighbor_table_6 if isa_bits == 12 else topology.neighbor_table_12
    rom_msb = isa_bits - 1
    hex_digits = 3 if isa_bits == 12 else 4
    active_ops = analyze_active_opcodes(
        g_arr, num_layers=num_layers, coupling_mode=coupling_mode, isa_bits=isa_bits
    )
    op_set = set(active_ops)

    # Kombinatorische Nachbartabellen- & ROM-Lookup-Funktionen (Verilog-2001 kompatibel)
    nbr_cases = []
    for c_i in range(n_cells):
        for nb_i in range(n_nbr):
            idx_key = c_i * n_nbr + nb_i
            nbr_cases.append(f"            {idx_key}: get_nbr_idx = {int(nbrs[c_i, nb_i])};")
    nbr_cases_str = "\n".join(nbr_cases)

    rom_cases = []
    if coupling_mode == "modulative":
        for l_i in range(num_layers):
            for m_i in range(num_mods):
                for p_i in range(mod_len):
                    w = int(g_arr[l_i, m_i, p_i])
                    if w != 0:
                        key = (l_i * num_mods + m_i) * mod_len + p_i
                        rom_cases.append(f"            {key}: rom_lookup = {isa_bits}'h{w:0{hex_digits}X};")
    elif is_per_cell:
        for c_i in range(n_cells):
            for m_i in range(num_mods):
                for p_i in range(mod_len):
                    w = int(g_arr[c_i, m_i, p_i])
                    if w != 0:
                        key = (c_i * num_mods + m_i) * mod_len + p_i
                        rom_cases.append(f"            {key}: rom_lookup = {isa_bits}'h{w:0{hex_digits}X};")
    else:
        for m_i in range(num_mods):
            for p_i in range(mod_len):
                w = int(g_arr[m_i, p_i])
                if w != 0:
                    key = m_i * mod_len + p_i
                    rom_cases.append(f"            {key}: rom_lookup = {isa_bits}'h{w:0{hex_digits}X};")
    rom_cases_str = "\n".join(rom_cases) if rom_cases else "            // all NOP"

    case_lines = []
    if "AND" in op_set:
        case_lines.append("                    4'd1:  v_out_o = v_a & v_b;")
    if "OR" in op_set:
        case_lines.append("                    4'd2:  v_out_o = v_a | v_b;")
    if "XOR" in op_set:
        case_lines.append("                    4'd3:  v_out_o = v_a ^ v_b;")
    if "ADD" in op_set:
        case_lines.append("                    4'd4:  v_out_o = v_a + v_b;")
    if "SHL" in op_set:
        case_lines.append("                    4'd5:  v_out_o = v_a << v_b[3:0];")
    if "SHR" in op_set:
        case_lines.append("                    4'd6:  v_out_o = v_a >> v_b[3:0];")
    if "ROL" in op_set:
        case_lines.append("                    4'd7:  begin v_dbl = {v_a, v_a} << v_b[3:0]; v_out_o = v_dbl[31:16]; end")
    if "ROR" in op_set:
        case_lines.append("                    4'd8:  begin v_dbl = {v_a, v_a} >> v_b[3:0]; v_out_o = v_dbl[15:0]; end")
    if "SET_ONE" in op_set:
        case_lines.append("                    4'd9:  v_out_o = 16'h0001;")
    if "COND_NZ" in op_set:
        case_lines.append("                    4'd10: v_out_c = (v_a != 16'd0);")
    if "COND_EQ" in op_set:
        case_lines.append("                    4'd11: v_out_c = (v_a == v_b);")
    if "COND_LT" in op_set:
        case_lines.append("                    4'd12: v_out_c = (v_a < v_b);")
    if "SELECT" in op_set:
        case_lines.append("                    4'd13: v_out_o = v_cond ? v_a : v_b;")
    if "JUMP" in op_set:
        case_lines.extend([
            "                    4'd14: if (v_cond) begin",
            f"                        v_jump_s = $signed(v_pc) + $signed(v_a);",
            f"                        v_out_pc = ((v_jump_s % {mod_len}) + {mod_len}) % {mod_len};",
            "                    end",
        ])
    if "MOD" in op_set:
        case_lines.extend([
            "                    4'd15: if (v_cond) begin",
            f"                        v_out_mod = v_a % {num_mods};",
            "                        v_out_pc = 0;",
            "                    end",
        ])
    case_str = "\n".join(case_lines)

    if coupling_mode == "modulative":
        rom_fetch_v = (
            f"v_mod_cur = (m == {num_layers - 1}) ? mod_reg[m * {n_cells} + c] : (o_reg[(m + 1) * {n_cells} + c] % {num_mods});\n"
            f"                v_instr = rom_lookup((m * {num_mods} + v_mod_cur) * {mod_len} + pc_reg[m * {n_cells} + c]);"
        )
        use_pc_cond = "1'b1"
    else:
        key_expr = (
            f"(c * {num_mods} + v_mod_cur) * {mod_len} + pc_reg[m * {n_cells} + c]"
            if is_per_cell
            else f"v_mod_cur * {mod_len} + pc_reg[m * {n_cells} + c]"
        )
        rom_fetch_v = (
            f"v_mod_cur = mod_reg[m * {n_cells} + c];\n"
            f"                v_instr = (m == {num_layers - 1}) ? rom_lookup({key_expr}) : o_reg[(m + 1) * {n_cells} + c][{rom_msb}:0];"
        )
        use_pc_cond = f"(m == {num_layers - 1})"

    total_slots = num_layers * n_cells
    cert_comment = f"// Certificate: {certificate_summary}\n" if certificate_summary else ""

    return f"""// Auto-generated by ProveNet src/export.py (Synthesizable Verilog-2001)
// Module: {ident} | Layers: {num_layers} | Cells/Layer: {n_cells} | Mode: {coupling_mode}
{cert_comment}`timescale 1ns / 1ps

module {ident} (
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   en,
    input  wire [{n_cells * 16 - 1}:0] i_down_flat,
    output wire [{n_cells * 16 - 1}:0] o_l0_flat,
    output wire [15:0]            out_word
);
    localparam integer LAYERS   = {num_layers};
    localparam integer CELLS    = {n_cells};
    localparam integer NUM_MODS = {num_mods};
    localparam integer MOD_LEN  = {mod_len};

    reg [15:0] o_reg    [0:{total_slots - 1}];
    reg        cond_reg [0:{total_slots - 1}];
    integer    pc_reg   [0:{total_slots - 1}];
    integer    mod_reg  [0:{total_slots - 1}];

    reg [15:0] nxt_o    [0:{total_slots - 1}];
    reg        nxt_cond [0:{total_slots - 1}];
    integer    nxt_pc   [0:{total_slots - 1}];
    integer    nxt_mod  [0:{total_slots - 1}];

    genvar gc;
    generate
        for (gc = 0; gc < CELLS; gc = gc + 1) begin : gen_out
            assign o_l0_flat[gc*16 +: 16] = o_reg[gc];
        end
    endgenerate
    assign out_word = o_reg[{out_cell}];

    function integer get_nbr_idx;
        input integer key;
        begin
            case (key)
{nbr_cases_str}
                default: get_nbr_idx = 0;
            endcase
        end
    endfunction

    function [{rom_msb}:0] rom_lookup;
        input integer addr;
        begin
            case (addr)
{rom_cases_str}
                default: rom_lookup = {isa_bits}'h0;
            endcase
        end
    endfunction

    integer m, c, idx;
    reg [{rom_msb}:0] v_instr;
    reg [3:0]  v_op;
    reg [{2 if isa_bits == 12 else 3}:0]  v_sa, v_sb;
    reg        v_na, v_nb, v_cond, v_out_c;
    reg [15:0] v_down, v_a, v_b, v_out_o;
    reg [31:0] v_dbl;
    integer    v_pc, v_mod_cur, v_out_pc, v_out_mod, v_jump_s;

    always @(*) begin
        for (m = 0; m < LAYERS; m = m + 1) begin
            for (c = 0; c < CELLS; c = c + 1) begin
                idx = m * CELLS + c;
                v_down = (m == 0) ? i_down_flat[c*16 +: 16] : o_reg[(m - 1) * CELLS + c];
                {rom_fetch_v}

                v_op = v_instr[3:0];
                v_sa = {'v_instr[6:4]' if isa_bits == 12 else 'v_instr[7:4]'};
                v_na = {'v_instr[7]' if isa_bits == 12 else 'v_instr[8]'};
                v_sb = {'v_instr[10:8]' if isa_bits == 12 else 'v_instr[12:9]'};
                v_nb = {'v_instr[11]' if isa_bits == 12 else 'v_instr[13]'};

                case (v_sa)
                    {3 if isa_bits == 12 else 4}'d0: v_a = o_reg[idx];
                    {3 if isa_bits == 12 else 4}'d1: v_a = v_down;
                    {"" if isa_bits == 12 else "4'd14: v_a = o_reg[idx];\n                    4'd15: v_a = v_down;\n                    "}default: v_a = o_reg[m * CELLS + get_nbr_idx(c * {n_nbr} + (v_sa - 2))];
                endcase
                case (v_sb)
                    {3 if isa_bits == 12 else 4}'d0: v_b = o_reg[idx];
                    {3 if isa_bits == 12 else 4}'d1: v_b = v_down;
                    {"" if isa_bits == 12 else "4'd14: v_b = o_reg[idx];\n                    4'd15: v_b = v_down;\n                    "}default: v_b = o_reg[m * CELLS + get_nbr_idx(c * {n_nbr} + (v_sb - 2))];
                endcase
                if (v_na) v_a = ~v_a;
                if (v_nb) v_b = ~v_b;

                v_cond    = cond_reg[idx];
                v_pc      = pc_reg[idx];
                v_out_o   = o_reg[idx];
                v_out_c   = v_cond;
                v_out_pc  = {use_pc_cond} ? ((v_pc + 1) % MOD_LEN) : v_pc;
                v_out_mod = v_mod_cur;
                v_dbl     = 32'd0;
                v_jump_s  = 0;

                case (v_op)
{case_str}
                    default: ;
                endcase

                nxt_o[idx]    = v_out_o;
                nxt_cond[idx] = v_out_c;
                nxt_pc[idx]   = v_out_pc;
                nxt_mod[idx]  = v_out_mod;
            end
        end
    end

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (k = 0; k < LAYERS * CELLS; k = k + 1) begin
                o_reg[k]    <= 16'h0000;
                cond_reg[k] <= 1'b0;
                pc_reg[k]   <= 0;
                mod_reg[k]  <= 0;
            end
        end else if (en) begin
            for (k = 0; k < LAYERS * CELLS; k = k + 1) begin
                o_reg[k]    <= nxt_o[k];
                cond_reg[k] <= nxt_cond[k];
                pc_reg[k]   <= nxt_pc[k];
                mod_reg[k]  <= nxt_mod[k];
            end
        end
    end
endmodule
"""


def export_verilog_testbench(
    name: str,
    topology: Topology,
    test_inputs: np.ndarray,
    expected_out_words: np.ndarray,
    ticks: int = 6,
) -> str:
    """Erzeugt eine selbstprüfende Verilog-2001 Testbench mit Golden-Referenzvektoren."""
    ident = _sanitize_c_ident(name)
    n_cells = topology.num_cells
    n_vec = min(16, int(test_inputs.shape[0]))
    vec_blocks = []
    for vi in range(n_vec):
        hex_chunks = "".join(f"{int(test_inputs[vi, c]):04X}" for c in range(n_cells - 1, -1, -1))
        exp_val = int(expected_out_words[vi]) & 0xFFFF
        vec_blocks.append(
            f"        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;\n"
            f"        i_down_flat = {n_cells * 16}'h{hex_chunks};\n"
            f"        repeat ({ticks}) @(posedge clk); #1;\n"
            f"        if (out_word !== 16'h{exp_val:04X}) begin\n"
            f"            $display(\"FAIL vec {vi}: got=%h exp={exp_val:04X}\", out_word);\n"
            f"            errors = errors + 1;\n"
            f"        end"
        )
    vecs_str = "\n".join(vec_blocks)

    return f"""// Auto-generated Golden-Vector Verilog Testbench for {ident}
`timescale 1ns / 1ps

module {ident}_tb;
    reg clk = 0;
    reg rst_n = 0;
    reg en = 0;
    reg [{n_cells * 16 - 1}:0] i_down_flat = 0;
    wire [{n_cells * 16 - 1}:0] o_l0_flat;
    wire [15:0] out_word;
    integer errors = 0;

    always #5 clk = ~clk;

    {ident} dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .i_down_flat(i_down_flat),
        .o_l0_flat(o_l0_flat),
        .out_word(out_word)
    );

    initial begin
{vecs_str}
        if (errors == 0)
            $display("PASS: {n_vec}/{n_vec} golden vectors matched bit-exact.");
        $finish;
    end
endmodule
"""


def measure_c_object_size(c_path: Path) -> dict[str, int]:
    """Kompiliert eine C99-Quelle mit `gcc -Os -c` und misst exakte Sektionsgrößen via `size -A`."""
    obj_path = c_path.with_suffix(".o")
    subprocess.run(
        ["gcc", "-Os", "-std=c99", "-Wall", "-Wextra", "-Werror", "-c", str(c_path), "-o", str(obj_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    proc = subprocess.run(
        ["size", "-A", str(obj_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    text_b = 0
    rodata_b = 0
    data_b = 0
    bss_b = 0
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        sec, sz = parts[0], int(parts[1])
        if sec == ".text":
            text_b += sz
        elif sec.startswith(".rdata") or sec.startswith(".rodata"):
            rodata_b += sz
        elif sec == ".data":
            data_b += sz
        elif sec == ".bss":
            bss_b += sz
    return {
        "text_bytes": text_b,
        "rodata_bytes": rodata_b,
        "data_bytes": data_b,
        "bss_bytes": bss_b,
        "flash_total_bytes": text_b + rodata_b + data_b,
    }


def _compute_python_reference_l0(
    genome: np.ndarray,
    topology: Topology,
    test_inputs: np.ndarray,
    num_layers: int,
    coupling_mode: str,
    ticks: int,
    stateful: bool,
    o_init: np.ndarray | None,
    isa_bits: int = 12,
) -> np.ndarray:
    g_arr, num_mods, mod_len, is_per_cell = _unpack_genome(
        genome, topology, num_layers, coupling_mode, isa_bits=isa_bits
    )
    n_cells = topology.num_cells
    kwargs: dict[str, Any] = {
        "topology": topology,
        "num_layers": num_layers,
        "autonomous_top": True,
        "num_mods": num_mods,
        "mod_len": mod_len,
        "init_mode": "zero",
        "coupling_mode": coupling_mode,
        "isa_bits": isa_bits,
    }
    if coupling_mode == "modulative":
        kwargs["layer_genomes"] = g_arr
    elif not is_per_cell:
        kwargs["shared_genome"] = g_arr
    stack = LayerStack(**kwargs)
    if coupling_mode == "opcode" and is_per_cell:
        assert stack.memory is not None
        stack.memory[:] = g_arr

    def _reset_stack() -> None:
        if o_init is not None:
            stack.o[:] = o_init
        else:
            stack.o.fill(0)
        stack.cond.fill(False)
        if stack.pc is not None:
            stack.pc.fill(0)
        if stack.mod is not None:
            stack.mod.fill(0)
        if stack.layer_pc is not None:
            stack.layer_pc.fill(0)
        if stack.layer_mod is not None:
            stack.layer_mod.fill(0)

    _reset_stack()
    n_vec = int(test_inputs.shape[0])
    out = np.empty((n_vec, n_cells), dtype=np.uint16)
    for vi in range(n_vec):
        if not stateful:
            _reset_stack()
        inp = np.asarray(test_inputs[vi], dtype=np.uint16)
        for _ in range(ticks):
            stack.step(i_down_bottom=inp)
        out[vi] = stack.o[0]
    return out


def compile_and_verify_c99(
    c_source: str,
    name: str,
    genome: np.ndarray,
    topology: Topology,
    test_inputs: np.ndarray,
    num_layers: int = 1,
    coupling_mode: str = "opcode",
    ticks: int = 6,
    stateful: bool = False,
    o_init: np.ndarray | None = None,
    bench_iters: int = 200_000,
    out_dir: Path | None = None,
    isa_bits: int = 12,
) -> dict[str, Any]:
    """Kompiliert C99-Code via GCC, prüft Bit-Exaktheit gegen `LayerStack` & misst Inferenzzeit."""
    ident = _sanitize_c_ident(name)
    n_cells = topology.num_cells
    n_vec = int(test_inputs.shape[0])
    py_ref = _compute_python_reference_l0(
        genome, topology, test_inputs, num_layers, coupling_mode, ticks, stateful, o_init, isa_bits=isa_bits
    )

    in_rows = ",\n    ".join(
        "{" + ", ".join(f"0x{int(test_inputs[vi, c]):04X}u" for c in range(n_cells)) + "}"
        for vi in range(n_vec)
    )
    ref_rows = ",\n    ".join(
        "{" + ", ".join(f"0x{int(py_ref[vi, c]):04X}u" for c in range(n_cells)) + "}"
        for vi in range(n_vec)
    )

    reset_loop = f"        {ident}_reset(&st);\n" if not stateful else ""
    timer_header = "#include <windows.h>\n" if os.name == "nt" else "#include <time.h>\n"
    if os.name == "nt":
        bench_code = f"""
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    {ident}_reset(&st);
    volatile uint32_t sink = 0u;
    QueryPerformanceCounter(&t0);
    for (int it = 0; it < {bench_iters}; ++it) {{
{reset_loop}        sink += {ident}_run_ticks(&st, TESTS[it % {n_vec}], {ticks}u);
    }}
    QueryPerformanceCounter(&t1);
    double elapsed_ns = ((double)(t1.QuadPart - t0.QuadPart) * 1e9) / (double)freq.QuadPart;
"""
    else:
        bench_code = f"""
    struct timespec t0, t1;
    {ident}_reset(&st);
    volatile uint32_t sink = 0u;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < {bench_iters}; ++it) {{
{reset_loop}        sink += {ident}_run_ticks(&st, TESTS[it % {n_vec}], {ticks}u);
    }}
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ns = ((double)(t1.tv_sec - t0.tv_sec) * 1e9) + (double)(t1.tv_nsec - t0.tv_nsec);
"""

    driver_src = f"""#include <stdio.h>
#include <stdint.h>
{timer_header}
#include "{ident}.c"

static const uint16_t TESTS[{n_vec}][{n_cells}] = {{
    {in_rows}
}};
static const uint16_t EXP_L0[{n_vec}][{n_cells}] = {{
    {ref_rows}
}};

int main(void) {{
    {ident}_state_t st;
    {ident}_reset(&st);
    uint32_t mismatches = 0u;
    for (int vi = 0; vi < {n_vec}; ++vi) {{
{reset_loop}        (void){ident}_run_ticks(&st, TESTS[vi], {ticks}u);
        for (int c = 0; c < {n_cells}; ++c) {{
            if (st.o[0][c] != EXP_L0[vi][c]) {{
                ++mismatches;
            }}
        }}
    }}
{bench_code}
    printf("MISMATCHES=%u NS_PER_CALL=%.3f SINK=%u\\n",
           mismatches, elapsed_ns / (double){bench_iters}, (unsigned)sink);
    return mismatches == 0u ? 0 : 2;
}}
"""

    def _run_in(work_dir: Path) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        c_path = work_dir / f"{ident}.c"
        drv_path = work_dir / f"{ident}_drv.c"
        exe_path = work_dir / f"{ident}_drv.exe"
        c_path.write_text(c_source, encoding="utf-8")
        drv_path.write_text(driver_src, encoding="utf-8")
        sz_info = measure_c_object_size(c_path)
        subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", str(drv_path), "-o", str(exe_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        run_proc = subprocess.run([str(exe_path)], check=True, capture_output=True, text=True)
        m = re.search(r"MISMATCHES=(\d+)\s+NS_PER_CALL=([0-9.]+)", run_proc.stdout)
        if not m:
            raise RuntimeError(f"Unexpected driver output: {run_proc.stdout!r}")
        return {
            "mismatches": int(m.group(1)),
            "vectors_checked": n_vec,
            "ns_per_step": float(m.group(2)),
            **sz_info,
        }

    if out_dir is not None:
        return _run_in(out_dir)
    with tempfile.TemporaryDirectory() as tmp_d:
        return _run_in(Path(tmp_d))


def export_mlp_baseline_c99(
    name: str,
    in_dim: int,
    hidden_dims: tuple[int, ...],
    weights: np.ndarray,
    max_force: float = 15.0,
) -> str:
    """Exportiert ein fp32-tanh-MLP (`src/robot_control.py` Parität) nach Bare-Metal C99."""
    ident = _sanitize_c_ident(name)
    w_arr = np.asarray(weights, dtype=np.float32)
    dims = [int(in_dim), *[int(h) for h in hidden_dims], 1]
    pos = 0
    layer_decls: list[str] = []
    forward_blocks: list[str] = []

    def _c_float(val: float) -> str:
        s = f"{float(val):.8g}"
        return (s + "f") if ("." in s or "e" in s or "E" in s) else (s + ".0f")

    for l_idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        w_sz = d_in * d_out
        w_mat = w_arr[pos : pos + w_sz].reshape(d_in, d_out)
        pos += w_sz
        b_vec = w_arr[pos : pos + d_out]
        pos += d_out

        w_rows = ",\n    ".join(
            "{" + ", ".join(_c_float(float(w_mat[i, j])) for j in range(d_out)) + "}"
            for i in range(d_in)
        )
        b_vals = ", ".join(_c_float(float(b_vec[j])) for j in range(d_out))
        layer_decls.append(f"static const float {ident}_W{l_idx}[{d_in}][{d_out}] = {{\n    {w_rows}\n}};")
        layer_decls.append(f"static const float {ident}_B{l_idx}[{d_out}] = {{{b_vals}}};")

        in_var = "x" if l_idx == 0 else f"h{l_idx}"
        out_var = f"h{l_idx + 1}"
        forward_blocks.append(
            f"    float {out_var}[{d_out}];\n"
            f"    for (int j = 0; j < {d_out}; ++j) {{\n"
            f"        float acc = {ident}_B{l_idx}[j];\n"
            f"        for (int i = 0; i < {d_in}; ++i) acc += {in_var}[i] * {ident}_W{l_idx}[i][j];\n"
            f"        {out_var}[j] = tanhf(acc);\n"
            f"    }}"
        )

    last_h = f"h{len(dims) - 1}"
    return f"""/* Bare-Metal C99 FP32 MLP Baseline ({dims}) for ProveNet Comparison */
#include <math.h>

{chr(10).join(layer_decls)}

float {ident}_infer(const float x[{in_dim}]) {{
{chr(10).join(forward_blocks)}
    return {_c_float(float(max_force))} * {last_h}[0];
}}
"""


def benchmark_mlp_c99(
    name: str,
    in_dim: int,
    hidden_dims: tuple[int, ...],
    weights: np.ndarray,
    out_dir: Path | None = None,
    bench_iters: int = 200_000,
) -> dict[str, Any]:
    """Kompiliert C99-FP32-MLP mit GCC (`-Os` Größe + `-O2` Inferenz-Latenz)."""
    ident = _sanitize_c_ident(name)
    c_src = export_mlp_baseline_c99(ident, in_dim, hidden_dims, weights)
    timer_hdr = "#include <windows.h>\n" if os.name == "nt" else "#include <time.h>\n"
    if os.name == "nt":
        bench_code = f"""
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    volatile float sink = 0.0f;
    QueryPerformanceCounter(&t0);
    for (int it = 0; it < {bench_iters}; ++it) {{
        float xi = 0.1f + 0.001f * (float)(it & 63);
        float x[{in_dim}];
        for (int k = 0; k < {in_dim}; ++k) {{
            x[k] = (k & 1) ? -xi / (float)(1 << k) : xi / (float)(1 << k);
        }}
        sink += {ident}_infer(x);
    }}
    QueryPerformanceCounter(&t1);
    double elapsed_ns = ((double)(t1.QuadPart - t0.QuadPart) * 1e9) / (double)freq.QuadPart;
"""
    else:
        bench_code = f"""
    struct timespec t0, t1;
    volatile float sink = 0.0f;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < {bench_iters}; ++it) {{
        float xi = 0.1f + 0.001f * (float)(it & 63);
        float x[{in_dim}];
        for (int k = 0; k < {in_dim}; ++k) {{
            x[k] = (k & 1) ? -xi / (float)(1 << k) : xi / (float)(1 << k);
        }}
        sink += {ident}_infer(x);
    }}
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ns = ((double)(t1.tv_sec - t0.tv_sec) * 1e9) + (double)(t1.tv_nsec - t0.tv_nsec);
"""

    drv = f"""#include <stdio.h>
{timer_hdr}
#include "{ident}.c"

int main(void) {{
{bench_code}
    printf("NS_PER_CALL=%.3f SINK=%.3f\\n", elapsed_ns / (double){bench_iters}, (double)sink);
    return 0;
}}
"""

    def _run_in(work_dir: Path) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        c_path = work_dir / f"{ident}.c"
        drv_path = work_dir / f"{ident}_drv.c"
        exe_path = work_dir / f"{ident}_drv.exe"
        c_path.write_text(c_src, encoding="utf-8")
        drv_path.write_text(drv, encoding="utf-8")
        sz_info = measure_c_object_size(c_path)
        subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", str(drv_path), "-lm", "-o", str(exe_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        run_proc = subprocess.run([str(exe_path)], check=True, capture_output=True, text=True)
        m = re.search(r"NS_PER_CALL=([0-9.]+)", run_proc.stdout)
        if not m:
            raise RuntimeError(f"Unexpected MLP benchmark output: {run_proc.stdout!r}")
        return {"ns_per_step": float(m.group(1)), **sz_info}

    if out_dir is not None:
        return _run_in(out_dir)
    with tempfile.TemporaryDirectory() as tmp_d:
        return _run_in(Path(tmp_d))
