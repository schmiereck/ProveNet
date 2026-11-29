"""Mechanistische Sezierungs-Werkzeuge (Ablation, Pruning, Tick-Trace) für zelluläre Gehirne."""

from __future__ import annotations

import numpy as np

from src.isa import disassemble_instruction
from src.ladder_tasks import DEFAULT_BASE_TOPO
from src.stack import LayerStack
from src.topology import BatchedTopology, Topology


def build_exhaustive_sum2_eq() -> tuple[np.ndarray, np.ndarray]:
    """Erzeugt alle 15 x 15 x 29 = 6.525 Tripel (w0, w1, T) von sum2_eq."""
    rows: list[list[int]] = []
    labels: list[int] = []
    for w0 in range(1, 16):
        for w1 in range(1, 16):
            s = w0 + w1
            for t in range(2, 31):
                rows.append([w0, w1, t])
                labels.append(1 if s == t else 0)
    return np.array(rows, dtype=np.uint16), np.array(labels, dtype=np.uint16)


def _prepare_memory(
    genome: np.ndarray, n_cells: int, batch_size: int
) -> tuple[int, int, np.ndarray]:
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    if g.ndim == 2:
        num_mods, mod_len = g.shape
        mem = np.broadcast_to(
            g[None, :, :], (batch_size * n_cells, num_mods, mod_len)
        ).copy()
        return num_mods, mod_len, mem
    if g.ndim == 3:
        c, num_mods, mod_len = g.shape
        if c != n_cells:
            raise ValueError(f"Expected {n_cells} cells in genome, got {c}")
        mem = np.tile(g, (batch_size, 1, 1))
        return num_mods, mod_len, mem
    raise ValueError(f"Expected 2D or 3D genome, got shape {g.shape}")


def run_brain(
    genome: np.ndarray,
    x_data: np.ndarray,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    num_layers: int = 1,
    ticks: int = 12,
    silenced_cells: tuple[int, ...] = (),
    record_per_tick_preds: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Führt ein Zell-Gehirn deterministisch aus, optional mit Läsion stillgelegter Zellen."""
    batch_size = int(x_data.shape[0])
    n_cells = base_topo.num_cells
    num_mods, mod_len, mem = _prepare_memory(genome, n_cells, batch_size)

    btopo = BatchedTopology(base_topo, batch_size)
    stack = LayerStack(
        topology=btopo,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        rng=np.random.default_rng(0),
    )
    stack.memory = mem

    o_base = np.random.default_rng(777).integers(
        1, 65536, size=(num_layers, n_cells), dtype=np.uint16
    )
    stack.o = np.tile(o_base, (1, batch_size))

    sil_idx: np.ndarray | None = None
    if silenced_cells:
        sil_arr = np.asarray(silenced_cells, dtype=np.intp)
        sil_idx = (
            np.arange(batch_size, dtype=np.intp)[:, None] * n_cells + sil_arr[None, :]
        ).ravel()
        stack.o[:, sil_idx] = np.uint16(0)
        stack.cond[:, sil_idx] = False

    i_base = np.zeros((batch_size, n_cells), dtype=np.uint16)
    i_base[:, : x_data.shape[1]] = x_data
    i_flat = i_base.ravel()

    out_idx = np.arange(batch_size, dtype=np.intp) * n_cells + (n_cells - 1)
    tick_preds = (
        np.empty((ticks, batch_size), dtype=np.uint16)
        if record_per_tick_preds
        else None
    )

    for tick in range(ticks):
        stack.step(i_down_bottom=i_flat)
        if sil_idx is not None:
            stack.o[:, sil_idx] = np.uint16(0)
            stack.cond[:, sil_idx] = False
        if tick_preds is not None:
            tick_preds[tick] = stack.o[0, out_idx] & np.uint16(1)

    final_preds = (stack.o[0, out_idx] & np.uint16(1)).copy()
    return final_preds, tick_preds


def ablate_cells(
    genome: np.ndarray,
    x_data: np.ndarray,
    y_data: np.ndarray,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    num_layers: int = 1,
    ticks: int = 12,
) -> list[dict[str, object]]:
    """Misst für jede Zelle ROM-NOP-Knockout und vollständige Stummschaltung."""
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    if g.ndim != 3:
        raise ValueError(f"ablate_cells requires 3D heterogeneous genome, got {g.shape}")
    n_cells = base_topo.num_cells
    if g.shape[0] != n_cells:
        raise ValueError(f"Expected {n_cells} cells, got {g.shape[0]}")

    o_base = np.random.default_rng(777).integers(
        1, 65536, size=(num_layers, n_cells), dtype=np.uint16
    )
    base_preds, _ = run_brain(g, x_data, base_topo, num_layers, ticks)
    rows: list[dict[str, object]] = []

    for c in range(n_cells):
        g_nop = g.copy()
        g_nop[c, :, :] = np.uint16(0)
        nop_preds, _ = run_brain(g_nop, x_data, base_topo, num_layers, ticks)
        nop_acc = float(np.mean(nop_preds == y_data))
        nop_diff = float(np.mean(nop_preds != base_preds))

        sil_preds, _ = run_brain(
            g, x_data, base_topo, num_layers, ticks, silenced_cells=(c,)
        )
        sil_acc = float(np.mean(sil_preds == y_data))
        sil_diff = float(np.mean(sil_preds != base_preds))

        if nop_diff > 0.0:
            role = "active_compute"
        elif sil_diff > 0.0:
            role = "const_anchor"
        else:
            role = "unused"

        rows.append(
            {
                "cell": c,
                "role": role,
                "nop_acc": nop_acc,
                "nop_diff": nop_diff,
                "sil_acc": sil_acc,
                "sil_diff": sil_diff,
                "o_init": int(o_base[0, c]),
            }
        )
    return rows


def prune_genome_exact(
    genome: np.ndarray,
    x_data: np.ndarray,
    cell_roles: list[str] | None = None,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    num_layers: int = 1,
    ticks: int = 12,
) -> tuple[np.ndarray, int]:
    """Entfernt alle Befehle (setzt auf Op.NOP = 0), ohne die Ausgaben bitgenau zu ändern."""
    pruned = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    base_preds, _ = run_brain(pruned, x_data, base_topo, num_layers, ticks)

    if cell_roles is not None and pruned.ndim == 3:
        for c, role in enumerate(cell_roles):
            if role in ("unused", "const_anchor") and np.any(pruned[c] != 0):
                backup = pruned[c].copy()
                pruned[c, :, :] = np.uint16(0)
                test_preds, _ = run_brain(pruned, x_data, base_topo, num_layers, ticks)
                if not np.array_equal(test_preds, base_preds):
                    pruned[c] = backup

    for idx in np.ndindex(pruned.shape):
        old_word = int(pruned[idx])
        if old_word == 0:
            continue
        pruned[idx] = np.uint16(0)
        test_preds, _ = run_brain(pruned, x_data, base_topo, num_layers, ticks)
        if not np.array_equal(test_preds, base_preds):
            pruned[idx] = np.uint16(old_word)

    return pruned, int(np.count_nonzero(pruned))


def trace_instance(
    genome: np.ndarray,
    x_row: np.ndarray,
    cells: tuple[int, ...],
    base_topo: Topology = DEFAULT_BASE_TOPO,
    num_layers: int = 1,
    ticks: int = 12,
) -> list[dict[str, object]]:
    """Protokolliert Takt für Takt PC, Modul, Befehl, Ausgang o und cond gewählter Zellen."""
    n_cells = base_topo.num_cells
    num_mods, mod_len, mem = _prepare_memory(genome, n_cells, batch_size=1)
    stack = LayerStack(
        topology=base_topo,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        rng=np.random.default_rng(0),
    )
    stack.memory = mem
    stack.o = np.random.default_rng(777).integers(
        1, 65536, size=(num_layers, n_cells), dtype=np.uint16
    )

    i_down = np.zeros(n_cells, dtype=np.uint16)
    i_down[: x_row.shape[0]] = x_row

    trace: list[dict[str, object]] = []
    assert stack.pc is not None and stack.mod is not None and stack.memory is not None

    for tick in range(1, ticks + 1):
        snap_pc = {c: int(stack.pc[c]) for c in cells}
        snap_mod = {c: int(stack.mod[c]) for c in cells}
        snap_instr = {
            c: disassemble_instruction(
                int(stack.memory[c, snap_mod[c], snap_pc[c]])
            )
            for c in cells
        }
        stack.step(i_down_bottom=i_down)
        cell_entries: dict[int, dict[str, object]] = {}
        for c in cells:
            cell_entries[c] = {
                "pc_in": snap_pc[c],
                "mod_in": snap_mod[c],
                "instr_str": snap_instr[c],
                "o_out": int(stack.o[0, c]),
                "cond_out": bool(stack.cond[0, c]),
            }
        trace.append({"tick": tick, "cells": cell_entries})

    return trace
