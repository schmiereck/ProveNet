"""Mechanistische Sezierungs-Werkzeuge (Ablation, Pruning, Tick-Trace) für zelluläre Gehirne."""

from __future__ import annotations

import numpy as np

from src.board_games import encode_canonical_grid, get_game_spec, select_genome_move
from src.coevolution import BatchedArenaEvaluator
from src.isa import disassemble_instruction
from src.ladder_tasks import DEFAULT_BASE_TOPO
from src.mini_world import WorldBatch, _compute_sensors, _step_physics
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


def build_custom_tmaze_batch(
    start_rows: tuple[int, ...] = (5, 6, 7),
    max_steps: int = 26,
) -> WorldBatch:
    """Erzeugt deterministische T-Maze-Episoden für beliebige Korridor-Längen."""
    if not start_rows:
        raise ValueError("start_rows must be non-empty")
    h = max(9, max(int(sr) for sr in start_rows) + 2)
    w = 9
    b = 2 * len(start_rows)

    walls = np.ones((b, h, w), dtype=np.bool_)
    start_pos = np.empty((b, 2), dtype=np.int32)
    start_heading = np.zeros(b, dtype=np.int32)
    goals = np.empty((b, 1, 2), dtype=np.int32)
    wrong_goals = np.empty((b, 2), dtype=np.int32)
    cue_values = np.empty(b, dtype=np.uint16)

    for idx_sr, sr in enumerate(start_rows):
        for offset, (goal_rc, wrong_rc, cue_val) in enumerate(
            (((1, 1), (1, 7), 1), ((1, 7), (1, 1), 255))
        ):
            ep_i = 2 * idx_sr + offset
            start_pos[ep_i] = (int(sr), 4)
            walls[ep_i, 1 : int(sr) + 1, 4] = False
            walls[ep_i, 1, 1:8] = False
            goals[ep_i, 0] = goal_rc
            wrong_goals[ep_i] = wrong_rc
            cue_values[ep_i] = np.uint16(cue_val)

    return WorldBatch(
        task_name="tmaze_mem",
        height=h,
        width=w,
        max_steps=int(max_steps),
        walls=walls,
        start_pos=start_pos,
        start_heading=start_heading,
        goals=goals,
        wrong_goals=wrong_goals,
        cue_values=cue_values,
    )


def _make_single_world_stack(
    genome: np.ndarray,
    base_topo: Topology,
    num_layers: int,
) -> LayerStack:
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
    return stack


def _sub_batch_at(batch: WorldBatch, ep_idx: int) -> WorldBatch:
    return WorldBatch(
        task_name=batch.task_name,
        height=batch.height,
        width=batch.width,
        max_steps=batch.max_steps,
        walls=batch.walls[ep_idx : ep_idx + 1],
        start_pos=batch.start_pos[ep_idx : ep_idx + 1],
        start_heading=batch.start_heading[ep_idx : ep_idx + 1],
        goals=batch.goals[ep_idx : ep_idx + 1],
        wrong_goals=batch.wrong_goals[ep_idx : ep_idx + 1],
        cue_values=batch.cue_values[ep_idx : ep_idx + 1],
    )


def rollout_world_trace(
    genome: np.ndarray,
    batch: WorldBatch,
    ep_idx: int,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    num_layers: int = 1,
    ticks_per_step: int = 3,
) -> list[dict[str, object]]:
    """Protokolliert jeden Weltschritt inklusive komplettem Gehirnzustand (o, cond, pc, mod)."""
    sub_batch = _sub_batch_at(batch, ep_idx)
    stack = _make_single_world_stack(genome, base_topo, num_layers)
    n_cells = base_topo.num_cells

    r = sub_batch.start_pos[:, 0].copy()
    c_pos = sub_batch.start_pos[:, 1].copy()
    heading = sub_batch.start_heading.copy()
    done = np.zeros(1, dtype=np.bool_)
    stage = np.zeros(1, dtype=np.intp)
    foods = np.zeros(1, dtype=np.int32)
    init_dist = np.abs(r - sub_batch.goals[0, 0, 0]) + np.abs(
        c_pos - sub_batch.goals[0, 0, 1]
    )
    min_dist = init_dist.copy()
    min_row = r.copy()
    hit_right = np.zeros(1, dtype=np.bool_)
    hit_wrong = np.zeros(1, dtype=np.bool_)
    steps_left = np.zeros(1, dtype=np.int32)
    idx0 = np.zeros(1, dtype=np.intp)

    i_down = np.zeros(n_cells, dtype=np.uint16)
    records: list[dict[str, object]] = []

    assert stack.pc is not None and stack.mod is not None
    for step_t in range(sub_batch.max_steps):
        if done[0]:
            break
        ag = sub_batch.goals[idx0, stage]
        sens = _compute_sensors(
            sub_batch, r, c_pos, heading, ag[:, 0], ag[:, 1], step_t, idx0
        )
        i_down[:7] = sens[0]
        for _ in range(ticks_per_step):
            stack.step(i_down_bottom=i_down)

        act = (stack.o[0, n_cells - 1 : n_cells] & np.uint16(3)).astype(np.int32)
        _step_physics(
            sub_batch,
            act,
            r,
            c_pos,
            heading,
            done,
            stage,
            foods,
            min_dist,
            min_row,
            hit_right,
            hit_wrong,
            steps_left,
            step_t,
            idx0,
        )
        records.append(
            {
                "step_t": step_t,
                "sensors": sens[0].copy(),
                "action": int(act[0]),
                "pos_after": (int(r[0]), int(c_pos[0])),
                "heading_after": int(heading[0]),
                "done": bool(done[0]),
                "hit_right": bool(hit_right[0]),
                "hit_wrong": bool(hit_wrong[0]),
                "o": stack.o[0].copy(),
                "cond": stack.cond[0].copy(),
                "pc": stack.pc.copy(),
                "mod": stack.mod.copy(),
            }
        )

    return records


def prune_world_genome_exact(
    genome: np.ndarray,
    batch: WorldBatch,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    num_layers: int = 1,
    ticks_per_step: int = 3,
) -> tuple[np.ndarray, int]:
    """Entfernt nicht benötigte Befehle (Op.NOP=0) unter Erhalt exakter Aktionsfolgen."""
    pruned = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)

    def _actions_for(g: np.ndarray) -> list[list[int]]:
        return [
            [
                int(entry["action"])
                for entry in rollout_world_trace(
                    g, batch, ep_i, base_topo, num_layers, ticks_per_step
                )
            ]
            for ep_i in range(batch.batch_size)
        ]

    base_actions = _actions_for(pruned)
    for idx in np.ndindex(pruned.shape):
        old_word = int(pruned[idx])
        if old_word == 0:
            continue
        pruned[idx] = np.uint16(0)
        if _actions_for(pruned) != base_actions:
            pruned[idx] = np.uint16(old_word)

    return pruned, int(np.count_nonzero(pruned))


_TRANSPLANT_MODES = (
    "none",
    "all",
    "o_only",
    "cond_only",
    "pc_only",
    "mod_only",
    "pc_mod_only",
)


def run_tmaze_memory_transplant(
    genome: np.ndarray,
    start_r: int,
    transplant_after_step: int,
    mode: str,
    cells: tuple[int, ...] | None = None,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    num_layers: int = 1,
    ticks_per_step: int = 3,
) -> dict[str, object]:
    """Transplantiert Gehirnzustand von Right-Cue-Donor (ep 1) in Left-Cue-Recipient (ep 0)."""
    if mode not in _TRANSPLANT_MODES:
        raise ValueError(f"Unknown transplant mode {mode!r}; expected {_TRANSPLANT_MODES}")

    tbatch = build_custom_tmaze_batch((int(start_r),), max_steps=26)
    ep_rec = _sub_batch_at(tbatch, 0)  # cue=1, ziel=(1,1)
    ep_don = _sub_batch_at(tbatch, 1)  # cue=255, ziel=(1,7)

    rec_stack = _make_single_world_stack(genome, base_topo, num_layers)
    don_stack = _make_single_world_stack(genome, base_topo, num_layers)
    n_cells = base_topo.num_cells

    def _init_state(sub_b: WorldBatch) -> dict[str, np.ndarray]:
        r0 = sub_b.start_pos[:, 0].copy()
        c0 = sub_b.start_pos[:, 1].copy()
        d0 = np.abs(r0 - sub_b.goals[0, 0, 0]) + np.abs(c0 - sub_b.goals[0, 0, 1])
        return {
            "r": r0,
            "c": c0,
            "h": sub_b.start_heading.copy(),
            "done": np.zeros(1, dtype=np.bool_),
            "stage": np.zeros(1, dtype=np.intp),
            "foods": np.zeros(1, dtype=np.int32),
            "min_dist": d0.copy(),
            "min_row": r0.copy(),
            "hit_right": np.zeros(1, dtype=np.bool_),
            "hit_wrong": np.zeros(1, dtype=np.bool_),
            "steps_left": np.zeros(1, dtype=np.int32),
        }

    st_rec = _init_state(ep_rec)
    st_don = _init_state(ep_don)
    idx0 = np.zeros(1, dtype=np.intp)
    i_rec = np.zeros(n_cells, dtype=np.uint16)
    i_don = np.zeros(n_cells, dtype=np.uint16)
    steps_taken = 0

    for step_t in range(tbatch.max_steps):
        if st_rec["done"][0]:
            break
        steps_taken += 1

        ag_rec = ep_rec.goals[idx0, st_rec["stage"]]
        i_rec[:7] = _compute_sensors(
            ep_rec,
            st_rec["r"],
            st_rec["c"],
            st_rec["h"],
            ag_rec[:, 0],
            ag_rec[:, 1],
            step_t,
            idx0,
        )[0]
        for _ in range(ticks_per_step):
            rec_stack.step(i_down_bottom=i_rec)
        act_rec = (rec_stack.o[0, n_cells - 1 : n_cells] & np.uint16(3)).astype(np.int32)
        _step_physics(
            ep_rec,
            act_rec,
            st_rec["r"],
            st_rec["c"],
            st_rec["h"],
            st_rec["done"],
            st_rec["stage"],
            st_rec["foods"],
            st_rec["min_dist"],
            st_rec["min_row"],
            st_rec["hit_right"],
            st_rec["hit_wrong"],
            st_rec["steps_left"],
            step_t,
            idx0,
        )

        if step_t <= transplant_after_step and not st_don["done"][0]:
            ag_don = ep_don.goals[idx0, st_don["stage"]]
            i_don[:7] = _compute_sensors(
                ep_don,
                st_don["r"],
                st_don["c"],
                st_don["h"],
                ag_don[:, 0],
                ag_don[:, 1],
                step_t,
                idx0,
            )[0]
            for _ in range(ticks_per_step):
                don_stack.step(i_down_bottom=i_don)
            act_don = (don_stack.o[0, n_cells - 1 : n_cells] & np.uint16(3)).astype(
                np.int32
            )
            _step_physics(
                ep_don,
                act_don,
                st_don["r"],
                st_don["c"],
                st_don["h"],
                st_don["done"],
                st_don["stage"],
                st_don["foods"],
                st_don["min_dist"],
                st_don["min_row"],
                st_don["hit_right"],
                st_don["hit_wrong"],
                st_don["steps_left"],
                step_t,
                idx0,
            )

        if step_t == transplant_after_step and mode != "none":
            sel = (
                slice(None)
                if cells is None
                else np.asarray(cells, dtype=np.intp)
            )
            assert rec_stack.pc is not None and don_stack.pc is not None
            assert rec_stack.mod is not None and don_stack.mod is not None
            if mode in ("all", "o_only"):
                rec_stack.o[:, sel] = don_stack.o[:, sel]
            if mode in ("all", "cond_only"):
                rec_stack.cond[:, sel] = don_stack.cond[:, sel]
            if mode in ("all", "pc_only", "pc_mod_only"):
                rec_stack.pc[sel] = don_stack.pc[sel]
            if mode in ("all", "mod_only", "pc_mod_only"):
                rec_stack.mod[sel] = don_stack.mod[sel]

    final_pos = (int(st_rec["r"][0]), int(st_rec["c"][0]))
    return {
        "final_pos": final_pos,
        "went_left": final_pos == (1, 1),
        "went_right": final_pos == (1, 7),
        "steps": steps_taken,
    }


def trace_board_evaluation(
    genome: np.ndarray,
    game_name: str,
    board: np.ndarray,
    player: int,
    num_layers: int = 1,
    ticks_per_move: int = 6,
) -> list[dict[str, object]]:
    """Protokolliert Takt für Takt die L0.o- und cond-Felder während einer Zugbewertung."""
    spec = get_game_spec(game_name)
    h, w = spec.topo.height, spec.topo.width
    stack = _make_single_world_stack(genome, spec.topo, num_layers)
    i_down = encode_canonical_grid(game_name, board, player)

    assert stack.pc is not None and stack.mod is not None and stack.memory is not None
    trace: list[dict[str, object]] = []
    for tick in range(1, ticks_per_move + 1):
        pc_in = int(stack.pc[0])
        mod_in = int(stack.mod[0])
        instr_0 = disassemble_instruction(int(stack.memory[0, mod_in, pc_in]))
        stack.step(i_down_bottom=i_down)
        trace.append(
            {
                "tick": tick,
                "pc_in": pc_in,
                "mod_in": mod_in,
                "instr_0": instr_0,
                "o_grid": stack.o[0].reshape(h, w).copy(),
                "cond_grid": stack.cond[0].reshape(h, w).copy(),
            }
        )
    return trace


def prune_arena_genome_exact(
    genome: np.ndarray,
    game_name: str,
    states: list[tuple[np.ndarray, int]],
    num_layers: int = 1,
    ticks_per_move: int = 6,
) -> tuple[np.ndarray, int]:
    """Entfernt Befehle (Op.NOP=0), ohne einen Zug auf allen besuchten Zuständen zu ändern."""
    pruned = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    if not states:
        return pruned, int(np.count_nonzero(pruned))

    ev = BatchedArenaEvaluator(
        game_name,
        num_layers=num_layers,
        num_mods=int(pruned.shape[-2]),
        mod_len=int(pruned.shape[-1]),
    )
    grids_batch = np.stack(
        [encode_canonical_grid(game_name, b, p) for b, p in states], axis=0
    )
    n_states = len(states)

    def _moves_for(g_arr: np.ndarray) -> list[tuple[int, ...] | None]:
        o_mat = ev._run_grids([g_arr] * n_states, grids_batch, ticks_per_move)
        return [
            select_genome_move(game_name, b, p, o_mat[k], tie_mode="first")
            for k, (b, p) in enumerate(states)
        ]

    base_moves = _moves_for(pruned)
    for idx in np.ndindex(pruned.shape):
        old_word = int(pruned[idx])
        if old_word == 0:
            continue
        pruned[idx] = np.uint16(0)
        if _moves_for(pruned) != base_moves:
            pruned[idx] = np.uint16(old_word)

    return pruned, int(np.count_nonzero(pruned))
