"""Experiment 31: NetResearch x ProveNet Kopplung Stufe B (K-B: Capture-Go 5x5 Regeln-Kernel)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Sequence

import numpy as np

from src.export import compile_and_verify_c99, export_to_c99, measure_c_object_size
from src.isa import Op, Src, encode_instruction
from src.prove import AIGManager, BV16, CONST_FALSE, CONST_TRUE, ProofResult, prove_always_true, unroll_stack_symbolic
from src.stack import LayerStack
from src.topology import BatchedTopology, OrthGrid2D

CG_N: int = 5
CG_CELLS: int = CG_N * CG_N
CG_FULL: int = (1 << CG_CELLS) - 1
CG_SENTINEL: int = CG_CELLS

KB_WALL: int = 0x0000
KB_EMPTY_BASE: int = 0x7FFE
KB_STONE: int = 0xFFFF
KB_MAX_CHANNELS: int = 13
KB_TICKS: int = 98


def _build_5x5_neighbors() -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    topo = OrthGrid2D(CG_N, CG_N, periodic=False)
    nbrs_tuple: list[tuple[int, ...]] = []
    masks: list[int] = []
    for p in range(CG_CELLS):
        valid = tuple(int(nb) for nb in topo.neighbors[p] if int(nb) < CG_CELLS)
        nbrs_tuple.append(valid)
        m = 0
        for nb in valid:
            m |= 1 << nb
        masks.append(m)
    return tuple(nbrs_tuple), tuple(masks)


NEIGHBORS_5X5, NEIGHBOR_MASK_5X5 = _build_5x5_neighbors()
_BASE_ORTH_5X5 = OrthGrid2D(CG_N, CG_N, periodic=False)
_DEFAULT_GENOME: np.ndarray | None = None


def build_kb_liberty_wave_genome() -> np.ndarray:
    """Erzeugt den minimalen 7-Instruktionen (10.5 B) 13-Kanal Freiheitswellen-Kernel.

    Mod 0 (Start & Wall-Trap):
        pc=0: COND_NZ down
        pc=1: MOD     down   (WALL=0 -> bleibt Mod 0; EMPTY%4==2 -> Mod 2; STONE%4==3 -> Mod 3)
    Mod 1: ungenutzt (NOP)
    Mod 2 (EMPTY-Seeds):
        pc=0: OR o, down     (O bleibt permanent gleich DOWN, kein Übersprechen)
    Mod 3 (STONE-Leiterzellen):
        pc=0..3: OR o, N0..N3
    """
    g = np.full((4, 4), encode_instruction(Op.NOP), dtype=np.uint16)
    g[0, 0] = encode_instruction(Op.COND_NZ, src_a=Src.DOWN)
    g[0, 1] = encode_instruction(Op.MOD, src_a=Src.DOWN)
    g[2, 0] = encode_instruction(Op.OR, src_a=Src.O, src_b=Src.DOWN)
    for k, nbr_src in enumerate((Src.N0, Src.N1, Src.N2, Src.N3)):
        g[3, k] = encode_instruction(Op.OR, src_a=Src.O, src_b=nbr_src)
    return g


def _get_default_genome() -> np.ndarray:
    global _DEFAULT_GENOME
    if _DEFAULT_GENOME is None:
        _DEFAULT_GENOME = build_kb_liberty_wave_genome()
    return _DEFAULT_GENOME


def encode_liberty_wave_input(
    stone_mask: int,
    empty_mask: int,
    removed_empties: Sequence[int] = (),
) -> np.ndarray:
    """Kodiert ein 5x5-Brett + bis zu 13 Test-Punkt-Löschungen in ein 26-Zellen-Inputwort."""
    if len(removed_empties) > KB_MAX_CHANNELS:
        raise ValueError(f"At most {KB_MAX_CHANNELS} channels supported, got {len(removed_empties)}")
    vec = np.zeros(CG_CELLS + 1, dtype=np.uint16)
    sm = int(stone_mask) & CG_FULL
    em = int(empty_mask) & CG_FULL
    for p in range(CG_CELLS):
        bit = 1 << p
        if sm & bit:
            vec[p] = np.uint16(KB_STONE)
        elif em & bit:
            vec[p] = np.uint16(KB_EMPTY_BASE)
    for ch, rm in enumerate(removed_empties):
        if em & (1 << int(rm)):
            vec[int(rm)] &= np.uint16(0xFFFF ^ (1 << (ch + 2)))
    return vec


def run_liberty_waves_batch(
    inputs_26: np.ndarray,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Führt `(B, 26)` Eingaben vektorisiert im ProveNet `LayerStack` über `ticks` Takte aus."""
    arr = np.asarray(inputs_26, dtype=np.uint16)
    if arr.ndim != 2 or arr.shape[1] != CG_CELLS + 1:
        raise ValueError(f"Expected shape (B, {CG_CELLS + 1}), got {arr.shape}")
    b_total = int(arr.shape[0])
    if b_total == 0:
        return np.zeros((0, CG_CELLS + 1), dtype=np.uint16)

    g = _get_default_genome() if genome is None else np.asarray(genome, dtype=np.uint16)
    out = np.empty_like(arr)
    for start in range(0, b_total, chunk_size):
        end = min(start + chunk_size, b_total)
        cur_b = end - start
        topo = BatchedTopology(_BASE_ORTH_5X5, cur_b)
        stack = LayerStack(
            topo,
            num_layers=1,
            num_mods=g.shape[0],
            mod_len=g.shape[1],
            init_mode="zero",
            shared_genome=g,
            coupling_mode="opcode",
            isa_bits=12,
        )
        flat_in = arr[start:end].reshape(-1)
        for _ in range(ticks):
            stack.step(flat_in)
        out[start:end] = stack.o[0].reshape(cur_b, CG_CELLS + 1)
    return out


def _empty_neighbors_mask(empty_mask: int) -> int:
    m = 0
    for p in range(CG_CELLS):
        if (empty_mask >> p) & 1:
            m |= NEIGHBOR_MASK_5X5[p]
    return m & CG_FULL


def _pack_point_waves(
    records: list[tuple[int, int, list[int], Any]],
) -> tuple[np.ndarray, list[tuple[Any, list[int]]]]:
    """Packt beliebig viele (stone_mask, empty_mask, punkte, meta)-Abfragen in 13-Kanal-Wellen."""
    waves: list[np.ndarray] = []
    meta_list: list[tuple[Any, list[int]]] = []
    for stone_mask, empty_mask, pts, meta in records:
        for i in range(0, len(pts), KB_MAX_CHANNELS):
            chunk = pts[i : i + KB_MAX_CHANNELS]
            waves.append(encode_liberty_wave_input(stone_mask, empty_mask, chunk))
            meta_list.append((meta, chunk))
    if not waves:
        return np.zeros((0, CG_CELLS + 1), dtype=np.uint16), meta_list
    return np.stack(waves, axis=0), meta_list


def _has_dead_stone_neighbor(out_row: np.ndarray, stone_mask: int, pt: int, ch: int) -> bool:
    """True gdw. mindestens ein orthogonaler `stone`-Nachbar von `pt` Bit `ch+2 == 0` hat."""
    bit_shift = ch + 2
    nbrs = NEIGHBOR_MASK_5X5[pt] & stone_mask
    while nbrs:
        lsb = nbrs & -nbrs
        q = lsb.bit_length() - 1
        if ((int(out_row[q]) >> bit_shift) & 1) == 0:
            return True
        nbrs ^= lsb
    return False


def _has_alive_stone_neighbor(out_row: np.ndarray, stone_mask: int, pt: int, ch: int) -> bool:
    """True gdw. mindestens ein orthogonaler `stone`-Nachbar von `pt` Bit `ch+2 == 1` hat."""
    bit_shift = ch + 2
    nbrs = NEIGHBOR_MASK_5X5[pt] & stone_mask
    while nbrs:
        lsb = nbrs & -nbrs
        q = lsb.bit_length() - 1
        if (int(out_row[q]) >> bit_shift) & 1:
            return True
        nbrs ^= lsb
    return False


def evaluate_cg_legal_cap_provenet(
    me_arr: Sequence[int] | np.ndarray,
    op_arr: Sequence[int] | np.ndarray,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Berechnet nur `(legal, cap)` vektorisiert über den ProveNet `LayerStack`."""
    me_vec = [int(v) & CG_FULL for v in np.asarray(me_arr, dtype=np.int64).ravel()]
    op_vec = [int(v) & CG_FULL for v in np.asarray(op_arr, dtype=np.int64).ravel()]
    if len(me_vec) != len(op_vec):
        raise ValueError(f"Mismatched board counts: {len(me_vec)} vs {len(op_vec)}")
    n_boards = len(me_vec)
    g = _get_default_genome() if genome is None else np.asarray(genome, dtype=np.uint16)

    legal_out = np.zeros(n_boards, dtype=np.uint32)
    cap_out = np.zeros(n_boards, dtype=np.uint32)
    if n_boards == 0:
        return legal_out, cap_out

    empties = [CG_FULL ^ (me_vec[i] | op_vec[i]) for i in range(n_boards)]

    # Phase 1: Sofortige Schlagzüge `cap` (entferne leeren Punkt `a`, prüfe `op`-Nachbargruppen)
    cap_records: list[tuple[int, int, list[int], int]] = []
    for i in range(n_boards):
        em = empties[i]
        op = op_vec[i]
        cand = [p for p in range(CG_CELLS) if ((em >> p) & 1) and (NEIGHBOR_MASK_5X5[p] & op)]
        if cand:
            cap_records.append((op, em, cand, i))
    cap_in, cap_meta = _pack_point_waves(cap_records)
    cap_waves = run_liberty_waves_batch(cap_in, genome=g, ticks=ticks, chunk_size=chunk_size)
    for wi, (bi, pts) in enumerate(cap_meta):
        op = op_vec[bi]
        row = cap_waves[wi]
        for ch, pt in enumerate(pts):
            if _has_dead_stone_neighbor(row, op, pt, ch):
                cap_out[bi] |= np.uint32(1 << pt)

    # Phase 2: Legale Züge `legal` (entweder Schlag, direkter leerer Nachbar, oder Anschluss mit Restfreiheit)
    leg_records: list[tuple[int, int, list[int], int]] = []
    for i in range(n_boards):
        em = empties[i]
        me = me_vec[i]
        cap_i = int(cap_out[i])
        direct_lib = em & _empty_neighbors_mask(em)
        base_legal = cap_i | direct_lib
        legal_out[i] = np.uint32(base_legal)
        rem_em = em & ~base_legal
        cand = [p for p in range(CG_CELLS) if ((rem_em >> p) & 1) and (NEIGHBOR_MASK_5X5[p] & me)]
        if cand:
            leg_records.append((me, em, cand, i))
    leg_in, leg_meta = _pack_point_waves(leg_records)
    leg_waves = run_liberty_waves_batch(leg_in, genome=g, ticks=ticks, chunk_size=chunk_size)
    for wi, (bi, pts) in enumerate(leg_meta):
        me = me_vec[bi]
        row = leg_waves[wi]
        for ch, pt in enumerate(pts):
            if _has_alive_stone_neighbor(row, me, pt, ch):
                legal_out[bi] |= np.uint32(1 << pt)

    return legal_out, cap_out


def evaluate_cg_boards_provenet(
    me_arr: Sequence[int] | np.ndarray,
    op_arr: Sequence[int] | np.ndarray,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Berechnet `(legal, cap, reply_cap_0..24)` vektorisiert über den ProveNet `LayerStack`."""
    me_vec = [int(v) & CG_FULL for v in np.asarray(me_arr, dtype=np.int64).ravel()]
    op_vec = [int(v) & CG_FULL for v in np.asarray(op_arr, dtype=np.int64).ravel()]
    legal_out, cap_out = evaluate_cg_legal_cap_provenet(
        me_vec, op_vec, genome=genome, ticks=ticks, chunk_size=chunk_size
    )
    n_boards = len(me_vec)
    reply_out = np.zeros((n_boards, CG_CELLS), dtype=np.uint32)
    if n_boards == 0:
        return legal_out, cap_out, reply_out

    g = _get_default_genome() if genome is None else np.asarray(genome, dtype=np.uint16)
    empties = [CG_FULL ^ (me_vec[i] | op_vec[i]) for i in range(n_boards)]

    # Phase 3: Gegner-Schlagantworten `reply_cap_0..24` für jeden legalen Nicht-Schlagzug `a`
    rep_records: list[tuple[int, int, list[int], tuple[int, int, int]]] = []
    for i in range(n_boards):
        non_cap_legal = int(legal_out[i]) & ~int(cap_out[i])
        em = empties[i]
        me = me_vec[i]
        mask_iter = non_cap_legal
        while mask_iter:
            lsb = mask_iter & -mask_iter
            a = lsb.bit_length() - 1
            mask_iter ^= lsb
            me2 = me | (1 << a)
            em2 = em & ~(1 << a)
            cand_b = [b for b in range(CG_CELLS) if ((em2 >> b) & 1) and (NEIGHBOR_MASK_5X5[b] & me2)]
            if cand_b:
                rep_records.append((me2, em2, cand_b, (i, a, me2)))
    rep_in, rep_meta = _pack_point_waves(rep_records)
    rep_waves = run_liberty_waves_batch(rep_in, genome=g, ticks=ticks, chunk_size=chunk_size)
    for wi, ((bi, a, me2), pts) in enumerate(rep_meta):
        row = rep_waves[wi]
        acc = int(reply_out[bi, a])
        for ch, b in enumerate(pts):
            if _has_dead_stone_neighbor(row, me2, b, ch):
                acc |= 1 << b
        reply_out[bi, a] = np.uint32(acc)

    return legal_out, cap_out, reply_out


def evaluate_cg_board_provenet(
    me: int,
    op: int,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
) -> tuple[int, int, list[int]]:
    """Einzelbrett-Wrapper um `evaluate_cg_boards_provenet`."""
    leg, cap, rep = evaluate_cg_boards_provenet([me], [op], genome=genome, ticks=ticks)
    return int(leg[0]), int(cap[0]), [int(v) for v in rep[0].tolist()]


def _groups_with_liberties(stones: int, empty: int) -> list[tuple[int, int]]:
    """Zerlegt `stones` per BFS auf `5x5` in `(group_mask, liberty_mask)`-Paare."""
    groups: list[tuple[int, int]] = []
    rem = int(stones) & CG_FULL
    while rem:
        lsb = rem & -rem
        seed = lsb.bit_length() - 1
        grp = lsb
        stack = [seed]
        while stack:
            cur = stack.pop()
            nbrs = NEIGHBOR_MASK_5X5[cur] & rem & ~grp
            while nbrs:
                nl = nbrs & -nbrs
                nxt = nl.bit_length() - 1
                grp |= nl
                stack.append(nxt)
                nbrs ^= nl
        rem ^= grp
        adj_all = 0
        g_iter = grp
        while g_iter:
            gl = g_iter & -g_iter
            adj_all |= NEIGHBOR_MASK_5X5[gl.bit_length() - 1]
            g_iter ^= gl
        libs = adj_all & empty
        groups.append((grp, libs))
    return groups


def _atari_points_ref(attacker: int, defender: int) -> int:
    """Referenzbestimmung aller Punkte im Atari (genau 1 Freiheit bei einer Defender-Gruppe)."""
    empty = CG_FULL ^ (attacker | defender)
    cap = 0
    for _grp, libs in _groups_with_liberties(defender, empty):
        if libs and (libs & (libs - 1)) == 0:
            cap |= libs
    return cap


def eval_cg_reference(me: int, op: int) -> tuple[int, int, list[int]]:
    """Unabhängige reine Python-BFS-Referenz für 5x5 Capture-Go `(legal, cap, reply_cap_0..24)`."""
    me &= CG_FULL
    op &= CG_FULL
    empty = CG_FULL ^ (me | op)
    cap_mask = _atari_points_ref(me, op)
    me_groups = _groups_with_liberties(me, empty)
    pt_to_me_libs: dict[int, int] = {}
    for grp, libs in me_groups:
        g_iter = grp
        while g_iter:
            gl = g_iter & -g_iter
            pt_to_me_libs[gl.bit_length() - 1] = libs
            g_iter ^= gl

    legal_mask = 0
    reply_caps = [0] * CG_CELLS
    for a in range(CG_CELLS):
        bit_a = 1 << a
        if not (empty & bit_a):
            continue
        is_cap = bool(cap_mask & bit_a)
        em2 = empty ^ bit_a
        direct_lib = bool(NEIGHBOR_MASK_5X5[a] & em2)
        me_nbr = NEIGHBOR_MASK_5X5[a] & me
        friend_lib = False
        while me_nbr:
            nl = me_nbr & -me_nbr
            q = nl.bit_length() - 1
            if pt_to_me_libs[q] & em2:
                friend_lib = True
                break
            me_nbr ^= nl
        if not (is_cap or direct_lib or friend_lib):
            continue
        legal_mask |= bit_a
        if not is_cap:
            reply_caps[a] = _atari_points_ref(op, me | bit_a)

    return legal_mask, cap_mask, reply_caps


def load_cg_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lädt `cg_positions_{train,test}.csv` -> `(me, op, legal, cap, reply_cap[N, 25])`."""
    me_l: list[int] = []
    op_l: list[int] = []
    leg_l: list[int] = []
    cap_l: list[int] = []
    rep_l: list[list[int]] = []
    rep_cols = [f"reply_cap_{a}" for a in range(CG_CELLS)]
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            me_l.append(int(row["me"]))
            op_l.append(int(row["op"]))
            leg_l.append(int(row["legal"]))
            cap_l.append(int(row["cap"]))
            rep_l.append([int(row[col]) for col in rep_cols])
    return (
        np.asarray(me_l, dtype=np.uint32),
        np.asarray(op_l, dtype=np.uint32),
        np.asarray(leg_l, dtype=np.uint32),
        np.asarray(cap_l, dtype=np.uint32),
        np.asarray(rep_l, dtype=np.uint32),
    )


def load_cg_queries_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Lädt eine 2-spaltige Abfrage-CSV `(me, op)` -> `(me_u32, op_u32)`."""
    me_l: list[int] = []
    op_l: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            me_l.append(int(row["me"]))
            op_l.append(int(row["op"]))
    return np.asarray(me_l, dtype=np.uint32), np.asarray(op_l, dtype=np.uint32)


def export_kb_predictions_csv(
    me_arr: np.ndarray,
    op_arr: np.ndarray,
    legal_arr: np.ndarray,
    cap_arr: np.ndarray,
    reply_arr: np.ndarray,
    out_path: Path,
) -> None:
    """Schreibt K-B Testvorhersagen im exakten `cg_positions_test.csv` Schema."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["me", "op", "legal", "cap"] + [f"reply_cap_{a}" for a in range(CG_CELLS)]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        n = int(len(me_arr))
        for i in range(n):
            row = [int(me_arr[i]), int(op_arr[i]), int(legal_arr[i]), int(cap_arr[i])]
            row.extend(int(v) for v in reply_arr[i].tolist())
            w.writerow(row)


def evaluate_kb_queries_csv(
    queries_csv: Path,
    out_csv: Path,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
    expected_csv: Path | None = None,
) -> dict[str, Any]:
    """Wertet alle `(me, op)` Bretter aus `queries_csv` via ProveNet-`LayerStack` aus & prüft gegen BFS-Referenz."""
    t0 = time.perf_counter()
    me_arr, op_arr = load_cg_queries_csv(queries_csv)
    leg_p, cap_p, rep_p = evaluate_cg_boards_provenet(
        me_arr, op_arr, genome=genome, ticks=ticks
    )
    ref_mismatches = 0
    for i in range(int(len(me_arr))):
        l_ref, c_ref, r_ref = eval_cg_reference(int(me_arr[i]), int(op_arr[i]))
        if int(leg_p[i]) != l_ref:
            ref_mismatches += 1
        if int(cap_p[i]) != c_ref:
            ref_mismatches += 1
        if rep_p[i].tolist() != r_ref:
            ref_mismatches += 1

    expected_mismatches: int | None = None
    if expected_csv is not None and expected_csv.exists():
        exp_me, exp_op, exp_leg, exp_cap, exp_rep = load_cg_csv(expected_csv)
        if not (np.array_equal(me_arr, exp_me) and np.array_equal(op_arr, exp_op)):
            raise ValueError(f"Board mismatch between {queries_csv} and {expected_csv}")
        expected_mismatches = int(
            np.count_nonzero(leg_p != exp_leg)
            + np.count_nonzero(cap_p != exp_cap)
            + np.count_nonzero(rep_p != exp_rep)
        )

    export_kb_predictions_csv(me_arr, op_arr, leg_p, cap_p, rep_p, out_csv)
    elapsed = time.perf_counter() - t0
    return {
        "boards": int(len(me_arr)),
        "masks": int(len(me_arr) * (2 + CG_CELLS)),
        "ref_mismatches": ref_mismatches,
        "expected_mismatches": expected_mismatches,
        "time_sec": round(elapsed, 3),
        "queries_csv": str(queries_csv),
        "out_csv": str(out_csv),
    }


def evaluate_kb_uncertain_provenet(
    me_arr: Sequence[int] | np.ndarray,
    op_arr: Sequence[int] | np.ndarray,
    unc_arr: Sequence[int] | np.ndarray,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Berechnet `(legal, legal_pess, legal_opt, safe_legal)` über `evaluate_cg_legal_cap_provenet`."""
    me_v = np.asarray(me_arr, dtype=np.uint32).ravel() & np.uint32(CG_FULL)
    op_v = np.asarray(op_arr, dtype=np.uint32).ravel() & np.uint32(CG_FULL)
    unc_v = np.asarray(unc_arr, dtype=np.uint32).ravel() & np.uint32(CG_FULL)
    not_unc = (~unc_v) & np.uint32(CG_FULL)

    legal, _ = evaluate_cg_legal_cap_provenet(me_v, op_v, genome=genome, ticks=ticks, chunk_size=chunk_size)
    legal_pess, _ = evaluate_cg_legal_cap_provenet(
        me_v & not_unc, op_v | unc_v, genome=genome, ticks=ticks, chunk_size=chunk_size
    )
    legal_opt, _ = evaluate_cg_legal_cap_provenet(
        me_v & not_unc, op_v & not_unc, genome=genome, ticks=ticks, chunk_size=chunk_size
    )
    safe_legal = legal & not_unc & legal_pess & legal_opt
    return legal, legal_pess, legal_opt, safe_legal


def evaluate_kb_uncertain_csv(
    in_csv: Path,
    out_csv: Path,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
) -> dict[str, Any]:
    """Prüft `(me, op, uncertain)` -> `(legal, legal_pess, legal_opt, safe_legal)` und schreibt CSV."""
    t0 = time.perf_counter()
    me_l: list[int] = []
    op_l: list[int] = []
    unc_l: list[int] = []
    exp_l: list[int] = []
    exp_lp: list[int] = []
    exp_lo: list[int] = []
    exp_sl: list[int] = []
    has_expected = False
    with in_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        has_expected = bool(
            reader.fieldnames
            and all(k in reader.fieldnames for k in ("legal", "legal_pess", "legal_opt", "safe_legal"))
        )
        for row in reader:
            me_l.append(int(row["me"]))
            op_l.append(int(row["op"]))
            unc_l.append(int(row["uncertain"]))
            if has_expected:
                exp_l.append(int(row["legal"]))
                exp_lp.append(int(row["legal_pess"]))
                exp_lo.append(int(row["legal_opt"]))
                exp_sl.append(int(row["safe_legal"]))

    me_arr = np.asarray(me_l, dtype=np.uint32)
    op_arr = np.asarray(op_l, dtype=np.uint32)
    unc_arr = np.asarray(unc_l, dtype=np.uint32)
    leg, leg_p, leg_o, safe_leg = evaluate_kb_uncertain_provenet(
        me_arr, op_arr, unc_arr, genome=genome, ticks=ticks
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["me", "op", "uncertain", "legal", "legal_pess", "legal_opt", "safe_legal"])
        for i in range(int(len(me_arr))):
            w.writerow([
                int(me_arr[i]),
                int(op_arr[i]),
                int(unc_arr[i]),
                int(leg[i]),
                int(leg_p[i]),
                int(leg_o[i]),
                int(safe_leg[i]),
            ])

    mm_l = mm_lp = mm_lo = mm_sl = 0
    if has_expected:
        mm_l = int(np.count_nonzero(leg != np.asarray(exp_l, dtype=np.uint32)))
        mm_lp = int(np.count_nonzero(leg_p != np.asarray(exp_lp, dtype=np.uint32)))
        mm_lo = int(np.count_nonzero(leg_o != np.asarray(exp_lo, dtype=np.uint32)))
        mm_sl = int(np.count_nonzero(safe_leg != np.asarray(exp_sl, dtype=np.uint32)))

    return {
        "rows": int(len(me_arr)),
        "masks": int(len(me_arr) * 4),
        "legal_mismatches": mm_l,
        "legal_pess_mismatches": mm_lp,
        "legal_opt_mismatches": mm_lo,
        "safe_legal_mismatches": mm_sl,
        "expected_mismatches": mm_l + mm_lp + mm_lo + mm_sl,
        "time_sec": round(time.perf_counter() - t0, 3),
        "in_csv": str(in_csv),
        "out_csv": str(out_csv),
    }


def _comp_of_mask(stones: int, seed_mask: int) -> int:
    """Berechnet die 4-zusammenhängende Komponente von `seed_mask` innerhalb von `stones`."""
    grp = int(seed_mask)
    st = int(stones)
    while True:
        nxt = grp
        m = grp
        while m:
            lsb = m & -m
            nxt |= NEIGHBOR_MASK_5X5[lsb.bit_length() - 1] & st
            m ^= lsb
        if nxt == grp:
            return grp
        grp = nxt


def _adj_of_mask(mask: int) -> int:
    """Vereinigung der orthogonalen Nachbarmasken aller gesetzten Punkte in `mask`."""
    out = 0
    m = int(mask)
    while m:
        lsb = m & -m
        out |= NEIGHBOR_MASK_5X5[lsb.bit_length() - 1]
        m ^= lsb
    return out


def _solve_reply_cap_any_from_waves(
    me_cert: int,
    op_cert: int,
    unc_m: int,
    a: int,
    alive_base: int,
    alive_by_b: dict[int, int],
) -> int:
    """Exakter konstruktiver Fixpunkt-Zeuge für `reply_cap_any[a]` über alle 3^|U| Belegungen."""
    bit_a = 1 << a
    unc_eff = unc_m & ~bit_a
    em_cert = CG_FULL ^ (me_cert | op_cert | unc_eff)
    me2 = me_cert | bit_a
    em2 = em_cert ^ bit_a
    # Hinweis: Fuer jeden Zug b in em2 oder unc_eff pruefen wir einen Zeugen (G, sigma),
    # sodass a legal & nicht-fangend ist und b eine gegnerische Fangantwort ausloest.
    pred = 0
    cands = em2 | unc_eff
    while cands:
        lsb_b = cands & -cands
        b = lsb_b.bit_length() - 1
        cands ^= lsb_b

        em_other = em2 & ~lsb_b
        alive_me2 = alive_base if (unc_eff & lsb_b) else alive_by_b.get(b, alive_base)
        dead_me2 = me2 & ~alive_me2
        blocked_for_me = em_other | alive_me2
        nbrs_b = NEIGHBOR_MASK_5X5[b]

        seeds: list[tuple[int, bool]] = []
        dm = nbrs_b & dead_me2
        while dm:
            ql = dm & -dm
            seeds.append((ql, False))
            dm ^= ql
        um = nbrs_b & (unc_eff & ~lsb_b)
        while um:
            ql = um & -um
            q = ql.bit_length() - 1
            if (NEIGHBOR_MASK_5X5[q] & blocked_for_me) == 0:
                seeds.append((ql, True))
            um ^= ql

        for q_bit, is_u in seeds:
            u_as_me = q_bit if is_u else 0
            ok_seed = False
            for _ in range(CG_CELLS):
                me_g = _comp_of_mask(dead_me2 | u_as_me, q_bit)
                forced_op_u = _adj_of_mask(me_g) & unc_eff & ~lsb_b & ~u_as_me
                w_me = me_cert | u_as_me
                w_op = op_cert | forced_op_u
                w_em = CG_FULL ^ (w_me | w_op)

                if not (_atari_points_ref(w_me, w_op) & bit_a):
                    w_em2 = w_em ^ bit_a
                    a_grp = _comp_of_mask(w_me | bit_a, bit_a)
                    if _adj_of_mask(a_grp) & w_em2:
                        ok_seed = True
                        break
                    # a ist unter (w_me, w_op) Selbstmord: versuche angrenzende U-Steine nach me zu flippen
                    flip = 0
                    cand_w = _adj_of_mask(a_grp) & forced_op_u
                    while cand_w:
                        wl = cand_w & -cand_w
                        wp = wl.bit_length() - 1
                        if (NEIGHBOR_MASK_5X5[wp] & blocked_for_me) == 0:
                            flip |= wl
                        cand_w ^= wl
                else:
                    flip = 0
                    for grp, libs in _groups_with_liberties(w_op, w_em):
                        if libs == bit_a:
                            cand_w = grp & forced_op_u
                            while cand_w:
                                wl = cand_w & -cand_w
                                wp = wl.bit_length() - 1
                                if (NEIGHBOR_MASK_5X5[wp] & blocked_for_me) == 0:
                                    flip |= wl
                                cand_w ^= wl
                if not flip:
                    break
                u_as_me |= flip
            if ok_seed:
                pred |= lsb_b
                break
    return pred


def evaluate_kb_uncertain_tactics_batch_provenet(
    me_arr: Sequence[int] | np.ndarray,
    op_arr: Sequence[int] | np.ndarray,
    unc_arr: Sequence[int] | np.ndarray,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
    chunk_size: int = 1024,
    moves_arr: Sequence[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Berechnet `(safe_legal, cap_certain, reply_cap_any)` exakt über alle 3^|U| Belegungen."""
    me_v = np.asarray(me_arr, dtype=np.uint32).ravel() & np.uint32(CG_FULL)
    op_v = np.asarray(op_arr, dtype=np.uint32).ravel() & np.uint32(CG_FULL)
    unc_v = np.asarray(unc_arr, dtype=np.uint32).ravel() & np.uint32(CG_FULL)
    n_boards = int(len(me_v))

    safe_legal_out = np.zeros(n_boards, dtype=np.uint32)
    cap_certain_out = np.zeros(n_boards, dtype=np.uint32)
    reply_any_out = np.zeros((n_boards, CG_CELLS), dtype=np.uint32)
    if n_boards == 0:
        return safe_legal_out, cap_certain_out, reply_any_out

    not_u = (~unc_v) & np.uint32(CG_FULL)
    me_cert_v = me_v & not_u
    op_cert_v = op_v & not_u
    op_pess_v = op_v | unc_v

    g = _get_default_genome() if genome is None else np.asarray(genome, dtype=np.uint16)
    _, cap_o = evaluate_cg_legal_cap_provenet(me_cert_v, op_cert_v, genome=g, ticks=ticks, chunk_size=chunk_size)

    if moves_arr is not None:
        moves_v = np.asarray(moves_arr, dtype=np.uint32).ravel() & np.uint32(CG_FULL)
        safe_legal_out = moves_v
        cap_certain_out = cap_o & not_u & moves_v
    else:
        leg_m, _ = evaluate_cg_legal_cap_provenet(me_v, op_v, genome=g, ticks=ticks, chunk_size=chunk_size)
        leg_p, _ = evaluate_cg_legal_cap_provenet(me_cert_v, op_pess_v, genome=g, ticks=ticks, chunk_size=chunk_size)
        leg_o, _ = evaluate_cg_legal_cap_provenet(me_cert_v, op_cert_v, genome=g, ticks=ticks, chunk_size=chunk_size)
        safe_legal_out = leg_m & not_u & leg_p & leg_o
        cap_certain_out = cap_o & not_u

    # Phase A: ProveNet 10.5-B Freiheitswellen auf (me_cert | {a}, em_cert \ {a}) über alle Züge
    wave_inputs: list[np.ndarray] = []
    wave_meta: list[tuple[int, int, int, list[int]]] = []
    for i in range(n_boards):
        sl_i = int(safe_legal_out[i])
        cc_i = int(cap_certain_out[i])
        mc = int(me_cert_v[i])
        oc = int(op_cert_v[i])
        uc = int(unc_v[i])
        mask_iter = sl_i & ~cc_i
        while mask_iter:
            lsb_a = mask_iter & -mask_iter
            a = lsb_a.bit_length() - 1
            mask_iter ^= lsb_a
            u_eff = uc & ~lsb_a
            ec = CG_FULL ^ (mc | oc | u_eff)
            me2 = mc | lsb_a
            em2 = ec ^ lsb_a
            cand_b = [b for b in range(CG_CELLS) if ((em2 >> b) & 1) and (NEIGHBOR_MASK_5X5[b] & me2)]
            chunks = [cand_b[k : k + KB_MAX_CHANNELS] for k in range(0, len(cand_b), KB_MAX_CHANNELS)]
            if not chunks:
                chunks = [[]]
            for pts in chunks:
                wave_inputs.append(encode_liberty_wave_input(me2, em2, pts))
                wave_meta.append((i, a, me2, pts))

    if wave_inputs:
        waves_out = run_liberty_waves_batch(
            np.stack(wave_inputs, axis=0), genome=g, ticks=ticks, chunk_size=chunk_size
        )
        alive_base_map: dict[tuple[int, int], int] = {}
        alive_by_b_map: dict[tuple[int, int], dict[int, int]] = {}
        for wi, (bi, a, me2, pts) in enumerate(wave_meta):
            row = waves_out[wi]
            key = (bi, a)
            if key not in alive_base_map:
                abase = 0
                m_it = me2
                while m_it:
                    ql = m_it & -m_it
                    q = ql.bit_length() - 1
                    if (int(row[q]) >> 1) & 1:
                        abase |= ql
                    m_it ^= ql
                alive_base_map[key] = abase
                alive_by_b_map[key] = {}

            bmap = alive_by_b_map[key]
            for ch, b in enumerate(pts):
                sh = ch + 2
                ab = 0
                m_it = me2
                while m_it:
                    ql = m_it & -m_it
                    q = ql.bit_length() - 1
                    if (int(row[q]) >> sh) & 1:
                        ab |= ql
                    m_it ^= ql
                bmap[b] = ab

        for (bi, a), abase in alive_base_map.items():
            reply_any_out[bi, a] = np.uint32(
                _solve_reply_cap_any_from_waves(
                    int(me_cert_v[bi]),
                    int(op_cert_v[bi]),
                    int(unc_v[bi]) & ~(1 << a),
                    a,
                    abase,
                    alive_by_b_map[(bi, a)],
                )
            )

    return safe_legal_out, cap_certain_out, reply_any_out


def evaluate_kb_uncertain_tactics_provenet(
    me: int,
    op: int,
    uncertain: int,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
) -> dict[str, Any]:
    """Einzelbrett-Wrapper für exakt pessimistische Taktik `(safe_legal, cap_certain, reply_cap_pess)`."""
    sl, cc, rep = evaluate_kb_uncertain_tactics_batch_provenet(
        [me], [op], [uncertain], genome=genome, ticks=ticks
    )
    return {
        "safe_legal": int(sl[0]),
        "cap_certain": int(cc[0]),
        "reply_cap_pess": [int(v) for v in rep[0].tolist()],
    }


def _evaluate_kb_tactics_csv(
    in_csv: Path,
    out_csv: Path,
    mode_col: str,
    use_given_moves: bool,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
) -> dict[str, Any]:
    """Gemeinsamer Prüfer für `kb_v2_reference_small.csv` (`safe_legal`) und `kb_pess_v2_expected.csv` (`moves`)."""
    t0 = time.perf_counter()
    me_l: list[int] = []
    op_l: list[int] = []
    unc_l: list[int] = []
    moves_l: list[int] = []
    exp_cc_l: list[int] = []
    exp_rep_l: list[list[int]] = []
    rep_cols = [f"reply_cap_any_{a}" for a in range(CG_CELLS)]

    with in_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = set(reader.fieldnames or ())
        has_mode = mode_col in fnames
        has_expected = (
            has_mode
            and "cap_certain" in fnames
            and all(c in fnames for c in rep_cols)
        )
        for row in reader:
            me_l.append(int(row["me"]))
            op_l.append(int(row["op"]))
            unc_l.append(int(row["uncertain"]))
            if has_mode:
                moves_l.append(int(row[mode_col]))
            if has_expected:
                exp_cc_l.append(int(row["cap_certain"]))
                exp_rep_l.append([int(row[c]) for c in rep_cols])

    me_arr = np.asarray(me_l, dtype=np.uint32)
    op_arr = np.asarray(op_l, dtype=np.uint32)
    unc_arr = np.asarray(unc_l, dtype=np.uint32)
    moves_in = np.asarray(moves_l, dtype=np.uint32) if (use_given_moves and has_mode) else None
    sl_p, cc_p, rep_p = evaluate_kb_uncertain_tactics_batch_provenet(
        me_arr, op_arr, unc_arr, genome=genome, ticks=ticks, moves_arr=moves_in
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["me", "op", "uncertain", mode_col, "cap_certain"] + rep_cols)
        for i in range(int(len(me_arr))):
            row = [
                int(me_arr[i]),
                int(op_arr[i]),
                int(unc_arr[i]),
                int(sl_p[i]),
                int(cc_p[i]),
            ]
            row.extend(int(v) for v in rep_p[i].tolist())
            w.writerow(row)

    sl_mm = cc_mm = rep_fp = rep_fn = rep_mm = 0
    if has_expected:
        exp_mode = np.asarray(moves_l, dtype=np.uint32)
        exp_cc = np.asarray(exp_cc_l, dtype=np.uint32)
        exp_rep = np.asarray(exp_rep_l, dtype=np.uint32)
        sl_mm = int(np.count_nonzero(sl_p != exp_mode))
        cc_mm = int(np.count_nonzero(cc_p != exp_cc))
        rep_mm = int(np.count_nonzero(rep_p != exp_rep))
        rep_fp = int(np.count_nonzero((rep_p & ~exp_rep) != 0))
        rep_fn = int(np.count_nonzero((exp_rep & ~rep_p) != 0))

    return {
        "rows": int(len(me_arr)),
        "masks": int(len(me_arr) * (2 + CG_CELLS)),
        f"{mode_col}_mismatches": sl_mm,
        "cap_certain_mismatches": cc_mm,
        "reply_cap_any_mismatches": rep_mm,
        "reply_cap_any_fp": rep_fp,
        "reply_cap_any_fn": rep_fn,
        "total_mismatches": sl_mm + cc_mm + rep_mm,
        "time_sec": round(time.perf_counter() - t0, 3),
        "in_csv": str(in_csv),
        "out_csv": str(out_csv),
    }


def evaluate_kb_v2_reference_csv(
    in_csv: Path,
    out_csv: Path,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
) -> dict[str, Any]:
    """Prüft `kb_v2_reference_small.csv` bit-exakt auf `safe_legal`, `cap_certain` & `reply_cap_any_0..24`."""
    return _evaluate_kb_tactics_csv(
        in_csv, out_csv, mode_col="safe_legal", use_given_moves=False, genome=genome, ticks=ticks
    )


def evaluate_kb_pess_v2_csv(
    in_csv: Path,
    out_csv: Path,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
) -> dict[str, Any]:
    """Prüft `kb_pess_v2_expected.csv` (`moves`, `cap_certain`, `reply_cap_any_0..24`) bit-exakt."""
    return _evaluate_kb_tactics_csv(
        in_csv, out_csv, mode_col="moves", use_given_moves=True, genome=genome, ticks=ticks
    )


# ---------------------------------------------------------------------------
# K-B v3: ROTDD + Weighted Model Counting (WMC) über unsichere Belegungen
# ---------------------------------------------------------------------------

_FULL_U32: np.uint32 = np.uint32(CG_FULL)
_NO_COL0_U32: np.uint32 = np.uint32(sum(1 << (r * 5 + c) for r in range(5) for c in range(1, 5)))
_NO_COL4_U32: np.uint32 = np.uint32(sum(1 << (r * 5 + c) for r in range(5) for c in range(0, 4)))
_TERNARY_GRID_CACHE: dict[int, np.ndarray] = {}


def _get_ternary_grid(k: int) -> np.ndarray:
    """Gibt das `(k, 3^k)`-Zuweisungsgitter (`0=empty, 1=me, 2=op`) aus dem Cache zurück."""
    if k not in _TERNARY_GRID_CACHE:
        n = 3**k
        idx = np.arange(n, dtype=np.int32)
        grid = np.empty((k, n), dtype=np.uint8)
        for j in range(k):
            grid[j] = (idx // (3**j)) % 3
        _TERNARY_GRID_CACHE[k] = grid
    return _TERNARY_GRID_CACHE[k]


def _adj_vec_u32(m: np.ndarray) -> np.ndarray:
    """Bit-parallele 4-Nachbarschafts-Maske auf 5x5-Bitbrettern."""
    return (
        (m << np.uint32(5))
        | (m >> np.uint32(5))
        | ((m & _NO_COL4_U32) << np.uint32(1))
        | ((m & _NO_COL0_U32) >> np.uint32(1))
    ) & _FULL_U32


def _flood_vec_u32(stones: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Bit-parallele Komponenten-Expansion (Flood-Fill bis zum Fixpunkt)."""
    cur = seeds & stones
    while True:
        nxt = cur | (_adj_vec_u32(cur) & stones)
        if np.array_equal(nxt, cur):
            return cur
        cur = nxt


def _atari_mask_vec_u32(defender: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """Bit-parallele Bestimmung aller 1-Freiheits-Punkte (Atari) aller `defender`-Gruppen."""
    rem = defender.copy()
    atari = np.zeros_like(defender)
    while np.any(rem):
        lsb = rem & ((~rem) + np.uint32(1))
        grp = _flood_vec_u32(defender, lsb)
        rem ^= grp
        libs = _adj_vec_u32(grp) & empty
        is_one = (libs != 0) & ((libs & (libs - np.uint32(1))) == 0)
        atari |= np.where(is_one, libs, np.uint32(0))
    return atari


def parse_kb_probs(probs_str: str) -> list[tuple[int, float, float, float]]:
    """Parst `q:p_empty/p_me/p_op;...` in normierte `(q, pe, pm, po)`-Tupel."""
    s = probs_str.strip()
    if not s:
        return []
    out: list[tuple[int, float, float, float]] = []
    for part in s.split(";"):
        q_s, p_s = part.split(":")
        pe_raw, pm_raw, po_raw = (float(x) for x in p_s.split("/"))
        norm = pe_raw + pm_raw + po_raw
        if norm <= 0.0:
            raise ValueError(f"Non-positive probability sum in '{part}'")
        out.append((int(q_s), pe_raw / norm, pm_raw / norm, po_raw / norm))
    return out


def evaluate_kb_prob_v3_provenet(
    me_arr: Sequence[int] | np.ndarray,
    op_arr: Sequence[int] | np.ndarray,
    unc_arr: Sequence[int] | np.ndarray,
    moves_arr: Sequence[int] | np.ndarray,
    probs_list: Sequence[str | Sequence[tuple[int, float, float, float]]],
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Berechnet `(p_cap, p_rep, p_ill)` exakt via ProveNet `LayerStack` + board-geteiltem ROTDD-WMC."""
    me_v = np.asarray(me_arr, dtype=np.uint32).ravel() & _FULL_U32
    op_v = np.asarray(op_arr, dtype=np.uint32).ravel() & _FULL_U32
    unc_v = np.asarray(unc_arr, dtype=np.uint32).ravel() & _FULL_U32
    moves_v = np.asarray(moves_arr, dtype=np.uint32).ravel() & _FULL_U32
    n_boards = int(len(me_v))
    if not (len(op_v) == len(unc_v) == len(moves_v) == len(probs_list) == n_boards):
        raise ValueError("Mismatched input lengths for evaluate_kb_prob_v3_provenet")

    p_cap = np.zeros((n_boards, CG_CELLS), dtype=np.float64)
    p_rep = np.zeros((n_boards, CG_CELLS), dtype=np.float64)
    p_ill = np.zeros((n_boards, CG_CELLS), dtype=np.float64)
    if n_boards == 0:
        return p_cap, p_rep, p_ill, {
            "det_rows": 0,
            "unc_rows": 0,
            "total_tdd_nodes": 0,
            "total_raw_leaves": 0,
            "avg_tdd_nodes_per_unc_board": 0.0,
            "compression_ratio": 1.0,
            "layerstack_cert_mismatches": 0,
        }

    g = _get_default_genome() if genome is None else np.asarray(genome, dtype=np.uint16)
    not_u = (~unc_v) & _FULL_U32
    me_cert_v = me_v & not_u
    op_cert_v = op_v & not_u

    # 10.5-B ProveNet LayerStack Zertifikat für sichere Schlagzüge (p_cap == 1.0)
    _, cap_opt = evaluate_cg_legal_cap_provenet(
        me_cert_v, op_cert_v, genome=g, ticks=ticks, chunk_size=chunk_size
    )
    cap_certain = cap_opt & not_u & moves_v

    # Phase 1: Deterministische Zeilen (unc == 0) direkt auf dem 10.5-B LayerStack
    det_indices = np.nonzero(unc_v == 0)[0]
    layerstack_cert_mismatches = 0
    if len(det_indices) > 0:
        leg_d, cap_d, rep_d = evaluate_cg_boards_provenet(
            me_v[det_indices], op_v[det_indices], genome=g, ticks=ticks, chunk_size=chunk_size
        )
        for pos, bi in enumerate(det_indices.tolist()):
            mv = int(moves_v[bi])
            leg_i = int(leg_d[pos])
            cap_i = int(cap_d[pos])
            rep_row = rep_d[pos]
            cc_i = int(cap_certain[bi])
            while mv:
                lsb = mv & -mv
                a = lsb.bit_length() - 1
                mv ^= lsb
                if not ((leg_i >> a) & 1):
                    p_ill[bi, a] = 1.0
                elif (cap_i >> a) & 1:
                    p_cap[bi, a] = 1.0
                elif int(rep_row[a]) != 0:
                    p_rep[bi, a] = 1.0
                if ((cc_i >> a) & 1) and p_cap[bi, a] != 1.0:
                    layerstack_cert_mismatches += 1

    # Phase 2: Unsichere Zeilen (unc != 0) via exaktem ROTDD + WMC
    unc_indices = np.nonzero(unc_v != 0)[0]
    total_tdd_nodes = 0
    total_raw_leaves = 0
    for bi in unc_indices.tolist():
        raw_p = probs_list[bi]
        if isinstance(raw_p, str):
            plist = parse_kb_probs(raw_p)
        else:
            plist = []
            for q, pe, pm, po in raw_p:
                norm = float(pe) + float(pm) + float(po)
                if norm <= 0.0:
                    raise ValueError(f"Non-positive probability sum for point {q}")
                plist.append((int(q), float(pe) / norm, float(pm) / norm, float(po) / norm))
        k = len(plist)
        if k == 0:
            raise ValueError(f"Row {bi} has unc={int(unc_v[bi])} but empty probs")

        m_assign = 3**k
        grid = _get_ternary_grid(k)
        me_s = np.full(m_assign, me_cert_v[bi], dtype=np.uint32)
        op_s = np.full(m_assign, op_cert_v[bi], dtype=np.uint32)
        for j, (q, _pe, _pm, _po) in enumerate(plist):
            qb = np.uint32(1 << q)
            me_s |= np.where(grid[j] == 1, qb, np.uint32(0))
            op_s |= np.where(grid[j] == 2, qb, np.uint32(0))
        em_s = _FULL_U32 ^ (me_s | op_s)

        cap_s = _atari_mask_vec_u32(op_s, em_s)
        me_atari_s = _atari_mask_vec_u32(me_s, em_s)

        # Gemeinsamer ROTDD-DAG über alle Züge a in moves: Terminale 0=SAFE, 1=CAP, 2=REP, 3=ILL
        uniq: dict[tuple[int, int, int, int], int] = {}
        wmc_val: list[tuple[float, float, float]] = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ]

        mv = int(moves_v[bi])
        cc_i = int(cap_certain[bi])
        n_moves_i = mv.bit_count()
        total_raw_leaves += m_assign * n_moves_i

        while mv:
            lsb = mv & -mv
            a = lsb.bit_length() - 1
            mv ^= lsb
            bit_a = np.uint32(lsb)

            is_empty = (em_s & bit_a) != 0
            is_cap = is_empty & ((cap_s & bit_a) != 0)
            out = np.full(m_assign, 3, dtype=np.uint8)
            out[is_cap] = 1

            need_check = is_empty & (~is_cap)
            if np.any(need_check):
                idx_nc = np.nonzero(need_check)[0]
                em2 = em_s[idx_nc] ^ bit_a
                me2 = me_s[idx_nc] | bit_a
                g_a = _flood_vec_u32(me2, np.full(len(idx_nc), bit_a, dtype=np.uint32))
                libs_a = _adj_vec_u32(g_a) & em2
                is_leg = libs_a != 0
                other_atari = (me_atari_s[idx_nc] & (~bit_a)) != 0
                self_atari = (libs_a & (libs_a - np.uint32(1))) == 0
                out[idx_nc] = np.where(~is_leg, 3, np.where(other_atari | self_atari, 2, 0)).astype(
                    np.uint8
                )

            cur_ids = out.tolist()
            for j in range(k - 1, -1, -1):
                _q, pe, pm, po = plist[j]
                step = len(cur_ids) // 3
                nxt_ids: list[int] = []
                for idx in range(step):
                    lo = cur_ids[idx]
                    mid = cur_ids[idx + step]
                    hi = cur_ids[idx + 2 * step]
                    if lo == mid == hi:
                        nxt_ids.append(lo)
                    else:
                        key = (j, lo, mid, hi)
                        nid = uniq.get(key)
                        if nid is None:
                            nid = len(wmc_val)
                            uniq[key] = nid
                            l0, l1, l2 = wmc_val[lo]
                            m0, m1, m2 = wmc_val[mid]
                            h0, h1, h2 = wmc_val[hi]
                            wmc_val.append(
                                (
                                    pe * l0 + pm * m0 + po * h0,
                                    pe * l1 + pm * m1 + po * h1,
                                    pe * l2 + pm * m2 + po * h2,
                                )
                            )
                        nxt_ids.append(nid)
                cur_ids = nxt_ids

            pc, pr, pi = wmc_val[cur_ids[0]]
            p_cap[bi, a] = pc
            p_rep[bi, a] = pr
            p_ill[bi, a] = pi
            if (cc_i >> a) & 1:
                if abs(pc - 1.0) > 1e-12 or pr > 1e-12 or pi > 1e-12:
                    layerstack_cert_mismatches += 1

        total_tdd_nodes += len(wmc_val) - 4

    n_unc = int(len(unc_indices))
    stats = {
        "det_rows": int(len(det_indices)),
        "unc_rows": n_unc,
        "total_tdd_nodes": total_tdd_nodes,
        "total_raw_leaves": total_raw_leaves,
        "avg_tdd_nodes_per_unc_board": round(total_tdd_nodes / max(1, n_unc), 2),
        "compression_ratio": round(total_raw_leaves / max(1, total_tdd_nodes), 2),
        "layerstack_cert_mismatches": layerstack_cert_mismatches,
    }
    return p_cap, p_rep, p_ill, stats


def evaluate_kb_prob_v3_csv(
    in_csv: Path,
    out_csv: Path,
    genome: np.ndarray | None = None,
    ticks: int = KB_TICKS,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Prüft `kb_prob_v3_expected.csv` (4126 × 80 Spalten) via ROTDD-WMC + 10.5-B `LayerStack`."""
    t0 = time.perf_counter()
    me_l: list[int] = []
    op_l: list[int] = []
    unc_l: list[int] = []
    moves_l: list[int] = []
    probs_raw: list[str] = []

    cap_cols = [f"p_cap_{a}" for a in range(CG_CELLS)]
    rep_cols = [f"p_rep_{a}" for a in range(CG_CELLS)]
    ill_cols = [f"p_ill_{a}" for a in range(CG_CELLS)]
    exp_cap_l: list[list[float]] = []
    exp_rep_l: list[list[float]] = []
    exp_ill_l: list[list[float]] = []
    has_expected = False

    with in_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = set(reader.fieldnames or ())
        has_expected = all(c in fnames for c in cap_cols + rep_cols + ill_cols)
        for row in reader:
            me_l.append(int(row["me"]))
            op_l.append(int(row["op"]))
            unc_l.append(int(row["uncertain"]))
            moves_l.append(int(row["moves"]))
            probs_raw.append(row["probs"])
            if has_expected:
                exp_cap_l.append([float(row[c]) for c in cap_cols])
                exp_rep_l.append([float(row[c]) for c in rep_cols])
                exp_ill_l.append([float(row[c]) for c in ill_cols])

    me_arr = np.asarray(me_l, dtype=np.uint32)
    op_arr = np.asarray(op_l, dtype=np.uint32)
    unc_arr = np.asarray(unc_l, dtype=np.uint32)
    moves_arr = np.asarray(moves_l, dtype=np.uint32)

    p_cap, p_rep, p_ill, stats = evaluate_kb_prob_v3_provenet(
        me_arr, op_arr, unc_arr, moves_arr, probs_raw, genome=genome, ticks=ticks
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["me", "op", "uncertain", "moves", "probs"] + cap_cols + rep_cols + ill_cols)
        for i in range(int(len(me_arr))):
            row_out: list[Any] = [
                int(me_arr[i]),
                int(op_arr[i]),
                int(unc_arr[i]),
                int(moves_arr[i]),
                probs_raw[i],
            ]
            row_out.extend(f"{float(v):.9f}" for v in p_cap[i].tolist())
            row_out.extend(f"{float(v):.9f}" for v in p_rep[i].tolist())
            row_out.extend(f"{float(v):.9f}" for v in p_ill[i].tolist())
            w.writerow(row_out)

    max_abs_err = 0.0
    cap_mm = rep_mm = ill_mm = exact_9dp_diffs = 0
    if has_expected:
        exp_cap = np.asarray(exp_cap_l, dtype=np.float64)
        exp_rep = np.asarray(exp_rep_l, dtype=np.float64)
        exp_ill = np.asarray(exp_ill_l, dtype=np.float64)
        d_cap = np.abs(p_cap - exp_cap)
        d_rep = np.abs(p_rep - exp_rep)
        d_ill = np.abs(p_ill - exp_ill)
        max_abs_err = float(max(d_cap.max(initial=0.0), d_rep.max(initial=0.0), d_ill.max(initial=0.0)))
        cap_mm = int(np.count_nonzero(d_cap > tol))
        rep_mm = int(np.count_nonzero(d_rep > tol))
        ill_mm = int(np.count_nonzero(d_ill > tol))
        r_cap = np.round(p_cap, 9)
        r_rep = np.round(p_rep, 9)
        r_ill = np.round(p_ill, 9)
        exact_9dp_diffs = int(
            np.count_nonzero(np.abs(r_cap - exp_cap) > 5e-10)
            + np.count_nonzero(np.abs(r_rep - exp_rep) > 5e-10)
            + np.count_nonzero(np.abs(r_ill - exp_ill) > 5e-10)
        )

    n_rows = int(len(me_arr))
    return {
        "rows": n_rows,
        "prob_entries": n_rows * 3 * CG_CELLS,
        "tol": tol,
        "max_abs_err": max_abs_err,
        "cap_tol_mismatches": cap_mm,
        "rep_tol_mismatches": rep_mm,
        "ill_tol_mismatches": ill_mm,
        "tol_mismatches": cap_mm + rep_mm + ill_mm,
        "exact_9dp_diffs": exact_9dp_diffs,
        "time_sec": round(time.perf_counter() - t0, 3),
        "in_csv": str(in_csv),
        "out_csv": str(out_csv),
        **stats,
    }


# ---------------------------------------------------------------------------
# Formale 6-Theorem AIG / SAT Verifikation über alle 3^N (5x5 / 3x3) Bretter
# ---------------------------------------------------------------------------


def _build_symbolic_board_inputs(
    mgr: AIGManager,
    n_board: int,
    name_prefix: str = "b",
    with_ch1_rm: bool = False,
) -> tuple[list[int], list[int], list[int], list[int], list[BV16]]:
    """Erzeugt disjunkte `(is_stone, is_empty, rm0, rm1)` Variablen + symbolische `I_down`."""
    is_stone = [mgr.new_var(f"{name_prefix}_st_{c}") for c in range(n_board)]
    is_empty_raw = [mgr.new_var(f"{name_prefix}_em_{c}") for c in range(n_board)]
    # Erzwinge Disjunktheit is_stone & is_empty == 0 ohne Vorbedingungs-Explosion
    is_empty = [mgr.and_(is_empty_raw[c], is_stone[c] ^ 1) for c in range(n_board)]
    rm0 = [mgr.new_var(f"{name_prefix}_rm0_{c}") for c in range(n_board)]
    rm1 = (
        [mgr.new_var(f"{name_prefix}_rm1_{c}") for c in range(n_board)]
        if with_ch1_rm
        else [CONST_FALSE] * n_board
    )

    i_down: list[BV16] = []
    for c in range(n_board):
        non_wall = mgr.or_(is_stone[c], is_empty[c])
        b0 = is_stone[c]
        b1 = non_wall
        b2 = mgr.or_(is_stone[c], mgr.and_(is_empty[c], rm0[c] ^ 1))
        b3 = mgr.or_(is_stone[c], mgr.and_(is_empty[c], rm1[c] ^ 1)) if with_ch1_rm else non_wall
        hi_bits = (non_wall,) * 11
        i_down.append((b0, b1, b2, b3, *hi_bits, is_stone[c]))
    # Sentinel-Zelle n_board immer 0x0000
    i_down.append(mgr.bv_const(0))
    return is_stone, is_empty, rm0, rm1, i_down


def _pack_proof(pr: ProofResult) -> dict[str, Any]:
    return {
        "status": pr.status,
        "tier": pr.tier,
        "vars": int(pr.cone_vars),
        "gates": int(pr.cone_gates),
        "time_sec": float(pr.time_sec),
    }


def _aggregate_proofs(results: Sequence[ProofResult]) -> dict[str, Any]:
    """Aggregiert Pro-Zelle-Beweise zu einem exakten Theorem-Zertifikat."""
    status = "PROVED"
    for r in results:
        if r.status != "PROVED":
            status = r.status
            break
    tiers = sorted({r.tier for r in results})
    tier = tiers[0] if len(tiers) == 1 else f"per_cell({'+'.join(tiers)})"
    return {
        "status": status,
        "tier": tier,
        "vars": max(int(r.cone_vars) for r in results),
        "gates": sum(int(r.cone_gates) for r in results),
        "time_sec": round(sum(float(r.time_sec) for r in results), 4),
    }


def _all_and(mgr: AIGManager, lits: Sequence[int]) -> int:
    acc = CONST_TRUE
    for lit in lits:
        acc = mgr.and_(acc, lit)
    return acc


def verify_kb_provenet_formal(genome: np.ndarray | None = None) -> dict[str, Any]:
    """Beweist formal 6 Sicherheits-, Isolations-, Induktions- und Vollständigkeitstheoreme."""
    g = _get_default_genome() if genome is None else np.asarray(genome, dtype=np.uint16)
    topo5 = OrthGrid2D(5, 5, periodic=False)
    topo3 = OrthGrid2D(3, 3, periodic=False)
    theorems: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Thm 1 & Thm 2: Sentinel stets 0 & Null-Leak über Wände (5x5, 3^25 Bretter)
    # ------------------------------------------------------------------
    mgr12 = AIGManager()
    st12, em12, _r0_12, _r1_12, id12 = _build_symbolic_board_inputs(mgr12, 25, "t12")
    tr12 = unroll_stack_symbolic(
        mgr12, topo5, g, num_layers=1, ticks=10,
        i_down_per_tick=[id12 for _ in range(10)],
        o_init_mode="zero", coupling_mode="opcode", isa_bits=12,
    )
    o12 = tr12.o_layers[0]
    p_sent = mgr12.bv_eq_const(o12[25], 0)
    theorems["sentinel_always_zero"] = _pack_proof(prove_always_true(mgr12, p_sent))

    wall_props = []
    for c in range(25):
        is_wall = mgr12.and_(st12[c] ^ 1, em12[c] ^ 1)
        wall_props.append(mgr12.or_(is_wall ^ 1, mgr12.bv_eq_const(o12[c], 0)))
    theorems["wall_zero_leak_all_cells"] = _aggregate_proofs(
        [prove_always_true(mgr12, wp) for wp in wall_props]
    )

    # ------------------------------------------------------------------
    # Thm 3: 13-Kanal Bit-Isolation (5x5, 0% Übersprechen auf Kanal 0, pro Zelle)
    # ------------------------------------------------------------------
    mgr3 = AIGManager()
    st3_a = [mgr3.new_var(f"t3_st_{c}") for c in range(25)]
    em3_raw = [mgr3.new_var(f"t3_em_{c}") for c in range(25)]
    em3 = [mgr3.and_(em3_raw[c], st3_a[c] ^ 1) for c in range(25)]
    rm0_3 = [mgr3.new_var(f"t3_rm0_{c}") for c in range(25)]
    rm1_a = [mgr3.new_var(f"t3_rm1a_{c}") for c in range(25)]
    rm1_b = [mgr3.new_var(f"t3_rm1b_{c}") for c in range(25)]

    def _mk_id3(rm1_bits: list[int]) -> list[BV16]:
        arr: list[BV16] = []
        for c in range(25):
            nw = mgr3.or_(st3_a[c], em3[c])
            arr.append(
                (
                    st3_a[c],
                    nw,
                    mgr3.or_(st3_a[c], mgr3.and_(em3[c], rm0_3[c] ^ 1)),
                    mgr3.or_(st3_a[c], mgr3.and_(em3[c], rm1_bits[c] ^ 1)),
                    *(nw,) * 11,
                    st3_a[c],
                )
            )
        arr.append(mgr3.bv_const(0))
        return arr

    tr3_a = unroll_stack_symbolic(
        mgr3, topo5, g, num_layers=1, ticks=6,
        i_down_per_tick=[_mk_id3(rm1_a) for _ in range(6)],
        o_init_mode="zero", coupling_mode="opcode", isa_bits=12,
    )
    tr3_b = unroll_stack_symbolic(
        mgr3, topo5, g, num_layers=1, ticks=6,
        i_down_per_tick=[_mk_id3(rm1_b) for _ in range(6)],
        o_init_mode="zero", coupling_mode="opcode", isa_bits=12,
    )
    r3_iso = [
        prove_always_true(mgr3, mgr3.xor_(tr3_a.o_layers[0][c][2], tr3_b.o_layers[0][c][2]) ^ 1)
        for c in range(26)
    ]
    r3_em = [
        prove_always_true(
            mgr3,
            mgr3.or_(em3[c] ^ 1, mgr3.xor_(tr3_a.o_layers[0][c][2], rm0_3[c] ^ 1) ^ 1),
        )
        for c in range(25)
    ]
    theorems["channel_isolation_13ch"] = _aggregate_proofs(r3_iso + r3_em)

    # ------------------------------------------------------------------
    # Thm 4: Induktive Korrektheit (Closed-Group-Invarianz auf 3x3 über alle Zelltypen)
    # ------------------------------------------------------------------
    mgr4 = AIGManager()
    st4, em4, rm0_4, _r1_4, id4 = _build_symbolic_board_inputs(mgr4, 9, "t4")
    tr4 = unroll_stack_symbolic(
        mgr4, topo3, g, num_layers=1, ticks=6,
        i_down_per_tick=[id4 for _ in range(6)],
        o_init_mode="symbolic", coupling_mode="opcode", isa_bits=12,
    )
    n2l_4 = {name: (nid << 1) for nid, name in mgr4.var_names.items()}
    oi4 = [n2l_4[f"o_init_L0_c{c}[2]"] for c in range(10)]
    oo4 = [tr4.o_layers[0][c][2] for c in range(10)]

    base4 = [oi4[9] ^ 1]
    for c in range(9):
        wc = mgr4.and_(st4[c] ^ 1, em4[c] ^ 1)
        euc = mgr4.and_(em4[c], rm0_4[c] ^ 1)
        ebc = mgr4.and_(em4[c], rm0_4[c])
        base4.extend([
            mgr4.or_(wc ^ 1, oi4[c] ^ 1),
            mgr4.or_(euc ^ 1, oi4[c]),
            mgr4.or_(ebc ^ 1, oi4[c] ^ 1),
        ])
    closed4 = list(base4)
    for c in range(9):
        zs = mgr4.and_(st4[c], oi4[c] ^ 1)
        for nb in topo3.neighbors[c]:
            closed4.append(mgr4.or_(zs ^ 1, oi4[int(nb)] ^ 1))
    hyp4 = _all_and(mgr4, closed4)
    r4 = [
        prove_always_true(mgr4, mgr4.or_(hyp4 ^ 1, mgr4.xor_(oo4[c], oi4[c]) ^ 1))
        for c in range(10)
    ]
    theorems["inductive_soundness_closed_group"] = _aggregate_proofs(r4)

    # ------------------------------------------------------------------
    # Thm 5: Induktiver 1-Hop-Fortschritt (5x5, 3^25 Bretter × 2^26 O_init, pro Zelle)
    # ------------------------------------------------------------------
    mgr5 = AIGManager()
    st5, _em5, _rm0_5, _r1_5, id5 = _build_symbolic_board_inputs(mgr5, 25, "t5")
    tr5 = unroll_stack_symbolic(
        mgr5, topo5, g, num_layers=1, ticks=6,
        i_down_per_tick=[id5 for _ in range(6)],
        o_init_mode="symbolic", coupling_mode="opcode", isa_bits=12,
    )
    n2l_5 = {name: (nid << 1) for nid, name in mgr5.var_names.items()}
    oi5 = [n2l_5[f"o_init_L0_c{c}[2]"] for c in range(26)]
    oo5 = [tr5.o_layers[0][c][2] for c in range(26)]
    r5 = []
    for c in range(25):
        any_src = oi5[c]
        for nb in topo5.neighbors[c]:
            any_src = mgr5.or_(any_src, oi5[int(nb)])
        cond_c = mgr5.and_(st5[c], any_src)
        r5.append(prove_always_true(mgr5, mgr5.or_(cond_c ^ 1, oo5[c])))
    theorems["inductive_completeness_1hop_progress"] = _aggregate_proofs(r5)

    # ------------------------------------------------------------------
    # Thm 6: Ende-zu-Ende Äquivalenz gegen exaktes BFS auf OrthGrid2D(3, 3) (alle 3^9 Bretter)
    # ------------------------------------------------------------------
    mgr6 = AIGManager()
    st6, em6, rm0_6, _r1_6, id6 = _build_symbolic_board_inputs(mgr6, 9, "t6")
    ticks3 = 2 + 8 * 4
    tr6 = unroll_stack_symbolic(
        mgr6, topo3, g, num_layers=1, ticks=ticks3,
        i_down_per_tick=[id6 for _ in range(ticks3)],
        o_init_mode="zero", coupling_mode="opcode", isa_bits=12,
    )
    ref = [mgr6.and_(em6[c], rm0_6[c] ^ 1) for c in range(9)] + [CONST_FALSE]
    for _step in range(8):
        nxt_ref = list(ref)
        for c in range(9):
            nbr_or = ref[c]
            for nb in topo3.neighbors[c]:
                nbr_or = mgr6.or_(nbr_or, ref[int(nb)])
            nxt_ref[c] = mgr6.mux(st6[c], nbr_or, ref[c])
        ref = nxt_ref

    r6 = [prove_always_true(mgr6, mgr6.bv_eq_const(tr6.o_layers[0][9], 0))] + [
        prove_always_true(mgr6, mgr6.xor_(tr6.o_layers[0][c][2], ref[c]) ^ 1)
        for c in range(9)
    ]
    theorems["end_to_end_3x3_bfs_equivalence"] = _aggregate_proofs(r6)

    return {
        "all_proved": all(t["status"] == "PROVED" for t in theorems.values()),
        "theorems": theorems,
    }


# ---------------------------------------------------------------------------
# Bare-Metal C99 Export & Bit-Exakt-Verifikation (inkl. Live-Lookahead-API)
# ---------------------------------------------------------------------------


_C99_EVAL_WRAPPER = """
void kb_cg_run_wave(const uint16_t in26[26], uint16_t out26[26]) {
    kb_cg_liberty_wave_state_t st;
    memset(&st, 0, sizeof(st));
    (void)kb_cg_liberty_wave_run_ticks(&st, in26, KB_CG_LIBERTY_WAVE_TICKS);
    for (uint32_t c = 0u; c < 26u; ++c) {
        out26[c] = st.o[0][c];
    }
}

static uint32_t kb_cg_nbr_mask(uint32_t pt) {
    uint32_t m = 0u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint16_t nb = kb_cg_liberty_wave_nbrs[pt][k];
        if (nb < 25u) {
            m |= (1u << (uint32_t)nb);
        }
    }
    return m;
}

static uint32_t kb_cg_empty_nbrs(uint32_t empty_mask) {
    uint32_t m = 0u;
    for (uint32_t p = 0u; p < 25u; ++p) {
        if ((empty_mask >> p) & 1u) {
            m |= kb_cg_nbr_mask(p);
        }
    }
    return m & 0x01FFFFFFu;
}

static uint32_t kb_cg_run_chunk(
    uint32_t stone_mask,
    uint32_t empty_mask,
    const uint8_t pts[13],
    uint32_t count,
    int check_alive
) {
    uint16_t in26[26];
    uint16_t out26[26];
    for (uint32_t p = 0u; p < 25u; ++p) {
        const uint32_t bit = 1u << p;
        if (stone_mask & bit) {
            in26[p] = 0xFFFFu;
        } else if (empty_mask & bit) {
            in26[p] = 0x7FFEu;
        } else {
            in26[p] = 0x0000u;
        }
    }
    in26[25] = 0x0000u;
    for (uint32_t ch = 0u; ch < count; ++ch) {
        const uint8_t rm = pts[ch];
        if ((empty_mask >> rm) & 1u) {
            in26[rm] &= (uint16_t)(~(1u << (ch + 2u)));
        }
    }
    kb_cg_run_wave(in26, out26);

    uint32_t hit = 0u;
    for (uint32_t ch = 0u; ch < count; ++ch) {
        const uint8_t pt = pts[ch];
        uint32_t nbrs = kb_cg_nbr_mask((uint32_t)pt) & stone_mask;
        const uint32_t sh = ch + 2u;
        int ok = 0;
        while (nbrs) {
            uint32_t q = 0u;
            uint32_t tmp = nbrs;
            while ((tmp & 1u) == 0u) {
                tmp >>= 1u;
                ++q;
            }
            const uint32_t bit_val = ((uint32_t)out26[q] >> sh) & 1u;
            if ((check_alive && bit_val != 0u) || (!check_alive && bit_val == 0u)) {
                ok = 1;
                break;
            }
            nbrs &= (nbrs - 1u);
        }
        if (ok) {
            hit |= (1u << (uint32_t)pt);
        }
    }
    return hit;
}

static uint32_t kb_cg_query_points(
    uint32_t stone_mask,
    uint32_t empty_mask,
    uint32_t cand_mask,
    int check_alive
) {
    uint8_t pts[13];
    uint32_t cnt = 0u;
    uint32_t res = 0u;
    for (uint32_t p = 0u; p < 25u; ++p) {
        if ((cand_mask >> p) & 1u) {
            pts[cnt++] = (uint8_t)p;
            if (cnt == 13u) {
                res |= kb_cg_run_chunk(stone_mask, empty_mask, pts, cnt, check_alive);
                cnt = 0u;
            }
        }
    }
    if (cnt > 0u) {
        res |= kb_cg_run_chunk(stone_mask, empty_mask, pts, cnt, check_alive);
    }
    return res;
}

void kb_cg_eval_board(
    uint32_t me,
    uint32_t op,
    uint32_t *out_legal,
    uint32_t *out_cap,
    uint32_t out_reply_cap[25]
) {
    const uint32_t full = 0x01FFFFFFu;
    me &= full;
    op &= full;
    const uint32_t empty = full ^ (me | op);

    uint32_t cap_cand = 0u;
    for (uint32_t p = 0u; p < 25u; ++p) {
        if (((empty >> p) & 1u) && (kb_cg_nbr_mask(p) & op)) {
            cap_cand |= (1u << p);
        }
    }
    const uint32_t cap = kb_cg_query_points(op, empty, cap_cand, 0);

    const uint32_t direct_lib = empty & kb_cg_empty_nbrs(empty);
    const uint32_t base_legal = cap | direct_lib;
    const uint32_t rem_empty = empty & ~base_legal;
    uint32_t leg_cand = 0u;
    for (uint32_t p = 0u; p < 25u; ++p) {
        if (((rem_empty >> p) & 1u) && (kb_cg_nbr_mask(p) & me)) {
            leg_cand |= (1u << p);
        }
    }
    const uint32_t legal = base_legal | kb_cg_query_points(me, empty, leg_cand, 1);

    for (uint32_t a = 0u; a < 25u; ++a) {
        const uint32_t bit_a = 1u << a;
        if (((legal & bit_a) == 0u) || ((cap & bit_a) != 0u)) {
            out_reply_cap[a] = 0u;
            continue;
        }
        const uint32_t me2 = me | bit_a;
        const uint32_t empty2 = empty ^ bit_a;
        uint32_t rep_cand = 0u;
        for (uint32_t b = 0u; b < 25u; ++b) {
            if (((empty2 >> b) & 1u) && (kb_cg_nbr_mask(b) & me2)) {
                rep_cand |= (1u << b);
            }
        }
        out_reply_cap[a] = kb_cg_query_points(me2, empty2, rep_cand, 0);
    }

    *out_legal = legal;
    *out_cap = cap;
}
"""


def export_kb_c99_and_verify(
    genome: np.ndarray | None,
    me_arr: np.ndarray,
    op_arr: np.ndarray,
    legal_ref: np.ndarray,
    cap_ref: np.ndarray,
    reply_ref: np.ndarray,
    out_c_path: Path,
    ticks: int = KB_TICKS,
    bench_iters: int = 200,
) -> dict[str, Any]:
    """Exportiert den 12-Bit Capture-Go Kernel nach Bare-Metal C99 und prüft bit-exakt."""
    g = _get_default_genome() if genome is None else np.asarray(genome, dtype=np.uint16)
    core_c_src = export_to_c99(
        "kb_cg_liberty_wave",
        g,
        _BASE_ORTH_5X5,
        num_layers=1,
        coupling_mode="opcode",
        ticks=ticks,
        out_cell=0,
        certificate_summary="Exp. 31 NetResearch K-B (7 instr / 10.5B ROM, 6/6 PROVED)",
        isa_bits=12,
    )
    # Ergänze <string.h> direkt nach <stdint.h> und hänge Live-Lookahead Wrapper an
    full_c_src = core_c_src.replace(
        "#include <stdint.h>\n",
        "#include <stdint.h>\n#include <string.h>\n",
        1,
    ) + _C99_EVAL_WRAPPER
    out_c_path.parent.mkdir(parents=True, exist_ok=True)
    out_c_path.write_text(full_c_src, encoding="utf-8")

    me_v = np.asarray(me_arr, dtype=np.uint32).ravel()
    op_v = np.asarray(op_arr, dtype=np.uint32).ravel()
    leg_v = np.asarray(legal_ref, dtype=np.uint32).ravel()
    cap_v = np.asarray(cap_ref, dtype=np.uint32).ravel()
    rep_v = np.asarray(reply_ref, dtype=np.uint32).reshape(len(me_v), CG_CELLS)
    n_boards = int(len(me_v))

    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_p = Path(tmp_d)
        tmp_core_c = tmp_p / "kb_core.c"
        tmp_core_c.write_text(core_c_src, encoding="utf-8")
        core_obj_sz = measure_c_object_size(tmp_core_c)

        tmp_full_c = tmp_p / "kb_full.c"
        tmp_full_c.write_text(full_c_src, encoding="utf-8")
        full_obj_sz = measure_c_object_size(tmp_full_c)

        # 1) Layer-0 Bit-Exaktheits-Check für 16 echte 13-Kanal Wellenvektoren
        sample_waves = []
        for idx in range(min(16, n_boards)):
            empty_i = CG_FULL ^ (int(me_v[idx]) | int(op_v[idx]))
            pts = [p for p in range(CG_CELLS) if (empty_i >> p) & 1][:KB_MAX_CHANNELS]
            sample_waves.append(encode_liberty_wave_input(int(op_v[idx]), empty_i, pts))
        while len(sample_waves) < 4:
            sample_waves.append(encode_liberty_wave_input(0, CG_FULL, [0]))
        wave_mat = np.stack(sample_waves, axis=0)
        core_check = compile_and_verify_c99(
            core_c_src,
            "kb_cg_liberty_wave",
            g,
            _BASE_ORTH_5X5,
            wave_mat,
            num_layers=1,
            coupling_mode="opcode",
            ticks=ticks,
            bench_iters=20000,
            isa_bits=12,
        )

        # 2) Vollständiger Board-Level-Harness über alle übergebenen Stellungen
        rows_c = []
        for i in range(n_boards):
            rep_s = ",".join(f"{int(v)}u" for v in rep_v[i].tolist())
            rows_c.append(f"    {{{int(me_v[i])}u, {int(op_v[i])}u, {int(leg_v[i])}u, {int(cap_v[i])}u, {{{rep_s}}}}}")
        cases_str = ",\n".join(rows_c)
        n_bench_boards = min(n_boards, 64)
        harness = f"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

{full_c_src}

typedef struct {{
    uint32_t me, op, legal, cap;
    uint32_t rep[25];
}} kb_case_t;

static const kb_case_t CASES[{n_boards}] = {{
{cases_str}
}};

int main(void) {{
    int mismatches = 0;
    uint32_t got_leg = 0u, got_cap = 0u;
    uint32_t got_rep[25];
    for (int i = 0; i < {n_boards}; ++i) {{
        kb_cg_eval_board(CASES[i].me, CASES[i].op, &got_leg, &got_cap, got_rep);
        if (got_leg != CASES[i].legal) ++mismatches;
        if (got_cap != CASES[i].cap) ++mismatches;
        for (int a = 0; a < 25; ++a) {{
            if (got_rep[a] != CASES[i].rep[a]) ++mismatches;
        }}
    }}
    clock_t t0 = clock();
    uint32_t sink = 0u;
    for (int it = 0; it < {bench_iters}; ++it) {{
        int bi = it % {max(1, n_bench_boards)};
        kb_cg_eval_board(CASES[bi].me, CASES[bi].op, &got_leg, &got_cap, got_rep);
        sink ^= got_leg ^ got_cap ^ got_rep[0];
    }}
    clock_t t1 = clock();
    double us_per_board = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1e6 / (double){max(1, bench_iters)};
    printf("%d %.3f %u\\n", mismatches, us_per_board, sink);
    return 0;
}}
"""
        main_c = tmp_p / "verify_kb_boards.c"
        exe_p = tmp_p / "verify_kb_boards.exe"
        main_c.write_text(harness, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", str(main_c), "-o", str(exe_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        run_p = subprocess.run([str(exe_p)], check=True, capture_output=True, text=True)
        parts = run_p.stdout.strip().split()
        board_mismatches = int(parts[0])
        us_per_board = float(parts[1])

    return {
        "boards_checked": n_boards,
        "masks_checked": n_boards * 27,
        "board_mismatches": board_mismatches,
        "core_wave_mismatches": int(core_check["mismatches"]),
        "total_mismatches": board_mismatches + int(core_check["mismatches"]),
        "wave_ns_per_call": float(core_check.get("ns_per_call", 0.0)),
        "board_us_per_call": us_per_board,
        "core_obj_size": core_obj_sz,
        "full_obj_size": full_obj_sz,
    }


def save_kb_summary_json(summary: dict[str, Any], out_path: Path) -> None:
    """Speichert kompakte Experiment-31-Ergebnisse als JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
