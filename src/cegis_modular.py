"""Experiment 28: Modulares & Hierarchisches CEGIS (Motor-Servo, 2D/3D-FCC Filter & Attention-Gate)."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Sequence

import numpy as np

from src.compression_tasks import (
    evaluate_latent_provenet,
    sample_camera_pose_batch,
    verify_latent_encoder_formal,
)
from src.continuous_tasks import epsilon_lexicase_select
from src.export import (
    compile_and_verify_c99,
    estimate_hardware_resources,
    export_to_c99,
    export_to_verilog,
    export_verilog_testbench,
    measure_c_object_size,
)
from src.fcc_tasks import (
    build_l2_mod_fcc_latent_cert_genome,
    decode_fcc_latent_words,
    evaluate_fcc_latent_provenet,
    sample_fcc_pose_batch,
    verify_fcc_latent_formal,
)
from src.graph_np import GraphTopology
from src.isa import (
    Op,
    Src,
    Src14,
    disassemble_instruction,
    disassemble_instruction_14,
    encode_instruction,
    encode_instruction_14,
)
from src.prove import AIGManager, BV16, CONST_FALSE, ProofResult, prove_always_true, unroll_stack_symbolic
from src.stack import LayerStack
from src.topology import BatchedTopology, FCCGrid3D, HexGrid2D, Ring1D
from src.visual_servo import VisualServoConfig, build_motor_servo_cert_genome, render_hex_camera_frame
from src.visual_servo_3d import VisualServo3DConfig, _generate_3d_episodes
from src.fcc_tasks import render_fcc_scene_frame


# ---------------------------------------------------------------------------
# Allgemeine, domänenunabhängige genetische Operatoren (12-Bit & 14-Bit ISA)
# ---------------------------------------------------------------------------


def _mutate_word_general(word: int, isa_bits: int, rng: np.random.Generator) -> np.uint16:
    """Allgemeine Wort-Mutation über alle 16 Opcodes und alle gültigen Quellfelder."""
    mask = 0x0FFF if isa_bits == 12 else 0x3FFF
    space = 1 << isa_bits
    w = int(word) & mask
    r = rng.random()
    if r < 0.28:
        bit = int(rng.integers(0, isa_bits))
        w ^= 1 << bit
    elif r < 0.50:
        w = int(rng.integers(0, space))
    elif r < 0.62:
        w = 0
    elif r < 0.76:
        # Nur Opcode mutieren
        w = (w & ~0x0F) | int(rng.integers(0, 16))
    elif r < 0.88:
        # Nur src_a mutieren
        if isa_bits == 12:
            w = (w & ~(0x07 << 4)) | (int(rng.integers(0, 8)) << 4)
        else:
            w = (w & ~(0x0F << 4)) | (int(rng.integers(0, 16)) << 4)
    else:
        # Nur src_b mutieren
        if isa_bits == 12:
            w = (w & ~(0x07 << 8)) | (int(rng.integers(0, 8)) << 8)
        else:
            w = (w & ~(0x0F << 9)) | (int(rng.integers(0, 16)) << 9)
    return np.uint16(w & mask)


def _mutate_genome_general(
    genome: np.ndarray, isa_bits: int, rng: np.random.Generator
) -> np.ndarray:
    """Allgemeine Genom-Mutation (Punktmutation, Mehrpunktmutation oder Slot-Swap)."""
    mask = np.uint16(0x0FFF if isa_bits == 12 else 0x3FFF)
    out = (np.asarray(genome, dtype=np.uint16) & mask).copy()
    flat = out.ravel()
    if rng.random() < 0.14 and flat.size >= 2:
        i, j = rng.choice(flat.size, size=2, replace=False)
        flat[i], flat[j] = flat[j], flat[i]
        return out
    n_mut = 1 if rng.random() < 0.70 else 2
    for idx in rng.choice(flat.size, size=min(n_mut, flat.size), replace=False):
        flat[int(idx)] = _mutate_word_general(int(flat[int(idx)]), isa_bits, rng)
    return out


def _crossover_general(
    p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    c = p1.copy()
    mask = rng.random(p1.shape) < 0.5
    c[mask] = p2[mask]
    return c


def _popcount16(arr: np.ndarray) -> np.ndarray:
    shifts = np.arange(16, dtype=np.uint16)
    axes = (..., None) if arr.ndim > 0 else (None,)
    return ((arr[..., None] >> shifts) & np.uint16(1)).sum(axis=-1)


def _decode_bits_le(cex: dict[str, int] | None, prefix: str, width: int) -> int:
    c = cex or {}
    val = 0
    for b in range(width):
        if c.get(f"{prefix}[{b}]", 0):
            val |= 1 << b
    return int(val)


# ---------------------------------------------------------------------------
# Aufgabe 1: Automatisches CEGIS eines zertifizierten Motor-Servos (Ring1D(2))
# ---------------------------------------------------------------------------


def verify_motor_servo_sign_cegis(genome: np.ndarray) -> dict[str, Any]:
    """Prüft Signum-Korrektheit des Motor-Servos auf `Ring1D(2)`: erst 6-Bit schnell, dann 15-Bit ROBDD."""
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    mod_len = int(g.shape[-1])
    topo = Ring1D(2)

    def _check_width(w_bits: int) -> tuple[ProofResult, ProofResult, ProofResult]:
        # t > r => (o0 != 0) & (o0[15] == 0)
        # t < r => o0[15] == 1
        # t == r => o0 == 0
        def _bv_w(mgr: AIGManager, name: str) -> BV16:
            return tuple(mgr.new_var(f"{name}[{i}]") for i in range(w_bits)) + (0,) * (16 - w_bits)

        mgr_gt = AIGManager()
        t_gt = _bv_w(mgr_gt, "tg")
        r_gt = _bv_w(mgr_gt, "rb")
        tr_gt = unroll_stack_symbolic(
            mgr_gt, topo, g, num_layers=1, ticks=mod_len,
            i_down_per_tick=[[t_gt, r_gt] for _ in range(mod_len)], o_init_mode="zero",
        )
        o_gt = tr_gt.o_layers[0][0]
        pos_int16 = mgr_gt.and_(mgr_gt.bv_nz(o_gt), o_gt[15] ^ 1)
        res_gt = prove_always_true(mgr_gt, mgr_gt.or_(mgr_gt.bv_ult(r_gt, t_gt) ^ 1, pos_int16))

        mgr_lt = AIGManager()
        t_lt = _bv_w(mgr_lt, "tg")
        r_lt = _bv_w(mgr_lt, "rb")
        tr_lt = unroll_stack_symbolic(
            mgr_lt, topo, g, num_layers=1, ticks=mod_len,
            i_down_per_tick=[[t_lt, r_lt] for _ in range(mod_len)], o_init_mode="zero",
        )
        o_lt = tr_lt.o_layers[0][0]
        res_lt = prove_always_true(mgr_lt, mgr_lt.or_(mgr_lt.bv_ult(t_lt, r_lt) ^ 1, o_lt[15]))

        mgr_eq = AIGManager()
        x_eq = _bv_w(mgr_eq, "tg")
        tr_eq = unroll_stack_symbolic(
            mgr_eq, topo, g, num_layers=1, ticks=mod_len,
            i_down_per_tick=[[x_eq, x_eq] for _ in range(mod_len)], o_init_mode="zero",
        )
        res_eq = prove_always_true(mgr_eq, mgr_eq.bv_eq(tr_eq.o_layers[0][0], mgr_eq.bv_const(0)))
        return res_gt, res_lt, res_eq

    r6_gt, r6_lt, r6_eq = _check_width(6)
    cexs: list[tuple[int, int]] = []
    for res, is_eq in ((r6_gt, False), (r6_lt, False), (r6_eq, True)):
        if res.status == "REFUTED":
            tg_v = _decode_bits_le(res.counterexample, "tg", 6)
            rb_v = tg_v if is_eq else _decode_bits_le(res.counterexample, "rb", 6)
            if (tg_v, rb_v) not in cexs:
                cexs.append((tg_v, rb_v))

    if r6_gt.status != "PROVED" or r6_lt.status != "PROVED" or r6_eq.status != "PROVED":
        return {
            "proved": False,
            "tier_reached": "6bit_audit",
            "results": {"gt": r6_gt, "lt": r6_lt, "eq": r6_eq},
            "counterexamples": cexs,
        }

    # Volle 15-Bit-Zertifizierung über 2^30 (t, r) in [0..32767]^2
    r15_gt, r15_lt, r15_eq = _check_width(15)
    for res, is_eq in ((r15_gt, False), (r15_lt, False), (r15_eq, True)):
        if res.status == "REFUTED":
            tg_v = _decode_bits_le(res.counterexample, "tg", 15)
            rb_v = tg_v if is_eq else _decode_bits_le(res.counterexample, "rb", 15)
            if (tg_v, rb_v) not in cexs:
                cexs.append((tg_v, rb_v))

    ok15 = (r15_gt.status == "PROVED") and (r15_lt.status == "PROVED") and (r15_eq.status == "PROVED")
    return {
        "proved": ok15,
        "tier_reached": "15bit_2^30",
        "results": {"gt": r15_gt, "lt": r15_lt, "eq": r15_eq},
        "counterexamples": cexs,
    }


def _eval_motor_pool(pop: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """Vektorisierte Fehler-Matrix `(P, C)` für den Motor-Servo-CEGIS-Pool."""
    p, _, mod_len = pop.shape
    c_n = len(pairs)
    btopo = BatchedTopology(Ring1D(2), p * c_n)
    stack = LayerStack(
        topology=btopo, num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=mod_len, init_mode="zero",
    )
    assert stack.memory is not None
    mem = np.repeat(pop[:, None, :, :], c_n, axis=1).reshape(p * c_n, 1, mod_len)
    mem_full = np.repeat(mem[:, None, :, :], 2, axis=1).reshape(p * c_n * 2, 1, mod_len)
    stack.memory[:] = mem_full

    arr = np.asarray(pairs, dtype=np.uint16)
    i_flat = np.tile(arr, (p, 1)).ravel()
    for _ in range(mod_len):
        stack.step(i_down_bottom=i_flat)

    c0_idx = np.arange(p * c_n, dtype=np.intp) * 2
    o0 = stack.o[0, c0_idx].reshape(p, c_n)
    tg = arr[:, 0][None, :]
    rb = arr[:, 1][None, :]

    err = np.zeros((p, c_n), dtype=np.float64)
    pc_o = _popcount16(o0).astype(np.float64) / 16.0
    m_eq = tg == rb
    m_gt = tg > rb
    m_lt = tg < rb

    err = np.where(m_eq & (o0 != 0), 0.5 + 0.5 * pc_o, err)
    err = np.where(m_gt & (o0 == 0), 0.6, err)
    err = np.where(m_gt & (o0 >= 32768), 1.0, err)
    err = np.where(m_lt & (o0 == 0), 0.6, err)
    err = np.where(m_lt & (o0 > 0) & (o0 < 32768), 1.0, err)
    return err


def prune_motor_servo_cegis(genome: np.ndarray) -> np.ndarray:
    """Entfernt redundante Motor-Servo-Befehle unter Erhalt des formalen 2^30-Beweises."""
    g = (np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)).copy()
    for p in range(g.shape[1] - 1, -1, -1):
        if g[0, p] == 0:
            continue
        cand = g.copy()
        cand[0, p] = np.uint16(0)
        if verify_motor_servo_sign_cegis(cand)["proved"]:
            g = cand
    return g


def evolve_motor_servo_cegis(
    use_cegis: bool,
    pop_size: int = 192,
    generations: int = 160,
    mod_len: int = 4,
    seed: int = 42,
    audit_every: int = 2,
) -> dict[str, Any]:
    """Synthetisiert einen formal zertifizierten Motor-Servo aus rein zufälliger Startpopulation."""
    rng = np.random.default_rng(seed)
    pool: list[tuple[int, int]] = [
        (0, 3), (3, 0), (2, 2), (5, 1), (1, 5), (6, 6), (4, 7), (7, 4),
    ]
    pop = rng.integers(0, 4096, size=(pop_size, 1, mod_len), dtype=np.uint16)
    # Minimaler Seed ohne Vorwissen: nur zufällige Programme + optional leere Start-Slots
    pop[0, 0, 0] = np.uint16(rng.integers(0, 4096))

    best_g = pop[0].copy()
    best_err = 999.0
    proved = False
    proved_gen: int | None = None
    history: list[dict[str, Any]] = []

    for gen in range(generations):
        err_mat = _eval_motor_pool(pop, pool)
        mean_err = err_mat.mean(axis=1)
        any_fail = np.any(err_mat > 0.0, axis=1).astype(np.float64)
        score = mean_err + 0.25 * any_fail
        bi = int(np.argmin(score))
        if float(mean_err[bi]) <= best_err:
            best_err = float(mean_err[bi])
            best_g = pop[bi].copy()

        # Alle vollständig auf aktuellem Pool fehlerfreien Kandidaten per Formal-Beweiser prüfen
        zero_idxs = np.flatnonzero(any_fail == 0.0)
        if use_cegis and (gen % audit_every == 0 or zero_idxs.size > 0):
            cand_indices = [int(zero_idxs[0])] if zero_idxs.size > 0 else [bi]
            for ci in cand_indices:
                v = verify_motor_servo_sign_cegis(pop[ci])
                if v["proved"]:
                    best_g = pop[ci].copy()
                    best_err = 0.0
                    proved = True
                    proved_gen = gen
                    break
                for cx in v["counterexamples"]:
                    if cx not in pool:
                        pool.append(cx)
            if proved:
                history.append({"gen": gen, "pool": len(pool), "best_err": 0.0, "proved": True})
                break

        history.append({"gen": gen, "pool": len(pool), "best_err": float(mean_err[bi]), "proved": False})

        elite_n = max(2, pop_size // 12)
        order = np.argsort(score)
        nxt = np.empty_like(pop)
        nxt[:elite_n] = pop[order[:elite_n]].copy()
        p1_sel = epsilon_lexicase_select(err_mat, pop_size - elite_n, rng)
        top_pool = max(4, pop_size // 4)
        for idx_o, k in enumerate(range(elite_n, pop_size)):
            p1 = pop[int(p1_sel[idx_o])]
            if rng.random() < 0.55:
                p2 = pop[int(order[int(rng.integers(0, top_pool))])]
                ch = _crossover_general(p1, p2, rng)
            else:
                ch = p1.copy()
            nxt[k] = _mutate_genome_general(ch, 12, rng)
        pop = nxt

    if not proved:
        # Abschlussprüfung auch für Standard-Evo (ohne CEGIS-Schleife während Evolution)
        v_fin = verify_motor_servo_sign_cegis(best_g)
        proved = bool(v_fin["proved"])
    pruned = prune_motor_servo_cegis(best_g) if proved else best_g.copy()

    # Empirische Überprüfung auf 1024 zufälligen uint15-Paaren
    rng_ev = np.random.default_rng(seed + 999)
    ev_pairs = [(int(rng_ev.integers(0, 32768)), int(rng_ev.integers(0, 32768))) for _ in range(1024)]
    ev_pairs += [(k, k) for k in (0, 1, 7, 15, 1024, 32767)]
    ev_err = _eval_motor_pool(pruned[None, ...], ev_pairs)[0]

    return {
        "use_cegis": use_cegis,
        "genome": pruned,
        "raw_genome": best_g,
        "proved": proved,
        "proved_gen": proved_gen,
        "pool_size": len(pool),
        "active_words": int(np.count_nonzero(pruned)),
        "active_bytes": round(int(np.count_nonzero(pruned)) * 1.5, 2),
        "disasm": [disassemble_instruction(int(w)) for w in pruned[0]],
        "eval_acc_1030": float(np.mean(ev_err == 0.0)),
        "history": history,
    }


# ---------------------------------------------------------------------------
# Aufgaben 2 & 3: 2D Hex (12-Bit) & 3D-FCC (14-Bit) Rausch- & Symmetrie-Filter
# ---------------------------------------------------------------------------


def _star_topology(isa_bits: int) -> GraphTopology:
    if isa_bits == 12:
        nbrs = np.array(
            [
                [1, 2, 3, 4, 5, 6],
                [7, 7, 7, 0, 7, 7],
                [7, 7, 7, 7, 0, 7],
                [7, 7, 7, 7, 7, 0],
                [0, 7, 7, 7, 7, 7],
                [7, 0, 7, 7, 7, 7],
                [7, 7, 0, 7, 7, 7],
                [7, 7, 7, 7, 7, 7],
            ],
            dtype=np.int32,
        )
        return GraphTopology(nbrs)
    nbrs14 = np.full((14, 12), 13, dtype=np.int32)
    nbrs14[0] = np.arange(1, 13, dtype=np.int32)
    for k in range(12):
        nbrs14[k + 1, (k + 6) % 12] = 0
    return GraphTopology(nbrs14)


_STAR8_TOPO = _star_topology(12)
_STAR14_TOPO = _star_topology(14)


def verify_axis_filter_cegis(genome: np.ndarray, isa_bits: int = 12) -> dict[str, Any]:
    """Prüft universelle Rausch-Unterdrückung (Thm-F2) & Achsen-Erkennung (Thm-F1) für 2D/3D-FCC."""
    mask = np.uint16(0x0FFF if isa_bits == 12 else 0x3FFF)
    g = np.asarray(genome, dtype=np.uint16) & mask
    mod_len = int(g.shape[-1])
    n_nbr = 6 if isa_bits == 12 else 12
    opp_idx = 3 if isa_bits == 12 else 6
    star = _STAR8_TOPO if isa_bits == 12 else _STAR14_TOPO

    # Thm-F2: Null False-Positives ~(c_on & n0_on & n_opp_on) => o0 == 0
    mgr2 = AIGManager()
    c_on = mgr2.new_var("c_on")
    nb_on = [mgr2.new_var(f"nb{k}_on") for k in range(n_nbr)]
    z16 = mgr2.bv_const(0)
    # Echte unterschiedliche Sensorwörter pro Zelle (MSB=1, LSB=1)
    c_word = mgr2.bv_mux(c_on, mgr2.bv_const(0x8531), z16)
    nb_words = [
        mgr2.bv_mux(nb_on[k], mgr2.bv_const((1 << 15) | ((k + 1) << 5) | 1), z16)
        for k in range(n_nbr)
    ]
    row2 = [c_word, *nb_words, z16]
    tr2 = unroll_stack_symbolic(
        mgr2, star, g, num_layers=1, ticks=mod_len,
        i_down_per_tick=[row2 for _ in range(mod_len)], o_init_mode="zero", isa_bits=isa_bits,
    )
    is_pos = mgr2.and_(c_on, mgr2.and_(nb_on[0], nb_on[opp_idx]))
    res_f2 = prove_always_true(mgr2, mgr2.or_(is_pos, mgr2.bv_eq(tr2.o_layers[0][0], z16)))

    # Thm-F1: Alle echten Zentren (c=1, N0=1, N_opp=1) über alle Koordinaten-Bits & Nachbarflags => o0 != 0
    mgr1 = AIGManager()
    z1 = mgr1.bv_const(0)
    if isa_bits == 12:
        rb = [mgr1.new_var(f"r[{i}]") for i in range(4)]
        cb = [mgr1.new_var(f"c[{i}]") for i in range(4)]
        coord_bv: BV16 = (1, 0, 0, 0, cb[0], cb[1], cb[2], cb[3], rb[0], rb[1], rb[2], rb[3], 0, 0, 0, 1)
    else:
        xb = [mgr1.new_var(f"x[{i}]") for i in range(3)]
        yb = [mgr1.new_var(f"y[{i}]") for i in range(3)]
        zb = [mgr1.new_var(f"z[{i}]") for i in range(3)]
        coord_bv = (1, 0, 0, zb[0], zb[1], zb[2], yb[0], yb[1], yb[2], xb[0], xb[1], xb[2], 0, 0, 0, 1)

    row1 = [coord_bv]
    for k in range(n_nbr):
        nb_const = mgr1.bv_const((1 << 15) | ((k + 1) << 5) | 1)
        if k in (0, opp_idx):
            row1.append(nb_const)
        else:
            f_k = mgr1.new_var(f"fn{k}")
            row1.append(mgr1.bv_mux(f_k, nb_const, z1))
    row1.append(z1)
    tr1 = unroll_stack_symbolic(
        mgr1, star, g, num_layers=1, ticks=mod_len,
        i_down_per_tick=[row1 for _ in range(mod_len)], o_init_mode="zero", isa_bits=isa_bits,
    )
    res_f1 = prove_always_true(mgr1, mgr1.bv_nz(tr1.o_layers[0][0]))

    cexs: list[tuple[int, ...]] = []
    if res_f2.status == "REFUTED" and res_f2.counterexample is not None:
        c = res_f2.counterexample
        # Var-IDs in mgr2: 1=c_on, 2..n_nbr+1=nb_on
        pat = tuple([int(c.get(1, 0))] + [int(c.get(k + 2, 0)) for k in range(n_nbr)])
        cexs.append(pat)
    if res_f1.status == "REFUTED" and res_f1.counterexample is not None:
        c = res_f1.counterexample
        # c=1, N0=1, N_opp=1; andere Nachbarn in mgr1 ab var-ID (9 in 2D, 10 in 3D)
        base_id = 9 if isa_bits == 12 else 10
        pat_bits = [1]
        vid = base_id
        for k in range(n_nbr):
            if k in (0, opp_idx):
                pat_bits.append(1)
            else:
                pat_bits.append(int(c.get(vid, 0)))
                vid += 1
        pat1 = tuple(pat_bits)
        if pat1 not in cexs:
            cexs.append(pat1)

    return {
        "proved": (res_f1.status == "PROVED") and (res_f2.status == "PROVED"),
        "thm_f1_true_center": res_f1,
        "thm_f2_noise_reject": res_f2,
        "counterexamples": cexs,
    }


def _eval_axis_filter_pool(
    pop: np.ndarray, patterns: Sequence[tuple[int, ...]], isa_bits: int
) -> np.ndarray:
    p, _, mod_len = pop.shape
    c_n = len(patterns)
    star = _STAR8_TOPO if isa_bits == 12 else _STAR14_TOPO
    n_cells = star.num_cells
    n_nbr = 6 if isa_bits == 12 else 12
    opp_idx = 3 if isa_bits == 12 else 6

    btopo = BatchedTopology(star, p * c_n)
    stack = LayerStack(
        topology=btopo, num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=mod_len, init_mode="zero", isa_bits=isa_bits,
    )
    assert stack.memory is not None
    mask = np.uint16(0x0FFF if isa_bits == 12 else 0x3FFF)
    mem = np.repeat((pop[:, None, :, :] & mask), c_n, axis=1).reshape(p * c_n, 1, mod_len)
    mem_full = np.repeat(mem[:, None, :, :], n_cells, axis=1).reshape(p * c_n * n_cells, 1, mod_len)
    stack.memory[:] = mem_full

    pat_arr = np.asarray(patterns, dtype=np.int32)  # (C, 1 + n_nbr)
    in_mat = np.zeros((c_n, n_cells), dtype=np.uint16)
    in_mat[:, 0] = np.where(pat_arr[:, 0] == 1, np.uint16(0x8531), np.uint16(0))
    for k in range(n_nbr):
        w_nb = np.uint16((1 << 15) | ((k + 1) << 5) | 1)
        in_mat[:, 1 + k] = np.where(pat_arr[:, 1 + k] == 1, w_nb, np.uint16(0))

    i_flat = np.tile(in_mat, (p, 1)).ravel()
    for _ in range(mod_len):
        stack.step(i_down_bottom=i_flat)

    c0_idx = np.arange(p * c_n, dtype=np.intp) * n_cells
    o0 = stack.o[0, c0_idx].reshape(p, c_n)
    is_pos = (pat_arr[:, 0] == 1) & (pat_arr[:, 1] == 1) & (pat_arr[:, 1 + opp_idx] == 1)
    pc_o = _popcount16(o0).astype(np.float64) / 16.0

    err = np.zeros((p, c_n), dtype=np.float64)
    err = np.where(is_pos[None, :] & (o0 == 0), 1.0, err)
    err = np.where((~is_pos[None, :]) & (o0 != 0), 0.5 + 0.5 * pc_o, err)
    return err


def _prune_axis_filter(genome: np.ndarray, isa_bits: int) -> np.ndarray:
    mask = np.uint16(0x0FFF if isa_bits == 12 else 0x3FFF)
    g = (np.asarray(genome, dtype=np.uint16) & mask).copy()
    for p in range(g.shape[1] - 1, -1, -1):
        if g[0, p] == 0:
            continue
        cand = g.copy()
        cand[0, p] = np.uint16(0)
        if verify_axis_filter_cegis(cand, isa_bits=isa_bits)["proved"]:
            g = cand
    return g


def evolve_axis_filter_cegis(
    use_cegis: bool,
    isa_bits: int = 12,
    pop_size: int = 160,
    generations: int = 140,
    mod_len: int = 4,
    seed: int = 42,
    audit_every: int = 2,
) -> dict[str, Any]:
    """Synthetisiert einen formal bewiesenen 2D-Hex- oder 3D-FCC-Symmetrie- & Rauschfilter."""
    rng = np.random.default_rng(seed)
    n_nbr = 6 if isa_bits == 12 else 12
    opp_idx = 3 if isa_bits == 12 else 6
    space = 1 << isa_bits

    # Sparsamer Initial-Trainingspool (absichtlich lückenhaft, damit Standard-Evo Shortcuts lernt)
    pool: list[tuple[int, ...]] = [
        (0,) * (1 + n_nbr),
        (1,) + (0,) * n_nbr,                                                       # Isoliertes Zentrum (Noise!)
        tuple([1] + [1 if k in (0, opp_idx) else 0 for k in range(n_nbr)]),        # Reine Achse (Pos)
        tuple([1] + [1 for _ in range(n_nbr)]),                                    # Vollcluster (Pos)
        tuple([1] + [1 if k == 0 else 0 for k in range(n_nbr)]),                   # Endpunkt N0 (Neg)
        tuple([1] + [1 if k == opp_idx else 0 for k in range(n_nbr)]),             # Endpunkt N_opp (Neg)
        tuple([0] + [1 if k in (0, opp_idx) else 0 for k in range(n_nbr)]),        # Lücke im Zentrum (Neg)
        tuple([1] + [1 if k in (0, 1, opp_idx) else 0 for k in range(n_nbr)]),     # Pos + 1 Extra
        tuple([1] + [1 if k in (0, opp_idx - 1, opp_idx) else 0 for k in range(n_nbr)]),
        tuple([1] + [1 if k == 1 else 0 for k in range(n_nbr)]),                   # Andere Achse-Hälfte (Neg)
    ]
    if n_nbr == 12:
        pool.append(tuple([1] + [1 if k in (0, 2, 6, 8) else 0 for k in range(12)]))

    pop = rng.integers(0, space, size=(pop_size, 1, mod_len), dtype=np.uint16)
    best_g = pop[0].copy()
    best_err = 999.0
    proved = False
    proved_gen: int | None = None
    history: list[dict[str, Any]] = []

    for gen in range(generations):
        err_mat = _eval_axis_filter_pool(pop, pool, isa_bits=isa_bits)
        mean_err = err_mat.mean(axis=1)
        any_fail = np.any(err_mat > 0.0, axis=1).astype(np.float64)
        score = mean_err + 0.25 * any_fail
        bi = int(np.argmin(score))
        if float(mean_err[bi]) <= best_err:
            best_err = float(mean_err[bi])
            best_g = pop[bi].copy()

        zero_idxs = np.flatnonzero(any_fail == 0.0)
        if use_cegis and (gen % audit_every == 0 or zero_idxs.size > 0):
            cand_indices = [int(zero_idxs[0])] if zero_idxs.size > 0 else [bi]
            for ci in cand_indices:
                v = verify_axis_filter_cegis(pop[ci], isa_bits=isa_bits)
                if v["proved"]:
                    best_g = pop[ci].copy()
                    best_err = 0.0
                    proved = True
                    proved_gen = gen
                    break
                for cx in v["counterexamples"]:
                    if cx not in pool:
                        pool.append(cx)
            if proved:
                history.append({"gen": gen, "pool": len(pool), "best_err": 0.0, "proved": True})
                break

        history.append({"gen": gen, "pool": len(pool), "best_err": float(mean_err[bi]), "proved": False})

        elite_n = max(2, pop_size // 12)
        order = np.argsort(score)
        nxt = np.empty_like(pop)
        nxt[:elite_n] = pop[order[:elite_n]].copy()
        p1_sel = epsilon_lexicase_select(err_mat, pop_size - elite_n, rng)
        top_pool = max(4, pop_size // 4)
        for idx_o, k in enumerate(range(elite_n, pop_size)):
            p1 = pop[int(p1_sel[idx_o])]
            if rng.random() < 0.55:
                p2 = pop[int(order[int(rng.integers(0, top_pool))])]
                ch = _crossover_general(p1, p2, rng)
            else:
                ch = p1.copy()
            nxt[k] = _mutate_genome_general(ch, isa_bits, rng)
        pop = nxt

    if not proved:
        proved = bool(verify_axis_filter_cegis(best_g, isa_bits=isa_bits)["proved"])
    pruned = _prune_axis_filter(best_g, isa_bits=isa_bits) if proved else best_g.copy()

    # Erschöpfende Messung über alle 2^(1+n_nbr) binären Nachbarkombinationen (128 in 2D / 8192 in 3D)
    n_pat = 1 << (1 + n_nbr)
    all_pats = [
        tuple((idx >> bit) & 1 for bit in range(1 + n_nbr))
        for idx in range(n_pat)
    ]
    exh_err = _eval_axis_filter_pool(pruned[None, ...], all_pats, isa_bits=isa_bits)[0]
    dis_fn = disassemble_instruction if isa_bits == 12 else disassemble_instruction_14

    return {
        "use_cegis": use_cegis,
        "isa_bits": isa_bits,
        "genome": pruned,
        "proved": proved,
        "proved_gen": proved_gen,
        "pool_size": len(pool),
        "active_words": int(np.count_nonzero(pruned)),
        "active_bytes": round(int(np.count_nonzero(pruned)) * (isa_bits / 8.0), 2),
        "disasm": [dis_fn(int(w)) for w in pruned[0]],
        "exhaustive_acc": float(np.mean(exh_err == 0.0)),
        "exhaustive_total": n_pat,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Aufgabe 4: Symmetrie-Lift + Hierarchisches Attention-Gate CEGIS
# ---------------------------------------------------------------------------


def _permute_word_neighbors(word: int, shift: int, isa_bits: int) -> np.uint16:
    """Äquivariante Permutation der Nachbar-Kanäle N_k -> N_{(k + shift) % n_nbr}."""
    n_nbr = 6 if isa_bits == 12 else 12
    w = int(word)
    if isa_bits == 12:
        w &= 0x0FFF
        op = w & 0x0F
        sa = (w >> 4) & 0x07
        na = (w >> 7) & 0x01
        sb = (w >> 8) & 0x07
        nb = (w >> 11) & 0x01
        if sa >= 2:
            sa = 2 + ((sa - 2 + shift) % n_nbr)
        if sb >= 2:
            sb = 2 + ((sb - 2 + shift) % n_nbr)
        return encode_instruction(op, sa, na, sb, nb)
    w &= 0x3FFF
    op = w & 0x0F
    sa = (w >> 4) & 0x0F
    na = (w >> 8) & 0x01
    sb = (w >> 9) & 0x0F
    nb = (w >> 13) & 0x01
    if 2 <= sa <= 13:
        sa = 2 + ((sa - 2 + shift) % n_nbr)
    if 2 <= sb <= 13:
        sb = 2 + ((sb - 2 + shift) % n_nbr)
    return encode_instruction_14(op, sa, na, sb, nb)


def lift_axis_filter_by_symmetry(axis_genome: np.ndarray, isa_bits: int = 12) -> list[list[np.uint16]]:
    """Hebt einen 1-Achsen-Filter via Gittersymmetrie (D_6 / O_h) auf alle 3 (2D) bzw. 6 (3D-FCC) Achsen."""
    g1 = np.asarray(axis_genome, dtype=np.uint16).ravel()
    n_axes = 3 if isa_bits == 12 else 6
    lifted: list[list[np.uint16]] = []
    for ax in range(n_axes):
        block = [_permute_word_neighbors(int(w), ax, isa_bits) for w in g1]
        lifted.append(block)
    return lifted


def assemble_cegis_latent_genome(
    axis_genome: np.ndarray,
    gate_6words: Sequence[int],
    isa_bits: int = 12,
) -> np.ndarray:
    """Baut aus dem CEGIS-Filter + Symmetrie-Lift + 6 Gate-Wörtern den kompletten 2D/3D Latent Encoder."""
    if len(gate_6words) != 6:
        raise ValueError(f"Expected 6 gate words (4 L1 + 2 L0), got {len(gate_6words)}")
    n_axes = 3 if isa_bits == 12 else 6
    mod_len = 72 if isa_bits == 12 else 144
    enc = encode_instruction if isa_bits == 12 else encode_instruction_14
    src_cls = Src if isa_bits == 12 else Src14

    lifted = lift_axis_filter_by_symmetry(axis_genome, isa_bits=isa_bits)
    ax_len = len(lifted[0])
    stride = ax_len + 5  # Filter + 4-Takt 1-Bit-Normalisierer + 1-Takt Hoare-Reset XOR(o, o)

    g = np.zeros((2, 2, mod_len), dtype=np.uint16)
    norm_prog = [
        enc(Op.COND_NZ, src_cls.O, 0, src_cls.O, 0),
        enc(Op.XOR, src_cls.O, 0, src_cls.O, 0),
        enc(Op.SELECT, src_cls.O, 1, src_cls.O, 0),
        enc(Op.SHR, src_cls.O, 0, src_cls.O, 0),
    ]
    reset_w = enc(Op.XOR, src_cls.O, 0, src_cls.O, 0)
    for ax_i, f_words in enumerate(lifted):
        base = ax_i * stride
        full_ax = f_words + norm_prog + [reset_w]
        for mod_i in (0, 1):
            g[0, mod_i, base : base + stride] = np.asarray(full_ax, dtype=np.uint16)

    # L1 sammelt an pc_c = ax_i * stride + ax_len + 4 den reinen 1-Bit-Achs-Treffer (parallel zu L0 XOR(o,o))
    for ax_i in range(n_axes):
        pc_c = ax_i * stride + ax_len + 4
        g[1, 0, pc_c] = enc(Op.OR, src_cls.O, 0, src_cls.DOWN, 0)
        if ax_i < n_axes - 1:
            g[1, 0, pc_c + 1] = enc(Op.ADD, src_cls.O, 0, src_cls.O, 0)

    # 6 CEGIS-synthetisierte Attention-Gate-Befehle (bei 14-Bit Re-Encoding der 12-Bit-Felder!)
    gate_base = n_axes * stride
    g1_words = []
    for gw in gate_6words:
        w12 = int(gw) & 0x0FFF
        if isa_bits == 12:
            g1_words.append(np.uint16(w12))
        else:
            op = w12 & 0x0F
            sa = (w12 >> 4) & 0x07
            na = (w12 >> 7) & 0x01
            sb = (w12 >> 8) & 0x07
            nb = (w12 >> 11) & 0x01
            g1_words.append(encode_instruction_14(op, sa, na, sb, nb))

    for k in range(4):
        g[1, 0, gate_base + k] = g1_words[k]
    g[0, 0, gate_base + 3] = g1_words[4]
    g[0, 1, gate_base + 3] = g1_words[5]

    # Standard-Flutung über alle Nachbarn zu Zelle 0
    flood_start = gate_base + 4
    n_nbr = 6 if isa_bits == 12 else 12
    sweeps = 6
    pc_ptr = flood_start
    for _ in range(sweeps):
        for k_nb in range(n_nbr):
            w_nb = enc(Op.OR, src_cls.O, 0, 2 + k_nb, 0)
            g[0, 0, pc_ptr] = w_nb
            g[1, 0, pc_ptr] = w_nb
            pc_ptr += 1

    return g


def _verify_gate_on_star(axis_genome_2d: np.ndarray, gate_6words: Sequence[int]) -> dict[str, Any]:
    g = assemble_cegis_latent_genome(axis_genome_2d, gate_6words, isa_bits=12)
    ax_len = int(np.asarray(axis_genome_2d).ravel().size)
    gate_ticks = 3 * (ax_len + 5) + 4  # End-Tick des L0/L1 Attention Gates

    def _coord_bv(mgr: AIGManager) -> BV16:
        rb = [mgr.new_var(f"r[{i}]") for i in range(4)]
        cb = [mgr.new_var(f"c[{i}]") for i in range(4)]
        return (1, 0, 0, 0, cb[0], cb[1], cb[2], cb[3], rb[0], rb[1], rb[2], rb[3], 0, 0, 0, 1)

    # Isoliertes Rauschvoxel
    mgr_n = AIGManager()
    cb_n = _coord_bv(mgr_n)
    z = mgr_n.bv_const(0)
    row_n = [cb_n] + [z] * 7
    tr_n = unroll_stack_symbolic(
        mgr_n, _STAR8_TOPO, g, num_layers=2, ticks=gate_ticks,
        i_down_per_tick=[row_n for _ in range(gate_ticks)],
        o_init_mode="zero", coupling_mode="modulative",
    )
    r_noise = prove_always_true(
        mgr_n,
        mgr_n.and_(
            mgr_n.bv_eq(tr_n.o_layers[0][0], z),
            mgr_n.and_(
                mgr_n.bv_eq(tr_n.o_layers[1][0], z),
                mgr_n.and_(
                    mgr_n.bv_eq(tr_n.o_layers[0][1], z),
                    mgr_n.bv_eq(tr_n.o_layers[1][1], z),
                ),
            ),
        ),
    )

    # PC-Fortsetzungs-Garantie auf Zelle 0 (L1 muss genau auf gate_ticks stehen)
    if tr_n.pc_states[0].get((0, gate_ticks), CONST_FALSE) != (CONST_FALSE ^ 1):
        return {"proved": False, "noise": r_noise, "classes": {}, "gate_ticks": gate_ticks}

    patterns = (("Hor_0", (0, 3), 4), ("Diag_60", (1, 4), 2), ("Diag_120", (2, 5), 1), ("Hex_Hub", (0, 1, 2, 3, 4, 5), 7))
    cls_res: dict[str, ProofResult] = {}
    for cls_name, act_nbs, exp_code in patterns:
        mgr_c = AIGManager()
        cb_c = _coord_bv(mgr_c)
        z_c = mgr_c.bv_const(0)
        on_nb = mgr_c.bv_const(0x8111)
        row_c = [cb_c] + [on_nb if k in act_nbs else z_c for k in range(6)] + [z_c]
        tr_c = unroll_stack_symbolic(
            mgr_c, _STAR8_TOPO, g, num_layers=2, ticks=gate_ticks,
            i_down_per_tick=[row_c for _ in range(gate_ticks)],
            o_init_mode="zero", coupling_mode="modulative",
        )
        if tr_c.pc_states[0].get((0, gate_ticks), CONST_FALSE) != (CONST_FALSE ^ 1):
            return {"proved": False, "noise": r_noise, "classes": cls_res, "gate_ticks": gate_ticks}
        ok_pose = mgr_c.bv_eq(tr_c.o_layers[0][0], cb_c)
        ok_or = mgr_c.bv_eq(tr_c.o_layers[1][0][1:4], mgr_c.bv_const(exp_code, width=3))
        ok_even = tr_c.o_layers[1][0][0] ^ 1
        prop_c = mgr_c.and_(mgr_c.and_(ok_pose, ok_or), ok_even)
        for nb_k in range(1, 7):
            prop_c = mgr_c.and_(prop_c, mgr_c.and_(mgr_c.bv_eq(tr_c.o_layers[0][nb_k], z_c), mgr_c.bv_eq(tr_c.o_layers[1][nb_k], z_c)))
        cls_res[cls_name] = prove_always_true(mgr_c, prop_c)

    ok = (r_noise.status == "PROVED") and all(r.status == "PROVED" for r in cls_res.values())
    if not ok:
        return {"proved": False, "noise": r_noise, "classes": cls_res, "gate_ticks": gate_ticks}

    # Echter Gitter-Check auf HexGrid2D(8, 8) (inkl. Relaiszellen & Flood)
    b_check = sample_camera_pose_batch(16, 8, 8, quadrants=(0, 1, 2, 3), n_noise=3, isolated_noise=True, rng=np.random.default_rng(1234))
    ev = evaluate_latent_provenet(g, b_check, num_layers=2, coupling_mode="modulative", ticks=gate_ticks + 36)
    return {"proved": ev["joint_exact_acc"] == 1.0, "noise": r_noise, "classes": cls_res, "gate_ticks": gate_ticks}


def verify_cegis_assembled_latent_formal(
    genome: np.ndarray, isa_bits: int = 12, ax_len: int = 4
) -> dict[str, Any]:
    """Formal-Zertifizierung des zusammengesetzten 2D- (5/5) bzw. 3D-FCC- (8/8) CEGIS Latent Encoders."""
    n_axes = 3 if isa_bits == 12 else 6
    gate_ticks = n_axes * (ax_len + 5) + 4
    star = _STAR8_TOPO if isa_bits == 12 else _STAR14_TOPO
    n_nbr = 6 if isa_bits == 12 else 12

    def _coord_bv(mgr: AIGManager) -> BV16:
        if isa_bits == 12:
            rb = [mgr.new_var(f"r[{i}]") for i in range(4)]
            cb = [mgr.new_var(f"c[{i}]") for i in range(4)]
            return (1, 0, 0, 0, cb[0], cb[1], cb[2], cb[3], rb[0], rb[1], rb[2], rb[3], 0, 0, 0, 1)
        xb = [mgr.new_var(f"x[{i}]") for i in range(3)]
        yb = [mgr.new_var(f"y[{i}]") for i in range(3)]
        zb = [mgr.new_var(f"z[{i}]") for i in range(3)]
        return (1, 0, 0, zb[0], zb[1], zb[2], yb[0], yb[1], yb[2], xb[0], xb[1], xb[2], 0, 0, 0, 1)

    mgr_n = AIGManager()
    cb_n = _coord_bv(mgr_n)
    z = mgr_n.bv_const(0)
    row_n = [cb_n] + [z] * (n_nbr + 1)
    tr_n = unroll_stack_symbolic(
        mgr_n, star, genome, num_layers=2, ticks=gate_ticks,
        i_down_per_tick=[row_n for _ in range(gate_ticks)],
        o_init_mode="zero", coupling_mode="modulative", isa_bits=isa_bits,
    )
    r_noise = prove_always_true(mgr_n, mgr_n.and_(mgr_n.bv_eq(tr_n.o_layers[0][0], z), mgr_n.bv_eq(tr_n.o_layers[1][0], z)))

    if isa_bits == 12:
        patterns: tuple[tuple[str, tuple[int, ...], int], ...] = (
            ("Hor_0", (0, 3), 4),
            ("Diag_60", (1, 4), 2),
            ("Diag_120", (2, 5), 1),
            ("Hex_Hub", (0, 1, 2, 3, 4, 5), 7),
        )
        m_width = 3
        nb_word = 0x8111
    else:
        patterns = (
            ("Axis_XY+", (0, 6), 32),
            ("Axis_XY-", (1, 7), 16),
            ("Axis_XZ+", (2, 8), 8),
            ("Axis_XZ-", (3, 9), 4),
            ("Axis_YZ+", (4, 10), 2),
            ("Axis_YZ-", (5, 11), 1),
            ("FCC_Cluster13", tuple(range(12)), 63),
        )
        m_width = 6
        nb_word = 0x8249

    cls_res: dict[str, Any] = {}
    for cls_name, act_nbs, exp_code in patterns:
        mgr_c = AIGManager()
        cb_c = _coord_bv(mgr_c)
        z_c = mgr_c.bv_const(0)
        on_nb = mgr_c.bv_const(nb_word)
        row_c = [cb_c] + [on_nb if k in act_nbs else z_c for k in range(n_nbr)] + [z_c]
        tr_c = unroll_stack_symbolic(
            mgr_c, star, genome, num_layers=2, ticks=gate_ticks,
            i_down_per_tick=[row_c for _ in range(gate_ticks)],
            o_init_mode="zero", coupling_mode="modulative", isa_bits=isa_bits,
        )
        ok_pose = mgr_c.bv_eq(tr_c.o_layers[0][0], cb_c)
        ok_or = mgr_c.bv_eq(tr_c.o_layers[1][0][1 : 1 + m_width], mgr_c.bv_const(exp_code, width=m_width))
        rc = prove_always_true(mgr_c, mgr_c.and_(ok_pose, ok_or))
        cls_res[cls_name] = {
            "status": rc.status,
            "tier": rc.tier,
            "vars": rc.cone_vars,
            "gates": rc.cone_gates,
            "time_sec": rc.time_sec,
        }

    return {
        "thm1_noise_rejection": {
            "status": r_noise.status,
            "tier": r_noise.tier,
            "vars": r_noise.cone_vars,
            "gates": r_noise.cone_gates,
            "time_sec": r_noise.time_sec,
        },
        "thm2_classes": cls_res,
        "gate_ticks": gate_ticks,
        "all_proved": (r_noise.status == "PROVED") and all(v["status"] == "PROVED" for v in cls_res.values()),
    }


def _verify_l1_modulator_all_6bit(l1_4words: Sequence[int]) -> ProofResult:
    """Beweist per `tier2_bitparallel` über alle 64 6-Bit-Masken `M in [0..63]`, dass L1 korrekt moduliert & M<<1 liefert."""
    g_wrap = np.zeros((1, 8), dtype=np.uint16)
    g_wrap[0, 0] = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    g_wrap[0, 1:5] = np.asarray(l1_4words, dtype=np.uint16) & np.uint16(0x0FFF)
    mgr = AIGManager()
    m_bits = [mgr.new_var(f"m[{i}]") for i in range(6)]
    m_bv: BV16 = (*m_bits, *([0] * 10))
    z16 = mgr.bv_const(0)
    row0 = [m_bv] + [z16] * 7
    rows_rest = [[z16] * 8 for _ in range(4)]

    tr3 = unroll_stack_symbolic(
        mgr, _STAR8_TOPO, g_wrap, num_layers=1, ticks=4,
        i_down_per_tick=[row0, *rows_rest[:3]], o_init_mode="zero",
    )
    tr4 = unroll_stack_symbolic(
        mgr, _STAR8_TOPO, g_wrap, num_layers=1, ticks=5,
        i_down_per_tick=[row0, *rows_rest], o_init_mode="zero",
    )
    m_nz = mgr.bv_nz(m_bv)
    ok_mid_par = mgr.bv_eq((tr3.o_layers[0][0][0],), (m_nz,))
    ok_end_bits = mgr.bv_eq(tr4.o_layers[0][0][1:7], tuple(m_bits))
    ok_end_even = tr4.o_layers[0][0][0] ^ 1
    prop = mgr.and_(ok_mid_par, mgr.and_(ok_end_bits, ok_end_even))
    for t_chk in (tr3, tr4):
        for nb_k in range(1, 7):
            prop = mgr.and_(prop, mgr.bv_eq(t_chk.o_layers[0][nb_k], z16))
    if tr4.pc_states[0].get((0, 5), CONST_FALSE) != (CONST_FALSE ^ 1):
        return ProofResult(status="REFUTED", tier="pc_trap", cone_vars=0, cone_gates=0, time_sec=0.0)
    return prove_always_true(mgr, prop)


def evolve_attention_gate_cegis(
    axis_genome_2d: np.ndarray,
    pop_size: int = 384,
    generations: int = 240,
    seed: int = 42,
) -> dict[str, Any]:
    """Entdeckt das 6-Wort L2_mod Attention Gate zweistufig: 4a (L1 Modulator 4W) -> 4b (L0 Gate 2W)."""
    rng = np.random.default_rng(seed)

    # --- Stufe 4a: L1 4-Wort Modulations-Emitter (über alle 64 6-Bit-Masken M, inkl. 2D & 3D-FCC) ---
    masks = [0, 1, 2, 4, 7, 8, 16, 32, 63]
    load_w = np.uint16(encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0))
    pop_l1 = rng.integers(0, 4096, size=(pop_size, 1, 4), dtype=np.uint16)
    best_l1 = pop_l1[0, 0].copy()
    best_l1_err = 999.0
    l1_proved = False
    l1_gen: int | None = None
    history: list[dict[str, Any]] = []

    cur_nm = -1
    stack_l1: LayerStack | None = None
    i0_l1 = np.empty(0, dtype=np.uint16)
    i_rest_l1 = np.empty(0, dtype=np.uint16)
    c0_l1 = np.empty(0, dtype=np.intp)

    for gen in range(generations):
        n_m = len(masks)
        if n_m != cur_nm:
            btopo_l1 = BatchedTopology(_STAR8_TOPO, pop_size * n_m)
            stack_l1 = LayerStack(
                topology=btopo_l1, num_layers=1, autonomous_top=True,
                num_mods=1, mod_len=8, init_mode="zero",
            )
            row0_l1 = np.zeros((n_m, 8), dtype=np.uint16)
            row0_l1[:, 0] = np.asarray(masks, dtype=np.uint16)
            i0_l1 = np.tile(row0_l1, (pop_size, 1)).ravel()
            i_rest_l1 = np.zeros_like(i0_l1)
            c0_l1 = np.arange(pop_size * n_m, dtype=np.intp) * 8
            cur_nm = n_m

        assert stack_l1 is not None and stack_l1.memory is not None and stack_l1.pc is not None and stack_l1.mod is not None
        mem = np.zeros((pop_size, n_m, 8, 1, 8), dtype=np.uint16)
        mem[:, :, :, 0, 0] = load_w
        mem[:, :, :, 0, 1:5] = pop_l1[:, None, None, 0, :]
        stack_l1.memory[:] = mem.reshape(-1, 1, 8)
        stack_l1.o.fill(0)
        stack_l1.cond.fill(False)
        stack_l1.pc.fill(0)
        stack_l1.mod.fill(0)

        stack_l1.step(i_down_bottom=i0_l1)
        nbr_dirty = np.zeros((pop_size, n_m), dtype=np.float64)
        for _ in range(3):
            stack_l1.step(i_down_bottom=i_rest_l1)
            o_s = stack_l1.o[0].reshape(pop_size, n_m, 8)
            nbr_dirty += (o_s[:, :, 1:7] != 0).mean(axis=2).astype(np.float64)
        o_mid = stack_l1.o[0, c0_l1].reshape(pop_size, n_m)

        stack_l1.step(i_down_bottom=i_rest_l1)
        o_end_all = stack_l1.o[0].reshape(pop_size, n_m, 8)
        nbr_dirty += (o_end_all[:, :, 1:7] != 0).mean(axis=2).astype(np.float64)
        o_end = o_end_all[:, :, 0]
        pc_end = stack_l1.pc[c0_l1].reshape(pop_size, n_m)

        m_arr = np.asarray(masks, dtype=np.uint16)[None, :]
        m_nz = (m_arr != 0).astype(np.uint16)
        err_mid = ((o_mid & np.uint16(1)) != m_nz).astype(np.float64)
        err_bits = (((o_end >> np.uint16(1)) & np.uint16(0x3F)) != m_arr).astype(np.float64) * 0.5 + 0.5 * (
            _popcount16(((o_end >> np.uint16(1)) & np.uint16(0x3F)) ^ m_arr).astype(np.float64) / 6.0
        )
        err_par = ((o_end & np.uint16(1)) != 0).astype(np.float64)
        err_pc = (pc_end != np.uint16(5)).astype(np.float64)
        err_nbr = np.clip(nbr_dirty / 4.0, 0.0, 1.0)
        # Informationserhaltung: M muss in o_mid injektiv unterscheidbar bleiben (verhindert 0xFFFF-Kollaps!)
        err_info = np.array(
            [1.0 - float(np.unique(o_mid[pi]).size) / float(n_m) for pi in range(pop_size)],
            dtype=np.float64,
        )[:, None]
        err_mat = np.concatenate((err_mid, err_bits, err_par, err_pc, err_nbr, err_info), axis=1)
        mean_err = err_mat.mean(axis=1)
        any_fail = np.any(err_mat > 0.0, axis=1).astype(np.float64)
        hard_pen = 1.5 * (err_pc.mean(axis=1) > 0).astype(np.float64) + 0.8 * (err_nbr.mean(axis=1) > 0).astype(np.float64)
        score = mean_err + 0.25 * any_fail + hard_pen
        bi = int(np.argmin(score))
        if float(mean_err[bi]) <= best_l1_err:
            best_l1_err = float(mean_err[bi])
            best_l1 = pop_l1[bi, 0].copy()

        zero_idxs = np.flatnonzero(any_fail == 0.0)
        if zero_idxs.size > 0:
            for ci in zero_idxs[:4]:
                pr = _verify_l1_modulator_all_6bit(pop_l1[int(ci), 0])
                if pr.status == "PROVED":
                    best_l1 = pop_l1[int(ci), 0].copy()
                    best_l1_err = 0.0
                    l1_proved = True
                    l1_gen = gen
                    break
                if pr.status == "REFUTED" and pr.counterexample is not None:
                    cex_m = _decode_bits_le(pr.counterexample, "m", 6)
                    if cex_m not in masks and len(masks) < 20:
                        masks.append(cex_m)
            if l1_proved:
                history.append({"stage": "L1", "gen": gen, "best_err": 0.0, "pool": len(masks), "proved": True})
                break

        history.append({"stage": "L1", "gen": gen, "best_err": float(mean_err[bi]), "pool": len(masks), "proved": False})

        elite_n = max(4, pop_size // 16)
        imm_n = max(16, pop_size // 8)
        n_breed = pop_size - elite_n - imm_n
        order = np.argsort(score)
        nxt = np.empty_like(pop_l1)
        nxt[:elite_n] = pop_l1[order[:elite_n]].copy()
        p1_sel = epsilon_lexicase_select(err_mat, n_breed, rng)
        top_pool = max(8, pop_size // 4)
        for idx_o, k in enumerate(range(elite_n, elite_n + n_breed)):
            p1 = pop_l1[int(p1_sel[idx_o])]
            if rng.random() < 0.55:
                p2 = pop_l1[int(order[int(rng.integers(0, top_pool))])]
                ch = _crossover_general(p1, p2, rng)
            else:
                ch = p1.copy()
            nxt[k] = _mutate_genome_general(ch, 12, rng)
        nxt[elite_n + n_breed :] = rng.integers(0, 4096, size=(imm_n, 1, 4), dtype=np.uint16)
        pop_l1 = nxt

    # --- Stufe 4b: L0 2-Wort Attention Gate ([L0_mod0, L0_mod1]) auf Star8 + Beweis ---
    ax_len = int(np.asarray(axis_genome_2d).ravel().size)
    stride = ax_len + 5
    gate_base = 3 * stride
    gate_ticks = gate_base + 4
    base_g = assemble_cegis_latent_genome(axis_genome_2d, [*best_l1.tolist(), 0, 0], isa_bits=12)
    mod_len = int(base_g.shape[2])

    scenarios = [
        (0x8531, (), 0, 0),
        (0x8241, (0, 3), 0x8241, 4),
        (0x8671, (1, 4), 0x8671, 2),
        (0x8151, (2, 5), 0x8151, 1),
        (0x8321, (0, 1, 2, 3, 4, 5), 0x8321, 7),
    ]
    n_scen = len(scenarios)
    in_mat = np.zeros((n_scen, 8), dtype=np.uint16)
    exp_l0 = np.array([s[2] for s in scenarios], dtype=np.uint16)
    for si, (cw, nbs, _, _) in enumerate(scenarios):
        in_mat[si, 0] = np.uint16(cw)
        for nb_k in nbs:
            in_mat[si, 1 + nb_k] = np.uint16(0x8111)

    p0_size = 96
    btopo_l0 = BatchedTopology(_STAR8_TOPO, p0_size * n_scen)
    stack_l0 = LayerStack(
        topology=btopo_l0, num_layers=2, autonomous_top=True,
        num_mods=2, mod_len=mod_len, init_mode="zero", coupling_mode="modulative",
    )
    assert stack_l0.layer_memories is not None and stack_l0.layer_pc is not None and stack_l0.layer_mod is not None
    i_flat_l0 = np.tile(in_mat, (p0_size, 1)).ravel()
    c0_l0 = np.arange(p0_size * n_scen, dtype=np.intp) * 8

    pop_l0 = rng.integers(0, 4096, size=(p0_size, 2), dtype=np.uint16)
    best_l0 = pop_l0[0].copy()
    best_l0_err = 999.0
    proved = False
    proved_gen: int | None = None

    for gen0 in range(60):
        mem0 = np.broadcast_to(base_g[:, None, None, :, :], (2, p0_size, n_scen, 2, mod_len)).copy()
        mem0[0, :, :, 0, gate_base + 3] = pop_l0[:, None, 0]
        mem0[0, :, :, 1, gate_base + 3] = pop_l0[:, None, 1]
        stack_l0.layer_memories[:] = np.repeat(mem0.reshape(2, p0_size * n_scen, 1, 2, mod_len), 8, axis=2).reshape(
            2, p0_size * n_scen * 8, 2, mod_len
        )
        stack_l0.o.fill(0)
        stack_l0.cond.fill(False)
        stack_l0.layer_pc.fill(0)
        stack_l0.layer_mod.fill(0)

        for _ in range(gate_ticks):
            stack_l0.step(i_down_bottom=i_flat_l0)

        o0_all = stack_l0.o[0].reshape(p0_size, n_scen, 8)
        o0 = o0_all[:, :, 0]
        o0_nbr = o0_all[:, :, 1:7]
        pc0 = stack_l0.layer_pc[0, c0_l0].reshape(p0_size, n_scen)

        err_l0 = (o0 != exp_l0[None, :]).astype(np.float64) * 0.5 + 0.5 * (
            _popcount16(o0 ^ exp_l0[None, :]).astype(np.float64) / 16.0
        )
        err_nbr = (o0_nbr != 0).mean(axis=2).astype(np.float64)
        err_pc = (pc0 != np.uint16(gate_ticks)).astype(np.float64)
        err_m0 = np.concatenate((err_l0, err_nbr, err_pc), axis=1)
        mean_e0 = err_m0.mean(axis=1)
        any_f0 = np.any(err_m0 > 0.0, axis=1).astype(np.float64)
        score0 = mean_e0 + 0.25 * any_f0 + 1.5 * (err_pc.mean(axis=1) > 0).astype(np.float64) + 0.8 * (err_nbr.mean(axis=1) > 0).astype(np.float64)
        bi0 = int(np.argmin(score0))
        if float(mean_e0[bi0]) <= best_l0_err:
            best_l0_err = float(mean_e0[bi0])
            best_l0 = pop_l0[bi0].copy()

        zero0 = np.flatnonzero(any_f0 == 0.0)
        if zero0.size > 0 and l1_proved:
            for ci in zero0[:3]:
                cand_6 = np.concatenate((best_l1, pop_l0[int(ci)]))
                v = _verify_gate_on_star(axis_genome_2d, cand_6)
                if v["proved"]:
                    best_l0 = pop_l0[int(ci)].copy()
                    best_l0_err = 0.0
                    proved = True
                    proved_gen = (l1_gen or 0) + gen0
                    break
            if proved:
                history.append({"stage": "L0", "gen": gen0, "best_err": 0.0, "pool": len(masks), "proved": True})
                break

        history.append({"stage": "L0", "gen": gen0, "best_err": float(mean_e0[bi0]), "pool": len(masks), "proved": False})
        elite0 = max(2, p0_size // 12)
        imm0 = max(8, p0_size // 8)
        n_b0 = p0_size - elite0 - imm0
        ord0 = np.argsort(score0)
        nxt0 = np.empty_like(pop_l0)
        nxt0[:elite0] = pop_l0[ord0[:elite0]].copy()
        p1_s0 = epsilon_lexicase_select(err_m0, n_b0, rng)
        for idx_o, k in enumerate(range(elite0, elite0 + n_b0)):
            p1 = pop_l0[int(p1_s0[idx_o])]
            ch = _crossover_general(p1, pop_l0[int(ord0[int(rng.integers(0, max(4, p0_size // 4)))])], rng) if rng.random() < 0.55 else p1.copy()
            nxt0[k] = _mutate_genome_general(ch, 12, rng)
        nxt0[elite0 + n_b0 :] = rng.integers(0, 4096, size=(imm0, 2), dtype=np.uint16)
        pop_l0 = nxt0

    best_gate = np.concatenate((best_l1, best_l0))
    return {
        "gate_words": best_gate,
        "proved": proved,
        "proved_gen": proved_gen,
        "l1_proved": l1_proved,
        "l1_gen": l1_gen,
        "l1_pool_size": len(masks),
        "best_err": best_l1_err + best_l0_err,
        "disasm": [disassemble_instruction(int(w)) for w in best_gate],
        "history": history,
    }


def run_monolithic_latent_cegis_control(
    pop_size: int = 64,
    generations: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Ehrliche Negativkontrolle: flache monolithische Suche über `(2, 2, 32)` ohne modulare Zerlegung."""
    rng = np.random.default_rng(seed)
    tr_batch = sample_camera_pose_batch(32, 8, 8, quadrants=(0, 3), n_noise=2, isolated_noise=True, rng=rng)
    b = tr_batch.batch_size
    topo = HexGrid2D(8, 8)
    btopo = BatchedTopology(topo, pop_size * b)
    mod_len = 32
    stack = LayerStack(
        topology=btopo, num_layers=2, autonomous_top=True,
        num_mods=2, mod_len=mod_len, init_mode="zero", coupling_mode="modulative",
    )
    assert stack.layer_memories is not None and stack.layer_pc is not None and stack.layer_mod is not None
    i_flat = np.tile(tr_batch.sensor_words, (pop_size, 1)).ravel()
    c0_idx = np.arange(pop_size * b, dtype=np.intp) * 64

    pop = rng.integers(0, 4096, size=(pop_size, 2, 2, mod_len), dtype=np.uint16)
    best_g = pop[0].copy()
    best_acc = 0.0

    for _ in range(generations):
        mem_l = np.transpose(pop, (1, 0, 2, 3))
        stack.layer_memories[:] = np.broadcast_to(
            mem_l[:, :, None, None, :, :], (2, pop_size, b, 64, 2, mod_len)
        ).reshape(2, pop_size * b * 64, 2, mod_len)
        stack.o.fill(0)
        stack.cond.fill(False)
        stack.layer_pc.fill(0)
        stack.layer_mod.fill(0)
        for _t in range(mod_len):
            stack.step(i_down_bottom=i_flat)
        o0 = stack.o[0, c0_idx].reshape(pop_size, b)
        o1 = stack.o[1, c0_idx].reshape(pop_size, b)
        pr = (o0 >> np.uint16(8)) & np.uint16(0xF)
        pc = (o0 >> np.uint16(4)) & np.uint16(0xF)
        pos_hit = (pr == tr_batch.pos_r[None, :]) & (pc == tr_batch.pos_c[None, :])
        joint_acc = pos_hit.mean(axis=1)
        bi = int(np.argmax(joint_acc))
        if float(joint_acc[bi]) > best_acc:
            best_acc = float(joint_acc[bi])
            best_g = pop[bi].copy()

        order = np.argsort(joint_acc)[::-1]
        elite = max(2, pop_size // 12)
        nxt = np.empty_like(pop)
        nxt[:elite] = pop[order[:elite]].copy()
        for k in range(elite, pop_size):
            p1 = pop[int(order[int(rng.integers(0, max(4, pop_size // 4)))])]
            nxt[k] = _mutate_genome_general(p1, 12, rng)
        pop = nxt

    ev_id = evaluate_latent_provenet(best_g, tr_batch, num_layers=2, coupling_mode="modulative", ticks=32)
    return {
        "search_space_bits": int(best_g.size * 12),
        "best_joint_exact_acc": float(ev_id["joint_exact_acc"]),
        "best_class_acc": float(ev_id["class_acc"]),
        "proved": False,
        "proved_theorems": 0,
    }


# ---------------------------------------------------------------------------
# End-to-End 2D/3D Closed-Loop Validierung & Bare-Metal C99-Export der CEGIS-Gehirne
# ---------------------------------------------------------------------------


def _eval_cegis_closed_loop_2d(
    cfg: VisualServoConfig,
    vis_g: np.ndarray,
    mot_g: np.ndarray,
    vis_ticks: int,
    seed: int = 404,
) -> dict[str, float]:
    from src.compression_tasks import decode_latent_words
    from src.visual_servo import _generate_episodes_initial_states, _summarize_closed_loop

    episodes = _generate_episodes_initial_states(cfg, seed=seed)
    topo = episodes[0]["topo"]
    b = len(episodes)
    n_c = topo.num_cells
    mot_len = int(mot_g.shape[1])

    v_stack = LayerStack(
        topology=BatchedTopology(topo, b), num_layers=2, autonomous_top=True,
        num_mods=int(vis_g.shape[1]), mod_len=int(vis_g.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=vis_g, isa_bits=12,
    )
    m_stack = LayerStack(
        topology=BatchedTopology(Ring1D(2), b * 3), num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=mot_len, init_mode="zero", shared_genome=mot_g, isa_bits=12,
    )
    v_c0 = np.arange(b, dtype=np.intp) * n_c
    m_c0 = np.arange(b * 3, dtype=np.intp) * 2

    rr = np.array([e["robot_init"][0] for e in episodes], dtype=np.int32)
    rc = np.array([e["robot_init"][1] for e in episodes], dtype=np.int32)
    ro = np.array([e["robot_init"][2] for e in episodes], dtype=np.int32)

    all_l1, all_ori, action_hits, latent_hits = [], [], [], []
    exact_reached = np.zeros(b, dtype=bool)
    for t in range(cfg.steps):
        swords = np.empty((b, n_c), dtype=np.uint16)
        tr_t = np.empty(b, dtype=np.int32)
        tc_t = np.empty(b, dtype=np.int32)
        to_t = np.empty(b, dtype=np.int32)
        for i, ep in enumerate(episodes):
            tr_i, tc_i, to_i = ep["target_traj"][t]
            tr_t[i], tc_t[i], to_t[i] = tr_i, tc_i, to_i
            _, sw = render_hex_camera_frame(
                cfg.height, cfg.width, tr_i, tc_i, to_i, n_noise=cfg.n_noise, isolated_noise=True,
                rng=np.random.default_rng(ep["noise_seeds"][t]), topo=topo,
            )
            swords[i] = sw

        v_stack.o.fill(0)
        v_stack.cond.fill(False)
        assert v_stack.layer_pc is not None and v_stack.layer_mod is not None
        v_stack.layer_pc.fill(0)
        v_stack.layer_mod.fill(0)
        i_flat = swords.ravel()
        for _ in range(vis_ticks):
            v_stack.step(i_down_bottom=i_flat)

        o0, o1 = v_stack.o[0, v_c0], v_stack.o[1, v_c0]
        valid = ((o0 >> np.uint16(15)) & np.uint16(1)) == 1
        pr, pc, pcls = decode_latent_words(o0, o1)
        latent_hits.append(float(np.mean(valid & (pr == tr_t) & (pc == tc_t) & (pcls == to_t))))

        ok_m = valid & (pcls >= 0)
        m_stack.o.fill(0)
        m_stack.cond.fill(False)
        assert m_stack.pc is not None and m_stack.mod is not None
        m_stack.pc.fill(0)
        m_stack.mod.fill(0)
        m_in = np.stack(
            (np.where(ok_m, pr, rr), rr, np.where(ok_m, pc, rc), rc, np.where(ok_m, pcls, ro), ro),
            axis=1,
        ).astype(np.uint16).ravel()
        for _ in range(mot_len):
            m_stack.step(i_down_bottom=m_in)
        cmds = np.sign(m_stack.o[0, m_c0].astype(np.int16).astype(np.int32)).reshape(b, 3)

        oracle = np.stack((np.sign(tr_t - rr), np.sign(tc_t - rc), np.sign(to_t - ro)), axis=1)
        action_hits.append(float(np.mean(np.all(cmds == oracle, axis=1))))

        rr = np.clip(rr + cmds[:, 0], 1, cfg.height - 2)
        rc = np.clip(rc + cmds[:, 1], 1, cfg.width - 2)
        ro = np.clip(ro + cmds[:, 2], 0, 3)
        l1 = np.abs(tr_t - rr) + np.abs(tc_t - rc)
        ori_ok = ro == to_t
        exact_reached |= (l1 == 0) & ori_ok
        all_l1.append(l1.astype(np.float64))
        all_ori.append(ori_ok.astype(np.float64))

    l1_mat = np.stack(all_l1, axis=1)
    ori_mat = np.stack(all_ori, axis=1)
    tail = max(1, min(6, cfg.steps // 3))
    caps = [bool(exact_reached[i] and np.all(l1_mat[i, -tail:] <= 1.0) and np.all(ori_mat[i, -tail:] > 0.5)) for i in range(b)]
    return _summarize_closed_loop(
        l1_mat[:, -tail:].mean(axis=1).tolist(),
        ori_mat[:, -tail:].mean(axis=1).tolist(),
        caps, action_hits, latent_hits,
    )


def _eval_cegis_closed_loop_3d(
    cfg: VisualServo3DConfig,
    vis3d_g: np.ndarray,
    mot_g: np.ndarray,
    vis_ticks: int,
    seed: int = 808,
) -> dict[str, float]:
    from src.visual_servo_3d import _summarize_3d_closed_loop

    episodes = _generate_3d_episodes(cfg, seed=seed)
    topo = episodes[0]["topo"]
    b = len(episodes)
    n_c = topo.num_cells
    mot_len = int(mot_g.shape[1])

    v_stack = LayerStack(
        topology=BatchedTopology(topo, b), num_layers=2, autonomous_top=True,
        num_mods=int(vis3d_g.shape[1]), mod_len=int(vis3d_g.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=vis3d_g, isa_bits=14,
    )
    m_stack = LayerStack(
        topology=BatchedTopology(Ring1D(2), b * 4), num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=mot_len, init_mode="zero", shared_genome=mot_g, isa_bits=12,
    )
    v_c0 = np.arange(b, dtype=np.intp) * n_c
    m_c0 = np.arange(b * 4, dtype=np.intp) * 2

    rx = np.array([e["robot_init"][0] for e in episodes], dtype=np.int32)
    ry = np.array([e["robot_init"][1] for e in episodes], dtype=np.int32)
    rz = np.array([e["robot_init"][2] for e in episodes], dtype=np.int32)
    ro = np.array([e["robot_init"][3] for e in episodes], dtype=np.int32)

    all_l1, all_ori, action_hits, latent_hits = [], [], [], []
    exact_reached = np.zeros(b, dtype=bool)
    for t in range(cfg.steps):
        swords = np.empty((b, n_c), dtype=np.uint16)
        tx_t = np.empty(b, dtype=np.int32)
        ty_t = np.empty(b, dtype=np.int32)
        tz_t = np.empty(b, dtype=np.int32)
        to_t = np.empty(b, dtype=np.int32)
        for i, ep in enumerate(episodes):
            c_idx, tx_i, ty_i, tz_i, to_i = ep["target_traj"][t]
            tx_t[i], ty_t[i], tz_t[i], to_t[i] = tx_i, ty_i, tz_i, to_i
            _, sw = render_fcc_scene_frame(
                topo, c_idx, to_i, n_noise=cfg.n_noise, isolated_noise=True,
                rng=np.random.default_rng(ep["noise_seeds"][t]),
            )
            swords[i] = sw

        v_stack.o.fill(0)
        v_stack.cond.fill(False)
        assert v_stack.layer_pc is not None and v_stack.layer_mod is not None
        v_stack.layer_pc.fill(0)
        v_stack.layer_mod.fill(0)
        i_flat = swords.ravel()
        for _ in range(vis_ticks):
            v_stack.step(i_down_bottom=i_flat)

        o0, o1 = v_stack.o[0, v_c0], v_stack.o[1, v_c0]
        valid = ((o0 >> np.uint16(15)) & np.uint16(1)) == 1
        px, py, pz, pcls = decode_fcc_latent_words(o0, o1)
        latent_hits.append(float(np.mean(valid & (px == tx_t) & (py == ty_t) & (pz == tz_t) & (pcls == to_t))))

        ok_m = valid & (pcls >= 0)
        m_stack.o.fill(0)
        m_stack.cond.fill(False)
        assert m_stack.pc is not None and m_stack.mod is not None
        m_stack.pc.fill(0)
        m_stack.mod.fill(0)
        m_in = np.stack(
            (np.where(ok_m, px, rx), rx, np.where(ok_m, py, ry), ry, np.where(ok_m, pz, rz), rz, np.where(ok_m, pcls, ro), ro),
            axis=1,
        ).astype(np.uint16).ravel()
        for _ in range(mot_len):
            m_stack.step(i_down_bottom=m_in)
        cmds = np.sign(m_stack.o[0, m_c0].astype(np.int16).astype(np.int32)).reshape(b, 4)

        oracle = np.stack((np.sign(tx_t - rx), np.sign(ty_t - ry), np.sign(tz_t - rz), np.sign(to_t - ro)), axis=1)
        action_hits.append(float(np.mean(np.all(cmds == oracle, axis=1))))

        rx = np.clip(rx + cmds[:, 0], 1, cfg.nx - 2)
        ry = np.clip(ry + cmds[:, 1], 1, cfg.nx - 2)
        rz = np.clip(rz + cmds[:, 2], 1, cfg.nx - 2)
        ro = np.clip(ro + cmds[:, 3], 0, 6)
        l1 = np.abs(tx_t - rx) + np.abs(ty_t - ry) + np.abs(tz_t - rz)
        ori_ok = ro == to_t
        exact_reached |= (l1 == 0) & ori_ok
        all_l1.append(l1.astype(np.float64))
        all_ori.append(ori_ok.astype(np.float64))

    tail = max(1, min(6, cfg.steps // 3))
    return _summarize_3d_closed_loop(
        np.stack(all_l1, axis=1), np.stack(all_ori, axis=1), exact_reached, action_hits, tail, latent_hits
    )


def validate_and_export_cegis_robotics(
    motor_g: np.ndarray,
    vis2d_g: np.ndarray,
    vis3d_g: np.ndarray,
    export_dir: Path,
    vis2d_ticks: int = 67,
    vis3d_ticks: int = 130,
) -> dict[str, Any]:
    """Evaluiert die komplett CEGIS-entdeckten 2D/3D Gehirne im Closed-Loop & exportiert C99/Verilog."""
    export_dir.mkdir(parents=True, exist_ok=True)
    mot_len = int(motor_g.shape[1])

    r2d_cfgs = [
        VisualServoConfig("id_clean", 8, 8, (0, 3), n_noise=0, steps=24, n_episodes=40, vision_ticks=vis2d_ticks),
        VisualServoConfig("ood_quad", 8, 8, (1, 2), n_noise=3, steps=24, n_episodes=40, vision_ticks=vis2d_ticks),
        VisualServoConfig("zs_12x12", 12, 12, (0, 1, 2, 3), n_noise=3, steps=32, n_episodes=40, vision_ticks=vis2d_ticks),
    ]
    res2d = {c.name: _eval_cegis_closed_loop_2d(c, vis2d_g, motor_g, vis_ticks=vis2d_ticks) for c in r2d_cfgs}

    r3d_cfgs = [
        VisualServo3DConfig("id_clean_6", 6, (0, 3, 5, 6), n_noise=0, steps=24, n_episodes=40, vision_ticks=vis3d_ticks),
        VisualServo3DConfig("ood_octants_6", 6, (1, 2, 4, 7), n_noise=4, steps=24, n_episodes=40, vision_ticks=vis3d_ticks),
        VisualServo3DConfig("zs_8x8x8", 8, (0, 1, 2, 3, 4, 5, 6, 7), n_noise=4, steps=32, n_episodes=40, vision_ticks=vis3d_ticks),
    ]
    res3d = {c.name: _eval_cegis_closed_loop_3d(c, vis3d_g, motor_g, vis_ticks=vis3d_ticks) for c in r3d_cfgs}

    # C99 & Verilog-2001 Export des CEGIS Motor-Servos
    topo_m = BatchedTopology(Ring1D(2), 3)
    m_hw = estimate_hardware_resources(motor_g, topo_m, num_layers=1, coupling_mode="opcode", isa_bits=12)
    m_c = export_to_c99(
        "cegis_motor_servo", motor_g, topo_m, num_layers=1, coupling_mode="opcode",
        ticks=mot_len, out_cell=0, certificate_summary="CEGIS 2^30 PROVED (Exp. 28)", isa_bits=12,
    )
    m_v = export_to_verilog(
        "cegis_motor_servo", motor_g, topo_m, num_layers=1, coupling_mode="opcode",
        out_cell=0, certificate_summary="CEGIS 2^30 PROVED (Exp. 28)", isa_bits=12,
    )
    (export_dir / "cegis_motor_servo.c").write_text(m_c, encoding="utf-8")
    (export_dir / "cegis_motor_servo.v").write_text(m_v, encoding="utf-8")

    rng = np.random.default_rng(777)
    test_in = rng.integers(0, 32768, size=(100, 6), dtype=np.uint16)
    test_in[:10, 0] = test_in[:10, 1]
    m_c99 = compile_and_verify_c99(
        m_c, "cegis_motor_servo", motor_g, topo_m, test_in,
        num_layers=1, coupling_mode="opcode", ticks=mot_len, bench_iters=100_000, isa_bits=12,
    )

    # Golden Verilog-Testbench
    st_ref = LayerStack(
        topology=topo_m, num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=mot_len, init_mode="zero", shared_genome=motor_g, isa_bits=12,
    )
    ref_w = np.empty(8, dtype=np.uint16)
    assert st_ref.pc is not None and st_ref.mod is not None
    for vi in range(8):
        st_ref.o.fill(0)
        st_ref.cond.fill(False)
        st_ref.pc.fill(0)
        st_ref.mod.fill(0)
        for _ in range(mot_len):
            st_ref.step(i_down_bottom=test_in[vi])
        ref_w[vi] = st_ref.o[0, 0]
    (export_dir / "cegis_motor_servo_tb.v").write_text(
        export_verilog_testbench("cegis_motor_servo", topo_m, test_in[:8], ref_w, ticks=mot_len),
        encoding="utf-8",
    )

    return {
        "closed_loop_2d": res2d,
        "closed_loop_3d": res3d,
        "motor_hw": m_hw,
        "motor_c99": m_c99,
    }
