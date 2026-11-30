"""Experiment 21: Architektur-Hebel (L1/L2/L3, Bootstrap-Seeding & Modulative Multi-ROM-Hierarchie)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.continuous_tasks import epsilon_lexicase_select
from src.ladder_tasks import (
    DEFAULT_BASE_TOPO,
    crossover_genomes,
    mutate_genome,
    sample_ladder_batch,
)
from src.mini_world import (
    WorldBatch,
    _compute_sensors,
    _finalize_scores,
    _step_physics,
    sample_world_batch,
)
from src.prove import AIGManager, prove_always_true, unroll_stack_symbolic
from src.robot_control import (
    CONTROL_TOPO,
    MOTOR_CELL,
    THETA_LIMIT,
    X_LIMIT,
    CartPoleBatch,
    compute_step_reward,
    decode_motor_force,
    encode_control_sensors,
    sample_cartpole_batch,
    step_cartpole_physics,
)
from src.stack import (
    LayerStack,
    build_l2_bootstrap_prefix,
    build_l3_bootstrap_prefix,
)
from src.topology import BatchedTopology, Topology

ARCHITECTURES: tuple[dict[str, Any], ...] = (
    {"name": "L1_op", "num_layers": 1, "coupling_mode": "opcode", "boot": False},
    {"name": "L2_op_raw", "num_layers": 2, "coupling_mode": "opcode", "boot": False},
    {"name": "L2_op_boot", "num_layers": 2, "coupling_mode": "opcode", "boot": True},
    {"name": "L3_op_raw", "num_layers": 3, "coupling_mode": "opcode", "boot": False},
    {"name": "L3_op_boot", "num_layers": 3, "coupling_mode": "opcode", "boot": True},
    {"name": "L2_mod", "num_layers": 2, "coupling_mode": "modulative", "boot": False},
    {"name": "L3_mod", "num_layers": 3, "coupling_mode": "modulative", "boot": False},
)

NUM_MODS = 2
MOD_LEN = 8
POP_SIZE = 36


def _init_population(
    arch: dict[str, Any], pop_size: int, rng: np.random.Generator
) -> np.ndarray:
    k_layers = int(arch["num_layers"])
    c_mode = str(arch["coupling_mode"])
    if c_mode == "opcode":
        pop = rng.integers(0, 4096, size=(pop_size, NUM_MODS, MOD_LEN), dtype=np.uint16)
        if arch["boot"]:
            n_seed = max(2, pop_size // 4)
            if k_layers == 2:
                pref = build_l2_bootstrap_prefix(NUM_MODS, MOD_LEN)
                pop[:n_seed, 0, :3] = pref[0, :3]
            elif k_layers == 3:
                pref = build_l3_bootstrap_prefix(NUM_MODS, MOD_LEN)
                pop[:n_seed, 0, :7] = pref[0, :7]
        return pop
    return rng.integers(0, 4096, size=(pop_size, k_layers, NUM_MODS, MOD_LEN), dtype=np.uint16)


def _breed_next_population(
    pop: np.ndarray,
    fit: np.ndarray,
    err_mat: np.ndarray,
    rng: np.random.Generator,
    coupling_mode: str,
) -> np.ndarray:
    p = pop.shape[0]
    elite_n = max(2, p // 12)
    order = np.argsort(fit)[::-1]
    next_pop = np.empty_like(pop)
    next_pop[:elite_n] = pop[order[:elite_n]].copy()
    top_pool = max(4, p // 4)
    p1_indices = epsilon_lexicase_select(err_mat, p - elite_n, rng)

    for idx_out, k in enumerate(range(elite_n, p)):
        p1 = pop[int(p1_indices[idx_out])]
        if coupling_mode == "opcode":
            if rng.random() < 0.55:
                p2 = pop[order[int(rng.integers(0, top_pool))]]
                child = crossover_genomes(p1, p2, rng)
            else:
                child = p1.copy()
            next_pop[k] = mutate_genome(child, rng)
        else:
            # Layer-weises Crossover & Mutation ueber K Layer-ROMs
            k_layers = pop.shape[1]
            if rng.random() < 0.55:
                p2 = pop[order[int(rng.integers(0, top_pool))]]
                child = np.empty_like(p1)
                for l_i in range(k_layers):
                    child[l_i] = (
                        crossover_genomes(p1[l_i], p2[l_i], rng)
                        if rng.random() < 0.5
                        else p1[l_i].copy()
                    )
            else:
                child = p1.copy()
            n_mut = 1 if rng.random() < 0.65 else min(k_layers, 2)
            for l_i in rng.choice(k_layers, size=n_mut, replace=False):
                child[int(l_i)] = mutate_genome(child[int(l_i)], rng)
            next_pop[k] = child
    return next_pop


def _make_batched_stack(
    base_topo: Topology,
    pop_size: int,
    batch_size: int,
    num_layers: int,
    coupling_mode: str,
    o_init_mode: str,
) -> tuple[LayerStack, np.ndarray]:
    total = pop_size * batch_size
    btopo = BatchedTopology(base_topo, total)
    stack = LayerStack(
        topology=btopo,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=NUM_MODS,
        mod_len=MOD_LEN,
        init_mode="zero",
        rng=np.random.default_rng(0),
        coupling_mode=coupling_mode,
    )
    if o_init_mode == "fixed_noise":
        o_base = np.random.default_rng(777).integers(
            1, 65536, size=(num_layers, base_topo.num_cells), dtype=np.uint16
        )
        o_init = np.tile(o_base, (1, total))
    else:
        o_init = np.zeros((num_layers, total * base_topo.num_cells), dtype=np.uint16)
    return stack, o_init


def _load_stack(
    stack: LayerStack,
    genomes: np.ndarray,
    pop_size: int,
    batch_size: int,
    base_cells: int,
    coupling_mode: str,
    o_init: np.ndarray,
) -> None:
    g = np.asarray(genomes, dtype=np.uint16) & np.uint16(0x0FFF)
    if coupling_mode == "opcode":
        mem = np.ascontiguousarray(
            np.broadcast_to(g[:, None, None, :, :], (pop_size, batch_size, base_cells, NUM_MODS, MOD_LEN))
        ).reshape(pop_size * batch_size * base_cells, NUM_MODS, MOD_LEN)
        assert stack.pc is not None and stack.mod is not None
        stack.memory = mem
        stack.pc.fill(0)
        stack.mod.fill(0)
    else:
        k_layers = stack.num_layers
        # g: (P, K, M, L) -> layer_memories: (K, P*B*C, M, L)
        mem_k = np.empty((k_layers, pop_size * batch_size * base_cells, NUM_MODS, MOD_LEN), dtype=np.uint16)
        for l_i in range(k_layers):
            mem_k[l_i] = np.ascontiguousarray(
                np.broadcast_to(g[:, l_i : l_i + 1, :, :][:, :, None, :, :], (pop_size, batch_size, base_cells, NUM_MODS, MOD_LEN))
            ).reshape(pop_size * batch_size * base_cells, NUM_MODS, MOD_LEN)
        assert stack.layer_pc is not None and stack.layer_mod is not None
        stack.layer_memories = mem_k
        stack.memory = mem_k[-1]
        stack.layer_pc.fill(0)
        stack.layer_mod.fill(0)
    stack.o = o_init.copy()
    stack.cond.fill(False)


# ---------------------------------------------------------------------------
# 1) sum2_eq Benchmark
# ---------------------------------------------------------------------------


def _eval_sum2(
    stack: LayerStack, o_init: np.ndarray, pop: np.ndarray, x: np.ndarray, y: np.ndarray, coupling_mode: str
) -> tuple[np.ndarray, np.ndarray]:
    p, b = pop.shape[0], x.shape[0]
    c = DEFAULT_BASE_TOPO.num_cells
    _load_stack(stack, pop, p, b, c, coupling_mode, o_init)
    i_base = np.zeros((b, c), dtype=np.uint16)
    i_base[:, : x.shape[1]] = x
    i_flat = np.tile(i_base, (p, 1)).ravel()
    for _ in range(12):
        stack.step(i_down_bottom=i_flat)
    out_idx = np.arange(p * b, dtype=np.intp) * c + (c - 1)
    preds = (stack.o[0, out_idx] & np.uint16(1)).reshape(p, b)
    corr = (preds == y[None, :]).astype(np.float64)
    return np.mean(corr, axis=1), 1.0 - corr


# ---------------------------------------------------------------------------
# 2) tmaze_mem Benchmark
# ---------------------------------------------------------------------------


def _eval_tmaze(
    stack: LayerStack, o_init: np.ndarray, pop: np.ndarray, batch: WorldBatch, coupling_mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p, b = pop.shape[0], batch.batch_size
    c = DEFAULT_BASE_TOPO.num_cells
    _load_stack(stack, pop, p, b, c, coupling_mode, o_init)
    n_total = p * b
    ep_idx = np.tile(np.arange(b, dtype=np.intp), p)
    r = batch.start_pos[ep_idx, 0].copy()
    c_pos = batch.start_pos[ep_idx, 1].copy()
    heading = batch.start_heading[ep_idx].copy()
    done = np.zeros(n_total, dtype=np.bool_)
    stage = np.zeros(n_total, dtype=np.intp)
    foods = np.zeros(n_total, dtype=np.int32)
    init_dist = np.abs(r - batch.goals[ep_idx, 0, 0]) + np.abs(c_pos - batch.goals[ep_idx, 0, 1])
    min_dist = init_dist.copy()
    min_row = r.copy()
    hit_right = np.zeros(n_total, dtype=np.bool_)
    hit_wrong = np.zeros(n_total, dtype=np.bool_)
    steps_left = np.zeros(n_total, dtype=np.int32)
    i_buf = np.zeros((n_total, c), dtype=np.uint16)
    out_idx = np.arange(n_total, dtype=np.intp) * c + (c - 1)

    for step_t in range(batch.max_steps):
        if np.all(done):
            break
        ag = batch.goals[ep_idx, stage]
        i_buf[:, :7] = _compute_sensors(batch, r, c_pos, heading, ag[:, 0], ag[:, 1], step_t, ep_idx)
        i_flat = i_buf.ravel()
        for _ in range(3):
            stack.step(i_down_bottom=i_flat)
        act = (stack.o[0, out_idx] & np.uint16(3)).astype(np.int32)
        _step_physics(batch, act, r, c_pos, heading, done, stage, foods, min_dist, min_row, hit_right, hit_wrong, steps_left, step_t, ep_idx)

    scores, info = _finalize_scores(batch, r, c_pos, stage, foods, min_dist, min_row, hit_right, hit_wrong, steps_left, init_dist, ep_idx)
    sc_mat = scores.reshape(p, b)
    return sc_mat.mean(axis=1), info["success"].reshape(p, b).mean(axis=1), -sc_mat


# ---------------------------------------------------------------------------
# 3 & 4) CartPole (full & blind_vel)
# ---------------------------------------------------------------------------


def _eval_cartpole(
    stack: LayerStack,
    o_init: np.ndarray,
    pop: np.ndarray,
    batch: CartPoleBatch,
    coupling_mode: str,
    stateful: bool,
    blind_vel: bool,
    ticks_per_step: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    p, b = pop.shape[0], batch.batch_size
    c = CONTROL_TOPO.num_cells
    _load_stack(stack, pop, p, b, c, coupling_mode, o_init)
    n_total = p * b
    ep_idx = np.tile(np.arange(b, dtype=np.intp), p)
    motor_idx = np.arange(n_total, dtype=np.intp) * c + MOTOR_CELL

    state = batch.init_state[ep_idx].copy()
    alive = np.ones(n_total, dtype=np.bool_)
    reward_sum = np.zeros(n_total, dtype=np.float64)

    for t in range(batch.max_steps):
        if not np.any(alive):
            break
        if not stateful:
            stack.o.fill(0)
            stack.cond.fill(False)
            if coupling_mode == "opcode":
                assert stack.pc is not None and stack.mod is not None
                stack.pc.fill(0)
                stack.mod.fill(0)
            else:
                assert stack.layer_pc is not None and stack.layer_mod is not None
                stack.layer_pc.fill(0)
                stack.layer_mod.fill(0)

        xref_t = batch.x_ref[ep_idx, t]
        sensors = encode_control_sensors(
            state[:, 0] - xref_t, state[:, 1], state[:, 2], state[:, 3], blind_vel=blind_vel
        )
        i_flat = sensors.ravel()
        for _ in range(ticks_per_step):
            stack.step(i_down_bottom=i_flat)
        force = np.where(alive, decode_motor_force(stack.o[0, motor_idx]), 0.0)
        nxt = step_cartpole_physics(
            state, force, batch.wind[ep_idx, t],
            gravity=batch.gravity, mass_cart=batch.mass_cart,
            mass_pole=batch.mass_pole, half_length=batch.half_length,
        )
        failed = (np.abs(nxt[:, 0]) > X_LIMIT) | (np.abs(nxt[:, 2]) > THETA_LIMIT)
        step_alive = alive & (~failed)
        reward_sum += compute_step_reward(nxt, xref_t, force, step_alive)
        alive = step_alive
        state = nxt

    per_ep_score = (reward_sum / float(batch.max_steps)).reshape(p, b)
    return per_ep_score.mean(axis=1), -per_ep_score


# ---------------------------------------------------------------------------
# Formale Beweisbarkeits-Analyse (opcode vs. modulative)
# ---------------------------------------------------------------------------


def _audit_cartpole_provability(
    name: str, genome: np.ndarray, num_layers: int, coupling_mode: str
) -> dict[str, Any]:
    mgr = AIGManager()
    ex = mgr.new_bv16("ex")
    xd = mgr.new_bv16("xd")
    th = mgr.new_bv16("th")
    thd = mgr.new_bv16("thd")

    # Domain bounds wie in Exp. 18 Thm 1: ex, xd in [-511..511], th, thd in [256..1720]
    def in_srange(bv: tuple[int, ...], lo: int, hi: int) -> int:
        # signed 16-bit comparison: lo <= bv <= hi
        p_lo = mgr.bv_slt(bv, mgr.bv_const(lo & 0xFFFF)) ^ 1
        p_hi = mgr.bv_slt(mgr.bv_const(hi & 0xFFFF), bv) ^ 1
        return mgr.and_(p_lo, p_hi)

    domain = mgr.and_(
        mgr.and_(in_srange(ex, -511, 511), in_srange(xd, -511, 511)),
        mgr.and_(in_srange(th, 256, 1720), in_srange(thd, 256, 1720)),
    )
    z16 = mgr.bv_const(0)
    tick_in = [ex, xd, th, thd, z16, z16, z16, z16]
    tr = unroll_stack_symbolic(
        mgr, CONTROL_TOPO, genome, num_layers=num_layers, ticks=5,
        i_down_per_tick=[tick_in] * 5, o_init_mode="zero", coupling_mode=coupling_mode,
    )
    motor_bv = tr.o_layers[0][MOTOR_CELL]
    # F > 0 <=> 0 <s motor_bv
    f_pos = mgr.bv_slt(z16, motor_bv)
    prop = mgr.or_(mgr.neg(domain), f_pos)
    res = prove_always_true(mgr, prop, max_conflicts=20_000)

    # Ursprungsgleichgewicht (0,0,0,0) -> F == 0
    mgr0 = AIGManager()
    tr0 = unroll_stack_symbolic(
        mgr0, CONTROL_TOPO, genome, num_layers=num_layers, ticks=5,
        i_down_per_tick=[[mgr0.bv_const(0)] * 8] * 5, o_init_mode="zero", coupling_mode=coupling_mode,
    )
    origin_zero = prove_always_true(mgr0, mgr0.bv_eq(tr0.o_layers[0][MOTOR_CELL], mgr0.bv_const(0)))
    return {
        "name": name,
        "num_layers": num_layers,
        "coupling_mode": coupling_mode,
        "thm1_status": res.status,
        "thm1_tier": res.tier,
        "thm1_vars": res.cone_vars,
        "thm1_gates": res.cone_gates,
        "thm1_time_sec": res.time_sec,
        "origin_zero_status": origin_zero.status,
    }


def main() -> None:
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Feste Validierungs- und Test-Splits fuer alle 7 Architekturen identisch!
    rng_data = np.random.default_rng(2026)
    x_val_s2, y_val_s2 = sample_ladder_batch("sum2_eq", 200, rng_data)
    x_test_s2, y_test_s2 = sample_ladder_batch("sum2_eq", 400, np.random.default_rng(9999))

    tm_val = sample_world_batch("tmaze_mem", 100, np.random.default_rng(5001))
    tm_test = sample_world_batch("tmaze_mem", 200, np.random.default_rng(6001))

    cp_val = sample_cartpole_batch(24, np.random.default_rng(7001), max_steps=160, ood=False)
    cp_id = sample_cartpole_batch(60, np.random.default_rng(8001), max_steps=300, ood=False)
    cp_ood = sample_cartpole_batch(60, np.random.default_rng(8002), max_steps=300, ood=True)

    summary_rows: list[dict[str, Any]] = []
    champions: dict[str, Any] = {}
    provability_rows: list[dict[str, Any]] = []

    for a_i, arch in enumerate(ARCHITECTURES):
        aname = str(arch["name"])
        k_l = int(arch["num_layers"])
        cmode = str(arch["coupling_mode"])
        rom_bytes = float((1 if cmode == "opcode" else k_l) * NUM_MODS * MOD_LEN * 1.5)
        t_arch = time.perf_counter()
        print(f"\n=== [{a_i+1}/{len(ARCHITECTURES)}] Architektur: {aname} (L={k_l}, {cmode}, {rom_bytes:.0f} B) ===", flush=True)

        # ---- 1. sum2_eq ----
        rng = np.random.default_rng(100 + a_i * 17)
        pop = _init_population(arch, POP_SIZE, rng)
        st_tr, oi_tr = _make_batched_stack(DEFAULT_BASE_TOPO, POP_SIZE, 64, k_l, cmode, "fixed_noise")
        st_v, oi_v = _make_batched_stack(DEFAULT_BASE_TOPO, 4, 200, k_l, cmode, "fixed_noise")
        st_te, oi_te = _make_batched_stack(DEFAULT_BASE_TOPO, 1, 400, k_l, cmode, "fixed_noise")
        best_s2, best_s2_v = pop[0].copy(), -1.0
        for gen in range(1, 81):
            xb, yb = sample_ladder_batch("sum2_eq", 64, rng)
            fit, err = _eval_sum2(st_tr, oi_tr, pop, xb, yb, cmode)
            if gen == 1 or gen % 20 == 0:
                cands = pop[np.argsort(fit)[::-1][:4]]
                vs, _ = _eval_sum2(st_v, oi_v, cands, x_val_s2, y_val_s2, cmode)
                mi = int(np.argmax(vs))
                if float(vs[mi]) > best_s2_v:
                    best_s2_v = float(vs[mi])
                    best_s2 = cands[mi].copy()
            pop = _breed_next_population(pop, fit, err, rng, cmode)
        s2_test = float(_eval_sum2(st_te, oi_te, best_s2[None, ...], x_test_s2, y_test_s2, cmode)[0][0])

        # ---- 2. tmaze_mem ----
        rng = np.random.default_rng(200 + a_i * 17)
        pop = _init_population(arch, POP_SIZE, rng)
        st_tr, oi_tr = _make_batched_stack(DEFAULT_BASE_TOPO, POP_SIZE, 24, k_l, cmode, "fixed_noise")
        st_v, oi_v = _make_batched_stack(DEFAULT_BASE_TOPO, 4, 100, k_l, cmode, "fixed_noise")
        st_te, oi_te = _make_batched_stack(DEFAULT_BASE_TOPO, 1, 200, k_l, cmode, "fixed_noise")
        best_tm, best_tm_v = pop[0].copy(), -1.0
        for gen in range(1, 81):
            wb = sample_world_batch("tmaze_mem", 24, rng)
            fit, _, err = _eval_tmaze(st_tr, oi_tr, pop, wb, cmode)
            if gen == 1 or gen % 20 == 0:
                cands = pop[np.argsort(fit)[::-1][:4]]
                _, succ_v, _ = _eval_tmaze(st_v, oi_v, cands, tm_val, cmode)
                mi = int(np.argmax(succ_v))
                if float(succ_v[mi]) > best_tm_v:
                    best_tm_v = float(succ_v[mi])
                    best_tm = cands[mi].copy()
            pop = _breed_next_population(pop, fit, err, rng, cmode)
        _, tm_succ, _ = _eval_tmaze(st_te, oi_te, best_tm[None, ...], tm_test, cmode)
        tm_test_succ = float(tm_succ[0])

        # ---- 3. cartpole_full ----
        rng = np.random.default_rng(300 + a_i * 17)
        pop = _init_population(arch, POP_SIZE, rng)
        st_tr, oi_tr = _make_batched_stack(CONTROL_TOPO, POP_SIZE, 12, k_l, cmode, "zero")
        st_v, oi_v = _make_batched_stack(CONTROL_TOPO, 4, 24, k_l, cmode, "zero")
        st_te, oi_te = _make_batched_stack(CONTROL_TOPO, 1, 60, k_l, cmode, "zero")
        best_cp, best_cp_v = pop[0].copy(), -1.0
        for gen in range(1, 46):
            cb = sample_cartpole_batch(12, rng, max_steps=100, ood=False)
            fit, err = _eval_cartpole(st_tr, oi_tr, pop, cb, cmode, stateful=False, blind_vel=False, ticks_per_step=5)
            if gen in (1, 15, 30, 45):
                cands = pop[np.argsort(fit)[::-1][:4]]
                vs, _ = _eval_cartpole(st_v, oi_v, cands, cp_val, cmode, stateful=False, blind_vel=False, ticks_per_step=5)
                mi = int(np.argmax(vs))
                if float(vs[mi]) > best_cp_v:
                    best_cp_v = float(vs[mi])
                    best_cp = cands[mi].copy()
            pop = _breed_next_population(pop, fit, err, rng, cmode)
        cp_id_sc = float(_eval_cartpole(st_te, oi_te, best_cp[None, ...], cp_id, cmode, stateful=False, blind_vel=False, ticks_per_step=5)[0][0])
        cp_ood_sc = float(_eval_cartpole(st_te, oi_te, best_cp[None, ...], cp_ood, cmode, stateful=False, blind_vel=False, ticks_per_step=5)[0][0])

        # ---- 4. cartpole_blind_vel ----
        rng = np.random.default_rng(400 + a_i * 17)
        pop = _init_population(arch, POP_SIZE, rng)
        best_bl, best_bl_v = pop[0].copy(), -1.0
        for gen in range(1, 46):
            cb = sample_cartpole_batch(12, rng, max_steps=100, ood=False)
            fit, err = _eval_cartpole(st_tr, oi_tr, pop, cb, cmode, stateful=True, blind_vel=True, ticks_per_step=5)
            if gen in (1, 15, 30, 45):
                cands = pop[np.argsort(fit)[::-1][:4]]
                vs, _ = _eval_cartpole(st_v, oi_v, cands, cp_val, cmode, stateful=True, blind_vel=True, ticks_per_step=5)
                mi = int(np.argmax(vs))
                if float(vs[mi]) > best_bl_v:
                    best_bl_v = float(vs[mi])
                    best_bl = cands[mi].copy()
            pop = _breed_next_population(pop, fit, err, rng, cmode)
        bl_id_sc = float(_eval_cartpole(st_te, oi_te, best_bl[None, ...], cp_id, cmode, stateful=True, blind_vel=True, ticks_per_step=5)[0][0])
        bl_ood_sc = float(_eval_cartpole(st_te, oi_te, best_bl[None, ...], cp_ood, cmode, stateful=True, blind_vel=True, ticks_per_step=5)[0][0])

        dt_arch = time.perf_counter() - t_arch
        mean_all = float(np.mean([s2_test, tm_test_succ, cp_ood_sc, bl_id_sc]))
        print(
            f"  Ergebnis [{aname:10s}] ({dt_arch:.1f}s): sum2_eq={s2_test:.4f} | tmaze={tm_test_succ:.4f} | "
            f"cp_ID={cp_id_sc:.4f} cp_OOD={cp_ood_sc:.4f} | blind_ID={bl_id_sc:.4f} blind_OOD={bl_ood_sc:.4f} | Mean={mean_all:.4f}",
            flush=True,
        )

        row = {
            "name": aname,
            "num_layers": k_l,
            "coupling_mode": cmode,
            "boot": bool(arch["boot"]),
            "rom_bytes": rom_bytes,
            "sum2_eq_test": s2_test,
            "tmaze_test_succ": tm_test_succ,
            "cartpole_id": cp_id_sc,
            "cartpole_ood": cp_ood_sc,
            "blind_id": bl_id_sc,
            "blind_ood": bl_ood_sc,
            "mean_score": mean_all,
            "sec": round(dt_arch, 2),
        }
        summary_rows.append(row)
        champions[aname] = {
            "sum2_eq": best_s2.tolist(),
            "tmaze_mem": best_tm.tolist(),
            "cartpole_full": best_cp.tolist(),
            "cartpole_blind_vel": best_bl.tolist(),
        }

        if aname in ("L1_op", "L2_op_boot", "L3_op_boot", "L2_mod", "L3_mod"):
            p_info = _audit_cartpole_provability(aname, best_cp, k_l, cmode)
            provability_rows.append(p_info)
            print(
                f"  [Prove Audit {aname:10s}] Thm1={p_info['thm1_status']} ({p_info['thm1_tier']}, "
                f"vars={p_info['thm1_vars']}, gates={p_info['thm1_gates']}, t={p_info['thm1_time_sec']:.4f}s) | Origin0={p_info['origin_zero_status']}",
                flush=True,
            )

    out = {
        "results": summary_rows,
        "provability": provability_rows,
        "champions": champions,
        "total_sec": round(time.perf_counter() - t_all, 2),
    }
    (brains_dir / "exp21_architecture_levers.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nEXPERIMENT 21 COMPLETE in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
