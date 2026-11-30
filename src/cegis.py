"""CEGIS: Counterexample-Guided Evolutionary Synthesis mit dem symbolischen Beweiser (`src/prove.py`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.continuous_tasks import epsilon_lexicase_select
from src.graph_np import (
    LANES16,
    GraphTopology,
    count_graph_active_words,
    evaluate_graph_genome,
    prune_graph_genome_exact,
    sample_3regular_graphs,
    sample_luby_masks,
)
from src.isa import Op, Src, encode_instruction
from src.ladder_tasks import crossover_genomes, mutate_genome
from src.prove import (
    BV16,
    CONST_FALSE,
    AIGManager,
    ProofResult,
    prove_always_true,
    unroll_stack_symbolic,
)
from src.robot_control import (
    CONTROL_TOPO,
    MOTOR_CELL,
    THETA_LIMIT,
    X_LIMIT,
    compute_step_reward,
    decode_motor_force,
    encode_control_sensors,
    sample_cartpole_batch,
    step_cartpole_physics,
)
from src.stack import LayerStack
from src.topology import BatchedTopology


# ---------------------------------------------------------------------------
# 1) Diskretes CEGIS: Track C 16-Way MIS (N=10 Training -> Zero-Shot N=160)
# ---------------------------------------------------------------------------


def _star4_topology() -> GraphTopology:
    """4-Knoten-Stern: Zelle 0 hat Nachbarn [1, 2, 3] (universell für alle d=3 Graphen)."""
    nbrs = np.array(
        [
            [1, 2, 3],
            [0, 2, 3],
            [0, 1, 3],
            [0, 1, 2],
        ],
        dtype=np.int32,
    )
    return GraphTopology(nbrs)


_STAR4_TOPO = _star4_topology()


def _symbolic_star4_rollout(
    mgr: AIGManager,
    genome_1mod: np.ndarray,
    n0_bv: BV16,
    n1_bv: BV16,
    n2_bv: BV16,
    down_val: int = 0,
) -> BV16:
    """Lädt bei t=0 symbolische Nachbarn in Zellen 1..3 und führt t=1..L das ROM auf Zelle 0 aus."""
    g = np.asarray(genome_1mod, dtype=np.uint16) & np.uint16(0x0FFF)
    mod_len = int(g.shape[1])
    pow2_len = 1 << max(2, mod_len.bit_length())
    mem = np.zeros((4, 1, pow2_len), dtype=np.uint16)
    load_down = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    mem[1, 0, 0] = load_down
    mem[2, 0, 0] = load_down
    mem[3, 0, 0] = load_down
    mem[0, 0, 1 : 1 + mod_len] = g[0]

    d_const = mgr.bv_const(down_val)
    zero_bv = mgr.bv_const(0)
    tick0 = [d_const, n0_bv, n1_bv, n2_bv]
    tick_rest = [d_const, zero_bv, zero_bv, zero_bv]
    trace = unroll_stack_symbolic(
        mgr,
        _STAR4_TOPO,
        mem,
        num_layers=1,
        ticks=mod_len + 1,
        i_down_per_tick=[tick0] + [tick_rest] * mod_len,
        o_init_mode="zero",
    )
    return trace.o_layers[0][0]


def _decode_mis_counterexample(cex: dict[str, int] | None) -> tuple[int, int, int]:
    """Dekodiert (n0, n1, n2) als uint16-Tripel aus einem ProofResult-Gegenbeispiel."""
    c = cex or {}
    vals = []
    for k in range(3):
        v = 0
        for b in range(16):
            if c.get(f"n{k}[{b}]", 0):
                v |= 1 << b
        vals.append(int(v))
    return (vals[0], vals[1], vals[2])


def verify_mis_genome_cegis(genome: np.ndarray) -> dict[str, Any]:
    """Prüft universelle Konfliktfreiheit (MIS-1) & Maximalität (MIS-2) über 2^48 Zustände."""
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    if g.ndim != 2 or g.shape[0] < 1:
        raise ValueError(f"Expected 2D MIS genome (1, mod_len), got {g.shape}")
    g1 = g[:1]

    # MIS-1: Konfliktfreiheit (o & n0 == 0) & (o & n1 == 0) & (o & n2 == 0)
    mgr1 = AIGManager()
    n0 = mgr1.new_bv16("n0")
    n1 = mgr1.new_bv16("n1")
    n2 = mgr1.new_bv16("n2")
    o1 = _symbolic_star4_rollout(mgr1, g1, n0, n1, n2, down_val=0)
    z16 = mgr1.bv_const(0)
    safe_prop = mgr1.and_(
        mgr1.and_(
            mgr1.bv_eq(mgr1.bv_and(o1, n0), z16),
            mgr1.bv_eq(mgr1.bv_and(o1, n1), z16),
        ),
        mgr1.bv_eq(mgr1.bv_and(o1, n2), z16),
    )
    r1: ProofResult = prove_always_true(mgr1, safe_prop)

    # MIS-2: Maximalität (~n0 & ~n1 & ~n2) -> o
    mgr2 = AIGManager()
    m0 = mgr2.new_bv16("n0")
    m1 = mgr2.new_bv16("n1")
    m2 = mgr2.new_bv16("n2")
    o2 = _symbolic_star4_rollout(mgr2, g1, m0, m1, m2, down_val=0)
    max_prop = CONST_FALSE ^ 1
    for b in range(16):
        clause = mgr2.or_(mgr2.or_(mgr2.or_(m0[b], m1[b]), m2[b]), o2[b])
        max_prop = mgr2.and_(max_prop, clause)
    r2: ProofResult = prove_always_true(mgr2, max_prop)

    cexs: list[tuple[int, int, int]] = []
    for res in (r1, r2):
        if res.status == "REFUTED":
            triple = _decode_mis_counterexample(res.counterexample)
            if triple not in cexs:
                cexs.append(triple)

    return {
        "proved": (r1.status == "PROVED" and r2.status == "PROVED"),
        "mis1": r1,
        "mis2": r2,
        "counterexamples": cexs,
    }


def eval_mis_cex_pool(
    pop: np.ndarray, cex_pool: list[tuple[int, int, int]]
) -> np.ndarray:
    """Vektorisierte bit-exakte Auswertung aller MIS-Gegenbeispiele `(P, C)`."""
    p, _, mod_len = pop.shape
    c_n = len(cex_pool)
    if c_n == 0:
        return np.zeros((p, 0), dtype=np.float64)

    total_inst = p * c_n
    btopo = BatchedTopology(_STAR4_TOPO, total_inst)
    pow2_len = 1 << max(2, mod_len.bit_length())
    stack = LayerStack(
        topology=btopo,
        num_layers=1,
        autonomous_top=True,
        num_mods=1,
        mod_len=pow2_len,
        init_mode="zero",
    )
    assert stack.memory is not None

    load_down = np.uint16(encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0))
    mem = np.zeros((p, c_n, 4, 1, pow2_len), dtype=np.uint16)
    mem[:, :, 0, 0, 1 : 1 + mod_len] = pop[:, None, 0, :] & np.uint16(0x0FFF)
    mem[:, :, 1:, 0, 0] = load_down
    stack.memory[:] = mem.reshape(total_inst * 4, 1, pow2_len)

    cex_arr = np.asarray(cex_pool, dtype=np.uint16)  # (C, 3)
    tick0 = np.zeros((c_n, 4), dtype=np.uint16)
    tick0[:, 1:4] = cex_arr
    i_t0 = np.tile(tick0, (p, 1)).ravel()
    i_rest = np.zeros(total_inst * 4, dtype=np.uint16)

    stack.step(i_down_bottom=i_t0)
    for _ in range(mod_len):
        stack.step(i_down_bottom=i_rest)

    cell0_idx = np.arange(total_inst, dtype=np.intp) * 4
    o_c0 = stack.o[0, cell0_idx].reshape(p, c_n)
    targets = (~(cex_arr[:, 0] | cex_arr[:, 1] | cex_arr[:, 2])) & np.uint16(0xFFFF)
    diff = o_c0 ^ targets[None, :]
    bit_shifts = np.arange(16, dtype=np.uint16)[None, None, :]
    hamming = ((diff[:, :, None] >> bit_shifts) & np.uint16(1)).sum(axis=2)
    return 0.5 * (hamming > 0).astype(np.float64) + 0.5 * (hamming.astype(np.float64) / 16.0)


def _eval_mis_pop_batch(
    pop: np.ndarray,
    nbrs_batch: np.ndarray,
    o_init_batch: np.ndarray,
    luby_batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vektorisierte MIS-Auswertung `(fit, best16_mean, per_graph_err)` über `(P, B)`."""
    p, m, mod_len = pop.shape
    b, n, d = nbrs_batch.shape
    total = p * b * n
    offsets = (np.arange(p * b, dtype=np.int32) * n)[:, None, None]
    super_nbrs = (np.tile(nbrs_batch, (p, 1, 1)) + offsets).reshape(total, d)
    super_topo = GraphTopology(super_nbrs)

    st = LayerStack(
        topology=super_topo,
        num_layers=1,
        autonomous_top=True,
        num_mods=m,
        mod_len=mod_len,
        init_mode="zero",
    )
    assert st.memory is not None
    mem = np.repeat(
        np.broadcast_to(pop[:, None, :, :], (p, b, m, mod_len)).reshape(
            p * b, m, mod_len
        )[:, None, :, :],
        n,
        axis=1,
    ).reshape(total, m, mod_len)
    st.memory[:] = mem
    st.o[0] = np.tile(o_init_batch, (p, 1)).ravel()
    down = np.zeros(total, dtype=np.uint16)

    for rd in range(luby_batch.shape[0]):
        act = np.tile(luby_batch[rd], (p, 1)).ravel()
        for _ in range(mod_len):
            st.step(i_down_bottom=down, active_mask=act)

    o_end = st.o[0].reshape(p, b, n)
    p_idx = np.arange(p, dtype=np.intp)[:, None, None, None]
    b_idx = np.arange(b, dtype=np.intp)[None, :, None, None]

    s = (o_end[:, :, :, None] >> LANES16[None, None, None, :]) & np.uint16(1)
    s_nb = s[p_idx, b_idx, nbrs_batch[None, :, :, :], :]
    conflicts = np.sum(s[:, :, :, None, :] & s_nb, axis=(2, 3)) // 2
    sizes = np.sum(s, axis=2) / float(n)
    valid = np.where(conflicts == 0, sizes, 0.0)
    soft_pen = np.maximum(0.0, sizes - 0.5 * (conflicts / float(1.5 * n)))

    graph_fit = 0.60 * np.max(valid, axis=2) + 0.40 * np.mean(soft_pen, axis=2)
    fit = graph_fit.mean(axis=1)
    best16 = np.max(valid, axis=2).mean(axis=1)
    err_mat = 1.0 - graph_fit
    return fit, best16, err_mat


def _breed_1d_pop(
    pop: np.ndarray,
    scalar_fit: np.ndarray,
    err_mat: np.ndarray,
    rng: np.random.Generator,
    use_lexicase: bool,
) -> np.ndarray:
    p = pop.shape[0]
    elite_n = max(2, p // 12)
    order = np.argsort(scalar_fit)[::-1]
    nxt = np.empty_like(pop)
    nxt[:elite_n] = pop[order[:elite_n]].copy()
    top_pool = max(4, p // 4)
    p1_sel = (
        epsilon_lexicase_select(err_mat, p - elite_n, rng)
        if use_lexicase
        else None
    )

    for idx_out, k in enumerate(range(elite_n, p)):
        if p1_sel is not None:
            p1 = pop[int(p1_sel[idx_out])]
        else:
            t_idx = rng.integers(0, p, size=4)
            p1 = pop[int(t_idx[int(np.argmax(scalar_fit[t_idx]))])]
        if rng.random() < 0.55:
            p2 = pop[int(order[int(rng.integers(0, top_pool))])]
            child = crossover_genomes(p1, p2, rng)
        else:
            child = p1.copy()
        if use_lexicase:
            mod_len = child.shape[-1]
            mr = rng.random()
            if mr < 0.30:
                child[0, int(rng.integers(0, mod_len))] = np.uint16(rng.integers(0, 4096))
                nxt[k] = child & np.uint16(0x0FFF)
            elif mr < 0.45:
                child[0, int(rng.integers(0, mod_len))] = np.uint16(0)
                nxt[k] = child & np.uint16(0x0FFF)
            else:
                nxt[k] = mutate_genome(child, rng)
        else:
            nxt[k] = mutate_genome(child, rng)
    return nxt


def evolve_mis_cegis(
    use_cegis: bool,
    pop_size: int = 128,
    generations: int = 120,
    mod_len: int = 4,
    seed: int = 42,
    audit_every: int = 2,
) -> dict[str, Any]:
    """Vergleicht Standard-Evolution vs. CEGIS-Evolution auf Track C 16-Way MIS (Training N=10)."""
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 4096, size=(pop_size, 1, mod_len), dtype=np.uint16)
    val_graphs = sample_3regular_graphs(20, 10, np.random.default_rng(seed + 5000))

    cex_pool: list[tuple[int, int, int]] = []
    audit_cache: dict[tuple[int, ...], dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    proved_at_gen: int | None = None
    best_proved_genome: np.ndarray | None = None
    best_genome = pop[0].copy()
    best_val_score = -1.0

    def _cached_verify(g: np.ndarray) -> dict[str, Any]:
        key = tuple(int(v) for v in (g & np.uint16(0x0FFF)).ravel())
        if key not in audit_cache:
            audit_cache[key] = verify_mis_genome_cegis(g)
        return audit_cache[key]

    for gen in range(1, generations + 1):
        gs = sample_3regular_graphs(16, 10, rng)
        o0 = rng.integers(0, 65536, size=(16, 10), dtype=np.uint16)
        luby = sample_luby_masks(gs, 12, rng)

        fit_g, _, err_g = _eval_mis_pop_batch(pop, gs, o0, luby)
        cex_err = (
            eval_mis_cex_pool(pop, cex_pool)
            if (use_cegis and cex_pool)
            else np.zeros((pop_size, 0), dtype=np.float64)
        )
        mean_cex = (
            np.mean(cex_err, axis=1)
            if cex_err.shape[1] > 0
            else np.zeros(pop_size, dtype=np.float64)
        )
        any_fail = (
            (np.max(cex_err, axis=1) > 0.0).astype(np.float64)
            if cex_err.shape[1] > 0
            else np.zeros(pop_size, dtype=np.float64)
        )
        scalar_fit = fit_g - (3.0 * mean_cex + 1.0 * any_fail if use_cegis else 0.0)

        if use_cegis:
            # Priorisiere Kandidaten mit minimalem CEX-Fehler für das Beweis-Audit
            cand_rank = np.lexsort((-fit_g, mean_cex))
            best_genome = pop[int(cand_rank[0])].copy()
            zero_cex = bool(cex_err.shape[1] > 0 and mean_cex[int(cand_rank[0])] == 0.0)
            if gen == 1 or gen % audit_every == 0 or zero_cex:
                for audit_idx in cand_rank[:2]:
                    top_audit = pop[int(audit_idx)]
                    vres = _cached_verify(top_audit)
                    for triple in vres["counterexamples"]:
                        if triple not in cex_pool and len(cex_pool) < 64:
                            cex_pool.append(triple)
                    if vres["proved"]:
                        proved_at_gen = gen
                        best_proved_genome = top_audit.copy()
                        history.append(
                            {
                                "gen": gen,
                                "cex_pool_size": len(cex_pool),
                                "mis1_status": vres["mis1"].status,
                                "mis2_status": vres["mis2"].status,
                            }
                        )
                        break
                if best_proved_genome is not None:
                    break
                if gen == 1 or gen % audit_every == 0:
                    vres0 = _cached_verify(pop[int(cand_rank[0])])
                    history.append(
                        {
                            "gen": gen,
                            "cex_pool_size": len(cex_pool),
                            "mis1_status": vres0["mis1"].status,
                            "mis2_status": vres0["mis2"].status,
                        }
                    )
        else:
            if gen == 1 or gen % 10 == 0 or gen == generations:
                for ci in np.argsort(fit_g)[::-1][:4]:
                    sc = float(
                        evaluate_graph_genome(
                            pop[int(ci)],
                            val_graphs,
                            "mis_3reg",
                            rounds=16,
                            rng=np.random.default_rng(9000 + int(ci)),
                        )["best_mean"]
                    )
                    if sc > best_val_score:
                        best_val_score = sc
                        best_genome = pop[int(ci)].copy()

        # Rekombi + Selektion
        comb_err = (
            np.concatenate([err_g, cex_err], axis=1)
            if (use_cegis and cex_err.shape[1] > 0)
            else err_g
        )
        pop = _breed_1d_pop(pop, scalar_fit, comb_err, rng, use_lexicase=use_cegis)

    raw_champ = best_proved_genome if best_proved_genome is not None else best_genome

    # Exaktes Pruning (bei CEGIS unter Beibehaltung der formalen Zertifizierung)
    pruned = (raw_champ & np.uint16(0x0FFF)).copy()
    ref_val = float(
        evaluate_graph_genome(
            pruned, val_graphs, "mis_3reg", rounds=20, rng=np.random.default_rng(999)
        )["best_mean"]
    )
    for idx in np.ndindex(pruned.shape):
        if pruned[idx] == 0:
            continue
        old = pruned[idx]
        pruned[idx] = 0
        tv = float(
            evaluate_graph_genome(
                pruned, val_graphs, "mis_3reg", rounds=20, rng=np.random.default_rng(999)
            )["best_mean"]
        )
        ok = tv >= ref_val - 1e-9
        if ok and best_proved_genome is not None:
            ok = bool(_cached_verify(pruned)["proved"])
        if not ok:
            pruned[idx] = old

    final_verify = verify_mis_genome_cegis(pruned)
    sizes = (10, 20, 40, 80, 160)
    scaling: dict[str, dict[str, float]] = {}
    for n_sz in sizes:
        test_gs = sample_3regular_graphs(20, n_sz, np.random.default_rng(2000 + n_sz))
        rds = 24 if n_sz <= 40 else 32
        ev = evaluate_graph_genome(
            pruned, test_gs, "mis_3reg", rounds=rds, rng=np.random.default_rng(4000 + n_sz)
        )
        scaling[str(n_sz)] = {
            "best_mean": float(ev["best_mean"]),
            "zero_conf_lane_frac": float(ev["zero_conf_lane_frac"]),
        }

    active_words = count_graph_active_words(pruned)
    return {
        "use_cegis": use_cegis,
        "proved": bool(final_verify["proved"]),
        "proved_at_gen": proved_at_gen,
        "mis1_status": final_verify["mis1"].status,
        "mis2_status": final_verify["mis2"].status,
        "active_words": active_words,
        "active_bytes": round(active_words * 1.5, 1),
        "cex_pool": cex_pool,
        "history": history,
        "scaling": scaling,
        "genome": pruned.tolist(),
    }


# ---------------------------------------------------------------------------
# 2) Kontinuierliches Multi-ROM CEGIS: L2_mod CartPole
# ---------------------------------------------------------------------------


def _neg_bv16(mgr: AIGManager, bv: BV16) -> BV16:
    return mgr.bv_add(mgr.bv_not(bv), mgr.bv_const(1))


def _decode_cp_counterexample(
    cex: dict[str, int] | None, positive_fall: bool
) -> tuple[int, int, int, int, int]:
    """Dekodiert bit-exakte Sensorwerte `(ex, xd, th, thd, exp_sign)` aus ProofResult."""
    c = cex or {}
    ex_v = sum(c.get(f"ex_b{i}", 0) << i for i in range(9))
    xd_v = sum(c.get(f"xd_b{i}", 0) << i for i in range(9))
    th_v = 256 + sum(c.get(f"th_b{i}", 0) << i for i in range(11))
    thd_v = 256 + sum(c.get(f"thd_b{i}", 0) << i for i in range(11))
    sgn = 1 if positive_fall else -1
    return (sgn * ex_v, sgn * xd_v, sgn * th_v, sgn * thd_v, sgn)


def verify_cartpole_cegis(
    genome: np.ndarray,
    num_layers: int,
    coupling_mode: str = "modulative",
    ticks: int = 5,
    max_conflicts: int = 40_000,
) -> dict[str, Any]:
    """Prüft Thm1 (F>0 rechts), Thm2 (F<0 links) und Origin0 (F==0 am Nullpunkt) bit-exakt."""

    def _run_quad(positive_fall: bool) -> dict[str, Any]:
        mgr = AIGManager()
        ex_bits = tuple(mgr.new_var(f"ex_b{i}") for i in range(9))
        xd_bits = tuple(mgr.new_var(f"xd_b{i}") for i in range(9))
        th_bits = tuple(mgr.new_var(f"th_b{i}") for i in range(11))
        thd_bits = tuple(mgr.new_var(f"thd_b{i}") for i in range(11))

        ex_mag = mgr.bv_zext(ex_bits, 16)
        xd_mag = mgr.bv_zext(xd_bits, 16)
        th_mag = mgr.bv_add(mgr.bv_const(256), mgr.bv_zext(th_bits, 16))
        thd_mag = mgr.bv_add(mgr.bv_const(256), mgr.bv_zext(thd_bits, 16))

        if positive_fall:
            c0, c1, c2, c3 = ex_mag, xd_mag, th_mag, thd_mag
        else:
            c0 = _neg_bv16(mgr, ex_mag)
            c1 = _neg_bv16(mgr, xd_mag)
            c2 = _neg_bv16(mgr, th_mag)
            c3 = _neg_bv16(mgr, thd_mag)

        z = mgr.bv_const(0)
        row = [c0, c1, c2, c3, z, z, z, z]
        tr = unroll_stack_symbolic(
            mgr,
            CONTROL_TOPO,
            genome,
            num_layers=num_layers,
            ticks=ticks,
            i_down_per_tick=[row for _ in range(ticks)],
            o_init_mode="zero",
            coupling_mode=coupling_mode,
        )
        motor_bv = tr.o_layers[0][MOTOR_CELL]
        dom_th = mgr.bv_ult(mgr.bv_zext(th_bits, 16), mgr.bv_const(1465))
        dom_thd = mgr.bv_ult(mgr.bv_zext(thd_bits, 16), mgr.bv_const(1465))
        dom_ok = mgr.and_(dom_th, dom_thd)

        safe_lit = mgr.bv_slt(z, motor_bv) if positive_fall else mgr.bv_slt(motor_bv, z)
        prop = mgr.or_(mgr.neg(dom_ok), safe_lit)
        res = prove_always_true(mgr, prop, max_conflicts=max_conflicts)
        cex_tup = (
            _decode_cp_counterexample(res.counterexample, positive_fall)
            if res.status == "REFUTED"
            else None
        )
        return {
            "status": res.status,
            "tier": res.tier,
            "vars": res.cone_vars,
            "gates": res.cone_gates,
            "time_sec": res.time_sec,
            "cex": cex_tup,
        }

    r_thm1 = _run_quad(True)
    r_thm2 = _run_quad(False)

    mgr0 = AIGManager()
    z0 = mgr0.bv_const(0)
    tr0 = unroll_stack_symbolic(
        mgr0,
        CONTROL_TOPO,
        genome,
        num_layers=num_layers,
        ticks=ticks,
        i_down_per_tick=[[z0] * 8 for _ in range(ticks)],
        o_init_mode="zero",
        coupling_mode=coupling_mode,
    )
    res0 = prove_always_true(mgr0, mgr0.bv_eq_const(tr0.o_layers[0][MOTOR_CELL], 0))
    r_orig = {
        "status": res0.status,
        "tier": res0.tier,
        "vars": res0.cone_vars,
        "gates": res0.cone_gates,
        "time_sec": res0.time_sec,
        "cex": (0, 0, 0, 0, 0) if res0.status == "REFUTED" else None,
    }

    cexs: list[tuple[int, int, int, int, int]] = []
    for item in (r_thm1, r_thm2, r_orig):
        if item["cex"] is not None and item["cex"] not in cexs:
            cexs.append(item["cex"])

    return {
        "all_proved": (
            r_thm1["status"] == "PROVED"
            and r_thm2["status"] == "PROVED"
            and r_orig["status"] == "PROVED"
        ),
        "thm1": {k: v for k, v in r_thm1.items() if k != "cex"},
        "thm2": {k: v for k, v in r_thm2.items() if k != "cex"},
        "origin0": {k: v for k, v in r_orig.items() if k != "cex"},
        "counterexamples": cexs,
    }


def _load_pop_into_control_stack(
    stack: LayerStack,
    pop: np.ndarray,
    pop_size: int,
    batch_size: int,
    coupling_mode: str,
) -> None:
    c = CONTROL_TOPO.num_cells
    g = np.asarray(pop, dtype=np.uint16) & np.uint16(0x0FFF)
    stack.o.fill(0)
    stack.cond.fill(False)
    if coupling_mode == "opcode":
        _, m_cnt, m_len = g.shape
        assert stack.memory is not None and stack.pc is not None and stack.mod is not None
        mem = np.repeat(
            np.broadcast_to(g[:, None, :, :], (pop_size, batch_size, m_cnt, m_len)).reshape(
                pop_size * batch_size, m_cnt, m_len
            )[:, None, :, :],
            c,
            axis=1,
        ).reshape(pop_size * batch_size * c, m_cnt, m_len)
        stack.memory[:] = mem
        stack.pc.fill(0)
        stack.mod.fill(0)
    else:
        _, k_l, m_cnt, m_len = g.shape
        assert stack.layer_memories is not None
        assert stack.layer_pc is not None and stack.layer_mod is not None
        for l_i in range(k_l):
            mem_l = np.repeat(
                np.broadcast_to(
                    g[:, l_i, None, :, :], (pop_size, batch_size, m_cnt, m_len)
                ).reshape(pop_size * batch_size, m_cnt, m_len)[:, None, :, :],
                c,
                axis=1,
            ).reshape(pop_size * batch_size * c, m_cnt, m_len)
            stack.layer_memories[l_i][:] = mem_l
        stack.layer_pc.fill(0)
        stack.layer_mod.fill(0)


def eval_cartpole_cex_pool(
    pop: np.ndarray,
    cex_pool: list[tuple[int, int, int, int, int]],
    num_layers: int,
    coupling_mode: str = "modulative",
    ticks: int = 5,
) -> np.ndarray:
    """Bit-exakte Auswertung aller CartPole-Gegenbeispiele `(ex, xd, th, thd, exp_sign)`."""
    p = pop.shape[0]
    c_n = len(cex_pool)
    if c_n == 0:
        return np.zeros((p, 0), dtype=np.float64)

    n_cells = CONTROL_TOPO.num_cells
    num_mods, mod_len = int(pop.shape[-2]), int(pop.shape[-1])
    total_inst = p * c_n
    btopo = BatchedTopology(CONTROL_TOPO, total_inst)
    stack = LayerStack(
        topology=btopo,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        coupling_mode=coupling_mode,
    )
    _load_pop_into_control_stack(stack, pop, p, c_n, coupling_mode)

    sensors = np.zeros((c_n, n_cells), dtype=np.uint16)
    cex_arr = np.asarray(cex_pool, dtype=np.int64)
    sensors[:, 0] = (cex_arr[:, 0] & 0xFFFF).astype(np.uint16)
    sensors[:, 1] = (cex_arr[:, 1] & 0xFFFF).astype(np.uint16)
    sensors[:, 2] = (cex_arr[:, 2] & 0xFFFF).astype(np.uint16)
    sensors[:, 3] = (cex_arr[:, 3] & 0xFFFF).astype(np.uint16)
    i_flat = np.tile(sensors, (p, 1)).ravel()

    for _ in range(ticks):
        stack.step(i_down_bottom=i_flat)

    motor_idx = np.arange(total_inst, dtype=np.intp) * n_cells + MOTOR_CELL
    signed_m = stack.o[0, motor_idx].astype(np.int16).astype(np.int64).reshape(p, c_n)
    exp_s = cex_arr[:, 4][None, :]

    viol = np.where(
        exp_s > 0,
        signed_m <= 0,
        np.where(exp_s < 0, signed_m >= 0, signed_m != 0),
    )
    return np.where(viol, 1.0 + np.minimum(1.0, np.abs(signed_m) / 32768.0), 0.0)


def _eval_cp_episodes(
    stack: LayerStack,
    pop: np.ndarray,
    batch: Any,
    coupling_mode: str,
    ticks_per_step: int,
    stateful: bool = False,
    blind_vel: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    p, b = pop.shape[0], batch.batch_size
    c = CONTROL_TOPO.num_cells
    _load_pop_into_control_stack(stack, pop, p, b, coupling_mode)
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
            state[:, 0] - xref_t,
            state[:, 1],
            state[:, 2],
            state[:, 3],
            blind_vel=blind_vel,
        )
        i_flat = sensors.ravel()
        for _ in range(ticks_per_step):
            stack.step(i_down_bottom=i_flat)
        force = np.where(alive, decode_motor_force(stack.o[0, motor_idx]), 0.0)
        nxt = step_cartpole_physics(
            state,
            force,
            batch.wind[ep_idx, t],
            gravity=batch.gravity,
            mass_cart=batch.mass_cart,
            mass_pole=batch.mass_pole,
            half_length=batch.half_length,
        )
        failed = (np.abs(nxt[:, 0]) > X_LIMIT) | (np.abs(nxt[:, 2]) > THETA_LIMIT)
        step_alive = alive & (~failed)
        reward_sum += compute_step_reward(nxt, xref_t, force, step_alive)
        alive = step_alive
        state = nxt

    per_ep = (reward_sum / float(batch.max_steps)).reshape(p, b)
    return per_ep.mean(axis=1), -per_ep


def evolve_cartpole_cegis(
    num_layers: int = 2,
    coupling_mode: str = "modulative",
    use_cegis: bool = True,
    pop_size: int = 48,
    generations: int = 60,
    ticks_per_step: int = 5,
    seed: int = 300,
    audit_every: int = 5,
) -> dict[str, Any]:
    """Vergleicht Standard-Evolution vs. CEGIS-Evolution auf Multi-ROM CartPole (`L2_mod`)."""
    rng = np.random.default_rng(seed)
    num_mods, mod_len = 2, 8
    if coupling_mode == "modulative":
        pop = rng.integers(
            0, 4096, size=(pop_size, num_layers, num_mods, mod_len), dtype=np.uint16
        )
    else:
        pop = rng.integers(0, 4096, size=(pop_size, num_mods, mod_len), dtype=np.uint16)

    cp_val = sample_cartpole_batch(24, np.random.default_rng(7001), max_steps=160, ood=False)
    cp_id = sample_cartpole_batch(60, np.random.default_rng(8001), max_steps=300, ood=False)
    cp_ood = sample_cartpole_batch(60, np.random.default_rng(8002), max_steps=300, ood=True)

    st_tr = LayerStack(
        BatchedTopology(CONTROL_TOPO, pop_size * 12),
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        coupling_mode=coupling_mode,
    )
    st_v = LayerStack(
        BatchedTopology(CONTROL_TOPO, 4 * 24),
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        coupling_mode=coupling_mode,
    )
    st_te = LayerStack(
        BatchedTopology(CONTROL_TOPO, 60),
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        coupling_mode=coupling_mode,
    )

    cex_pool: list[tuple[int, int, int, int, int]] = []
    audit_cache: dict[tuple[int, ...], dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    best_cand = pop[0].copy()
    best_val = -1e9
    best_proved: np.ndarray | None = None
    best_proved_val = -1e9
    proved_at_gen: int | None = None

    def _cached_cp_verify(g: np.ndarray) -> dict[str, Any]:
        key = tuple(int(v) for v in (g & np.uint16(0x0FFF)).ravel())
        if key not in audit_cache:
            audit_cache[key] = verify_cartpole_cegis(
                g, num_layers=num_layers, coupling_mode=coupling_mode, ticks=ticks_per_step
            )
        return audit_cache[key]

    for gen in range(1, generations + 1):
        cb = sample_cartpole_batch(12, rng, max_steps=100, ood=False)
        ep_score, ep_err = _eval_cp_episodes(
            st_tr, pop, cb, coupling_mode, ticks_per_step
        )
        cex_err = (
            eval_cartpole_cex_pool(
                pop, cex_pool, num_layers, coupling_mode, ticks=ticks_per_step
            )
            if (use_cegis and cex_pool)
            else np.zeros((pop_size, 0), dtype=np.float64)
        )
        fail_frac = (
            np.mean(cex_err > 0.0, axis=1)
            if cex_err.shape[1] > 0
            else np.zeros(pop_size, dtype=np.float64)
        )
        mean_cex = (
            np.mean(cex_err, axis=1)
            if cex_err.shape[1] > 0
            else np.zeros(pop_size, dtype=np.float64)
        )
        scalar_fit = ep_score - (
            0.60 * fail_frac + 0.15 * mean_cex if use_cegis else 0.0
        )

        if gen == 1 or gen % 10 == 0 or gen == generations:
            top_c = np.argsort(scalar_fit)[::-1][:4]
            vs, _ = _eval_cp_episodes(
                st_v, pop[top_c], cp_val, coupling_mode, ticks_per_step
            )
            for idx_loc, gi in enumerate(top_c):
                sc_adj = float(vs[idx_loc]) - (
                    0.60 * float(fail_frac[int(gi)]) if use_cegis else 0.0
                )
                if sc_adj > best_val:
                    best_val = sc_adj
                    best_cand = pop[int(gi)].copy()

        if use_cegis and (gen == 1 or gen % audit_every == 0 or gen == generations):
            audit_order = np.lexsort((-ep_score, fail_frac))
            for gi in audit_order[:2]:
                g_cand = pop[int(gi)]
                vres = _cached_cp_verify(g_cand)
                for tup in vres["counterexamples"]:
                    if tup == (0, 0, 0, 0, 0):
                        if tup not in cex_pool:
                            cex_pool.insert(0, tup)
                    elif tup not in cex_pool and len(cex_pool) < 48:
                        cex_pool.append(tup)
                if vres["all_proved"]:
                    if proved_at_gen is None:
                        proved_at_gen = gen
                    v_sc, _ = _eval_cp_episodes(
                        st_v,
                        np.tile(g_cand[None, ...], (4, 1, 1, 1))
                        if coupling_mode == "modulative"
                        else np.tile(g_cand[None, ...], (4, 1, 1)),
                        cp_val,
                        coupling_mode,
                        ticks_per_step,
                    )
                    if float(v_sc[0]) > best_proved_val:
                        best_proved_val = float(v_sc[0])
                        best_proved = g_cand.copy()

            top_v = _cached_cp_verify(pop[int(audit_order[0])])
            history.append(
                {
                    "gen": gen,
                    "cex_pool_size": len(cex_pool),
                    "thm1": top_v["thm1"]["status"],
                    "thm2": top_v["thm2"]["status"],
                    "origin0": top_v["origin0"]["status"],
                    "best_ep_score": float(np.max(ep_score)),
                }
            )

        # Breeding mit Schicht-Crossover & Sanft-Mutation nahe zertifizierter Loesungen
        elite_n = max(2, pop_size // 12)
        order = np.argsort(scalar_fit)[::-1]
        next_pop = np.empty_like(pop)
        next_pop[:elite_n] = pop[order[:elite_n]].copy()
        if best_proved is not None:
            next_pop[0] = best_proved.copy()
        top_pool = max(4, pop_size // 4)
        comb_err = (
            np.concatenate([ep_err, cex_err], axis=1)
            if (use_cegis and cex_err.shape[1] > 0)
            else ep_err
        )
        p1_sel = epsilon_lexicase_select(comb_err, pop_size - elite_n, rng)

        for idx_out, k in enumerate(range(elite_n, pop_size)):
            p1 = pop[int(p1_sel[idx_out])]
            if coupling_mode == "opcode":
                if rng.random() < 0.55:
                    p2 = pop[int(order[int(rng.integers(0, top_pool))])]
                    child = crossover_genomes(p1, p2, rng)
                else:
                    child = p1.copy()
                next_pop[k] = mutate_genome(child, rng)
            else:
                k_l = pop.shape[1]
                if rng.random() < 0.55:
                    p2 = pop[int(order[int(rng.integers(0, top_pool))])]
                    child = np.empty_like(p1)
                    for l_i in range(k_l):
                        child[l_i] = (
                            crossover_genomes(p1[l_i], p2[l_i], rng)
                            if rng.random() < 0.5
                            else p1[l_i].copy()
                        )
                else:
                    child = p1.copy()
                # 20% NOP-Bereinigung, 25% sanfte 1-Bit-Mutation, 55% Standard-Layer-Mutation
                mr = rng.random()
                if mr < 0.20:
                    l_i = int(rng.integers(0, k_l))
                    m_i = int(rng.integers(0, num_mods))
                    w_i = int(rng.integers(0, mod_len))
                    child[l_i, m_i, w_i] = np.uint16(0)
                elif mr < 0.45:
                    l_i = int(rng.integers(0, k_l))
                    m_i = int(rng.integers(0, num_mods))
                    w_i = int(rng.integers(0, mod_len))
                    b_i = int(rng.integers(0, 12))
                    child[l_i, m_i, w_i] ^= np.uint16(1 << b_i)
                else:
                    n_mut = 1 if rng.random() < 0.65 else min(k_l, 2)
                    for l_i in rng.choice(k_l, size=n_mut, replace=False):
                        child[int(l_i)] = mutate_genome(child[int(l_i)], rng)
                next_pop[k] = child
        pop = next_pop

    champion = best_proved if (use_cegis and best_proved is not None) else best_cand
    id_sc = float(
        _eval_cp_episodes(st_te, champion[None, ...], cp_id, coupling_mode, ticks_per_step)[0][0]
    )
    ood_sc = float(
        _eval_cp_episodes(st_te, champion[None, ...], cp_ood, coupling_mode, ticks_per_step)[0][0]
    )
    final_v = verify_cartpole_cegis(
        champion, num_layers=num_layers, coupling_mode=coupling_mode, ticks=ticks_per_step
    )
    return {
        "use_cegis": use_cegis,
        "num_layers": num_layers,
        "coupling_mode": coupling_mode,
        "all_proved": bool(final_v["all_proved"]),
        "proved_at_gen": proved_at_gen,
        "id_score": id_sc,
        "ood_score": ood_sc,
        "proof": final_v,
        "cex_pool_size": len(cex_pool),
        "history": history,
        "genome": (champion & np.uint16(0x0FFF)).tolist(),
    }
