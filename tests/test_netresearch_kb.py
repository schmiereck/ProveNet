"""Unit-Tests für Experiment 31 (NetResearch x ProveNet K-B: Capture-Go 5x5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.export import estimate_hardware_resources
from src.netresearch_kb import (
    CG_CELLS,
    CG_FULL,
    KB_TICKS,
    build_kb_liberty_wave_genome,
    eval_cg_reference,
    evaluate_cg_board_provenet,
    evaluate_cg_boards_provenet,
    evaluate_kb_prob_v3_csv,
    evaluate_kb_prob_v3_provenet,
    evaluate_kb_queries_csv,
    evaluate_kb_uncertain_csv,
    evaluate_kb_uncertain_provenet,
    evaluate_kb_uncertain_tactics_batch_provenet,
    evaluate_kb_uncertain_tactics_provenet,
    export_kb_c99_and_verify,
    load_cg_csv,
    load_cg_queries_csv,
    parse_kb_probs,
    verify_kb_provenet_formal,
)
from src.topology import OrthGrid2D


def test_orth_grid_2d_topology() -> None:
    topo = OrthGrid2D(5, 5, periodic=False)
    assert topo.width == 5
    assert topo.height == 5
    assert topo.num_cells == 26
    assert topo.num_neighbors == 4
    assert topo.sentinel_cell == 25

    # Ecke (0,0) = 0: Nord und West -> Sentinel 25; Süd -> 5; Ost -> 1
    assert topo.neighbors[0].tolist() == [25, 5, 25, 1]
    # Ecke (4,4) = 24: Nord -> 19, Süd -> 25, West -> 23, Ost -> 25
    assert topo.neighbors[24].tolist() == [19, 25, 23, 25]
    # Innenzelle (2,2) = 12: reziproke Nachbarn [7, 17, 11, 13]
    assert topo.neighbors[12].tolist() == [7, 17, 11, 13]
    # Sentinel zeigt stets auf sich selbst
    assert topo.neighbors[25].tolist() == [25, 25, 25, 25]

    topo_per = OrthGrid2D(5, 5, periodic=True)
    assert topo_per.num_cells == 25
    assert topo_per.sentinel_cell is None
    assert topo_per.neighbors[0].tolist() == [20, 5, 4, 1]


def test_kb_genome_compactness() -> None:
    g = build_kb_liberty_wave_genome()
    assert g.shape == (4, 4)
    assert g.dtype == np.uint16
    topo = OrthGrid2D(5, 5, periodic=False)
    hw = estimate_hardware_resources(g, topo, num_layers=1, coupling_mode="opcode", isa_bits=12)
    assert hw["active_words"] == 7
    assert hw["rom_bytes_active"] == 10.5
    assert set(hw["active_opcodes"]) == {"COND_NZ", "MOD", "OR"}


def _mask_from_coords(coords: list[tuple[int, int]]) -> int:
    m = 0
    for r, c in coords:
        m |= 1 << (r * 5 + c)
    return m


def test_kb_edge_cases_and_worst_case_snake() -> None:
    # 1) Leeres Brett: alle 25 legal, 0 cap, 0 reply_cap
    leg, cap, rep = evaluate_cg_board_provenet(0, 0)
    assert leg == CG_FULL
    assert cap == 0
    assert all(v == 0 for v in rep)

    # 2) Selbstmord verboten vs. Schlag-Selbstmord legal in der Ecke (0,0)
    # op bei (0,1)=1 und (1,0)=5, me umzingelt mit (0,2)=2, (1,1)=6, (2,0)=10 -> op hat einzige Freiheit (0,0)!
    #Wait: (0,1) und (1,0) sind getrennt -> zwei op-Gruppen im Atari auf (0,0)!
    op_double_atari = _mask_from_coords([(0, 1), (1, 0)])
    me_surround = _mask_from_coords([(0, 2), (1, 1), (2, 0)])
    l_ref, c_ref, r_ref = eval_cg_reference(me_surround, op_double_atari)
    l_got, c_got, r_got = evaluate_cg_board_provenet(me_surround, op_double_atari)
    assert (l_got, c_got, r_got) == (l_ref, c_ref, r_ref)
    assert bool(c_got & 1) and bool(l_got & 1)
    assert r_got[0] == 0  # Schlagzug a=0 beendet das Spiel -> reply_cap_0 == 0

    # Reiner Selbstmord für op auf (0,0), wenn me NICHT im Atari ist:
    # me bei (0,1) und (1,0) hat weitere Freiheiten (0,2),(1,1),(2,0); op spielt auf (0,0) -> Selbstmord!
    l_s_ref, c_s_ref, r_s_ref = eval_cg_reference(0, op_double_atari)
    l_s_got, c_s_got, r_s_got = evaluate_cg_board_provenet(0, op_double_atari)
    assert (l_s_got, c_s_got, r_s_got) == (l_s_ref, c_s_ref, r_s_ref)
    assert (l_s_got & 1) == 0
    assert r_s_got[0] == 0  # Illegaler Zug -> reply_cap_0 == 0

    # 3) Alle 4 Orientierungen einer maximalen 17-Feld S-Schlange (16 Hops) auf 5x5
    base_snake = [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4),
        (1, 4),
        (2, 4), (2, 3), (2, 2), (2, 1), (2, 0),
        (3, 0),
        (4, 0), (4, 1), (4, 2), (4, 3), (4, 4),
    ]
    transforms = [
        lambda r, c: (r, c),
        lambda r, c: (4 - r, 4 - c),
        lambda r, c: (c, r),
        lambda r, c: (4 - c, 4 - r),
    ]
    for tf in transforms:
        pts = [tf(r, c) for r, c in base_snake]
        tail_pt = pts[-1]
        snake_stones = _mask_from_coords(pts[:-1])
        walls_all = CG_FULL ^ _mask_from_coords(pts)
        # Prüfe sowohl me fängt op-Schlange auf tail_pt als auch op droht me-Schlange (reply_cap)
        for me_m, op_m in ((walls_all, snake_stones), (snake_stones, walls_all)):
            ref = eval_cg_reference(me_m, op_m)
            got = evaluate_cg_board_provenet(me_m, op_m)
            assert got == ref, f"Snake mismatch at tail={tail_pt}"


def test_kb_random_boards_batch_exact() -> None:
    rng = np.random.default_rng(202612)
    me_list: list[int] = []
    op_list: list[int] = []
    while len(me_list) < 40:
        occ = 0
        me = 0
        op = 0
        # Zufällige gültige Belegung ohne tote Gruppen (alle bestehenden Steine haben >= 1 Freiheit)
        n_stones = int(rng.integers(4, 19))
        perm = rng.permutation(CG_CELLS).tolist()
        for idx, p in enumerate(perm[:n_stones]):
            bit = 1 << p
            if idx & 1:
                me |= bit
            else:
                op |= bit
            occ |= bit
        # Schneller Filter über Referenz: keine 0-Freiheiten-Steine vorab
        from src.netresearch_kb import _groups_with_liberties

        empty = CG_FULL ^ occ
        if any(libs == 0 for _g, libs in _groups_with_liberties(me, empty)):
            continue
        if any(libs == 0 for _g, libs in _groups_with_liberties(op, empty)):
            continue
        me_list.append(me)
        op_list.append(op)

    leg_g, cap_g, rep_g = evaluate_cg_boards_provenet(me_list, op_list, ticks=KB_TICKS)
    for i in range(len(me_list)):
        leg_r, cap_r, rep_r = eval_cg_reference(me_list[i], op_list[i])
        assert int(leg_g[i]) == leg_r
        assert int(cap_g[i]) == cap_r
        assert rep_g[i].tolist() == rep_r


def test_kb_formal_proofs_all_proved() -> None:
    res = verify_kb_provenet_formal()
    assert res["all_proved"] is True
    assert len(res["theorems"]) == 6
    for name, info in res["theorems"].items():
        assert info["status"] == "PROVED", f"{name} failed: {info}"


def test_kb_c99_export_and_verify(tmp_path: Path) -> None:
    rng = np.random.default_rng(3105)
    me_l: list[int] = [0]
    op_l: list[int] = [0]
    for _ in range(19):
        cells = rng.permutation(CG_CELLS)[:10].tolist()
        me = sum(1 << p for p in cells[:5])
        op = sum(1 << p for p in cells[5:])
        me_l.append(me)
        op_l.append(op)

    test_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\cg_positions_test.csv")
    if test_csv.exists():
        te_me, te_op, te_leg, te_cap, te_rep = load_cg_csv(test_csv)
        me_arr = np.concatenate([np.asarray(me_l, dtype=np.uint32), te_me[:50]])
        op_arr = np.concatenate([np.asarray(op_l, dtype=np.uint32), te_op[:50]])
        # Referenzwerte für synthetische Boards voranstellen
        syn_leg, syn_cap, syn_rep = [], [], []
        for m, o in zip(me_l, op_l):
            lr, cr, rr = eval_cg_reference(m, o)
            syn_leg.append(lr)
            syn_cap.append(cr)
            syn_rep.append(rr)
        leg_arr = np.concatenate([np.asarray(syn_leg, dtype=np.uint32), te_leg[:50]])
        cap_arr = np.concatenate([np.asarray(syn_cap, dtype=np.uint32), te_cap[:50]])
        rep_arr = np.vstack([np.asarray(syn_rep, dtype=np.uint32), te_rep[:50]])
    else:
        me_arr = np.asarray(me_l, dtype=np.uint32)
        op_arr = np.asarray(op_l, dtype=np.uint32)
        leg_arr, cap_arr, rep_arr = evaluate_cg_boards_provenet(me_arr, op_arr)

    c_out = tmp_path / "kb_capturego.c"
    report = export_kb_c99_and_verify(
        None, me_arr, op_arr, leg_arr, cap_arr, rep_arr, c_out, ticks=KB_TICKS, bench_iters=20
    )
    assert report["total_mismatches"] == 0
    assert c_out.exists()
    assert not list(Path(".").glob("*.o"))
    assert not list(Path(".").glob("*.exe"))


def test_kb_queries_v0_loader_and_roundtrip(tmp_path: Path) -> None:
    q_csv = tmp_path / "queries.csv"
    out_csv = tmp_path / "preds.csv"
    # Enthält leeres Brett, normale Stellung sowie ein "fehlgelesenes" 0-Freiheiten-Brett
    zero_lib_me = _mask_from_coords([(0, 0)])
    zero_lib_op = _mask_from_coords([(0, 1), (1, 0)])
    q_csv.write_text(
        f"me,op\n0,0\n8,16\n{zero_lib_me},{zero_lib_op}\n",
        encoding="utf-8",
    )
    me_q, op_q = load_cg_queries_csv(q_csv)
    assert me_q.tolist() == [0, 8, zero_lib_me]
    assert op_q.tolist() == [0, 16, zero_lib_op]

    rep = evaluate_kb_queries_csv(q_csv, out_csv)
    assert rep["boards"] == 3
    assert rep["masks"] == 81
    assert rep["ref_mismatches"] == 0
    me_out, op_out, leg_out, cap_out, rep_out = load_cg_csv(out_csv)
    assert me_out.tolist() == [0, 8, zero_lib_me]
    assert leg_out.shape == (3,) and cap_out.shape == (3,) and rep_out.shape == (3, 25)


def test_kb_uncertain_safe_legal_roundtrip(tmp_path: Path) -> None:
    # Eck-Selbstmord an (0,0), wenn (0,1) sicher me oder op ist, und (1,0) unsicher!
    me = _mask_from_coords([(0, 1), (1, 1), (2, 0)])
    op = _mask_from_coords([(0, 2)])
    unc = _mask_from_coords([(1, 0)])
    leg, leg_p, leg_o, safe_leg = evaluate_kb_uncertain_provenet([me], [op], [unc])
    # Wenn (1,0) als op angenommen wird (pess), ist (0,0) fuer me legal (schlaegt (1,0) nicht, (0,1) hat (1,1)...);
    # Testet v.a. sicheren Eck-Selbstmord: me bei (0,2),(1,1), op bei (1,0), (0,1) unsicher
    in_csv = tmp_path / "unc_in.csv"
    out_csv = tmp_path / "unc_out.csv"
    me2 = 0
    op2 = _mask_from_coords([(1, 0), (0, 2)])
    unc2 = _mask_from_coords([(0, 1)])
    l2, lp2, lo2, sl2 = evaluate_kb_uncertain_provenet([me2], [op2], [unc2])
    # (0,0) ist legal wenn (0,1)=empty (opt), aber illegal (Selbstmord) wenn (0,1)=op (pess)!
    assert bool(int(lo2[0]) & 1) and not bool(int(lp2[0]) & 1)
    assert not bool(int(sl2[0]) & 1)

    in_csv.write_text(
        f"me,op,uncertain,legal,legal_pess,legal_opt,safe_legal\n"
        f"{me},{op},{unc},{int(leg[0])},{int(leg_p[0])},{int(leg_o[0])},{int(safe_leg[0])}\n"
        f"{me2},{op2},{unc2},{int(l2[0])},{int(lp2[0])},{int(lo2[0])},{int(sl2[0])}\n",
        encoding="utf-8",
    )
    rep = evaluate_kb_uncertain_csv(in_csv, out_csv)
    assert rep["rows"] == 2
    assert rep["expected_mismatches"] == 0
    assert out_csv.exists()


def test_kb_uncertain_pessimistic_tactics_exact_vs_bruteforce() -> None:
    from src.netresearch_kb import _groups_with_liberties

    rng = np.random.default_rng(20261202)
    tested = 0
    while tested < 16:
        cells = rng.permutation(CG_CELLS).tolist()
        me_cert = sum(1 << p for p in cells[:5])
        op_cert = sum(1 << p for p in cells[5:10])
        u_pts = cells[10 : 10 + int(rng.integers(1, 5))]
        unc = sum(1 << p for p in u_pts)
        # Belege U exemplarisch fuer (me, op) Ausgangslage
        me = me_cert | (1 << u_pts[0])
        op = op_cert
        # Alle Gruppen muessen >= 1 Freiheit haben (gueltige Ausgangslage)
        em0 = CG_FULL ^ (me | op)
        if any(lb == 0 for _, lb in _groups_with_liberties(me, em0)):
            continue
        if any(lb == 0 for _, lb in _groups_with_liberties(op, em0)):
            continue

        tac = evaluate_kb_uncertain_tactics_provenet(me, op, unc)
        # Erschoepfende Brute-Force-Pruefung ueber alle 3^|U| Belegungen (vollstaendige reply_cap_any-Semantik)
        bf_cap_certain = CG_FULL ^ unc
        bf_rep = [0] * CG_CELLS

        n_u = len(u_pts)
        for assign in range(3**n_u):
            tmp = assign
            m_s = me_cert
            o_s = op_cert
            for up in u_pts:
                st = tmp % 3
                tmp //= 3
                if st == 1:
                    m_s |= 1 << up
                elif st == 2:
                    o_s |= 1 << up
            leg_s, cap_s, rep_s = eval_cg_reference(m_s, o_s)
            bf_cap_certain &= cap_s & (CG_FULL ^ unc)
            for a in range(CG_CELLS):
                bit_a = 1 << a
                if (tac["safe_legal"] & bit_a) and not (tac["cap_certain"] & bit_a):
                    if (leg_s & bit_a) and not (cap_s & bit_a):
                        bf_rep[a] |= rep_s[a]

        assert tac["cap_certain"] == bf_cap_certain
        for a in range(CG_CELLS):
            if (tac["safe_legal"] & (1 << a)) and not (tac["cap_certain"] & (1 << a)):
                assert tac["reply_cap_pess"][a] == bf_rep[a], f"board={tested} a={a}"
        tested += 1


def test_kb_v2_reference_small_exact_if_present() -> None:
    import csv

    v2_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\kb_v2_reference_small.csv")
    if not v2_csv.exists():
        return
    with v2_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    sub = rows[:150]
    me = np.asarray([int(r["me"]) for r in sub], dtype=np.uint32)
    op = np.asarray([int(r["op"]) for r in sub], dtype=np.uint32)
    unc = np.asarray([int(r["uncertain"]) for r in sub], dtype=np.uint32)
    exp_sl = np.asarray([int(r["safe_legal"]) for r in sub], dtype=np.uint32)
    exp_cc = np.asarray([int(r["cap_certain"]) for r in sub], dtype=np.uint32)
    exp_rep = np.asarray([[int(r[f"reply_cap_any_{a}"]) for a in range(CG_CELLS)] for r in sub], dtype=np.uint32)

    got_sl, got_cc, got_rep = evaluate_kb_uncertain_tactics_batch_provenet(me, op, unc)
    assert np.array_equal(got_sl, exp_sl)
    assert np.array_equal(got_cc, exp_cc)
    assert np.array_equal(got_rep, exp_rep)


def test_kb_pess_v2_moves_and_suicide_flip() -> None:
    import csv

    # Selbstmord-Flip-Zeuge analog Zeile 2385: a=10 benoetigt Flip von u=5 nach me,
    # um ueberhaupt legal (mit Freiheit auf b=9) zu sein und dort von op auf 9 gefangen zu werden!
    me_c = sum(1 << p for p in (0, 1, 2, 3, 4, 16))
    op_c = sum(1 << p for p in (6, 7, 8, 11, 13, 14, 15, 19, 24))
    u_pts = [5, 12, 17, 21, 22, 23]
    unc = sum(1 << p for p in u_pts)
    moves_with_u = (1 << 10) | (1 << 5)
    got_mv, got_cc, got_rep = evaluate_kb_uncertain_tactics_batch_provenet(
        [me_c | (1 << 5)], [op_c], [unc], moves_arr=[moves_with_u]
    )
    assert int(got_mv[0]) == moves_with_u
    assert int(got_cc[0]) == 0

    bf_rep_10 = 0
    bf_rep_5 = 0
    for assign in range(3 ** len(u_pts)):
        tmp = assign
        ms = me_c
        os = op_c
        for up in u_pts:
            st = tmp % 3
            tmp //= 3
            if st == 1:
                ms |= 1 << up
            elif st == 2:
                os |= 1 << up
        ls, cs, rs = eval_cg_reference(ms, os)
        if ((ls >> 10) & 1) and not ((cs >> 10) & 1):
            bf_rep_10 |= rs[10]
        if ((ls >> 5) & 1) and not ((cs >> 5) & 1):
            bf_rep_5 |= rs[5]
    assert bool(int(got_rep[0, 10]) & (1 << 9))
    assert int(got_rep[0, 10]) == bf_rep_10
    assert int(got_rep[0, 5]) == bf_rep_5

    pess_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\kb_pess_v2_expected.csv")
    if pess_csv.exists():
        with pess_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        pick = [2385, 2418, 2857] + [i for i, r in enumerate(rows) if bin(int(r["uncertain"])).count("1") == 6][:30]
        sub = [rows[i] for i in pick if i < len(rows)]
        me_a = np.asarray([int(r["me"]) for r in sub], dtype=np.uint32)
        op_a = np.asarray([int(r["op"]) for r in sub], dtype=np.uint32)
        unc_a = np.asarray([int(r["uncertain"]) for r in sub], dtype=np.uint32)
        mv_a = np.asarray([int(r["moves"]) for r in sub], dtype=np.uint32)
        exp_cc = np.asarray([int(r["cap_certain"]) for r in sub], dtype=np.uint32)
        exp_rep = np.asarray([[int(r[f"reply_cap_any_{a}"]) for a in range(CG_CELLS)] for r in sub], dtype=np.uint32)
        gm, gc, gr = evaluate_kb_uncertain_tactics_batch_provenet(me_a, op_a, unc_a, moves_arr=mv_a)
        assert np.array_equal(gm, mv_a)
        assert np.array_equal(gc, exp_cc)
        assert np.array_equal(gr, exp_rep)


def test_kb_prob_v3_rotdd_wmc_exact_vs_bruteforce() -> None:
    from src.netresearch_kb import _groups_with_liberties

    rng = np.random.default_rng(20261203)
    me_l: list[int] = [0]
    op_l: list[int] = [1]
    unc_l: list[int] = [0]
    mv_l: list[int] = [CG_FULL ^ 1]
    probs_l: list[str] = [""]

    # Gezieltes Brett mit Selbstmord-Flip, Other-Atari, Self-Atari und moves & unc != 0
    me_spec = _mask_from_coords([(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (3, 1)])
    op_spec = _mask_from_coords([(1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (2, 4), (3, 0), (3, 4)])
    unc_spec = _mask_from_coords([(1, 0), (2, 2), (3, 2)])
    mv_spec = _mask_from_coords([(2, 0), (1, 0), (4, 1), (4, 2)])
    me_l.append(me_spec | (1 << 5))
    op_l.append(op_spec)
    unc_l.append(unc_spec)
    mv_l.append(mv_spec)
    # Bewusst unnormierte Leser-Summe (0.999999) wie in realen Exporten
    probs_l.append("5:0.200000/0.500000/0.299999;12:0.600000/0.250000/0.150000;17:0.100000/0.300000/0.600000")

    while len(me_l) < 16:
        cells = rng.permutation(CG_CELLS).tolist()
        n_u = int(rng.integers(1, 5))
        u_pts = sorted(cells[:n_u])
        me_cert = sum(1 << p for p in cells[n_u : n_u + 5])
        op_cert = sum(1 << p for p in cells[n_u + 5 : n_u + 10])
        unc = sum(1 << p for p in u_pts)
        me0 = me_cert | (1 << u_pts[0])
        em0 = CG_FULL ^ (me0 | op_cert)
        if any(lb == 0 for _, lb in _groups_with_liberties(me0, em0)):
            continue
        if any(lb == 0 for _, lb in _groups_with_liberties(op_cert, em0)):
            continue
        moves = (CG_FULL ^ (me_cert | op_cert | unc)) | (1 << u_pts[0])
        parts = []
        for q in u_pts:
            w = rng.dirichlet([1.0, 1.0, 1.0])
            parts.append(f"{q}:{w[0]:.6f}/{w[1]:.6f}/{w[2]:.6f}")
        me_l.append(me0)
        op_l.append(op_cert)
        unc_l.append(unc)
        mv_l.append(moves)
        probs_l.append(";".join(parts))

    p_cap, p_rep, p_ill, stats = evaluate_kb_prob_v3_provenet(me_l, op_l, unc_l, mv_l, probs_l)
    assert stats["layerstack_cert_mismatches"] == 0
    assert stats["total_tdd_nodes"] < stats["total_raw_leaves"]

    max_err = 0.0
    for i in range(len(me_l)):
        mc = me_l[i] & ~unc_l[i]
        oc = op_l[i] & ~unc_l[i]
        mv = mv_l[i]
        plist = parse_kb_probs(probs_l[i])
        k = len(plist)
        bf_c = [0.0] * CG_CELLS
        bf_r = [0.0] * CG_CELLS
        bf_i = [0.0] * CG_CELLS
        for assign in range(3**k):
            tmp = assign
            ms, os = mc, oc
            w = 1.0
            for q, pe, pm, po in plist:
                st = tmp % 3
                tmp //= 3
                if st == 0:
                    w *= pe
                elif st == 1:
                    w *= pm
                    ms |= 1 << q
                else:
                    w *= po
                    os |= 1 << q
            leg_s, cap_s, rep_s = eval_cg_reference(ms, os)
            for a in range(CG_CELLS):
                if not ((mv >> a) & 1):
                    continue
                if not ((leg_s >> a) & 1):
                    bf_i[a] += w
                elif (cap_s >> a) & 1:
                    bf_c[a] += w
                elif rep_s[a] != 0:
                    bf_r[a] += w
        for a in range(CG_CELLS):
            max_err = max(
                max_err,
                abs(float(p_cap[i, a]) - bf_c[a]),
                abs(float(p_rep[i, a]) - bf_r[a]),
                abs(float(p_ill[i, a]) - bf_i[a]),
            )
    assert max_err < 1e-12, f"Brute-force discrepancy: {max_err}"


def test_kb_prob_v3_csv_roundtrip_and_netresearch_sample(tmp_path: Path) -> None:
    import csv

    syn_in = tmp_path / "syn_prob_v3.csv"
    syn_out = tmp_path / "syn_prob_v3_out.csv"
    cap_cols = [f"p_cap_{a}" for a in range(CG_CELLS)]
    rep_cols = [f"p_rep_{a}" for a in range(CG_CELLS)]
    ill_cols = [f"p_ill_{a}" for a in range(CG_CELLS)]
    header = ["me", "op", "uncertain", "moves", "probs"] + cap_cols + rep_cols + ill_cols
    zeros = ["0.000000000"] * CG_CELLS
    with syn_in.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        # Leeres Brett: alle 25 Zuege legal, 0/0/0
        w.writerow([0, 0, 0, CG_FULL, ""] + zeros + zeros + zeros)
        # op auf (0,1)=2: Zug (0,0)=0 loest Selbst-Atari aus -> p_rep_0 = 1.0
        rep_row = ["0.000000000"] * CG_CELLS
        rep_row[0] = "1.000000000"
        w.writerow([0, 2, 0, CG_FULL ^ 2, ""] + zeros + rep_row + zeros)

    syn_rep = evaluate_kb_prob_v3_csv(syn_in, syn_out)
    assert syn_rep["tol_mismatches"] == 0
    assert syn_rep["layerstack_cert_mismatches"] == 0
    assert syn_out.exists()
    with syn_out.open("r", encoding="utf-8", newline="") as fh:
        out_rows = list(csv.DictReader(fh))
        assert len(out_rows) == 2
        assert len(out_rows[0]) == 80
        assert out_rows[1]["p_rep_0"] == "1.000000000"

    nr_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\kb_prob_v3_expected.csv")
    if not nr_csv.exists():
        return
    with nr_csv.open("r", encoding="utf-8", newline="") as fh:
        all_rows = list(csv.DictReader(fh))
    det_s = [r for r in all_rows if int(r["uncertain"]) == 0][:5]
    mv_u_s = [r for r in all_rows if int(r["moves"]) & int(r["uncertain"])][:10]
    ill_s = [r for r in all_rows if any(float(r[c]) > 0.0 for c in ill_cols)][:10]
    u6_s = [r for r in all_rows if int(r["uncertain"]).bit_count() == 6][:15]
    sample = det_s + mv_u_s + ill_s + u6_s

    smp_in = tmp_path / "nr_prob_sample.csv"
    smp_out = tmp_path / "nr_prob_sample_out.csv"
    with smp_in.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(sample)

    rep = evaluate_kb_prob_v3_csv(smp_in, smp_out, tol=1e-8)
    assert rep["rows"] == len(sample)
    assert rep["tol_mismatches"] == 0
    assert rep["layerstack_cert_mismatches"] == 0
    assert rep["max_abs_err"] <= 1e-9
