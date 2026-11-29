"""Tests für Brettspiel-Regeln, Referenz-Bots, Elo-Kalibrierung & BatchedArenaEvaluator."""

import numpy as np

from src.board_games import (
    ARENA_GAMES,
    CELL_EDGE,
    CELL_GOAL_EDGE,
    CELL_OPP,
    CELL_OPP_KING,
    CELL_OWN,
    CELL_OWN_KING,
    CHECKERS_DARK_SQUARES,
    AlphaBetaBot,
    PerfectTicTacToeBot,
    RandomBot,
    apply_move,
    build_opening_suite,
    canonical_view,
    compute_elo_ratings,
    encode_canonical_grid,
    get_game_spec,
    get_reference_bots,
    initial_board,
    legal_moves,
)
from src.coevolution import (
    BatchedArenaEvaluator,
    GenomeAlphaBetaBot,
    calibrate_reference_bots,
    evaluate_against_bots,
    play_bot_vs_bot_game,
)


def test_board_games_rules_and_symmetry() -> None:
    # 1) Tic-Tac-Toe Sofortsieg & Unentschieden
    b_ttt = initial_board("tictactoe")
    assert b_ttt.shape == (3, 3)
    b_ttt[0, 0] = 1
    b_ttt[0, 1] = 1
    nxt, nxt_p, done, w = apply_move("tictactoe", b_ttt, 1, (0, 2), 2)
    assert done and w == 1 and nxt_p == -1

    # 2) Breakthrough 5x5 kanonische vertikale Spiegelung für Spieler -1
    b_bt = initial_board("breakthrough5")
    moves_p1 = legal_moves("breakthrough5", b_bt, 1)
    assert len(moves_p1) == 13  # Reihe 3 hat 5 Steine -> 3*3 + 2*2 = 13 Züge
    moves_p2 = legal_moves("breakthrough5", b_bt, -1)
    assert len(moves_p2) == 13
    for rf, cf, rt, ct in moves_p2:
        assert rf == 1 and rt == 2  # P2 zieht strikt nach Süden
    canon_p2 = canonical_view("breakthrough5", b_bt, -1)
    assert np.array_equal(canon_p2, b_bt)  # Anfangsstellung ist Punktsymmetrisch!

    # Durchbruch bis Grundlinie löst sofortigen Sieg aus
    b_bt_win = np.zeros((5, 5), dtype=np.int8)
    b_bt_win[1, 2] = 1
    b_bt_win[0, 0] = -1
    _, _, done_bt, w_bt = apply_move("breakthrough5", b_bt_win, 1, (1, 2, 0, 2), 10)
    assert done_bt and w_bt == 1

    # 3) Capture-Go 5x5: Selbstmord verboten, aber Schlagzug erlaubt & gewinnt sofort
    b_cg = initial_board("capture_go5")
    # Baue Ecke (0,0) komplett umzingelt von Spieler +1 -> für -1 ist (0,0) Selbstmord
    b_cg[0, 1] = 1
    b_cg[1, 0] = 1
    moves_suicide_check = legal_moves("capture_go5", b_cg, -1)
    assert (0, 0) not in moves_suicide_check

    # Umzingele einen Gegner-Stein bei (0,0) bis auf (1,0) -> (1,0) für +1 fängt & gewinnt sofort
    b_cap = np.zeros((5, 5), dtype=np.int8)
    b_cap[0, 0] = -1
    b_cap[0, 1] = 1
    moves_cap = legal_moves("capture_go5", b_cap, 1)
    assert (1, 0) in moves_cap
    _, _, done_cg, w_cg = apply_move("capture_go5", b_cap, 1, (1, 0), 3)
    assert done_cg and w_cg == 1

    # Grid-Kodierung hat Randwerte 255
    enc = encode_canonical_grid("tictactoe", initial_board("tictactoe"), 1)
    assert enc.shape == (16,) and int(enc[15]) == 255


def test_reference_bots_and_elo() -> None:
    rng = np.random.default_rng(77)
    # 1) PerfectTicTacToeBot verliert NIE gegen Random oder Heuristic
    bots_ttt = get_reference_bots("tictactoe")
    openings_ttt = build_opening_suite("tictactoe")
    perf: PerfectTicTacToeBot = bots_ttt["perfect"]  # type: ignore[assignment]
    for opp_name in ("random", "heuristic"):
        opp = bots_ttt[opp_name]
        for op in openings_ttt:
            w1, _ = play_bot_vs_bot_game("tictactoe", perf, opp, op, rng)
            assert w1 in (1, 0)
            w2, _ = play_bot_vs_bot_game("tictactoe", opp, perf, op, rng)
            assert w2 in (-1, 0)

    # 2) AlphaBeta(2) schlägt RandomBot klar auf breakthrough5 & capture_go5
    for gname in ("breakthrough5", "capture_go5"):
        rand_b = RandomBot()
        ab2 = AlphaBetaBot(depth=2)
        ops = build_opening_suite(gname)
        score = 0.0
        for op in ops:
            w1, _ = play_bot_vs_bot_game(gname, ab2, rand_b, op, rng)
            score += 1.0 if w1 == 1 else (0.5 if w1 == 0 else 0.0)
            w2, _ = play_bot_vs_bot_game(gname, rand_b, ab2, op, rng)
            score += 1.0 if w2 == -1 else (0.5 if w2 == 0 else 0.0)
        assert score / (2 * len(ops)) >= 0.80

    # 3) Elo-Kalibrierung ankert Random auf 1000 und ordnet Top-Bot darüber ein
    pts, gms, names, elos = calibrate_reference_bots("tictactoe", bots_ttt, openings_ttt[:5])
    idx_rand = names.index("random")
    idx_perf = names.index("perfect")
    assert np.isclose(elos[idx_rand], 1000.0)
    assert elos[idx_perf] > elos[idx_rand] + 150.0


def test_batched_arena_matches_single_games() -> None:
    rng = np.random.default_rng(55)
    for gname in ARENA_GAMES:
        spec = get_game_spec(gname)
        ops = build_opening_suite(gname)[:4]
        ev = BatchedArenaEvaluator(gname, num_layers=1, num_mods=2, mod_len=8)
        for is_het in (False, True):
            shape = (spec.topo.num_cells, 2, 8) if is_het else (2, 8)
            p1_gs = [rng.integers(0, 4096, size=shape, dtype=np.uint16) for _ in range(4)]
            p2_gs = [rng.integers(0, 4096, size=shape, dtype=np.uint16) for _ in range(4)]
            w_batch, pl_batch = ev.play_batch(p1_gs, p2_gs, ops, ticks_per_move=4)

            for i in range(4):
                w1, pl1 = ev.play_batch([p1_gs[i]], [p2_gs[i]], [ops[i]], ticks_per_move=4)
                assert w_batch[i] == w1[0]
                assert pl_batch[i] == pl1[0]


def test_checkers6_rules_mandatory_capture_and_afterstate() -> None:
    # 1) Startaufstellung + HexGrid2D(4, 8) Diagonal-Isomorphie + kanonische View
    b0 = initial_board("checkers6")
    assert b0.shape == (6, 6)
    assert int(np.sum(b0 == 1)) == 6
    assert int(np.sum(b0 == -1)) == 6
    assert int(np.sum(b0 == 0)) == 24
    # Symmetrie: kanonische View aus P2-Sicht ist identisch zum P1-Startbrett
    assert np.array_equal(canonical_view("checkers6", b0, -1), b0)

    spec = get_game_spec("checkers6")
    assert spec.topo.num_cells == 32
    assert spec.topo.width == 4 and spec.topo.height == 8
    g0 = encode_canonical_grid("checkers6", b0, 1)
    assert int(g0[7 * 4 + 0]) == int(CELL_GOAL_EDGE)
    assert int(g0[6 * 4 + 0]) == int(CELL_EDGE)
    assert int(g0[0 * 4 + 3]) == int(CELL_EDGE)
    # Jeder innere dunkle Diagonalnachbar entspricht exakt {N1, N2, N4, N5}
    nb_diag = (1, 2, 4, 5)
    for r, c in CHECKERS_DARK_SQUARES:
        idx = r * 4 + (c // 2)
        expected = {
            (r + dr) * 4 + ((c + dc) // 2)
            for dr in (-1, 1)
            for dc in (-1, 1)
            if 0 <= r + dr < 6 and 0 <= c + dc < 6
        }
        # Nachbarn im Gitter, die echte Brettfelder im inneren Bereich sind:
        actual = {
            int(spec.topo.neighbors[idx, k])
            for k in nb_diag
            if int(spec.topo.neighbors[idx, k]) // 4 < 6
            and int(spec.topo.neighbors[idx, k]) % 4 < 3
        }
        assert actual == expected

    # 2) Schlagzwang + Doppel-Sprung + Damen-Umwandlung
    b = np.zeros((6, 6), dtype=np.int8)
    b[4, 2] = np.int8(1)
    b[3, 3] = np.int8(-1)
    b[1, 3] = np.int8(-1)
    b[0, 0] = np.int8(-1)  # verbleibender Gegner-Stein, damit Partie weiterläuft
    b[5, 1] = np.int8(1)  # ruhiger Stein darf bei Schlagzwang NICHT ziehen
    moves = legal_moves("checkers6", b, 1)
    assert moves == [((4, 2), (2, 4), (0, 2))]

    nxt, nxt_p, done, w = apply_move("checkers6", b, 1, moves[0], 0)
    assert nxt_p == -1 and not done and w == 0
    assert int(nxt[0, 2]) == 2  # zur Dame befördert!
    assert int(nxt[3, 3]) == 0 and int(nxt[1, 3]) == 0  # beide geschlagen

    # 3) Damen-Kodierung + Rückwärtszug der Dame
    b_k = np.zeros((6, 6), dtype=np.int8)
    b_k[0, 2] = np.int8(2)
    b_k[2, 2] = np.int8(-2)
    gk = encode_canonical_grid("checkers6", b_k, 1)
    assert int(gk[0 * 4 + 1]) == int(CELL_OWN_KING)
    assert int(gk[2 * 4 + 1]) == int(CELL_OPP_KING)
    kmoves = legal_moves("checkers6", b_k, 1)
    assert ((0, 2), (1, 1)) in kmoves and ((0, 2), (1, 3)) in kmoves

    # 4) Afterstate-Modus batched == einzelnes Spiel & Evaluation gegen RandomBot
    rng = np.random.default_rng(101)
    ops = build_opening_suite("checkers6")[:4]
    ev = BatchedArenaEvaluator("checkers6", num_layers=1)
    g1 = [rng.integers(0, 4096, size=(2, 8), dtype=np.uint16) for _ in range(4)]
    g2 = [rng.integers(0, 4096, size=(2, 8), dtype=np.uint16) for _ in range(4)]
    wb, plb = ev.play_batch(
        g1, g2, ops, ticks_per_move=4, tie_mode="first", eval_mode="afterstate"
    )
    for i in range(4):
        w1, pl1 = ev.play_batch(
            [g1[i]], [g2[i]], [ops[i]], ticks_per_move=4, tie_mode="first", eval_mode="afterstate"
        )
        assert wb[i] == w1[0] and plb[i] == pl1[0]

    res = evaluate_against_bots(
        g1[0],
        "checkers6",
        {"random": RandomBot()},
        ops[:2],
        evaluator=ev,
        ticks_per_move=4,
        tie_mode="random",
        eval_mode="afterstate",
    )
    assert res["random"]["games"] == 4.0

    # 5) AlphaBetaBot(2) schlägt RandomBot deutlich auf checkers6
    ab2 = AlphaBetaBot(depth=2)
    rb = RandomBot()
    score = 0.0
    for op in ops:
        w1, _ = play_bot_vs_bot_game("checkers6", ab2, rb, op, rng)
        score += 1.0 if w1 == 1 else (0.5 if w1 == 0 else 0.0)
        w2, _ = play_bot_vs_bot_game("checkers6", rb, ab2, op, rng)
        score += 1.0 if w2 == -1 else (0.5 if w2 == 0 else 0.0)
    assert score / (2 * len(ops)) >= 0.75


def test_zero_init_signed_afterstate_and_minimax_d2() -> None:
    rng = np.random.default_rng(2027)
    ops = build_opening_suite("checkers6")[:4]
    ev = BatchedArenaEvaluator(
        "checkers6", num_layers=1, o_init_mode="zero", signed_score=True
    )
    assert np.all(ev._o_base == 0)

    # 1) Signed Score interpretiert 0xFFFF als -1 (int16)
    o_row = np.zeros((1, ev.n_cells), dtype=np.uint16)
    o_row[0, ev.playable_idx[0]] = np.uint16(65535)  # -1 in int16
    o_row[0, ev.playable_idx[1]] = np.uint16(10)
    assert int(ev._board_scores(o_row)[0]) == 9

    # 2) minimax_d2 batched == einzelnes Spiel + Power-of-2 Padding
    g1 = [rng.integers(0, 4096, size=(2, 8), dtype=np.uint16) for _ in range(3)]
    g2 = [rng.integers(0, 4096, size=(2, 8), dtype=np.uint16) for _ in range(3)]
    wb, plb = ev.play_batch(
        g1, g2, ops[:3], ticks_per_move=4, tie_mode="first", eval_mode="minimax_d2"
    )
    for i in range(3):
        w1, pl1 = ev.play_batch(
            [g1[i]],
            [g2[i]],
            [ops[i]],
            ticks_per_move=4,
            tie_mode="first",
            eval_mode="minimax_d2",
        )
        assert wb[i] == w1[0] and plb[i] == pl1[0]

    # 3) num_layers=2 (L2_hom) läuft mit o_init_mode='zero' konsistent
    ev2 = BatchedArenaEvaluator(
        "checkers6", num_layers=2, o_init_mode="zero", signed_score=True
    )
    w2_b, _ = ev2.play_batch(
        g1, g2, ops[:3], ticks_per_move=6, tie_mode="first", eval_mode="afterstate"
    )
    assert len(w2_b) == 3

    # 4) GenomeAlphaBetaBot läuft als ReferenceBot gegen RandomBot
    bot_g = GenomeAlphaBetaBot(
        g1[0], "checkers6", depth=2, ticks_per_move=4, o_init_mode="zero", signed_score=True
    )
    w_duel, _ = play_bot_vs_bot_game("checkers6", bot_g, RandomBot(), ops[0], rng)
    assert w_duel in (-1, 0, 1)
