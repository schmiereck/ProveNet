"""Tests für Brettspiel-Regeln, Referenz-Bots, Elo-Kalibrierung & BatchedArenaEvaluator."""

import numpy as np

from src.board_games import (
    ARENA_GAMES,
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
    calibrate_reference_bots,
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
