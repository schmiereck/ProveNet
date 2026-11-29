"""Experiment 15: Blondie24 in ProveNet - Ko-Evolution eines 16-Wort-Blatt-Evaluators für 2-Ply-Suche."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.board_games import (
    AlphaBetaBot,
    apply_move,
    build_opening_suite,
    encode_canonical_grid,
    get_game_spec,
    get_reference_bots,
    legal_moves,
)
from src.coevolution import (
    BatchedArenaEvaluator,
    GenomeAlphaBetaBot,
    calibrate_reference_bots,
    co_evolve_game,
    elo_on_calibrated_ruler,
    evaluate_against_bots,
    play_bot_vs_bot_game,
)
from src.isa import disassemble_instruction


def _format_genome_rom(genome: np.ndarray) -> str:
    lines: list[str] = []
    for m_idx in range(genome.shape[0]):
        row_str = []
        for pc in range(genome.shape[1]):
            w = int(genome[m_idx, pc]) & 0x0FFF
            if w != 0:
                row_str.append(f"pc{pc}={disassemble_instruction(w)}")
        lines.append(f"mod{m_idx}: " + (", ".join(row_str) if row_str else "(all NOP)"))
    return "\n".join(lines)


def _collect_minimax_states(
    genome: np.ndarray,
    bots: dict[str, object],
    openings: list[tuple[np.ndarray, int]],
    ticks: int = 6,
) -> list[tuple[np.ndarray, int]]:
    ev = BatchedArenaEvaluator(
        "checkers6", num_layers=1, o_init_mode="zero", signed_score=True
    )
    rng = np.random.default_rng(777)
    states: list[tuple[np.ndarray, int]] = []
    seen: set[bytes] = set()
    max_plies = get_game_spec("checkers6").max_plies
    for op in openings:
        for bot in bots.values():
            for color in (1, -1):
                board, player = op[0].copy(), int(op[1])
                for ply in range(max_plies):
                    if not legal_moves("checkers6", board, player):
                        break
                    if player == color:
                        key = bytes([1 if player == 1 else 2]) + board.tobytes()
                        if key not in seen:
                            seen.add(key)
                            states.append((board.copy(), player))
                        mv = ev.select_single_move(
                            genome,
                            board,
                            player,
                            ticks_per_move=ticks,
                            tie_mode="first",
                            eval_mode="minimax_d2",
                        )
                        assert mv is not None
                    else:
                        mv = bot.select_move("checkers6", board, player, rng)  # type: ignore[attr-defined]
                    board, player, done, _ = apply_move("checkers6", board, player, mv, ply)
                    if done:
                        break
    return states


def _prune_minimax_d2_exact(
    genome: np.ndarray,
    states: list[tuple[np.ndarray, int]],
    ticks: int = 6,
) -> tuple[np.ndarray, int]:
    """Entfernt Befehle ohne einen 2-Ply-Minimax-Zug auf den gesammelten Zuständen zu ändern."""
    pruned = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    if not states:
        return pruned, int(np.count_nonzero(pruned))

    ev = BatchedArenaEvaluator(
        "checkers6",
        num_layers=1,
        num_mods=int(pruned.shape[-2]),
        mod_len=int(pruned.shape[-1]),
        o_init_mode="zero",
        signed_score=True,
    )

    # Pre-encode aller 2-Ply-Blätter über alle Zustände mit >=2 Zügen
    leaf_grids: list[np.ndarray] = []
    state_specs: list[
        tuple[
            list[tuple[int, ...]],
            list[tuple[int | None, list[tuple[int | None, int]]]],
        ]
    ] = []
    win_score = 1_000_000_000
    for board, player in states:
        mvs1 = legal_moves("checkers6", board, player)
        if len(mvs1) <= 1:
            state_specs.append((mvs1, []))
            continue
        root_specs: list[tuple[int | None, list[tuple[int | None, int]]]] = []
        for mv1 in mvs1:
            nxt1, opp, done1, w1 = apply_move("checkers6", board, player, mv1, 0)
            if done1:
                root_specs.append(
                    (win_score if w1 == player else (-win_score if w1 == -player else 0), [])
                )
                continue
            mvs2 = legal_moves("checkers6", nxt1, opp)
            if not mvs2:
                root_specs.append((win_score, []))
                continue
            rep_specs: list[tuple[int | None, int]] = []
            for mv2 in mvs2:
                nxt2, _, done2, w2 = apply_move("checkers6", nxt1, opp, mv2, 1)
                if done2:
                    lc = (
                        (win_score - 1)
                        if w2 == player
                        else (-(win_score - 1) if w2 == -player else 0)
                    )
                    rep_specs.append((lc, -1))
                else:
                    lidx = len(leaf_grids)
                    leaf_grids.append(encode_canonical_grid("checkers6", nxt2, player))
                    rep_specs.append((None, lidx))
            root_specs.append((None, rep_specs))
        state_specs.append((mvs1, root_specs))

    leaf_batch = (
        np.stack(leaf_grids, axis=0)
        if leaf_grids
        else np.zeros((0, 32), dtype=np.uint16)
    )
    n_eval = leaf_batch.shape[0]

    def _moves_for(g_arr: np.ndarray) -> list[tuple[int, ...] | None]:
        leaf_scores = (
            ev._board_scores(ev._run_grids([g_arr] * n_eval, leaf_batch, ticks))
            if n_eval > 0
            else np.zeros(0, dtype=np.int64)
        )
        out: list[tuple[int, ...] | None] = []
        for mvs1, root_specs in state_specs:
            if not mvs1:
                out.append(None)
                continue
            if len(mvs1) == 1:
                out.append(mvs1[0])
                continue
            best_mv = mvs1[0]
            best_sc = -win_score - 100
            for mv1, (c_sc, rep_specs) in zip(mvs1, root_specs):
                if c_sc is not None:
                    sc = c_sc
                else:
                    sc = win_score + 10
                    for rc, lidx in rep_specs:
                        v = rc if rc is not None else int(leaf_scores[lidx])
                        if v < sc:
                            sc = v
                if sc > best_sc:
                    best_sc = sc
                    best_mv = mv1
            out.append(best_mv)
        return out

    base_moves = _moves_for(pruned)
    for idx in np.ndindex(pruned.shape):
        old_word = int(pruned[idx])
        if old_word == 0:
            continue
        pruned[idx] = np.uint16(0)
        if _moves_for(pruned) != base_moves:
            pruned[idx] = np.uint16(old_word)
    return pruned, int(np.count_nonzero(pruned))


def _duel_bots(
    name_a: str,
    bot_a: object,
    name_b: str,
    bot_b: object,
    openings: list[tuple[np.ndarray, int]],
    seed: int = 500,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    w_a, d_cnt, l_a = 0, 0, 0
    for op in openings:
        for a_is_p1 in (True, False):
            if a_is_p1:
                w, _ = play_bot_vs_bot_game("checkers6", bot_a, bot_b, op, rng)  # type: ignore[arg-type]
                sc = 1 if w == 1 else (0 if w == 0 else -1)
            else:
                w, _ = play_bot_vs_bot_game("checkers6", bot_b, bot_a, op, rng)  # type: ignore[arg-type]
                sc = 1 if w == -1 else (0 if w == 0 else -1)
            if sc == 1:
                w_a += 1
            elif sc == 0:
                d_cnt += 1
            else:
                l_a += 1
    rate = (w_a + 0.5 * d_cnt) / (2 * len(openings))
    print(
        f"  Duell {name_a} vs {name_b}: {w_a}W-{d_cnt}D-{l_a}L (Score={rate:.2f})",
        flush=True,
    )
    return {"wins": w_a, "draws": d_cnt, "losses": l_a, "score_rate": rate}


def main() -> None:
    ticks = 6
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    openings = build_opening_suite("checkers6")
    bots = get_reference_bots("checkers6")

    base_pts, base_gms, bot_names, ref_elos = calibrate_reference_bots(
        "checkers6", bots, openings, seed=1300
    )
    print("=== Exp 15: Blondie24 in ProveNet (minimax_d2, o_init=zero, signed) ===", flush=True)
    print(
        "  Referenz-Leiter: "
        + ", ".join(f"{n}={float(ref_elos[i]):.1f}" for i, n in enumerate(bot_names)),
        flush=True,
    )

    # Gen-1 Zeitmessung für Pop=24 (falls >6s -> Pop=20, Gen=40)
    t_warm = time.perf_counter()
    ev_warm = BatchedArenaEvaluator(
        "checkers6", num_layers=1, o_init_mode="zero", signed_score=True
    )
    rng_w = np.random.default_rng(15)
    gs_w = [rng_w.integers(0, 4096, size=(2, 8), dtype=np.uint16) for _ in range(24)]
    ev_warm.play_batch(
        gs_w * 4,
        gs_w[::-1] * 4,
        [openings[i % len(openings)] for i in range(96)],
        ticks_per_move=ticks,
        tie_mode="random",
        rng=rng_w,
        eval_mode="minimax_d2",
    )
    gen1_est = time.perf_counter() - t_warm
    pop_size, generations = (20, 40) if gen1_est > 6.0 else (24, 50)
    print(
        f"  Warmup Gen-1 (96 Spiele) = {gen1_est:.2f}s -> gewählte Config: Pop={pop_size}, Gen={generations}, Ticks={ticks}",
        flush=True,
    )

    res = co_evolve_game(
        game_name="checkers6",
        is_het=False,
        pop_size=pop_size,
        generations=generations,
        ticks_per_move=ticks,
        seed=150,
        bots=bots,
        base_pts=base_pts,
        base_gms=base_gms,
        bot_names=bot_names,
        openings=openings,
        num_layers=1,
        tie_mode="random",
        eval_mode="minimax_d2",
        o_init_mode="zero",
        signed_score=True,
    )
    champ = res["champion"]
    assert isinstance(champ, np.ndarray)
    ckpts = res["checkpoints"]
    assert isinstance(ckpts, list)

    states = _collect_minimax_states(champ, bots, openings, ticks)
    pruned, active_pruned = _prune_minimax_d2_exact(champ, states, ticks)
    pruned_res = evaluate_against_bots(
        pruned,
        "checkers6",
        bots,
        openings,
        ticks_per_move=ticks,
        seed=950,
        tie_mode="random",
        eval_mode="minimax_d2",
        o_init_mode="zero",
        signed_score=True,
    )
    pruned_elo = elo_on_calibrated_ruler(pruned_res, base_pts, base_gms, bot_names)
    print(
        f"\n  Exakt-Pruned ({len(states)} Zustände): {int(np.count_nonzero(champ & 0x0FFF))} -> "
        f"{active_pruned} Befehle | Pruned-Elo={pruned_elo:.1f} | "
        + ", ".join(f"{b}={pruned_res[b]['score_rate']:.2f}" for b in bot_names),
        flush=True,
    )
    print("  Minimal-ROM Disassembly:", flush=True)
    for line in _format_genome_rom(pruned).splitlines():
        print(f"    {line}", flush=True)

    # Probe B: Material- & Positionswerte des Blatt-Evaluators
    ev_p = BatchedArenaEvaluator(
        "checkers6", num_layers=1, o_init_mode="zero", signed_score=True
    )

    def _board_val(piece: int, r: int = 2, c: int = 2) -> int:
        bb = np.zeros((6, 6), dtype=np.int8)
        if piece != 0:
            bb[r, c] = np.int8(piece)
        g = encode_canonical_grid("checkers6", bb, 1)[None, :]
        return int(ev_p._board_scores(ev_p._run_grids([pruned], g, ticks))[0])

    probe_b = {
        "own_king": _board_val(2),
        "own_man": _board_val(1),
        "empty": _board_val(0),
        "opp_man": _board_val(-1),
        "opp_king": _board_val(-2),
        "center_2_2": _board_val(1, 2, 2),
        "edge_2_0": _board_val(1, 2, 0),
    }
    print(
        f"  Probe B (Blattwerte @ 2,2): OwnKing={probe_b['own_king']}, OwnMan={probe_b['own_man']}, "
        f"Empty={probe_b['empty']}, OppMan={probe_b['opp_man']}, OppKing={probe_b['opp_king']} | "
        f"Center={probe_b['center_2_2']} vs Edge={probe_b['edge_2_0']}",
        flush=True,
    )

    # Direkte Such-Duelle (20 Partien je Paar)
    print("\n=== Direkte Blondie24 Such-Duelle & Zero-Shot-Transfer (20 Partien/Paar) ===", flush=True)
    ab2 = AlphaBetaBot(depth=2)
    ab4 = AlphaBetaBot(depth=4)
    g_d2 = GenomeAlphaBetaBot(
        pruned, "checkers6", depth=2, ticks_per_move=ticks, o_init_mode="zero", signed_score=True
    )
    g_d4 = GenomeAlphaBetaBot(
        pruned, "checkers6", depth=4, ticks_per_move=ticks, o_init_mode="zero", signed_score=True
    )
    duels = {
        "GenomeAB(d2)_vs_AlphaBeta(d2)": _duel_bots(
            "GenomeAB(d2)", g_d2, "AlphaBeta(d2)", ab2, openings, seed=601
        ),
        "GenomeAB(d4)_vs_AlphaBeta(d2)": _duel_bots(
            "GenomeAB(d4)", g_d4, "AlphaBeta(d2)", ab2, openings, seed=602
        ),
        "GenomeAB(d4)_vs_AlphaBeta(d4)": _duel_bots(
            "GenomeAB(d4)", g_d4, "AlphaBeta(d4)", ab4, openings, seed=603
        ),
    }

    brain_path = brains_dir / "exp15_checkers6_blondie_d2.json"
    payload = {
        "experiment": 15,
        "pop_size": pop_size,
        "generations": generations,
        "ticks": ticks,
        "warmup_sec": round(gen1_est, 2),
        "checkpoints": ckpts,
        "pruned_elo": round(pruned_elo, 1),
        "pruned_bot_results": pruned_res,
        "pruned_active_words": active_pruned,
        "probe_b": probe_b,
        "duels": duels,
        "runtime_sec": res["runtime_sec"],
        "genome": champ.tolist(),
        "pruned_genome": pruned.tolist(),
    }
    brain_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  Gespeichert: {brain_path}", flush=True)


if __name__ == "__main__":
    main()
