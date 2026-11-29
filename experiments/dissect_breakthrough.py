"""Experiment 12: Mechanistische Sezierung von arena_L1_hom_breakthrough5.json + Tie-Break-Ablation + De-Biased Co-Evolution."""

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
    apply_move,
    build_opening_suite,
    get_game_spec,
    get_reference_bots,
    initial_board,
    legal_moves,
)
from src.coevolution import (
    BatchedArenaEvaluator,
    calibrate_reference_bots,
    co_evolve_game,
    elo_on_calibrated_ruler,
    evaluate_against_bots,
)
from src.dissect import prune_arena_genome_exact, trace_board_evaluation
from src.isa import disassemble_instruction


def _print_rom(title: str, genome: np.ndarray) -> None:
    print(f"\n  {title}:", flush=True)
    for m in range(genome.shape[0]):
        line = " | ".join(
            f"{p}:{disassemble_instruction(int(genome[m, p]))}"
            for p in range(genome.shape[1])
        )
        print(f"    Mod {m}: {line}", flush=True)


def _format_board(board: np.ndarray) -> str:
    sym = {1: "X", -1: "O", 0: "."}
    return "\n".join("    " + " ".join(sym[int(board[r, c])] for c in range(5)) for r in range(5))


def main() -> None:
    t0 = time.perf_counter()
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brain_path = brains_dir / "arena_L1_hom_breakthrough5.json"
    data = json.loads(brain_path.read_text(encoding="utf-8"))
    genome = np.array(data["genome"], dtype=np.uint16)

    print(
        f"Geladen: {brain_path.name} | mode={data['mode']}, shape={genome.shape}, "
        f"saved EndElo={data['checkpoints'][-1]['elo']}",
        flush=True,
    )

    # Check 1: Disassembly & Tick-by-Tick Trace auf Mittelspiel-Stellung
    print("\n=== Check 1: Disassembly & Tick-Trace (t = 1..6) ===", flush=True)
    _print_rom("Original-ROM (16 Wörter)", genome)

    probe_board = np.zeros((5, 5), dtype=np.int8)
    probe_board[1, 1] = np.int8(1)   # vorgerückter Bauer mit Siegzug (1,1)->(0,1)
    probe_board[2, 3] = np.int8(1)   # mittlerer Bauer mit Schlag (1,2) und ruhigem Zug (1,3)
    probe_board[4, 0] = np.int8(1)   # hinterer Bauer
    probe_board[1, 2] = np.int8(-1)  # schlagbarer Gegner auf (1,2)
    probe_board[0, 4] = np.int8(-1)  # Gegner auf (0,4)
    print("\n  Probe-Brett (X = +1 am Zug, O = -1):\n" + _format_board(probe_board), flush=True)

    tr = trace_board_evaluation(genome, "breakthrough5", probe_board, 1, 1, 6)
    print("\n  Tick | m:pc Instr               | empty(1,3) | own(2,3) | opp(1,2) | edge(5,5)", flush=True)
    print("  " + "-" * 79, flush=True)
    for snap in tr:
        og = snap["o_grid"]  # type: ignore[assignment]
        print(
            f"  {int(snap['tick']):4d} | {snap['mod_in']}:{snap['pc_in']} {str(snap['instr_0']):20s} | "
            f"    0x{int(og[1, 3]):04X} |   0x{int(og[2, 3]):04X} |   0x{int(og[1, 2]):04X} |    0x{int(og[5, 5]):04X}",
            flush=True,
        )

    final_o = tr[-1]["o_grid"]  # type: ignore[assignment]
    print("\n  Finales 5x5 Prioritäts-Gitter L0.o[:5, :5]:", flush=True)
    for r in range(5):
        print("    " + " ".join(f"{int(final_o[r, c]):5d}" for c in range(5)), flush=True)

    o_flat = final_o.ravel()
    print("\n  Zug-Scores für alle legalen Züge (tie_mode='first'-Reihenfolge):", flush=True)
    for mv in legal_moves("breakthrough5", probe_board, 1):
        rf, cf, rt, ct = mv
        sc = int(o_flat[rt * 6 + ct]) + (int(o_flat[rf * 6 + cf]) >> 2)
        tag = "CAPTURE" if probe_board[rt, ct] == -1 else "quiet  "
        print(f"    {mv} [{tag}]: score={sc:5d} (dst={int(o_flat[rt*6+ct])}, src>>2={int(o_flat[rf*6+cf])>>2})", flush=True)

    # Check 2: Exaktes Befehls-Pruning über alle 80 Referenz-Bot-Partien
    openings = build_opening_suite("breakthrough5")
    bots = get_reference_bots("breakthrough5")
    spec = get_game_spec("breakthrough5")
    ev = BatchedArenaEvaluator("breakthrough5", num_layers=1)

    states: list[tuple[np.ndarray, int]] = []
    seen_state_keys: set[tuple[bytes, int]] = set()
    rng_collect = np.random.default_rng(142 + 80)
    for b_name, bot in bots.items():
        for op in openings:
            for g_col in (1, -1):
                board, player = op[0].copy(), int(op[1])
                for ply in range(spec.max_plies):
                    if not legal_moves("breakthrough5", board, player):
                        break
                    if player == g_col:
                        key = (board.tobytes(), int(player))
                        if key not in seen_state_keys:
                            seen_state_keys.add(key)
                            states.append((board.copy(), int(player)))
                        mv = ev.select_single_move(genome, board, player, ticks_per_move=6)
                        assert mv is not None
                    else:
                        mv = bot.select_move("breakthrough5", board, player, rng_collect)
                    board, player, done, _ = apply_move(
                        "breakthrough5", board, player, mv, ply, spec.max_plies
                    )
                    if done:
                        break

    pruned, nnz = prune_arena_genome_exact(
        genome, "breakthrough5", states, num_layers=1, ticks_per_move=6
    )
    pruned_bot_res = evaluate_against_bots(
        pruned, "breakthrough5", bots, openings, evaluator=ev, ticks_per_move=6, seed=142 + 80
    )
    pruned_path = brains_dir / "arena_L1_hom_breakthrough5_pruned.json"
    pruned_path.write_text(
        json.dumps(
            {
                "source": brain_path.name,
                "remaining_non_nop": nnz,
                "total_slots": int(genome.size),
                "unique_states_checked": len(states),
                "bot_results": pruned_bot_res,
                "genome": pruned.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\n=== Check 2: Exaktes Pruning auf {len(states)} Zuständen ({nnz} / {genome.size} aktive Befehle) ===",
        flush=True,
    )
    _print_rom(f"Gepruntes ROM ({nnz}/16 -> {pruned_path.name})", pruned)
    print(
        "  Verifikation vs Bots: "
        + " | ".join(
            f"{b}:{int(pruned_bot_res[b]['wins'])}W-{int(pruned_bot_res[b]['losses'])}L"
            for b in bots
        ),
        flush=True,
    )

    # Check 3: Taktische Auswertung der 20 Partien gegen HeuristicBot
    print("\n=== Check 3: Taktische Auswertung vs. HeuristicBot (20 Partien) ===", flush=True)
    rng_replay = np.random.default_rng(142 + 80)
    # Konsumiere exakt die Zufallsspiele zuerst wie in evaluate_against_bots
    for op in openings:
        for g_col in (1, -1):
            b, p = op[0].copy(), int(op[1])
            for ply in range(spec.max_plies):
                if not legal_moves("breakthrough5", b, p):
                    break
                mv = ev.select_single_move(pruned, b, p, 6) if p == g_col else bots["random"].select_move("breakthrough5", b, p, rng_replay)
                assert mv is not None
                b, p, d, _ = apply_move("breakthrough5", b, p, mv, ply, spec.max_plies)
                if d:
                    break

    p1_wins = p2_wins = 0
    win_plies: list[int] = []
    loss_plies: list[int] = []
    pn_caps: list[int] = []
    heu_caps: list[int] = []
    showcase_win: dict[str, object] | None = None

    for op_i, op in enumerate(openings):
        for g_col in (1, -1):
            b, p = op[0].copy(), int(op[1])
            history = [b.copy()]
            done = False
            w = 0
            c_pn = 0
            c_heu = 0
            plies_played = 0
            for ply in range(spec.max_plies):
                if not legal_moves("breakthrough5", b, p):
                    done = True
                    w = -p
                    break
                if p == g_col:
                    mv = ev.select_single_move(pruned, b, p, 6)
                    assert mv is not None
                    if b[mv[2], mv[3]] == -p:
                        c_pn += 1
                else:
                    mv = bots["heuristic"].select_move("breakthrough5", b, p, rng_replay)
                    if b[mv[2], mv[3]] == -p:
                        c_heu += 1
                b, p, done, w = apply_move("breakthrough5", b, p, mv, ply, spec.max_plies)
                history.append(b.copy())
                plies_played = ply + 1
                if done:
                    break
            if not done:
                s = int(np.sum(b))
                w = 1 if s > 0 else (-1 if s < 0 else 0)
            pn_caps.append(c_pn)
            heu_caps.append(c_heu)
            if w == g_col:
                win_plies.append(plies_played)
                if g_col == 1:
                    p1_wins += 1
                else:
                    p2_wins += 1
                if showcase_win is None and op_i == 0 and g_col == 1:
                    showcase_win = {"plies": plies_played, "history": history}
            else:
                loss_plies.append(plies_played)

    print(
        f"  P1(Nord) Wins={p1_wins}/10 | P2(Süd) Wins={p2_wins}/10 | "
        f"Mean Plies Win={np.mean(win_plies):.1f} vs Loss={np.mean(loss_plies):.1f} | "
        f"Mean Captures ProveNet={np.mean(pn_caps):.2f} vs Heuristic={np.mean(heu_caps):.2f}",
        flush=True,
    )
    if showcase_win is not None:
        hist: list[np.ndarray] = showcase_win["history"]  # type: ignore[assignment]
        mid_idx = len(hist) // 2
        print(f"  Beispiel-Sieg auf Startstellung (Opening 0, P1, {showcase_win['plies']} Plies):", flush=True)
        for lbl, idx_b in (("Mitte", mid_idx), ("Ende", len(hist) - 1)):
            print(f"   [{lbl}, Ply {idx_b}]:\n" + _format_board(hist[idx_b]), flush=True)

    # Check 4: 3-Wege Tie-Break Ablation
    print("\n=== Check 4: 3-Wege Tie-Break Ablation (auf gepruntem Champion) ===", flush=True)
    base_pts, base_gms, bot_names, _ = calibrate_reference_bots(
        "breakthrough5", bots, openings, seed=1001
    )
    for t_mode in ("first", "random", "back_first"):
        seed_eval = 2026 if t_mode == "random" else 222
        b_res = evaluate_against_bots(
            pruned, "breakthrough5", bots, openings, evaluator=ev, ticks_per_move=6, seed=seed_eval, tie_mode=t_mode
        )
        elo_t = elo_on_calibrated_ruler(b_res, base_pts, base_gms, bot_names)
        print(
            f"  tie_mode={t_mode:10s}: Elo={elo_t:6.1f} | "
            f"vsRnd={b_res['random']['score_rate']:.2f} | "
            f"vsHeu={b_res['heuristic']['score_rate']:.2f} | "
            f"vsAB2={b_res['alphabeta_d2']['score_rate']:.2f} | "
            f"vsAB3={b_res['alphabeta_d3']['score_rate']:.2f}",
            flush=True,
        )

    # Check 5: De-Biased Co-Evolution Kontrolle (tie_mode="random")
    print("\n=== Check 5: De-Biased Co-Evolution (tie_mode='random', Pop=32, Gen=80) ===", flush=True)
    for m_name, is_het, s_val in (("L1_hom", False, 242), ("L1_het", True, 252)):
        print(f"\n--- breakthrough5 [{m_name}, tie_mode='random'] ---", flush=True)
        res_deb = co_evolve_game(
            game_name="breakthrough5",
            is_het=is_het,
            pop_size=32,
            generations=80,
            ticks_per_move=6,
            seed=s_val,
            bots=bots,
            base_pts=base_pts,
            base_gms=base_gms,
            bot_names=bot_names,
            openings=openings,
            num_layers=1,
            tie_mode="random",
        )
        champ_deb: np.ndarray = res_deb["champion"]  # type: ignore[assignment]
        ckpts_deb = res_deb["checkpoints"]
        out_deb = brains_dir / f"arena_randtie_{m_name}_breakthrough5.json"
        out_deb.write_text(
            json.dumps(
                {
                    "game": "breakthrough5",
                    "mode": m_name,
                    "tie_mode": "random",
                    "checkpoints": ckpts_deb,
                    "runtime_sec": res_deb["runtime_sec"],
                    "genome": champ_deb.tolist(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if m_name == "L1_hom":
            _print_rom("De-Biased L1_hom Champion (16 Wörter)", champ_deb)
            tr_deb = trace_board_evaluation(
                champ_deb, "breakthrough5", initial_board("breakthrough5"), 1, 1, 6
            )
            og_deb = tr_deb[-1]["o_grid"]  # type: ignore[assignment]
            print("\n  De-Biased L1_hom L0.o[:5, :5] auf Anfangsbrett:", flush=True)
            for r in range(5):
                print("    " + " ".join(f"{int(og_deb[r, c]):5d}" for c in range(5)), flush=True)

    print(f"\nGesamtlaufzeit Experiment 12: {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
