"""Experiment 13: 6x6 Mini-Dame (checkers6) Co-Evolution, Afterstate-Vergleich & Sezierung."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.board_games import (
    CHECKERS_DARK_SQUARES,
    apply_move,
    build_opening_suite,
    encode_canonical_grid,
    get_game_spec,
    get_reference_bots,
    initial_board,
    legal_moves,
    playable_cell_indices,
    select_genome_move,
)
from src.coevolution import (
    BatchedArenaEvaluator,
    calibrate_reference_bots,
    co_evolve_game,
    elo_on_calibrated_ruler,
    evaluate_against_bots,
    render_board_game_ascii,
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


def _collect_eval_states(
    genome: np.ndarray,
    eval_mode: str,
    bots: dict[str, object],
    openings: list[tuple[np.ndarray, int]],
    ticks_per_move: int = 6,
) -> list[tuple[np.ndarray, int]]:
    """Sammelt repräsentative Brettzustände gegen alle Bots + Öffnungen für verlustfreies Pruning."""
    ev = BatchedArenaEvaluator("checkers6", num_layers=1)
    rng = np.random.default_rng(777)
    states: list[tuple[np.ndarray, int]] = []
    seen: set[bytes] = set()

    def _add_state(b: np.ndarray, p: int) -> None:
        key = bytes([1 if p == 1 else 2]) + b.tobytes()
        if key not in seen:
            seen.add(key)
            states.append((b.copy(), p))

    for op in openings:
        for bot in bots.values():
            for color in (1, -1):
                board, player = op[0].copy(), int(op[1])
                for ply in range(get_game_spec("checkers6").max_plies):
                    if not legal_moves("checkers6", board, player):
                        break
                    if player == color:
                        _add_state(board, player)
                        mv = ev.select_single_move(
                            genome,
                            board,
                            player,
                            ticks_per_move=ticks_per_move,
                            tie_mode="first",
                            eval_mode=eval_mode,
                        )
                        assert mv is not None
                    else:
                        mv = bot.select_move("checkers6", board, player, rng)  # type: ignore[attr-defined]
                    board, player, done, _ = apply_move("checkers6", board, player, mv, ply)
                    if done:
                        break
    return states


def _prune_genome_exact(
    genome: np.ndarray,
    eval_mode: str,
    states: list[tuple[np.ndarray, int]],
    ticks_per_move: int = 6,
) -> tuple[np.ndarray, int]:
    """Entfernt Befehle (Op.NOP=0), ohne einen Zug auf den gesammelten Zuständen zu ändern."""
    pruned = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    if not states:
        return pruned, int(np.count_nonzero(pruned))

    ev = BatchedArenaEvaluator(
        "checkers6",
        num_layers=1,
        num_mods=int(pruned.shape[-2]),
        mod_len=int(pruned.shape[-1]),
    )
    playable_idx = np.asarray(playable_cell_indices("checkers6"), dtype=np.intp)

    if eval_mode == "policy":
        grids = np.stack(
            [encode_canonical_grid("checkers6", b, p) for b, p in states], axis=0
        )
        n_states = len(states)

        def _moves_for(g_arr: np.ndarray) -> list[tuple[int, ...] | None]:
            o_mat = ev._run_grids([g_arr] * n_states, grids, ticks_per_move)
            return [
                select_genome_move("checkers6", b, p, o_mat[k], tie_mode="first")
                for k, (b, p) in enumerate(states)
            ]

    else:
        # Afterstate: pro Zustand mit >= 2 Zügen alle Nachfolgebretter einmal vorab kodieren
        state_moves: list[list[tuple[int, ...]]] = []
        after_grids: list[np.ndarray] = []
        slices: list[tuple[int, int]] = []
        for b, p in states:
            mvs = legal_moves("checkers6", b, p)
            state_moves.append(mvs)
            if len(mvs) <= 1:
                slices.append((0, 0))
                continue
            start = len(after_grids)
            for mv in mvs:
                nxt, _, _, _ = apply_move("checkers6", b, p, mv, 0)
                after_grids.append(encode_canonical_grid("checkers6", nxt, p))
            slices.append((start, len(mvs)))

        after_batch = (
            np.stack(after_grids, axis=0)
            if after_grids
            else np.zeros((0, 32), dtype=np.uint16)
        )
        n_eval = after_batch.shape[0]

        def _moves_for(g_arr: np.ndarray) -> list[tuple[int, ...] | None]:
            if n_eval == 0:
                return [mvs[0] if mvs else None for mvs in state_moves]
            o_mat = ev._run_grids([g_arr] * n_eval, after_batch, ticks_per_move)
            scores = o_mat[:, playable_idx].astype(np.int64).sum(axis=1)
            out: list[tuple[int, ...] | None] = []
            for mvs, (st, cnt) in zip(state_moves, slices):
                if not mvs:
                    out.append(None)
                elif len(mvs) == 1:
                    out.append(mvs[0])
                else:
                    best_i = int(np.argmax(scores[st : st + cnt]))
                    out.append(mvs[best_i])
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


def _afterstate_score(
    ev: BatchedArenaEvaluator,
    genome: np.ndarray,
    board: np.ndarray,
    player: int,
    ticks: int = 6,
) -> tuple[int, np.ndarray]:
    grid = encode_canonical_grid("checkers6", board, player)[None, :]
    o_out = ev._run_grids([genome], grid, ticks)[0]
    playable = np.asarray(playable_cell_indices("checkers6"), dtype=np.intp)
    return int(o_out[playable].astype(np.int64).sum()), o_out


def _run_probe_suite(
    name: str,
    genome: np.ndarray,
    eval_mode: str,
    ticks_per_move: int = 6,
) -> dict[str, object]:
    """Testet positionale & taktische Sonden (Blunder, Dame vs. Stein, Zentrum vs. Rand)."""
    ev = BatchedArenaEvaluator("checkers6", num_layers=1)

    # Probe A: Sicheres Feld (3,3) vs. Schlag-Falle (3,1) [Gegner bei (2,0) schlägt (2,0)->(4,2)]
    b_a = np.zeros((6, 6), dtype=np.int8)
    b_a[4, 2] = np.int8(1)
    b_a[2, 0] = np.int8(-1)
    b_a[0, 4] = np.int8(-1)
    mv_safe = ((4, 2), (3, 3))
    mv_blunder = ((4, 2), (3, 1))
    b_safe, _, _, _ = apply_move("checkers6", b_a, 1, mv_safe, 0)
    b_blunder, _, _, _ = apply_move("checkers6", b_a, 1, mv_blunder, 0)

    if eval_mode == "afterstate":
        s_safe, _ = _afterstate_score(ev, genome, b_safe, 1, ticks_per_move)
        s_blund, _ = _afterstate_score(ev, genome, b_blunder, 1, ticks_per_move)
    else:
        _, o_a = _afterstate_score(ev, genome, b_a, 1, ticks_per_move)
        idx_safe = 3 * 4 + (3 // 2)
        idx_blund = 3 * 4 + (1 // 2)
        s_safe = int(o_a[idx_safe])
        s_blund = int(o_a[idx_blund])

    # Probe B: Dame (+2) vs. Stein (+1) & Gegner-Dame (-2) vs. Gegner-Stein (-1) auf (2, 2)
    def _board_single(p_own: int, r: int = 2, c: int = 2, p_opp: int = -1) -> np.ndarray:
        bb = np.zeros((6, 6), dtype=np.int8)
        bb[r, c] = np.int8(p_own)
        bb[0, 4] = np.int8(p_opp)
        return bb

    v_own_man, _ = _afterstate_score(ev, genome, _board_single(1), 1, ticks_per_move)
    v_own_king, _ = _afterstate_score(ev, genome, _board_single(2), 1, ticks_per_move)
    v_opp_man, _ = _afterstate_score(ev, genome, _board_single(1, p_opp=-1), 1, ticks_per_move)
    v_opp_king, _ = _afterstate_score(ev, genome, _board_single(1, p_opp=-2), 1, ticks_per_move)

    # Probe C: Zentrum (2,2) vs. Seitenrand (2,0) vs. Grundlinie (5,1) vs. Umwandlungsreihe (0,2 als +1/+2)
    v_center, _ = _afterstate_score(ev, genome, _board_single(1, 2, 2), 1, ticks_per_move)
    v_edge, _ = _afterstate_score(ev, genome, _board_single(1, 2, 0), 1, ticks_per_move)
    v_back, _ = _afterstate_score(ev, genome, _board_single(1, 5, 1), 1, ticks_per_move)

    # Eröffnungs-Züge & o-Bewertungen auf Standard-Startbrett
    b0 = initial_board("checkers6")
    _, o_b0 = _afterstate_score(ev, genome, b0, 1, ticks_per_move)
    chosen_open = ev.select_single_move(
        genome, b0, 1, ticks_per_move=ticks_per_move, tie_mode="first", eval_mode=eval_mode
    )

    print(f"\n[Probe-Suite: {name} ({eval_mode})]", flush=True)
    print(
        f"  Probe A (Blunder): Safe(3,3)={s_safe} vs Blunder(3,1)={s_blund} -> "
        f"{'AVOIDS BLUNDER' if s_safe > s_blund else ('TIE' if s_safe == s_blund else 'BLUNDERS!')}",
        flush=True,
    )
    print(
        f"  Probe B (Material/Dame): V(+1 Man)={v_own_man}, V(+2 King)={v_own_king} | "
        f"V(-1 Opp)={v_opp_man}, V(-2 OppKing)={v_opp_king}",
        flush=True,
    )
    print(
        f"  Probe C (Position): V(Center 2,2)={v_center}, V(Edge 2,0)={v_edge}, "
        f"V(BackRank 5,1)={v_back} | Startzug(det)={chosen_open}",
        flush=True,
    )
    dark_o = {
        (r, c): int(o_b0[r * 4 + (c // 2)])
        for r, c in CHECKERS_DARK_SQUARES
    }
    print(f"  L0.o Startbrett (Reihe 0..5 dunkle Felder): {list(dark_o.values())}", flush=True)

    return {
        "probe_a_safe": s_safe,
        "probe_a_blunder": s_blund,
        "probe_a_avoids_blunder": bool(s_safe > s_blund),
        "probe_b_own_man": v_own_man,
        "probe_b_own_king": v_own_king,
        "probe_b_opp_man": v_opp_man,
        "probe_b_opp_king": v_opp_king,
        "probe_c_center": v_center,
        "probe_c_edge": v_edge,
        "probe_c_back_rank": v_back,
        "opening_move_det": chosen_open,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 13: 6x6 Mini-Dame Co-Evolution, Afterstate-Vergleich & Sezierung."
    )
    parser.add_argument("--pop", type=int, default=36)
    parser.add_argument("--gens", type=int, default=100)
    parser.add_argument("--ticks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    openings = build_opening_suite("checkers6")
    bots = get_reference_bots("checkers6")

    t_cal = time.perf_counter()
    base_pts, base_gms, bot_names, ref_elos = calibrate_reference_bots(
        "checkers6", bots, openings, seed=1300
    )
    cal_sec = time.perf_counter() - t_cal
    ref_elo_map = {n: round(float(ref_elos[i]), 1) for i, n in enumerate(bot_names)}
    print(
        f"=== checkers6 Referenz-Leiter ({2 * len(openings)} Spiele/Paar, {cal_sec:.2f}s) ===",
        flush=True,
    )
    print(
        "  " + ", ".join(f"{n}={ref_elo_map[n]:.1f}" for n in bot_names),
        flush=True,
    )

    variants = [
        ("L1_hom", False, "policy"),
        ("L1_het", True, "policy"),
        ("L1_hom_val", False, "afterstate"),
    ]
    results_summary: list[dict[str, object]] = []
    champions: dict[str, tuple[np.ndarray, str, float]] = {}

    for idx, (label, is_het, eval_mode) in enumerate(variants):
        run_seed = args.seed + 10 * idx
        print(
            f"\n--- Co-Evolution: checkers6 [{label}] | is_het={is_het}, "
            f"eval_mode={eval_mode}, tie_mode=random, Pop={args.pop}, Gen={args.gens} ---",
            flush=True,
        )
        res = co_evolve_game(
            game_name="checkers6",
            is_het=is_het,
            pop_size=args.pop,
            generations=args.gens,
            ticks_per_move=args.ticks,
            seed=run_seed,
            bots=bots,
            base_pts=base_pts,
            base_gms=base_gms,
            bot_names=bot_names,
            openings=openings,
            num_layers=1,
            tie_mode="random",
            eval_mode=eval_mode,
        )
        champ = res["champion"]
        assert isinstance(champ, np.ndarray)
        ckpts = res["checkpoints"]
        assert isinstance(ckpts, list)
        final_ckpt = ckpts[-1]
        final_elo = float(final_ckpt["elo"])

        brain_path = brains_dir / f"checkers6_{label}.json"
        payload = {
            "game": "checkers6",
            "mode": label,
            "is_het": is_het,
            "eval_mode": eval_mode,
            "tie_mode": "random",
            "pop_size": args.pop,
            "generations": args.gens,
            "ticks_per_move": args.ticks,
            "seed": run_seed,
            "ref_elos": ref_elo_map,
            "checkpoints": ckpts,
            "runtime_sec": res["runtime_sec"],
            "genome": champ.tolist(),
        }
        brain_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Gespeichert: {brain_path}", flush=True)

        results_summary.append(
            {
                "label": label,
                "eval_mode": eval_mode,
                "elo": final_elo,
                "bot_results": final_ckpt["bot_results"],
                "runtime_sec": res["runtime_sec"],
            }
        )
        champions[label] = (champ, eval_mode, final_elo)

    # --- Sezierung & Pruning der kompakten Champions (L1_hom, L1_hom_val + Gesamtsieger) ---
    print("\n================ Sezierung & Exaktes Pruning ================", flush=True)
    best_label = max(champions.keys(), key=lambda k: champions[k][2])
    dissect_targets = ["L1_hom", "L1_hom_val"]
    if best_label not in dissect_targets:
        dissect_targets.append(best_label)

    for label in dissect_targets:
        champ, eval_mode, orig_elo = champions[label]
        active_orig = int(np.count_nonzero(champ & np.uint16(0x0FFF)))
        print(f"\n>>> Dissect [{label}] (orig Elo={orig_elo:.1f}, active={active_orig} words)", flush=True)
        if champ.ndim == 2:
            states = _collect_eval_states(champ, eval_mode, bots, openings, args.ticks)
            pruned, active_pruned = _prune_genome_exact(champ, eval_mode, states, args.ticks)
            pruned_res = evaluate_against_bots(
                pruned,
                "checkers6",
                bots,
                openings,
                ticks_per_move=args.ticks,
                seed=900,
                tie_mode="random",
                eval_mode=eval_mode,
            )
            pruned_elo = elo_on_calibrated_ruler(pruned_res, base_pts, base_gms, bot_names)
            scores_str = ", ".join(
                f"{b}={pruned_res[b]['score_rate']:.2f}" for b in bot_names
            )
            print(
                f"  Exakt-Pruned ({len(states)} Zustände): {active_orig} -> {active_pruned} "
                f"Befehle | Pruned-Elo={pruned_elo:.1f} | {scores_str}",
                flush=True,
            )
            print("  Minimal-ROM Disassembly:", flush=True)
            for line in _format_genome_rom(pruned).splitlines():
                print(f"    {line}", flush=True)
        else:
            print(
                f"  Heterogenes Genom ({champ.shape}): {active_orig}/{champ.size} aktive Befehle.",
                flush=True,
            )

        _run_probe_suite(label, champ, eval_mode, ticks_per_move=args.ticks)

    best_champ, best_mode, best_elo = champions[best_label]
    print(f"\n================ Showcase-Partie: {best_label} (Elo {best_elo:.1f}) ================", flush=True)
    print(
        render_board_game_ascii(
            best_champ,
            bots["heuristic"],
            "heuristic",
            "checkers6",
            openings[0],
            genome_color=1,
            ticks_per_move=args.ticks,
            seed=99,
            tie_mode="random",
            eval_mode=best_mode,
        ),
        flush=True,
    )
    print(
        render_board_game_ascii(
            best_champ,
            bots["alphabeta_d2"],
            "alphabeta_d2",
            "checkers6",
            openings[0],
            genome_color=1,
            ticks_per_move=args.ticks,
            seed=100,
            tie_mode="random",
            eval_mode=best_mode,
        ),
        flush=True,
    )

    print("\n================ Gesamtzusammenfassung checkers6 ================", flush=True)
    for row in results_summary:
        br = row["bot_results"]
        assert isinstance(br, dict)
        s = ", ".join(f"{b}={br[b]['score_rate']:.2f}" for b in bot_names)
        print(
            f"  {row['label']:10s} ({row['eval_mode']:10s}): Elo={row['elo']:6.1f} | {s} | {row['runtime_sec']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
