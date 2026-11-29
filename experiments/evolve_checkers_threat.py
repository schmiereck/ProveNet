"""Experiment 14: De-Biased o_init='zero' + Signed Afterstate & Symmetrische Drohungs-Sonden auf checkers6."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.board_games import (
    apply_move,
    build_opening_suite,
    encode_canonical_grid,
    get_game_spec,
    get_reference_bots,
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


def _collect_states(
    genome: np.ndarray,
    eval_mode: str,
    signed_score: bool,
    bots: dict[str, object],
    openings: list[tuple[np.ndarray, int]],
    ticks_per_move: int = 8,
) -> list[tuple[np.ndarray, int]]:
    ev = BatchedArenaEvaluator(
        "checkers6",
        num_layers=1,
        o_init_mode="zero",
        signed_score=signed_score,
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


def _prune_exact(
    genome: np.ndarray,
    eval_mode: str,
    signed_score: bool,
    states: list[tuple[np.ndarray, int]],
    ticks_per_move: int = 8,
) -> tuple[np.ndarray, int]:
    pruned = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    if not states:
        return pruned, int(np.count_nonzero(pruned))

    ev = BatchedArenaEvaluator(
        "checkers6",
        num_layers=1,
        num_mods=int(pruned.shape[-2]),
        mod_len=int(pruned.shape[-1]),
        o_init_mode="zero",
        signed_score=signed_score,
    )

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
            scores = ev._board_scores(o_mat)
            out: list[tuple[int, ...] | None] = []
            for mvs, (st, cnt) in zip(state_moves, slices):
                if not mvs:
                    out.append(None)
                elif len(mvs) == 1:
                    out.append(mvs[0])
                else:
                    out.append(mvs[int(np.argmax(scores[st : st + cnt]))])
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


def _eval_board_value(
    ev: BatchedArenaEvaluator, genome: np.ndarray, board: np.ndarray, ticks: int
) -> int:
    grid = encode_canonical_grid("checkers6", board, 1)[None, :]
    o_mat = ev._run_grids([genome], grid, ticks)
    return int(ev._board_scores(o_mat)[0])


def _run_symmetric_probes(
    label: str, genome: np.ndarray, eval_mode: str, signed_score: bool, ticks: int
) -> dict[str, object]:
    ev = BatchedArenaEvaluator(
        "checkers6", num_layers=1, o_init_mode="zero", signed_score=signed_score
    )
    playable = playable_cell_indices("checkers6")

    def _probe_a(enemy_pos: tuple[int, int], dummy_pos: tuple[int, int], safe_sq: tuple[int, int], blund_sq: tuple[int, int]) -> tuple[int, int, str]:
        b = np.zeros((6, 6), dtype=np.int8)
        b[4, 2] = np.int8(1)
        b[enemy_pos] = np.int8(-1)
        b[dummy_pos] = np.int8(-1)
        mv_safe = ((4, 2), safe_sq)
        mv_blund = ((4, 2), blund_sq)
        if eval_mode == "afterstate":
            bs, _, _, _ = apply_move("checkers6", b, 1, mv_safe, 0)
            bb, _, _, _ = apply_move("checkers6", b, 1, mv_blund, 0)
            s_safe = _eval_board_value(ev, genome, bs, ticks)
            s_blund = _eval_board_value(ev, genome, bb, ticks)
        else:
            o_vec = ev._run_grids([genome], encode_canonical_grid("checkers6", b, 1)[None, :], ticks)[0]
            s_safe = int(o_vec[safe_sq[0] * 4 + (safe_sq[1] // 2)])
            s_blund = int(o_vec[blund_sq[0] * 4 + (blund_sq[1] // 2)])
        verdict = "PASS" if s_safe > s_blund else ("TIE" if s_safe == s_blund else "BLUNDER")
        return s_safe, s_blund, verdict

    sl_safe, sl_blund, v_left = _probe_a((2, 0), (0, 4), (3, 3), (3, 1))
    sr_safe, sr_blund, v_right = _probe_a((2, 4), (0, 0), (3, 1), (3, 3))

    # Probe B: Signed Material-Hierarchie (+2 OwnKing > +1 OwnMan > 0 Empty > -1 OppMan > -2 OppKing)
    def _single_val(piece: int) -> int:
        bb = np.zeros((6, 6), dtype=np.int8)
        if piece != 0:
            bb[2, 2] = np.int8(piece)
        return _eval_board_value(ev, genome, bb, ticks)

    v_own_k = _single_val(2)
    v_own_m = _single_val(1)
    v_empty = _single_val(0)
    v_opp_m = _single_val(-1)
    v_opp_k = _single_val(-2)

    print(f"\n[Symmetrische Probe-Suite: {label} ({eval_mode}, signed={signed_score})]", flush=True)
    print(f"  Probe A-Left  (Gegner 2,0): Safe(3,3)={sl_safe} vs Blunder(3,1)={sl_blund} -> {v_left}", flush=True)
    print(f"  Probe A-Right (Gegner 2,4): Safe(3,1)={sr_safe} vs Blunder(3,3)={sr_blund} -> {v_right}", flush=True)
    print(f"  Beide A-Sonden bestanden: {v_left == 'PASS' and v_right == 'PASS'}", flush=True)
    print(
        f"  Probe B (Material-Werte @ (2,2)): OwnKing(+2)={v_own_k}, OwnMan(+1)={v_own_m}, "
        f"Empty(0)={v_empty}, OppMan(-1)={v_opp_m}, OppKing(-2)={v_opp_k}",
        flush=True,
    )
    return {
        "a_left": (sl_safe, sl_blund, v_left),
        "a_right": (sr_safe, sr_blund, v_right),
        "passes_both_a": bool(v_left == "PASS" and v_right == "PASS"),
        "material": {
            "own_king": v_own_k,
            "own_man": v_own_m,
            "empty": v_empty,
            "opp_man": v_opp_m,
            "opp_king": v_opp_k,
        },
        "n_playable": len(playable),
    }


def main() -> None:
    pop_size, generations, ticks = 36, 100, 8
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    openings = build_opening_suite("checkers6")
    bots = get_reference_bots("checkers6")

    base_pts, base_gms, bot_names, ref_elos = calibrate_reference_bots(
        "checkers6", bots, openings, seed=1300
    )
    ref_map = {n: round(float(ref_elos[i]), 1) for i, n in enumerate(bot_names)}
    print("=== Exp 14: checkers6 Referenz-Leiter (o_init='zero') ===", flush=True)
    print("  " + ", ".join(f"{n}={ref_map[n]:.1f}" for n in bot_names), flush=True)

    runs = [
        ("L1_hom_zero_policy", "policy", False, 101),
        ("L1_hom_zero_signed", "afterstate", True, 111),
    ]
    summary: list[dict[str, object]] = []

    for label, eval_mode, signed_score, seed in runs:
        print(
            f"\n--- Co-Evolution [{label}] | o_init=zero, eval={eval_mode}, "
            f"signed={signed_score}, tie=random, Pop={pop_size}, Gen={generations}, Ticks={ticks} ---",
            flush=True,
        )
        res = co_evolve_game(
            game_name="checkers6",
            is_het=False,
            pop_size=pop_size,
            generations=generations,
            ticks_per_move=ticks,
            seed=seed,
            bots=bots,
            base_pts=base_pts,
            base_gms=base_gms,
            bot_names=bot_names,
            openings=openings,
            num_layers=1,
            tie_mode="random",
            eval_mode=eval_mode,
            o_init_mode="zero",
            signed_score=signed_score,
        )
        champ = res["champion"]
        assert isinstance(champ, np.ndarray)
        ckpts = res["checkpoints"]
        assert isinstance(ckpts, list)
        final_elo = float(ckpts[-1]["elo"])

        states = _collect_states(champ, eval_mode, signed_score, bots, openings, ticks)
        pruned, active_pruned = _prune_exact(champ, eval_mode, signed_score, states, ticks)
        pruned_res = evaluate_against_bots(
            pruned,
            "checkers6",
            bots,
            openings,
            ticks_per_move=ticks,
            seed=950,
            tie_mode="random",
            eval_mode=eval_mode,
            o_init_mode="zero",
            signed_score=signed_score,
        )
        pruned_elo = elo_on_calibrated_ruler(pruned_res, base_pts, base_gms, bot_names)
        print(
            f"  Pruned ({len(states)} Zustände): {int(np.count_nonzero(champ & 0x0FFF))} -> "
            f"{active_pruned} Befehle | Pruned-Elo={pruned_elo:.1f} | "
            + ", ".join(f"{b}={pruned_res[b]['score_rate']:.2f}" for b in bot_names),
            flush=True,
        )
        print("  Minimal-ROM Disassembly:", flush=True)
        for line in _format_genome_rom(pruned).splitlines():
            print(f"    {line}", flush=True)

        probes = _run_symmetric_probes(label, pruned, eval_mode, signed_score, ticks)

        brain_path = brains_dir / f"exp14_checkers6_{label}.json"
        payload = {
            "experiment": 14,
            "label": label,
            "eval_mode": eval_mode,
            "o_init_mode": "zero",
            "signed_score": signed_score,
            "tie_mode": "random",
            "ticks": ticks,
            "checkpoints": ckpts,
            "pruned_elo": round(pruned_elo, 1),
            "pruned_bot_results": pruned_res,
            "pruned_active_words": active_pruned,
            "probes": probes,
            "runtime_sec": res["runtime_sec"],
            "genome": champ.tolist(),
            "pruned_genome": pruned.tolist(),
        }
        brain_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Gespeichert: {brain_path}", flush=True)

        summary.append(
            {
                "label": label,
                "elo": final_elo,
                "pruned_elo": round(pruned_elo, 1),
                "active_words": active_pruned,
                "bot_results": ckpts[-1]["bot_results"],
                "passes_both_a": probes["passes_both_a"],
                "runtime_sec": res["runtime_sec"],
            }
        )
        print(
            render_board_game_ascii(
                pruned,
                bots["heuristic"],
                "heuristic",
                "checkers6",
                openings[0],
                genome_color=1,
                ticks_per_move=ticks,
                seed=99,
                tie_mode="random",
                eval_mode=eval_mode,
                o_init_mode="zero",
                signed_score=signed_score,
            ),
            flush=True,
        )

    print("\n=== Exp 14 Zusammenfassung ===", flush=True)
    for row in summary:
        br = row["bot_results"]
        assert isinstance(br, dict)
        s = ", ".join(f"{b}={br[b]['score_rate']:.2f}" for b in bot_names)
        print(
            f"  {row['label']:20s}: Elo={row['elo']:6.1f} (Pruned={row['pruned_elo']:6.1f}, "
            f"{row['active_words']}W) | BothA={row['passes_both_a']} | {s} | {row['runtime_sec']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
