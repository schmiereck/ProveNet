"""Experiment 16: Hierarchische L2_hom Selbst-Kompilierung (Single-Top-ROM -> L0)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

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
)
from src.coevolution import (
    BatchedArenaEvaluator,
    calibrate_reference_bots,
    co_evolve_game,
    elo_on_calibrated_ruler,
    evaluate_against_bots,
)
from src.isa import disassemble_instruction
from src.stack import LayerStack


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
    game_name: str,
    num_layers: int,
    bots: dict[str, object],
    openings: list[tuple[np.ndarray, int]],
    ticks: int,
) -> list[tuple[np.ndarray, int]]:
    ev = BatchedArenaEvaluator(
        game_name,
        num_layers=num_layers,
        o_init_mode="zero",
        signed_score=True,
    )
    rng = np.random.default_rng(777)
    states: list[tuple[np.ndarray, int]] = []
    seen: set[bytes] = set()
    max_plies = get_game_spec(game_name).max_plies
    for op in openings:
        for bot in bots.values():
            for color in (1, -1):
                board, player = op[0].copy(), int(op[1])
                for ply in range(max_plies):
                    if not legal_moves(game_name, board, player):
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
                            eval_mode="afterstate",
                        )
                        assert mv is not None
                    else:
                        mv = bot.select_move(game_name, board, player, rng)  # type: ignore[attr-defined]
                    board, player, done, _ = apply_move(game_name, board, player, mv, ply)
                    if done:
                        break
    return states


def _prune_afterstate_exact(
    genome: np.ndarray,
    game_name: str,
    num_layers: int,
    states: list[tuple[np.ndarray, int]],
    ticks: int,
) -> tuple[np.ndarray, int]:
    pruned = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    if not states:
        return pruned, int(np.count_nonzero(pruned))
    spec = get_game_spec(game_name)
    ev = BatchedArenaEvaluator(
        game_name,
        num_layers=num_layers,
        num_mods=int(pruned.shape[-2]),
        mod_len=int(pruned.shape[-1]),
        o_init_mode="zero",
        signed_score=True,
    )
    state_moves: list[list[tuple[int, ...]]] = []
    after_grids: list[np.ndarray] = []
    slices: list[tuple[int, int]] = []
    for b, p in states:
        mvs = legal_moves(game_name, b, p)
        state_moves.append(mvs)
        if len(mvs) <= 1:
            slices.append((0, 0))
            continue
        st = len(after_grids)
        for mv in mvs:
            nxt, _, _, _ = apply_move(game_name, b, p, mv, 0)
            after_grids.append(encode_canonical_grid(game_name, nxt, p))
        slices.append((st, len(mvs)))
    after_batch = (
        np.stack(after_grids, axis=0)
        if after_grids
        else np.zeros((0, spec.topo.num_cells), dtype=np.uint16)
    )
    n_eval = after_batch.shape[0]

    def _moves_for(g_arr: np.ndarray) -> list[tuple[int, ...] | None]:
        if n_eval == 0:
            return [mvs[0] if mvs else None for mvs in state_moves]
        o_mat = ev._run_grids([g_arr] * n_eval, after_batch, ticks)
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
        old_w = int(pruned[idx])
        if old_w == 0:
            continue
        pruned[idx] = np.uint16(0)
        if _moves_for(pruned) != base_moves:
            pruned[idx] = np.uint16(old_w)
    return pruned, int(np.count_nonzero(pruned))


def _trace_l1_to_l0_compilation(genome: np.ndarray, ticks: int = 8) -> dict[str, object]:
    """Dokumentiert pro Takt, welche ortsabhängigen L0-Mikrobefehle L1 auf checkers6 kompiliert."""
    spec = get_game_spec("checkers6")
    # Brett mit eigenem Stein, eigener Dame, Gegner-Stein, leerem Feld & Rändern
    b = initial_board("checkers6")
    b[2, 2] = np.int8(2)   # eigene Dame im Zentrum
    b[1, 3] = np.int8(-2)  # Gegner-Dame
    i_down = encode_canonical_grid("checkers6", b, 1)

    stack = LayerStack(
        topology=spec.topo,
        num_layers=2,
        autonomous_top=True,
        num_mods=2,
        mod_len=8,
        init_mode="zero",
        shared_genome=genome,
    )

    sample_cells = {
        "Empty(3,1)": 3 * 4 + 0,
        "OwnMan(4,2)": 4 * 4 + 1,
        "OwnKing(2,2)": 2 * 4 + 1,
        "OppMan(0,0)": 0 * 4 + 0,
        "OppKing(1,3)": 1 * 4 + 1,
        "GoalEdge(7,0)": 7 * 4 + 0,
        "SideEdge(6,0)": 6 * 4 + 0,
    }
    playable_idx = [r * 4 + (c // 2) for r, c in CHECKERS_DARK_SQUARES]

    per_tick: list[dict[str, object]] = []
    print("\n[L1 -> L0 Laufzeit-Kompilierungs-Trace auf checkers6]", flush=True)
    for t in range(1, ticks + 1):
        assert stack.pc is not None and stack.mod is not None and stack.memory is not None
        l1_top_word = int(stack.memory[0, int(stack.mod[0]), int(stack.pc[0])])
        stack.step(i_down_bottom=i_down)
        # Befehle, die L1.o an L0 ausgibt (wirksam ab Takt t+1 bzw. Inhalt von L1.o nach Takt t)
        l1_out = stack.o[1] & np.uint16(0x0FFF)
        distinct_all = len({int(x) for x in l1_out})
        distinct_play = len({int(l1_out[i]) for i in playable_idx})
        samples = {
            k: disassemble_instruction(int(l1_out[idx]))
            for k, idx in sample_cells.items()
        }
        per_tick.append(
            {
                "tick": t,
                "l1_top": disassemble_instruction(l1_top_word),
                "distinct_all_cells": distinct_all,
                "distinct_playable_cells": distinct_play,
                "samples": samples,
            }
        )
        print(
            f"  t={t} (L1={disassemble_instruction(l1_top_word):18s}) | "
            f"distinct L0={distinct_play:2d}/{len(playable_idx)} play ({distinct_all}/32 all) | "
            + ", ".join(f"{k}:{v}" for k, v in samples.items()),
            flush=True,
        )
    return {"per_tick": per_tick}


def main() -> None:
    ticks = 8
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []

    configs = [
        ("checkers6", "L2_hom", 2, 28, 70, 160),
        ("breakthrough5", "L1_hom", 1, 24, 60, 161),
        ("breakthrough5", "L2_hom", 2, 24, 60, 162),
    ]

    for gname, mlabel, nlayers, pop, gens, seed in configs:
        openings = build_opening_suite(gname)
        bots = get_reference_bots(gname)
        base_pts, base_gms, bot_names, ref_elos = calibrate_reference_bots(
            gname, bots, openings, seed=1300 if gname == "checkers6" else 1400
        )
        print(
            f"\n=== Exp 16 [{gname} | {mlabel}] (num_layers={nlayers}, o_init=zero, signed, Ticks={ticks}) ===",
            flush=True,
        )
        print(
            "  Referenz-Leiter: "
            + ", ".join(f"{n}={float(ref_elos[i]):.1f}" for i, n in enumerate(bot_names)),
            flush=True,
        )
        res = co_evolve_game(
            game_name=gname,
            is_het=False,
            pop_size=pop,
            generations=gens,
            ticks_per_move=ticks,
            seed=seed,
            bots=bots,
            base_pts=base_pts,
            base_gms=base_gms,
            bot_names=bot_names,
            openings=openings,
            num_layers=nlayers,
            tie_mode="random",
            eval_mode="afterstate",
            o_init_mode="zero",
            signed_score=True,
        )
        champ = res["champion"]
        assert isinstance(champ, np.ndarray)
        ckpts = res["checkpoints"]
        assert isinstance(ckpts, list)
        final_elo = float(ckpts[-1]["elo"])

        states = _collect_states(champ, gname, nlayers, bots, openings, ticks)
        pruned, active_pruned = _prune_afterstate_exact(
            champ, gname, nlayers, states, ticks
        )
        pruned_res = evaluate_against_bots(
            pruned,
            gname,
            bots,
            openings,
            num_layers=nlayers,
            ticks_per_move=ticks,
            seed=960,
            tie_mode="random",
            eval_mode="afterstate",
            o_init_mode="zero",
            signed_score=True,
        )
        pruned_elo = elo_on_calibrated_ruler(pruned_res, base_pts, base_gms, bot_names)
        print(
            f"  Exakt-Pruned ({len(states)} Zustände): {int(np.count_nonzero(champ & 0x0FFF))} -> "
            f"{active_pruned} Befehle | Pruned-Elo={pruned_elo:.1f} | "
            + ", ".join(f"{b}={pruned_res[b]['score_rate']:.2f}" for b in bot_names),
            flush=True,
        )
        print("  Top-ROM Disassembly:", flush=True)
        for line in _format_genome_rom(pruned).splitlines():
            print(f"    {line}", flush=True)

        trace_info = (
            _trace_l1_to_l0_compilation(pruned, ticks)
            if (gname == "checkers6" and nlayers == 2)
            else None
        )

        fname = f"exp16_{gname}_{mlabel}_signed.json"
        brain_path = brains_dir / fname
        payload = {
            "experiment": 16,
            "game": gname,
            "mode": mlabel,
            "num_layers": nlayers,
            "eval_mode": "afterstate",
            "o_init_mode": "zero",
            "signed_score": True,
            "ticks": ticks,
            "checkpoints": ckpts,
            "pruned_elo": round(pruned_elo, 1),
            "pruned_bot_results": pruned_res,
            "pruned_active_words": active_pruned,
            "l1_to_l0_trace": trace_info,
            "runtime_sec": res["runtime_sec"],
            "genome": champ.tolist(),
            "pruned_genome": pruned.tolist(),
        }
        brain_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Gespeichert: {brain_path}", flush=True)

        summary.append(
            {
                "game": gname,
                "mode": mlabel,
                "elo": final_elo,
                "pruned_elo": round(pruned_elo, 1),
                "active_words": active_pruned,
                "bot_results": ckpts[-1]["bot_results"],
                "runtime_sec": res["runtime_sec"],
            }
        )

    print("\n=== Exp 16 Gesamtzusammenfassung ===", flush=True)
    for row in summary:
        br = row["bot_results"]
        assert isinstance(br, dict)
        s = ", ".join(f"{b}={br[b]['score_rate']:.2f}" for b in br)
        print(
            f"  {row['game']:13s} [{row['mode']:6s}]: Elo={row['elo']:6.1f} "
            f"(Pruned={row['pruned_elo']:6.1f}, {row['active_words']}W) | {s} | {row['runtime_sec']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
