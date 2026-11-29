"""Experiment 11: Kompetitive Co-Evolution-Arena (Tic-Tac-Toe, 5x5 Breakthrough, 5x5 Capture-Go)."""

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

from src.board_games import ARENA_GAMES, build_opening_suite, get_reference_bots
from src.coevolution import (
    calibrate_reference_bots,
    co_evolve_game,
    render_board_game_ascii,
)


def _parse_mode(mode_name: str) -> tuple[int, bool]:
    mapping = {
        "L1_hom": (1, False),
        "L1_het": (1, True),
        "L2_hom": (2, False),
        "L2_het": (2, True),
    }
    if mode_name not in mapping:
        raise ValueError(f"Unknown mode {mode_name!r}; expected {tuple(mapping)}")
    return mapping[mode_name]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 11: Kompetitive Self-Play Co-Evolution-Arena mit Elo-Kalibrierung."
    )
    parser.add_argument("--games", type=str, default=",".join(ARENA_GAMES))
    parser.add_argument("--modes", type=str, default="L1_hom,L1_het")
    parser.add_argument("--pop", type=int, default=32)
    parser.add_argument("--gens", type=int, default=80)
    parser.add_argument("--ticks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for g in games:
        if g not in ARENA_GAMES:
            raise ValueError(f"Unknown game {g!r}; expected {ARENA_GAMES}")

    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    t_all = time.perf_counter()

    for game_idx, game_name in enumerate(games):
        print(f"\n==================== Spiel: {game_name} ====================", flush=True)
        openings = build_opening_suite(game_name)
        bots = get_reference_bots(game_name)

        t_cal = time.perf_counter()
        base_pts, base_gms, bot_names, ref_elos = calibrate_reference_bots(
            game_name, bots, openings, seed=1000 + game_idx
        )
        ref_elo_map = {n: round(float(ref_elos[i]), 1) for i, n in enumerate(bot_names)}
        print(
            f"Referenz-Bot-Elo-Leiter ({2 * len(openings)} Spiele/Paar, {time.perf_counter() - t_cal:.2f}s): "
            + ", ".join(f"{n}={ref_elo_map[n]:.1f}" for n in bot_names),
            flush=True,
        )

        showcase_data: tuple[str, np.ndarray, int] | None = None

        for mode_idx, mode_name in enumerate(modes):
            num_layers, is_het = _parse_mode(mode_name)
            run_seed = args.seed + 100 * game_idx + 10 * mode_idx
            print(
                f"\n--- Co-Evolution: {game_name} [{mode_name}] | Pop={args.pop}, "
                f"Gen={args.gens}, Ticks={args.ticks} ---",
                flush=True,
            )
            res = co_evolve_game(
                game_name=game_name,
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
                num_layers=num_layers,
            )

            champ: np.ndarray = res["champion"]  # type: ignore[assignment]
            ckpts: list[dict[str, object]] = res["checkpoints"]  # type: ignore[assignment]
            first_elo = float(ckpts[0]["elo"])
            final_ckpt = ckpts[-1]
            final_elo = float(final_ckpt["elo"])
            bot_res: dict[str, dict[str, float]] = final_ckpt["bot_results"]  # type: ignore[assignment]

            wdl_str = " | ".join(
                f"{b}: {int(bot_res[b]['wins'])}W-{int(bot_res[b]['draws'])}D-{int(bot_res[b]['losses'])}L ({bot_res[b]['score_rate']:.2f})"
                for b in bot_names
            )
            print(
                f"  => Final {game_name} [{mode_name}]: Elo {first_elo:.1f} -> {final_elo:.1f} "
                f"({float(res['runtime_sec']):.2f}s)\n     {wdl_str}",
                flush=True,
            )

            out_path = brains_dir / f"arena_{mode_name}_{game_name}.json"
            out_path.write_text(
                json.dumps(
                    {
                        "game": game_name,
                        "mode": mode_name,
                        "num_layers": num_layers,
                        "is_het": is_het,
                        "shape": list(champ.shape),
                        "pop_size": args.pop,
                        "generations": args.gens,
                        "ticks_per_move": args.ticks,
                        "seed": run_seed,
                        "reference_elos": ref_elo_map,
                        "checkpoints": ckpts,
                        "runtime_sec": res["runtime_sec"],
                        "genome": champ.tolist(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            if mode_name == "L1_het" or showcase_data is None:
                showcase_data = (mode_name, champ.copy(), num_layers)

            top_bot = bot_names[-1]
            summary_rows.append(
                {
                    "game": game_name,
                    "mode": mode_name,
                    "elo1": first_elo,
                    "elo_end": final_elo,
                    "vs_rand": bot_res["random"]["score_rate"],
                    "vs_heur": bot_res["heuristic"]["score_rate"],
                    "vs_ab2": bot_res["alphabeta_d2"]["score_rate"],
                    "vs_top": bot_res[top_bot]["score_rate"],
                    "top_name": top_bot,
                    "ref_str": "/".join(f"{int(round(ref_elo_map[n]))}" for n in bot_names),
                    "time": float(res["runtime_sec"]),
                }
            )

        if showcase_data is not None:
            sc_mode, sc_champ, sc_layers = showcase_data
            print(f"\n  [{sc_mode} Showcase]", flush=True)
            print(
                "  "
                + render_board_game_ascii(
                    sc_champ,
                    bots["heuristic"],
                    "heuristic",
                    game_name,
                    openings[0],
                    genome_color=1,
                    num_layers=sc_layers,
                    ticks_per_move=args.ticks,
                ).replace("\n", "\n  "),
                flush=True,
            )

    print("\n=== Zusammenfassung Co-Evolution-Arena ===", flush=True)
    header = (
        f"{'Game':13s} | {'Mode':6s} | {'Gen1 -> End Elo':17s} | "
        f"{'vsRnd':5s} | {'vsHeu':5s} | {'vsAB2':5s} | {'vsTop':5s} | "
        f"{'RefElos(R/H/A2/Top)':20s} | {'Time':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in summary_rows:
        elo_span = f"{float(r['elo1']):6.1f} -> {float(r['elo_end']):6.1f}"
        print(
            f"{str(r['game']):13s} | {str(r['mode']):6s} | {elo_span:17s} | "
            f"{float(r['vs_rand']):5.2f} | {float(r['vs_heur']):5.2f} | "
            f"{float(r['vs_ab2']):5.2f} | {float(r['vs_top']):5.2f} | "
            f"{str(r['ref_str']):20s} | {float(r['time']):5.1f}s",
            flush=True,
        )
    print(f"\nGesamtlaufzeit: {time.perf_counter() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
