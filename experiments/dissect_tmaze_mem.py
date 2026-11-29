"""Experiment 10: Mechanistische Sezierung des 16-Befehl-Arbeitsgedächtnisses (world_L1_hom_tmaze_mem.json)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.dissect import (
    build_custom_tmaze_batch,
    prune_world_genome_exact,
    rollout_world_trace,
    run_tmaze_memory_transplant,
)
from src.isa import disassemble_instruction
from src.ladder_tasks import DEFAULT_BASE_TOPO
from src.mini_world import render_episode_ascii


def _outcome_label(tr: list[dict[str, object]], goal_rc: tuple[int, int]) -> tuple[str, bool]:
    last = tr[-1]
    pos = tuple(last["pos_after"])  # type: ignore[arg-type]
    if pos == (1, 1):
        name = "Left (1,1)"
    elif pos == (1, 7):
        name = "Right (1,7)"
    else:
        name = f"Timeout@{pos}"
    return name, pos == goal_rc


def _print_rom(title: str, genome: np.ndarray) -> None:
    print(f"\n  {title}:", flush=True)
    for m in range(genome.shape[0]):
        line = " | ".join(
            f"{p}:{disassemble_instruction(int(genome[m, p]))}"
            for p in range(genome.shape[1])
        )
        print(f"    Mod {m}: {line}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    brain_path = (
        _PROJECT_ROOT / "experiments" / "brains" / "world_L1_hom_tmaze_mem.json"
    )
    data = json.loads(brain_path.read_text(encoding="utf-8"))
    genome = np.array(data["genome"], dtype=np.uint16)

    print(
        f"Geladen: {brain_path.name} | mode={data['mode']}, shape={genome.shape}, "
        f"Test200={data['test200_success']:.3f}",
        flush=True,
    )

    # Check 1: Kanonische 6 Episoden (start_r in {5, 6, 7} x cue in {1, 255})
    batch6 = build_custom_tmaze_batch((5, 6, 7), max_steps=18)
    print("\n=== Check 1: Kanonische 6 Episoden (start_r in {5, 6, 7}) ===", flush=True)
    solved_rows: dict[int, bool] = {}
    for ep_i in range(batch6.batch_size):
        sr = int(batch6.start_pos[ep_i, 0])
        cue = int(batch6.cue_values[ep_i])
        goal_rc = (int(batch6.goals[ep_i, 0, 0]), int(batch6.goals[ep_i, 0, 1]))
        tr = rollout_world_trace(genome, batch6, ep_i, num_layers=1, ticks_per_step=3)
        outcome, ok = _outcome_label(tr, goal_rc)
        actions = [int(e["action"]) for e in tr]
        print(
            f"  Ep {ep_i}: start_r={sr} (len={sr-1}), cue={cue:3d} -> {outcome:14s} | "
            f"ok={str(ok):5s} | steps={len(tr):2d} | actions={actions}",
            flush=True,
        )
        prev = solved_rows.get(sr, True)
        solved_rows[sr] = prev and ok

    for ep_i in range(batch6.batch_size):
        print(
            "\n"
            + render_episode_ascii(
                genome, batch6, ep_idx=ep_i, num_layers=1, ticks_per_step=3
            ),
            flush=True,
        )

    # Check 2: Out-of-Distribution Korridor-Längen (start_r = 3..12 -> stem_len = 2..11)
    start_range = tuple(range(3, 13))
    batch_ood = build_custom_tmaze_batch(start_range, max_steps=30)
    print(
        "\n=== Check 2: OOD Korridor-Längen (start_r = 3..12, stem_len = 2..11) ===",
        flush=True,
    )
    print("  start_r | stem_len | cue=1 (Left)       | cue=255 (Right)    | Both?", flush=True)
    print("  " + "-" * 70, flush=True)
    for idx_sr, sr in enumerate(start_range):
        tr_l = rollout_world_trace(genome, batch_ood, 2 * idx_sr, ticks_per_step=3)
        tr_r = rollout_world_trace(genome, batch_ood, 2 * idx_sr + 1, ticks_per_step=3)
        out_l, ok_l = _outcome_label(tr_l, (1, 1))
        out_r, ok_r = _outcome_label(tr_r, (1, 7))
        print(
            f"  {sr:7d} | {sr - 1:8d} | {out_l:14s} ({'OK' if ok_l else '--'}) | "
            f"{out_r:14s} ({'OK' if ok_r else '--'}) | {'YES' if (ok_l and ok_r) else 'no'}",
            flush=True,
        )

    # Check 3: Exaktes Befehls-Pruning auf den 6 kanonischen Episoden
    pruned, nnz = prune_world_genome_exact(genome, batch6, num_layers=1, ticks_per_step=3)
    ood_match = True
    for ep_i in range(batch_ood.batch_size):
        a_orig = [int(e["action"]) for e in rollout_world_trace(genome, batch_ood, ep_i)]
        a_pruned = [int(e["action"]) for e in rollout_world_trace(pruned, batch_ood, ep_i)]
        if a_orig != a_pruned:
            ood_match = False
            break

    pruned_path = (
        _PROJECT_ROOT / "experiments" / "brains" / "world_L1_hom_tmaze_mem_pruned.json"
    )
    pruned_path.write_text(
        json.dumps(
            {
                "source": brain_path.name,
                "remaining_non_nop": nnz,
                "total_slots": int(genome.size),
                "ood_actions_identical": ood_match,
                "genome": pruned.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\n=== Check 3: Exaktes ROM-Pruning ({nnz} / {genome.size} aktive Befehle, OOD identisch={ood_match}) ===",
        flush=True,
    )
    _print_rom("Original-ROM (16 Wörter)", genome)
    _print_rom(f"Gepruntes ROM ({nnz}/16 Wörter -> {pruned_path.name})", pruned)

    # Check 4: Räumliche & Register-Lokalisierung im dunklen Korridor
    focus_sr = next((sr for sr in (6, 5, 7) if solved_rows.get(sr, False)), 6)
    focus_batch = build_custom_tmaze_batch((focus_sr,), max_steps=18)
    tr_l = rollout_world_trace(genome, focus_batch, 0, ticks_per_step=3)
    tr_r = rollout_world_trace(genome, focus_batch, 1, ticks_per_step=3)

    nt15 = DEFAULT_BASE_TOPO.neighbor_table_6[15]
    key_cells = (3, 6, 15) + tuple(sorted({int(x) for x in nt15} - {3, 6, 15}))
    print(
        f"\n=== Check 4: Register-Differenz im dunklen Korridor (start_r={focus_sr}, stem_len={focus_sr-1}) ===",
        flush=True,
    )
    print(f"  Schlüssel-Zellen: 3(wall_f), 6(cue), 15(motor), Nachbarn(15)={list(int(x) for x in nt15)}", flush=True)
    n_steps = min(len(tr_l), len(tr_r))
    for i in range(n_steps):
        el, er = tr_l[i], tr_r[i]
        diff_o = np.flatnonzero(el["o"] != er["o"]).tolist()
        diff_cond = np.flatnonzero(el["cond"] != er["cond"]).tolist()
        diff_pc = np.flatnonzero(el["pc"] != er["pc"]).tolist()
        diff_mod = np.flatnonzero(el["mod"] != er["mod"]).tolist()
        print(
            f"  t={int(el['step_t']):2d} cue=({int(el['sensors'][6]):3d}/{int(er['sensors'][6]):3d}) "
            f"pos=({el['pos_after']}/{er['pos_after']}) act=({el['action']}/{er['action']}) | "
            f"d_o={diff_o} | d_cond={diff_cond} | d_pc={diff_pc} | d_mod={diff_mod}",
            flush=True,
        )
        diffs_str = []
        for kc in key_cells:
            if el["o"][kc] != er["o"][kc] or el["cond"][kc] != er["cond"][kc] or el["mod"][kc] != er["mod"][kc]:
                diffs_str.append(
                    f"c{kc}:o=0x{int(el['o'][kc]):04X}/0x{int(er['o'][kc]):04X},"
                    f"cd={int(el['cond'][kc])}/{int(er['cond'][kc])},"
                    f"m={int(el['mod'][kc])}/{int(er['mod'][kc])},"
                    f"p={int(el['pc'][kc])}/{int(er['pc'][kc])}"
                )
        if diffs_str:
            print("       " + " | ".join(diffs_str), flush=True)

    # Check 5: Kausale Gedächtnis-Transplantation (cue=255 -> cue=1)
    print(
        f"\n=== Check 5: Kausale Gehirn-Transplantation (start_r={focus_sr}, Donor=Right -> Recipient=Left) ===",
        flush=True,
    )
    modes = ("none", "all", "o_only", "cond_only", "pc_only", "mod_only", "pc_mod_only")
    for t_step in (1, focus_sr - 2):
        print(f"\n  [Transplant nach Schritt t={t_step}]", flush=True)
        for m in modes:
            res = run_tmaze_memory_transplant(
                genome, start_r=focus_sr, transplant_after_step=t_step, mode=m
            )
            print(
                f"    mode={m:12s}: final={res['final_pos']} | "
                f"went_left={str(res['went_left']):5s} | went_right={str(res['went_right']):5s}",
                flush=True,
            )

        single_flips: list[int] = []
        for c in range(16):
            res_c = run_tmaze_memory_transplant(
                genome, start_r=focus_sr, transplant_after_step=t_step, mode="all", cells=(c,)
            )
            if res_c["went_right"]:
                single_flips.append(c)
        print(f"    Einzel-Zellen (all-state), die Left -> Right kippen: {single_flips}", flush=True)

        if not single_flips:
            pair_flips: list[tuple[int, int]] = []
            for c1 in range(16):
                for c2 in range(c1 + 1, 16):
                    res_p = run_tmaze_memory_transplant(
                        genome,
                        start_r=focus_sr,
                        transplant_after_step=t_step,
                        mode="all",
                        cells=(c1, c2),
                    )
                    if res_p["went_right"]:
                        pair_flips.append((c1, c2))
            print(f"    2-Zellen-Paare (all-state), die Left -> Right kippen ({len(pair_flips)}): {pair_flips[:15]}", flush=True)

    print(f"\nGesamtdauer Gedächtnis-Sezierung: {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
