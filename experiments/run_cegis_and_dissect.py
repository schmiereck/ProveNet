"""Experiment 22: CEGIS (Beweisgeführte Evolution) + Mechanistische Multi-ROM-Sezierung."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cegis import evolve_cartpole_cegis, evolve_mis_cegis, verify_cartpole_cegis
from src.dissect import (
    _eval_modulative_control_batch,
    _eval_modulative_world_batch,
    ablate_modulative_layers_control,
    ablate_modulative_layers_world,
    build_custom_tmaze_batch,
    format_modulative_rom,
    prune_modulative_control_genome,
    prune_modulative_world_genome_exact,
    rollout_modulative_world_trace,
)
from src.graph_np import format_graph_rom
from src.mini_world import sample_world_batch
from src.robot_control import sample_cartpole_batch


def main() -> None:
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # -----------------------------------------------------------------------
    # Teil 1: Diskretes CEGIS auf Track C 16-Way MIS (Training N=10)
    # -----------------------------------------------------------------------
    print("=== Teil 1: Track C 16-Way MIS (Standard-Evo vs. CEGIS-Evo) ===", flush=True)
    mis_std = evolve_mis_cegis(
        use_cegis=False, pop_size=128, generations=120, mod_len=4, seed=42
    )
    print(
        f"  [Standard-Evo] proved={mis_std['proved']} (MIS1={mis_std['mis1_status']}, MIS2={mis_std['mis2_status']}) | "
        f"{mis_std['active_words']}W ({mis_std['active_bytes']} B) | "
        f"N=10:{mis_std['scaling']['10']['best_mean']:.4f} -> N=160:{mis_std['scaling']['160']['best_mean']:.4f}",
        flush=True,
    )

    mis_ceg = evolve_mis_cegis(
        use_cegis=True, pop_size=128, generations=120, mod_len=4, seed=42, audit_every=2
    )
    print(
        f"  [CEGIS-Evo]    proved={mis_ceg['proved']} @ gen={mis_ceg['proved_at_gen']} "
        f"(MIS1={mis_ceg['mis1_status']}, MIS2={mis_ceg['mis2_status']}) | "
        f"{mis_ceg['active_words']}W ({mis_ceg['active_bytes']} B) | cex_pool={len(mis_ceg['cex_pool'])} | "
        f"N=10:{mis_ceg['scaling']['10']['best_mean']:.4f} -> N=160:{mis_ceg['scaling']['160']['best_mean']:.4f}",
        flush=True,
    )
    print(format_graph_rom(np.array(mis_ceg["genome"], dtype=np.uint16)), flush=True)

    # -----------------------------------------------------------------------
    # Teil 2: Kontinuierliches Multi-ROM CEGIS auf L2_mod CartPole
    # -----------------------------------------------------------------------
    print("\n=== Teil 2: L2_mod CartPole (Standard-Evo vs. CEGIS-Evo) ===", flush=True)
    cp_std = evolve_cartpole_cegis(
        num_layers=2, coupling_mode="modulative", use_cegis=False,
        pop_size=48, generations=75, ticks_per_step=5, seed=300,
    )
    p_std = cp_std["proof"]
    print(
        f"  [Standard-Evo L2_mod] all_proved={cp_std['all_proved']} "
        f"(Thm1={p_std['thm1']['status']}, Thm2={p_std['thm2']['status']}, Origin0={p_std['origin0']['status']}) | "
        f"ID={cp_std['id_score']:.4f} OOD={cp_std['ood_score']:.4f}",
        flush=True,
    )

    cp_ceg = evolve_cartpole_cegis(
        num_layers=2, coupling_mode="modulative", use_cegis=True,
        pop_size=48, generations=75, ticks_per_step=5, seed=300, audit_every=5,
    )
    p_ceg = cp_ceg["proof"]
    print(
        f"  [CEGIS-Evo L2_mod]    all_proved={cp_ceg['all_proved']} @ gen={cp_ceg['proved_at_gen']} "
        f"(Thm1={p_ceg['thm1']['status']}, Thm2={p_ceg['thm2']['status']}, Origin0={p_ceg['origin0']['status']}) | "
        f"ID={cp_ceg['id_score']:.4f} OOD={cp_ceg['ood_score']:.4f} | cex_pool={cp_ceg['cex_pool_size']}",
        flush=True,
    )

    cp_val = sample_cartpole_batch(24, np.random.default_rng(7001), max_steps=160, ood=False)
    cp_id = sample_cartpole_batch(60, np.random.default_rng(8001), max_steps=300, ood=False)
    cp_ood = sample_cartpole_batch(60, np.random.default_rng(8002), max_steps=300, ood=True)

    g_cp_ceg = np.array(cp_ceg["genome"], dtype=np.uint16)
    g_cp_ceg_pruned, cp_ceg_act, cp_ceg_per_l = prune_modulative_control_genome(
        g_cp_ceg, cp_val, stateful=False, blind_vel=False, ticks_per_step=5,
        verify_fn=(
            (lambda cand: bool(verify_cartpole_cegis(cand, 2, "modulative", 5)["all_proved"]))
            if cp_ceg["all_proved"]
            else None
        ),
    )
    cp_ceg_pruned_id = _eval_modulative_control_batch(g_cp_ceg_pruned, cp_id, stateful=False, blind_vel=False, ticks_per_step=5)
    cp_ceg_pruned_ood = _eval_modulative_control_batch(g_cp_ceg_pruned, cp_ood, stateful=False, blind_vel=False, ticks_per_step=5)
    cp_ceg["pruned_active_words"] = cp_ceg_act
    cp_ceg["pruned_per_layer"] = cp_ceg_per_l
    cp_ceg["pruned_id_score"] = cp_ceg_pruned_id
    cp_ceg["pruned_ood_score"] = cp_ceg_pruned_ood
    cp_ceg["pruned_genome"] = g_cp_ceg_pruned.tolist()
    print(
        f"  [CEGIS L2_mod Pruned] {cp_ceg_act}W {cp_ceg_per_l} ({cp_ceg_act * 1.5:.1f} B) | "
        f"ID={cp_ceg_pruned_id:.4f} OOD={cp_ceg_pruned_ood:.4f}",
        flush=True,
    )
    print(format_modulative_rom(g_cp_ceg_pruned), flush=True)

    # -----------------------------------------------------------------------
    # Teil 3: Multi-ROM Sezierung der Exp.-21 Champions (L3_mod T-Maze & Blind)
    # -----------------------------------------------------------------------
    print("\n=== Teil 3: Multi-ROM Sezierung & Pruning (Exp. 21 L3_mod Champions) ===", flush=True)
    exp21 = json.loads((brains_dir / "exp21_architecture_levers.json").read_text(encoding="utf-8"))
    g_tmaze = np.array(exp21["champions"]["L3_mod"]["tmaze_mem"], dtype=np.uint16)
    g_blind = np.array(exp21["champions"]["L3_mod"]["cartpole_blind_vel"], dtype=np.uint16)

    tm_val = sample_world_batch("tmaze_mem", 100, np.random.default_rng(5001))
    tm_test = sample_world_batch("tmaze_mem", 200, np.random.default_rng(6001))

    tm_abl = ablate_modulative_layers_world(g_tmaze, tm_test, ticks_per_step=3)
    g_tm_pruned, tm_act, tm_per_l = prune_modulative_world_genome_exact(
        g_tmaze, tm_val, ticks_per_step=3
    )
    tm_p_succ, tm_p_score, _ = _eval_modulative_world_batch(g_tm_pruned, tm_test, ticks_per_step=3)
    print(f"  [L3_mod tmaze_mem] Ablation Test200: {tm_abl}", flush=True)
    print(
        f"  [L3_mod tmaze_mem] Pruned: {tm_act}/48 words {tm_per_l} ({tm_act * 1.5:.1f} B) | "
        f"Test200 success={tm_p_succ:.4f} (score={tm_p_score:.4f})",
        flush=True,
    )
    print(format_modulative_rom(g_tm_pruned), flush=True)

    # Left vs. Right Cue Modul-Spuren
    custom_tm = build_custom_tmaze_batch((5,), max_steps=26)
    tr_left = rollout_modulative_world_trace(g_tm_pruned, custom_tm, 0, ticks_per_step=3)
    tr_right = rollout_modulative_world_trace(g_tm_pruned, custom_tm, 1, ticks_per_step=3)
    cue_trace = {
        "left_steps": [
            {"step": r["step_t"], "action": r["action"], "pos": r["pos_after"], "eff_mods": r["eff_mods_per_tick"]}
            for r in tr_left[:8]
        ],
        "right_steps": [
            {"step": r["step_t"], "action": r["action"], "pos": r["pos_after"], "eff_mods": r["eff_mods_per_tick"]}
            for r in tr_right[:8]
        ],
    }

    bl_abl = ablate_modulative_layers_control(
        g_blind, cp_id, stateful=True, blind_vel=True, ticks_per_step=5
    )
    g_bl_pruned, bl_act, bl_per_l = prune_modulative_control_genome(
        g_blind, cp_val, stateful=True, blind_vel=True, ticks_per_step=5
    )
    bl_p_id = _eval_modulative_control_batch(
        g_bl_pruned, cp_id, stateful=True, blind_vel=True, ticks_per_step=5
    )
    print(f"  [L3_mod blind_vel] Ablation ID60: {bl_abl}", flush=True)
    print(
        f"  [L3_mod blind_vel] Pruned: {bl_act}/48 words {bl_per_l} ({bl_act * 1.5:.1f} B) | "
        f"ID60={bl_p_id:.4f}",
        flush=True,
    )
    print(format_modulative_rom(g_bl_pruned), flush=True)

    out: dict[str, Any] = {
        "mis_cegis": {"standard": mis_std, "cegis": mis_ceg},
        "cartpole_cegis": {"standard": cp_std, "cegis": cp_ceg},
        "dissect_l3_mod": {
            "tmaze_mem": {
                "ablation_test200": tm_abl,
                "pruned_active_words": tm_act,
                "pruned_per_layer": tm_per_l,
                "pruned_active_bytes": round(tm_act * 1.5, 1),
                "pruned_test200_success": tm_p_succ,
                "pruned_test200_score": tm_p_score,
                "pruned_genome": g_tm_pruned.tolist(),
                "cue_trace": cue_trace,
            },
            "cartpole_blind_vel": {
                "ablation_id60": bl_abl,
                "pruned_active_words": bl_act,
                "pruned_per_layer": bl_per_l,
                "pruned_active_bytes": round(bl_act * 1.5, 1),
                "pruned_id60_score": bl_p_id,
                "pruned_genome": g_bl_pruned.tolist(),
            },
        },
        "total_sec": round(time.perf_counter() - t_all, 2),
    }
    (brains_dir / "exp22_cegis_and_dissect.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"\nEXPERIMENT 22 COMPLETE in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
