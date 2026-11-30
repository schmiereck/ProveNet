"""Tests für CEGIS-Synthese (`src/cegis.py`) und Multi-ROM-Sezierung (`src/dissect.py`)."""

from __future__ import annotations

import numpy as np

from src.cegis import (
    eval_cartpole_cex_pool,
    eval_mis_cex_pool,
    verify_cartpole_cegis,
    verify_mis_genome_cegis,
)
from src.dissect import (
    ablate_modulative_layers_control,
    ablate_modulative_layers_world,
    build_custom_tmaze_batch,
    format_modulative_rom,
    prune_modulative_control_genome,
    prune_modulative_world_genome_exact,
    rollout_modulative_world_trace,
)
from src.graph_np import build_mis_cert_genome
from src.isa import Op, Src, encode_instruction
from src.robot_control import MOTOR_CELL, sample_cartpole_batch


def test_mis_cegis_refutes_scale_trap_and_proves_cert() -> None:
    # Bekannte Skalen-Falle aus Exp. 20: AND(~N2, ~N3) (N3 entspricht hier N2-Index in 3-reg? Wait: N1 ausgelassen)
    trap = np.zeros((1, 4), dtype=np.uint16)
    trap[0, 0] = encode_instruction(Op.AND, Src.N1, 1, Src.N2, 1)  # ignoriert N0!
    v_trap = verify_mis_genome_cegis(trap)
    assert not v_trap["proved"]
    assert len(v_trap["counterexamples"]) >= 1

    errs_trap = eval_mis_cex_pool(trap[None, :, :], v_trap["counterexamples"])
    assert errs_trap.shape == (1, len(v_trap["counterexamples"]))
    assert float(np.max(errs_trap)) > 0.0

    cert = build_mis_cert_genome(1, 4)
    v_cert = verify_mis_genome_cegis(cert)
    assert v_cert["proved"] is True
    assert v_cert["counterexamples"] == []
    errs_cert = eval_mis_cex_pool(cert[None, :, :], v_trap["counterexamples"])
    assert float(np.max(errs_cert)) == 0.0


def test_cartpole_cegis_counterexample_bit_exact_with_layerstack() -> None:
    # Fehlerhaftes L2_mod mit konstantem Bias (SET_ONE) -> verletzt sowohl Origin0 als auch Thm2
    bad_g = np.zeros((2, 2, 8), dtype=np.uint16)
    bad_g[0, 0, 0] = encode_instruction(Op.SET_ONE, Src.O, 0, Src.O, 0)
    v_bad = verify_cartpole_cegis(bad_g, num_layers=2, coupling_mode="modulative", ticks=5)
    assert not v_bad["all_proved"]
    assert len(v_bad["counterexamples"]) >= 1

    err_bad = eval_cartpole_cex_pool(
        bad_g[None, ...], v_bad["counterexamples"], num_layers=2, coupling_mode="modulative", ticks=5
    )
    assert float(np.min(err_bad)) > 0.0

    # Zertifizierter L1_hom_cert Pure-Adder in L2_mod (L1=NOP -> mod0 dauerhaft aktiv)
    good_g = np.zeros((2, 2, 8), dtype=np.uint16)
    good_g[0, 0, 0] = encode_instruction(Op.ADD, Src.DOWN, 0, Src.N0, 0)
    good_g[0, 0, 1] = encode_instruction(Op.ADD, Src.O, 0, Src.N3, 0)
    good_g[0, 0, 2] = encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0)
    good_g[0, 0, 3] = encode_instruction(Op.ADD, Src.O, 0, Src.DOWN, 0)
    good_g[0, 0, 4] = encode_instruction(Op.ADD, Src.O, 0, Src.O, 0)
    good_g[0, 0, 5] = encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0)
    v_good = verify_cartpole_cegis(good_g, num_layers=2, coupling_mode="modulative", ticks=6)
    assert v_good["all_proved"] is True
    err_good = eval_cartpole_cex_pool(
        good_g[None, ...], v_bad["counterexamples"], num_layers=2, coupling_mode="modulative", ticks=6
    )
    assert float(np.max(err_good)) == 0.0


def test_modulative_world_dissect_prune_and_ablation() -> None:
    batch = build_custom_tmaze_batch((4,), max_steps=8)
    g = np.zeros((3, 2, 8), dtype=np.uint16)
    # L2 erzeugt Signal -> L1 schaltet auf mod1, L0 liest DOWN + enthaelt tote Instruktion
    g[2, 0, 0] = encode_instruction(Op.SET_ONE, Src.O, 0, Src.O, 0)
    g[1, 1, 0] = encode_instruction(Op.SET_ONE, Src.O, 0, Src.O, 0)
    g[0, 1, 0] = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    # Totes Wort im nie aktivierten Modul 1 von Top-Layer L2 (kein MOD-Befehl vorhanden)
    g[2, 1, 7] = encode_instruction(Op.XOR, Src.N0, 1, Src.N1, 0)

    txt = format_modulative_rom(g)
    assert "Layer L0" in txt and "Layer L2" in txt

    trace = rollout_modulative_world_trace(g, batch, episode_idx=0, ticks_per_step=3)
    assert len(trace) > 0
    assert "eff_mods_per_tick" in trace[0]
    assert len(trace[0]["eff_mods_per_tick"]) == 3

    abl = ablate_modulative_layers_world(g, batch, ticks_per_step=3)
    for k in ("baseline", "silence_L1", "silence_L2", "freeze_mod_L0", "freeze_mod_L1"):
        assert k in abl
        assert "success_rate" in abl[k]

    pruned, tot_act, per_layer = prune_modulative_world_genome_exact(g, batch, ticks_per_step=3)
    assert tot_act < int(np.count_nonzero(g))
    assert len(per_layer) == 3
    # Totes mod1-Wort von L2 muss sicher entfernt sein
    assert int(pruned[2, 1, 7]) == 0
    # Ausgangsverhalten nach Pruning exakt gleich
    trace_p = rollout_modulative_world_trace(pruned, batch, episode_idx=0, ticks_per_step=3)
    assert [r["action"] for r in trace_p] == [r["action"] for r in trace]


def test_modulative_control_prune_and_ablation() -> None:
    batch = sample_cartpole_batch(4, np.random.default_rng(123), max_steps=30, ood=False)
    g = np.zeros((2, 2, 8), dtype=np.uint16)
    g[0, 0, 0] = encode_instruction(Op.ADD, Src.DOWN, 0, Src.N0, 0)
    g[0, 0, 1] = encode_instruction(Op.ADD, Src.O, 0, Src.O, 0)
    # Totes Wort in mod1 von L0 (da L1=0 bleibt immer mod0 aktiv)
    g[0, 1, 0] = encode_instruction(Op.SET_ONE, Src.O, 0, Src.O, 0)

    abl = ablate_modulative_layers_control(g, batch, stateful=True, blind_vel=True, ticks_per_step=5)
    assert set(abl.keys()) == {"baseline", "silence_L1", "freeze_mod_L0"}

    pruned, tot_act, per_layer = prune_modulative_control_genome(
        g, batch, stateful=True, blind_vel=True, ticks_per_step=5
    )
    assert int(pruned[0, 1, 0]) == 0
    assert tot_act < int(np.count_nonzero(g))
    assert len(per_layer) == 2
    # MOTOR_CELL Sanity Check
    assert MOTOR_CELL == 2
