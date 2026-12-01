"""Tests für Experiment 28: Modulares & Hierarchisches CEGIS (Motor-Servo, 2D/3D Filter & Gate)."""

from pathlib import Path
import tempfile

import numpy as np

from src.cegis_modular import (
    assemble_cegis_latent_genome,
    evolve_attention_gate_cegis,
    evolve_axis_filter_cegis,
    evolve_motor_servo_cegis,
    validate_and_export_cegis_robotics,
    verify_axis_filter_cegis,
    verify_cegis_assembled_latent_formal,
    verify_motor_servo_sign_cegis,
)


def test_task1_motor_servo_cegis_proves_from_random() -> None:
    res = evolve_motor_servo_cegis(use_cegis=True, pop_size=192, generations=160, mod_len=4, seed=42)
    assert res["proved"] is True, f"Motor CEGIS did not prove: {res['disasm']}"
    assert res["eval_acc_1030"] == 1.0
    v = verify_motor_servo_sign_cegis(res["genome"])
    assert v["proved"] is True
    assert v["tier_reached"] == "15bit_2^30"


def test_task2_hex2d_filter_cegis_proves_from_random() -> None:
    res = evolve_axis_filter_cegis(use_cegis=True, isa_bits=12, pop_size=160, generations=140, mod_len=4, seed=42)
    assert res["proved"] is True, f"Hex2D Filter CEGIS did not prove: {res['disasm']}"
    assert res["exhaustive_acc"] == 1.0
    assert verify_axis_filter_cegis(res["genome"], isa_bits=12)["proved"] is True


def test_task3_fcc3d_filter_14bit_cegis_proves_from_random() -> None:
    res = evolve_axis_filter_cegis(use_cegis=True, isa_bits=14, pop_size=384, generations=280, mod_len=4, seed=42)
    assert res["proved"] is True, f"FCC3D Filter CEGIS did not prove: {res['disasm']}"
    assert res["exhaustive_acc"] == 1.0
    assert verify_axis_filter_cegis(res["genome"], isa_bits=14)["proved"] is True


def test_task4_hierarchical_gate_cegis_and_robotics_export() -> None:
    mot = evolve_motor_servo_cegis(use_cegis=True, pop_size=192, generations=160, mod_len=4, seed=42)
    f2d = evolve_axis_filter_cegis(use_cegis=True, isa_bits=12, pop_size=160, generations=140, mod_len=4, seed=42)
    f3d = evolve_axis_filter_cegis(use_cegis=True, isa_bits=14, pop_size=384, generations=280, mod_len=4, seed=42)
    assert mot["proved"] and f2d["proved"] and f3d["proved"]

    gate = evolve_attention_gate_cegis(f2d["genome"], pop_size=384, generations=240, seed=42)
    assert gate["proved"] is True, f"Gate CEGIS did not prove: {gate['disasm']}"

    vis2d_g = assemble_cegis_latent_genome(f2d["genome"], gate["gate_words"], isa_bits=12)
    vis3d_g = assemble_cegis_latent_genome(f3d["genome"], gate["gate_words"], isa_bits=14)
    p2d = verify_cegis_assembled_latent_formal(vis2d_g, isa_bits=12, ax_len=4)
    p3d = verify_cegis_assembled_latent_formal(vis3d_g, isa_bits=14, ax_len=4)
    assert p2d["all_proved"] is True
    assert p3d["all_proved"] is True

    with tempfile.TemporaryDirectory() as tmp_d:
        rob = validate_and_export_cegis_robotics(mot["genome"], vis2d_g, vis3d_g, Path(tmp_d))
    assert rob["motor_c99"]["mismatches"] == 0
    assert rob["closed_loop_2d"]["ood_quad"]["capture_rate"] >= 0.99
    assert rob["closed_loop_3d"]["ood_octants_6"]["capture_rate"] >= 0.99
