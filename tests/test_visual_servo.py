"""Tests für Experiment 25: End-to-End 2D Visual-Servoing (Kamera -> Latent -> Motor)."""

from pathlib import Path
import tempfile

import numpy as np

from src.visual_servo import (
    VisualServoConfig,
    VisionServoCNN,
    VisionServoMLP,
    build_motor_servo_cert_genome,
    export_and_verify_visual_servo_hw,
    run_closed_loop_nn,
    run_closed_loop_provenet,
    run_motor_servo_provenet,
    train_vision_servo_nn,
    verify_visual_servo_formal,
)


def test_motor_servo_exact_signum() -> None:
    targets = np.array([0, 7, 15, 65535, 100, 100, 1234], dtype=np.uint16)
    robots = np.array([0, 2, 15, 0, 101, 99, 50000], dtype=np.uint16)
    cmds = run_motor_servo_provenet(targets, robots)
    expected = np.array([0, 1, 0, 1, -1, 1, -1], dtype=np.int32)
    assert np.array_equal(cmds, expected)


def test_visual_servo_formal_proofs() -> None:
    mg = build_motor_servo_cert_genome()
    assert int(np.count_nonzero(mg)) == 6
    proof = verify_visual_servo_formal(motor_genome=mg)
    assert proof["all_proved"] is True
    assert proof["vision"]["all_proved"] is True
    for k, v in proof["motor"].items():
        assert v["status"] == "PROVED", f"{k} failed: {v}"


def test_visual_servo_closed_loop_regimes() -> None:
    cfg_clean = VisualServoConfig("id_clean", height=8, width=8, quadrants=(0, 3), n_noise=0, steps=24, n_episodes=16, vision_ticks=44)
    cfg_noisy = VisualServoConfig("id_noisy", height=8, width=8, quadrants=(0, 3), n_noise=3, steps=24, n_episodes=16, vision_ticks=44)
    cfg_ood = VisualServoConfig("ood_quad", height=8, width=8, quadrants=(1, 2), n_noise=3, steps=24, n_episodes=16, vision_ticks=44)
    cfg_zs = VisualServoConfig("zs_12x12", height=12, width=12, quadrants=(0, 1, 2, 3), n_noise=3, steps=32, n_episodes=16, vision_ticks=44)

    for cfg in (cfg_clean, cfg_noisy, cfg_ood, cfg_zs):
        res = run_closed_loop_provenet(cfg, seed=42)
        assert res["capture_rate"] >= 0.99, f"{cfg.name} capture={res['capture_rate']}"
        assert res["ori_lock_acc"] >= 0.99, f"{cfg.name} ori={res['ori_lock_acc']}"

    mlp = VisionServoMLP(8, 8, hidden=48, rng=np.random.default_rng(7))
    losses = train_vision_servo_nn(mlp, n_samples=160, epochs=60, lr=5e-3, seed=7)
    assert losses[-1] < losses[0]
    cnn = VisionServoCNN(8, 8, channels=4, rng=np.random.default_rng(8))
    losses_c = train_vision_servo_nn(cnn, n_samples=160, epochs=40, lr=5e-3, seed=8)
    assert losses_c[-1] < losses_c[0]
    nn_res = run_closed_loop_nn(mlp, cfg_ood, seed=42)
    assert 0.0 <= nn_res["capture_rate"] <= 1.0


def test_visual_servo_c99_end_to_end_export() -> None:
    with tempfile.TemporaryDirectory() as tmp_d:
        hw = export_and_verify_visual_servo_hw(Path(tmp_d), n_test_frames=24, seed=99)
    assert hw["vision_c99"]["mismatches"] == 0
    assert hw["motor_c99"]["mismatches"] == 0
    assert hw["e2e_c99"]["mismatches"] == 0
    assert hw["e2e_c99"]["flash_total_bytes"] < 4096
