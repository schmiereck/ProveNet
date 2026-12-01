"""Tests für Experiment 27: 3D-FCC End-to-End Visual Servoing (3D Voxel -> 3D Latent -> 4-Achs Motor)."""

from pathlib import Path
import tempfile

import numpy as np

from src.visual_servo_3d import (
    VisualServo3DConfig,
    VisionServo3DMLP,
    export_and_verify_visual_servo_3d_hw,
    run_closed_loop_3d_nn,
    run_closed_loop_3d_provenet,
    train_vision_servo_3d_nn,
    verify_visual_servo_3d_formal,
)


def test_visual_servo_3d_formal_12_theorems() -> None:
    proof = verify_visual_servo_3d_formal()
    assert proof["proved_count"] == 12
    assert proof["all_proved"] is True


def test_visual_servo_3d_closed_loop_regimes() -> None:
    regimes = (
        VisualServo3DConfig("id_clean_6", nx=6, octants=(0, 3, 5, 6), n_noise=0, steps=24, move_every=4, n_episodes=12),
        VisualServo3DConfig("id_noisy4_6", nx=6, octants=(0, 3, 5, 6), n_noise=4, steps=24, move_every=4, n_episodes=12),
        VisualServo3DConfig("ood_octants_6", nx=6, octants=(1, 2, 4, 7), n_noise=4, steps=24, move_every=4, n_episodes=12),
        VisualServo3DConfig("zs_8x8x8", nx=8, octants=(0, 1, 2, 3, 4, 5, 6, 7), n_noise=4, steps=32, move_every=4, n_episodes=12),
    )
    for cfg in regimes:
        res = run_closed_loop_3d_provenet(cfg, seed=77)
        assert res["capture_rate"] >= 0.99, f"{cfg.name}: {res}"
        assert res["ori_lock_acc"] >= 0.99, f"{cfg.name}: {res}"

    mlp = VisionServo3DMLP(in_cells=108, hidden=48, rng=np.random.default_rng(11))
    losses = train_vision_servo_3d_nn(mlp, n_samples=160, epochs=50, lr=5e-3, seed=12)
    assert losses[-1] < losses[0]
    _ = run_closed_loop_3d_nn(mlp, regimes[2], seed=77)


def test_visual_servo_3d_c99_combined_14bit_12bit_export() -> None:
    with tempfile.TemporaryDirectory() as tmp_d:
        hw = export_and_verify_visual_servo_3d_hw(Path(tmp_d), n_test_frames=16, seed=88)
    assert hw["motor_c99"]["mismatches"] == 0
    assert hw["e2e_c99"]["mismatches"] == 0
