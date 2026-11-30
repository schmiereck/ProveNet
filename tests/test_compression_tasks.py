"""Tests für Track D: Algorithmische MDL-Kompression & Visuelle Latent-Space-Kodierung (`src/compression_tasks.py`)."""

from __future__ import annotations

import numpy as np

from src.compression_tasks import (
    VisionPoseCNN,
    VisionPoseMLP,
    _stream_predict_provenet_pop,
    build_l2_mod_latent_cert_genome,
    build_xorshift_cert_genome,
    evaluate_latent_provenet,
    evaluate_vision_pose_nn,
    generate_xorshift_stream,
    measure_mdl_bytes,
    sample_camera_pose_batch,
    train_vision_pose_nn,
    verify_latent_encoder_formal,
    verify_xorshift_predictor_formal,
)


def test_mdl_metrics_and_xorshift_cert_compression() -> None:
    stream = generate_xorshift_stream(512, seed=42)
    g_cert = build_xorshift_cert_genome(4)
    v_res = verify_xorshift_predictor_formal(g_cert)
    assert v_res["status"] == "PROVED"

    preds = _stream_predict_provenet_pop(g_cert[None, ...], stream)[0]
    mdl = measure_mdl_bytes(stream, preds, model_bytes=7.5, residual_mode="xor")
    assert mdl["exact_match"] == 1.0
    assert mdl["lzma_raw_bytes"] > 800.0
    assert mdl["compression_ratio"] > 30.0
    assert mdl["mdl_bytes"] < mdl["lzma_raw_bytes"] / 20.0


def test_l2_mod_latent_cert_100pct_id_noise_ood_and_12x12_scaling() -> None:
    g = build_l2_mod_latent_cert_genome()
    rng = np.random.default_rng(123)

    b_id = sample_camera_pose_batch(64, 8, 8, quadrants=(0, 3), n_noise=0, rng=rng)
    b_noise = sample_camera_pose_batch(64, 8, 8, quadrants=(0, 3), n_noise=3, isolated_noise=True, rng=rng)
    b_ood = sample_camera_pose_batch(64, 8, 8, quadrants=(1, 2), n_noise=2, isolated_noise=True, rng=rng)
    b_12 = sample_camera_pose_batch(48, 12, 12, quadrants=(0, 1, 2, 3), n_noise=3, isolated_noise=True, rng=rng)

    for b_cur in (b_id, b_noise, b_ood, b_12):
        ev = evaluate_latent_provenet(g, b_cur, num_layers=2, coupling_mode="modulative", ticks=44)
        assert ev["class_acc"] == 1.0
        assert ev["pos_exact_acc"] == 1.0
        assert ev["joint_exact_acc"] == 1.0
        assert ev["pos_l1_err"] == 0.0


def test_latent_encoder_formal_proofs_proved() -> None:
    g = build_l2_mod_latent_cert_genome()
    proofs = verify_latent_encoder_formal(g)
    assert proofs["thm1_noise_rejection"]["status"] == "PROVED"
    assert proofs["all_proved"] is True
    for cls_name in ("Hor_0", "Diag_60", "Diag_120", "Hex_Hub"):
        assert proofs["thm2_classes"][cls_name]["status"] == "PROVED"


def test_vision_pose_mlp_and_cnn_sanity() -> None:
    rng = np.random.default_rng(7)
    tr = sample_camera_pose_batch(32, 8, 8, quadrants=(0, 3), n_noise=0, rng=rng)
    mlp = VisionPoseMLP(8, 8, hidden=32, rng=np.random.default_rng(1))
    cnn = VisionPoseCNN(8, 8, channels=4, rng=np.random.default_rng(2))
    assert mlp.size_bytes == mlp.num_params * 4
    assert cnn.size_bytes == cnn.num_params * 4

    loss_m = train_vision_pose_nn(mlp, tr, epochs=12, lr=8e-3)
    loss_c = train_vision_pose_nn(cnn, tr, epochs=12, lr=8e-3)
    assert np.isfinite(loss_m[-1]) and loss_m[-1] < loss_m[0]
    assert np.isfinite(loss_c[-1]) and loss_c[-1] < loss_c[0]

    ev_m = evaluate_vision_pose_nn(mlp, tr)
    ev_c = evaluate_vision_pose_nn(cnn, tr)
    assert 0.0 <= ev_m["joint_exact_acc"] <= 1.0
    assert 0.0 <= ev_c["joint_exact_acc"] <= 1.0
