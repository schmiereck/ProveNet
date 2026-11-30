"""Tests fuer Track A Vision-Benchmarks (8x8 Ziffern, skalierende Hex-Pfadtopologie & CNNs)."""

import numpy as np

from src.stack import LayerStack
from src.topology import HexGrid2D
from src.vision_gui import render_vision_duel_frame_pil
from src.vision_tasks import (
    DIGITS_TOPO,
    PopulationVisionEvaluator,
    VisionCNNBaseline,
    VisionMLPBaseline,
    build_topo_wave_cert_genome,
    evaluate_vision_genome,
    evolve_vision_genome,
    hex_bfs_reachable,
    rollout_topo_wave_trace,
    sample_digits_batch,
    sample_topo_reach_batch,
    train_vision_nn,
)


def test_digits_and_topo_reach_batches_balanced_and_bfs_verified() -> None:
    rng = np.random.default_rng(123)
    d_id = sample_digits_batch(40, rng, ood=False)
    d_ood = sample_digits_batch(40, rng, ood=True)
    assert d_id.images.shape == (40, 8, 8)
    assert d_id.i_down.shape == (40, 64)
    assert np.all(np.bincount(d_id.labels, minlength=4) == 10)
    assert float(d_ood.images.min()) >= 0.0 and float(d_ood.images.max()) <= 1.0

    for w, h in ((6, 6), (10, 10)):
        topo = HexGrid2D(w, h)
        tb = sample_topo_reach_batch(40, w, h, rng)
        assert np.all(np.bincount(tb.labels, minlength=2) == 20)
        # Rand muss immer Wall sein (keine Torus-Kurzschluesse ueber den Bildrand)
        assert np.all(tb.grid_codes[:, 0, :] == 0)
        assert np.all(tb.grid_codes[:, h - 1, :] == 0)
        assert np.all(tb.grid_codes[:, :, 0] == 0)
        assert np.all(tb.grid_codes[:, :, w - 1] == 0)

        for i in range(40):
            walk = tb.grid_codes[i].ravel() > 0
            reach = hex_bfs_reachable(
                walk, int(tb.src_idx[i]), int(tb.dst_idx[i]), topo.neighbors
            )
            assert reach == (int(tb.labels[i]) == 1)

        # Balancierte Pixeldichte zwischen verbunden und getrennt
        counts_pos = np.mean(np.sum(tb.nn_inputs[tb.labels == 1, 0], axis=(1, 2)))
        counts_neg = np.mean(np.sum(tb.nn_inputs[tb.labels == 0, 0], axis=(1, 2)))
        assert abs(float(counts_pos) - float(counts_neg)) <= 1.0


def test_population_vision_evaluator_matches_independent_stacks() -> None:
    rng = np.random.default_rng(7)
    db = sample_digits_batch(8, rng, ood=False)
    pop_hom = rng.integers(0, 4096, size=(3, 1, 16), dtype=np.uint16)

    ev = PopulationVisionEvaluator(
        DIGITS_TOPO, task="digits_8x8", pop_size=3, batch_size=8, num_layers=1, num_mods=1, mod_len=16
    )
    fit, _ = ev.evaluate(pop_hom, db.i_down, db.labels, ticks=6)
    out_batched = ev.stack.o[0].reshape(3, 8, 64)

    for p_i in range(3):
        for b_i in range(8):
            st = LayerStack(
                DIGITS_TOPO,
                num_layers=1,
                autonomous_top=True,
                num_mods=1,
                mod_len=16,
                init_mode="zero",
                shared_genome=pop_hom[p_i],
            )
            for _ in range(6):
                st.step(i_down_bottom=db.i_down[b_i])
            assert np.array_equal(out_batched[p_i, b_i], st.o[0])
    assert fit.shape == (3,)


def test_topo_wave_cert_genome_100pct_scaling_and_cnn_backprop() -> None:
    rng = np.random.default_rng(42)
    wave_g = build_topo_wave_cert_genome()

    for w, h, ticks in ((6, 6, 96), (10, 10, 224)):
        topo = HexGrid2D(w, h)
        tb = sample_topo_reach_batch(24, w, h, rng)
        res = evaluate_vision_genome(
            wave_g, topo, "topo_reach", tb.i_down, tb.labels, ticks=ticks, dst_idx=tb.dst_idx
        )
        assert float(res["acc"]) == 1.0

    # Rollout-Trace Check auf erstem 6x6 Beispiel
    tb6 = sample_topo_reach_batch(4, 6, 6, np.random.default_rng(9))
    tr = rollout_topo_wave_trace(wave_g, HexGrid2D(6, 6), tb6.i_down[0], ticks=48)
    assert tr.shape == (49, 36)
    assert ((tr[-1, int(tb6.dst_idx[0])] >> 15) & 1) == int(tb6.labels[0])

    # Sanity-Check NumPy CNN & MLP Training auf kleinem Ziffern-Mini-Batch
    digits_tr = sample_digits_batch(32, np.random.default_rng(11))
    cnn = VisionCNNBaseline(1, (4, 4), 4, "global_avg", "Tiny-CNN-Test", np.random.default_rng(5))
    mlp = VisionMLPBaseline(64, 8, 4, "Tiny-MLP-Test", np.random.default_rng(5))
    train_vision_nn(cnn, digits_tr.images[:, None, :, :], digits_tr.labels, epochs=70, batch_size=8, lr=5e-3, seed=5)
    train_vision_nn(mlp, digits_tr.images[:, None, :, :], digits_tr.labels, epochs=50, batch_size=8, lr=5e-3, seed=5)
    assert float(np.mean(cnn.predict(digits_tr.images[:, None, :, :]) == digits_tr.labels)) >= 0.75
    assert float(np.mean(mlp.predict(digits_tr.images[:, None, :, :]) == digits_tr.labels)) >= 0.85

    frame = render_vision_duel_frame_pil(
        tb6.grid_codes[0], tr[-1], step_idx=48, total_ticks=48,
        true_label=int(tb6.labels[0]), provenet_pred=int(tb6.labels[0]),
        cnn_pred=0, cnn_conf=0.61,
    )
    assert frame.size == (920, 480)

    g_evo, info_evo = evolve_vision_genome(
        "digits_8x8", DIGITS_TOPO, homogeneous=True, num_layers=1,
        pop_size=6, generations=2, batch_size=8, ticks=4, seed=3,
    )
    assert g_evo.shape == (1, 16)
    assert 0.0 <= info_evo["best_val_acc"] <= 1.0
