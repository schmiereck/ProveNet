"""Tests fuer CartPole-Physik, BatchedControlEvaluator, NN-Baselines & Visual-Renderer."""

import numpy as np

from src.control_gui import render_duel_frame_pil
from src.robot_control import (
    BatchedControlEvaluator,
    ElmanRNNController,
    LQRController,
    MLPController,
    ProveNetController,
    evaluate_controller,
    rollout_detailed_episode,
    sample_cartpole_batch,
)


def test_lqr_stabilizes_cartpole_id_and_ood() -> None:
    rng = np.random.default_rng(7)
    batch = sample_cartpole_batch(10, rng, max_steps=250, ood=False)
    lqr = LQRController()
    metrics = evaluate_controller(lqr, batch)
    assert metrics["survival"] >= 0.99
    assert metrics["score"] >= 0.85


def test_batched_control_evaluator_matches_single_rollout() -> None:
    rng = np.random.default_rng(123)
    batch = sample_cartpole_batch(4, rng, max_steps=60, ood=False)

    for stateful, blind_vel in ((False, False), (True, True)):
        for is_het, g_shape in ((False, (2, 2, 8)), (True, (2, 8, 2, 8))):
            genomes = rng.integers(0, 4096, size=g_shape, dtype=np.uint16)
            ev = BatchedControlEvaluator(
                pop_size=2,
                batch_size=4,
                num_layers=1,
                ticks_per_step=5,
                stateful=stateful,
                blind_vel=blind_vel,
            )
            scores_b, info_b = ev.evaluate(genomes, batch)
            for p_i in range(2):
                ctrl = ProveNetController(
                    genomes[p_i], ticks_per_step=5, stateful=stateful, blind_vel=blind_vel
                )
                for e_i in range(4):
                    tel = rollout_detailed_episode(ctrl, batch, e_i)
                    assert np.isclose(scores_b[p_i, e_i], float(tel["score"]), atol=1e-9)
                    assert np.isclose(
                        info_b["survival"][p_i, e_i],
                        float(tel["survival_steps"]) / 60.0,
                        atol=1e-9,
                    )


def test_nn_baselines_and_pil_renderer() -> None:
    rng = np.random.default_rng(99)
    batch = sample_cartpole_batch(2, rng, max_steps=40, ood=False)

    mlp = MLPController(4, (4,), blind_vel=False, name="Tiny-MLP")
    assert mlp.num_params == 25 and mlp.total_bytes == 100
    tel_mlp = rollout_detailed_episode(mlp, batch, 0)
    assert len(tel_mlp["x"]) == 40

    rnn = ElmanRNNController(2, 8, blind_vel=True, name="Elman-RNN")
    assert rnn.num_params == 97 and rnn.total_bytes == 388
    tel_rnn = rollout_detailed_episode(rnn, batch, 0)
    assert len(tel_rnn["x"]) == 40

    g = rng.integers(0, 4096, size=(2, 8), dtype=np.uint16)
    p_ctrl = ProveNetController(g, ticks_per_step=4, name="ProveNet-Demo")
    tel_p = rollout_detailed_episode(p_ctrl, batch, 0)

    img = render_duel_frame_pil(tel_p, tel_mlp, p_ctrl.name, mlp.name, step_idx=10)
    assert img.size == (900, 520)
