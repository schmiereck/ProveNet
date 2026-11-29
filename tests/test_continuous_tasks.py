"""Tests für kontinuierliche 8-Bit-Aufgaben, ContinuousEvaluator und Epsilon-Lexicase."""

import numpy as np

from src.continuous_tasks import (
    CONTINUOUS_TASKS,
    ContinuousEvaluator,
    compute_continuous_baselines,
    compute_regression_metrics,
    crossover_autoenc_genomes,
    epsilon_lexicase_select,
    mutate_autoenc_genome,
    sample_continuous_batch,
)
from src.ladder_tasks import DEFAULT_BASE_TOPO
from src.stack import LayerStack


def test_continuous_datasets_ranges_and_ground_truth() -> None:
    rng = np.random.default_rng(101)
    for task_name in CONTINUOUS_TASKS:
        x, y = sample_continuous_batch(task_name, 32, rng)
        assert x.dtype == np.uint16 and y.dtype == np.uint16
        assert int(np.min(x)) >= 0 and int(np.max(x)) <= 255
        assert int(np.min(y)) >= 0 and int(np.max(y)) <= 255

        if task_name == "smooth_avg4":
            assert x.shape == (32, 4) and y.shape == (32,)
            expected = np.sum(x.astype(np.int32), axis=1) // 4
            assert np.array_equal(y, expected.astype(np.uint16))
        elif task_name == "extrapolate_lin":
            assert x.shape == (32, 3) and y.shape == (32,)
            d = x[:, 1].astype(np.int32) - x[:, 0].astype(np.int32)
            assert np.array_equal(x[:, 2].astype(np.int32), x[:, 1].astype(np.int32) + d)
            assert np.array_equal(y.astype(np.int32), x[:, 2].astype(np.int32) + d)
        elif task_name == "predict_fib_online":
            assert x.shape == (32, 10) and y.shape == (32, 8)
            assert np.array_equal(y, x[:, 2:])
            for t in range(2, 10):
                assert np.array_equal(x[:, t], (x[:, t - 1] + x[:, t - 2]) & np.uint16(0xFF))
        else:
            assert x.shape == (32, 4) and y.shape == (32, 4)
            assert np.array_equal(x, y)
            d0 = x[:, 1].astype(np.int32) - x[:, 0].astype(np.int32)
            d1 = x[:, 2].astype(np.int32) - x[:, 1].astype(np.int32)
            d2 = x[:, 3].astype(np.int32) - x[:, 2].astype(np.int32)
            assert np.array_equal(d0, d1) and np.array_equal(d1, d2)

        baselines = compute_continuous_baselines(task_name, x, y)
        assert "const_mean" in baselines
        for metrics in baselines.values():
            assert set(metrics.keys()) == {"mae", "mse", "r2", "close5"}
            assert np.isfinite(metrics["mae"]) and np.isfinite(metrics["r2"])


def test_continuous_evaluator_matches_independent_stacks() -> None:
    rng = np.random.default_rng(202)
    base_topo = DEFAULT_BASE_TOPO
    n_cells = base_topo.num_cells
    pop_size = 3
    batch_size = 4
    num_mods = 2
    mod_len = 8

    for num_layers in (1, 2):
        o_base = np.random.default_rng(777).integers(
            1, 65536, size=(num_layers, n_cells), dtype=np.uint16
        )
        evaluator = ContinuousEvaluator(
            base_topo=base_topo,
            pop_size=pop_size,
            batch_size=batch_size,
            num_layers=num_layers,
            num_mods=num_mods,
            mod_len=mod_len,
        )

        for is_het in (False, True):
            g_shape = (
                (pop_size, n_cells, num_mods, mod_len)
                if is_het
                else (pop_size, num_mods, mod_len)
            )
            genomes = rng.integers(0, 4096, size=g_shape, dtype=np.uint16)

            for task_name in CONTINUOUS_TASKS:
                x_data, y_data = sample_continuous_batch(task_name, batch_size, rng)

                if task_name == "autoenc_4to1":
                    enc_g = genomes
                    dec_g = rng.integers(0, 4096, size=g_shape, dtype=np.uint16)
                    pair_genomes = np.stack((enc_g, dec_g), axis=1)
                    preds, errors, extra = evaluator.evaluate(
                        task_name, pair_genomes, x_data, y_data, autoenc_ticks=5
                    )
                    assert "z" in extra
                    z_all = extra["z"]

                    for p_idx in range(pop_size):
                        mem_enc = (
                            enc_g[p_idx].copy()
                            if is_het
                            else np.broadcast_to(
                                enc_g[p_idx][None, :, :], (n_cells, num_mods, mod_len)
                            ).copy()
                        )
                        mem_dec = (
                            dec_g[p_idx].copy()
                            if is_het
                            else np.broadcast_to(
                                dec_g[p_idx][None, :, :], (n_cells, num_mods, mod_len)
                            ).copy()
                        )
                        for b_idx in range(batch_size):
                            s_enc = LayerStack(
                                base_topo,
                                num_layers=num_layers,
                                autonomous_top=True,
                                num_mods=num_mods,
                                mod_len=mod_len,
                                init_mode="zero",
                                rng=np.random.default_rng(0),
                            )
                            s_enc.memory = mem_enc.copy()
                            s_enc.o = o_base.copy()
                            i_enc = np.zeros(n_cells, dtype=np.uint16)
                            i_enc[:4] = x_data[b_idx]
                            for _ in range(5):
                                s_enc.step(i_down_bottom=i_enc)
                            z_exp = int(s_enc.o[0, n_cells - 1] & np.uint16(0xFF))
                            assert int(z_all[p_idx, b_idx]) == z_exp

                            s_dec = LayerStack(
                                base_topo,
                                num_layers=num_layers,
                                autonomous_top=True,
                                num_mods=num_mods,
                                mod_len=mod_len,
                                init_mode="zero",
                                rng=np.random.default_rng(0),
                            )
                            s_dec.memory = mem_dec.copy()
                            s_dec.o = o_base.copy()
                            i_dec = np.zeros(n_cells, dtype=np.uint16)
                            i_dec[0] = np.uint16(z_exp)
                            for _ in range(5):
                                s_dec.step(i_down_bottom=i_dec)
                            recon_exp = s_dec.o[0, n_cells - 4 : n_cells] & np.uint16(0xFF)
                            assert np.array_equal(preds[p_idx, b_idx], recon_exp)
                else:
                    preds, errors, _ = evaluator.evaluate(
                        task_name, genomes, x_data, y_data, ticks=6, ticks_per_step=3
                    )
                    for p_idx in range(pop_size):
                        mem_p = (
                            genomes[p_idx].copy()
                            if is_het
                            else np.broadcast_to(
                                genomes[p_idx][None, :, :], (n_cells, num_mods, mod_len)
                            ).copy()
                        )
                        for b_idx in range(batch_size):
                            stack = LayerStack(
                                base_topo,
                                num_layers=num_layers,
                                autonomous_top=True,
                                num_mods=num_mods,
                                mod_len=mod_len,
                                init_mode="zero",
                                rng=np.random.default_rng(0),
                            )
                            stack.memory = mem_p.copy()
                            stack.o = o_base.copy()
                            if task_name == "predict_fib_online":
                                seq_exp = np.zeros(x_data.shape[1] - 2, dtype=np.uint16)
                                for t in range(x_data.shape[1] - 1):
                                    i_dn = np.zeros(n_cells, dtype=np.uint16)
                                    i_dn[0] = x_data[b_idx, t]
                                    for _ in range(3):
                                        stack.step(i_down_bottom=i_dn)
                                    if t >= 1:
                                        seq_exp[t - 1] = stack.o[0, n_cells - 1] & np.uint16(0xFF)
                                assert np.array_equal(preds[p_idx, b_idx], seq_exp)
                            else:
                                i_dn = np.zeros(n_cells, dtype=np.uint16)
                                i_dn[: x_data.shape[1]] = x_data[b_idx]
                                for _ in range(6):
                                    stack.step(i_down_bottom=i_dn)
                                exp = int(stack.o[0, n_cells - 1] & np.uint16(0xFF))
                                assert int(preds[p_idx, b_idx]) == exp

                assert errors.shape == (pop_size, batch_size)
                assert np.all(np.isfinite(errors))


def test_epsilon_lexicase_and_autoenc_operators() -> None:
    rng = np.random.default_rng(303)
    # Perfekter Löser auf Index 3
    errors = np.full((5, 8), 25.0, dtype=np.float64)
    errors[3, :] = 0.0
    errors[1, 0] = 0.0
    picked = epsilon_lexicase_select(errors, num_select=16, rng=rng)
    assert picked.shape == (16,)
    assert np.all(picked == 3)

    # Alle identisch (MAD == 0) -> kein Crash, gültige Indizes
    ties = np.ones((4, 6), dtype=np.float64) * 7.0
    picked_ties = epsilon_lexicase_select(ties, num_select=10, rng=rng)
    assert picked_ties.shape == (10,)
    assert np.all((picked_ties >= 0) & (picked_ties < 4))

    for shape in ((2, 2, 8), (2, 16, 2, 8)):
        pa = rng.integers(0, 4096, size=shape, dtype=np.uint16)
        pb = rng.integers(0, 4096, size=shape, dtype=np.uint16)
        mut = mutate_autoenc_genome(pa, rng)
        cross = crossover_autoenc_genomes(pa, pb, rng)
        assert mut.shape == shape and mut.dtype == np.uint16
        assert cross.shape == shape and cross.dtype == np.uint16
        assert int(np.max(mut)) <= 0x0FFF
        assert int(np.max(cross)) <= 0x0FFF
