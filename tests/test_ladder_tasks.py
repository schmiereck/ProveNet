"""Tests für die Generalisierungs-Leiter, Populations-Batch-Evaluation und Synthese-Operatoren."""

import numpy as np

from src.ladder_tasks import (
    DEFAULT_BASE_TOPO,
    LADDER_TASKS,
    PopulationEvaluator,
    TASK_NUM_INPUTS,
    compute_trivial_baselines,
    crossover_genomes,
    lexicase_select,
    mutate_genome,
    sample_ladder_batch,
)
from src.stack import LayerStack


def _bruteforce_label(task_name: str, row: np.ndarray) -> int:
    weights = [int(v) for v in row[:-1]]
    target = int(row[-1])
    if task_name == "sum2_eq":
        return 1 if sum(weights) == target else 0
    n = len(weights)
    for mask in range(1, 1 << n):
        s = sum(weights[i] for i in range(n) if (mask >> i) & 1)
        if s == target:
            return 1
    return 0


def test_ladder_datasets_balanced_and_exact() -> None:
    rng = np.random.default_rng(123)
    for task_name in LADDER_TASKS:
        x, y = sample_ladder_batch(task_name, 40, rng)
        assert x.shape == (40, TASK_NUM_INPUTS[task_name])
        assert x.dtype == np.uint16
        assert y.shape == (40,)
        assert y.dtype == np.uint16
        assert int(np.sum(y)) == 20

        for idx in range(40):
            assert int(y[idx]) == _bruteforce_label(task_name, x[idx])

        baselines = compute_trivial_baselines(task_name, x, y)
        assert 0.0 <= baselines["le_sum"] <= 1.0
        assert 0.0 <= baselines["parity_lsb"] <= 1.0


def test_population_evaluator_matches_independent_stacks() -> None:
    rng = np.random.default_rng(456)
    base_topo = DEFAULT_BASE_TOPO
    n_cells = base_topo.num_cells
    pop_size = 4
    batch_size = 6
    num_mods = 2
    mod_len = 8
    ticks = 7

    x_data, y_data = sample_ladder_batch("subset_sum3", batch_size, rng)

    for num_layers in (1, 2):
        for is_het in (False, True):
            shape = (
                (pop_size, n_cells, num_mods, mod_len)
                if is_het
                else (pop_size, num_mods, mod_len)
            )
            genomes = rng.integers(0, 4096, size=shape, dtype=np.uint16)

            evaluator = PopulationEvaluator(
                base_topo=base_topo,
                pop_size=pop_size,
                batch_size=batch_size,
                num_layers=num_layers,
                num_mods=num_mods,
                mod_len=mod_len,
            )
            preds, correct = evaluator.evaluate(genomes, x_data, y_data, ticks=ticks)
            assert preds.shape == (pop_size, batch_size)
            assert correct.shape == (pop_size, batch_size)
            assert np.array_equal(correct, preds == y_data[None, :])

            o_base = np.random.default_rng(777).integers(
                1, 65536, size=(num_layers, n_cells), dtype=np.uint16
            )
            for p_idx in range(pop_size):
                g_p = genomes[p_idx]
                mem_single = (
                    g_p.copy()
                    if is_het
                    else np.broadcast_to(
                        g_p[None, :, :], (n_cells, num_mods, mod_len)
                    ).copy()
                )
                for b_idx in range(batch_size):
                    stack = LayerStack(
                        topology=base_topo,
                        num_layers=num_layers,
                        autonomous_top=True,
                        num_mods=num_mods,
                        mod_len=mod_len,
                        init_mode="zero",
                        rng=np.random.default_rng(0),
                    )
                    stack.memory = mem_single.copy()
                    stack.o = o_base.copy()
                    i_down = np.zeros(n_cells, dtype=np.uint16)
                    i_down[: x_data.shape[1]] = x_data[b_idx]
                    for _ in range(ticks):
                        stack.step(i_down_bottom=i_down)
                    expected = int(stack.o[0, n_cells - 1] & np.uint16(1))
                    assert int(preds[p_idx, b_idx]) == expected


def test_lexicase_select_and_operators() -> None:
    rng = np.random.default_rng(789)
    correct = np.zeros((5, 10), dtype=np.bool_)
    correct[2, :] = True  # perfekter Löser auf allen 10 Fällen
    correct[0, :5] = True

    picked = lexicase_select(correct, num_select=12, rng=rng)
    assert picked.shape == (12,)
    assert np.all(picked == 2)

    for shape in ((2, 8), (16, 2, 8)):
        pa = rng.integers(0, 4096, size=shape, dtype=np.uint16)
        pb = rng.integers(0, 4096, size=shape, dtype=np.uint16)
        mut = mutate_genome(pa, rng)
        cross = crossover_genomes(pa, pb, rng)
        assert mut.shape == shape and mut.dtype == np.uint16
        assert cross.shape == shape and cross.dtype == np.uint16
        assert int(np.max(mut)) <= 0x0FFF
        assert int(np.max(cross)) <= 0x0FFF
