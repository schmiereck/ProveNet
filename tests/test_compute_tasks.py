"""Tests für BatchedTopology und die 4 Rechenaufgaben aus Prio 2 (Stufe 1)."""

import numpy as np

from src.compute_tasks import (
    DEFAULT_BASE_TOPO,
    _tile_genome_memory,
    eval_compress_4to1,
    eval_parity4,
    eval_predict_fib,
    eval_subset_sum4,
)
from src.stack import LayerStack
from src.topology import BatchedTopology, HexGrid2D


def test_batched_stack_matches_independent_stacks() -> None:
    base = HexGrid2D(4, 4)
    batch_size = 3
    rng = np.random.default_rng(7)
    het_genome = rng.integers(0, 4096, size=(16, 2, 8), dtype=np.uint16)
    i_downs = rng.integers(0, 65536, size=(batch_size, 16), dtype=np.uint16)

    # Gebatchte Ausführung
    btopo = BatchedTopology(base, batch_size)
    bstack = LayerStack(
        btopo, num_layers=2, num_mods=2, mod_len=8, init_mode="zero", rng=rng
    )
    _, _, mem = _tile_genome_memory(het_genome, 16, batch_size)
    bstack.memory = mem
    for _ in range(6):
        bstack.step(i_downs.ravel())

    # Getrennte Einzelläufe
    for b in range(batch_size):
        s_single = LayerStack(
            base, num_layers=2, num_mods=2, mod_len=8, init_mode="zero", rng=rng
        )
        s_single.memory = het_genome.copy()
        for _ in range(6):
            s_single.step(i_downs[b])
        np.testing.assert_array_equal(
            bstack.o[:, b * 16 : (b + 1) * 16], s_single.o
        )


def test_all_four_compute_tasks_hom_het_and_clocking() -> None:
    rng = np.random.default_rng(42)
    n_cells = DEFAULT_BASE_TOPO.num_cells
    hom = rng.integers(0, 4096, size=(2, 8), dtype=np.uint16)
    het = rng.integers(0, 4096, size=(n_cells, 2, 8), dtype=np.uint16)

    for g in (hom, het):
        r1 = eval_parity4(g)
        r1_repeat = eval_parity4(g)
        assert r1 == r1_repeat
        assert 0.0 <= r1.train_metric <= 1.0
        assert r1.baseline_metric == 0.50

        r3 = eval_predict_fib(g)
        assert 0.0 <= r3.train_metric <= 1.0
        assert 0.0 <= r3.test_metric <= 1.0
        assert 0.0 <= r3.baseline_metric <= 1.0

        r4 = eval_subset_sum4(g)
        assert 0.0 <= r4.train_metric <= 1.0
        assert 0.0 <= r4.test_metric <= 1.0
        assert r4.baseline_metric == 0.50

    # Clocking-Varianten
    r1_c = eval_parity4(het, use_clocking=True)
    r4_c = eval_subset_sum4(het, use_clocking=True)
    assert 0.0 <= r1_c.fitness <= 1.0
    assert 0.0 <= r4_c.fitness <= 1.0

    # 4:1 Kompression (Encoder/Decoder-Paar)
    enc_dec_hom = rng.integers(0, 4096, size=(2, 2, 8), dtype=np.uint16)
    enc_dec_het = rng.integers(0, 4096, size=(2, n_cells, 2, 8), dtype=np.uint16)
    for g_pair in (enc_dec_hom, enc_dec_het):
        r2 = eval_compress_4to1(g_pair)
        assert 0.0 <= r2.fitness <= 1.0
        assert 0.0 <= r2.train_metric <= 1.0
        assert 0.0 <= r2.test_metric <= 1.0
