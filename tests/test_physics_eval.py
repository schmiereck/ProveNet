"""Tests für Richtung B: homogenes Genom, Edge-of-Chaos-Evaluator & JSON-I/O."""

from pathlib import Path

import numpy as np

from src.isa import Op, encode_instruction
from src.physics_eval import (
    _shifted_lag_correlation,
    evaluate_universe,
    load_universe_genome,
    save_universe_genome,
)
from src.stack import LayerStack, build_harvester_genome
from src.topology import HexGrid2D, Ring1D


def test_layer_stack_homogeneous_and_shared_genome() -> None:
    topo = Ring1D(8)
    rng = np.random.default_rng(42)
    stack = LayerStack(topo, num_layers=2, init_mode="homogeneous", rng=rng)
    assert stack.memory is not None
    assert np.all(stack.o == 0)
    for cell in range(1, topo.num_cells):
        np.testing.assert_array_equal(stack.memory[cell], stack.memory[0])

    custom = np.full((4, 16), encode_instruction(Op.SET_ONE), dtype=np.uint16)
    stack2 = LayerStack(
        topo, num_layers=2, init_mode="zero", shared_genome=custom, rng=rng
    )
    assert stack2.memory is not None
    for cell in range(topo.num_cells):
        np.testing.assert_array_equal(stack2.memory[cell], custom)


def test_evaluate_universe_nop_is_zero() -> None:
    nop_genome = np.full((4, 16), encode_instruction(Op.NOP), dtype=np.uint16)
    m = evaluate_universe(nop_genome, Ring1D(16), warmup=20, window=40, seed=7)
    assert m.fitness == 0.0
    assert m.drift < 1e-12


def test_evaluate_universe_deterministic_and_conserving() -> None:
    harv = build_harvester_genome(4, 16)
    m_ring1 = evaluate_universe(harv, Ring1D(16), warmup=30, window=50, seed=11)
    m_ring2 = evaluate_universe(harv, Ring1D(16), warmup=30, window=50, seed=11)
    assert m_ring1 == m_ring2
    assert m_ring1.drift < 1e-10

    m_tri = evaluate_universe(harv, HexGrid2D(4, 4), warmup=30, window=50, seed=11)
    assert m_tri.drift < 1e-10
    assert 0.0 <= m_tri.fitness <= 1.0


def test_save_and_load_universe_genome_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    genome = rng.integers(0, 4096, size=(4, 16), dtype=np.uint16)
    metrics = evaluate_universe(genome, Ring1D(16), warmup=20, window=30, seed=5)
    out_file = tmp_path / "uni.json"
    save_universe_genome(
        path=out_file,
        genome=genome,
        name="Test Uni",
        topology_hint="Ring 64",
        metrics=metrics,
    )
    loaded = load_universe_genome(out_file)
    assert loaded["name"] == "Test Uni"
    assert loaded["topology_hint"] == "Ring 64"
    np.testing.assert_array_equal(loaded["genome"], genome)


def test_soliton_shifted_correlation_and_mode() -> None:
    topo = Ring1D(16)
    # 1) Beweglicher Puls: wandert pro Takt 1 Zelle nach rechts (N1)
    r_moving = np.full((30, 16), 0.5, dtype=np.float64)
    for t in range(30):
        r_moving[t, t % 16] = 5.0
    corr0_m, sh_corr_m, sh_dir_m, sh_dist_m = _shifted_lag_correlation(
        r_moving, topo, lag=4, max_steps=6
    )
    assert corr0_m < 0.0
    assert sh_corr_m > 0.99
    assert sh_dir_m == 1
    assert sh_dist_m == 4

    # 2) Ortsfester Puls: corr_0 hoch, verschobene Korrelation niedrig
    r_static = np.full((30, 16), 0.5, dtype=np.float64)
    r_static[:, 3] = 5.0
    corr0_s, sh_corr_s, _, _ = _shifted_lag_correlation(
        r_static, topo, lag=4, max_steps=6
    )
    assert corr0_s > 0.99
    assert sh_corr_s < 0.0

    # 3) mode="soliton" läuft sauber auf Ring1D & HexGrid2D unter strenger Erhaltung
    harv = build_harvester_genome(4, 16)
    m_r = evaluate_universe(harv, Ring1D(16), warmup=20, window=40, seed=5, mode="soliton")
    assert 0.0 <= m_r.fitness <= 1.0
    assert m_r.drift < 1e-10
    m_t = evaluate_universe(harv, HexGrid2D(4, 4), warmup=20, window=40, seed=5, mode="soliton")
    assert 0.0 <= m_t.fitness <= 1.0
    assert m_t.drift < 1e-10

    # 4) mode="soliton_strict": stationäres Genom (NOP / best_ring1d) -> 0.0;
    #    echte Wanderwelle (harv bei niedriger Diffusion alpha=0.02) -> motion > 0.5
    nop = np.zeros((4, 16), dtype=np.uint16)
    m_nop = evaluate_universe(
        nop, Ring1D(16), warmup=20, window=40, seed=5, mode="soliton_strict"
    )
    assert m_nop.fitness == 0.0

    best_r1 = Path(__file__).resolve().parent.parent / "experiments" / "genomes" / "best_ring1d.json"
    if best_r1.exists():
        g_stat = load_universe_genome(best_r1)["genome"]
        m_stat = evaluate_universe(
            g_stat, Ring1D(32), warmup=40, window=80, seed=42, mode="soliton_strict"
        )
        assert m_stat.fitness == 0.0

    m_strict = evaluate_universe(
        harv,
        Ring1D(16),
        warmup=30,
        window=60,
        seed=5,
        alpha=0.02,
        beta=0.005,
        mode="soliton_strict",
    )
    assert m_strict.fitness > 0.5
    assert m_strict.motion > 0.5
    assert m_strict.shifted_corr > 0.8
    assert m_strict.drift < 1e-10
