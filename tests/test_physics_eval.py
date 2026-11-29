"""Tests für Richtung B: homogenes Genom, Edge-of-Chaos-Evaluator & JSON-I/O."""

from pathlib import Path

import numpy as np

from src.isa import Op, encode_instruction
from src.physics_eval import (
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
