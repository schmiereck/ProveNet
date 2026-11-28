"""Abnahme- und Funktionstests für lokale horizontale Vererbung & Initialisierung."""

import numpy as np

from src.env import Environment
from src.stack import LayerStack, build_harvester_genome
from src.topology import HexGrid2D, Ring1D


def test_harvester_genome_reaches_max_pull_state() -> None:
    """Das reine Zero-Immediate-Genom treibt L0.o aus jedem Zustand auf 0xFFF0."""
    topo = Ring1D(4)
    rng = np.random.default_rng(123)
    stack = LayerStack(
        topo,
        num_layers=2,
        autonomous_top=True,
        num_mods=4,
        mod_len=16,
        init_mode="seeded",
        seed_positions=(0,),
        rng=rng,
    )
    assert stack.o[1, 0] == 0
    assert stack.pc is not None and stack.mod is not None
    assert stack.pc[0] == 0 and stack.mod[0] == 0

    i_down = np.full(4, 1000, dtype=np.uint16)
    for _ in range(16):
        stack.step(i_down_bottom=i_down)

    # 0xFFF0: Bit 3 = 0 (PULL), Bits 4..7 = 15 (max Stärke), Bits 0..2 = 0 (N0)
    assert stack.o[0, 0] == np.uint16(0xFFF0)
    assert stack.mod[0] == np.uint16(3)

    # Zustand bleibt dauerhaft stabil auf 0xFFF0
    for _ in range(50):
        stack.step(i_down_bottom=i_down)
        assert stack.o[0, 0] == np.uint16(0xFFF0)


def test_horizontal_takeover_condition_and_reset() -> None:
    """Verhungernde Zellen übernehmen das Memory des reichsten Nachbarn + Reset."""
    topo = Ring1D(4)
    rng = np.random.default_rng(7)
    stack = LayerStack(topo, num_layers=2, init_mode="random", rng=rng)
    assert stack.memory is not None and stack.pc is not None and stack.mod is not None

    # Nicht-triviale Ausgangszustände in den Zielzellen setzen
    stack.pc[:] = np.array([5, 6, 7, 8], dtype=np.uint16)
    stack.mod[:] = np.array([1, 2, 3, 1], dtype=np.uint16)
    stack.cond[:, :] = True
    stack.o[-1, :] = np.array([0x1234, 0x2345, 0x3456, 0x4567], dtype=np.uint16)

    mem_before = stack.memory.copy()
    r_init = np.array([0.10, 0.50, 1.00, 0.15], dtype=np.float64)
    env = Environment(
        topo,
        stack,
        r_starve=0.25,
        gamma=2.0,
        copy_mutation_rate=0.0,
        R_init=r_init,
        rng=rng,
    )

    taken = env.apply_selection()
    # Zelle 0 (0.10) übernimmt von Nachbar 1 (0.50 > 2*0.10);
    # Zelle 3 (0.15) übernimmt von Nachbar 2 (1.00 > 2*0.15);
    # Zellen 1 und 2 (>= 0.25) bleiben unverändert.
    np.testing.assert_array_equal(taken, np.array([True, False, False, True]))
    assert env.total_takeovers == 2
    np.testing.assert_array_equal(env.lineage, np.array([1, 1, 2, 2]))

    np.testing.assert_array_equal(stack.memory[0], mem_before[1])
    np.testing.assert_array_equal(stack.memory[3], mem_before[2])
    np.testing.assert_array_equal(stack.memory[1], mem_before[1])
    np.testing.assert_array_equal(stack.memory[2], mem_before[2])

    for target in (0, 3):
        assert stack.pc[target] == 0
        assert stack.mod[target] == 0
        assert not np.any(stack.cond[:, target])
        assert stack.o[-1, target] == 0


def test_copy_mutation_rate_on_takeover() -> None:
    """copy_mutation_rate=1.0 flippt genau 1 Bit in den unteren 12 Bit des Ziel-Genoms."""
    topo = Ring1D(4)
    rng = np.random.default_rng(11)
    stack = LayerStack(topo, num_layers=2, init_mode="random", rng=rng)
    assert stack.memory is not None

    parent_mem = stack.memory[1].copy()
    stack.apply_horizontal_takeovers(
        target_cells=np.array([0], dtype=np.intp),
        parent_cells=np.array([1], dtype=np.intp),
        copy_mutation_rate=1.0,
        rng=rng,
    )
    diff = parent_mem ^ stack.memory[0]
    changed = diff[diff != 0]
    assert changed.size == 1
    assert int(changed[0]).bit_count() == 1
    assert changed[0] < 4096


def test_seeded_genome_spreads_and_raises_variance() -> None:
    """Abnahmetest (Spec 8.2): Seeded-Genom breitet sich aus und erhöht Varianz."""
    for topo_factory in (lambda: Ring1D(32), lambda: HexGrid2D(8, 8)):
        topo_r = topo_factory()
        rng_r = np.random.default_rng(42)
        stack_r = LayerStack(topo_r, num_layers=2, init_mode="random", rng=rng_r)
        env_r = Environment(topo_r, stack_r, rng=rng_r)

        topo_s = topo_factory()
        rng_s = np.random.default_rng(42)
        stack_s = LayerStack(topo_s, num_layers=2, init_mode="seeded", rng=rng_s)
        env_s = Environment(topo_s, stack_s, rng=rng_s)

        init_sum = float(env_s.R.sum())
        for _ in range(800):
            env_r.step()
            env_s.step()

        assert abs(float(env_s.R.sum()) - init_sum) < 1e-5
        assert env_s.R.min() >= 0.0
        assert env_s.total_takeovers > 0

        seeded_count = int(np.sum(np.isin(env_s.lineage, stack_s.seed_positions)))
        assert seeded_count > len(stack_s.seed_positions)
        assert float(env_s.R.var()) > float(env_r.R.var())


def test_build_harvester_genome_validation() -> None:
    g = build_harvester_genome(4, 16)
    assert g.shape == (4, 16)
    assert g.dtype == np.uint16
    assert np.all(g < 4096)
