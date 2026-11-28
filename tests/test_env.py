"""Erhaltungssatz-, Energy-Clocking-, Kopplungs- und Mutations-Tests."""

import numpy as np

from src.env import Environment
from src.isa import Op, Src, encode_instruction
from src.stack import LayerStack
from src.topology import HexGrid2D, Ring1D


def test_conservation_and_non_negativity_random_l0_outputs() -> None:
    """1.000 Takte mit zufälligen L0-Outputs auf Ring1D und HexGrid2D."""
    rng = np.random.default_rng(7)
    for topo in (Ring1D(64), HexGrid2D(16, 16)):
        stack = LayerStack(topo, num_layers=2, rng=rng)
        env = Environment(topo, stack, rng=rng)
        initial_sum = float(env.R.sum())

        for _ in range(1000):
            rand_o0 = rng.integers(0, 65536, size=topo.num_cells, dtype=np.uint16)
            env.step(override_l0_output=rand_o0)
            assert env.R.min() >= 0.0

        assert abs(float(env.R.sum()) - initial_sum) < 1e-5
        assert env.R.min() >= 0.0


def test_conservation_full_closed_loop_stack() -> None:
    """1.000 Takte geschlossene 2-Ebenen-Simulation inkl. Stoffwechsel & Mutation."""
    rng = np.random.default_rng(99)
    topo = HexGrid2D(16, 16)
    stack = LayerStack(topo, num_layers=2, num_mods=4, mod_len=16, rng=rng)
    env = Environment(topo, stack, rng=rng)
    initial_sum = float(env.R.sum())

    for _ in range(1000):
        env.step()
        assert env.R.min() >= 0.0

    assert abs(float(env.R.sum()) - initial_sum) < 1e-5


def test_pumping_conflict_proportional_scaling() -> None:
    """Bei konkurrierenden Abflüssen > R[src] wird proportional und konservativ skaliert."""
    topo = HexGrid2D(4, 4)  # Zelle 5 (col=1, row=1) hat 6 verschiedene Nachbarn
    stack = LayerStack(topo, num_layers=2, rng=np.random.default_rng(1))
    r_init = np.zeros(16, dtype=np.float64)
    r_init[5] = 10.0

    env = Environment(
        topo,
        stack,
        alpha=0.0,
        p_max=0.25,
        clock_threshold=1.0,
        beta=0.0,
        mutation_rate=0.0,
        R_init=r_init,
    )

    # Alle 6 Nachbarn von Zelle 5 ziehen von Zelle 5 mit maximaler Stärke (p=0.25),
    # und Zelle 5 schiebt nach N0 (opp=3) ebenfalls mit p=0.25 -> Gesamtbedarf 7 * 0.25 = 1.75 * R[5]
    o_l0 = np.zeros(16, dtype=np.uint16)
    for k in range(6):
        nbr = int(topo.neighbors[5, k])
        opp_dir = (k + 3) % 6
        # Bit 3 = 0 (ziehen), Bits 4..7 = 15 (p = p_max = 0.25)
        o_l0[nbr] = np.uint16((15 << 4) | opp_dir)
    # Zelle 5 schiebt (Bit 3 = 1) nach N0 mit Stärke 15
    o_l0[5] = np.uint16((15 << 4) | (1 << 3) | 0)

    active_all = np.ones(16, dtype=np.bool_)
    env.apply_pumping(o_l0, active_all)

    assert abs(float(env.R.sum()) - 10.0) < 1e-12
    assert env.R.min() >= 0.0
    # Zelle 5 wurde bis auf die Sicherheits-Toleranz (1e-12) fast vollständig geleert
    assert env.R[5] < 1e-9
    # N0 erhält sowohl den Pull-Anteil (1/7) als auch den Push-Anteil (1/7) -> 2/7 von 10
    n0 = int(topo.neighbors[5, 0])
    assert abs(env.R[n0] - (20.0 / 7.0)) < 1e-8
    for k in range(1, 6):
        nk = int(topo.neighbors[5, k])
        assert abs(env.R[nk] - (10.0 / 7.0)) < 1e-8


def test_inactive_cells_do_not_pump() -> None:
    """Inaktive Zellen dürfen trotz gesetztem L0-Output nicht pumpen."""
    topo = Ring1D(4)
    stack = LayerStack(topo, num_layers=2, rng=np.random.default_rng(2))
    r_init = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    env = Environment(
        topo,
        stack,
        alpha=0.0,
        p_max=0.25,
        clock_threshold=100.0,
        beta=0.0,
        mutation_rate=0.0,
        R_init=r_init,
    )
    o_pump = np.full(4, np.uint16((15 << 4) | 0), dtype=np.uint16)
    active = env.step(override_l0_output=o_pump)
    assert not np.any(active)
    np.testing.assert_allclose(env.R, r_init)


def test_energy_clocking_rewards_higher_energy_cells() -> None:
    """Zellen mit höherem R(x) erhalten signifikant mehr Rechentakte."""
    topo = Ring1D(16)
    r_init = np.zeros(16, dtype=np.float64)
    r_init[:8] = 0.2   # Niedrige Energie
    r_init[8:] = 1.8   # Hohe Energie (Summe = 16)

    # 1) Exaktes Verhältnis ohne Diffusion/Pumpen/Stoffwechsel (clock_threshold=2.0 -> 90 vs. 10 Takte)
    stack_pure = LayerStack(topo, num_layers=2, rng=np.random.default_rng(3))
    env_pure = Environment(
        topo,
        stack_pure,
        alpha=0.0,
        p_max=0.0,
        clock_threshold=2.0,
        beta=0.0,
        mutation_rate=0.0,
        R_init=r_init,
    )
    for _ in range(100):
        env_pure.step()
    assert env_pure.total_ticks[8:].mean() > 8.0 * env_pure.total_ticks[:8].mean()

    # 1b) Max. 1 Rechentakt pro Realitäts-Takt bei clock_threshold=1.0 (R=1.8 -> 100, R=0.2 -> 20)
    stack_cap = LayerStack(topo, num_layers=2, rng=np.random.default_rng(3))
    env_cap = Environment(
        topo,
        stack_cap,
        alpha=0.0,
        p_max=0.0,
        clock_threshold=1.0,
        beta=0.0,
        mutation_rate=0.0,
        R_init=r_init,
    )
    for _ in range(100):
        env_cap.step()
    assert np.all(env_cap.total_ticks[8:] == 100)
    assert np.all(env_cap.total_ticks[:8] == 20)

    # 2) Mit aktiver Diffusion und Stoffwechsel bei moderatem Gradienten
    r_grad = np.linspace(0.2, 1.8, 16)
    r_grad = r_grad * (16.0 / r_grad.sum())
    stack_dyn = LayerStack(topo, num_layers=2, rng=np.random.default_rng(4))
    env_dyn = Environment(
        topo, stack_dyn, alpha=0.02, p_max=0.0, beta=0.01, mutation_rate=0.0, R_init=r_grad
    )
    for _ in range(50):
        env_dyn.step()
    assert env_dyn.total_ticks[8:].sum() > env_dyn.total_ticks[:8].sum()


def test_vertical_stack_coupling_and_persistent_memory_mutation() -> None:
    """Prüft L1.o -> L0 i_up, L0.o -> L1 i_down sowie persistente Memory-Mutationen."""
    topo = Ring1D(4)
    rng = np.random.default_rng(5)
    stack = LayerStack(topo, num_layers=2, autonomous_top=True, num_mods=2, mod_len=4, rng=rng)

    # Programmiere L1 so, dass es bei pc=0 einen SET_ONE-Befehl für L0 erzeugt:
    # L1 führt SET_ONE aus -> L1.o = 1 (AND mit SRC_A=O, SRC_B=O)
    # Wait: Op.SET_ONE=9 -> L1.o wird 1 = encode_instruction(Op.AND, Src.O, 0, Src.O, 0)
    # Besser: L1.o soll encode_instruction(Op.SET_ONE) = 9 werden -> dafür setzen wir L1.o initial auf 9
    # und lassen L1 an pc=0 NOP ausführen (L1.o bleibt 9).
    stack.memory[:] = encode_instruction(Op.NOP)
    stack.o[1] = np.full(4, encode_instruction(Op.SET_ONE), dtype=np.uint16)

    # Takt 1: L0 liest i_up = L1.o (SET_ONE) -> L0.o wird 1.
    # Gleichzeitig liest L1 i_down = L0.o (vorher 0), führt NOP aus -> L1.o bleibt 9.
    i_down_bottom = np.full(4, 42, dtype=np.uint16)
    o0 = stack.step(i_down_bottom=i_down_bottom)
    np.testing.assert_array_equal(o0, np.ones(4, dtype=np.uint16))
    np.testing.assert_array_equal(stack.pc, np.ones(4, dtype=np.uint16))

    # Nun liest L1 an pc=1 i_down (jetzt = 1 von L0) und kopiert i_down via OR(DOWN, DOWN)
    stack.memory[:, 0, 1] = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    stack.step(i_down_bottom=i_down_bottom)
    np.testing.assert_array_equal(stack.o[1], np.ones(4, dtype=np.uint16))

    # Persistente Mutation auf Memory (Rate = 1.0, nur Zellen 0 und 2 aktiv)
    mem_before = stack.memory.copy()
    active_mask = np.array([True, False, True, False], dtype=np.bool_)
    stack.step(
        i_down_bottom=i_down_bottom,
        active_mask=active_mask,
        mutation_rate=1.0,
        rng=rng,
    )
    # Aktive Zellen (0, 2) haben genau 1 Bit-Flip in den unteren 12 Bit erfahren
    for cell in (0, 2):
        diff = mem_before[cell] ^ stack.memory[cell]
        changed_entries = diff[diff != 0]
        assert changed_entries.size == 1
        assert int(changed_entries[0]).bit_count() == 1
        assert changed_entries[0] < 4096
    # Inaktive Zellen (1, 3) sind unverändert
    np.testing.assert_array_equal(mem_before[1], stack.memory[1])
    np.testing.assert_array_equal(mem_before[3], stack.memory[3])
