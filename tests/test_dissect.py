"""Tests für mechanistische Sezierung (Ablation, Pruning, Tick-Trace)."""

import numpy as np

from src.board_games import select_genome_move
from src.dissect import (
    ablate_cells,
    build_custom_tmaze_batch,
    build_exhaustive_sum2_eq,
    prune_arena_genome_exact,
    prune_genome_exact,
    prune_world_genome_exact,
    rollout_world_trace,
    run_brain,
    run_tmaze_memory_transplant,
    trace_board_evaluation,
    trace_instance,
)
from src.isa import Op, Src, encode_instruction
from src.ladder_tasks import DEFAULT_BASE_TOPO, PopulationEvaluator, sample_ladder_batch


def test_exhaustive_sum2_eq_shape_and_counts() -> None:
    x, y = build_exhaustive_sum2_eq()
    assert x.shape == (6525, 3)
    assert x.dtype == np.uint16
    assert y.shape == (6525,)
    assert y.dtype == np.uint16
    assert int(np.sum(y)) == 225
    # Stichprobe
    match_mask = (x[:, 0].astype(np.int32) + x[:, 1].astype(np.int32)) == x[:, 2].astype(
        np.int32
    )
    assert np.array_equal(y == 1, match_mask)


def test_run_brain_matches_population_evaluator_and_tick_curve() -> None:
    rng = np.random.default_rng(11)
    x_data, y_data = sample_ladder_batch("sum2_eq", 10, rng)
    genome = rng.integers(0, 4096, size=(16, 2, 8), dtype=np.uint16)

    ev = PopulationEvaluator(
        DEFAULT_BASE_TOPO, pop_size=1, batch_size=10, num_layers=1, num_mods=2, mod_len=8
    )
    preds_ev, _ = ev.evaluate(genome[None, ...], x_data, y_data, ticks=8)

    preds_rb, tick_preds = run_brain(
        genome, x_data, ticks=8, record_per_tick_preds=True
    )
    assert tick_preds is not None
    assert tick_preds.shape == (8, 10)
    assert np.array_equal(preds_rb, preds_ev[0])
    assert np.array_equal(tick_preds[-1], preds_rb)


def test_ablate_and_prune_handcrafted_circuit() -> None:
    rng = np.random.default_rng(99)
    # Minimal-Schaltkreis: Zelle 0 liest DOWN; Zelle 15 liest den passenden Nachbarkanal zu Zelle 0
    neighbors_15 = DEFAULT_BASE_TOPO.neighbor_table_6[15]
    src_to_cell0 = 2 + int(np.flatnonzero(neighbors_15 == 0)[0])

    genome = np.zeros((16, 2, 8), dtype=np.uint16)
    # Zelle 0: gibt Bit 0 von down durch
    genome[0, 0, :] = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    # Zelle 15: kopiert Ausgang von Zelle 0
    genome[15, 0, :] = encode_instruction(Op.OR, src_to_cell0, 0, src_to_cell0, 0)

    # Unverbundene Junk-Zelle 7 mit Modul-0-Instruktionen, die Zelle 15 nie sieht (ticks=3)
    genome[7, 0, :] = rng.integers(1, 4096, size=8, dtype=np.uint16)
    # Unbenutztes Modul 1 in Zelle 0 und Zelle 15 ebenfalls mit Junk füllen
    genome[0, 1, :] = rng.integers(1, 4096, size=8, dtype=np.uint16)
    genome[15, 1, :] = rng.integers(1, 4096, size=8, dtype=np.uint16)

    x_data = np.array(
        [[1, 2, 3], [2, 2, 4], [5, 1, 6], [6, 3, 9], [1, 1, 2], [4, 4, 8]],
        dtype=np.uint16,
    )
    y_data = (x_data[:, 0] & np.uint16(1)).astype(np.uint16)

    base_preds, _ = run_brain(genome, x_data, ticks=3)
    assert np.array_equal(base_preds, y_data)

    ablation = ablate_cells(genome, x_data, y_data, ticks=3)
    roles = [str(r["role"]) for r in ablation]
    assert roles[0] == "active_compute"
    assert roles[15] == "active_compute"
    assert roles[7] == "unused"

    pruned, nnz = prune_genome_exact(genome, x_data, cell_roles=roles, ticks=3)
    pruned_preds, _ = run_brain(pruned, x_data, ticks=3)
    assert np.array_equal(pruned_preds, base_preds)
    assert np.all(pruned[7] == 0)
    assert np.all(pruned[0, 1] == 0)
    assert np.all(pruned[15, 1] == 0)
    assert nnz < int(np.count_nonzero(genome))

    tr = trace_instance(pruned, x_data[0], cells=(0, 15), ticks=3)
    assert len(tr) == 3
    assert "o_out" in tr[-1]["cells"][15]


def test_tmaze_dissect_prune_and_transplant() -> None:
    batch6 = build_custom_tmaze_batch((5, 6, 7))
    assert batch6.batch_size == 6
    assert int(np.sum(batch6.cue_values == 1)) == 3
    assert int(np.sum(batch6.cue_values == 255)) == 3

    # Minimal-Programm:
    # Mod 0 (slot 0..7): speichert cue (i_down=255 bei Cell 6? Nein, homogen: überprüfe eigene Zelle/Nachbar ->
    # einfachstes homogenes Verhalten: FORWARD (0) wenn wall_front==0, sonst je nach lsb -> 1 oder 2)
    # Für deterministischen Transplant-Test reicht jedes deterministische 2x8-Genom, bei dem t=0,1 gleich laufen.
    rng = np.random.default_rng(77)
    genome = rng.integers(0, 4096, size=(2, 8), dtype=np.uint16)
    # Setze Slot 0..7 in beiden Modulen deterministisch auf AND(o, o) bzw. NOP? Nein:
    # Mit rng(77) prüfen wir sowohl prune_world_genome_exact als auch all-transplant:
    pruned, nnz = prune_world_genome_exact(genome, batch6, ticks_per_step=3)
    assert nnz <= 16
    for ep_i in range(batch6.batch_size):
        a_orig = [e["action"] for e in rollout_world_trace(genome, batch6, ep_i)]
        a_pruned = [e["action"] for e in rollout_world_trace(pruned, batch6, ep_i)]
        assert a_orig == a_pruned

    # Bei einem reinen T-Maze-Läufer, der bei t=0,1 unabhängig vom Cue gleich zieht:
    straight = np.zeros((2, 8), dtype=np.uint16)
    # Mod 0: kopiere cue (wenn Zelle 6), hier testen wir nur Donor==Recipient bei mode="all" nach t=1
    batch_one = build_custom_tmaze_batch((6,))
    tr_rec_orig = rollout_world_trace(straight, batch_one, ep_idx=0)
    tr_don = rollout_world_trace(straight, batch_one, ep_idx=1)
    if tr_rec_orig[1]["pos_after"] == tr_don[1]["pos_after"]:
        res_all = run_tmaze_memory_transplant(
            straight, start_r=6, transplant_after_step=1, mode="all"
        )
        assert res_all["final_pos"] == tr_don[-1]["pos_after"]


def test_breakthrough_tie_modes_and_arena_prune() -> None:
    # Konstruiere 5x5 Breakthrough-Brett mit freien Bauern auf rf=1 und rf=3
    board = np.zeros((5, 5), dtype=np.int8)
    board[1, 1] = np.int8(1)
    board[3, 3] = np.int8(1)
    board[0, 4] = np.int8(-1)

    uniform_o = np.full(36, 10, dtype=np.uint16)
    mv_first = select_genome_move(
        "breakthrough5", board, 1, uniform_o, tie_mode="first"
    )
    mv_back = select_genome_move(
        "breakthrough5", board, 1, uniform_o, tie_mode="back_first"
    )
    assert mv_first is not None and mv_first[0] == 1
    assert mv_back is not None and mv_back[0] == 3

    rng = np.random.default_rng(12)
    rand_rows = {
        select_genome_move(
            "breakthrough5", board, 1, uniform_o, tie_mode="random", rng=rng
        )[0]  # type: ignore[index]
        for _ in range(30)
    }
    assert rand_rows == {1, 3}

    # Trace & exaktes Arena-Pruning
    rng_g = np.random.default_rng(34)
    genome = rng_g.integers(0, 4096, size=(2, 8), dtype=np.uint16)
    tr = trace_board_evaluation(genome, "breakthrough5", board, 1, ticks_per_move=6)
    assert len(tr) == 6
    assert tr[-1]["o_grid"].shape == (6, 6)  # type: ignore[union-attr]

    states = [(board, 1), (board, -1)]
    pruned, nnz = prune_arena_genome_exact(
        genome, "breakthrough5", states, num_layers=1, ticks_per_move=6
    )
    assert nnz <= 16
    for b, p in states:
        t_orig = trace_board_evaluation(genome, "breakthrough5", b, p, ticks_per_move=6)
        t_pruned = trace_board_evaluation(pruned, "breakthrough5", b, p, ticks_per_move=6)
        mv_o = select_genome_move("breakthrough5", b, p, t_orig[-1]["o_grid"].ravel())  # type: ignore[union-attr]
        mv_p = select_genome_move("breakthrough5", b, p, t_pruned[-1]["o_grid"].ravel())  # type: ignore[union-attr]
        assert mv_o == mv_p
