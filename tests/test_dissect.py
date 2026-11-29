"""Tests für mechanistische Sezierung (Ablation, Pruning, Tick-Trace)."""

import numpy as np

from src.dissect import (
    ablate_cells,
    build_exhaustive_sum2_eq,
    prune_genome_exact,
    run_brain,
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
