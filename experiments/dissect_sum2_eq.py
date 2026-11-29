"""Experiment 8: Mechanistische Sezierung von experiments/brains/ladder_L1_het_sum2_eq.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.dissect import (
    ablate_cells,
    build_exhaustive_sum2_eq,
    prune_genome_exact,
    run_brain,
    trace_instance,
)
from src.isa import disassemble_instruction
from src.ladder_tasks import DEFAULT_BASE_TOPO, sample_ladder_batch


def _print_neighbor_map() -> None:
    print("=== HexGrid2D(4, 4) Nachbarschaft (N0..N5) ===", flush=True)
    nt = DEFAULT_BASE_TOPO.neighbor_table_6
    for c in range(DEFAULT_BASE_TOPO.num_cells):
        neigh_str = " ".join(f"N{k}={int(nt[c, k]):2d}" for k in range(6))
        print(f"  Cell {c:2d}: {neigh_str}", flush=True)


def _print_trace(label: str, genome: np.ndarray, row: np.ndarray, cells: tuple[int, ...]) -> None:
    w0, w1, t = int(row[0]), int(row[1]), int(row[2])
    y_true = 1 if w0 + w1 == t else 0
    tr = trace_instance(genome, row, cells=cells, num_layers=1, ticks=12)
    final_pred = int(tr[-1]["cells"][15]["o_out"]) & 1
    print(
        f"\n  Trace [{label}] input=({w0}, {w1}, T={t}) sum={w0 + w1} "
        f"true={y_true} pred={final_pred}",
        flush=True,
    )
    header = "    Tick | " + " | ".join(f"Cell {c:2d} (m:pc instr -> o_out / cond)" for c in cells)
    print(header, flush=True)
    for entry in tr:
        parts = []
        for c in cells:
            ce = entry["cells"][c]
            parts.append(
                f"{ce['mod_in']}:{ce['pc_in']} {str(ce['instr_str']):18s} -> 0x{int(ce['o_out']):04X}/{int(bool(ce['cond_out']))}"
            )
        print(f"    {int(entry['tick']):4d} | " + " | ".join(parts), flush=True)


def main() -> None:
    t0 = time.perf_counter()
    brain_path = _PROJECT_ROOT / "experiments" / "brains" / "ladder_L1_het_sum2_eq.json"
    data = json.loads(brain_path.read_text(encoding="utf-8"))
    genome = np.array(data["genome"], dtype=np.uint16)

    print(
        f"Geladen: {brain_path.name} | mode={data['mode']}, shape={genome.shape}, "
        f"saved Test400={data['test400_acc']:.3f}",
        flush=True,
    )
    _print_neighbor_map()

    # Check 1: Tick-Konvergenz auf Test400 (seed=9999)
    test_rng = np.random.default_rng(9999)
    x_test, y_test = sample_ladder_batch("sum2_eq", 400, test_rng)
    final_t400, tick_preds = run_brain(
        genome, x_test, ticks=12, record_per_tick_preds=True
    )
    assert tick_preds is not None
    print("\n=== Check 1: Tick-Konvergenz (t = 1..12) auf Test400 ===", flush=True)
    for tk in range(12):
        acc_t = float(np.mean(tick_preds[tk] == y_test))
        p1_t = int(np.sum(tick_preds[tk]))
        print(f"  Tick {tk + 1:2d}: Acc={acc_t:.4f} ({int(round(acc_t * 400))}/400, pred1={p1_t}/400)", flush=True)

    # Check 2: Erschöpfende Wahrheitstabelle (6.525 Tripel)
    x_all, y_all = build_exhaustive_sum2_eq()
    preds_all, _ = run_brain(genome, x_all, ticks=12)
    overall_acc = float(np.mean(preds_all == y_all))
    pos_mask = y_all == 1
    neg_mask = y_all == 0
    tpr = float(np.mean(preds_all[pos_mask] == 1))
    tnr = float(np.mean(preds_all[neg_mask] == 0))
    bal_acc = 0.5 * (tpr + tnr)
    print("\n=== Check 2: Erschöpfende Analyse (alle 6.525 Tripel) ===", flush=True)
    print(
        f"  OverallAcc={overall_acc:.4f} ({int(np.sum(preds_all == y_all))}/6525) | "
        f"TPR={tpr:.4f} ({int(np.sum(preds_all[pos_mask] == 1))}/225) | "
        f"TNR={tnr:.4f} ({int(np.sum(preds_all[neg_mask] == 0))}/6300) | "
        f"BalancedAcc={bal_acc:.4f}",
        flush=True,
    )

    diffs = x_all[:, 2].astype(np.int32) - (x_all[:, 0].astype(np.int32) + x_all[:, 1].astype(np.int32))
    print("\n  P(pred=1) nach signiertem Fehler diff = T - (w0 + w1):", flush=True)
    buckets: list[tuple[str, np.ndarray]] = [
        ("diff < -8", diffs < -8),
        *[(f"diff = {d:+2d}", diffs == d) for d in range(-8, 9)],
        ("diff > +8", diffs > 8),
    ]
    for label, bmask in buckets:
        n_b = int(np.sum(bmask))
        p1_b = int(np.sum(preds_all[bmask] == 1))
        rate_b = p1_b / n_b if n_b > 0 else 0.0
        even_b = bmask & ((diffs & 1) == 0)
        odd_b = bmask & ((diffs & 1) != 0)
        extra = ""
        if label in ("diff < -8", "diff > +8"):
            n_e, n_o = int(np.sum(even_b)), int(np.sum(odd_b))
            r_e = float(np.mean(preds_all[even_b] == 1)) if n_e else 0.0
            r_o = float(np.mean(preds_all[odd_b] == 1)) if n_o else 0.0
            extra = f" | even={r_e:.3f} (n={n_e}), odd={r_o:.3f} (n={n_o})"
        print(f"    {label:10s}: P(pred=1)={rate_b:.3f} ({p1_b:4d}/{n_b:4d}){extra}", flush=True)

    fn_idx = np.flatnonzero((y_all == 1) & (preds_all == 0))
    fp_idx = np.flatnonzero((y_all == 0) & (preds_all == 1))
    print(f"\n  False Negatives (T == w0+w1, pred=0): {fn_idx.size} Fälle", flush=True)
    for idx in fn_idx[:15]:
        w0, w1, t = [int(v) for v in x_all[idx]]
        print(f"    ({w0:2d}, {w1:2d}, T={t:2d}) [sum={w0+w1:2d}, lsb_sum={(w0+w1)&1}]", flush=True)

    print(f"\n  False Positives (T != w0+w1, pred=1): {fp_idx.size} Fälle (Beispiele):", flush=True)
    for idx in fp_idx[:15]:
        w0, w1, t = [int(v) for v in x_all[idx]]
        print(f"    ({w0:2d}, {w1:2d}, T={t:2d}) [sum={w0+w1:2d}, diff={t-(w0+w1):+3d}]", flush=True)

    # Check 3: 16-Zellen Knockout & Silence-Läsion
    ablation = ablate_cells(genome, x_test, y_test, num_layers=1, ticks=12)
    roles = [str(r["role"]) for r in ablation]
    print("\n=== Check 3: 16-Zellen Knockout & Silence-Läsion (auf Test400) ===", flush=True)
    print("  Cell | Role           | o_init | NOP_Acc | NOP_Diff% | Sil_Acc | Sil_Diff%", flush=True)
    print("  " + "-" * 73, flush=True)
    for r in ablation:
        print(
            f"  {int(r['cell']):4d} | {str(r['role']):14s} | 0x{int(r['o_init']):04X} | "
            f"{float(r['nop_acc']):7.4f} | {100.0 * float(r['nop_diff']):8.2f}% | "
            f"{float(r['sil_acc']):7.4f} | {100.0 * float(r['sil_diff']):8.2f}%",
            flush=True,
        )

    unused_cells = tuple(int(r["cell"]) for r in ablation if r["role"] == "unused")
    if unused_cells:
        sil_unused_preds, _ = run_brain(genome, x_all, ticks=12, silenced_cells=unused_cells)
        diff_unused_all = float(np.mean(sil_unused_preds != preds_all))
        print(
            f"  Verifikation auf 6.525 Tripeln (alle unused Zellen {unused_cells} stumm): "
            f"Diff={diff_unused_all:.6f}",
            flush=True,
        )

    # Check 4: Exaktes Befehls-Pruning auf allen 6.525 Tripeln
    t_prune = time.perf_counter()
    pruned, nnz = prune_genome_exact(genome, x_all, cell_roles=roles, num_layers=1, ticks=12)
    pruned_preds_all, _ = run_brain(pruned, x_all, ticks=12)
    assert np.array_equal(pruned_preds_all, preds_all)
    pruned_path = _PROJECT_ROOT / "experiments" / "brains" / "ladder_L1_het_sum2_eq_pruned.json"
    pruned_path.write_text(
        json.dumps(
            {
                "source": brain_path.name,
                "remaining_non_nop": nnz,
                "total_slots": int(genome.size),
                "cell_roles": roles,
                "exhaustive_acc": overall_acc,
                "exhaustive_tpr": tpr,
                "exhaustive_tnr": tnr,
                "genome": pruned.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\n=== Check 4: Exaktes Pruning auf 6.525 Tripeln ({time.perf_counter() - t_prune:.2f}s) ===",
        flush=True,
    )
    print(f"  Verbleibende Nicht-NOP-Befehle: {nnz} / {genome.size} (gespeichert: {pruned_path.name})", flush=True)

    active_cells = tuple(c for c in range(16) if np.any(pruned[c] != 0))
    for c in range(16):
        if np.any(pruned[c] != 0):
            print(f"\n  Zelle {c:2d} [{roles[c]}, o_init=0x{int(ablation[c]['o_init']):04X}]:", flush=True)
            for m in range(2):
                line = " | ".join(
                    disassemble_instruction(int(pruned[c, m, p])) for p in range(8)
                )
                print(f"    Mod {m}: {line}", flush=True)
        elif roles[c] == "const_anchor":
            nt = DEFAULT_BASE_TOPO.neighbor_table_6[c]
            print(
                f"\n  Zelle {c:2d} [const_anchor, o_init=0x{int(ablation[c]['o_init']):04X}] "
                f"Nachbarn={[int(v) for v in nt]}",
                flush=True,
            )

    # Check 5: Taktweiser Ausführungs-Trace auf den aktiven Rechenzellen
    print("\n=== Check 5: Kausaler Tick-Trace ===", flush=True)
    trace_cells = active_cells if active_cells else (0, 1, 2, 15)
    _print_trace("Solved Pos", pruned, np.array([5, 8, 13], dtype=np.uint16), trace_cells)
    _print_trace("Solved Neg", pruned, np.array([5, 8, 15], dtype=np.uint16), trace_cells)
    if fn_idx.size > 0:
        _print_trace("False Neg", pruned, x_all[int(fn_idx[0])], trace_cells)
    if fp_idx.size > 0:
        _print_trace("False Pos", pruned, x_all[int(fp_idx[0])], trace_cells)

    print(f"\nGesamtdauer Sezierung: {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
