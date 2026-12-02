"""Automatisierte Tests fuer Experiment 39 (NetResearch x ProveNet K2.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.netresearch_ka_k2 import (
    build_k2_code_histogram,
    load_k2_tuples_csv,
    synthesize_and_verify_k2_model,
    K2TuplesDataset,
)

NETRESEARCH_DIR = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet")
ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_dataset(n_bits: int) -> K2TuplesDataset:
    rng = np.random.default_rng(42 + n_bits)
    n_rows = 4000
    if n_bits == 8:
        codes = rng.integers(0, 256, size=n_rows, dtype=np.int32)
        # Deterministische 4-Bit-Regel auf Bits 0..3 -> 8 Aktionen + Deadzone 0
        b0 = (codes >> 0) & 1
        b1 = (codes >> 1) & 1
        b2 = (codes >> 2) & 1
        b3 = (codes >> 3) & 1
        d_actions = np.where(b3 == 0, 1 + (b0 + 2 * b1 + 4 * b2), 0).astype(np.int32)
    else:
        codes = rng.integers(0, 65536, size=n_rows, dtype=np.int32)
        hi = (codes >> 12) & 1
        mid = (codes >> 7) & 1
        lo = (codes >> 2) & 1
        sgn = (codes >> 15) & 1
        d_actions = np.where(sgn == 0, 1 + hi + 2 * mid + 4 * lo, 0).astype(np.int32)

    sides = (np.arange(n_rows) % 2).astype(np.int32)
    seeds = (np.arange(n_rows) % 2).astype(np.int32)
    sources = ["r6" if (i % 3 == 0) else "reachseq" for i in range(n_rows)]
    hist = build_k2_code_histogram(codes, d_actions, sides, seeds, n_bits=n_bits, sources=sources)
    return K2TuplesDataset(
        name=f"synth_b{n_bits}",
        n_bits=n_bits,
        total_rows=n_rows,
        unique_codes=int(hist.u_codes.size),
        codes=codes,
        d_actions=d_actions,
        sides=sides,
        seeds=seeds,
        sources=sources,
        hist=hist,
    )


def test_k2_bit_tree_synthesis_compile_prove_and_c99(tmp_path: Path) -> None:
    """Prueft Synthese, Compile, formale 4-Theoreme-Verifikation, CSV & C99 fuer b8 und b16."""
    for n_bits, budget in ((8, 12), (16, 16)):
        ds = _make_synthetic_dataset(n_bits)
        csv_path = tmp_path / f"k2_synth_b{n_bits}.csv"
        c_path = tmp_path / f"k2_synth_b{n_bits}.c"

        res = synthesize_and_verify_k2_model(
            dataset=ds,
            max_nodes=budget,
            label=f"synth_b{n_bits}",
            csv_out_path=csv_path,
            c_out_path=c_path,
        )

        assert res["synthesis"]["internal_nodes"] <= budget
        assert res["compile"]["compile_mismatches_65536"] == 0
        assert res["formal_verification"]["all_proved"] is True
        assert res["agreement"]["overall_acc"] > 0.99
        assert res["c99"] is not None
        assert res["c99"]["mismatches"] == 0
        assert res["c99"]["vectors_checked"] == 65536

        if n_bits == 8:
            assert res["formal_verification"]["b8_upper_byte_invariant"] is True
            assert all(
                b in res["formal_verification"]["unused_bits_proved_zero_effect"]
                for b in range(8, 16)
            )

        lines = csv_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 65537
        assert lines[0] == "code,action"
        assert lines[-1].startswith("65535,")

    # Sicherstellen, dass keine Build-Artefakte im Repo-Root liegen bleiben
    assert not list(ROOT.glob("*.o"))
    assert not list(ROOT.glob("*.exe"))


def test_k2_real_k20_tuples_loaders_if_present(tmp_path: Path) -> None:
    """Prueft reale NetResearch K2.0-Tupel (`b16` & `b8`) sowie exportierte 65.536-CSV-Tabellen."""
    b16_csv = NETRESEARCH_DIR / "k2_k20_b16_tuples.csv"
    b8_csv = NETRESEARCH_DIR / "k2_k20_b8_tuples.csv"
    if not b16_csv.exists() or not b8_csv.exists():
        pytest.skip("NetResearch K2.0 tuples not present locally")

    ds_b16 = load_k2_tuples_csv(b16_csv, n_bits=16)
    ds_b8 = load_k2_tuples_csv(b8_csv, n_bits=8)
    assert ds_b16.total_rows == 288000
    assert ds_b8.total_rows == 288000

    res_b8_tiny = synthesize_and_verify_k2_model(
        dataset=ds_b8,
        max_nodes=16,
        label="test_b8_tiny",
        csv_out_path=tmp_path / "test_b8_tiny.csv",
        c_out_path=None,
    )
    assert res_b8_tiny["synthesis"]["internal_nodes"] <= 16
    assert res_b8_tiny["agreement"]["overall_acc"] > 0.90
    assert res_b8_tiny["formal_verification"]["all_proved"] is True
    assert res_b8_tiny["formal_verification"]["b8_upper_byte_invariant"] is True

    # Falls Exp.-39-Tabellen bereits exportiert wurden, Format & Wertebereich pruefen
    for name in ("k2_T_tiny_b16.csv", "k2_T_small_b16.csv", "k2_T_tiny_b8.csv", "k2_T_small_b8.csv"):
        p = ROOT / "experiments" / "brains" / name
        if p.exists():
            lines = p.read_text(encoding="utf-8").splitlines()
            assert len(lines) == 65537
            assert lines[0] == "code,action"
