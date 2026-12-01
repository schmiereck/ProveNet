"""Tests für Experiment 30: NetResearch x ProveNet Kopplung Stufe A (K-A)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.netresearch_ka import (
    KAParams,
    compile_ka_to_provenet_genome,
    eval_ka_integer_spec,
    evaluate_ka_provenet_all_65536,
    export_ka_c99_and_verify,
    load_ka_csv,
    synthesize_ka_params_side0,
    verify_ka_provenet_formal,
)


def test_ka_provenet_compiler_matches_spec_all_65536() -> None:
    """Der kompilierte 12-Bit Ring1D(4)-Kern stimmt über alle 65.536 Codes bit-exakt."""
    params = KAParams()
    genome, ticks = compile_ka_to_provenet_genome(params)
    assert genome.shape[0] == 4
    assert genome.shape[1] == 1
    assert ticks > 0

    all_codes = np.arange(65536, dtype=np.uint16)
    expected = eval_ka_integer_spec(all_codes, params)
    actual = evaluate_ka_provenet_all_65536(genome, ticks)

    mismatches = int(np.sum(actual != expected))
    assert mismatches == 0
    assert int(actual.min()) >= 0
    assert int(actual.max()) <= 8
    assert int(actual[0xFFFF]) == params.oov_action


def test_ka_provenet_formal_proofs_all_proved() -> None:
    """Alle 4 formalen Theoreme werden über dem kompilierten 12-Bit Ring1D(4)-Kern PROVED."""
    params = KAParams()
    genome, ticks = compile_ka_to_provenet_genome(params)
    res = verify_ka_provenet_formal(genome, ticks, params)

    assert res["all_proved"] is True
    for key in (
        "valid_action_range",
        "oov_safe_recovery",
        "strict_metric_contraction",
        "exact_geometry_65536",
    ):
        assert res["theorems"][key]["status"] == "PROVED"


def test_ka_c99_export_bit_exact_all_65536(tmp_path: Path) -> None:
    """Bare-Metal C99-Export kompiliert warnungsfrei und liefert 0/65536 Fehler."""
    params = KAParams()
    genome, ticks = compile_ka_to_provenet_genome(params)
    table = evaluate_ka_provenet_all_65536(genome, ticks)

    out_c = tmp_path / "ka_arm_provenet.c"
    c_res = export_ka_c99_and_verify(genome, ticks, table, out_c)
    assert out_c.exists()
    assert c_res["mismatches"] == 0
    assert c_res["exhaustive_range_checked"] == 65536


def test_ka_side0_synthesis_generalizes_blind_to_side1() -> None:
    """Streng nur aus side=0 synthetisiert -> blinde Generalisierung auf side=1."""
    train_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\arm_codes_train.csv")
    test_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\arm_codes_test.csv")
    if not train_csv.exists() or not test_csv.exists():
        pytest.skip("NetResearch K-A CSVs nicht lokal vorhanden")

    synth = synthesize_ka_params_side0(train_csv)
    params = synth["params"]
    lut_side0 = synth["lut_side0"]
    genome, ticks = compile_ka_to_provenet_genome(params)
    table = evaluate_ka_provenet_all_65536(genome, ticks)

    t_codes, t_actions, t_sides = load_ka_csv(test_csv)
    m0 = t_sides == 0
    m1 = t_sides == 1

    pred_prov = table[t_codes]
    pred_lut = lut_side0[t_codes]

    acc_prov_s0 = float(np.mean(pred_prov[m0] == t_actions[m0]))
    acc_prov_s1 = float(np.mean(pred_prov[m1] == t_actions[m1]))
    acc_lut_s1 = float(np.mean(pred_lut[m1] == t_actions[m1]))

    p1 = pred_prov[m1]
    t1 = t_actions[m1]
    diff1 = np.abs(p1 - t1)
    circ1 = np.minimum(diff1, 8 - diff1)
    near1_s1 = float(np.mean((p1 == t1) | ((p1 >= 1) & (t1 >= 1) & (circ1 <= 1))))

    assert acc_prov_s0 >= 0.78
    assert acc_prov_s1 >= 0.65
    assert acc_prov_s1 > acc_lut_s1 + 0.40
    assert near1_s1 >= 0.90
