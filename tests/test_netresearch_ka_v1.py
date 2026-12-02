"""Unit-Tests für Experiment 32 (NetResearch x ProveNet K-A v1: Erfahrungssynthese ohne Experten)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.netresearch_ka_v1 import (
    build_empirical_transition_model,
    evaluate_policy_in_mdp,
    load_ka_v1_transitions_csv,
    load_ka_v2_transitions_csv,
    load_ka_v3_transitions_csv,
    synthesize_ka_v1_params,
    synthesize_ka_v2_params,
)


def _make_synthetic_transitions(n_rows: int = 800) -> np.ndarray:
    """Erzeugt deterministisch-stochastische Übergangsdaten ohne Expertenetiketten."""
    rng = np.random.default_rng(3201)
    # Wahrer Zielattraktor auf (hr=5, hc=7) bei cube=(7,7)
    delta_rc = {
        0: (0, 0),
        1: (-2, 0),
        2: (-1, -1),
        3: (0, -2),
        4: (1, -1),
        5: (2, 0),
        6: (1, 1),
        7: (0, 2),
        8: (-1, 1),
    }
    rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    for ep in range(n_rows // 8):
        side = ep & 1
        hr = int(rng.integers(0, 16))
        hc = int(rng.integers(0, 16)) if side == 0 else int(rng.integers(0, 8))
        for t in range(8):
            act = int(rng.integers(0, 9))
            dr, dc = delta_rc[act]
            nhr = max(0, min(15, hr + dr))
            nhc = max(0, min(15, hc + dc))
            code = hc | (hr << 4) | (7 << 8) | (7 << 12)
            ncode = nhc | (nhr << 4) | (7 << 8) | (7 << 12)
            near = 1 if (abs(nhr - 5) <= 1 and abs(nhc - 7) <= 1) else 0
            rows.append((1, t, side, code, act, ncode, near, near))
            hr, hc = nhr, nhc
    return np.asarray(rows, dtype=np.int64)


def test_ka_v1_empirical_mdp_synthetic_recovery() -> None:
    arr = _make_synthetic_transitions(1200)
    mdp = build_empirical_transition_model(arr)
    assert mdp["med_dr"][1] == -2 and mdp["med_dc"][1] == 0
    assert mdp["med_dr"][3] == 0 and mdp["med_dc"][3] == -2
    res = synthesize_ka_v1_params(arr, label="synthetic_v1")
    assert res["compiler_mismatches"] == 0
    assert res["formal_verification"]["all_proved"] is True
    assert res["mdp_metrics"]["terminal_side0"] > 0.90
    assert res["mdp_metrics"]["terminal_side1"] > 0.90


def test_ka_v1_truth_table_csv_schema_and_real_if_present(tmp_path: Path) -> None:
    from src.netresearch_ka import export_ka_truth_table_csv

    arr = _make_synthetic_transitions(600)
    res = synthesize_ka_v1_params(arr, label="schema_check")
    csv_p = tmp_path / "ka_truth_table_test.csv"
    export_ka_truth_table_csv(res["table"], csv_p)
    with csv_p.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 65536
    assert int(rows[0]["code"]) == 0
    assert int(rows[-1]["code"]) == 65535
    assert all(0 <= int(r["action"]) <= 8 for r in rows)

    real_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\ka_v1_transitions.csv")
    if real_csv.exists():
        real_arr = load_ka_v1_transitions_csv(real_csv)
        rep_a = synthesize_ka_v1_params(real_arr[real_arr[:, 0] == 1], label="real_v1a")
        assert rep_a["compiler_mismatches"] == 0
        assert rep_a["formal_verification"]["all_proved"] is True
        assert rep_a["mdp_metrics"]["terminal_side0"] > 0.90
        assert rep_a["mdp_metrics"]["terminal_side1"] > 0.90
        assert evaluate_policy_in_mdp(np.zeros(257, dtype=np.int32), build_empirical_transition_model(real_arr))["terminal_bal"] < 0.5


def test_ka_v2_residual_synthesis_contraction_proved_and_c99(tmp_path: Path) -> None:
    from src.netresearch_ka import (
        KAParams,
        compile_ka_to_provenet_genome,
        eval_ka_integer_spec,
        evaluate_ka_provenet_all_65536,
        export_ka_c99_and_verify,
        verify_ka_provenet_formal,
    )

    # 1) Explizite kontraktions-erhaltende Patches -> Bit-exakt, 4/4 PROVED, C99 0/65536
    base_p = KAParams(t1=7, s1=0, t2=11, s2=0, r_off=-5, c_off=1, kx=1, ky=1, dead_l1=2, oov_action=5)
    c1 = (7 << 12) | (7 << 8) | (9 << 4) | 6
    c2 = (7 << 12) | (7 << 8) | (2 << 4) | 7
    patches = {c1: 8, c2: 6}
    genome, ticks = compile_ka_to_provenet_genome(base_p, residual_patches=patches)
    all_codes = np.arange(65536, dtype=np.uint16)
    spec_tbl = eval_ka_integer_spec(all_codes, base_p, residual_patches=patches)
    net_tbl = evaluate_ka_provenet_all_65536(genome, ticks)
    assert int(np.count_nonzero(net_tbl != spec_tbl)) == 0
    assert int(net_tbl[c1]) == 8
    assert int(net_tbl[c2]) == 6

    proofs = verify_ka_provenet_formal(genome, ticks, base_p, residual_patches=patches)
    assert proofs["all_proved"] is True
    for name, info in proofs["theorems"].items():
        assert info["status"] == "PROVED", f"{name}: {info}"

    c99_rep = export_ka_c99_and_verify(genome, ticks, net_tbl, tmp_path / "ka_v2_test.c")
    assert c99_rep["mismatches"] == 0
    assert not list(Path(".").glob("*.o"))
    assert not list(Path(".").glob("*.exe"))

    # 2) Residual-Synthese auf synthetischem Datensatz mit lokalisiertem Ziel
    arr = _make_synthetic_transitions(800)
    res_v2 = synthesize_ka_v2_params(arr, label="syn_v2", min_n=10, margin=0.01)
    assert res_v2["compiler_mismatches"] == 0
    assert res_v2["formal_verification"]["all_proved"] is True
    assert res_v2["mdp_metrics_h10"]["terminal_side0"] > 0.85
    assert res_v2["mdp_metrics_h10"]["terminal_side1"] > 0.85

    # 3) Wenn ka_v2_transitions.csv vorhanden, pruefe beide Schreiber-Loader (128.000 Zeilen)
    v2_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\ka_v2_transitions.csv")
    if v2_csv.exists():
        arr_enc, seeds_enc = load_ka_v2_transitions_csv(v2_csv, writer="enc")
        arr_long, seeds_long = load_ka_v2_transitions_csv(v2_csv, writer="long")
        assert arr_enc.shape == (128000, 8)
        assert arr_long.shape == (128000, 8)
        assert set(np.unique(seeds_enc).tolist()) == {0, 1}
        assert set(np.unique(seeds_long).tolist()) == {0, 1}


def test_ka_v3_ctx_compiler_formal_proofs_and_c99(tmp_path: Path) -> None:
    from src.netresearch_ka import (
        KAParams,
        compile_ka_ctx_to_provenet_genome,
        eval_ka_ctx_integer_spec,
        evaluate_ka_provenet_all_65536,
        export_ka_c99_and_verify,
        verify_ka_ctx_provenet_formal,
    )

    p = KAParams(t1=7, s1=0, t2=11, s2=0, r_off=-5, c_off=1, kx=1, ky=1, dead_l1=2, oov_action=5)
    cur_p = {0x96: 8, 0x27: 6}
    # (4,7)=0x47: bei dir=(0,0) -> mbin=4 (Aktion 0 bleiben); bei dir=(+1,+1) -> mbin=8 (Aktion 6 weiter)
    mot_p = {(8 << 8) | 0x47: 6, (0 << 8) | 0x58: 2}

    genome, ticks = compile_ka_ctx_to_provenet_genome(p, cur_patches=cur_p, motion_patches=mot_p)
    all_codes = np.arange(65536, dtype=np.uint16)
    spec_tbl = eval_ka_ctx_integer_spec(all_codes, p, cur_patches=cur_p, motion_patches=mot_p)
    net_tbl = evaluate_ka_provenet_all_65536(genome, ticks)
    assert int(np.count_nonzero(net_tbl != spec_tbl)) == 0
    assert int(net_tbl[0x4747]) == 0
    assert int(net_tbl[0x3647]) == 6
    assert int(net_tbl[0x6958]) == 2
    assert int(net_tbl[0xFFFF]) == 5

    proofs = verify_ka_ctx_provenet_formal(genome, ticks, p, cur_patches=cur_p, motion_patches=mot_p)
    assert proofs["all_proved"] is True
    for name, info in proofs["theorems"].items():
        assert info["status"] == "PROVED", f"{name}: {info}"

    c99_rep = export_ka_c99_and_verify(genome, ticks, net_tbl, tmp_path / "ka_v3_test.c")
    assert c99_rep["mismatches"] == 0
    assert not list(Path(".").glob("*.o"))
    assert not list(Path(".").glob("*.exe"))

    v3_csv = Path(r"C:\Users\thomas\Projekte\NetResearch\results\provenet\ka_v3_transitions.csv")
    if v3_csv.exists():
        arr_v3, seeds_v3 = load_ka_v3_transitions_csv(v3_csv)
        assert arr_v3.shape == (128000, 8)
        assert len(np.unique(arr_v3[:, 3])) == 6105
        assert set(np.unique(seeds_v3).tolist()) == {0, 1}
