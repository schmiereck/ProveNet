"""Unit-Tests für Experiment 32 (NetResearch x ProveNet K-A v1: Erfahrungssynthese ohne Experten)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.netresearch_ka_v1 import (
    build_empirical_transition_model,
    evaluate_policy_in_mdp,
    load_ka_v1_transitions_csv,
    synthesize_ka_v1_params,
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
