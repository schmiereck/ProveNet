"""Experiment 32: NetResearch x ProveNet K-A v1 — Modellbasierte Synthese aus eigener Erfahrung."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.netresearch_ka import (
    KAParams,
    compile_ka_to_provenet_genome,
    eval_ka_integer_spec,
    evaluate_ka_provenet_all_65536,
    verify_ka_provenet_formal,
)

# Kompaktes State-Mapping: 0..255 = sichtbare Hand bei Würfel (7,7); 256 = 0xFFFF OOV
_NUM_STATES = 257
_OOV_STATE = 256
_CODES_257 = np.asarray(
    [((7 << 12) | (7 << 8) | s) for s in range(256)] + [0xFFFF],
    dtype=np.uint16,
)


def _code_to_state(code: int) -> int:
    return _OOV_STATE if int(code) == 0xFFFF else (int(code) & 0xFF)


def load_ka_v1_transitions_csv(path: Path) -> np.ndarray:
    """Lädt `ka_v1_transitions.csv` -> `(N, 8)` Int64-Array `(day, t, side, code, action, next_code, near_next, success_end)`."""
    rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(
                (
                    int(row["day"]),
                    int(row["t"]),
                    int(row["side"]),
                    int(row["code"]),
                    int(row["action"]),
                    int(row["next_code"]),
                    int(row["near_next"]),
                    int(row["success_end"]),
                )
            )
    return np.asarray(rows, dtype=np.int64)


def build_empirical_transition_model(
    arr: np.ndarray,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Erstellt ein geglättetes Übergangs- & Zielmodell `(P, R)` rein aus eigener Erfahrung."""
    data = np.asarray(arr, dtype=np.int64)
    cnt: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    near_sum: dict[tuple[int, int], int] = defaultdict(int)
    tot_sa: dict[tuple[int, int], int] = defaultdict(int)
    near_state_sum = np.zeros(_NUM_STATES, dtype=np.float64)
    near_state_cnt = np.zeros(_NUM_STATES, dtype=np.float64)
    init_side = [np.zeros(_NUM_STATES, dtype=np.float64), np.zeros(_NUM_STATES, dtype=np.float64)]
    dr_a: dict[int, list[int]] = defaultdict(list)
    dc_a: dict[int, list[int]] = defaultdict(list)

    for row in data:
        _day, t, side, code, act, next_code, near_next, _succ = [int(v) for v in row]
        s = _code_to_state(code)
        ns = _code_to_state(next_code)
        cnt[(s, act)][ns] += 1
        near_sum[(s, act)] += near_next
        tot_sa[(s, act)] += 1
        near_state_sum[ns] += float(near_next)
        near_state_cnt[ns] += 1.0
        if t == 0 and side in (0, 1):
            init_side[side][s] += 1.0
        if s < 256 and ns < 256:
            dr_a[act].append((ns >> 4) - (s >> 4))
            dc_a[act].append((ns & 0xF) - (s & 0xF))

    for sd in (0, 1):
        s_sum = float(init_side[sd].sum())
        if s_sum > 0.0:
            init_side[sd] /= s_sum
        else:
            init_side[sd][:] = 1.0 / float(_NUM_STATES)
    init_bal = 0.5 * init_side[0] + 0.5 * init_side[1]

    p_near_s = np.where(
        near_state_cnt > 0.0,
        near_state_sum / np.maximum(1.0, near_state_cnt),
        0.0,
    )
    med_dr = {
        a: int(round(float(np.median(dr_a[a])))) if dr_a[a] else 0 for a in range(9)
    }
    med_dc = {
        a: int(round(float(np.median(dc_a[a])))) if dc_a[a] else 0 for a in range(9)
    }

    p_mat = np.zeros((_NUM_STATES, 9, _NUM_STATES), dtype=np.float64)
    r_mat = np.zeros((_NUM_STATES, 9), dtype=np.float64)
    for s in range(_NUM_STATES):
        for a in range(9):
            n = tot_sa.get((s, a), 0)
            if s < 256:
                r0, c0 = s >> 4, s & 0xF
                nr = max(0, min(15, r0 + med_dr[a]))
                nc = max(0, min(15, c0 + med_dc[a]))
                ns_bk = (nr << 4) | nc
                r_bk = float(p_near_s[ns_bk])
            else:
                ns_bk = _OOV_STATE
                r_bk = 0.0

            if n > 0:
                r_mat[s, a] = (float(near_sum[(s, a)]) + alpha * r_bk) / (float(n) + alpha)
                for ns, c_ns in cnt[(s, a)].items():
                    p_mat[s, a, ns] += float(c_ns) / (float(n) + alpha)
                p_mat[s, a, ns_bk] += alpha / (float(n) + alpha)
            else:
                p_mat[s, a, ns_bk] = 1.0
                r_mat[s, a] = r_bk

    return {
        "P": p_mat,
        "R": r_mat,
        "init_side0": init_side[0],
        "init_side1": init_side[1],
        "init_bal": init_bal,
        "med_dr": med_dr,
        "med_dc": med_dc,
        "transitions": int(len(data)),
    }


def evaluate_policy_in_mdp(
    pi_257: np.ndarray,
    mdp: dict[str, Any],
    horizon: int = 10,
    gamma: float = 0.88,
) -> dict[str, float]:
    """Berechnet die exakte geschlossene Zielerreichung einer deterministischen Policy in `M_hat`."""
    pi = np.asarray(pi_257, dtype=np.int32).ravel()
    idx = np.arange(_NUM_STATES)
    p_pi = mdp["P"][idx, pi]
    r_pi = mdp["R"][idx, pi]

    def _roll(init_dist: np.ndarray) -> tuple[float, float]:
        dist = init_dist.copy()
        disc = 0.0
        w_sum = 0.0
        g = 1.0
        last_r = 0.0
        for _ in range(horizon):
            last_r = float(dist @ r_pi)
            disc += g * last_r
            w_sum += g
            g *= gamma
            dist = dist @ p_pi
        return last_r, disc / max(1e-12, w_sum)

    term_bal, disc_bal = _roll(mdp["init_bal"])
    term_s0, disc_s0 = _roll(mdp["init_side0"])
    term_s1, disc_s1 = _roll(mdp["init_side1"])
    return {
        "objective": 0.55 * term_bal + 0.45 * disc_bal,
        "terminal_bal": term_bal,
        "terminal_side0": term_s0,
        "terminal_side1": term_s1,
        "disc_bal": disc_bal,
        "disc_side0": disc_s0,
        "disc_side1": disc_s1,
    }


def synthesize_ka_v1_params(arr: np.ndarray, label: str = "v1") -> dict[str, Any]:
    """Synthetisiert ein bewiesenes `KAParams` + `Ring1D(4)` Genom strikt ohne Expertenetiketten."""
    mdp = build_empirical_transition_model(arr, alpha=1.0)

    warp_cands = [
        (7, 0, 11, 0),
        (7, 1, 11, 2),
        (7, 1, 11, 3),
        (5, 1, 11, 2),
        (7, 1, 9, 2),
        (9, 1, 13, 2),
    ]
    candidates: list[tuple[float, KAParams]] = []
    for t1, s1, t2, s2 in warp_cands:
        for r_off in range(-7, -2):
            for c_off in range(-1, 3):
                for kx, ky in ((1, 1), (4, 5), (5, 4), (4, 3), (3, 4)):
                    step_dead = max(1, kx // 2)
                    for dead in range(0, 6 * kx + 1, step_dead):
                        cand = KAParams(
                            t1=t1, s1=s1, t2=t2, s2=s2,
                            r_off=r_off, c_off=c_off, kx=kx, ky=ky, dead_l1=dead,
                            oov_action=5,
                        )
                        metrics = evaluate_policy_in_mdp(
                            eval_ka_integer_spec(_CODES_257, cand), mdp
                        )
                        candidates.append((metrics["objective"], cand))

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_obj = -1.0
    best_params = candidates[0][1]
    best_metrics: dict[str, float] = {}
    for _base_obj, base_cand in candidates[:20]:
        for oov_a in range(1, 9):
            cand = KAParams(
                t1=base_cand.t1,
                s1=base_cand.s1,
                t2=base_cand.t2,
                s2=base_cand.s2,
                r_off=base_cand.r_off,
                c_off=base_cand.c_off,
                kx=base_cand.kx,
                ky=base_cand.ky,
                dead_l1=base_cand.dead_l1,
                oov_action=oov_a,
            )
            m = evaluate_policy_in_mdp(eval_ka_integer_spec(_CODES_257, cand), mdp)
            if m["objective"] > best_obj:
                best_obj = m["objective"]
                best_params = cand
                best_metrics = m

    # Vergleich mit v0-Parametern im selben Erfahrungsmodell M_hat
    v0_params = KAParams(t1=7, s1=1, t2=11, s2=2, r_off=-5, c_off=1, kx=4, ky=5, dead_l1=28, oov_action=5)
    v0_metrics = evaluate_policy_in_mdp(eval_ka_integer_spec(_CODES_257, v0_params), mdp)

    # Kompilieren nach 12-Bit Ring1D(4) ProveNet + 65.536-Verifikation + 4/4 formale Beweise
    genome, ticks = compile_ka_to_provenet_genome(best_params)
    all_codes = np.arange(65536, dtype=np.uint16)
    spec_table = eval_ka_integer_spec(all_codes, best_params)
    net_table = evaluate_ka_provenet_all_65536(genome, ticks)
    compiler_mismatches = int(np.count_nonzero(net_table != spec_table))
    proofs = verify_ka_provenet_formal(genome, ticks, best_params)

    return {
        "label": label,
        "transitions": mdp["transitions"],
        "med_dr": {str(k): v for k, v in mdp["med_dr"].items()},
        "med_dc": {str(k): v for k, v in mdp["med_dc"].items()},
        "params": best_params,
        "mdp_metrics": best_metrics,
        "v0_mdp_metrics": v0_metrics,
        "genome": genome,
        "ticks": int(ticks),
        "table": net_table,
        "compiler_mismatches": compiler_mismatches,
        "formal_verification": proofs,
    }


def save_ka_v1_summary_json(summary: dict[str, Any], out_path: Path) -> None:
    """Speichert Experiment-32-Bericht als JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Experiment 37: K-A v2 — Synthese direkt auf geschriebenen Codes (enc & long)
# ---------------------------------------------------------------------------


def load_ka_v2_transitions_csv(path: Path, writer: str = "enc") -> tuple[np.ndarray, np.ndarray]:
    """Lädt `ka_v2_transitions.csv` für Schreiber `'enc'` oder `'long'` -> `(arr[N, 8], seeds[N])`."""
    if writer not in ("enc", "long"):
        raise ValueError(f"Unsupported writer '{writer}'; expected 'enc' or 'long'")
    code_col = f"code_{writer}"
    next_col = f"next_code_{writer}"
    rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    seeds: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            seeds.append(int(row["seed"]))
            rows.append(
                (
                    int(row["day"]),
                    int(row["t"]),
                    int(row["side"]),
                    int(row[code_col]),
                    int(row["action"]),
                    int(row[next_col]),
                    int(row["near_next"]),
                    int(row["success_end"]),
                )
            )
    return np.asarray(rows, dtype=np.int64), np.asarray(seeds, dtype=np.int64)


def _warp_scalar(v: int, params: KAParams) -> int:
    u = 2 * int(v) - 15
    a = abs(u)
    w = a + params.s1 * max(0, a - params.t1) + params.s2 * max(0, a - params.t2)
    return w if u >= 0 else -w


def _respects_contraction(state: int, action: int, params: KAParams) -> bool:
    """True gdw. `(state, action)` Theorem 3 (`strict_metric_contraction`) strikt erfüllt."""
    if action == 0:
        return True
    hr, hc = int(state) >> 4, int(state) & 0xF
    ux = _warp_scalar(hr, params) - (_warp_scalar(7, params) + params.r_off)
    uy = _warp_scalar(hc, params) - (_warp_scalar(7, params) + params.c_off)
    if action in (8, 1, 2) and not (ux > 0):
        return False
    if action in (4, 5, 6) and not (ux < 0):
        return False
    if action in (2, 3, 4) and not (uy > 0):
        return False
    if action in (6, 7, 8) and not (uy < 0):
        return False
    return True


def fit_contraction_preserving_patches(
    arr: np.ndarray,
    mdp: dict[str, Any],
    params: KAParams,
    min_n: int = 60,
    margin: float = 0.025,
    gamma: float = 0.88,
    stay_near_thresh: float = 0.98,
) -> tuple[np.ndarray, dict[int, int]]:
    """Bestimmt kontraktions-erhaltende Residual-Patches `code -> action` aus dem Erfahrungs-MDP."""
    cnt_sa = np.zeros((_NUM_STATES, 9), dtype=np.int64)
    near_sa = np.zeros((_NUM_STATES, 9), dtype=np.int64)
    for row in arr:
        s = _code_to_state(int(row[3]))
        a = int(row[4])
        cnt_sa[s, a] += 1
        near_sa[s, a] += int(row[6])

    pi_base = eval_ka_integer_spec(_CODES_257, params)
    p_mat, r_mat = mdp["P"], mdp["R"]
    pi = pi_base.copy()
    idx = np.arange(_NUM_STATES)

    for _ in range(10):
        p_pi = p_mat[idx, pi]
        r_pi = r_mat[idx, pi]
        v_vec = np.zeros(_NUM_STATES, dtype=np.float64)
        for _sw in range(150):
            v_vec = r_pi + gamma * (p_pi @ v_vec)
        q_mat = r_mat + gamma * np.einsum("san,n->sa", p_mat, v_vec)

        new_pi = pi.copy()
        for s in range(256):
            a0 = int(pi_base[s])
            cands = [a0]
            if a0 != 0:
                prev_a = 8 if a0 == 1 else a0 - 1
                next_a = 1 if a0 == 8 else a0 + 1
                for cand_a in (prev_a, next_a):
                    if _respects_contraction(s, cand_a, params):
                        cands.append(cand_a)
                c0 = int(cnt_sa[s, 0])
                if c0 >= 20 and (float(near_sa[s, 0]) / float(c0)) >= stay_near_thresh:
                    cands.append(0)
            else:
                for cand_a in range(1, 9):
                    if _respects_contraction(s, cand_a, params):
                        cands.append(cand_a)

            best_a = a0
            best_q = float(q_mat[s, a0])
            for cand_a in cands:
                if cand_a != a0 and int(cnt_sa[s, cand_a]) >= min_n and float(q_mat[s, cand_a]) > best_q + margin:
                    best_q = float(q_mat[s, cand_a])
                    best_a = cand_a
            new_pi[s] = best_a

        if np.array_equal(new_pi, pi):
            break
        pi = new_pi

    patches = {int(_CODES_257[s]): int(pi[s]) for s in range(256) if int(pi[s]) != int(pi_base[s])}
    return pi, patches


def synthesize_ka_v2_params(
    arr: np.ndarray,
    label: str = "v2",
    min_n: int = 60,
    margin: float = 0.025,
    gamma: float = 0.88,
) -> dict[str, Any]:
    """Synthetisiert ein kontraktions-bewiesenes `KAParams` + Residual-Patches Programm für geschriebene Codes."""
    mdp = build_empirical_transition_model(arr, alpha=1.0)

    warp_cands = [
        (7, 0, 11, 0),
        (7, 1, 11, 2),
        (7, 1, 11, 3),
        (5, 1, 11, 2),
        (7, 1, 9, 2),
        (9, 1, 13, 2),
    ]
    candidates: list[tuple[float, KAParams]] = []
    for t1, s1, t2, s2 in warp_cands:
        for r_off in range(-7, -2):
            for c_off in range(-1, 3):
                for kx, ky in ((1, 1), (4, 5), (5, 4), (4, 3), (3, 4)):
                    step_dead = max(1, kx // 2)
                    for dead in range(0, 6 * kx + 1, step_dead):
                        cand = KAParams(
                            t1=t1, s1=s1, t2=t2, s2=s2,
                            r_off=r_off, c_off=c_off, kx=kx, ky=ky, dead_l1=dead,
                            oov_action=5,
                        )
                        pi_c = eval_ka_integer_spec(_CODES_257, cand)
                        m8 = evaluate_policy_in_mdp(pi_c, mdp, horizon=8)
                        m10 = evaluate_policy_in_mdp(pi_c, mdp, horizon=10)
                        candidates.append((0.5 * m8["objective"] + 0.5 * m10["objective"], cand))

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_obj = -1.0
    best_params = candidates[0][1]
    for _base_obj, base_cand in candidates[:20]:
        for oov_a in range(1, 9):
            cand = KAParams(
                t1=base_cand.t1,
                s1=base_cand.s1,
                t2=base_cand.t2,
                s2=base_cand.s2,
                r_off=base_cand.r_off,
                c_off=base_cand.c_off,
                kx=base_cand.kx,
                ky=base_cand.ky,
                dead_l1=base_cand.dead_l1,
                oov_action=oov_a,
            )
            pi_c = eval_ka_integer_spec(_CODES_257, cand)
            obj = 0.5 * evaluate_policy_in_mdp(pi_c, mdp, horizon=8)["objective"] + (
                0.5 * evaluate_policy_in_mdp(pi_c, mdp, horizon=10)["objective"]
            )
            if obj > best_obj:
                best_obj = obj
                best_params = cand

    pi_base = eval_ka_integer_spec(_CODES_257, best_params)
    pi_res, patches = fit_contraction_preserving_patches(
        arr, mdp, best_params, min_n=min_n, margin=margin, gamma=gamma
    )
    v1b_ref = KAParams(t1=7, s1=0, t2=11, s2=0, r_off=-6, c_off=1, kx=1, ky=1, dead_l1=1, oov_action=5)
    pi_v1b = eval_ka_integer_spec(_CODES_257, v1b_ref)

    genome, ticks = compile_ka_to_provenet_genome(best_params, residual_patches=patches)
    all_codes = np.arange(65536, dtype=np.uint16)
    spec_table = eval_ka_integer_spec(all_codes, best_params, residual_patches=patches)
    net_table = evaluate_ka_provenet_all_65536(genome, ticks)
    compiler_mismatches = int(np.count_nonzero(net_table != spec_table))
    proofs = verify_ka_provenet_formal(genome, ticks, best_params, residual_patches=patches)

    return {
        "label": label,
        "transitions": mdp["transitions"],
        "med_dr": {str(k): v for k, v in mdp["med_dr"].items()},
        "med_dc": {str(k): v for k, v in mdp["med_dc"].items()},
        "params": best_params,
        "residual_patches": patches,
        "num_patches": len(patches),
        "mdp_metrics_h8": evaluate_policy_in_mdp(pi_res, mdp, horizon=8),
        "mdp_metrics_h10": evaluate_policy_in_mdp(pi_res, mdp, horizon=10),
        "base_mdp_metrics_h8": evaluate_policy_in_mdp(pi_base, mdp, horizon=8),
        "base_mdp_metrics_h10": evaluate_policy_in_mdp(pi_base, mdp, horizon=10),
        "v1b_mdp_metrics_h8": evaluate_policy_in_mdp(pi_v1b, mdp, horizon=8),
        "v1b_mdp_metrics_h10": evaluate_policy_in_mdp(pi_v1b, mdp, horizon=10),
        "genome": genome,
        "ticks": int(ticks),
        "table": net_table,
        "compiler_mismatches": compiler_mismatches,
        "formal_verification": proofs,
    }
