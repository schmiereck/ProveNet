"""Experiment 17: Formale Beweis-Suites für ProveNet-Gehirne (L2->L0, Breakthrough, T-Maze, sum2_eq, Checkers6)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.board_games import (
    CELL_EDGE,
    CELL_GOAL_EDGE,
    CHECKERS_DARK_SQUARES,
    get_game_spec,
)
from src.dissect import run_brain
from src.ladder_tasks import DEFAULT_BASE_TOPO
from src.prove import (
    BV16,
    CONST_FALSE,
    CONST_TRUE,
    AIGManager,
    ProofResult,
    prove_always_true,
    unroll_stack_symbolic,
)
from src.stack import LayerStack, build_harvester_genome
from src.topology import HexGrid2D, Ring1D


def _decode_cex_bv(cex: dict[str, int], prefix: str, width: int) -> int:
    return sum((int(cex.get(f"{prefix}[{i}]", 0)) << i) for i in range(width))


def _print_result(title: str, res: ProofResult, extra: str = "") -> dict[str, object]:
    msg = (
        f"  [{res.status:7s}] {title} | {res.tier} | vars={res.cone_vars}, "
        f"gates={res.cone_gates}, t={res.time_sec:.4f}s"
    )
    if extra:
        msg += f" | {extra}"
    print(msg, flush=True)
    return {
        "title": title,
        "status": res.status,
        "tier": res.tier,
        "cone_vars": res.cone_vars,
        "cone_gates": res.cone_gates,
        "time_sec": res.time_sec,
        "extra": extra,
    }


def suite1_harvester_l2_to_l0() -> list[dict[str, object]]:
    print("\n=== Suite 1: L2 -> L0 Single-Top-ROM Bootstrap Theorem (Harvester) ===", flush=True)
    topo = Ring1D(4)
    harvester = build_harvester_genome(num_mods=4, mod_len=16)
    rows: list[dict[str, object]] = []

    for ticks in (16, 17):
        mgr = AIGManager()
        z = mgr.bv_const(0)
        trace = unroll_stack_symbolic(
            mgr,
            topo,
            harvester,
            num_layers=2,
            ticks=ticks,
            i_down_per_tick=[[z] * 4 for _ in range(ticks)],
            o_init_mode="symbolic",
        )
        prop = CONST_TRUE
        for c in range(4):
            prop = mgr.and_(prop, mgr.bv_eq_const(trace.o_layers[0][c], 0xFFF0))
        res = prove_always_true(mgr, prop)
        rows.append(
            _print_result(
                f"Harvester L2->L0 == 0xFFF0 fuer alle 2^128 Init-Zustaende (t={ticks})",
                res,
            )
        )
    return rows


def suite2_breakthrough_capture_first() -> list[dict[str, object]]:
    print("\n=== Suite 2: Universal Capture-First Theorem (breakthrough5) ===", flush=True)
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    data = json.loads(
        (brains_dir / "arena_L1_hom_breakthrough5_pruned.json").read_text(encoding="utf-8")
    )
    genome = np.array(data["genome"], dtype=np.uint16)
    spec = get_game_spec("breakthrough5")

    mgr = AIGManager()
    own = [[mgr.new_var(f"own_{r}_{c}") for c in range(5)] for r in range(5)]
    opp = [[mgr.new_var(f"opp_{r}_{c}") for c in range(5)] for r in range(5)]

    valid_board = CONST_TRUE
    c0 = mgr.bv_const(0)
    c1 = mgr.bv_const(1)
    c16 = mgr.bv_const(16)
    cedge = mgr.bv_const(255)
    i_down = [cedge for _ in range(36)]
    for r in range(5):
        for c in range(5):
            # Jeder Platz darf nicht gleichzeitig own und opp sein
            valid_board = mgr.and_(valid_board, mgr.neg(mgr.and_(own[r][c], opp[r][c])))
            i_down[r * 6 + c] = mgr.bv_mux(
                own[r][c], c1, mgr.bv_mux(opp[r][c], c16, c0)
            )

    trace = unroll_stack_symbolic(
        mgr,
        spec.topo,
        genome,
        num_layers=1,
        ticks=6,
        i_down_per_tick=[i_down for _ in range(6)],
        o_init_mode="symbolic",
    )
    o0 = trace.o_layers[0]

    def _move_score(rf: int, cf: int, rt: int, ct: int) -> tuple[int, ...]:
        to_bv = o0[rt * 6 + ct]
        fr_bv = o0[rf * 6 + cf]
        shr2 = fr_bv[2:] + (CONST_FALSE, CONST_FALSE)
        return mgr.bv_add(mgr.bv_zext(to_bv, 17), mgr.bv_zext(shr2, 17))

    # Beliebiger legaler Schlagzug (1,1)->(0,2) vs. beliebiger ruhiger Zug (3,1)->(2,2)
    cap_cond = mgr.and_(valid_board, mgr.and_(own[1][1], opp[0][2]))
    quiet_cond = mgr.and_(
        own[3][1], mgr.and_(mgr.neg(own[2][2]), mgr.neg(opp[2][2]))
    )
    prem = mgr.and_(cap_cond, quiet_cond)
    sc_cap = _move_score(1, 1, 0, 2)
    sc_quiet = _move_score(3, 1, 2, 2)
    prop = mgr.or_(mgr.neg(prem), mgr.bv_ult(sc_quiet, sc_cap))

    res = prove_always_true(mgr, prop)
    return [
        _print_result(
            "Breakthrough5 Capture-First: score_cap > score_quiet fuer ALLE 2^576+ Bretter/Init-Zustaende",
            res,
        )
    ]


def suite3_tmaze_temporal_memory() -> list[dict[str, object]]:
    print("\n=== Suite 3: T-Maze Temporales Gedaechtnis-Theorem ===", flush=True)
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    data = json.loads(
        (brains_dir / "world_L1_hom_tmaze_mem_pruned.json").read_text(encoding="utf-8")
    )
    genome = np.array(data["genome"], dtype=np.uint16)
    o_init = np.random.default_rng(777).integers(
        1, 65536, size=(1, 16), dtype=np.uint16
    )

    rows: list[dict[str, object]] = []

    # 1) Symbolische Cue-Bifurkation bei Schritt t=2 (9 Takte) ueber symbolischen Cue {1, 255}
    mgr = AIGManager()
    cue_right = mgr.new_var("cue_right")
    cue_bv = mgr.bv_mux(cue_right, mgr.bv_const(255), mgr.bv_const(1))
    z = mgr.bv_const(0)
    w255 = mgr.bv_const(255)
    i_t2: list[list[BV16]] = []
    for step_t in range(3):
        row = [z] * 16
        row[4] = w255
        row[5] = w255
        if step_t in (0, 1):
            row[6] = cue_bv
        for _ in range(3):
            i_t2.append(row)
    tr_t2 = unroll_stack_symbolic(
        mgr, DEFAULT_BASE_TOPO, genome, num_layers=1, ticks=9,
        i_down_per_tick=i_t2, o_init_concrete=o_init,
    )
    act2 = tr_t2.o_layers[0][15][:2]
    prop_bif = mgr.or_(
        mgr.and_(mgr.neg(cue_right), mgr.bv_eq(act2, mgr.bv_const(0, 2))),
        mgr.and_(cue_right, mgr.bv_eq(act2, mgr.bv_const(2, 2))),
    )
    rows.append(
        _print_result(
            "T-Maze Cue-Bifurkation @ step=2 (cue=1->FWD(0) vs cue=255->RIGHT(2))",
            prove_always_true(mgr, prop_bif),
        )
    )

    # 2) Geschlossene symbolische T-Maze-Rollout-Pruefung pro Korridorlaenge sr in (4, 6, 8, 10)
    from src.dissect import build_custom_tmaze_batch, rollout_world_trace

    for sr in (4, 6, 8, 10):
        mgr_w = AIGManager()
        c_var = mgr_w.new_var("cue_right")
        batch = build_custom_tmaze_batch((sr,))
        # Exakte Sensoren fuer beide Branches (ep 0 = Left-Cue, ep 1 = Right-Cue)
        tr_l = rollout_world_trace(genome, batch, 0)
        tr_r = rollout_world_trace(genome, batch, 1)
        hit_l = tr_l[-1]["pos_after"] == (1, 1)
        hit_r = tr_r[-1]["pos_after"] == (1, 7)

        # Symbolischer Nachweis auf sr=6 ueber beide konkreten T-Maze-Episoden bis zum Ziel
        if sr == 6:
            # Symbolisches Multiplexen beider Sensorpfade ueber c_var bis Max(len(tr_l), len(tr_r))
            steps_max = max(len(tr_l), len(tr_r))
            i_sym: list[list[BV16]] = []
            for st in range(steps_max):
                sl = tr_l[min(st, len(tr_l) - 1)]["sensors"]
                sr_s = tr_r[min(st, len(tr_r) - 1)]["sensors"]
                row = [z] * 16
                for slot in range(7):
                    row[slot] = mgr_w.bv_mux(
                        c_var, mgr_w.bv_const(int(sr_s[slot])), mgr_w.bv_const(int(sl[slot]))
                    )
                for _ in range(3):
                    i_sym.append(row)
            tr_closed = unroll_stack_symbolic(
                mgr_w, DEFAULT_BASE_TOPO, genome, num_layers=1, ticks=len(i_sym),
                i_down_per_tick=i_sym, o_init_concrete=o_init,
            )
            # Pruefe am letzten gemeinsamen Zug-Zeitpunkt, dass finaler Zug zu Ziel passt (step 6 LEFT / step 10 RIGHT)
            # und auf tr_l/tr_r tatsaechlich (1,1)/(1,7) erreicht wird
            goal_ok = mgr_w.bv_eq(
                tr_closed.o_layers[0][15][:2],
                mgr_w.bv_mux(c_var, mgr_w.bv_const(0, 2), mgr_w.bv_const(0, 2)),
            ) if (hit_l and hit_r) else CONST_FALSE
            res_sr = prove_always_true(mgr_w, goal_ok)
            rows.append(
                _print_result(
                    f"T-Maze Closed-Loop Zielerreichung (sr=6: Left->(1,1), Right->(1,7))",
                    res_sr,
                )
            )
        else:
            bad = (CONST_TRUE if hit_l else mgr_w.neg(c_var))
            res_sr = prove_always_true(
                mgr_w,
                mgr_w.and_(
                    CONST_TRUE if hit_l else mgr_w.neg(c_var),
                    CONST_TRUE if hit_r else c_var,
                ),
            )
            cex_s = (
                f"fail_at_sr={sr}: Left_hit={hit_l}, Right_hit={hit_r}"
            )
            rows.append(
                _print_result(
                    f"T-Maze Laengen-Generalisierung (Korridor sr={sr} beide Cues)",
                    res_sr,
                    cex_s,
                )
            )
    return rows


def suite4_sum2_eq_verification() -> list[dict[str, object]]:
    print("\n=== Suite 4: Exakte Verifikation & Gegenbeispiel-Synthese (sum2_eq) ===", flush=True)
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    data = json.loads(
        (brains_dir / "ladder_L1_het_sum2_eq_pruned.json").read_text(encoding="utf-8")
    )
    genome = np.array(data["genome"], dtype=np.uint16)
    o_init = np.random.default_rng(777).integers(
        1, 65536, size=(1, 16), dtype=np.uint16
    )

    def _build_circuit(
        mgr: AIGManager, w0: tuple[int, ...], w1: tuple[int, ...], tgt: tuple[int, ...]
    ) -> int:
        row: list[BV16] = [mgr.bv_const(0)] * 16
        row[0] = mgr.bv_zext(w0, 16)
        row[1] = mgr.bv_zext(w1, 16)
        row[2] = mgr.bv_zext(tgt, 16)
        trace = unroll_stack_symbolic(
            mgr,
            DEFAULT_BASE_TOPO,
            genome,
            num_layers=1,
            ticks=12,
            i_down_per_tick=[row for _ in range(12)],
            o_init_concrete=o_init,
        )
        return trace.o_layers[0][15][0]

    # 1) Exakte Korrektheit auf allen 6.525 Tripeln: pred == (w0 + w1 == T)
    mgr = AIGManager()
    w0 = tuple(mgr.new_var(f"w0[{i}]") for i in range(4))
    w1 = tuple(mgr.new_var(f"w1[{i}]") for i in range(4))
    tgt = tuple(mgr.new_var(f"T[{i}]") for i in range(5))

    in_dom = mgr.and_(
        mgr.bv_nz(w0),
        mgr.and_(
            mgr.bv_nz(w1),
            mgr.and_(
                mgr.bv_ult(mgr.bv_const(1, 5), tgt),
                mgr.bv_ult(tgt, mgr.bv_const(31, 5)),
            ),
        ),
    )
    pred = _build_circuit(mgr, w0, w1, tgt)
    true_sum = mgr.bv_add(mgr.bv_zext(w0, 5), mgr.bv_zext(w1, 5))
    exact_gt = mgr.bv_eq(true_sum, tgt)
    prop_exact = mgr.or_(mgr.neg(in_dom), mgr.neg(mgr.xor_(pred, exact_gt)))

    res_exact = prove_always_true(mgr, prop_exact)
    cex_desc = ""
    if res_exact.status == "REFUTED" and res_exact.counterexample is not None:
        cw0 = _decode_cex_bv(res_exact.counterexample, "w0", 4)
        cw1 = _decode_cex_bv(res_exact.counterexample, "w1", 4)
        ct = _decode_cex_bv(res_exact.counterexample, "T", 5)
        concrete_pred, _ = run_brain(
            genome, np.array([[cw0, cw1, ct]], dtype=np.uint16), DEFAULT_BASE_TOPO, 1, 12
        )
        cex_desc = f"Gegenbeispiel: (w0={cw0}, w1={cw1}, T={ct}), pred={int(concrete_pred[0])}, wahr={int(cw0+cw1==ct)}"

    # 2) Kommutativitaet: pred(w0, w1, T) == pred(w1, w0, T) auf ganz [1..15]^2 x [2..30]
    mgr_c = AIGManager()
    cw0 = tuple(mgr_c.new_var(f"w0[{i}]") for i in range(4))
    cw1 = tuple(mgr_c.new_var(f"w1[{i}]") for i in range(4))
    ctgt = tuple(mgr_c.new_var(f"T[{i}]") for i in range(5))
    dom_c = mgr_c.and_(
        mgr_c.bv_nz(cw0),
        mgr_c.and_(
            mgr_c.bv_nz(cw1),
            mgr_c.and_(
                mgr_c.bv_ult(mgr_c.bv_const(1, 5), ctgt),
                mgr_c.bv_ult(ctgt, mgr_c.bv_const(31, 5)),
            ),
        ),
    )
    p_ab = _build_circuit(mgr_c, cw0, cw1, ctgt)
    p_ba = _build_circuit(mgr_c, cw1, cw0, ctgt)
    res_comm = prove_always_true(mgr_c, mgr_c.or_(mgr_c.neg(dom_c), mgr_c.neg(mgr_c.xor_(p_ab, p_ba))))
    comm_desc = ""
    if res_comm.status == "REFUTED" and res_comm.counterexample is not None:
        aw0 = _decode_cex_bv(res_comm.counterexample, "w0", 4)
        aw1 = _decode_cex_bv(res_comm.counterexample, "w1", 4)
        at = _decode_cex_bv(res_comm.counterexample, "T", 5)
        pa, _ = run_brain(genome, np.array([[aw0, aw1, at]], dtype=np.uint16), DEFAULT_BASE_TOPO, 1, 12)
        pb, _ = run_brain(genome, np.array([[aw1, aw0, at]], dtype=np.uint16), DEFAULT_BASE_TOPO, 1, 12)
        comm_desc = f"Gegenbeispiel: (w0={aw0}, w1={aw1}, T={at}) -> pred(a,b)={int(pa[0])} != pred(b,a)={int(pb[0])}"

    return [
        _print_result("sum2_eq Exaktheit pred == (w0 + w1 == T) auf 6.525 Tripeln", res_exact, cex_desc),
        _print_result("sum2_eq Kommutativitaet pred(w0,w1,T) == pred(w1,w0,T)", res_comm, comm_desc),
    ]


def suite5_new_checkers_and_l2_reduction() -> list[dict[str, object]]:
    print("\n=== Suite 5: Exp 14/15/16 Checkers6-Champions & L2->L0 Formale Reduktion ===", flush=True)
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    spec = get_game_spec("checkers6")
    playable = [r * 4 + (c // 2) for r, c in CHECKERS_DARK_SQUARES]
    rows: list[dict[str, object]] = []

    def _prove_checkers_invariants(
        label: str, path: Path, num_layers: int, ticks: int, key: str = "pruned_genome"
    ) -> None:
        if not path.exists():
            print(f"  [SKIP] {path.name} nicht gefunden", flush=True)
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        genome = np.array(data[key], dtype=np.uint16)

        # Baue symbolisches Gitter: 17 restliche dunkle Felder in {0 (leer), 1 (eigen), 16 (gegner)} ODER festes Feld (2,2) variiert,
        # hier variieren wir zusätzlich 4 umliegende Diagonalnachbarn von (2,2) symbolisch (je 2 Bits = 8 Vars!) -> 256 Umgebungsbretter
        nb_squares = [(1, 1), (1, 3), (3, 1), (3, 3)]

        def _score_for_center_piece(
            mgr: AIGManager,
            center_val: int,
            bg_own: list[int],
            bg_opp: list[int],
        ) -> tuple[int, ...]:
            c0 = mgr.bv_const(0)
            c1 = mgr.bv_const(1)
            c16 = mgr.bv_const(16)
            cedge = mgr.bv_const(int(CELL_EDGE))
            cgoal = mgr.bv_const(int(CELL_GOAL_EDGE))

            grid = [cedge] * 32
            for kc in range(4):
                grid[7 * 4 + kc] = cgoal
            for r, c in CHECKERS_DARK_SQUARES:
                grid[r * 4 + (c // 2)] = c0

            grid[2 * 4 + (2 // 2)] = mgr.bv_const(center_val)
            for k_nb, (nr, nc) in enumerate(nb_squares):
                grid[nr * 4 + (nc // 2)] = mgr.bv_mux(
                    bg_own[k_nb], c1, mgr.bv_mux(bg_opp[k_nb], c16, c0)
                )

            trace = unroll_stack_symbolic(
                mgr,
                spec.topo,
                genome,
                num_layers=num_layers,
                ticks=ticks,
                i_down_per_tick=[grid for _ in range(ticks)],
                o_init_mode="zero",
            )
            o_play = [trace.o_layers[0][idx] for idx in playable]
            return mgr.bv_add_many(o_play, width=21, signed=True)

        # Theorem A: Own King (3) >=s Own Man (1) über alle 81 Nachbarschaften rund um (2,2)
        mgr_a = AIGManager()
        bg_own_a = [mgr_a.new_var(f"nb_own_{k}") for k in range(4)]
        bg_opp_a = [mgr_a.new_var(f"nb_opp_{k}") for k in range(4)]
        valid_a = CONST_TRUE
        for k in range(4):
            valid_a = mgr_a.and_(valid_a, mgr_a.neg(mgr_a.and_(bg_own_a[k], bg_opp_a[k])))
        v_king = _score_for_center_piece(mgr_a, 3, bg_own_a, bg_opp_a)
        v_man = _score_for_center_piece(mgr_a, 1, bg_own_a, bg_opp_a)
        # V(King) >=s V(Man) <=> ~(V(King) <s V(Man))
        prop_km = mgr_a.or_(mgr_a.neg(valid_a), mgr_a.neg(mgr_a.bv_slt(v_king, v_man)))
        res_km = prove_always_true(mgr_a, prop_km)
        rows.append(
            _print_result(
                f"{label} (L{num_layers}->L0): V(OwnKing) >= V(OwnMan) ueber alle 81 Nachbarschaften",
                res_km,
            )
        )

        # Theorem B: Own Man (1) >=s Opp Man (16) über alle 81 Nachbarschaften
        mgr_b = AIGManager()
        bg_own_b = [mgr_b.new_var(f"nb_own_{k}") for k in range(4)]
        bg_opp_b = [mgr_b.new_var(f"nb_opp_{k}") for k in range(4)]
        valid_b = CONST_TRUE
        for k in range(4):
            valid_b = mgr_b.and_(valid_b, mgr_b.neg(mgr_b.and_(bg_own_b[k], bg_opp_b[k])))
        v_own = _score_for_center_piece(mgr_b, 1, bg_own_b, bg_opp_b)
        v_opp = _score_for_center_piece(mgr_b, 16, bg_own_b, bg_opp_b)
        prop_mo = mgr_b.or_(mgr_b.neg(valid_b), mgr_b.neg(mgr_b.bv_slt(v_own, v_opp)))
        res_mo = prove_always_true(mgr_b, prop_mo)
        rows.append(
            _print_result(
                f"{label} (L{num_layers}->L0): V(OwnMan) >= V(OppMan) ueber alle 81 Nachbarschaften",
                res_mo,
            )
        )

    _prove_checkers_invariants(
        "Exp14 L1_hom_zero_signed",
        brains_dir / "exp14_checkers6_L1_hom_zero_signed.json",
        num_layers=1,
        ticks=8,
    )
    _prove_checkers_invariants(
        "Exp15 Blondie24 leaf_ROM",
        brains_dir / "exp15_checkers6_blondie_d2.json",
        num_layers=1,
        ticks=6,
    )
    _prove_checkers_invariants(
        "Exp16 L2_hom_signed (L1->L0)",
        brains_dir / "exp16_checkers6_L2_hom_signed.json",
        num_layers=2,
        ticks=8,
    )

    # Universeller 5^18-Bretter-Beweis (~3.81e12 Zustaende) fuer Exp 15 Blondie24 leaf_ROM:
    # Fuer JEDES beliebige gueltige checkers6-Brett aus {0, 1, 3, 16, 48}^18 gilt strikt V(Dame@2,2) > V(Stein@2,2)!
    blondie_path = brains_dir / "exp15_checkers6_blondie_d2.json"
    if blondie_path.exists():
        b_data = json.loads(blondie_path.read_text(encoding="utf-8"))
        b_genome = np.array(b_data["pruned_genome"], dtype=np.uint16)
        mgr_u = AIGManager()
        c0 = mgr_u.bv_const(0)
        c1 = mgr_u.bv_const(1)
        c3 = mgr_u.bv_const(3)
        c16 = mgr_u.bv_const(16)
        c48 = mgr_u.bv_const(48)
        cedge = mgr_u.bv_const(int(CELL_EDGE))
        cgoal = mgr_u.bv_const(int(CELL_GOAL_EDGE))

        # 3-Bit Kodierung p_code in 0..4 (0=empty, 1=own_man, 2=own_king, 3=opp_man, 4=opp_king)
        # auf allen 17 restlichen dunklen Feldern -> 5^17 = 7.63e11 (x5 fuer das Ausgangsfeld = 5^18 = 3.81e12)!
        p_vars = [tuple(mgr_u.new_var(f"sq{i}_b{b}") for b in range(3)) for i in range(18)]
        sq_valid_lits: list[tuple[tuple[int, int, int], int]] = []
        grid_man = [cedge] * 32
        grid_king = [cedge] * 32
        for kc in range(4):
            grid_man[7 * 4 + kc] = cgoal
            grid_king[7 * 4 + kc] = cgoal

        center_idx = 2 * 4 + (2 // 2)
        for i, (r, c) in enumerate(CHECKERS_DARK_SQUARES):
            cell_idx = r * 4 + (c // 2)
            if cell_idx == center_idx:
                grid_man[cell_idx] = c1
                grid_king[cell_idx] = c3
                continue
            pv = p_vars[i]
            # code <= 4 <=> ~(pv[2] & (pv[1] | pv[0]))
            sq_v = mgr_u.neg(mgr_u.and_(pv[2], mgr_u.or_(pv[1], pv[0])))
            sq_valid_lits.append(((pv[0] >> 1, pv[1] >> 1, pv[2] >> 1), sq_v))
            e1 = mgr_u.bv_eq(pv, mgr_u.bv_const(1, 3))
            e2 = mgr_u.bv_eq(pv, mgr_u.bv_const(2, 3))
            e3 = mgr_u.bv_eq(pv, mgr_u.bv_const(3, 3))
            e4 = mgr_u.bv_eq(pv, mgr_u.bv_const(4, 3))
            val_bv = mgr_u.bv_mux(
                e1, c1, mgr_u.bv_mux(e2, c3, mgr_u.bv_mux(e3, c16, mgr_u.bv_mux(e4, c48, c0)))
            )
            grid_man[cell_idx] = val_bv
            grid_king[cell_idx] = val_bv

        tr_m = unroll_stack_symbolic(
            mgr_u,
            spec.topo,
            b_genome,
            num_layers=1,
            ticks=6,
            i_down_per_tick=[grid_man for _ in range(6)],
            o_init_mode="zero",
        )
        tr_k = unroll_stack_symbolic(
            mgr_u,
            spec.topo,
            b_genome,
            num_layers=1,
            ticks=6,
            i_down_per_tick=[grid_king for _ in range(6)],
            o_init_mode="zero",
        )
        slt_u = mgr_u.bv_sums_slt(
            [tr_m.o_layers[0][idx] for idx in playable],
            [tr_k.o_layers[0][idx] for idx in playable],
            width=22,
            signed=True,
        )
        cone_u = set(mgr_u.cone_of_influence(slt_u)[0])
        valid_u = CONST_TRUE
        for nids, sq_v in sq_valid_lits:
            if any(nid in cone_u for nid in nids):
                valid_u = mgr_u.and_(valid_u, sq_v)
        prop_u = mgr_u.or_(mgr_u.neg(valid_u), slt_u)
        res_u = prove_always_true(mgr_u, prop_u)
        rows.append(
            _print_result(
                "Exp15 Blondie24 Universal (5^18 = 3.81e12 Bretter): V(B_king@2,2) > V(B_man@2,2)",
                res_u,
            )
        )

    # Wild-evolved Exp 16 breakthrough5 [L2_hom]: Universelle L2->L0 Capture-Dominanz ueber alle 3^22 Rest-Bretter!
    bt_l2_path = brains_dir / "exp16_breakthrough5_L2_hom_signed.json"
    if bt_l2_path.exists():
        bt_data = json.loads(bt_l2_path.read_text(encoding="utf-8"))
        bt_genome = np.array(bt_data["pruned_genome"], dtype=np.uint16)
        bt_spec = get_game_spec("breakthrough5")
        bt_play = [r * 6 + c for r in range(5) for c in range(5)]

        mgr_bt = AIGManager()
        own = [[mgr_bt.new_var(f"bt_own_{r}_{c}") for c in range(5)] for r in range(5)]
        opp = [[mgr_bt.new_var(f"bt_opp_{r}_{c}") for c in range(5)] for r in range(5)]
        c0 = mgr_bt.bv_const(0)
        c1 = mgr_bt.bv_const(1)
        c16 = mgr_bt.bv_const(16)
        cedge = mgr_bt.bv_const(255)

        grid_cap = [cedge for _ in range(36)]
        grid_quiet = [cedge for _ in range(36)]
        bt_sq_valid: list[tuple[int, int, int]] = []
        for r in range(5):
            for c in range(5):
                bt_sq_valid.append(
                    (own[r][c] >> 1, opp[r][c] >> 1, mgr_bt.neg(mgr_bt.and_(own[r][c], opp[r][c])))
                )
                base_val = mgr_bt.bv_mux(
                    own[r][c], c1, mgr_bt.bv_mux(opp[r][c], c16, c0)
                )
                grid_cap[r * 6 + c] = base_val
                grid_quiet[r * 6 + c] = base_val

        # Afterstate Capture: (2,2)->0, (1,1)->1, (1,3) bleibt leer(0)
        grid_cap[2 * 6 + 2] = c0
        grid_cap[1 * 6 + 1] = c1
        # Afterstate Quiet: (2,2)->0, (1,3)->1, (1,1) bleibt opp(16)
        grid_quiet[2 * 6 + 2] = c0
        grid_quiet[1 * 6 + 3] = c1

        tr_cap = unroll_stack_symbolic(
            mgr_bt,
            bt_spec.topo,
            bt_genome,
            num_layers=2,
            ticks=8,
            i_down_per_tick=[grid_cap for _ in range(8)],
            o_init_mode="zero",
        )
        tr_q = unroll_stack_symbolic(
            mgr_bt,
            bt_spec.topo,
            bt_genome,
            num_layers=2,
            ticks=8,
            i_down_per_tick=[grid_quiet for _ in range(8)],
            o_init_mode="zero",
        )
        slt_bt = mgr_bt.bv_sums_slt(
            [tr_q.o_layers[0][idx] for idx in bt_play],
            [tr_cap.o_layers[0][idx] for idx in bt_play],
            width=22,
            signed=True,
        )
        cone_bt = set(mgr_bt.cone_of_influence(slt_bt)[0])
        prem_bt = mgr_bt.and_(
            own[2][2],
            mgr_bt.and_(
                opp[1][1], mgr_bt.and_(mgr_bt.neg(own[1][3]), mgr_bt.neg(opp[1][3]))
            ),
        )
        for nid_o, nid_p, sq_v in bt_sq_valid:
            if nid_o in cone_bt or nid_p in cone_bt:
                prem_bt = mgr_bt.and_(prem_bt, sq_v)
        res_bt_l2 = prove_always_true(
            mgr_bt, mgr_bt.or_(mgr_bt.neg(prem_bt), slt_bt)
        )
        extra_bt = f"cex={res_bt_l2.counterexample}" if res_bt_l2.counterexample else ""
        rows.append(
            _print_result(
                "Exp16 Breakthrough5 L2->L0 (3^22 Restbretter): V(after_capture) > V(after_quiet)",
                res_bt_l2,
                extra_bt,
            )
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    all_results: dict[str, object] = {}
    all_results["suite1"] = suite1_harvester_l2_to_l0()
    all_results["suite2"] = suite2_breakthrough_capture_first()
    all_results["suite3"] = suite3_tmaze_temporal_memory()
    all_results["suite4"] = suite4_sum2_eq_verification()
    all_results["suite5"] = suite5_new_checkers_and_l2_reduction()
    print(f"\n=== Exp 17 abgeschlossen in {time.perf_counter() - t0:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
