"""Tests für den symbolischen Bitvektor-Compiler & Formal-Beweiser (src/prove.py)."""

import numpy as np

from src.isa import Op, encode_instruction, step_layer
from src.prove import (
    CONST_FALSE,
    CONST_TRUE,
    AIGManager,
    _apply_symbolic_opcode_word,
    prove_always_true,
    unroll_stack_symbolic,
)
from src.stack import LayerStack, build_harvester_genome
from src.topology import Ring1D


def test_aig_all_16_isa_opcodes_match_step_layer() -> None:
    rng = np.random.default_rng(1234)
    topo = Ring1D(4)
    for op in Op:
        for neg_a in (0, 1):
            for neg_b in (0, 1):
                word = int(encode_instruction(int(op), 1, neg_a, 2, neg_b))  # a=down, b=N0
                o0 = rng.integers(0, 65536, size=4, dtype=np.uint16)
                cond0 = rng.random(4) < 0.5
                i_down = rng.integers(0, 65536, size=4, dtype=np.uint16)
                i_up = np.full(4, word, dtype=np.uint16)
                no, nc, _, _ = step_layer(o0, cond0, i_down, i_up, topo)

                # Test 1: Direktes symbolisches Ausrollen (statisches i_up)
                mgr = AIGManager()
                trace = unroll_stack_symbolic(
                    mgr,
                    topo,
                    np.full((1, 1), word, dtype=np.uint16),
                    num_layers=1,
                    ticks=1,
                    i_down_per_tick=[[mgr.bv_const(int(x)) for x in i_down]],
                    o_init_concrete=o0[None, :],
                )
                # Prüfe o-Ausgabe (Hinweis: cond0 ist zu Beginn False im LayerStack, daher extra Test unten mit _apply_symbolic_opcode_word)
                if op != Op.SELECT:
                    for c in range(4):
                        prop = mgr.bv_eq_const(trace.o_layers[0][c], int(no[c]))
                        assert prop == CONST_TRUE, f"Mismatch for {op.name}"

                # Test 2: Generischer L1->L0 Opcode-Decoder mit beliebigen cond0
                mgr2 = AIGManager()
                for c in range(4):
                    nb0 = mgr2.bv_const(int(o0[topo.neighbor_table_6[c, 0]]))
                    ro, rc = _apply_symbolic_opcode_word(
                        mgr2,
                        mgr2.bv_const(word),
                        mgr2.bv_const(int(o0[c])),
                        int(bool(cond0[c])),
                        mgr2.bv_const(int(i_down[c])),
                        [nb0] + [mgr2.bv_const(0)] * 5,
                    )
                    assert mgr2.bv_eq_const(ro, int(no[c])) == CONST_TRUE
                    assert rc == (1 if nc[c] else 0)


def test_prove_harvester_l2_to_l0_universal() -> None:
    """Beweist universell über alle 2^(2*4*16) Start-o-Zustände: Harvester erreicht L0.o == 0xFFF0 bei t=16."""
    topo = Ring1D(4)
    harvester = build_harvester_genome(num_mods=4, mod_len=16)
    mgr = AIGManager()
    z = mgr.bv_const(0)
    trace = unroll_stack_symbolic(
        mgr,
        topo,
        harvester,
        num_layers=2,
        ticks=16,
        i_down_per_tick=[[z] * 4 for _ in range(16)],
        o_init_mode="symbolic",
    )
    prop = CONST_TRUE
    for c in range(4):
        prop = mgr.and_(prop, mgr.bv_eq_const(trace.o_layers[0][c], 0xFFF0))
    res = prove_always_true(mgr, prop)
    assert res.status == "PROVED"


def test_prove_and_refute_with_verified_counterexample() -> None:
    # Ungültige Behauptung: "OR(o, down) >= down" ist wahr (PROVED),
    # "ADD(down, 1) > down" scheitert bei Wraparound down=0xFFFF (REFUTED mit exaktem Gegenbeispiel)
    topo = Ring1D(2)
    g_add = np.array(
        [[encode_instruction(Op.SET_ONE), encode_instruction(Op.ADD, 0, 0, 1, 0)]],
        dtype=np.uint16,
    )
    mgr = AIGManager()
    d0 = mgr.new_bv16("d0")
    trace = unroll_stack_symbolic(
        mgr,
        topo,
        g_add,
        num_layers=1,
        ticks=2,
        i_down_per_tick=[[d0, mgr.bv_const(0)], [d0, mgr.bv_const(0)]],
        o_init_mode="zero",
    )
    # Eigentlich o = (d0 + 1) mod 2^16 -> prüfe falsche Invariante d0 <u (d0 + 1)
    res_bad = prove_always_true(mgr, mgr.bv_ult(d0, trace.o_layers[0][0]))
    assert res_bad.status == "REFUTED"
    assert res_bad.counterexample is not None
    # Rekonstruiere d0-Wert aus Gegenbeispiel -> muss 65535 sein!
    d0_val = sum((res_bad.counterexample[f"d0[{i}]"] << i) for i in range(16))
    assert d0_val == 65535

    # Konkrete Überprüfung auf LayerStack
    st = LayerStack(topo, num_layers=1, num_mods=1, mod_len=2, init_mode="zero", shared_genome=g_add)
    for _ in range(2):
        st.step(i_down_bottom=np.array([d0_val, 0], dtype=np.uint16))
    assert int(st.o[0, 0]) == 0

    # Multiset-Kürzung in bv_sums_slt: (x + 1 + y) < (x + 3 + y) vereinfacht sich algebraisch auf CONST_TRUE
    mgr_s = AIGManager()
    vx = mgr_s.new_bv16("vx")
    vy = mgr_s.new_bv16("vy")
    slt = mgr_s.bv_sums_slt(
        [vx, mgr_s.bv_const(1), vy], [vy, mgr_s.bv_const(3), vx], width=18, signed=True
    )
    assert slt == CONST_TRUE
    assert prove_always_true(mgr_s, slt).status == "PROVED"

    # Tier-2.5 ROBDD über > 20 Variablen (24-Bit Ripple-Carry Schranke + Gegenbeispiel)
    mgr_r = AIGManager()
    a12 = tuple([mgr_r.new_var(f"a[{i}]") for i in range(12)] + [CONST_FALSE] * 4)
    b12 = tuple([mgr_r.new_var(f"b[{i}]") for i in range(12)] + [CONST_FALSE] * 4)
    bound_ok = mgr_r.bv_sums_slt([a12, b12], [mgr_r.bv_const(8191)], width=16, signed=False)
    res_proved = prove_always_true(mgr_r, bound_ok)
    assert res_proved.status == "PROVED"
    assert res_proved.tier == "tier2_5_robdd"
    assert res_proved.cone_vars == 24

    tight_bad = mgr_r.bv_sums_slt([a12, b12], [mgr_r.bv_const(8190)], width=16, signed=False)
    res_refuted = prove_always_true(mgr_r, tight_bad)
    assert res_refuted.status == "REFUTED"
    assert res_refuted.tier == "tier2_5_robdd"
    cex = res_refuted.counterexample
    assert cex is not None
    val_a = sum((cex[f"a[{i}]"] & 1) << i for i in range(12))
    val_b = sum((cex[f"b[{i}]"] & 1) << i for i in range(12))
    assert val_a + val_b == 8190
