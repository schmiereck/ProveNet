"""Tests fuer Bootstrap-Prefixe und modulative Multi-ROM-Hierarchie (stack.py & prove.py)."""

import numpy as np

from src.isa import Op, Src, encode_instruction, step_layer
from src.prove import AIGManager, prove_always_true, unroll_stack_symbolic
from src.stack import (
    LayerStack,
    build_l2_bootstrap_prefix,
    build_l3_bootstrap_prefix,
)
from src.topology import Ring1D


def test_bootstrap_prefixes_wake_up_lower_layers() -> None:
    topo = Ring1D(4)
    down = np.array([11, 22, 33, 44], dtype=np.uint16)

    g2 = build_l2_bootstrap_prefix(2, 8)
    st2 = LayerStack(topo, num_layers=2, num_mods=2, mod_len=8, init_mode="zero", shared_genome=g2)
    for _ in range(4):
        st2.step(i_down_bottom=down)
    assert np.array_equal(st2.o[0], down)

    g3 = build_l3_bootstrap_prefix(2, 8)
    st3 = LayerStack(topo, num_layers=3, num_mods=2, mod_len=8, init_mode="zero", shared_genome=g3)
    for _ in range(5):
        st3.step(i_down_bottom=down)
    assert np.all(st3.o[1] == np.uint16(1))


def test_modulative_stack_matches_explicit_step_layer() -> None:
    rng = np.random.default_rng(123)
    topo = Ring1D(4)
    for n_layers in (2, 3):
        lg = rng.integers(0, 4096, size=(n_layers, 2, 6), dtype=np.uint16)
        st = LayerStack(
            topo,
            num_layers=n_layers,
            num_mods=2,
            mod_len=6,
            init_mode="zero",
            coupling_mode="modulative",
            layer_genomes=lg,
        )
        o_ref = np.zeros((n_layers, 4), dtype=np.uint16)
        cond_ref = np.zeros((n_layers, 4), dtype=bool)
        pc_ref = np.zeros((n_layers, 4), dtype=np.uint16)
        mod_ref = np.zeros((n_layers, 4), dtype=np.uint16)

        for _ in range(10):
            down = rng.integers(0, 65536, size=4, dtype=np.uint16)
            st.step(i_down_bottom=down)

            nxt_o = np.zeros_like(o_ref)
            nxt_c = np.zeros_like(cond_ref)
            nxt_pc = pc_ref.copy()
            nxt_m = mod_ref.copy()
            idx = np.arange(4)
            for m in range(n_layers):
                d_in = down if m == 0 else o_ref[m - 1]
                cur_m = mod_ref[m] if m == n_layers - 1 else (o_ref[m + 1] % 2).astype(np.uint16)
                i_up = lg[m, cur_m, pc_ref[m]]
                lo, lc, lpc, lm = step_layer(
                    o_ref[m], cond_ref[m], d_in, i_up, topo,
                    pc=pc_ref[m], mod=cur_m, num_mods=2, mod_len=6,
                )
                nxt_o[m], nxt_c[m] = lo, lc
                assert lpc is not None and lm is not None
                nxt_pc[m], nxt_m[m] = lpc, lm
            o_ref, cond_ref, pc_ref, mod_ref = nxt_o, nxt_c, nxt_pc, nxt_m
            assert np.array_equal(st.o, o_ref)
            assert np.array_equal(st.cond, cond_ref)


def test_symbolic_unroll_modulative_bit_exact_and_proved() -> None:
    rng = np.random.default_rng(77)
    topo = Ring1D(3)

    for n_layers in (2, 3):
        lg = rng.integers(0, 4096, size=(n_layers, 2, 4), dtype=np.uint16)
        mgr = AIGManager()
        sym_in = [[mgr.new_bv16(f"in_t{t}_c{c}") for c in range(3)] for t in range(6)]
        tr = unroll_stack_symbolic(
            mgr, topo, lg, num_layers=n_layers, ticks=6,
            i_down_per_tick=sym_in, o_init_mode="zero", coupling_mode="modulative",
        )
        # Konkret auswerten & vergleichen
        st = LayerStack(
            topo, num_layers=n_layers, num_mods=2, mod_len=4,
            init_mode="zero", coupling_mode="modulative", layer_genomes=lg,
        )
        concrete_vals: dict[str, int] = {}
        for t in range(6):
            row = rng.integers(0, 65536, size=3, dtype=np.uint16)
            for c in range(3):
                for b in range(16):
                    concrete_vals[f"in_t{t}_c{c}[{b}]"] = (int(row[c]) >> b) & 1
            st.step(i_down_bottom=row)

        # Evaluate AIG outputs directly
        cache: dict[int, int] = {0: 0}
        def eval_lit(lit: int) -> int:
            nid = lit >> 1
            if nid in cache:
                val = cache[nid]
            elif nid in mgr.var_names:
                val = concrete_vals[mgr.var_names[nid]]
                cache[nid] = val
            else:
                stack_dfs: list[tuple[int, bool]] = [(nid, False)]
                while stack_dfs:
                    cur, vis = stack_dfs.pop()
                    if cur in cache:
                        continue
                    if cur in mgr.var_names:
                        cache[cur] = concrete_vals[mgr.var_names[cur]]
                    elif vis:
                        a, b_lit = mgr.nodes[cur]  # type: ignore[misc]
                        va = cache[a >> 1] ^ (a & 1)
                        vb = cache[b_lit >> 1] ^ (b_lit & 1)
                        cache[cur] = va & vb
                    else:
                        a, b_lit = mgr.nodes[cur]  # type: ignore[misc]
                        stack_dfs.append((cur, True))
                        if (a >> 1) not in cache:
                            stack_dfs.append((a >> 1, False))
                        if (b_lit >> 1) not in cache:
                            stack_dfs.append((b_lit >> 1, False))
                val = cache[nid]
            return val ^ (lit & 1)

        for m in range(n_layers):
            for c in range(3):
                got = sum((eval_lit(tr.o_layers[m][c][b]) << b) for b in range(16))
                assert got == int(st.o[m, c])

    # Test 4: Formaler Beweis auf modulativem L2-Schaltkreis
    # L1 setzt abhaengig von LSB(L0) ab Takt 2 entweder Bit 0=0 (ADD(down, down) -> gerade)
    # oder Bit 0=1 (XOR(down, ~down) = 0xFFFF -> ungerade)
    lg_proof = np.zeros((2, 2, 4), dtype=np.uint16)
    # L0 mod 0: NOP; mod 1: ADD(down, down) -> immer gerade!
    # Eigentlich umgekehrt: L1 mod0 pc0=SET_ONE -> L1.o=1 -> L0 fuehrt Mod 1 (ADD(down, down)) aus!
    lg_proof[1, 0, 0] = encode_instruction(Op.SET_ONE)
    lg_proof[0, 1, 1] = encode_instruction(Op.ADD, Src.DOWN, 0, Src.DOWN, 0)

    mgr_p = AIGManager()
    sym_d = [mgr_p.new_bv16(f"d[{c}]") for c in range(3)]
    tr_p = unroll_stack_symbolic(
        mgr_p, topo, lg_proof, num_layers=2, ticks=2,
        i_down_per_tick=[sym_d, sym_d], o_init_mode="zero", coupling_mode="modulative",
    )
    # Behaupte: L0[0] muss nach Takt 2 immer gerade sein (Bit 0 == 0) fuer ALLE 2^48 Eingaben!
    res = prove_always_true(mgr_p, mgr_p.neg(tr_p.o_layers[0][0][0]))
    assert res.status == "PROVED"
