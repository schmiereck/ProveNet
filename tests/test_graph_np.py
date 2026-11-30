"""Tests fuer Track C: 3-regulaere Graphen, Luby-Clocking, Exact-OPT, PI-GNN Backprop & Minimal-ROMs."""

import numpy as np

from src.graph_gui import render_graph_duel_frame_pil
from src.graph_np import (
    GraphPIGNN,
    GraphTopology,
    build_maxcut_cert_genome,
    build_mis_cert_genome,
    compute_spring_layout,
    evaluate_graph_genome,
    evaluate_maxcut_o,
    evaluate_mis_o,
    exact_maxcut_3reg,
    exact_mis_3reg,
    rollout_graph_trace,
    sample_3regular_graphs,
    sample_luby_masks,
)


def _bruteforce_mis(nbrs: np.ndarray) -> int:
    n = nbrs.shape[0]
    best = 0
    for mask in range(1 << n):
        ok = True
        for u in range(n):
            if (mask >> u) & 1:
                for v in nbrs[u]:
                    if (mask >> int(v)) & 1:
                        ok = False
                        break
                if not ok:
                    break
        if ok:
            best = max(best, mask.bit_count())
    return best


def test_3regular_graphs_luby_independent_and_exact_mis() -> None:
    rng = np.random.default_rng(123)
    gs = sample_3regular_graphs(10, 10, rng)
    assert gs.shape == (10, 10, 3)

    for bi in range(10):
        nbrs = gs[bi]
        topo = GraphTopology(nbrs)
        assert topo.num_cells == 10 and topo.num_neighbors == 3
        for u in range(10):
            row = list(map(int, nbrs[u]))
            assert len(set(row)) == 3 and u not in row
            for v in row:
                assert u in nbrs[v]
        # Branch-and-Bound vs. Brute-Force 2^10
        assert exact_mis_3reg(nbrs) == _bruteforce_mis(nbrs)

    # Luby-Clocking darf niemals zwei adjazente Knoten gleichzeitig aktivieren
    luby = sample_luby_masks(gs, rounds=20, rng=rng)
    assert luby.shape == (20, 10, 10)
    for rd in range(20):
        for bi in range(10):
            act = luby[rd, bi]
            assert not np.any(act[:, None] & act[gs[bi]])

    pos = compute_spring_layout(gs[0])
    assert pos.shape == (10, 2) and np.all(np.isfinite(pos))


def test_cert_roms_monotonic_maxcut_and_conflict_free_mis() -> None:
    rng = np.random.default_rng(42)
    mc_g = build_maxcut_cert_genome()
    gs10 = sample_3regular_graphs(12, 10, rng)

    ratios = []
    for i in range(12):
        hist = rollout_graph_trace(mc_g, gs10[i], "maxcut_3reg", rounds=20, rng=np.random.default_rng(50 + i))
        # Cut in jeder einzelnen Luby-Runde & Lane streng nicht-fallend!
        prev_cuts = evaluate_maxcut_o(hist[0], gs10[i])[0]
        for rd in range(1, hist.shape[0]):
            cur_cuts = evaluate_maxcut_o(hist[rd], gs10[i])[0]
            assert np.all(cur_cuts >= prev_cuts - 1e-12)
            prev_cuts = cur_cuts
        best_cut_edges = round(float(prev_cuts.max()) * 15.0)
        ratios.append(best_cut_edges / exact_maxcut_3reg(gs10[i]))
    assert float(np.mean(ratios)) >= 0.95

    mis_g = build_mis_cert_genome()
    for n in (10, 20):
        gs = sample_3regular_graphs(8, n, np.random.default_rng(100 + n))
        res = evaluate_graph_genome(mis_g, gs, "mis_3reg", rounds=24, rng=np.random.default_rng(77))
        assert float(res["zero_conf_lane_frac"]) == 1.0
        assert float(res["best_mean"]) >= 0.33


def test_pignn_finite_difference_gradients_exact() -> None:
    rng = np.random.default_rng(7)
    nbrs = sample_3regular_graphs(1, 10, rng)[0]
    x = rng.normal(0.0, 1.0, size=(10, 4))

    for task in ("maxcut_3reg", "mis_3reg"):
        net = GraphPIGNN(in_dim=4, hidden_dim=8, rng=np.random.default_rng(9))
        p0 = net.forward(x, nbrs)
        _, grads = net.loss_and_grad(p0, nbrs, task)
        eps = 1e-6
        max_err = 0.0
        for p_arr, g_arr in zip(net.params_list(), grads):
            for idx in list(np.ndindex(p_arr.shape))[:6]:
                old = p_arr[idx]
                p_arr[idx] = old + eps
                lp, _ = net.loss_and_grad(net.forward(x, nbrs), nbrs, task)
                p_arr[idx] = old - eps
                lm, _ = net.loss_and_grad(net.forward(x, nbrs), nbrs, task)
                p_arr[idx] = old
                num_g = (lp - lm) / (2.0 * eps)
                max_err = max(max_err, abs(num_g - float(g_arr[idx])))
        assert max_err < 1e-6

    frame = render_graph_duel_frame_pil(
        nbrs,
        compute_spring_layout(nbrs),
        pn_state=np.array([0, 1] * 5, dtype=np.int32),
        gnn_state=np.array([1, 0] * 5, dtype=np.int32),
        task="maxcut_3reg",
        round_idx=5,
        total_rounds=24,
        pn_score=0.87,
        gnn_score=0.80,
        opt_score=0.87,
    )
    assert frame.size == (920, 480)
