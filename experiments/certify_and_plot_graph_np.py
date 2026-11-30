"""Experiment 20 Zertifizierung (src/prove.py) & Publikationsgrafiken fuer Track C (Max-Cut & MIS)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.graph_gui import render_graph_duel_frame_pil
from src.graph_np import (
    LANES7,
    MAXCUT_MASK7,
    GraphPIGNN,
    GraphTopology,
    build_maxcut_cert_genome,
    build_mis_cert_genome,
    compute_spring_layout,
    count_graph_active_words,
    eval_pignn_maxcut,
    evaluate_graph_genome,
    evaluate_maxcut_o,
    evaluate_mis_o,
    format_graph_rom,
    rollout_graph_trace,
    sample_3regular_graphs,
)
from src.isa import Op, Src, encode_instruction
from src.prove import CONST_FALSE, AIGManager, prove_always_true, unroll_stack_symbolic

SIZES = (10, 20, 40, 80, 160)


def _star4_topology() -> GraphTopology:
    """4-Knoten-Topologie: Zelle 0 hat Nachbarn 1, 2, 3 (universell fuer jeden d=3 Knoten)."""
    nbrs = np.array(
        [
            [1, 2, 3],
            [0, 2, 3],
            [0, 1, 3],
            [0, 1, 2],
        ],
        dtype=np.int32,
    )
    return GraphTopology(nbrs)


def _symbolic_neighborhood_rollout(
    mgr: AIGManager,
    genome_1mod: np.ndarray,
    n0_bv: tuple[int, ...],
    n1_bv: tuple[int, ...],
    n2_bv: tuple[int, ...],
    down_val: int,
) -> tuple[int, ...]:
    """Laedt bei t=0 symbolische Nachbar-Spins in Zellen 1..3 und fuehrt t=1..L das ROM auf Zelle 0 aus."""
    g = np.asarray(genome_1mod, dtype=np.uint16) & np.uint16(0x0FFF)
    mod_len = int(g.shape[1])
    total_len = mod_len + 1
    mem = np.zeros((4, 1, total_len), dtype=np.uint16)
    load_down = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    mem[1, 0, 0] = load_down
    mem[2, 0, 0] = load_down
    mem[3, 0, 0] = load_down
    mem[0, 0, 1:] = g[0]

    d_const = mgr.bv_const(down_val)
    zero_bv = mgr.bv_const(0)
    tick0 = [d_const, n0_bv, n1_bv, n2_bv]
    tick_rest = [d_const, zero_bv, zero_bv, zero_bv]
    trace = unroll_stack_symbolic(
        mgr,
        _star4_topology(),
        mem,
        num_layers=1,
        ticks=total_len,
        i_down_per_tick=[tick0] + [tick_rest] * mod_len,
        o_init_mode="zero",
    )
    return trace.o_layers[0][0]


def _verify_maxcut_theorems(label: str, genome: np.ndarray) -> dict[str, Any]:
    print(f"\n=== Formale Verifikation [{label}] Max-Cut (7 SIMD-Lanes, universell ueber alle d=3 Graphen) ===", flush=True)
    lane_set = set(int(b) for b in LANES7)

    # Thm MC-1: 7-Lane Anti-Majority & Zero-Masking auf Nicht-Lanes (2^21 = 2.097.152 Zustaende)
    mgr1 = AIGManager()
    n_bvs = []
    for k in range(3):
        bits = [mgr1.new_var(f"n{k}[{b}]") if b in lane_set else CONST_FALSE for b in range(16)]
        n_bvs.append(tuple(bits))
    o_out = _symbolic_neighborhood_rollout(mgr1, genome, n_bvs[0], n_bvs[1], n_bvs[2], int(MAXCUT_MASK7))

    conds = []
    for b in range(16):
        if b in lane_set:
            a, c, d = n_bvs[0][b], n_bvs[1][b], n_bvs[2][b]
            maj = mgr1.or_(mgr1.or_(mgr1.and_(a, c), mgr1.and_(a, d)), mgr1.and_(c, d))
            anti_maj = mgr1.neg(maj)
            conds.append(mgr1.neg(mgr1.xor_(o_out[b], anti_maj)))
        else:
            conds.append(mgr1.neg(o_out[b]))
    prop1 = conds[0]
    for p in conds[1:]:
        prop1 = mgr1.and_(prop1, p)
    r1 = prove_always_true(mgr1, prop1)
    print(f"  [{r1.status:7s}] Thm MC-1: 7-Lane Anti-Majority (2^21 Zustaende) | {r1.tier} | vars={r1.cone_vars}, t={r1.time_sec:.4f}s", flush=True)

    # Thm MC-2: Lane-0 Cross-Talk Isolation (Flippen der Lanes 1..6 laesst Lane 0 exakt unveraendert)
    mgr2 = AIGManager()
    n_a, n_b = [], []
    for k in range(3):
        b0 = mgr2.new_var(f"n{k}[0]")
        ba = [b0] + [mgr2.new_var(f"na{k}[{b}]") if b in lane_set else CONST_FALSE for b in range(1, 16)]
        bb = [b0] + [mgr2.new_var(f"nb{k}[{b}]") if b in lane_set else CONST_FALSE for b in range(1, 16)]
        n_a.append(tuple(ba))
        n_b.append(tuple(bb))
    oa = _symbolic_neighborhood_rollout(mgr2, genome, n_a[0], n_a[1], n_a[2], int(MAXCUT_MASK7))
    ob = _symbolic_neighborhood_rollout(mgr2, genome, n_b[0], n_b[1], n_b[2], int(MAXCUT_MASK7))
    r2 = prove_always_true(mgr2, mgr2.neg(mgr2.xor_(oa[0], ob[0])))
    print(f"  [{r2.status:7s}] Thm MC-2: Lane-0 Cross-Talk Isolation | {r2.tier} | vars={r2.cone_vars}, t={r2.time_sec:.4f}s", flush=True)

    # Thm MC-3: Exakte Z2 Spin-Flip-Symmetrie (Invertieren aller 7 Lanes invertiert alle 7 Outputs)
    mgr3 = AIGManager()
    ns = []
    ns_flip = []
    for k in range(3):
        bits = [mgr3.new_var(f"n{k}[{b}]") if b in lane_set else CONST_FALSE for b in range(16)]
        bits_f = [mgr3.neg(bits[b]) if b in lane_set else CONST_FALSE for b in range(16)]
        ns.append(tuple(bits))
        ns_flip.append(tuple(bits_f))
    o_norm = _symbolic_neighborhood_rollout(mgr3, genome, ns[0], ns[1], ns[2], int(MAXCUT_MASK7))
    o_flip = _symbolic_neighborhood_rollout(mgr3, genome, ns_flip[0], ns_flip[1], ns_flip[2], int(MAXCUT_MASK7))
    sym_cond = None
    for b in LANES7:
        eq_inv = mgr3.neg(mgr3.xor_(o_flip[int(b)], mgr3.neg(o_norm[int(b)])))
        sym_cond = eq_inv if sym_cond is None else mgr3.and_(sym_cond, eq_inv)
    assert sym_cond is not None
    r3 = prove_always_true(mgr3, sym_cond)
    print(f"  [{r3.status:7s}] Thm MC-3: Z2 Spin-Flip-Symmetrie (alle 7 Lanes) | {r3.tier} | vars={r3.cone_vars}, t={r3.time_sec:.4f}s", flush=True)

    return {
        "mc1_anti_majority": {"status": r1.status, "tier": r1.tier, "vars": r1.cone_vars, "time_sec": r1.time_sec},
        "mc2_lane_isolation": {"status": r2.status, "tier": r2.tier, "vars": r2.cone_vars, "time_sec": r2.time_sec},
        "mc3_z2_symmetry": {"status": r3.status, "tier": r3.tier, "vars": r3.cone_vars, "time_sec": r3.time_sec},
    }


def _verify_mis_theorems(label: str, genome: np.ndarray) -> dict[str, Any]:
    print(f"\n=== Formale Verifikation [{label}] MIS (16 SIMD-Lanes = 2^48 Zustaende) ===", flush=True)
    mgr = AIGManager()
    n0 = mgr.new_bv16("n0")
    n1 = mgr.new_bv16("n1")
    n2 = mgr.new_bv16("n2")
    o_out = _symbolic_neighborhood_rollout(mgr, genome, n0, n1, n2, 0x0000)

    # Thm MIS-1: Konfliktfreiheit ueber alle 16 Lanes: (o & n0 == 0) & (o & n1 == 0) & (o & n2 == 0)
    zero16 = mgr.bv_const(0)
    safe_prop = mgr.and_(
        mgr.and_(
            mgr.bv_eq(mgr.bv_and(o_out, n0), zero16),
            mgr.bv_eq(mgr.bv_and(o_out, n1), zero16),
        ),
        mgr.bv_eq(mgr.bv_and(o_out, n2), zero16),
    )
    r1 = prove_always_true(mgr, safe_prop)
    print(f"  [{r1.status:7s}] Thm MIS-1: Universal Conflict-Free Safety (2^48 Zustaende) | {r1.tier} | vars={r1.cone_vars}, t={r1.time_sec:.4f}s", flush=True)

    # Thm MIS-2: Universal Maximality ueber alle 16 Lanes: (~n0 & ~n1 & ~n2) -> o_out
    max_prop = None
    for b in range(16):
        clause = mgr.or_(mgr.or_(mgr.or_(n0[b], n1[b]), n2[b]), o_out[b])
        max_prop = clause if max_prop is None else mgr.and_(max_prop, clause)
    assert max_prop is not None
    r2 = prove_always_true(mgr, max_prop)
    print(f"  [{r2.status:7s}] Thm MIS-2: Universal Maximality (2^48 Zustaende) | {r2.tier} | vars={r2.cone_vars}, t={r2.time_sec:.4f}s", flush=True)

    return {
        "mis1_conflict_free": {"status": r1.status, "tier": r1.tier, "vars": r1.cone_vars, "time_sec": r1.time_sec},
        "mis2_maximality": {"status": r2.status, "tier": r2.tier, "vars": r2.cone_vars, "time_sec": r2.time_sec},
    }


def main() -> None:
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    mc_path = brains_dir / "exp20_graph_maxcut.json"
    mis_path = brains_dir / "exp20_graph_mis.json"
    mc_data = json.loads(mc_path.read_text(encoding="utf-8"))
    mis_data = json.loads(mis_path.read_text(encoding="utf-8"))

    # 1. Evaluiere L1_hom_cert fuer Max-Cut & MIS auf exakt denselben Test-Suiten
    mc_cert = build_maxcut_cert_genome()
    mis_cert = build_mis_cert_genome()

    for task, cert_g, data, seed_base in (
        ("maxcut_3reg", mc_cert, mc_data, 1000),
        ("mis_3reg", mis_cert, mis_data, 2000),
    ):
        scores: dict[str, float] = {}
        for n in SIZES:
            gs = sample_3regular_graphs(30, n, np.random.default_rng(seed_base + n))
            rounds = 24 if n <= 40 else 32
            res = evaluate_graph_genome(cert_g, gs, task, rounds=rounds, rng=np.random.default_rng(7000 + n))
            scores[str(n)] = float(res["best_mean"])
        aw = count_graph_active_words(cert_g)
        cert_row = {
            "name": f"ProveNet L1_hom_cert ({aw}W)",
            "category": "ProveNetCert",
            "mode": "L1_hom_cert",
            "active_words": aw,
            "bytes": 1.5 * aw,
            "rom_bytes": float(cert_g.size * 1.5),
            "scores": scores,
            "genome": cert_g.tolist(),
        }
        data["results"] = [r for r in data["results"] if r.get("mode") != "L1_hom_cert"]
        data["results"].append({k: v for k, v in cert_row.items() if k != "genome"})
        data["L1_hom_cert"] = cert_row
        print(f"\n[{task}] L1_hom_cert ({aw}W = {1.5*aw:.1f} B): " + " | ".join(f"{n}={scores[str(n)]:.4f}" for n in SIZES), flush=True)
        print(format_graph_rom(cert_g), flush=True)

    # 2. Formale Verifikation
    mc_evo_g = np.asarray(mc_data["L1_hom"]["genome"], dtype=np.uint16)
    mis_evo_g = np.asarray(mis_data["L1_hom"]["genome"], dtype=np.uint16)
    mc_data["formal_proofs"] = {
        "L1_hom_evo": _verify_maxcut_theorems("Max-Cut L1_hom (evo)", mc_evo_g),
        "L1_hom_cert": _verify_maxcut_theorems("Max-Cut L1_hom_cert (6.0 B)", mc_cert),
    }
    mis_data["formal_proofs"] = {
        "L1_hom_evo": _verify_mis_theorems("MIS L1_hom (evo)", mis_evo_g),
        "L1_hom_cert": _verify_mis_theorems("MIS L1_hom_cert (3.0 B)", mis_cert),
    }
    mc_path.write_text(json.dumps(mc_data, indent=2), encoding="utf-8")
    mis_path.write_text(json.dumps(mis_data, indent=2), encoding="utf-8")

    # ===================== PLOT 1: SKALIERUNGS-PARETO (N=10..160) =====================
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.7), dpi=180)
    x_pos = np.arange(len(SIZES))

    style_map = {
        "Exact-OPT": ("#0f172a", "--", "P", 9, 2.0),
        "Spectral-Cut (Eig min A)": ("#d97706", "-.", "s", 6, 1.8),
        "Greedy (1-Pass / MinDeg)": ("#64748b", ":", "^", 7, 1.8),
        "Random (Best-of-K)": ("#94a3b8", ":", "v", 6, 1.5),
        "PI-GNN (2L MP)": ("#9333ea", "-", "o", 7, 2.2),
        "L1_hom": ("#0284c7", "--", "D", 6.5, 1.9),
        "L2_hom": ("#0ea5e9", ":", "X", 6.5, 1.7),
        "L1_hom_cert": ("#059669", "-", "*", 11, 2.6),
    }

    for ax, data, title, ylabel, ylims in (
        (axes[0], mc_data, "(a) Max-Cut auf 3-regulaeren Graphen (7-Way SIMD)", "Max-Cut Anteil (geschnittene Kanten / |E|)", (0.39, 0.925)),
        (axes[1], mis_data, "(b) Maximum Independent Set (16-Way SIMD)", "Unabhaengige Knoten / N (0 Konflikte)", (0.28, 0.50)),
    ):
        ax.set_facecolor("#f8fafc")
        ax.grid(True, linestyle="--", alpha=0.35)
        for row in data["results"]:
            key = row.get("mode", row["name"])
            col, ls, mk, ms, lw = style_map.get(key, ("#334155", "-", "o", 6, 1.6))
            ys = [row["scores"][str(n)] for n in SIZES]
            xs_v = [x_pos[i] for i, v in enumerate(ys) if v is not None]
            ys_v = [float(v) for v in ys if v is not None]
            b_lbl = f" ({row['bytes']:g} B)" if row.get("bytes") and row["bytes"] > 0 else ""
            if key == "L1_hom_cert":
                lbl = f"{row['name']} | PROVED"
            elif key == "PI-GNN (2L MP)":
                lbl = f"PI-GNN (2756 B fp32)"
            else:
                lbl = f"{row['name']}{b_lbl}"
            ax.plot(xs_v, ys_v, color=col, ls=ls, marker=mk, markersize=ms, lw=lw, label=lbl, zorder=6 if key == "L1_hom_cert" else 4)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["10\n(Train)", "20\n(Zero-Shot)", "40\n(Zero-Shot)", "80\n(Zero-Shot)", "160\n(Zero-Shot)"])
        ax.set_xlabel("Graphengroesse N (Training ausschliesslich auf N=10)", fontweight="bold")
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_ylim(*ylims)
        ax.set_title(title, fontweight="bold", pad=10)
        ax.legend(
            loc="lower center" if data is mc_data else "upper right",
            fontsize=7.3 if data is mc_data else 7.6,
            framealpha=0.95,
            ncol=2 if data is mc_data else 1,
        )

    fig.suptitle("ProveNet Track C vs. Baselines & PI-GNN: Zero-Shot NP-Graphenskalierung (N=10 -> N=160)", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    fig.savefig(img_dir / "exp20_np_scaling_pareto.png", dpi=180)
    plt.close(fig)

    # ===================== PLOT 2: LIVE-RELAXATIONSKURVEN (N=40) =====================
    g40 = sample_3regular_graphs(1, 40, np.random.default_rng(1040))[0]
    hist_mc = rollout_graph_trace(mc_cert, g40, "maxcut_3reg", rounds=24, rng=np.random.default_rng(77))
    hist_mis = rollout_graph_trace(mis_cert, g40, "mis_3reg", rounds=24, rng=np.random.default_rng(88))

    r_ax = np.arange(hist_mc.shape[0])
    mc_lanes = np.array([evaluate_maxcut_o(hist_mc[t], g40)[0] for t in range(hist_mc.shape[0])])
    mc_best = np.max(mc_lanes, axis=1)

    mis_valid = np.array([evaluate_mis_o(hist_mis[t], g40)[0] for t in range(hist_mis.shape[0])])
    mis_conf = np.array([evaluate_mis_o(hist_mis[t], g40)[1] for t in range(hist_mis.shape[0])])
    mis_best_valid = np.max(mis_valid, axis=1)
    mis_mean_conf = np.mean(mis_conf, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=180)
    axes[0].set_facecolor("#f8fafc")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    for l_i in range(7):
        axes[0].plot(r_ax, mc_lanes[:, l_i], lw=1.2, alpha=0.65, color="#38bdf8", label="7 parallele Bit-Lanes" if l_i == 0 else None)
    axes[0].plot(r_ax, mc_best, "-o", markersize=4, lw=2.5, color="#059669", label="Best-of-7 SIMD-Max")
    axes[0].set_xlabel("Luby Unabhaengigkeits-Runde", fontweight="bold")
    axes[0].set_ylabel("Geschnittene Kanten / |E|", fontweight="bold")
    axes[0].set_title("(a) Max-Cut Relaxation auf N=40 (monotone Verbesserung)", fontweight="bold", pad=10)
    axes[0].legend(loc="lower right", fontsize=8.3)

    axes[1].set_facecolor("#f8fafc")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    ax2 = axes[1].twinx()
    l1 = axes[1].plot(r_ax, mis_best_valid, "-o", markersize=4, lw=2.4, color="#059669", label="Best-of-16 gueltige MIS-Groesse / N")
    l2 = ax2.plot(r_ax, mis_mean_conf, "--s", markersize=4, lw=2.0, color="#dc2626", label="Mittl. Kantenkonflikte / Lane")
    axes[1].set_xlabel("Luby Unabhaengigkeits-Runde", fontweight="bold")
    axes[1].set_ylabel("Gueltiger Independent-Set Anteil", fontweight="bold", color="#059669")
    ax2.set_ylabel("Konflikte pro Lane", fontweight="bold", color="#dc2626")
    first_valid_r = int(np.flatnonzero(mis_best_valid > 0)[0]) if np.any(mis_best_valid > 0) else -1
    all_clear_r = int(np.flatnonzero(mis_mean_conf == 0)[0]) if np.any(mis_mean_conf == 0) else -1
    axes[1].set_title(
        f"(b) 16-Wege SIMD MIS Relaxation auf N=40 (Gueltig @ r={first_valid_r}, alle 16 @ r={all_clear_r})",
        fontweight="bold",
        pad=10,
    )
    lns = l1 + l2
    axes[1].legend(lns, [l.get_label() for l in lns], loc="center right", fontsize=8.2)

    fig.suptitle("Bit-parallele Zell-Relaxation in einem einzelnen uint16-Register (N=40)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(img_dir / "exp20_np_relaxation_curves.png", dpi=180)
    plt.close(fig)

    # ===================== PLOT 3: ANIMIERTES MAX-CUT DUELL-GIF (N=40) =====================
    pignn_mc = GraphPIGNN(4, 16, "PI-GNN (maxcut)", np.random.default_rng(0))
    for p_arr, saved in zip(pignn_mc.params_list(), mc_data["pignn_params"]):
        p_arr[...] = np.asarray(saved, dtype=np.float64)
    gnn_sc, gnn_spins = eval_pignn_maxcut(pignn_mc, g40, np.random.default_rng(4040), restarts=7)
    pos40 = compute_spring_layout(g40)

    best_lane = int(np.argmax(mc_lanes[-1]))
    bit_pos = int(LANES7[best_lane])
    frames = []
    for rd in list(range(hist_mc.shape[0])) + [hist_mc.shape[0] - 1] * 8:
        pn_st = ((hist_mc[rd] >> bit_pos) & 1).astype(np.int32)
        pn_sc = float(mc_lanes[rd, best_lane])
        frames.append(
            render_graph_duel_frame_pil(
                nbrs=g40,
                pos=pos40,
                pn_state=pn_st,
                gnn_state=gnn_spins,
                task="maxcut_3reg",
                round_idx=rd,
                total_rounds=hist_mc.shape[0] - 1,
                pn_score=pn_sc,
                gnn_score=gnn_sc,
                opt_score=None,
                title_left="ProveNet L1_hom_cert (4W = 6.0 B | Thm MC1-3 PROVED)",
                title_right="PI-GNN 2-Layer (2.76 KB fp32 | Zero-Shot)",
            )
        )
    frames[0].save(
        img_dir / "exp20_maxcut_duel.gif",
        save_all=True,
        append_images=frames[1:],
        duration=170,
        loop=0,
    )

    for fname in (
        "exp20_np_scaling_pareto.png",
        "exp20_np_relaxation_curves.png",
        "exp20_maxcut_duel.gif",
    ):
        shutil.copy2(img_dir / fname, artifact_dir / fname)
    print("TRACK_C_CERTIFICATION_AND_VISUALS_DONE", flush=True)


if __name__ == "__main__":
    main()
