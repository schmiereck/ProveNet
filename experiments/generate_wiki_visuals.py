"""Erzeugt datengetriebene Uebersichtsgrafiken fuer die Wiki-Forschungsseiten (Exp. 1-16)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.dissect import build_custom_tmaze_batch, build_exhaustive_sum2_eq, rollout_world_trace, run_brain
from src.env import Environment
from src.physics_eval import load_universe_genome
from src.stack import LayerStack, build_harvester_genome
from src.topology import HexGrid2D, Ring1D


def _make_universe_env(genome: np.ndarray, topo, alpha: float, beta: float, seed: int) -> Environment:
    """Baut exakt dasselbe homogene Universum wie `evaluate_universe` (o=0, ohne Mutation/Uebernahme)."""
    g_arr = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    n = topo.num_cells
    rng = np.random.default_rng(seed)
    raw = 1.0 + rng.uniform(-0.15, 0.15, size=n)
    r_init = raw * (float(n) / float(raw.sum()))
    stack = LayerStack(
        topology=topo, num_layers=2, autonomous_top=True,
        num_mods=g_arr.shape[0], mod_len=g_arr.shape[1],
        init_mode="zero", shared_genome=g_arr, rng=np.random.default_rng(seed),
    )
    return Environment(
        topology=topo, stack=stack, alpha=alpha, p_max=0.25, clock_threshold=1.0,
        beta=beta, mutation_rate=0.0, sensor_scale=1000.0, r_starve=0.0, gamma=2.0,
        copy_mutation_rate=0.0, R_init=r_init, rng=np.random.default_rng(seed),
    )


def _make_physics_kymographs(img_dir: Path) -> None:
    best_r1d = load_universe_genome(_PROJECT_ROOT / "experiments" / "genomes" / "best_ring1d.json")
    best_t2d = load_universe_genome(_PROJECT_ROOT / "experiments" / "genomes" / "best_tri2d.json")
    harv_g = build_harvester_genome(4, 16)

    # 1a: Ring1D(64) Edge-of-Chaos Kymograph (alpha=0.10, beta=0.02)
    env_stat = _make_universe_env(best_r1d["genome"], Ring1D(64), 0.10, 0.02, 819)
    kymo_stat = np.zeros((220, 64), dtype=np.float64)
    for t in range(220):
        kymo_stat[t] = env_stat.R
        env_stat.step()

    # 1b: HexGrid2D(32, 32) Phasentrennung nach 240 Takten
    env_2d = _make_universe_env(best_t2d["genome"], HexGrid2D(32, 32), 0.10, 0.02, 819)
    for _ in range(240):
        env_2d.step()
    grid_2d = env_2d.R.reshape(32, 32)

    # 1c: Harvester Solitonen-Wanderwelle bei alpha=0.02, beta=0.005
    env_sol = _make_universe_env(harv_g, Ring1D(64), 0.02, 0.005, 101)
    kymo_sol = np.zeros((220, 64), dtype=np.float64)
    for t in range(220):
        kymo_sol[t] = env_sol.R
        env_sol.step()

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7), dpi=180)

    im0 = axes[0].imshow(kymo_stat, aspect="auto", cmap="inferno", origin="lower", vmin=0.0, vmax=4.5)
    axes[0].set_title("(a) Ring1D(64): Stationaere Energie-Sterne\n(best_ring1d, Fit=0.9167, alpha=0.10)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Zell-Index x", fontweight="bold")
    axes[0].set_ylabel("Zeit t [Takte]", fontweight="bold")
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="R(x)")

    im1 = axes[1].imshow(grid_2d, aspect="equal", cmap="magma", origin="lower", vmin=0.0, vmax=4.0)
    axes[1].set_title("(b) HexGrid2D(32x32): Lokale Energie-Peaks\n(best_tri2d, Fit=0.9002, t=240)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Spalte c", fontweight="bold")
    axes[1].set_ylabel("Zeile r", fontweight="bold")
    fig.colorbar(im1, ax=axes[1], shrink=0.82, label="R(r, c)")

    im2 = axes[2].imshow(kymo_sol, aspect="auto", cmap="viridis", origin="lower", vmin=0.0, vmax=4.5)
    axes[2].set_title("(c) Ring1D(64): Harvester Wander-Welle\n(alpha=0.02, beta=0.005 | ShCorr=0.937)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Zell-Index x", fontweight="bold")
    axes[2].set_ylabel("Zeit t [Takte]", fontweight="bold")
    fig.colorbar(im2, ax=axes[2], shrink=0.82, label="R(x)")

    fig.suptitle("Emergente Physik & Thermodynamische Energie-Bündelung (Homogenes 128-B-ROM, Summe R = const)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(img_dir / "wiki_physics_kymographs.png", dpi=180)
    plt.close(fig)


def _make_dissection_and_tmaze(img_dir: Path) -> None:
    # 2a: sum2_eq erschöpfende Kurve (6.525 Tripel)
    sum2_data = json.loads((_PROJECT_ROOT / "experiments" / "brains" / "ladder_L1_het_sum2_eq_pruned.json").read_text(encoding="utf-8"))
    sum2_g = np.asarray(sum2_data["genome"], dtype=np.uint16)
    x_all, y_all = build_exhaustive_sum2_eq()
    preds_u16, _ = run_brain(sum2_g, x_all, num_layers=1, ticks=12)
    preds = preds_u16.astype(np.float64)
    tpr_meas = float(np.mean(preds[y_all == 1]))
    print(f"  sum2_eq exhaustive: N={len(y_all)} acc={float(np.mean(preds == y_all)):.4f} TPR={tpr_meas:.4f}", flush=True)
    diffs = x_all[:, 2].astype(np.int32) - (x_all[:, 0].astype(np.int32) + x_all[:, 1].astype(np.int32))
    d_vals = list(range(-12, 13))
    p_pred1 = [float(np.mean(preds[diffs == d])) for d in d_vals]

    # 2b: T-Maze Embodied Memory Trajektorien (cue=1 vs cue=255 auf start_r=6)
    tm_data = json.loads((_PROJECT_ROOT / "experiments" / "brains" / "world_L1_hom_tmaze_mem_pruned.json").read_text(encoding="utf-8"))
    tm_g = np.asarray(tm_data["genome"], dtype=np.uint16)
    tm_batch = build_custom_tmaze_batch(start_rows=(6,))
    tr_left = rollout_world_trace(tm_g, tm_batch, ep_idx=0)   # cue = 1
    tr_right = rollout_world_trace(tm_g, tm_batch, ep_idx=1)  # cue = 255
    start_rc = (int(tm_batch.start_pos[0, 0]), int(tm_batch.start_pos[0, 1]))
    path_l = [start_rc] + [tuple(step["pos_after"]) for step in tr_left]
    path_r = [start_rc] + [tuple(step["pos_after"]) for step in tr_right]
    print(f"  T-Maze sr=6: cue=1 -> {path_l[-1]} in {len(tr_left)} Schritten | cue=255 -> {path_r[-1]} in {len(tr_right)} Schritten", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)

    # Panel A
    ax0 = axes[0]
    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, linestyle="--", alpha=0.35)
    colors_bar = [
        "#059669" if d == 0 else ("#dc2626" if d in (-8, 8) else ("#0284c7" if d % 2 == 0 else "#94a3b8"))
        for d in d_vals
    ]
    ax0.bar(d_vals, [p * 100.0 for p in p_pred1], color=colors_bar, edgecolor="#0f172a", linewidth=0.6)
    ax0.annotate("Exakt diff=0\n(92.9% TPR)", (0, 92.9), xytext=(2.2, 95.0), fontsize=8.2, fontweight="bold", color="#065f46",
                 arrowprops={"arrowstyle": "->", "color": "#059669"})
    ax0.annotate("JUMP % 8 Aliasing\n(-8: 93.1%, +8: 92.1%)", (8, 92.1), xytext=(0.9, 66.0), fontsize=8.0, fontweight="bold", color="#991b1b",
                 arrowprops={"arrowstyle": "->", "color": "#dc2626"})
    ax0.annotate("Alle ungeraden diff:\nexakt 0.0%!", (-3, 0.5), xytext=(-7.3, 56.0), fontsize=8.0, color="#334155",
                 arrowprops={"arrowstyle": "->", "color": "#475569"})
    ax0.set_xlabel("Differenz T - (w0 + w1)", fontweight="bold")
    ax0.set_ylabel("P(Vorhersage = 1) [%]", fontweight="bold")
    ax0.set_title("(a) Sezierung sum2_eq (51 aktive Woerter | 6.525 Tripel)", fontweight="bold", pad=10)
    ax0.set_ylim(0, 108)

    # Panel B: 9x9 T-Maze Grid + Pfade
    ax1 = axes[1]
    maze = np.ones((9, 9), dtype=np.float32)  # 1 = Wand
    for rr in range(1, 8):
        maze[rr, 4] = 0.0  # Mittelgang
    for cc in range(1, 8):
        maze[1, cc] = 0.0  # T-Querbalken
    ax1.imshow(maze, cmap="Greys", vmin=0.0, vmax=1.2, origin="upper")
    for x_g in np.arange(-0.5, 9, 1):
        ax1.axvline(x_g, color="#cbd5e1", lw=0.6)
        ax1.axhline(x_g, color="#cbd5e1", lw=0.6)

    lr_r = [p[0] - 0.09 for p in path_l]
    lr_c = [p[1] - 0.09 for p in path_l]
    rr_r = [p[0] + 0.09 for p in path_r]
    rr_c = [p[1] + 0.09 for p in path_r]
    ax1.plot(lr_c, lr_r, "-o", color="#0284c7", lw=2.3, markersize=4.5, label="cue=1 -> direkt Links (10 Schritte)")
    ax1.plot(rr_c, rr_r, "-s", color="#d97706", lw=2.3, markersize=4.5, label="cue=255 -> 3x Rechtswand-Puffer -> Rechts (14 Schr.)")
    ax1.scatter([1, 7, 4], [1, 1, 6], c=["#0284c7", "#d97706", "#16a34a"], s=[120, 120, 120], zorder=6, edgecolors="black")
    lbl_box = {"facecolor": "white", "edgecolor": "#94a3b8", "boxstyle": "round,pad=0.2", "alpha": 0.95}
    ax1.text(1, 0.32, "Ziel L (1,1)", ha="center", fontsize=8.0, fontweight="bold", color="#0369a1", bbox=lbl_box)
    ax1.text(7, 0.32, "Ziel R (1,7)", ha="center", fontsize=8.0, fontweight="bold", color="#b45309", bbox=lbl_box)
    ax1.text(4, 7.05, "Start (6,4)", ha="center", fontsize=8.0, fontweight="bold", color="#15803d", bbox=lbl_box)
    ax1.set_xticks(range(9))
    ax1.set_yticks(range(9))
    ax1.set_title("(b) T-Maze Embodied Memory (7 aktive Woerter = 10.5 B)", fontweight="bold", pad=10)
    ax1.legend(loc="lower center", fontsize=8.0, framealpha=0.95)

    fig.suptitle("Mechanistische Sezierung & Verkörpertes Arbeitsgedächtnis (Exp. 8 & Exp. 10)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(img_dir / "wiki_dissection_and_tmaze.png", dpi=180)
    plt.close(fig)


def _make_coevolution_elo_ladder(img_dir: Path) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=180)

    # Panel A: Breakthrough 5x5 Elo-Leiter (verifiziert aus RESEARCH_LOG Exp. 11, 12, 16)
    bt_names = [
        "RandomBot\n(Referenz)",
        "L1_het\n(Policy)",
        "HeuristicBot\n(1-Ply Ref.)",
        "L1_hom Pruned\n(2W = 3.0 B)",
        "L2_hom->L0\n(6W = 9.0 B)",
        "AlphaBeta d=2\n(Referenz)",
        "AlphaBeta d=3\n(Referenz)",
    ]
    bt_elos = [1000.0, 1529.4, 1621.2, 1670.9, 1749.1, 1879.0, 2005.8]
    bt_cols = ["#94a3b8", "#38bdf8", "#64748b", "#0284c7", "#059669", "#a855f7", "#7e22ce"]

    y_pos = np.arange(len(bt_names))
    axes[0].set_facecolor("#f8fafc")
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.35)
    axes[0].barh(y_pos, bt_elos, color=bt_cols, edgecolor="#0f172a", height=0.62)
    for y_i, val in enumerate(bt_elos):
        axes[0].text(val + 18, y_i, f"{val:.1f}", va="center", fontsize=8.4, fontweight="bold")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(bt_names)
    axes[0].set_xlim(900, 2180)
    axes[0].set_xlabel("Kalibrierte Elo (Random = 1000)", fontweight="bold")
    axes[0].set_title("(a) 5x5 Breakthrough: 3-B Capture & 9-B L2->L0 Rekord", fontweight="bold", pad=10)

    # Panel B: 6x6 Mini-Dame (verifiziert aus RESEARCH_LOG Exp. 13, 14, 15)
    ch_names = [
        "HeuristicBot\n(1-Ply Ref.)",
        "RandomBot\n(Referenz)",
        "L1_hom Policy\n(4W = 6.0 B)",
        "L1_hom_val\n(Peak Gen 50)",
        "L1_zero_signed\n(4W = 6.0 B)",
        "AlphaBeta d=2\n(Referenz)",
        "Blondie24 1-Op\n(1W = 1.5 B!)",
        "AlphaBeta d=4\n(Referenz)",
    ]
    ch_elos = [936.1, 1000.0, 1194.6, 1223.6, 1296.8, 1407.2, 1465.9, 1547.6]
    ch_cols = ["#64748b", "#94a3b8", "#38bdf8", "#0ea5e9", "#0284c7", "#a855f7", "#059669", "#7e22ce"]

    y_pos2 = np.arange(len(ch_names))
    axes[1].set_facecolor("#f8fafc")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.35)
    axes[1].barh(y_pos2, ch_elos, color=ch_cols, edgecolor="#0f172a", height=0.62)
    for y_i, val in enumerate(ch_elos):
        axes[1].text(val + 14, y_i, f"{val:.1f}", va="center", fontsize=8.4, fontweight="bold")
    axes[1].set_yticks(y_pos2)
    axes[1].set_yticklabels(ch_names)
    axes[1].set_xlim(850, 1690)
    axes[1].set_xlabel("Kalibrierte Elo (Random = 1000)", fontweight="bold")
    axes[1].set_title("(b) 6x6 Mini-Dame: 1.5-Byte Blondie24 mit Elo ueber AB(d=2)", fontweight="bold", pad=10)

    fig.suptitle("Kompetitive Co-Evolution & Hierarchische Selbst-Kompilierung (Exp. 11–16)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(img_dir / "wiki_coevolution_elo_ladder.png", dpi=180)
    plt.close(fig)


def main() -> None:
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    _make_physics_kymographs(img_dir)
    _make_dissection_and_tmaze(img_dir)
    _make_coevolution_elo_ladder(img_dir)

    for fname in (
        "wiki_physics_kymographs.png",
        "wiki_dissection_and_tmaze.png",
        "wiki_coevolution_elo_ladder.png",
    ):
        shutil.copy2(img_dir / fname, artifact_dir / fname)
    print("WIKI_VISUALS_GENERATED", flush=True)


if __name__ == "__main__":
    main()
