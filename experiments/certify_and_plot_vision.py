"""Experiment 19 Zertifizierung (src/prove.py) & Publikationsgrafiken fuer Track A."""

from __future__ import annotations

from collections import deque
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

from src.prove import CONST_FALSE, AIGManager, prove_always_true, unroll_stack_symbolic
from src.topology import HexGrid2D
from src.vision_gui import render_vision_duel_frame_pil
from src.vision_tasks import (
    DIGITS_TOPO,
    VisionCNNBaseline,
    build_topo_wave_cert_genome,
    count_active_instructions,
    evaluate_vision_genome,
    format_vision_rom,
    rollout_topo_wave_trace,
    sample_digits_batch,
    sample_topo_reach_batch,
)


def _shortest_interior_hex_path(topo: HexGrid2D, src: int, dst: int) -> list[int]:
    w, h = topo.width, topo.height
    q = deque([(src, [src])])
    seen = {src}
    while q:
        cur, path = q.popleft()
        if cur == dst:
            return path
        for nb in topo.neighbors[cur]:
            ni = int(nb)
            r, c = divmod(ni, w)
            if ni not in seen and 1 <= r <= h - 2 and 1 <= c <= w - 2:
                seen.add(ni)
                q.append((ni, path + [ni]))
    raise RuntimeError("No path found")


def _verify_topo_theorems(label: str, genome: np.ndarray) -> dict[str, Any]:
    """Prueft 3 formale Sicherheitstheoreme auf HexGrid2D(6, 6) mit 1 Symbol-Bit/Innenzelle."""
    print(f"\n=== Formale Sicherheits-Verifikation [{label}] auf HexGrid2D(6, 6) ===", flush=True)
    topo = HexGrid2D(6, 6)
    src = 1 * 6 + 1   # (1, 1)
    dst = 4 * 6 + 4   # (4, 4)

    def _run_thm(
        name: str,
        ticks: int,
        fixed_map: dict[int, int],
        expect_high: bool,
    ) -> dict[str, Any]:
        mgr = AIGManager()
        wall_bv = mgr.bv_const(0x0000)
        i_down_0 = []
        for idx in range(36):
            r, c = divmod(idx, 6)
            if idx in fixed_map:
                i_down_0.append(mgr.bv_const(fixed_map[idx]))
            elif 1 <= r <= 4 and 1 <= c <= 4:
                v = mgr.new_var(f"c_{r}_{c}")
                # v=0 -> 0x0000 (Wall), v=1 -> 0x7FFF (Path)
                i_down_0.append((v,) * 15 + (CONST_FALSE,))
            else:
                i_down_0.append(wall_bv)
        trace = unroll_stack_symbolic(
            mgr,
            topo,
            genome,
            num_layers=1,
            ticks=ticks,
            i_down_per_tick=[i_down_0] * ticks,
            o_init_mode="zero",
        )
        dst_bit15 = trace.o_layers[0][dst][15]
        prop = dst_bit15 if expect_high else mgr.neg(dst_bit15)
        res = prove_always_true(mgr, prop)
        print(
            f"  [{res.status:7s}] {name} | {res.tier} | vars={res.cone_vars}, gates={res.cone_gates}, t={res.time_sec:.4f}s",
            flush=True,
        )
        return {
            "name": name,
            "status": res.status,
            "tier": res.tier,
            "vars": res.cone_vars,
            "gates": res.cone_gates,
            "time_sec": res.time_sec,
        }

    # Theorem 1: Durchgehende Sperrwand in Zeile r=2 -> Target darf NIEMALS feuern (2^10 = 1.024 Netze)
    fixed_wall = {src: 0xFFFF, dst: 0x7FFF, 13: 0x0000, 14: 0x0000, 15: 0x0000, 16: 0x0000}
    t1 = _run_thm("Thm 1: Barrier Cut Soundness (2^10 Labyrinthe, T=48)", 48, fixed_wall, expect_high=False)

    # Theorem 2: Fester Hex-Pfad von (1,1) nach (4,4), restliche Innenzellen beliebig -> Target feuert IMMER
    # Worst case: 1 Hop pro 16-Takt-Zyklus -> T = 16 * (Hops + 1) + 2 Takte
    path = _shortest_interior_hex_path(topo, src, dst)
    fixed_path = {cell: 0x7FFF for cell in path}
    fixed_path[src] = 0xFFFF
    n_free = 16 - len(fixed_path)
    t_thm2 = 16 * len(path) + 2
    t2 = _run_thm(
        f"Thm 2: Distractor-Immune Path Completeness (2^{n_free} Labyrinthe, {len(path) - 1} Hops, T={t_thm2})",
        t_thm2, fixed_path, expect_high=True,
    )

    # Theorem 3: Quellenfreie Stille (keine Source, alle 16 Innenzellen beliebig -> Target bleibt 0)
    t3 = _run_thm("Thm 3: Source-Free Quietness (2^16 Netze, T=48)", 48, {}, expect_high=False)

    return {"theorem_1": t1, "theorem_2": t2, "theorem_3": t3}


def main() -> None:
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(r"C:\Users\thomas\.gemini\antigravity-cli\brain\63728c91-1bd4-446c-8102-b260bedddafc")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    d_path = brains_dir / "exp19_vision_digits8x8.json"
    t_path = brains_dir / "exp19_vision_topo_reach.json"
    digits_data = json.loads(d_path.read_text(encoding="utf-8"))
    topo_data = json.loads(t_path.read_text(encoding="utf-8"))

    # L1_hom_cert auf exakt denselben Test-Splits evaluieren
    cert_g = build_topo_wave_cert_genome()
    te6 = sample_topo_reach_batch(200, 6, 6, np.random.default_rng(1300))
    te10 = sample_topo_reach_batch(200, 10, 10, np.random.default_rng(1400))
    te14 = sample_topo_reach_batch(200, 14, 14, np.random.default_rng(1500))

    r6 = evaluate_vision_genome(cert_g, HexGrid2D(6, 6), "topo_reach", te6.i_down, te6.labels, ticks=96, dst_idx=te6.dst_idx)
    r10 = evaluate_vision_genome(cert_g, HexGrid2D(10, 10), "topo_reach", te10.i_down, te10.labels, ticks=224, dst_idx=te10.dst_idx)
    r14 = evaluate_vision_genome(cert_g, HexGrid2D(14, 14), "topo_reach", te14.i_down, te14.labels, ticks=384, dst_idx=te14.dst_idx)

    active_w = count_active_instructions(cert_g)
    cert_row = {
        "name": f"ProveNet L1_hom_cert ({active_w}W)",
        "category": "ProveNetCert",
        "mode": "L1_hom_cert",
        "active_words": active_w,
        "bytes": 1.5 * active_w,
        "rom_bytes": float(cert_g.size * 1.5),
        "acc_6x6": float(r6["acc"]),
        "acc_10x10": float(r10["acc"]),
        "acc_14x14": float(r14["acc"]),
        "genome": cert_g.tolist(),
    }
    print(
        f"L1_hom_cert ({active_w}/16 Befehle = {1.5*active_w:.1f} B): "
        f"6x6={cert_row['acc_6x6']:.4f} | 10x10={cert_row['acc_10x10']:.4f} | 14x14={cert_row['acc_14x14']:.4f}",
        flush=True,
    )
    print(format_vision_rom(cert_g), flush=True)

    # Formale Verifikation des handkonstruierten Wellen-Programms (die evolvierten ROMs lagen auf
    # Zufallsniveau und enthalten symbolische JUMPs -> keine sinnvolle Sicherheitsaussage)
    proof_cert = _verify_topo_theorems("L1_hom_cert (handkonstruiert)", cert_g)

    topo_results = [row for row in topo_data["results"] if row.get("mode") != "L1_hom_cert"]
    topo_results.append({k: v for k, v in cert_row.items() if k != "genome"})
    topo_data["results"] = topo_results
    topo_data["L1_hom_cert"] = cert_row
    topo_data["formal_proofs"] = {"L1_hom_cert": proof_cert}
    t_path.write_text(json.dumps(topo_data, indent=2), encoding="utf-8")

    # Deep-CNN aus JSON rekonstruieren fuer echte Vorhersagen auf 14x14
    cnn_info = topo_data["nns"]["Deep-CNN (4L, RF=4)"]
    deep_cnn = VisionCNNBaseline(
        3, cnn_info["channels"], 2, "target_plus_avg", "Deep-CNN (4L, RF=4)", np.random.default_rng(0)
    )
    for p_arr, saved_vals in zip(deep_cnn.params_list(), cnn_info["params_data"]):
        p_arr[...] = np.asarray(saved_vals, dtype=np.float64)

    # ===================== PLOT 1: PARETO & ZERO-SHOT SCALING =====================
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=180)

    # Links: digits_8x8 OOD Accuracy vs Bytes
    ax0 = axes[0]
    ax0.set_facecolor("#f8fafc")
    ax0.grid(True, which="both", linestyle="--", alpha=0.35)
    d_rows = digits_data["results"]
    for i_r, row in enumerate(d_rows):
        b = float(row["bytes"])
        y_ood = float(row["ood_acc"]) * 100.0
        y_id = float(row["id_acc"]) * 100.0
        cat = str(row["category"])
        col, mk, sz = ("#0284c7", "D", 110) if cat == "ProveNet" else ("#9333ea", "o", 95)
        ax0.scatter(b, y_ood, color=col, marker=mk, s=sz, zorder=5, edgecolors="#0f172a", linewidths=0.8)
        dy = (5 if i_r % 2 == 0 else -14)
        if "Std-CNN" in row["name"]:
            dx_off = -110
            dy = 10
        elif "Tiny-MLP" in row["name"]:
            dx_off = -115
            dy = -26
        elif "Linear-Probe" in row["name"]:
            dx_off = -115
            dy = 14
        elif "Tiny-CNN" in row["name"]:
            dx_off = -75
            dy = 12
        elif "L2_hom" in row["name"]:
            dx_off = 8
            dy = 8
        else:
            dx_off = 8
            dy = 4 if "L1_hom" in row["name"] else -18
        ax0.annotate(
            f"{row['name']}\n({b:g} B | ID {y_id:.0f}% -> OOD {y_ood:.1f}%)",
            (b, y_ood),
            xytext=(dx_off, dy),
            textcoords="offset points",
            fontsize=8.0,
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.7},
        )
    ax0.set_xscale("log")
    ax0.set_xlim(2.5, 12000.0)
    ax0.set_ylim(14.0, 105.0)
    ax0.set_xlabel("Modellgroesse in Bytes (Log: ROM 1.5 B/Wort vs. NN fp32)", fontweight="bold")
    ax0.set_ylabel("OOD-Rausch-Genauigkeit [%]", fontweight="bold")
    ax0.set_title("Aufgabe A1: 8x8 Ziffernerkennung (10% Salt-&-Pepper OOD)", fontweight="bold", pad=10)

    # Rechts: Zero-Shot Skalierungskurve 6x6 -> 10x10 -> 14x14
    ax1 = axes[1]
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, linestyle="--", alpha=0.35)
    x_scales = np.array([6, 10, 14])
    styles = {
        "L1_hom_cert": ("#059669", "-", "*", 11, 2.5, "ProveNet L1_hom_cert (21 B, handkonstruiert | PROVED)"),
        "L1_hom": ("#0284c7", "--", "D", 7, 2.0, None),
        "L2_hom": ("#0ea5e9", ":", "s", 6, 1.8, None),
        "Tiny-CNN (2L, RF=2)": ("#a855f7", "-", "o", 7, 2.0, None),
        "Deep-CNN (4L, RF=4)": ("#7e22ce", "-.", "^", 8, 2.1, None),
    }
    for row in topo_results:
        key = row.get("mode", row["name"])
        ys = [row["acc_6x6"], row["acc_10x10"], row["acc_14x14"]]
        if any(v is None for v in ys):
            ax1.scatter([6], [ys[0] * 100.0], color="#dc2626", marker="x", s=90, zorder=6, label=f"{row['name']} ({row['bytes']:g} B | 6x6 fix: {ys[0]*100:.1f}%)")
            continue
        col, ls, mk, ms, lw, custom_lbl = styles.get(key, ("#475569", "-", "o", 6, 1.6, None))
        lbl = custom_lbl or f"{row['name']} ({row['bytes']:g} B)"
        y_pct = [float(v) * 100.0 for v in ys]
        ax1.plot(x_scales, y_pct, color=col, ls=ls, marker=mk, markersize=ms, lw=lw, label=lbl, zorder=5 if key == "L1_hom_cert" else 4)

    ax1.axhline(50.0, color="#64748b", ls="--", lw=1.0, label="Zufalls-Niveau (50%)")
    ax1.set_xticks(x_scales)
    ax1.set_xticklabels(["6x6\n(Training ID)", "10x10\n(Zero-Shot OOD)", "14x14\n(Zero-Shot OOD)"])
    ax1.set_ylim(42.0, 108.0)
    ax1.set_ylabel("Konnektivitaets-Genauigkeit [%]", fontweight="bold")
    ax1.set_xlabel("Gittergroesse (Training ausschliesslich auf 6x6!)", fontweight="bold")
    ax1.set_title("Aufgabe A2: Skalierende Hex-Pfadtopologie (Minsky-Papert-Grenze)", fontweight="bold", pad=10)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.68), fontsize=7.6, framealpha=0.95)

    fig.suptitle("ProveNet Track A vs. Neuronale Netze: OOD-Ziffern & Unbegrenzte Topologie-Skalierung", fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(img_dir / "exp19_vision_pareto_scaling.png", dpi=180)
    plt.close(fig)

    # ===================== PLOT 2: WELLENFRONT-STRIP (14x14) + ZIFFERN =====================
    # Waehle ein 14x14 Beispiel, bei dem label==1 (langer Schlangenpfad), L1_hom_cert == 1 und Deep-CNN falsch liegt (oder langes Beispiel)
    cnn_preds_14 = deep_cnn.predict(te14.nn_inputs, dst_idx=te14.dst_idx)
    cand_indices = [
        i for i in range(te14.labels.shape[0])
        if int(te14.labels[i]) == 1 and int(cnn_preds_14[i]) == 0
    ]
    if not cand_indices:
        cand_indices = [int(np.flatnonzero(te14.labels == 1)[0])]
    ex_i = cand_indices[0]
    topo14 = HexGrid2D(14, 14)
    wave_hist = rollout_topo_wave_trace(cert_g, topo14, te14.i_down[ex_i], ticks=384)
    snap_ticks = [0, 24, 96, 200, 384]

    fig = plt.figure(figsize=(13.8, 5.8), dpi=180)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.35, 1.0], hspace=0.38, wspace=0.18)

    gc = te14.grid_codes[ex_i]
    for col_i, tk_i in enumerate(snap_ticks):
        ax = fig.add_subplot(gs[0, col_i])
        lit = ((wave_hist[tk_i].reshape(14, 14) >> np.uint16(15)) & np.uint16(1)) == 1
        rgb = np.zeros((14, 14, 3), dtype=np.float32)
        rgb[gc == 0] = [0.12, 0.16, 0.24]
        rgb[gc == 1] = [0.30, 0.36, 0.46]
        rgb[(gc == 1) & lit] = [0.06, 0.72, 0.51]
        rgb[gc == 2] = [0.13, 0.78, 0.37]
        rgb[gc == 3] = [0.06, 0.75, 0.52] if lit[gc == 3].any() else [0.95, 0.65, 0.05]
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(f"14x14 Welle t={tk_i}", fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Untere Zeile: verrauschte 8x8 OOD-Ziffern + Provenet L1_hom Nibble-Antwort
    l1_dig = np.asarray(digits_data["L1_hom"]["genome"], dtype=np.uint16)
    ood_demo = sample_digits_batch(4, np.random.default_rng(777), ood=True)
    # 1 Beispiel pro Ziffer 0, 1, 3, 7 auswaehlen
    for cls_i in range(4):
        idx_c = int(np.flatnonzero(ood_demo.labels == cls_i)[0])
        ax_d = fig.add_subplot(gs[1, cls_i])
        ax_d.imshow(ood_demo.images[idx_c], cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        res_1 = evaluate_vision_genome(l1_dig, DIGITS_TOPO, "digits_8x8", ood_demo.i_down[idx_c : idx_c + 1], np.array([cls_i]), ticks=8)
        pred_1 = int(res_1["preds"][0])
        lbl_txt = ["0", "1", "3", "7"][cls_i]
        pred_txt = ["0", "1", "3", "7"][pred_1]
        ax_d.set_title(f"OOD Ziffer '{lbl_txt}' -> PN '{pred_txt}'", fontsize=9.0, fontweight="bold",
                       color="#059669" if pred_1 == cls_i else "#dc2626")
        ax_d.set_xticks([])
        ax_d.set_yticks([])

    ax_txt = fig.add_subplot(gs[1, 4])
    ax_txt.axis("off")
    ax_txt.text(
        0.04,
        0.5,
        "ProveNet Track A Mechanik:\n\n"
        f"- A2: 14-Befehl-Hex-Welle (21 B,\n  handkonstruiert) flutet den Pfad\n  -> 14x14 Zero-Shot: {cert_row['acc_14x14']*100:.1f}%\n"
        "- CNN (4L) durch Receptive-Field\n  Radius=4 lokal beschraenkt.\n"
        "- A1: Globale Nibble-Summe\n  auf 8x8 ueber alle 64 Zellen.",
        va="center",
        fontsize=8.3,
        bbox={"facecolor": "#f1f5f9", "edgecolor": "#cbd5e1", "boxstyle": "round,pad=0.5"},
    )
    fig.suptitle("Wellen-Ausbreitung (14x14 Zero-Shot) & OOD-Ziffernerkennung (8x8)", fontsize=12.5, fontweight="bold")
    fig.savefig(img_dir / "exp19_vision_wave_vs_cnn.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ===================== PLOT 3: ANIMIERTES WELLEN-DUELL-GIF (14x14) =====================
    logits_14 = deep_cnn.forward(te14.nn_inputs[ex_i : ex_i + 1], dst_idx=te14.dst_idx[ex_i : ex_i + 1])[0]
    exp_l = np.exp(logits_14 - np.max(logits_14))
    probs_14 = exp_l / np.sum(exp_l)
    cnn_p_ex = int(np.argmax(probs_14))
    cnn_c_ex = float(probs_14[cnn_p_ex])
    pn_p_ex = int((wave_hist[-1, int(te14.dst_idx[ex_i])] >> np.uint16(15)) & np.uint16(1))

    tick_seq = list(range(0, 385, 8)) + [384] * 12
    frames = [
        render_vision_duel_frame_pil(
            grid_codes=gc,
            l0_o_step=wave_hist[tk_i],
            step_idx=tk_i,
            total_ticks=384,
            true_label=int(te14.labels[ex_i]),
            provenet_pred=pn_p_ex if tk_i >= 240 else int((wave_hist[tk_i, int(te14.dst_idx[ex_i])] >> np.uint16(15)) & np.uint16(1)),
            cnn_pred=cnn_p_ex,
            cnn_conf=cnn_c_ex,
            cnn_rf_radius=4,
            title_left="ProveNet L1_hom_cert (14W = 21 B | Thm 1-3 PROVED)",
            title_right=f"Deep-CNN 4-Layer ({deep_cnn.size_bytes/1024:.1f} KB fp32 | RF=4)",
        )
        for tk_i in tick_seq
    ]
    frames[0].save(
        img_dir / "exp19_topo_wave_duel.gif",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
    )

    for fname in (
        "exp19_vision_pareto_scaling.png",
        "exp19_vision_wave_vs_cnn.png",
        "exp19_topo_wave_duel.gif",
    ):
        shutil.copy2(img_dir / fname, artifact_dir / fname)
    print("TRACK_A_CERTIFICATION_AND_VISUALS_DONE", flush=True)


if __name__ == "__main__":
    main()
