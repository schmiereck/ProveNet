"""Experiment 18 (Track B): CartPole Robot Control - ProveNet vs. NN, Pareto, GUI/GIF & Formal Safety Proofs."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.control_gui import render_duel_frame_pil
from src.prove import BV16, CONST_TRUE, AIGManager, ProofResult, prove_always_true, unroll_stack_symbolic
from src.robot_control import (
    CONTROL_TOPO,
    DT,
    MOTOR_CELL,
    THETA_LIMIT,
    X_LIMIT,
    ElmanRNNController,
    LQRController,
    MLPController,
    ProveNetController,
    evaluate_controller,
    evolve_control_genome,
    format_control_rom,
    prune_control_genome_exact,
    rollout_detailed_episode,
    sample_cartpole_batch,
    train_nn_policy_es,
)


def _neg_bv16(mgr: AIGManager, bv: BV16) -> BV16:
    return mgr.bv_add(mgr.bv_not(bv), mgr.bv_const(1))


def verify_control_safety(
    label: str, genome: np.ndarray, num_layers: int, ticks: int
) -> list[dict[str, object]]:
    """Prueft formale Sicherheits-Invarianten auf `CONTROL_TOPO` ueber alle 12-Bit Sensorwerte im Bereich."""
    print(f"\n=== Formale Sicherheits-Verifikation [{label}] (Ticks={ticks}, o_init=zero) ===", flush=True)
    results: list[dict[str, object]] = []

    def _run_quadrant_proof(title: str, positive_fall: bool) -> dict[str, object]:
        mgr = AIGManager()
        # Offset-Bits -> garantierte Bereichstreue durch Konstruktion!
        # ex_off in [0..511] (9 Bit), xd_off in [0..511] (9 Bit)
        # th_off in [0..1464] (11 Bit, zusaetzlich < 1465), thd_off in [0..1464] (11 Bit)
        ex_bits = tuple(mgr.new_var(f"ex_b{i}") for i in range(9))
        xd_bits = tuple(mgr.new_var(f"xd_b{i}") for i in range(9))
        th_bits = tuple(mgr.new_var(f"th_b{i}") for i in range(11))
        thd_bits = tuple(mgr.new_var(f"thd_b{i}") for i in range(11))

        ex_mag = mgr.bv_zext(ex_bits, 16)
        xd_mag = mgr.bv_zext(xd_bits, 16)
        th_mag = mgr.bv_add(mgr.bv_const(256), mgr.bv_zext(th_bits, 16))
        thd_mag = mgr.bv_add(mgr.bv_const(256), mgr.bv_zext(thd_bits, 16))

        if positive_fall:
            c0, c1, c2, c3 = ex_mag, xd_mag, th_mag, thd_mag
        else:
            c0 = _neg_bv16(mgr, ex_mag)
            c1 = _neg_bv16(mgr, xd_mag)
            c2 = _neg_bv16(mgr, th_mag)
            c3 = _neg_bv16(mgr, thd_mag)

        z = mgr.bv_const(0)
        row = [c0, c1, c2, c3, z, z, z, z]
        trace = unroll_stack_symbolic(
            mgr,
            CONTROL_TOPO,
            genome,
            num_layers=num_layers,
            ticks=ticks,
            i_down_per_tick=[row for _ in range(ticks)],
            o_init_mode="zero",
        )
        motor_bv = trace.o_layers[0][MOTOR_CELL]

        # Bereichsbedingung th_off <= 1464 und thd_off <= 1464 (damit 256+off <= 1720)
        dom_th = mgr.bv_ult(mgr.bv_zext(th_bits, 16), mgr.bv_const(1465))
        dom_thd = mgr.bv_ult(mgr.bv_zext(thd_bits, 16), mgr.bv_const(1465))
        dom_ok = mgr.and_(dom_th, dom_thd)

        if positive_fall:
            safe_lit = mgr.bv_slt(z, motor_bv)  # int16(motor) > 0
        else:
            safe_lit = mgr.bv_slt(motor_bv, z)  # int16(motor) < 0

        prop = mgr.or_(mgr.neg(dom_ok), safe_lit)
        res: ProofResult = prove_always_true(mgr, prop, max_conflicts=80_000)

        cex_info = ""
        if res.status == "REFUTED" and res.counterexample is not None:
            ex_v = sum(res.counterexample.get(f"ex_b{i}", 0) << i for i in range(9))
            xd_v = sum(res.counterexample.get(f"xd_b{i}", 0) << i for i in range(9))
            th_v = 256 + sum(res.counterexample.get(f"th_b{i}", 0) << i for i in range(11))
            thd_v = 256 + sum(res.counterexample.get(f"thd_b{i}", 0) << i for i in range(11))
            sgn = 1 if positive_fall else -1
            ctrl_chk = ProveNetController(genome, num_layers=num_layers, ticks_per_step=ticks)
            f_chk = ctrl_chk.act(sgn * ex_v / 512.0, sgn * xd_v / 512.0, sgn * th_v / 4096.0, sgn * thd_v / 1024.0, 0.0)
            cex_info = f"cex(ex={sgn*ex_v}, xd={sgn*xd_v}, th={sgn*th_v}, thd={sgn*thd_v}) -> F={f_chk:+.2f}N"

        print(
            f"  [{res.status:7s}] {title} | {res.tier} | vars={res.cone_vars}, gates={res.cone_gates}, t={res.time_sec:.4f}s"
            + (f" | {cex_info}" if cex_info else ""),
            flush=True,
        )
        return {
            "title": title,
            "status": res.status,
            "tier": res.tier,
            "cone_vars": res.cone_vars,
            "cone_gates": res.cone_gates,
            "time_sec": res.time_sec,
            "cex_info": cex_info,
        }

    results.append(_run_quadrant_proof("Theorem 1: Rechts-Kipp-Schub (theta,theta_dot in [256..1720] -> F > 0)", True))
    results.append(_run_quadrant_proof("Theorem 2: Links-Kipp-Schub (theta,theta_dot in [-1720..-256] -> F < 0)", False))

    # Theorem 3: Exaktes Ursprungs-Gleichgewicht (0, 0, 0, 0)
    ctrl_0 = ProveNetController(genome, num_layers=num_layers, ticks_per_step=ticks)
    f0 = ctrl_0.act(0.0, 0.0, 0.0, 0.0, 0.0)
    mgr_0 = AIGManager()
    z = mgr_0.bv_const(0)
    tr_0 = unroll_stack_symbolic(
        mgr_0, CONTROL_TOPO, genome, num_layers=num_layers, ticks=ticks,
        i_down_per_tick=[[z] * 8 for _ in range(ticks)], o_init_mode="zero",
    )
    want_raw = int(ctrl_0.last_l0_o[MOTOR_CELL])
    res_0 = prove_always_true(mgr_0, mgr_0.bv_eq_const(tr_0.o_layers[0][MOTOR_CELL], want_raw))
    print(
        f"  [{res_0.status:7s}] Theorem 3: Ursprungs-Gleichgewicht @ (0,0,0,0) -> F0={f0:+.3f} N (raw={want_raw}) | {res_0.tier}",
        flush=True,
    )
    results.append(
        {
            "title": "Theorem 3: Ursprungsgleichgewicht",
            "status": res_0.status,
            "f0": round(f0, 4),
            "raw_word": want_raw,
        }
    )
    return results


def _generate_plots(
    out_dir: Path,
    full_rows: list[dict[str, object]],
    blind_rows: list[dict[str, object]],
    best_full_ctrl: ProveNetController,
    mlp_ctrl: MLPController,
    ood_batch,
    proof_results: list[dict[str, object]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#475569", "axes.linewidth": 0.9})

    # 1) Pareto-Effizienz-Plot (OOD Score vs. Speicher-Bytes auf Log-Skala)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=180)
    for ax, rows, title in (
        (axes[0], full_rows, "Aufgabe 1: 4-Sensor CartPole (OOD-Stress: 2.2x Masse, ±12N Wind)"),
        (axes[1], blind_rows, "Aufgabe 2: 2-Sensor Blind-Velocity (Stateful Beobachter, OOD)"),
    ):
        ax.set_facecolor("#f8fafc")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        for row in rows:
            b = float(row["bytes"])
            sc = float(row["ood_score"])
            surv = float(row["ood_full_surv"]) * 100.0
            cat = str(row["category"])
            col = "#0284c7" if cat == "ProveNet" else ("#16a34a" if cat == "LQR" else "#9333ea")
            mk = "D" if cat == "ProveNet" else ("s" if cat == "LQR" else "o")
            sz = 115 if cat == "ProveNet" else 90
            ax.scatter(b, sc, color=col, marker=mk, s=sz, zorder=4, edgecolors="#0f172a", linewidths=0.8)
            lbl = f"{row['name']}\n({int(round(b))} B | {surv:.0f}% Surv)"
            dx = 1.12 if b < 800 else 0.72
            dy = 0.015 if sc < 0.88 else -0.045
            ax.annotate(lbl, (b, sc), xytext=(b * dx, sc + dy), fontsize=8.2, color="#0f172a",
                        arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.6})
        ax.set_xscale("log")
        ax.set_xlabel("Modellgroesse in Bytes (Log-Skala: ROM 1.5 B/Wort vs. NN float32)", fontweight="bold")
        ax.set_ylabel("Mittlerer OOD-Regelscore [0..1]", fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(4, 12000)

    fig.suptitle("ProveNet vs. Neuronale Netze: Byte-Effizienz & OOD-Stabilitaet (Exp 18)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "exp18_pareto_efficiency.png", dpi=180)
    plt.close(fig)

    # 2) OOD-Trajektorien-Duell + Zellzustand-Heatmap
    tel_p = rollout_detailed_episode(best_full_ctrl, ood_batch, ep_idx=0)
    tel_m = rollout_detailed_episode(mlp_ctrl, ood_batch, ep_idx=0)
    t_axis = np.arange(len(tel_p["x"])) * DT

    fig, axes = plt.subplots(4, 1, figsize=(11.5, 9.5), dpi=180, sharex=True)
    axes[0].plot(t_axis, tel_p["x_ref"], "--", color="#16a34a", lw=1.8, label="Sollwert x_ref(t)")
    axes[0].plot(t_axis, tel_p["x"], color="#0284c7", lw=2.0, label=f"{best_full_ctrl.name} ({best_full_ctrl.active_words} W)")
    axes[0].plot(t_axis, tel_m["x"], color="#9333ea", lw=1.7, alpha=0.85, label=f"{mlp_ctrl.name} ({mlp_ctrl.total_bytes} B)")
    axes[0].set_ylabel("Position x [m]", fontweight="bold")
    axes[0].set_title("OOD-Stress-Episode (2.2x Masse, 1.5x Laenge, ±12N Windboeen, Sollwertspruenge)", fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    axes[1].axhline(0.0, color="#64748b", lw=0.8)
    axes[1].axhline(np.degrees(THETA_LIMIT), color="#ef4444", ls=":", lw=1.0, label="Kipp-Grenze (±24°)")
    axes[1].axhline(-np.degrees(THETA_LIMIT), color="#ef4444", ls=":", lw=1.0)
    axes[1].plot(t_axis, np.degrees(tel_p["theta"]), color="#0284c7", lw=2.0, label="ProveNet Winkel")
    axes[1].plot(t_axis, np.degrees(tel_m["theta"]), color="#9333ea", lw=1.7, alpha=0.85, label="NN Winkel")
    axes[1].set_ylabel("Pendelwinkel [°]", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, alpha=0.3)

    axes[2].fill_between(t_axis, 0.0, tel_p["wind"], color="#38bdf8", alpha=0.28, label="Windboeen [N]")
    axes[2].plot(t_axis, tel_p["force"], color="#0284c7", lw=1.7, label="ProveNet Schub F(t)")
    axes[2].plot(t_axis, tel_m["force"], color="#9333ea", lw=1.5, alpha=0.8, label="NN Schub F(t)")
    axes[2].set_ylabel("Kraft [N]", fontweight="bold")
    axes[2].legend(loc="upper right", fontsize=8.5)
    axes[2].grid(True, alpha=0.3)

    cell_signed = np.asarray(tel_p["cell_o"], dtype=np.uint16).astype(np.int16).T
    im = axes[3].imshow(cell_signed, aspect="auto", cmap="RdBu_r", vmin=-3840, vmax=3840,
                        extent=[t_axis[0], t_axis[-1], 7.5, -0.5])
    axes[3].set_ylabel("Zelle 0..7", fontweight="bold")
    axes[3].set_xlabel("Zeit t [s]", fontweight="bold")
    axes[3].set_yticks(range(8))
    axes[3].set_title("Interne ProveNet L0.o-Aktivierung (Zelle 2 = Motor-Output, int16)", fontsize=9.5)
    fig.colorbar(im, ax=axes[3], orientation="vertical", fraction=0.02, pad=0.01)

    fig.tight_layout()
    fig.savefig(out_dir / "exp18_trajectory_duel.png", dpi=180)
    plt.close(fig)

    # 3) Phasenraum-Kontrollflaeche F(theta, theta_dot) + Sicherheitsboxen
    th_grid = np.linspace(-0.40, 0.40, 65)
    thd_grid = np.linspace(-2.0, 2.0, 65)
    z_p = np.zeros((len(thd_grid), len(th_grid)), dtype=np.float64)
    z_m = np.zeros_like(z_p)
    for j, thd in enumerate(thd_grid):
        for i, th in enumerate(th_grid):
            z_p[j, i] = best_full_ctrl.act(0.0, 0.0, float(th), float(thd), 0.0)
            z_m[j, i] = mlp_ctrl.act(0.0, 0.0, float(th), float(thd), 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=180, sharey=True)
    for ax, z_mat, title in (
        (axes[0], z_p, f"{best_full_ctrl.name} (Formale Sicherheits-Zonen)"),
        (axes[1], z_m, f"{mlp_ctrl.name} (Black-Box MLP-Kontrollflaeche)"),
    ):
        im = ax.imshow(
            z_mat,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-15.0,
            vmax=15.0,
            extent=[np.degrees(th_grid[0]), np.degrees(th_grid[-1]), thd_grid[0], thd_grid[-1]],
        )
        ax.contour(np.degrees(th_grid), thd_grid, z_mat, levels=[0.0], colors=["#0f172a"], linewidths=1.5)
        ax.set_xlabel("Pendelwinkel theta [Grad]", fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        if "ProveNet" in title:
            # Verifizierte Quadranten einzeichnen: [3.6°, 24°] x [0.25, 1.68 rad/s]
            th_lo_d, th_hi_d = np.degrees(256 / 4096.0), np.degrees(1720 / 4096.0)
            thd_lo, thd_hi = 256 / 1024.0, 1720 / 1024.0
            rect1 = plt.Rectangle((th_lo_d, thd_lo), th_hi_d - th_lo_d, thd_hi - thd_lo,
                                  fill=False, edgecolor="#22c55e", lw=2.2, ls="--")
            rect2 = plt.Rectangle((-th_hi_d, -thd_hi), th_hi_d - th_lo_d, thd_hi - thd_lo,
                                  fill=False, edgecolor="#22c55e", lw=2.2, ls="--")
            ax.add_patch(rect1)
            ax.add_patch(rect2)
            st1 = proof_results[0]["status"] if len(proof_results) >= 1 else "?"
            st2 = proof_results[1]["status"] if len(proof_results) >= 2 else "?"
            ax.text(th_lo_d + 0.5, thd_hi - 0.28, f"Thm 1: {st1}", color="#14532d",
                    bbox={"facecolor": "#dcfce7", "alpha": 0.88, "pad": 2}, fontsize=8.5, fontweight="bold")
            ax.text(-th_hi_d + 0.5, -thd_hi + 0.12, f"Thm 2: {st2}", color="#14532d",
                    bbox={"facecolor": "#dcfce7", "alpha": 0.88, "pad": 2}, fontsize=8.5, fontweight="bold")

        ax.plot(np.degrees(tel_p["theta"] if "ProveNet" in title else tel_m["theta"]),
                tel_p["theta_dot"] if "ProveNet" in title else tel_m["theta_dot"],
                color="#facc15", lw=1.2, alpha=0.85, label="OOD-Trajektorie")

    axes[0].set_ylabel("Winkelgeschwindigkeit theta_dot [rad/s]", fontweight="bold")
    fig.colorbar(im, ax=axes, label="Motorkraft F [N]", shrink=0.88)
    fig.suptitle("Steuerkennfeld F(theta, theta_dot) & Verifizierte Quadranten-Sicherheit", fontsize=12.5, fontweight="bold")
    fig.savefig(out_dir / "exp18_safety_phase_portrait.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4) Animiertes GIF des OOD-Duells (80 Frames -> 25 FPS)
    frames = [
        render_duel_frame_pil(
            tel_p,
            tel_m,
            f"ProveNet {best_full_ctrl.name} ({best_full_ctrl.active_words} Befehle = {best_full_ctrl.active_bytes:.1f} B aktiv)",
            f"{mlp_ctrl.name} ({mlp_ctrl.num_params} Params = {mlp_ctrl.total_bytes} B fp32)",
            step_idx=s_i,
        )
        for s_i in range(0, len(tel_p["x"]), 5)
    ]
    frames[0].save(
        out_dir / "exp18_cartpole_duel.gif",
        save_all=True,
        append_images=frames[1:],
        duration=40,
        loop=0,
    )


def main() -> None:
    t0 = time.perf_counter()
    rng_eval = np.random.default_rng(2026)
    id_eval_batch = sample_cartpole_batch(100, rng_eval, max_steps=400, ood=False)
    ood_eval_batch = sample_cartpole_batch(100, np.random.default_rng(2027), max_steps=400, ood=True)
    prune_batch = sample_cartpole_batch(16, np.random.default_rng(2028), max_steps=250, ood=False)

    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    img_dir = _PROJECT_ROOT / "wiki" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # ===================== AUFGABE 1: 4-Sensor CartPole =====================
    print("=== Exp 18 Aufgabe 1: 4-Sensor CartPole (ProveNet vs. NN & LQR) ===", flush=True)
    lqr = LQRController()
    tiny_mlp = train_nn_policy_es(MLPController(4, (4,), blind_vel=False, name="Tiny-MLP 4-4-1"), seed=11)
    std_mlp = train_nn_policy_es(MLPController(4, (16,), blind_vel=False, name="Std-MLP 4-16-1"), seed=12)
    deep_mlp = train_nn_policy_es(MLPController(4, (32, 32), blind_vel=False, name="Deep-MLP 4-32-32-1"), seed=13)

    full_rows: list[dict[str, object]] = []
    for cat, obj, bs_bytes in (
        ("LQR", lqr, lqr.total_bytes),
        ("NN", tiny_mlp, tiny_mlp.total_bytes),
        ("NN", std_mlp, std_mlp.total_bytes),
        ("NN", deep_mlp, deep_mlp.total_bytes),
    ):
        id_m = evaluate_controller(obj, id_eval_batch)
        ood_m = evaluate_controller(obj, ood_eval_batch)
        print(f"  {obj.name:22s} | {bs_bytes:5d} B | ID={id_m['score']:.4f} ({id_m['full_surv_rate']:.0%}) | OOD={ood_m['score']:.4f} ({ood_m['full_surv_rate']:.0%})", flush=True)
        full_rows.append(
            {
                "name": obj.name,
                "category": cat,
                "bytes": bs_bytes,
                "id_score": id_m["score"],
                "id_full_surv": id_m["full_surv_rate"],
                "ood_score": ood_m["score"],
                "ood_full_surv": ood_m["full_surv_rate"],
                "track_mae_ood": ood_m["track_mae"],
            }
        )

    pn_configs_full = [
        ("L1_hom", False, 1, 6, 48, 120, 181),
        ("L2_hom", False, 2, 8, 48, 120, 182),
        ("L1_het", True, 1, 6, 48, 120, 183),
    ]
    pn_full_results: list[tuple[str, ProveNetController, np.ndarray, int, int, dict[str, float], dict[str, float]]] = []
    for lbl, is_het, nl, ticks, pop, gens, seed in pn_configs_full:
        print(f"\n--- Evolution ProveNet [{lbl}] (4-Sensor, is_het={is_het}, L={nl}, Ticks={ticks}) ---", flush=True)
        raw_g, evo_info = evolve_control_genome(
            is_het=is_het, num_layers=nl, ticks_per_step=ticks, stateful=False, blind_vel=False,
            pop_size=pop, generations=gens, batch_size=16, max_steps=250, seed=seed,
        )
        pruned_g, act_w = prune_control_genome_exact(
            raw_g, prune_batch, num_layers=nl, ticks_per_step=ticks, stateful=False, blind_vel=False,
        )
        ctrl = ProveNetController(
            pruned_g, num_layers=nl, ticks_per_step=ticks, stateful=False, blind_vel=False,
            name=f"ProveNet {lbl}",
        )
        id_m = evaluate_controller(ctrl, id_eval_batch)
        ood_m = evaluate_controller(ctrl, ood_eval_batch)
        print(
            f"  Pruned {lbl}: {act_w}/{raw_g.size} Befehle ({act_w*1.5:.1f} B aktiv / {ctrl.total_bytes} B ROM) | "
            f"ID={id_m['score']:.4f} ({id_m['full_surv_rate']:.0%}) | OOD={ood_m['score']:.4f} ({ood_m['full_surv_rate']:.0%})",
            flush=True,
        )
        print(format_control_rom(pruned_g), flush=True)
        pn_full_results.append((lbl, ctrl, pruned_g, nl, ticks, id_m, ood_m))
        full_rows.append(
            {
                "name": f"ProveNet {lbl} ({act_w}W)",
                "category": "ProveNet",
                "bytes": act_w * 1.5,
                "rom_total_bytes": ctrl.total_bytes,
                "active_words": act_w,
                "id_score": id_m["score"],
                "id_full_surv": id_m["full_surv_rate"],
                "ood_score": ood_m["score"],
                "ood_full_surv": ood_m["full_surv_rate"],
                "track_mae_ood": ood_m["track_mae"],
            }
        )

    # Bestes ProveNet Full waehlen (priorisiere OOD-Score)
    best_lbl, best_pn_full, best_g_full, best_nl, best_ticks, best_id_f, best_ood_f = max(
        pn_full_results, key=lambda x: x[6]["score"]
    )
    # Sicherheitsbeweis auf L1_hom UND dem Gesamt-Sieger (falls verschieden)
    proof_best = verify_control_safety(best_lbl, best_g_full, best_nl, best_ticks)
    proof_hom = (
        verify_control_safety("L1_hom", pn_full_results[0][2], 1, 6)
        if best_lbl != "L1_hom"
        else proof_best
    )

    (brains_dir / "exp18_control_cartpole_full.json").write_text(
        json.dumps(
            {
                "experiment": 18,
                "task": "cartpole_full",
                "table": full_rows,
                "provenet": {
                    "label": best_lbl,
                    "num_layers": best_nl,
                    "ticks": best_ticks,
                    "active_words": best_pn_full.active_words,
                    "pruned_genome": best_g_full.tolist(),
                },
                "l1_hom": {
                    "active_words": pn_full_results[0][1].active_words,
                    "pruned_genome": pn_full_results[0][2].tolist(),
                },
                "mlp_baseline": {
                    "hidden_dims": list(std_mlp.hidden_dims),
                    "num_params": std_mlp.num_params,
                    "bytes_fp32": std_mlp.total_bytes,
                    "weights": std_mlp.theta_vec.tolist(),
                },
                "proofs": {"best": proof_best, "l1_hom": proof_hom},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ===================== AUFGABE 2: 2-Sensor Blind Velocity (Stateful) =====================
    print("\n=== Exp 18 Aufgabe 2: 2-Sensor Blind-Velocity (Stateful ProveNet vs. FF-MLP & Elman-RNN) ===", flush=True)
    ff_blind = train_nn_policy_es(MLPController(2, (16,), blind_vel=True, name="FF-MLP 2-16-1 (blind)"), seed=21)
    rnn_blind = train_nn_policy_es(ElmanRNNController(2, 8, blind_vel=True, name="Elman-RNN 2-8-1"), seed=22)

    blind_rows: list[dict[str, object]] = []
    for obj in (ff_blind, rnn_blind):
        id_m = evaluate_controller(obj, id_eval_batch)
        ood_m = evaluate_controller(obj, ood_eval_batch)
        print(f"  {obj.name:24s} | {obj.total_bytes:4d} B | ID={id_m['score']:.4f} ({id_m['full_surv_rate']:.0%}) | OOD={ood_m['score']:.4f} ({ood_m['full_surv_rate']:.0%})", flush=True)
        blind_rows.append(
            {
                "name": obj.name,
                "category": "NN",
                "bytes": obj.total_bytes,
                "id_score": id_m["score"],
                "id_full_surv": id_m["full_surv_rate"],
                "ood_score": ood_m["score"],
                "ood_full_surv": ood_m["full_surv_rate"],
                "track_mae_ood": ood_m["track_mae"],
            }
        )

    pn_blind_results: list[tuple[str, ProveNetController, np.ndarray]] = []
    for lbl, is_het, seed in (("L1_hom_state", False, 191), ("L1_het_state", True, 192)):
        print(f"\n--- Evolution ProveNet [{lbl}] (2-Sensor Blind, Stateful, Ticks=6) ---", flush=True)
        raw_gb, _ = evolve_control_genome(
            is_het=is_het, num_layers=1, ticks_per_step=6, stateful=True, blind_vel=True,
            pop_size=48, generations=120, batch_size=16, max_steps=250, seed=seed,
        )
        pruned_gb, act_wb = prune_control_genome_exact(
            raw_gb, prune_batch, num_layers=1, ticks_per_step=6, stateful=True, blind_vel=True,
        )
        ctrl_b = ProveNetController(
            pruned_gb, num_layers=1, ticks_per_step=6, stateful=True, blind_vel=True, name=f"ProveNet {lbl}",
        )
        id_m = evaluate_controller(ctrl_b, id_eval_batch)
        ood_m = evaluate_controller(ctrl_b, ood_eval_batch)
        print(
            f"  Pruned {lbl}: {act_wb}/{raw_gb.size} Befehle ({act_wb*1.5:.1f} B aktiv) | "
            f"ID={id_m['score']:.4f} ({id_m['full_surv_rate']:.0%}) | OOD={ood_m['score']:.4f} ({ood_m['full_surv_rate']:.0%})",
            flush=True,
        )
        print(format_control_rom(pruned_gb), flush=True)
        pn_blind_results.append((lbl, ctrl_b, pruned_gb))
        blind_rows.append(
            {
                "name": f"ProveNet {lbl} ({act_wb}W)",
                "category": "ProveNet",
                "bytes": act_wb * 1.5,
                "rom_total_bytes": ctrl_b.total_bytes,
                "active_words": act_wb,
                "id_score": id_m["score"],
                "id_full_surv": id_m["full_surv_rate"],
                "ood_score": ood_m["score"],
                "ood_full_surv": ood_m["full_surv_rate"],
                "track_mae_ood": ood_m["track_mae"],
            }
        )

    best_b_lbl, best_pn_blind, best_g_blind = max(
        pn_blind_results,
        key=lambda x: evaluate_controller(x[1], ood_eval_batch)["score"],
    )
    (brains_dir / "exp18_control_cartpole_blind.json").write_text(
        json.dumps(
            {
                "experiment": 18,
                "task": "cartpole_blind_vel",
                "table": blind_rows,
                "provenet": {
                    "label": best_b_lbl,
                    "num_layers": 1,
                    "ticks": 6,
                    "active_words": best_pn_blind.active_words,
                    "pruned_genome": best_g_blind.tolist(),
                },
                "rnn_baseline": {
                    "hidden_dim": rnn_blind.hidden_dim,
                    "num_params": rnn_blind.num_params,
                    "bytes_fp32": rnn_blind.total_bytes,
                    "weights": rnn_blind.theta_vec.tolist(),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Erzeuge Visualisierungen & GIF in wiki/images/ ===", flush=True)
    _generate_plots(img_dir, full_rows, blind_rows, best_pn_full, std_mlp, ood_eval_batch, proof_best)
    print(f"=== Exp 18 abgeschlossen in {time.perf_counter() - t0:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
