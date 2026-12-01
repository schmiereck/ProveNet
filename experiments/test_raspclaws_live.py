"""Live-Diagnose & Stufen-Test für den echten Adeept RaspClaws Hexapod (TCP 10223 + ZMQ 5555).

Stufe 1 (--stage 1, Standard):
    Rein passiver Kamera- & ProveNet-C99-Dry-Run (keine Servo-Bewegung, kein servo_wakeup).
    Prüft TCP-Verbindung, ZMQ-Stream, Latenz des C99-Gehirns und erzeugt ein Diagnosebild.

Stufe 2 (--stage 2):
    Aktives Eye-in-Hand Kameraschwenken (nur Pan/Tilt, kein Laufen):
    servo_wakeup -> lookHome -> zentrierendes Nachführen -> servo_standby.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.raspclaws_client import (
    RaspClaws,
    RaspClawsServoController,
)


def _analyze_mode(
    frames: list[np.ndarray],
    mode: str,
    sensitivity: float = 0.50,
) -> dict[str, Any]:
    ctrl = RaspClawsServoController(
        robot=None,
        detector_mode=mode,
        extraction="peak_skeleton",
        sensitivity=sensitivity,
        dry_run=True,
        prefer_c99=True,
    )
    try:
        locks = 0
        lats_us: list[float] = []
        pts: list[tuple[int, int]] = []
        last_step: dict[str, Any] | None = None
        for idx, frm in enumerate(frames):
            st = ctrl.step_from_frame(frm)
            last_step = st
            lats_us.append(float(st["engine"]["infer_us"]))
            if st["active_lock"]:
                locks += 1
                pts.append((int(st["engine"]["target_r"]), int(st["engine"]["target_c"])))
            # Bei Motion braucht der Vorframe ggf. zwei Schritte; kein Sonderfall nötig.
            _ = idx

        mean_r = float(np.mean([p[0] for p in pts])) if pts else -1.0
        mean_c = float(np.mean([p[1] for p in pts])) if pts else -1.0
        return {
            "mode": mode,
            "backend": str(last_step["engine"]["backend"]) if last_step else "unknown",
            "frames": len(frames),
            "locks": locks,
            "lock_rate": float(locks / max(1, len(frames))),
            "mean_infer_us": float(np.mean(lats_us)) if lats_us else 0.0,
            "median_infer_us": float(np.median(lats_us)) if lats_us else 0.0,
            "mean_target_r": mean_r,
            "mean_target_c": mean_c,
            "last_step": last_step,
        }
    finally:
        ctrl.close()


def _save_stage1_plot(
    last_bgr: np.ndarray,
    res_bright: dict[str, Any],
    res_red: dict[str, Any],
    out_png: Path,
    cap_fps: float,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    h_img, w_img = last_bgr.shape[:2]

    # Panel 1: Live-Kamerabild + 12x12 Retina-Raster + Zentrum (6,6) + Zielmarker
    ax = axes[0]
    rgb = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2RGB)
    ax.imshow(rgb)
    for r in range(1, 12):
        ax.axhline(r * h_img / 12.0, color="#ffffff", alpha=0.22, linewidth=0.6)
    for c in range(1, 12):
        ax.axvline(c * w_img / 12.0, color="#ffffff", alpha=0.22, linewidth=0.6)

    cx = (6.5 / 12.0) * w_img
    cy = (6.5 / 12.0) * h_img
    ax.scatter([cx], [cy], marker="+", s=220, color="#22c55e", linewidths=2.0, label="Opt. Mitte (6,6)")

    for res, col, lbl in (
        (res_bright, "#facc15", "Bright Lock"),
        (res_red, "#ef4444", "Color-Red Lock"),
    ):
        st = res["last_step"]
        if st and st["active_lock"]:
            tr = int(st["engine"]["target_r"])
            tc = int(st["engine"]["target_c"])
            px = ((tc + 0.5) / 12.0) * w_img
            py = ((tr + 0.5) / 12.0) * h_img
            ax.scatter([px], [py], marker="o", s=130, facecolors="none", edgecolors=col, linewidths=2.2, label=f"{lbl} ({tr},{tc})")

    ax.set_title(f"Live RaspClaws Kamera ({w_img}×{h_img}, {cap_fps:.1f} FPS)", fontsize=10.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.88, facecolor="#0f172a", labelcolor="#ffffff")

    # Panels 2 & 3: 12x12 Hex-Retina Saliency-Heatmaps (Bright vs Color-Red)
    for ax_i, res, title_p in (
        (axes[1], res_bright, "Hex-Retina 12×12: Modus `bright`"),
        (axes[2], res_red, "Hex-Retina 12×12: Modus `color_red`"),
    ):
        st = res["last_step"]
        hv = st["frontend"]["hex_vals"]
        mask = st["frontend"]["active_mask"]
        im = ax_i.imshow(hv, cmap="inferno", origin="upper")
        fig.colorbar(im, ax=ax_i, fraction=0.046, pad=0.04)

        rr_m, cc_m = np.where(mask)
        if rr_m.size > 0:
            ax_i.scatter(cc_m, rr_m, marker="s", s=70, facecolors="none", edgecolors="#38bdf8", linewidths=1.5, label="Skelett-Zellen")
        ax_i.scatter([6], [6], marker="+", s=160, color="#22c55e", linewidths=2.0, label="Mitte (6,6)")

        if st["active_lock"]:
            tr = int(st["engine"]["target_r"])
            tc = int(st["engine"]["target_c"])
            ax_i.scatter([tc], [tr], marker="o", s=150, facecolors="none", edgecolors="#ffffff", linewidths=2.2, label=f"ProveNet ({tr},{tc})")
            cmds_txt = ", ".join(st["planned_cmds"]) if st["planned_cmds"] else "zentriert"
        else:
            cmds_txt = "kein Lock (über Schwelle)"

        ax_i.set_title(
            f"{title_p}\nBackend={res['backend']} ({res['mean_infer_us']:.1f} µs) | Plan: {cmds_txt}",
            fontsize=9.2,
            fontweight="bold",
        )
        ax_i.set_xlabel("Spalte c (0..11)")
        ax_i.set_ylabel("Zeile r (0..11)")
        ax_i.set_xticks(range(0, 12, 2))
        ax_i.set_yticks(range(0, 12, 2))
        ax_i.legend(loc="lower right", fontsize=7.4, framealpha=0.85, facecolor="#0f172a", labelcolor="#ffffff")

    fig.suptitle(
        "Adeept RaspClaws × ProveNet C99 — Stufe 1: Passiver Kamera- & Wahrnehmungs-Test (0 Servo-Befehle)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _connect_with_retry(host: str, standby_on_close: bool, attempts: int = 3) -> RaspClaws:
    """Verbindet mit kurzem Retry, falls das Pi-WLAN im Power-Save erst aufwachen muss."""
    last_err: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            return RaspClaws(host=host, timeout_sec=6.0, standby_on_close=standby_on_close)
        except Exception as exc:
            last_err = exc
            print(f"  Verbindungsversuch {i}/{attempts} fehlgeschlagen ({exc!r}) — warte 1.0 s...")
            time.sleep(1.0)
    assert last_err is not None
    raise last_err


def run_stage1(host: str, n_frames: int, out_dir: Path) -> None:
    print(f"=== Stufe 1 (Dry-Run, 0 Bewegung): Verbinde zu RaspClaws {host}:10223 / ZMQ:5555 ===")
    frames: list[np.ndarray] = []
    status_log: list[str] = []
    t_start = 0.0
    t_end = 0.0

    with _connect_with_retry(host=host, standby_on_close=False) as robot:
        res_cam = robot.camera_resume(wait_timeout=2.0)
        status_log.append(f"camera_resume -> {res_cam}")
        print(f"TCP verbunden! camera_resume status: {res_cam!r}")

        # Warm-up für ZMQ PUB/SUB Slow-Joiner (~300 ms max)
        warm_ok = False
        for _ in range(15):
            f0 = robot.capture_bgr(timeout_ms=500)
            if f0 is not None:
                warm_ok = True
                break
        if not warm_ok:
            raise RuntimeError("ZMQ Port 5555 lieferte kein Kamerabild nach camera_resume().")

        t_start = time.perf_counter()
        while len(frames) < n_frames:
            frm = robot.capture_bgr(timeout_ms=1500)
            if frm is not None:
                frames.append(frm)
            time.sleep(0.02)
        t_end = time.perf_counter()
        status_log.append(f"last_status -> {robot.last_status()}")

    cap_sec = max(1e-6, t_end - t_start)
    cap_fps = len(frames) / cap_sec
    last_bgr = frames[-1]
    h_img, w_img = last_bgr.shape[:2]

    mean_luma = float(np.mean(cv2.cvtColor(last_bgr, cv2.COLOR_BGR2GRAY)))
    r_ch = last_bgr[:, :, 2].astype(np.float32)
    g_ch = last_bgr[:, :, 1].astype(np.float32)
    b_ch = last_bgr[:, :, 0].astype(np.float32)
    red_excess = r_ch - 0.5 * (g_ch + b_ch)
    max_red_excess = float(np.max(red_excess))

    res_bright = _analyze_mode(frames, "bright", sensitivity=0.45)
    res_red = _analyze_mode(frames, "color_red", sensitivity=0.45)
    res_motion = _analyze_mode(frames, "motion", sensitivity=0.40)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_raw = out_dir / "raspclaws_stage1_raw.jpg"
    out_png = out_dir / "raspclaws_stage1_diag.png"
    out_json = out_dir / "raspclaws_stage1_summary.json"
    cv2.imwrite(str(out_raw), last_bgr)
    _save_stage1_plot(last_bgr, res_bright, res_red, out_png, cap_fps)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        st = d["last_step"]
        out = {k: v for k, v in d.items() if k != "last_step"}
        if st:
            out["last_lock"] = bool(st["active_lock"])
            out["last_target_rc"] = [int(st["engine"]["target_r"]), int(st["engine"]["target_c"])]
            out["last_planned_cmds"] = list(st["planned_cmds"])
            out["last_peak_val"] = float(st["frontend"]["peak_val"])
            out["last_threshold"] = float(st["frontend"]["threshold"])
        return out

    summary = {
        "host": host,
        "frames_captured": len(frames),
        "frame_shape": [int(h_img), int(w_img), int(last_bgr.shape[2])],
        "capture_fps": cap_fps,
        "mean_luma": mean_luma,
        "max_red_excess": max_red_excess,
        "status_log": status_log,
        "modes": {
            "bright": _strip(res_bright),
            "color_red": _strip(res_red),
            "motion": _strip(res_motion),
        },
        "files": {
            "raw_jpg": str(out_raw),
            "diag_png": str(out_png),
        },
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Frames empfangen : {len(frames)} ({w_img}x{h_img} BGR), effektive Rate={cap_fps:.1f} FPS")
    print(f"Bild-Statistik   : mittlere Helligkeit={mean_luma:.1f}/255, max Rot-Überschuss={max_red_excess:.1f}")
    for m_name, m_data in summary["modes"].items():
        print(
            f"  [{m_name:9s}] backend={m_data['backend']:10s} | lat={m_data['mean_infer_us']:6.1f} µs | "
            f"locks={m_data['locks']}/{m_data['frames']} | pos=({m_data['last_target_rc'][0]},{m_data['last_target_rc'][1]}) "
            f"peak={m_data['last_peak_val']:.1f} (thr={m_data['last_threshold']:.1f}) | plan={m_data['last_planned_cmds']}"
        )
    print(f"Diagnosebild -> {out_png}")
    print(f"JSON-Log     -> {out_json}")


def _draw_retina_overlay(ax: plt.Axes, bgr: np.ndarray, st: dict[str, Any] | None, title_s: str, color_lock: str) -> None:
    h_img, w_img = bgr.shape[:2]
    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    for r in range(1, 12):
        ax.axhline(r * h_img / 12.0, color="#ffffff", alpha=0.22, linewidth=0.6)
    for c in range(1, 12):
        ax.axvline(c * w_img / 12.0, color="#ffffff", alpha=0.22, linewidth=0.6)
    cx = (6.5 / 12.0) * w_img
    cy = (6.5 / 12.0) * h_img
    ax.scatter([cx], [cy], marker="+", s=220, color="#22c55e", linewidths=2.2, label="Mitte (6,6)")
    if st and st["active_lock"]:
        tr = int(st["engine"]["target_r"])
        tc = int(st["engine"]["target_c"])
        px = ((tc + 0.5) / 12.0) * w_img
        py = ((tr + 0.5) / 12.0) * h_img
        ax.scatter([px], [py], marker="o", s=160, facecolors="none", edgecolors=color_lock, linewidths=2.4, label=f"Lock ({tr},{tc})")
    ax.set_title(title_s, fontsize=10.2, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.88, facecolor="#0f172a", labelcolor="#ffffff")


def _save_stage2_plot(
    before_bgr: np.ndarray,
    before_st: dict[str, Any] | None,
    after_bgr: np.ndarray,
    after_st: dict[str, Any] | None,
    traj: list[dict[str, Any]],
    out_png: Path,
    mode: str,
    title_stage: str = "Stufe 2: Aktives Kamera-Zentrieren",
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    _draw_retina_overlay(axes[0], before_bgr, before_st, "Vorher (Start)", "#facc15")
    _draw_retina_overlay(axes[1], after_bgr, after_st, "Nachher (ProveNet C99)", "#ef4444")

    ax = axes[2]
    steps = [int(t["step"]) for t in traj]
    l1s = [t["l1_dist"] if t["lock"] else np.nan for t in traj]
    dr = [t["target_r"] - 6 if t["lock"] else np.nan for t in traj]
    dc = [t["target_c"] - 6 if t["lock"] else np.nan for t in traj]
    ax.plot(steps, l1s, "-o", color="#2563eb", linewidth=2.2, label="L1-Fehler |r-6|+|c-6|")
    ax.plot(steps, dr, "--s", color="#f97316", alpha=0.8, linewidth=1.4, label="Zeilen-Ablage (r-6)")
    ax.plot(steps, dc, ":^", color="#10b981", alpha=0.85, linewidth=1.6, label="Spalten-Ablage (c-6)")
    ax.axhline(0, color="#0f172a", linewidth=1.0, alpha=0.5)
    ax.set_xlabel("Closed-Loop Schritt")
    ax.set_ylabel("Retina-Zellen Ablage")
    ax.set_title("Such- & Zentrierungs-Verlauf", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    mean_us = float(np.mean([t["infer_us"] for t in traj])) if traj else 0.0
    tot_cmds = sum(len(t["sent_cmds"]) for t in traj)
    fig.suptitle(
        f"Adeept RaspClaws × ProveNet C99 — {title_stage} ({mode}, {tot_cmds} Befehle, {mean_us:.1f} µs)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_stage2(
    host: str,
    mode: str,
    steps: int,
    out_dir: Path,
    sensitivity: float = 0.45,
    invert_pan: bool = False,
    invert_tilt: bool = False,
) -> None:
    print(
        f"=== Stufe 2 (Kamera Pan/Tilt Zentrierung, kein Laufen): {host}, mode={mode}, "
        f"steps={steps}, sens={sensitivity}, inv_pan={invert_pan}, inv_tilt={invert_tilt} ==="
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with _connect_with_retry(host=host, standby_on_close=True) as robot:
        print("wakeup:", robot.wakeup(wait_timeout=2.0))
        time.sleep(0.4)
        print("camera_resume:", robot.camera_resume(wait_timeout=2.0))
        robot.look_home()
        time.sleep(0.7)

        # Warm-up für frisches Post-lookHome Bild
        before_bgr: np.ndarray | None = None
        for _ in range(15):
            f0 = robot.capture_bgr(timeout_ms=500)
            if f0 is not None:
                before_bgr = f0
                break
        if before_bgr is None:
            raise RuntimeError("ZMQ Port 5555 lieferte kein Bild in Stufe 2.")

        with RaspClawsServoController(
            robot=robot,
            detector_mode=mode,
            extraction="peak_skeleton",
            sensitivity=sensitivity,
            dry_run=False,
            cmd_interval_sec=0.22,
            invert_pan=invert_pan,
            invert_tilt=invert_tilt,
            prefer_c99=True,
        ) as ctrl:
            traj: list[dict[str, Any]] = []
            last_bgr = before_bgr
            before_st: dict[str, Any] | None = None
            last_st: dict[str, Any] | None = None
            centered_streak = 0
            unlock_streak = 0
            ever_locked = False
            cmds_sent = 0

            for idx in range(steps):
                frm = before_bgr if idx == 0 else robot.capture_bgr(timeout_ms=1000)
                if frm is None:
                    continue
                last_bgr = frm
                st = ctrl.step_from_frame(frm)
                if idx == 0:
                    before_st = st
                last_st = st

                lock = bool(st["active_lock"])
                tr = int(st["engine"]["target_r"])
                tc = int(st["engine"]["target_c"])
                l1 = abs(tr - 6) + abs(tc - 6) if lock else -1
                sent = list(st["sent_cmds"])
                cmds_sent += len(sent)

                traj.append(
                    {
                        "step": idx,
                        "lock": lock,
                        "target_r": tr,
                        "target_c": tc,
                        "l1_dist": l1,
                        "planned_cmds": list(st["planned_cmds"]),
                        "sent_cmds": sent,
                        "infer_us": float(st["engine"]["infer_us"]),
                        "peak_val": float(st["frontend"]["peak_val"]),
                        "threshold": float(st["frontend"]["threshold"]),
                    }
                )
                print(
                    f"  step={idx:02d} lock={lock} target=({tr},{tc}) L1={l1} "
                    f"peak={st['frontend']['peak_val']:.1f} (thr={st['frontend']['threshold']:.1f}) "
                    f"plan={st['planned_cmds']} sent={sent} lat={st['engine']['infer_us']:.1f}us"
                )

                if lock:
                    ever_locked = True
                    unlock_streak = 0
                    if l1 == 0 and not st["planned_cmds"]:
                        centered_streak += 1
                    else:
                        centered_streak = 0
                else:
                    centered_streak = 0
                    if ever_locked:
                        unlock_streak += 1

                if centered_streak >= 3:
                    print(f"Objekt sauber in Mitte (6,6) zentriert ({centered_streak} Frames stabil) -> Stopp.")
                    break
                if ever_locked and unlock_streak >= 4:
                    print("Lock 4x hintereinander verloren -> Sicherheits-Stopp.")
                    break

                # Nach gesendetem Servo-Befehl kurz einschwingen lassen, damit nächster Frame aktuell ist
                time.sleep(0.25 if sent else 0.12)

            time.sleep(0.5)
            final_fresh = robot.capture_bgr(timeout_ms=600)
            if final_fresh is not None:
                last_bgr = final_fresh
                # Ein letzter passiver Auswerte-Pass nur fürs finale Plot-Overlay (ohne Senden)
                ctrl.dry_run = True
                last_st = ctrl.step_from_frame(last_bgr)

        p_bef = out_dir / "raspclaws_stage2_before.jpg"
        p_aft = out_dir / "raspclaws_stage2_after.jpg"
        p_png = out_dir / "raspclaws_stage2_result.png"
        p_json = out_dir / "raspclaws_stage2_summary.json"
        cv2.imwrite(str(p_bef), before_bgr)
        cv2.imwrite(str(p_aft), last_bgr)
        _save_stage2_plot(before_bgr, before_st, last_bgr, last_st, traj, p_png, mode)
        summary = {
            "host": host,
            "mode": mode,
            "sensitivity": sensitivity,
            "invert_pan": invert_pan,
            "invert_tilt": invert_tilt,
            "cmds_sent": cmds_sent,
            "centered_streak": centered_streak,
            "before": {
                "lock": bool(before_st["active_lock"]) if before_st else False,
                "target_rc": [int(before_st["engine"]["target_r"]), int(before_st["engine"]["target_c"])] if before_st else [-1, -1],
            },
            "after": {
                "lock": bool(last_st["active_lock"]) if last_st else False,
                "target_rc": [int(last_st["engine"]["target_r"]), int(last_st["engine"]["target_c"])] if last_st else [-1, -1],
            },
            "traj": traj,
            "files": {"before_jpg": str(p_bef), "after_jpg": str(p_aft), "result_png": str(p_png)},
        }
        p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Ergebnisbild -> {p_png} (Befehle={cmds_sent})")


def run_stage3_find_and_center(
    host: str,
    mode: str = "color_red",
    steps: int = 35,
    out_dir: Path = Path("."),
    sensitivity: float = 0.45,
    min_response: float | None = None,
) -> None:
    """Stufe 3a: Beine bleiben 100% WEICH (servoStandby), Kopf schwenkt weg, sucht Objekt & zentriert im Deadband."""
    print(f"=== Stufe 3a (Objekt finden & zentrieren, Beinservos WEICH): {host}, mode={mode}, steps={steps} ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    with _connect_with_retry(host=host, standby_on_close=True) as robot:
        st_sb0 = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Initialer Standby (Beine weich): {st_sb0!r}")
        print(f"Kamera-Resume: {robot.camera_resume(wait_timeout=2.0)!r}")

        # Kopf aus lookHome bewusst wegschwenken (nur Kanal 12/13, ohne wakeup!)
        robot.look_home()
        time.sleep(0.5)
        for _ in range(5):
            robot.look_left()
            time.sleep(0.18)
        for _ in range(2):
            robot.look_up()
            time.sleep(0.18)
        time.sleep(0.5)

        start_bgr: np.ndarray | None = None
        for _ in range(15):
            f0 = robot.capture_bgr(timeout_ms=600)
            if f0 is not None:
                start_bgr = f0
                break
        if start_bgr is None:
            raise RuntimeError("ZMQ Port 5555 lieferte kein Bild in Stufe 3a.")

        with RaspClawsServoController(
            robot=robot,
            detector_mode=mode,
            extraction="peak_skeleton",
            sensitivity=sensitivity,
            dry_run=False,
            cmd_interval_sec=0.22,
            deadband_r=1,
            deadband_c=1,
            enable_search=True,
            allow_body_turn=False,
            search_after_lost_frames=4,
            search_head_span=7,
            min_response=min_response,
            prefer_c99=True,
        ) as ctrl:
            traj: list[dict[str, Any]] = []
            start_st: dict[str, Any] | None = None
            last_st: dict[str, Any] | None = None
            last_bgr = start_bgr
            locked_streak = 0
            cmds_sent = 0

            for idx in range(steps):
                frm = start_bgr if idx == 0 else robot.capture_bgr(timeout_ms=1000)
                if frm is None:
                    continue
                last_bgr = frm
                st = ctrl.step_from_frame(frm)
                if idx == 0:
                    start_st = st
                last_st = st

                lock = bool(st["active_lock"])
                tr = int(st["engine"]["target_r"])
                tc = int(st["engine"]["target_c"])
                l1 = abs(tr - 6) + abs(tc - 6) if lock else -1
                sent = list(st["sent_cmds"])
                cmds_sent += len(sent)
                state = str(st["state"])

                traj.append(
                    {
                        "step": idx,
                        "state": state,
                        "lock": lock,
                        "target_r": tr,
                        "target_c": tc,
                        "l1_dist": l1,
                        "planned_cmds": list(st["planned_cmds"]),
                        "sent_cmds": sent,
                        "infer_us": float(st["engine"]["infer_us"]),
                        "peak_val": float(st["frontend"]["peak_val"]),
                    }
                )
                print(
                    f"  step={idx:02d} state={state:14s} lock={lock} target=({tr},{tc}) L1={l1:2d} "
                    f"sent={sent} lat={st['engine']['infer_us']:.1f}us"
                )

                if state == "LOCKED":
                    locked_streak += 1
                    if locked_streak >= 3:
                        print(f"Gefunden & zitterfrei im Deadband (|r-6|<=1, c=6) zentriert ({locked_streak} Frames) -> fertig!")
                        break
                else:
                    locked_streak = 0

                time.sleep(0.24 if sent else 0.10)

            time.sleep(0.4)
            f_end = robot.capture_bgr(timeout_ms=600)
            if f_end is not None:
                last_bgr = f_end
                ctrl.dry_run = True
                last_st = ctrl.step_from_frame(last_bgr)

        st_sb_end = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Abschluss-Standby (Beine weich): {st_sb_end!r}")

    p_bef = out_dir / "raspclaws_stage3_start.jpg"
    p_aft = out_dir / "raspclaws_stage3_found.jpg"
    p_png = out_dir / "raspclaws_stage3_find_center.png"
    p_json = out_dir / "raspclaws_stage3_summary.json"
    cv2.imwrite(str(p_bef), start_bgr)
    cv2.imwrite(str(p_aft), last_bgr)
    _save_stage2_plot(
        start_bgr,
        start_st,
        last_bgr,
        last_st,
        traj,
        p_png,
        f"{mode}, Auto-Suche + Deadband",
        title_stage="Stufe 3a: Beine weich, Suchen & Zentrieren",
    )
    summary = {
        "host": host,
        "mode": mode,
        "initial_standby_ack": st_sb0,
        "final_standby_ack": st_sb_end,
        "cmds_sent": cmds_sent,
        "locked_streak": locked_streak,
        "traj": traj,
        "files": {"start_jpg": str(p_bef), "found_jpg": str(p_aft), "result_png": str(p_png)},
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Stufe-3a Grafik -> {p_png} (Befehle={cmds_sent})")


def run_stage4_gaze_to_body_align(
    host: str,
    mode: str = "color_red",
    steps: int = 35,
    out_dir: Path = Path("."),
    sensitivity: float = 0.45,
    min_response: float | None = None,
    body_turn_sec: float = 1.8,
) -> None:
    """Stufe 4: Kopf findet & zentriert Ziel weich -> nach 2 s Lock richtet Körper Beine aus -> Beine wieder weich."""
    print(f"=== Stufe 4 (Gaze-to-Body Alignment, 2.0 s Verzögerung): {host}, mode={mode}, turn={body_turn_sec}s ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    with _connect_with_retry(host=host, standby_on_close=True) as robot:
        st_sb0 = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Initialer Standby (Beine weich): {st_sb0!r}")
        print(f"Kamera-Resume: {robot.camera_resume(wait_timeout=2.0)!r}")
        robot.look_home()
        time.sleep(0.5)
        # Sicherheitshalber 2 Schritte nach links, falls Ziel bei lookHome zu mittig liegt,
        # damit sicher |head_pan_steps| >= 2 nach dem Tracken erreicht wird.
        for _ in range(2):
            robot.look_left()
            time.sleep(0.18)
        time.sleep(0.4)

        start_bgr: np.ndarray | None = None
        for _ in range(15):
            f0 = robot.capture_bgr(timeout_ms=600)
            if f0 is not None:
                start_bgr = f0
                break
        if start_bgr is None:
            raise RuntimeError("ZMQ Port 5555 lieferte kein Bild in Stufe 4.")

        with RaspClawsServoController(
            robot=robot,
            detector_mode=mode,
            extraction="peak_skeleton",
            sensitivity=sensitivity,
            dry_run=False,
            cmd_interval_sec=0.22,
            deadband_r=1,
            deadband_c=1,
            enable_search=True,
            allow_body_turn=False,
            search_after_lost_frames=4,
            search_head_span=6,
            body_turn_sec=body_turn_sec,
            wakeup_settle_sec=0.65,
            align_body_to_head=True,
            align_delay_sec=2.0,
            align_deadband_steps=2,
            align_cooldown_sec=5.0,
            min_response=min_response,
            prefer_c99=True,
        ) as ctrl:
            traj: list[dict[str, Any]] = []
            start_st: dict[str, Any] | None = None
            last_st: dict[str, Any] | None = None
            last_bgr = start_bgr
            aligned_done = False
            post_align_steps = 0
            cmds_sent = 0

            for idx in range(steps):
                frm = start_bgr if idx == 0 else robot.capture_bgr(timeout_ms=1000)
                if frm is None:
                    continue
                last_bgr = frm
                st = ctrl.step_from_frame(frm)
                if idx == 0:
                    start_st = st
                last_st = st

                lock = bool(st["active_lock"])
                tr = int(st["engine"]["target_r"])
                tc = int(st["engine"]["target_c"])
                l1 = abs(tr - 6) + abs(tc - 6) if lock else -1
                sent = list(st["sent_cmds"])
                cmds_sent += len(sent)
                state = str(st["state"])
                pan_s = int(st["head_pan_steps"])
                cd = st["align_countdown_sec"]

                traj.append(
                    {
                        "step": idx,
                        "state": state,
                        "pan_steps": pan_s,
                        "countdown_sec": cd,
                        "lock": lock,
                        "target_r": tr,
                        "target_c": tc,
                        "l1_dist": l1,
                        "planned_cmds": list(st["planned_cmds"]),
                        "sent_cmds": sent,
                        "infer_us": float(st["engine"]["infer_us"]),
                    }
                )
                cd_str = f" cd={cd:.1f}s" if cd is not None else ""
                print(
                    f"  step={idx:02d} state={state:11s} pan={pan_s:+d}{cd_str:9s} "
                    f"lock={lock} target=({tr},{tc}) L1={l1:2d} sent={sent}"
                )

                if state == "ALIGN_BODY":
                    aligned_done = True
                    time.sleep(0.5)
                    continue
                if aligned_done:
                    post_align_steps += 1
                    if post_align_steps >= 4:
                        print("Nach Ausrichtung stabil (kein Bein-Zappeln) -> fertig!")
                        break

                time.sleep(0.24 if sent else 0.25)

            time.sleep(0.4)
            f_end = robot.capture_bgr(timeout_ms=600)
            if f_end is not None:
                last_bgr = f_end
                ctrl.dry_run = True
                last_st = ctrl.step_from_frame(last_bgr)

        st_sb_end = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Abschluss-Standby (Beine weich): {st_sb_end!r}")

    p_bef = out_dir / "raspclaws_stage4_start.jpg"
    p_aft = out_dir / "raspclaws_stage4_after.jpg"
    p_png = out_dir / "raspclaws_stage4_align.png"
    p_json = out_dir / "raspclaws_stage4_summary.json"
    cv2.imwrite(str(p_bef), start_bgr)
    cv2.imwrite(str(p_aft), last_bgr)
    _save_stage2_plot(
        start_bgr,
        start_st,
        last_bgr,
        last_st,
        traj,
        p_png,
        f"{mode}, Align-to-Head 2s",
        title_stage="Stufe 4: Kopf->Körper Ausrichtung (Beine danach wieder weich)",
    )
    summary = {
        "host": host,
        "mode": mode,
        "aligned_done": aligned_done,
        "initial_standby_ack": st_sb0,
        "final_standby_ack": st_sb_end,
        "cmds_sent": cmds_sent,
        "traj": traj,
        "files": {"start_jpg": str(p_bef), "after_jpg": str(p_aft), "result_png": str(p_png)},
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Stufe-4 Grafik -> {p_png} (Befehle={cmds_sent})")


def _save_stage5_plot(
    start_bgr: np.ndarray,
    start_st: dict[str, Any] | None,
    found_bgr: np.ndarray,
    found_st: dict[str, Any] | None,
    found_pan: int,
    final_bgr: np.ndarray,
    final_st: dict[str, Any] | None,
    final_pan: int,
    traj: list[dict[str, Any]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19.2, 4.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    _draw_retina_overlay(axes[0], start_bgr, start_st, "1. Start (lookHome — blind)", "#facc15")
    _draw_retina_overlay(axes[1], found_bgr, found_st, f"2. Kopf-Lock (pan={found_pan:+d}, Beine weich)", "#38bdf8")
    _draw_retina_overlay(axes[2], final_bgr, final_st, f"3. Körper ausgerichtet (pan={final_pan:+d})", "#22c55e")

    ax = axes[3]
    steps = [int(t["step"]) for t in traj]
    pans = [int(t["pan_steps"]) for t in traj]
    l1s = [t["l1_dist"] if t["lock"] else np.nan for t in traj]
    ax.plot(steps, pans, "-s", color="#8b5cf6", linewidth=2.0, label="Kopf-Pan (Schritte)")
    ax.plot(steps, l1s, "-o", color="#2563eb", linewidth=1.8, label="Retina L1-Fehler")
    for t in traj:
        if t["state"] == "ALIGN_BODY":
            ax.axvline(t["step"], color="#16a34a", linestyle="--", linewidth=1.8, label="ALIGN_BODY")
        elif t["state"] == "SCAN_BODY":
            ax.axvline(t["step"], color="#ef4444", linestyle=":", linewidth=1.6, label="SCAN_BODY")
    ax.axhline(0, color="#0f172a", linewidth=1.0, alpha=0.5)
    ax.set_xlabel("Closed-Loop Schritt")
    ax.set_ylabel("Schritte / Retina-Ablage")
    ax.set_title("4. Boden-Suche & Ausrichtung", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="best", fontsize=7.8, framealpha=0.92)

    mean_us = float(np.mean([t["infer_us"] for t in traj])) if traj else 0.0
    tot_cmds = sum(len(t["sent_cmds"]) for t in traj)
    fig.suptitle(
        f"Adeept RaspClaws × ProveNet C99 — Stufe 5 Boden-Test: Finden -> Zentrieren -> Körper ausrichten ({tot_cmds} Befehle, {mean_us:.1f} µs)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_stage5_floor_find_and_align(
    host: str,
    mode: str = "color_red",
    steps: int = 65,
    out_dir: Path = Path("."),
    sensitivity: float = 0.45,
    min_response: float | None = 55.0,
    body_turn_sec: float = 1.8,
) -> None:
    """Stufe 5 (Boden-Test): Blatt links außer Sicht -> finden -> 2 s halten -> Körper ausrichten -> geradeaus prüfen."""
    print(f"=== Stufe 5 Boden-Test (Finden -> Ausrichten auf roten DIN-A4 Bogen): {host} ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    with _connect_with_retry(host=host, standby_on_close=True) as robot:
        st_sb0 = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Initialer Standby (Beine weich): {st_sb0!r}")
        print(f"Kamera-Resume: {robot.camera_resume(wait_timeout=2.0)!r}")
        robot.look_home()
        time.sleep(0.5)

        start_bgr: np.ndarray | None = None
        for _ in range(15):
            f0 = robot.capture_bgr(timeout_ms=600)
            if f0 is not None:
                start_bgr = f0
                break
        if start_bgr is None:
            raise RuntimeError("ZMQ Port 5555 lieferte kein Bild in Stufe 5.")

        with RaspClawsServoController(
            robot=robot,
            detector_mode=mode,
            extraction="peak_skeleton",
            sensitivity=sensitivity,
            dry_run=False,
            cmd_interval_sec=0.22,
            deadband_r=1,
            deadband_c=1,
            enable_search=True,
            allow_body_turn=True,
            search_after_lost_frames=3,
            search_head_span=7,
            body_turn_sec=body_turn_sec,
            wakeup_settle_sec=0.65,
            align_body_to_head=True,
            align_delay_sec=2.0,
            align_deadband_steps=2,
            align_cooldown_sec=3.5,
            align_sec_per_step=0.30,
            min_response=min_response,
            prefer_c99=True,
        ) as ctrl:
            traj: list[dict[str, Any]] = []
            start_st: dict[str, Any] | None = None
            found_bgr: np.ndarray | None = None
            found_st: dict[str, Any] | None = None
            found_pan = 0
            final_st: dict[str, Any] | None = None
            final_bgr = start_bgr
            align_count = 0
            straight_locked_streak = 0
            cmds_sent = 0

            for idx in range(steps):
                frm = start_bgr if idx == 0 else robot.capture_bgr(timeout_ms=1000)
                if frm is None:
                    continue
                final_bgr = frm
                st = ctrl.step_from_frame(frm)
                if idx == 0:
                    start_st = st
                final_st = st

                lock = bool(st["active_lock"])
                tr = int(st["engine"]["target_r"])
                tc = int(st["engine"]["target_c"])
                l1 = abs(tr - 6) + abs(tc - 6) if lock else -1
                sent = list(st["sent_cmds"])
                cmds_sent += len(sent)
                state = str(st["state"])
                pan_s = int(st["head_pan_steps"])
                cd = st["align_countdown_sec"]

                if found_bgr is None and state == "LOCKED":
                    found_bgr = frm.copy()
                    found_st = st
                    found_pan = pan_s

                traj.append(
                    {
                        "step": idx,
                        "state": state,
                        "pan_steps": pan_s,
                        "countdown_sec": cd,
                        "lock": lock,
                        "target_r": tr,
                        "target_c": tc,
                        "l1_dist": l1,
                        "planned_cmds": list(st["planned_cmds"]),
                        "sent_cmds": sent,
                        "infer_us": float(st["engine"]["infer_us"]),
                    }
                )
                cd_str = f" cd={cd:.1f}s" if cd is not None else ""
                print(
                    f"  step={idx:02d} state={state:14s} pan={pan_s:+d}{cd_str:9s} "
                    f"lock={lock} target=({tr},{tc}) L1={l1:2d} sent={sent}"
                )

                if state == "ALIGN_BODY":
                    align_count += 1
                    straight_locked_streak = 0
                    time.sleep(0.5)
                    continue

                if align_count >= 1 and state == "LOCKED" and abs(pan_s) < 2:
                    straight_locked_streak += 1
                    if straight_locked_streak >= 3:
                        print(f"Ausgerichtet! Ziel liegt geradeaus vor dem Roboter (pan={pan_s:+d}, L1={l1}) -> fertig!")
                        break
                else:
                    straight_locked_streak = 0

                if align_count >= 2 and straight_locked_streak == 0 and cd is None and idx > 45:
                    break

                time.sleep(0.24 if sent else 0.25)

            time.sleep(0.4)
            f_end = robot.capture_bgr(timeout_ms=600)
            if f_end is not None:
                final_bgr = f_end
                ctrl.dry_run = True
                final_st = ctrl.step_from_frame(final_bgr)
            final_pan = robot.head_pan_steps

        st_sb_end = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Abschluss-Standby (Beine weich): {st_sb_end!r}")

    if found_bgr is None:
        found_bgr = final_bgr
        found_st = final_st
        found_pan = final_pan

    p_png = out_dir / "raspclaws_stage5_floor_align.png"
    p_json = out_dir / "raspclaws_stage5_summary.json"
    _save_stage5_plot(
        start_bgr, start_st, found_bgr, found_st, found_pan, final_bgr, final_st, final_pan, traj, p_png
    )
    summary = {
        "host": host,
        "mode": mode,
        "align_count": align_count,
        "found_pan_steps": found_pan,
        "final_pan_steps": final_pan,
        "straight_locked_streak": straight_locked_streak,
        "initial_standby_ack": st_sb0,
        "final_standby_ack": st_sb_end,
        "cmds_sent": cmds_sent,
        "traj": traj,
        "result_png": str(p_png),
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Stufe-5 Grafik -> {p_png} (Befehle={cmds_sent}, Ausrichtungen={align_count})")


def run_stage6_continuous_vor_align(
    host: str,
    mode: str = "color_red",
    steps: int = 140,
    out_dir: Path = Path("."),
    sensitivity: float = 0.45,
    min_response: float | None = 55.0,
) -> None:
    """Stufe 6 (Boden-VOR): Kopf verfolgt Ziel KONTINUIERLICH während der Körperdrehung & stoppt bei pan<=1."""
    print(f"=== Stufe 6 Kontinuierliche VOR-Ausrichtung (Boden): {host}, mode={mode} ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    with _connect_with_retry(host=host, standby_on_close=True) as robot:
        st_sb0 = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Initialer Standby (Beine weich): {st_sb0!r}")
        print(f"Kamera-Resume: {robot.camera_resume(wait_timeout=2.0)!r}")
        robot.look_home()
        time.sleep(0.5)

        start_bgr: np.ndarray | None = None
        for _ in range(15):
            f0 = robot.capture_bgr(timeout_ms=600)
            if f0 is not None:
                start_bgr = f0
                break
        if start_bgr is None:
            raise RuntimeError("ZMQ Port 5555 lieferte kein Bild in Stufe 6.")

        with RaspClawsServoController(
            robot=robot,
            detector_mode=mode,
            extraction="peak_skeleton",
            sensitivity=sensitivity,
            dry_run=False,
            cmd_interval_sec=0.14,
            deadband_r=1,
            deadband_c=1,
            enable_search=True,
            allow_body_turn=False,
            search_after_lost_frames=4,
            search_head_span=7,
            wakeup_settle_sec=0.65,
            align_body_to_head=True,
            align_delay_sec=2.0,
            align_deadband_steps=2,
            align_stop_steps=1,
            min_align_turn_sec=0.45,
            max_align_turn_sec=5.5,
            align_cooldown_sec=4.0,
            restore_head_on_wakeup=False,
            min_response=min_response,
            prefer_c99=True,
        ) as ctrl:
            # Falls Roboter noch vom vorherigen Test genau auf das Blatt schaut, kurz wegdrehen für echten Boden-Test
            ctrl.dry_run = True
            probe = ctrl.step_from_frame(start_bgr)
            if probe["active_lock"] and abs(int(probe["engine"]["target_c"]) - 6) <= 2:
                print("Roboter schaut noch geradeaus aufs Ziel -> drehe Ausgangslage 1.6s nach rechts...")
                robot.turn_pulse("right", duration_sec=1.6, wakeup_settle_sec=0.65, standby_after=True)
                time.sleep(0.4)
                for _ in range(10):
                    f_new = robot.capture_bgr(timeout_ms=500)
                    if f_new is not None:
                        start_bgr = f_new
                        break
            ctrl.dry_run = False
            ctrl.reset_search()

            traj: list[dict[str, Any]] = []
            start_st: dict[str, Any] | None = None
            found_bgr: np.ndarray | None = None
            found_st: dict[str, Any] | None = None
            found_pan = 0
            final_st: dict[str, Any] | None = None
            final_bgr = start_bgr
            cmds_sent = 0
            vor_head_cmds = 0
            align_events = 0
            post_done_frames = 0
            done_seen = False

            for idx in range(steps):
                frm = start_bgr if idx == 0 else robot.capture_bgr(timeout_ms=600)
                if frm is None:
                    continue
                final_bgr = frm
                st = ctrl.step_from_frame(frm)
                if idx == 0:
                    start_st = st
                final_st = st

                lock = bool(st["active_lock"])
                tr = int(st["engine"]["target_r"])
                tc = int(st["engine"]["target_c"])
                l1 = abs(tr - 6) + abs(tc - 6) if lock else -1
                sent = list(st["sent_cmds"])
                cmds_sent += len(sent)
                state = str(st["state"])
                pan_s = int(st["head_pan_steps"])
                cd = st["align_countdown_sec"]

                if found_bgr is None and state == "LOCKED":
                    found_bgr = frm.copy()
                    found_st = st
                    found_pan = pan_s
                if state == "ALIGN_BODY":
                    align_events += 1
                    vor_head_cmds += sum(1 for c in sent if c.startswith("look"))
                if state in ("ALIGN_DONE", "ALIGN_STOP"):
                    done_seen = True

                traj.append(
                    {
                        "step": idx,
                        "state": state,
                        "pan_steps": pan_s,
                        "countdown_sec": cd,
                        "lock": lock,
                        "target_r": tr,
                        "target_c": tc,
                        "l1_dist": l1,
                        "planned_cmds": list(st["planned_cmds"]),
                        "sent_cmds": sent,
                        "infer_us": float(st["engine"]["infer_us"]),
                    }
                )
                cd_str = f" cd={cd:.1f}s" if cd is not None else ""
                print(
                    f"  step={idx:03d} state={state:14s} pan={pan_s:+d}{cd_str:9s} "
                    f"lock={lock} target=({tr},{tc}) L1={l1:2d} sent={sent}"
                )

                if done_seen:
                    post_done_frames += 1
                    if post_done_frames >= 5:
                        print(f"VOR-Ausrichtung sauber abgeschlossen (pan={pan_s:+d}, VOR-Kopfschritte={vor_head_cmds})!")
                        break

                time.sleep(0.08 if state == "ALIGN_BODY" else 0.14)

            time.sleep(0.4)
            f_end = robot.capture_bgr(timeout_ms=600)
            if f_end is not None:
                final_bgr = f_end
                ctrl.dry_run = True
                final_st = ctrl.step_from_frame(final_bgr)
            final_pan = robot.head_pan_steps

        st_sb_end = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Abschluss-Standby (Beine weich): {st_sb_end!r}")

    if found_bgr is None:
        found_bgr = final_bgr
        found_st = final_st
        found_pan = final_pan

    p_png = out_dir / "raspclaws_stage6_vor_align.png"
    p_json = out_dir / "raspclaws_stage6_summary.json"
    _save_stage5_plot(
        start_bgr, start_st, found_bgr, found_st, found_pan, final_bgr, final_st, final_pan, traj, p_png
    )
    summary = {
        "host": host,
        "mode": mode,
        "found_pan_steps": found_pan,
        "final_pan_steps": final_pan,
        "vor_head_cmds_during_turn": vor_head_cmds,
        "align_events": align_events,
        "done_seen": done_seen,
        "initial_standby_ack": st_sb0,
        "final_standby_ack": st_sb_end,
        "cmds_sent": cmds_sent,
        "traj": traj,
        "result_png": str(p_png),
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Stufe-6 Grafik -> {p_png} (Befehle={cmds_sent}, VOR-Kopfschritte={vor_head_cmds})")


def _save_stage7_plot(
    start_bgr: np.ndarray,
    start_st: dict[str, Any] | None,
    final_bgr: np.ndarray,
    final_st: dict[str, Any] | None,
    traj: list[dict[str, Any]],
    out_png: Path,
    stop_fill_pct: float = 50.0,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    _draw_retina_overlay(axes[0], start_bgr, start_st, "Vorher (Ziel voraus)", "#facc15")
    _draw_retina_overlay(axes[1], final_bgr, final_st, "Nachher (Hinlaufen -> Stopp)", "#22c55e")

    ax = axes[2]
    steps = [int(t["step"]) for t in traj]
    fills = [float(t["target_fill"]) * 100.0 for t in traj]
    pans = [int(t["pan_steps"]) for t in traj]
    ax.plot(steps, fills, "-o", color="#ef4444", linewidth=2.1, label="Rot-Fläche (% Retina)")
    ax.axhline(stop_fill_pct, color="#16a34a", linestyle="--", linewidth=1.4, label=f"Ziel-Stopp ({stop_fill_pct:.0f}%)")
    ax.set_xlabel("Closed-Loop Schritt")
    ax.set_ylabel("Zielfläche (%)")
    ax.set_title("Hinlaufen: Fläche & Kopf-Pan", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(steps, pans, ":s", color="#8b5cf6", linewidth=1.7, label="Kopf-Pan")
    ax2.set_ylabel("Kopf-Pan (Schritte)", color="#6d28d9")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, framealpha=0.92)

    mean_us = float(np.mean([t["infer_us"] for t in traj])) if traj else 0.0
    tot_cmds = sum(len(t["sent_cmds"]) for t in traj)
    fig.suptitle(
        f"Adeept RaspClaws × ProveNet C99 — Stufe 7 Boden-Test: Zum Ziel hinlaufen ({tot_cmds} Befehle, {mean_us:.1f} µs)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_stage7_approach_target(
    host: str,
    mode: str = "color_red",
    steps: int = 140,
    out_dir: Path = Path("."),
    sensitivity: float = 0.45,
    min_response: float | None = 55.0,
    stop_fill: float = 0.50,
) -> None:
    """Stufe 7 (Boden-/Tisch-Test): Richtet ggf. aus und läuft bis zum Größen-Stopp auf das Ziel zu."""
    print(f"=== Stufe 7 Test (Zum Objekt hinlaufen, stop_fill={stop_fill*100:.0f}%): {host}, mode={mode} ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    with _connect_with_retry(host=host, standby_on_close=True) as robot:
        st_sb0 = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Initialer Standby (Beine weich): {st_sb0!r}")
        print(f"Kamera-Resume: {robot.camera_resume(wait_timeout=2.0)!r}")
        robot.look_home()
        time.sleep(0.5)

        start_bgr: np.ndarray | None = None
        for _ in range(15):
            f0 = robot.capture_bgr(timeout_ms=600)
            if f0 is not None:
                start_bgr = f0
                break
        if start_bgr is None:
            raise RuntimeError("ZMQ Port 5555 lieferte kein Bild in Stufe 7.")

        with RaspClawsServoController(
            robot=robot,
            detector_mode=mode,
            extraction="peak_skeleton",
            sensitivity=sensitivity,
            dry_run=False,
            cmd_interval_sec=0.14,
            deadband_r=1,
            deadband_c=1,
            enable_search=True,
            allow_body_turn=False,
            search_after_lost_frames=4,
            search_head_span=7,
            wakeup_settle_sec=0.65,
            align_body_to_head=True,
            align_delay_sec=1.5,
            align_deadband_steps=2,
            align_stop_steps=1,
            min_align_turn_sec=0.45,
            max_align_turn_sec=4.5,
            align_cooldown_sec=2.0,
            enable_approach=True,
            approach_delay_sec=1.5,
            approach_stop_fill=stop_fill,
            max_approach_sec=4.5,
            approach_lost_stop_sec=0.7,
            restore_head_on_wakeup=False,
            min_response=min_response,
            prefer_c99=True,
        ) as ctrl:
            traj: list[dict[str, Any]] = []
            start_st: dict[str, Any] | None = None
            final_st: dict[str, Any] | None = None
            final_bgr = start_bgr
            cmds_sent = 0
            walk_seen = False
            approach_bursts = 0
            stop_reason = "steps_limit"

            for idx in range(steps):
                frm = start_bgr if idx == 0 else robot.capture_bgr(timeout_ms=600)
                if frm is None:
                    continue
                final_bgr = frm
                st = ctrl.step_from_frame(frm)
                if idx == 0:
                    start_st = st
                final_st = st

                lock = bool(st["active_lock"])
                tr = int(st["engine"]["target_r"])
                tc = int(st["engine"]["target_c"])
                l1 = abs(tr - 6) + abs(tc - 6) if lock else -1
                sent = list(st["sent_cmds"])
                cmds_sent += len(sent)
                state = str(st["state"])
                pan_s = int(st["head_pan_steps"])
                fill_pct = float(st["target_fill"]) * 100.0

                if state == "APPROACH_WALK":
                    walk_seen = True

                traj.append(
                    {
                        "step": idx,
                        "state": state,
                        "pan_steps": pan_s,
                        "target_fill": float(st["target_fill"]),
                        "lock": lock,
                        "target_r": tr,
                        "target_c": tc,
                        "l1_dist": l1,
                        "sent_cmds": sent,
                        "infer_us": float(st["engine"]["infer_us"]),
                    }
                )
                print(
                    f"  step={idx:03d} state={state:14s} pan={pan_s:+d} fill={fill_pct:4.1f}% "
                    f"lock={lock} target=({tr},{tc}) sent={sent}"
                )

                if state == "ARRIVED":
                    stop_reason = "ARRIVED"
                    break
                if walk_seen and state == "APPROACH_STOP":
                    approach_bursts += 1
                    if (not lock) or approach_bursts >= 2:
                        stop_reason = "APPROACH_STOP"
                        break

                time.sleep(0.10 if state in ("APPROACH_WALK", "ALIGN_BODY") else 0.14)

            time.sleep(0.4)
            f_end = robot.capture_bgr(timeout_ms=600)
            if f_end is not None:
                final_bgr = f_end
                ctrl.dry_run = True
                final_st = ctrl.step_from_frame(final_bgr)

        st_sb_end = robot.standby(wait_timeout=1.5, retries=3)
        print(f"Abschluss-Standby (Beine weich): {st_sb_end!r}, Stopp-Grund={stop_reason}")

    p_png = out_dir / "raspclaws_stage7_approach.png"
    p_json = out_dir / "raspclaws_stage7_summary.json"
    _save_stage7_plot(start_bgr, start_st, final_bgr, final_st, traj, p_png, stop_fill_pct=stop_fill * 100.0)
    summary = {
        "host": host,
        "mode": mode,
        "walk_seen": walk_seen,
        "stop_reason": stop_reason,
        "initial_standby_ack": st_sb0,
        "final_standby_ack": st_sb_end,
        "cmds_sent": cmds_sent,
        "traj": traj,
        "result_png": str(p_png),
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Stufe-7 Grafik -> {p_png} (Befehle={cmds_sent}, Reason={stop_reason})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live-Test Adeept RaspClaws + ProveNet C99")
    ap.add_argument("--host", default="192.168.2.126", help="IP-Adresse des RaspClaws")
    ap.add_argument(
        "--stage",
        type=int,
        default=1,
        choices=(1, 2, 3, 4, 5, 6, 7),
        help="1=Dry-Run, 2=Zentrieren, 3=Auto-Suche, 4=Ausrichten, 5=Boden Find+Align, 6=VOR-Align, 7=Hinlaufen",
    )
    ap.add_argument("--mode", default="color_red", choices=("bright", "color_red", "motion"))
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--sensitivity", type=float, default=0.45)
    ap.add_argument("--min-response", type=float, default=None)
    ap.add_argument("--turn-sec", type=float, default=1.8)
    ap.add_argument("--stop-fill", type=float, default=0.50)
    ap.add_argument("--invert-pan", action="store_true")
    ap.add_argument("--invert-tilt", action="store_true")
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "brains" / "raspclaws_live"),
        help="Ausgabeverzeichnis für Diagnosebilder",
    )
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    if args.stage == 1:
        run_stage1(args.host, args.frames, out_dir)
    elif args.stage == 2:
        run_stage2(
            args.host,
            args.mode,
            args.steps,
            out_dir,
            sensitivity=args.sensitivity,
            invert_pan=args.invert_pan,
            invert_tilt=args.invert_tilt,
        )
    elif args.stage == 3:
        run_stage3_find_and_center(
            args.host,
            mode=args.mode,
            steps=max(args.steps, 35),
            out_dir=out_dir,
            sensitivity=args.sensitivity,
            min_response=args.min_response,
        )
    elif args.stage == 4:
        run_stage4_gaze_to_body_align(
            args.host,
            mode=args.mode,
            steps=max(args.steps, 35),
            out_dir=out_dir,
            sensitivity=args.sensitivity,
            min_response=args.min_response,
            body_turn_sec=args.turn_sec,
        )
    elif args.stage == 5:
        run_stage5_floor_find_and_align(
            args.host,
            mode=args.mode,
            steps=max(args.steps, 65),
            out_dir=out_dir,
            sensitivity=args.sensitivity,
            min_response=args.min_response if args.min_response is not None else 55.0,
            body_turn_sec=args.turn_sec,
        )
    elif args.stage == 6:
        run_stage6_continuous_vor_align(
            args.host,
            mode=args.mode,
            steps=max(args.steps, 140),
            out_dir=out_dir,
            sensitivity=args.sensitivity,
            min_response=args.min_response if args.min_response is not None else 55.0,
        )
    else:
        run_stage7_approach_target(
            args.host,
            mode=args.mode,
            steps=max(args.steps, 140),
            out_dir=out_dir,
            sensitivity=args.sensitivity,
            min_response=args.min_response if args.min_response is not None else 55.0,
            stop_fill=args.stop_fill,
        )


if __name__ == "__main__":
    main()
