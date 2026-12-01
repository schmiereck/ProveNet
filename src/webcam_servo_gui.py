"""Interaktive Laptop-Webcam- & Hexapod-Servo Live-Demo (CEGIS C99 Echtzeit-Gehirn)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import tkinter as tk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.camera_frontend import HexRetinaConfig, HexRetinaFrontend, render_real_pixel_camera_frame
from src.object_discovery import discover_frame_proposals
from src.raspclaws_client import RaspClaws, RaspClawsServoController
from src.realtime_c99 import RealtimeProveNetEngine
from src.room_map import (
    LocalizationResult,
    RoomMap,
    capture_360_room_scan,
    capture_head_panorama,
    draw_room_map_panel,
    wrap_angle_deg,
)


_ORIENT_LABELS = {0: "Hor_0°", 1: "Diag_60°", 2: "Diag_120°", 3: "Hub/Rund"}


def _cell_pixel(cid_r: float, cid_c: float, hex_h: int, hex_w: int, img_h: int, img_w: int) -> tuple[int, int]:
    u = (float(cid_c) + 0.5 + 0.5 * (int(round(cid_r)) & 1)) / (float(hex_w) + 0.5)
    v = (float(cid_r) + 0.5) / float(hex_h)
    return int(round(u * img_w)), int(round(v * img_h))


def draw_webcam_hex_overlay(
    frame_bgr: np.ndarray,
    frontend: HexRetinaFrontend,
    fe_res: dict[str, Any],
    eng_res: dict[str, Any],
    robot_r: int,
    robot_c: int,
    robot_ori: int,
) -> np.ndarray:
    """Zeichnet Hex-Retina, aktive Sensorzellen, dekodiertes Ziel und virtuellen Hexapod-Kopf auf das Kamerabild."""
    canvas = frame_bgr.copy()
    ih, iw = canvas.shape[:2]
    hh, hw = frontend.h, frontend.w

    # Leichte Odd-r Hex-Zell-Overlay-Markierungen
    active_mask = fe_res["active_mask"]
    overlay = canvas.copy()
    rx_rad = max(4, int(iw / (hw * 2.6)))
    ry_rad = max(4, int(ih / (hh * 2.6)))
    rad = min(rx_rad, ry_rad)

    for rr in range(hh):
        for cc in range(hw):
            px, py = _cell_pixel(rr, cc, hh, hw, ih, iw)
            if active_mask[rr, cc]:
                cv2.circle(overlay, (px, py), rad, (0, 215, 255), thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, (px, py), rad, (0, 140, 255), thickness=1, lineType=cv2.LINE_AA)
            else:
                cv2.circle(canvas, (px, py), 1, (110, 130, 120), thickness=-1)
    canvas = cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0)

    # Virtueller Hexapod-Kopf (Grünes Fadenkreuz)
    gx, gy = _cell_pixel(robot_r, robot_c, hh, hw, ih, iw)
    cv2.rectangle(canvas, (gx - 18, gy - 18), (gx + 18, gy + 18), (34, 197, 94), thickness=2, lineType=cv2.LINE_AA)
    cv2.putText(canvas, f"HEAD({robot_r},{robot_c})", (max(4, gx - 34), max(16, gy - 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (74, 222, 128), 1, cv2.LINE_AA)

    # ProveNet-dekodiertes Zielobjekt (Rotes Fadenkreuz + Orientierungs-Linie)
    valid = bool(eng_res["valid"] and eng_res["target_ori"] >= 0)
    if valid:
        tr, tc, to = int(eng_res["target_r"]), int(eng_res["target_c"]), int(eng_res["target_ori"])
        tx, ty = _cell_pixel(tr, tc, hh, hw, ih, iw)
        cv2.circle(canvas, (tx, ty), 15, (48, 48, 255), thickness=2, lineType=cv2.LINE_AA)
        cv2.line(canvas, (gx, gy), (tx, ty), (255, 220, 60), thickness=2, lineType=cv2.LINE_AA)
        angles_deg = {0: 0.0, 1: -60.0, 2: -120.0}
        if to in angles_deg:
            ang = np.deg2rad(angles_deg[to])
            dx = int(round(np.cos(ang) * 26))
            dy = int(round(np.sin(ang) * 26))
            cv2.line(canvas, (tx - dx, ty - dy), (tx + dx, ty + dy), (0, 255, 255), thickness=3, lineType=cv2.LINE_AA)
        else:
            cv2.circle(canvas, (tx, ty), 22, (0, 255, 255), thickness=2, lineType=cv2.LINE_AA)
        ori_str = _ORIENT_LABELS.get(to, "?")
        status_txt = f"LOCK: ({tr},{tc}) {ori_str} | CMD=({eng_res['cmd_r']:+d},{eng_res['cmd_c']:+d})"
        status_col = (50, 235, 130)
    else:
        status_txt = "NO VALID TARGET -> DEAD-MAN SAFE STOP (0,0,0)"
        status_col = (80, 165, 255)

    # Kompaktes HUD-Banner oben
    cv2.rectangle(canvas, (0, 0), (iw, 30), (18, 24, 34), thickness=-1)
    hud = (
        f"{eng_res['backend'].upper()} {eng_res['infer_us']:.0f}us | "
        f"L0={eng_res['l0_word']:04X} L1={eng_res['l1_word']:04X} | {status_txt}"
    )
    cv2.putText(canvas, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, status_col, 1, cv2.LINE_AA)
    return canvas


def draw_hex_sensor_panel(
    hex_vals: np.ndarray,
    active_mask: np.ndarray,
    eng_res: dict[str, Any],
    width: int = 340,
    height: int = 230,
) -> np.ndarray:
    """Rendert die 12x12 Odd-r Hex-Retina Heatmap + aktive Sensorzellen + 16-Bit Latent-Ausgabe (BGR)."""
    panel = np.full((height, width, 3), 22, dtype=np.uint8)
    hh, hw = hex_vals.shape
    vmax = max(float(np.max(hex_vals)), 1.0)
    rad = max(5, int(min((width - 28) / (hw * 2.2), (height - 52) / (hh * 2.1))))

    for rr in range(hh):
        for cc in range(hw):
            u = (float(cc) + 0.5 + 0.5 * (rr & 1)) / (float(hw) + 0.5)
            v = (float(rr) + 0.5) / float(hh)
            px = int(14 + u * (width - 28))
            py = int(34 + v * (height - 46))
            inten = int(np.clip((float(hex_vals[rr, cc]) / vmax) * 230.0, 15, 245))
            col = (inten // 2, inten, 240 if active_mask[rr, cc] else inten // 3)
            cv2.circle(panel, (px, py), rad, col, thickness=-1, lineType=cv2.LINE_AA)
            if active_mask[rr, cc]:
                cv2.circle(panel, (px, py), rad, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)

    if eng_res["valid"] and eng_res["target_ori"] >= 0:
        tr, tc = int(eng_res["target_r"]), int(eng_res["target_c"])
        u = (float(tc) + 0.5 + 0.5 * (tr & 1)) / (float(hw) + 0.5)
        v = (float(tr) + 0.5) / float(hh)
        tx = int(14 + u * (width - 28))
        ty = int(34 + v * (height - 46))
        cv2.circle(panel, (tx, ty), rad + 3, (0, 255, 140), thickness=2, lineType=cv2.LINE_AA)

    cv2.putText(panel, "12x12 Odd-r Hex-Retina (Input -> L2_mod)", (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)
    return panel


def draw_virtual_hexapod_panel(
    robot_r: int,
    robot_c: int,
    robot_ori: int,
    eng_res: dict[str, Any],
    hex_h: int,
    hex_w: int,
    step_idx: int,
    width: int = 340,
    height: int = 250,
) -> np.ndarray:
    """Rendert einen virtuellen 6-beinigen Hexapod mit schwenkendem Kamera-Kopf in BGR."""
    panel = np.full((height, width, 3), 18, dtype=np.uint8)
    cx = width // 2
    cy = height // 2 + 12

    cmd_r = int(eng_res["cmd_r"])
    cmd_c = int(eng_res["cmd_c"])
    valid = bool(eng_res["valid"] and eng_res["target_ori"] >= 0)
    moving = valid and (cmd_r != 0 or cmd_c != 0)

    # Kopf-Schwenkwinkel relativ zu Grid-Mitte (visuelle Pan/Tilt Darstellung)
    pan_rad = ((float(robot_c) - (hex_w - 1) * 0.5) / max(1.0, hex_w * 0.5)) * 0.85
    tilt_px = int(((float(robot_r) - (hex_h - 1) * 0.5) / max(1.0, hex_h * 0.5)) * 18.0)

    # 6 Beine mit animiertem Tripod-Gang sobald der Hexapod steuert
    swing_phase = np.sin(step_idx * 0.7) * (10.0 if moving else 0.0)
    leg_angles_deg = [-140, -90, -40, 40, 90, 140]
    for li, deg in enumerate(leg_angles_deg):
        tripod_sign = 1.0 if (li % 2 == 0) else -1.0
        a = np.deg2rad(deg)
        kx = int(cx + np.cos(a) * 44)
        ky = int(cy + np.sin(a) * 32)
        fx = int(cx + np.cos(a) * 86 + tripod_sign * swing_phase * 0.6)
        fy = int(cy + np.sin(a) * 66 + tripod_sign * swing_phase * 0.35)
        cv2.line(panel, (cx, cy), (kx, ky), (100, 116, 139), thickness=4, lineType=cv2.LINE_AA)
        cv2.line(panel, (kx, ky), (fx, fy), (148, 163, 184), thickness=3, lineType=cv2.LINE_AA)
        foot_col = (56, 189, 248) if (moving and tripod_sign > 0) else (226, 232, 240)
        cv2.circle(panel, (fx, fy), 4, foot_col, thickness=-1, lineType=cv2.LINE_AA)

    # Chassis-Sechseck
    body_pts = []
    for k in range(6):
        ang = np.deg2rad(k * 60 + 30)
        body_pts.append([int(cx + np.cos(ang) * 34), int(cy + np.sin(ang) * 28)])
    cv2.fillPoly(panel, [np.array(body_pts, dtype=np.int32)], (51, 65, 85))
    cv2.polylines(panel, [np.array(body_pts, dtype=np.int32)], True, (148, 163, 184), thickness=2, lineType=cv2.LINE_AA)

    # Kamera-Kopf-Turret (zeigt Richtung Ziel!)
    head_x = int(cx + np.sin(pan_rad) * 24)
    head_y = int(cy - 18 + tilt_px * 0.5)
    cv2.line(panel, (cx, cy), (head_x, head_y), (14, 165, 233), thickness=4, lineType=cv2.LINE_AA)
    cv2.circle(panel, (head_x, head_y), 14, (2, 132, 199), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(panel, (head_x, head_y), 14, (186, 230, 253), thickness=2, lineType=cv2.LINE_AA)
    # Kamera-Linse + Sichtstrahl
    lens_x = int(head_x + np.sin(pan_rad) * 10)
    lens_y = int(head_y - 10 + tilt_px * 0.35)
    cv2.circle(panel, (lens_x, lens_y), 5, (34, 211, 238), thickness=-1, lineType=cv2.LINE_AA)
    if valid:
        beam_col = (34, 197, 94) if (cmd_r == 0 and cmd_c == 0) else (56, 189, 248)
        ray_x = int(lens_x + np.sin(pan_rad) * 48)
        ray_y = int(lens_y - 44 + tilt_px)
        cv2.line(panel, (lens_x, lens_y), (ray_x, ray_y), beam_col, thickness=2, lineType=cv2.LINE_AA)

    # Titel & Telemetrie
    state_lbl = "LOCKED ON TARGET" if (valid and cmd_r == 0 and cmd_c == 0) else ("TRACKING" if valid else "DEAD-MAN STOP")
    lbl_col = (74, 222, 128) if "LOCKED" in state_lbl else ((56, 189, 248) if valid else (80, 165, 255))
    cv2.putText(panel, "Virtueller Hexapod (CEGIS 6B Servo)", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"{state_lbl} | Head=({robot_r},{robot_c}) Ori={robot_ori} Cmd=({cmd_r:+d},{cmd_c:+d})",
        (10, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        lbl_col,
        1,
        cv2.LINE_AA,
    )
    return panel


class WebcamServoApp:
    """Interaktive Tk-GUI für Laptop-Webcam oder RaspClaws (TCP/ZMQ) -> HexRetina -> CEGIS C99 Visual Servoing."""

    def __init__(
        self,
        camera_index: int = 0,
        mode: str = "motion",
        demo_sim: bool = False,
        raspclaws_host: str | None = None,
        tcp_port: int = 10223,
        zmq_port: int = 5555,
    ) -> None:
        self.root = tk.Tk()
        self.root.title("ProveNet Exp. 29 — Echtzeit Webcam & RaspClaws Hexapod-Servo (CEGIS C99)")
        self.root.configure(bg="#0f172a")

        self.frontend = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode=mode))
        self.engine = RealtimeProveNetEngine(height=12, width=12, prefer_c99=True)
        self.robot_r = 6
        self.robot_c = 6
        self.robot_ori = 3
        self.step_idx = 0
        self.demo_sim = bool(demo_sim)
        self._cap: cv2.VideoCapture | None = None

        self._rc_robot: RaspClaws | None = None
        self._rc_ctrl: RaspClawsServoController | None = None
        self._rc_tcp_port = int(tcp_port)
        self._rc_zmq_port = int(zmq_port)
        self._last_rc_frame: np.ndarray | None = None
        self._last_rc_cmd_t = 0.0
        self.room_map = RoomMap()
        self._last_map_path: list[tuple[int, int]] = []
        self._last_loc: LocalizationResult | None = None
        self._map_file = ROOT / "experiments" / "brains" / "room_map.json"
        self._last_rc_target_fill = 0.25
        self._scan_abort = False

        if not self.demo_sim and not raspclaws_host:
            cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
            if cap.isOpened():
                self._cap = cap
            else:
                cap.release()
                self.demo_sim = True

        self._build_ui(mode, raspclaws_host or "192.168.2.126")
        if raspclaws_host:
            self._connect_raspclaws()

        self._photo_cam: ImageTk.PhotoImage | None = None
        self._photo_ret: ImageTk.PhotoImage | None = None
        self._photo_hex: ImageTk.PhotoImage | None = None
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(20, self._tick)

    def _build_ui(self, init_mode: str, init_host: str) -> None:
        top = tk.Frame(self.root, bg="#0f172a")
        top.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.lbl_cam = tk.Label(top, bg="#1e293b")
        self.lbl_cam.grid(row=0, column=0, rowspan=2, padx=(0, 10))

        self.lbl_ret = tk.Label(top, bg="#1e293b")
        self.lbl_ret.grid(row=0, column=1, pady=(0, 8))

        self.lbl_hex = tk.Label(top, bg="#1e293b")
        self.lbl_hex.grid(row=1, column=1)

        ctrl = tk.Frame(self.root, bg="#1e293b", padx=10, pady=8)
        ctrl.pack(fill=tk.X, padx=10, pady=(0, 6))

        self.mode_var = tk.StringVar(value=init_mode)
        for txt, val in [
            ("Bewegung (Hand)", "motion"),
            ("Hell/Lampe", "bright"),
            ("Rot", "color_red"),
            ("Blau", "color_blue"),
            ("Grün", "color_green"),
            ("Auto (Alle)", "auto_salient"),
        ]:
            tk.Radiobutton(
                ctrl,
                text=txt,
                variable=self.mode_var,
                value=val,
                command=self._on_mode_change,
                bg="#1e293b",
                fg="#e2e8f0",
                selectcolor="#0f766e",
                activebackground="#1e293b",
            ).pack(side=tk.LEFT, padx=4)

        self.sim_var = tk.BooleanVar(value=self.demo_sim)
        tk.Checkbutton(
            ctrl,
            text="Sim-Ziel",
            variable=self.sim_var,
            command=self._on_sim_toggle,
            bg="#1e293b",
            fg="#38bdf8",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(side=tk.LEFT, padx=8)

        tk.Label(ctrl, text="Schwelle:", bg="#1e293b", fg="#cbd5e1").pack(side=tk.LEFT, padx=(8, 2))
        self.sens_var = tk.DoubleVar(value=0.55)
        tk.Scale(
            ctrl,
            from_=0.15,
            to=0.95,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.sens_var,
            command=self._on_sens_change,
            bg="#1e293b",
            fg="#e2e8f0",
            highlightthickness=0,
            length=120,
        ).pack(side=tk.LEFT)

        tk.Button(
            ctrl,
            text="Kopf Reset",
            command=self._reset_head,
            bg="#0284c7",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=10,
        ).pack(side=tk.RIGHT, padx=4)

        # Zweite Steuerleiste: Direkter Adeept RaspClaws Client (TCP 10223 + ZMQ 5555)
        rc_bar = tk.Frame(self.root, bg="#162032", padx=10, pady=7)
        rc_bar.pack(fill=tk.X, padx=10, pady=(0, 10))

        tk.Label(rc_bar, text="RaspClaws IP:", bg="#162032", fg="#94a3b8").pack(side=tk.LEFT, padx=(0, 4))
        self.rc_host_var = tk.StringVar(value=init_host)
        tk.Entry(rc_bar, textvariable=self.rc_host_var, width=15, bg="#0f172a", fg="#f8fafc", insertbackground="#f8fafc").pack(side=tk.LEFT, padx=4)

        self.btn_rc_conn = tk.Button(
            rc_bar, text="Verbinden", command=self._toggle_raspclaws,
            bg="#0f766e", fg="#ffffff", relief=tk.FLAT, padx=8,
        )
        self.btn_rc_conn.pack(side=tk.LEFT, padx=4)

        tk.Button(
            rc_bar, text="Beinservos AUS (Weich)", command=self._rc_legs_off,
            bg="#0284c7", fg="#ffffff", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            rc_bar, text="Wakeup (Beine)", command=lambda: self._rc_call("wakeup"),
            bg="#334155", fg="#e2e8f0", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            rc_bar, text="Cam Resume", command=lambda: self._rc_call("camera_resume"),
            bg="#334155", fg="#e2e8f0", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            rc_bar, text="Look Home", command=self._rc_look_home,
            bg="#334155", fg="#e2e8f0", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)

        self.armed_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            rc_bar,
            text="Servos ARMED (Live)",
            variable=self.armed_var,
            bg="#162032",
            fg="#fbbf24",
            selectcolor="#0f172a",
            activebackground="#162032",
        ).pack(side=tk.LEFT, padx=6)

        self.search_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            rc_bar,
            text="Auto-Suche (Kopf)",
            variable=self.search_var,
            bg="#162032",
            fg="#7dd3fc",
            selectcolor="#0f172a",
            activebackground="#162032",
        ).pack(side=tk.LEFT, padx=4)

        self.body_turn_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            rc_bar,
            text="Körper drehen",
            variable=self.body_turn_var,
            bg="#162032",
            fg="#fca5a5",
            selectcolor="#0f172a",
            activebackground="#162032",
        ).pack(side=tk.LEFT, padx=4)

        self.align_body_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            rc_bar,
            text="Körper ausrichten",
            variable=self.align_body_var,
            bg="#162032",
            fg="#86efac",
            selectcolor="#0f172a",
            activebackground="#162032",
        ).pack(side=tk.LEFT, padx=4)

        self.approach_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            rc_bar,
            text="Zum Ziel laufen",
            variable=self.approach_var,
            bg="#162032",
            fg="#fde047",
            selectcolor="#0f172a",
            activebackground="#162032",
        ).pack(side=tk.LEFT, padx=4)

        tk.Label(rc_bar, text="Stopp-%:", bg="#162032", fg="#94a3b8").pack(side=tk.LEFT, padx=(4, 2))
        self.stop_fill_var = tk.IntVar(value=50)
        tk.Scale(
            rc_bar,
            from_=20,
            to=75,
            resolution=5,
            orient=tk.HORIZONTAL,
            variable=self.stop_fill_var,
            bg="#162032",
            fg="#e2e8f0",
            highlightthickness=0,
            length=80,
        ).pack(side=tk.LEFT, padx=(0, 4))

        tk.Label(rc_bar, text="Dreh-s:", bg="#162032", fg="#94a3b8").pack(side=tk.LEFT, padx=(6, 2))
        self.turn_sec_var = tk.DoubleVar(value=1.8)
        tk.Scale(
            rc_bar,
            from_=0.8,
            to=4.0,
            resolution=0.2,
            orient=tk.HORIZONTAL,
            variable=self.turn_sec_var,
            bg="#162032",
            fg="#e2e8f0",
            highlightthickness=0,
            length=85,
        ).pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(
            rc_bar, text="NOT-AUS (Weich)", command=self._rc_emergency_stop,
            bg="#dc2626", fg="#ffffff", relief=tk.FLAT, padx=9,
        ).pack(side=tk.RIGHT, padx=4)

        self.rc_status_var = tk.StringVar(value="Quelle: Laptop-Webcam | Dry-Run")
        tk.Label(rc_bar, textvariable=self.rc_status_var, bg="#162032", fg="#38bdf8").pack(side=tk.RIGHT, padx=8)

        # Dritte Steuerleiste: Raumkarte (Ziele 3 & 4 — Latent-Objektgedächtnis, Persistenz, Relokalisation, Pfad)
        map_bar = tk.Frame(self.root, bg="#1e293b", padx=10, pady=6)
        map_bar.pack(fill=tk.X, padx=10, pady=(0, 10))

        tk.Button(
            map_bar, text="Objekt merken", command=self._map_observe_object,
            bg="#0f766e", fg="#ffffff", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            map_bar, text="Auto-Erkennen", command=self._map_discover_frame,
            bg="#0d9488", fg="#ffffff", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            map_bar, text="Raum scannen", command=self._map_scan_room,
            bg="#0284c7", fg="#ffffff", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            map_bar, text="Position finden", command=self._map_localize,
            bg="#7c3aed", fg="#ffffff", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            map_bar, text="Pfad (ProveNet)", command=self._map_plan_path,
            bg="#15803d", fg="#ffffff", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            map_bar, text="Karte speichern", command=self._map_save,
            bg="#334155", fg="#e2e8f0", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            map_bar, text="Karte laden", command=self._map_load,
            bg="#334155", fg="#e2e8f0", relief=tk.FLAT, padx=7,
        ).pack(side=tk.LEFT, padx=3)

        self.show_map_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            map_bar,
            text="Raumkarte",
            variable=self.show_map_var,
            bg="#1e293b",
            fg="#38bdf8",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(side=tk.LEFT, padx=6)

        self.map_status_var = tk.StringVar(value="Karte: 0 Objekte | 0 Orte")
        tk.Label(map_bar, textvariable=self.map_status_var, bg="#1e293b", fg="#cbd5e1").pack(side=tk.RIGHT, padx=6)

    def _toggle_raspclaws(self) -> None:
        if self._rc_robot is not None:
            self._disconnect_raspclaws()
        else:
            self._connect_raspclaws()

    def _connect_raspclaws(self) -> None:
        host = self.rc_host_var.get().strip()
        if not host:
            return
        try:
            robot = RaspClaws(
                host=host,
                tcp_port=self._rc_tcp_port,
                zmq_port=self._rc_zmq_port,
                timeout_sec=3.0,
                min_cmd_interval_sec=0.10,
                standby_on_close=True,
                auto_connect=True,
            )
            robot.camera_resume(wait_timeout=1.5)
            # Physischen Kopf beim Verbinden einmal sauber auf pan=0 / tilt=0 zentrieren, dann Beine weich legen.
            robot.look_home()
            time.sleep(0.35)
            st_sb = robot.standby(wait_timeout=1.2, retries=3)
            self._rc_robot = robot
            self._rc_ctrl = RaspClawsServoController(
                robot=robot,
                detector_mode=self.mode_var.get(),
                sensitivity=float(self.sens_var.get()),
                dry_run=True,
                cmd_interval_sec=0.18,
                deadband_r=1,
                deadband_c=1,
                enable_search=bool(self.search_var.get()),
                allow_body_turn=bool(self.body_turn_var.get()),
                prefer_c99=True,
            )
            self.armed_var.set(False)  # Immer im sicheren Dry-Run starten; Beine bleiben weich
            self.btn_rc_conn.configure(text="Trennen", bg="#b45309")
            self.rc_status_var.set(f"Verbunden: {host} (Dry-Run | {st_sb or 'servoStandby'})")
        except Exception as exc:
            self.rc_status_var.set(f"Verbindung fehlgeschlagen: {type(exc).__name__}")

    def _disconnect_raspclaws(self) -> None:
        self.armed_var.set(False)
        if self._rc_ctrl is not None:
            self._rc_ctrl.abort_approach(standby=False)
            self._rc_ctrl.abort_alignment(standby=False)
            self._rc_ctrl.close()
            self._rc_ctrl = None
        if self._rc_robot is not None:
            self._rc_robot.close()
            self._rc_robot = None
        self._last_rc_frame = None
        self.btn_rc_conn.configure(text="Verbinden", bg="#0f766e")
        self.rc_status_var.set("Getrennt (Webcam/Sim)")

    def _rc_call(self, method_name: str) -> None:
        if self._rc_robot is None or not self._rc_robot.is_connected():
            self.rc_status_var.set("Nicht mit RaspClaws verbunden")
            return
        try:
            res = getattr(self._rc_robot, method_name)()
            st = res if isinstance(res, str) and res else self._rc_robot.last_status()
            self.rc_status_var.set(f"RaspClaws: {method_name} -> {st or 'OK'}")
        except Exception as exc:
            self.rc_status_var.set(f"Fehler ({method_name}): {type(exc).__name__}")

    def _rc_look_home(self) -> None:
        if self._rc_robot is None or not self._rc_robot.is_connected():
            self.rc_status_var.set("Nicht mit RaspClaws verbunden")
            return
        try:
            was_awake = bool(self._rc_robot._awake)
            self._rc_robot.look_home()
            if not was_awake:
                time.sleep(0.35)
                st = self._rc_robot.standby(wait_timeout=1.2, retries=3)
                self.rc_status_var.set(f"Kopf Home -> Beine {st or 'servoStandby'}")
            else:
                self.rc_status_var.set("Kopf Home (pan=0, tilt=0)")
        except Exception as exc:
            self.rc_status_var.set(f"Fehler (look_home): {type(exc).__name__}")

    def _map_observe_object(self) -> None:
        frame_bgr, _ = self._next_frame_bgr()
        pan_s = int(self._rc_robot.head_pan_steps) if (self._rc_robot is not None and self._rc_robot.is_connected()) else 0
        node, is_new, sim = self.room_map.observe_frame_object(
            frame_bgr,
            pan_steps=pan_s,
            target_fill=self._last_rc_target_fill,
        )
        tag = "NEU" if is_new else f"UPDATE sim={sim:.2f}"
        self.map_status_var.set(
            f"{node.landmark_id}/{node.class_id} ({node.shape_hint}, {tag}) | Obj={len(self.room_map.landmarks)} Kls={len(self.room_map.class_memory.classes)}"
        )

    def _map_discover_frame(self) -> None:
        frame_bgr, _ = self._next_frame_bgr()
        pan_s = int(self._rc_robot.head_pan_steps) if (self._rc_robot is not None and self._rc_robot.is_connected()) else 0
        found = self.room_map.discover_and_map_frame(frame_bgr, pan_steps=pan_s)
        self.map_status_var.set(
            f"Auto-Erkannt: {len(found)} | Obj={len(self.room_map.landmarks)} Kls={len(self.room_map.class_memory.classes)} Orte={len(self.room_map.places)}"
        )

    def _on_scan_progress(self, msg: str) -> None:
        self.map_status_var.set(msg)
        self.root.update()

    def _gather_scan_angles(self) -> tuple[dict[int, np.ndarray], bool]:
        """Liefert 360°-Körper+Kopf-Winkel (wenn ARMED+Körper drehen aktiv), sonst sicheren reinen Kopfscan."""
        if self._rc_robot is not None and self._rc_robot.is_connected():
            if self.armed_var.get() and self.body_turn_var.get():
                self._scan_abort = False
                angles = capture_360_room_scan(
                    self._rc_robot,
                    n_sectors=4,
                    turn_sec=max(8.0, float(self.turn_sec_var.get()) * 4.5),
                    use_visual_yaw=True,
                    max_sector_turn_sec=22.0,
                    standby_after=True,
                    progress_cb=self._on_scan_progress,
                    stop_check=lambda: self._scan_abort,
                )
                return angles, True
            pan_frames = capture_head_panorama(self._rc_robot, pan_steps_seq=(-6, -3, 0, 3, 6), step_delay_sec=0.14)
            angles = {
                int(round(wrap_angle_deg(int(ps) * self.room_map.pan_deg_per_step))): fr
                for ps, fr in pan_frames.items()
            }
            return angles, False
        fr, _ = self._next_frame_bgr()
        return {0: fr}, False

    def _map_scan_room(self) -> None:
        angle_frames, full_360 = self._gather_scan_angles()
        if not angle_frames:
            self.map_status_var.set("Raumscan fehlgeschlagen (kein Kamerabild)")
            return
        for deg, fr in angle_frames.items():
            self.room_map.discover_and_map_frame(fr, pan_steps=0, heading_offset_deg=float(deg))
        place = self.room_map.record_place(angle_frames=angle_frames)
        self.room_map.consolidate_classes()
        mode_tag = "360° Körper+Kopf" if full_360 else "Kopf-Panorama"
        self.map_status_var.set(
            f"{mode_tag} {place.place_id} ({len(place.pan_views)} Blicke) | Obj={len(self.room_map.landmarks)} Kls={len(self.room_map.class_memory.classes)} Orte={len(self.room_map.places)}"
        )

    def _map_localize(self) -> None:
        angle_frames, _ = self._gather_scan_angles()
        obs: list[dict[str, Any]] = []
        for deg, fr in angle_frames.items():
            _lbls, props = discover_frame_proposals(fr, min_cells=2)
            img_w = max(1.0, float(fr.shape[1]))
            for prop in props:
                dx_norm = (prop.centroid_xy[0] - 0.5 * img_w) / (0.5 * img_w)
                obs.append(
                    {
                        "frame_bgr": fr,
                        "focus_xy": prop.centroid_xy,
                        "rel_bearing_deg": float(deg) + float(dx_norm * 26.0),
                        "target_fill": prop.fill_ratio,
                    }
                )
        loc = self.room_map.localize(angle_frames=angle_frames, observed_objects=obs or None, update_robot_pose=True)
        self._last_loc = loc
        if loc.confidence >= 0.55 and self._rc_ctrl is not None:
            self._rc_ctrl.set_pose(loc.pos_xy[0], loc.pos_xy[1], loc.heading_deg)
        self.map_status_var.set(
            f"Pos [{loc.method}] ({loc.pos_xy[0]:+.2f},{loc.pos_xy[1]:+.2f}) h={loc.heading_deg:+.0f}deg conf={loc.confidence:.2f}"
        )

    def _map_plan_path(self) -> None:
        if not self.room_map.landmarks:
            self.map_status_var.set("Erst ein Objekt merken, um dorthin zu planen")
            return
        lm_id = list(self.room_map.landmarks.keys())[-1]
        plan = self.room_map.plan_path_provenet(target_landmark_id=lm_id)
        self._last_map_path = list(plan["path_rc"])
        if plan["reachable"]:
            hd = plan["target_heading_deg"]
            hd_txt = f" | Kurs={hd:+.0f}deg" if hd is not None else ""
            self.map_status_var.set(f"Pfad -> {lm_id}: {len(self._last_map_path)} Zellen{hd_txt}")
        else:
            self.map_status_var.set(f"Pfad -> {lm_id}: blockiert (nicht erreichbar)")

    def _map_save(self) -> None:
        p = self.room_map.save(self._map_file)
        self.map_status_var.set(f"Gespeichert -> {p.name} ({len(self.room_map.landmarks)} Obj, {len(self.room_map.places)} Orte)")

    def _map_load(self) -> None:
        if not self._map_file.exists():
            self.map_status_var.set("Noch keine gespeicherte Karte vorhanden")
            return
        self.room_map = RoomMap.load(self._map_file)
        self._last_map_path = []
        self._last_loc = None
        if self._rc_ctrl is not None:
            self._rc_ctrl.set_pose(*self.room_map.robot_pose)
        self.map_status_var.set(f"Geladen: {len(self.room_map.landmarks)} Obj, {len(self.room_map.places)} Orte")

    def _rc_legs_off(self) -> None:
        self._scan_abort = True
        self.body_turn_var.set(False)
        self.align_body_var.set(False)
        self.approach_var.set(False)
        if self._rc_ctrl is not None:
            self._rc_ctrl.abort_approach(standby=False)
            self._rc_ctrl.abort_alignment(standby=False)
        if self._rc_robot is not None and self._rc_robot.is_connected():
            try:
                st = self._rc_robot.standby(wait_timeout=1.2, retries=3)
                self.rc_status_var.set(f"Beinservos AUS -> {st or 'servoStandby'}")
            except Exception as exc:
                self.rc_status_var.set(f"Beinservos-AUS Fehler: {type(exc).__name__}")
        else:
            self.rc_status_var.set("Nicht mit RaspClaws verbunden")

    def _rc_emergency_stop(self) -> None:
        self._scan_abort = True
        self.armed_var.set(False)
        self.search_var.set(False)
        self.body_turn_var.set(False)
        self.align_body_var.set(False)
        self.approach_var.set(False)
        if self._rc_ctrl is not None:
            self._rc_ctrl.abort_approach(standby=False)
            self._rc_ctrl.abort_alignment(standby=False)
        if self._rc_robot is not None and self._rc_robot.is_connected():
            try:
                # Reines servo_standby ohne vorgelagertes DS/TS-Coalescing; Move.standby() stoppt & loest alle Servos sofort
                st = self._rc_robot.standby(wait_timeout=1.2, retries=3)
                self.rc_status_var.set(f"NOT-AUS -> {st or 'servoStandby'}")
            except Exception as exc:
                self.rc_status_var.set(f"NOT-AUS Fehler: {type(exc).__name__}")

    def _on_mode_change(self) -> None:
        self.frontend.cfg.mode = self.mode_var.get()
        self.frontend.reset_motion_state()

    def _on_sim_toggle(self) -> None:
        self.demo_sim = bool(self.sim_var.get())
        if self.demo_sim:
            self.frontend.cfg.mode = "color_red"
            self.mode_var.set("color_red")

    def _on_sens_change(self, _val: str) -> None:
        self.frontend.cfg.sensitivity = float(self.sens_var.get())

    def _reset_head(self) -> None:
        self.robot_r, self.robot_c, self.robot_ori = 6, 6, 3

    def _next_frame_bgr(self) -> tuple[np.ndarray, bool]:
        if self._rc_robot is not None and self._rc_robot.is_connected():
            fr = self._rc_robot.capture_bgr(timeout_ms=100)
            if fr is not None:
                self._last_rc_frame = fr
            if self._last_rc_frame is not None:
                return self._last_rc_frame, True
        if not self.demo_sim and self._cap is not None:
            ret, frame = self._cap.read()
            if ret and frame is not None:
                return cv2.flip(frame, 1), False  # Spiegelansicht für natürliche Laptop-Handhabung
        # Simuliertes bewegtes Real-Pixel-Ziel falls Demo-Sim aktiv oder Stream noch wartet
        tr = int(round(6.0 + 3.5 * np.sin(self.step_idx * 0.08)))
        tc = int(round(6.0 + 3.5 * np.cos(self.step_idx * 0.06)))
        to = (self.step_idx // 30) % 4
        rgb, _ = render_real_pixel_camera_frame(
            tr, tc, to, 12, 12, 360, 480, regime="clutter_distractors", rng=np.random.default_rng(self.step_idx)
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), False

    def _tick(self) -> None:
        frame_bgr, from_raspclaws = self._next_frame_bgr()

        if from_raspclaws and self._rc_ctrl is not None:
            # Eye-in-Hand über gemeinsamen RaspClawsServoController (inkl. Deadband + Auto-Suche)
            self.robot_r, self.robot_c, self.robot_ori = 6, 6, 3
            mode_now = self.mode_var.get()
            self._rc_ctrl.frontend.cfg.mode = mode_now
            self._rc_ctrl.frontend.cfg.min_response = (
                28.0 if mode_now == "auto_salient" else (55.0 if mode_now == "color_red" else 18.0)
            )
            self._rc_ctrl.frontend.cfg.sensitivity = float(self.sens_var.get())
            self._rc_ctrl.dry_run = not bool(self.armed_var.get())
            self._rc_ctrl.enable_search = bool(self.search_var.get())
            self._rc_ctrl.allow_body_turn = bool(self.body_turn_var.get())
            self._rc_ctrl.align_body_to_head = bool(self.align_body_var.get())
            self._rc_ctrl.enable_approach = bool(self.approach_var.get())
            self._rc_ctrl.approach_stop_fill = float(self.stop_fill_var.get()) / 100.0
            self._rc_ctrl.body_turn_sec = float(self.turn_sec_var.get())
            self._rc_ctrl.max_align_turn_sec = max(2.5, float(self.turn_sec_var.get()) * 2.5)
            st = self._rc_ctrl.step_from_frame(frame_bgr)
            self._last_rc_target_fill = float(st["target_fill"])
            if not self._rc_ctrl.dry_run:
                self.room_map.set_pose(*st["pose"])
            fe = st["frontend"]
            res = st["engine"]
            planned = st["planned_cmds"]
            tag = "LIVE" if not self._rc_ctrl.dry_run else "DRY-RUN"
            pan_s = int(st["head_pan_steps"])
            fill_pct = int(round(float(st["target_fill"]) * 100.0))
            gait_map = {"forward": "FWD", "left_arc": "ARC-L", "right_arc": "ARC-R"}
            gait_tag = f" {gait_map[st['approach_gait']]}" if st.get("approach_gait") in gait_map else ""
            legs_tag = "WACH" if st.get("legs_awake") else "WEICH"
            cd = st["align_countdown_sec"]
            extra = f" | Aktiv in {cd:.1f}s" if cd is not None else ""
            self.rc_status_var.set(
                f"RaspClaws [{tag} | {st['state']}{gait_tag} | {legs_tag} pan={pan_s:+d} fill={fill_pct}%{extra}]: {','.join(planned) if planned else 'HOLD/SAFE'}"
            )
        else:
            fe = self.frontend.process_frame(frame_bgr, color_order="bgr")
            res = self.engine.step(fe["sensor_words"], self.robot_r, self.robot_c, self.robot_ori)
            if (self.step_idx % 2 == 0) and res["valid"] and res["target_ori"] >= 0:
                self.robot_r = int(np.clip(self.robot_r + int(res["cmd_r"]), 1, 10))
                self.robot_c = int(np.clip(self.robot_c + int(res["cmd_c"]), 1, 10))
                self.robot_ori = int(np.clip(self.robot_ori + int(res["cmd_ori"]), 0, 3))

        cam_ov = draw_webcam_hex_overlay(frame_bgr, self.frontend, fe, res, self.robot_r, self.robot_c, self.robot_ori)
        cam_ov = cv2.resize(cam_ov, (640, 480), interpolation=cv2.INTER_AREA)
        ret_pan = draw_hex_sensor_panel(fe["hex_vals"], fe["active_mask"], res, width=340, height=230)
        if self.show_map_var.get():
            hex_pan = draw_room_map_panel(
                self.room_map, planned_path=self._last_map_path, last_loc=self._last_loc, width=340, height=250
            )
        else:
            hex_pan = draw_virtual_hexapod_panel(
                self.robot_r, self.robot_c, self.robot_ori, res, 12, 12, self.step_idx, width=340, height=250
            )

        self._photo_cam = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(cam_ov, cv2.COLOR_BGR2RGB)))
        self._photo_ret = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(ret_pan, cv2.COLOR_BGR2RGB)))
        self._photo_hex = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(hex_pan, cv2.COLOR_BGR2RGB)))
        self.lbl_cam.configure(image=self._photo_cam)
        self.lbl_ret.configure(image=self._photo_ret)
        self.lbl_hex.configure(image=self._photo_hex)

        self.step_idx += 1
        self.root.after(30, self._tick)

    def _on_close(self) -> None:
        self._disconnect_raspclaws()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.engine.close()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def run_headless_smoke(frames: int = 5) -> list[dict[str, Any]]:
    """Headless Smoke-Test der vollständigen Webcam-Overlay + Hexapod-Panel Pipeline."""
    fe_obj = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode="color_red"))
    out_stats: list[dict[str, Any]] = []
    with RealtimeProveNetEngine(12, 12, prefer_c99=True) as eng:
        rr, rc, ro = 2, 2, 0
        for t in range(frames):
            rgb, _ = render_real_pixel_camera_frame(7, 8, 1, 12, 12, 240, 320, regime="clean_rgb", rng=np.random.default_rng(t))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            fe = fe_obj.process_frame(bgr, color_order="bgr")
            res = eng.step(fe["sensor_words"], rr, rc, ro)
            ov = draw_webcam_hex_overlay(bgr, fe_obj, fe, res, rr, rc, ro)
            rp = draw_hex_sensor_panel(fe["hex_vals"], fe["active_mask"], res)
            hp = draw_virtual_hexapod_panel(rr, rc, ro, res, 12, 12, t)
            if res["valid"] and res["target_ori"] >= 0:
                rr = int(np.clip(rr + int(res["cmd_r"]), 1, 10))
                rc = int(np.clip(rc + int(res["cmd_c"]), 1, 10))
                ro = int(np.clip(ro + int(res["cmd_ori"]), 0, 3))
            out_stats.append(
                {
                    "frame": t,
                    "overlay_shape": ov.shape,
                    "retina_shape": rp.shape,
                    "hexapod_shape": hp.shape,
                    "valid": res["valid"],
                    "target": (res["target_r"], res["target_c"], res["target_ori"]),
                }
            )
    return out_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="ProveNet Laptop-Webcam Hexapod Servo Live-Demo")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV Kamera-Index (Standard: 0)")
    parser.add_argument(
        "--mode",
        type=str,
        default="motion",
        choices=["motion", "bright", "color_red", "color_blue", "color_green"],
        help="Detektions-Modus des Hex-Retina Frontends",
    )
    parser.add_argument("--demo-sim", action="store_true", help="Nutze simuliertes bewegtes Objekt statt Webcam")
    parser.add_argument("--raspclaws", type=str, default=None, help="Direkte IP des RaspClaws GUIServer (z. B. 192.168.2.126)")
    parser.add_argument("--tcp-port", type=int, default=10223, help="RaspClaws TCP Steuer-Port (Standard: 10223)")
    parser.add_argument("--zmq-port", type=int, default=5555, help="RaspClaws ZMQ JPEG-Port (Standard: 5555)")
    parser.add_argument("--headless-frames", type=int, default=0, help="Führt N Headless-Frames ohne GUI aus und beendet")
    args = parser.parse_args()

    if args.headless_frames > 0:
        stats = run_headless_smoke(frames=args.headless_frames)
        print(f"Headless OK: {len(stats)} frames, last={stats[-1]}")
        return

    app = WebcamServoApp(
        camera_index=args.camera,
        mode=args.mode,
        demo_sim=args.demo_sim,
        raspclaws_host=args.raspclaws,
        tcp_port=args.tcp_port,
        zmq_port=args.zmq_port,
    )
    app.run()


if __name__ == "__main__":
    main()
