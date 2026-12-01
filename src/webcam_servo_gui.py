"""Interaktive Laptop-Webcam- & Hexapod-Servo Live-Demo (CEGIS C99 Echtzeit-Gehirn)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tkinter as tk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.camera_frontend import HexRetinaConfig, HexRetinaFrontend, render_real_pixel_camera_frame
from src.realtime_c99 import RealtimeProveNetEngine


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
    """Interaktive Tk-GUI für Laptop-Webcam -> HexRetina -> CEGIS C99 Visual Servoing."""

    def __init__(
        self,
        camera_index: int = 0,
        mode: str = "motion",
        demo_sim: bool = False,
    ) -> None:
        self.root = tk.Tk()
        self.root.title("ProveNet Exp. 29 — Echtzeit Laptop-Webcam Hexapod-Servo (CEGIS C99)")
        self.root.configure(bg="#0f172a")

        self.frontend = HexRetinaFrontend(HexRetinaConfig(height=12, width=12, mode=mode))
        self.engine = RealtimeProveNetEngine(height=12, width=12, prefer_c99=True)
        self.robot_r = 6
        self.robot_c = 6
        self.robot_ori = 3
        self.step_idx = 0
        self.demo_sim = bool(demo_sim)
        self._cap: cv2.VideoCapture | None = None

        if not self.demo_sim:
            cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
            if cap.isOpened():
                self._cap = cap
            else:
                cap.release()
                self.demo_sim = True

        self._build_ui(mode)
        self._photo_cam: ImageTk.PhotoImage | None = None
        self._photo_ret: ImageTk.PhotoImage | None = None
        self._photo_hex: ImageTk.PhotoImage | None = None
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(20, self._tick)

    def _build_ui(self, init_mode: str) -> None:
        top = tk.Frame(self.root, bg="#0f172a")
        top.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.lbl_cam = tk.Label(top, bg="#1e293b")
        self.lbl_cam.grid(row=0, column=0, rowspan=2, padx=(0, 10))

        self.lbl_ret = tk.Label(top, bg="#1e293b")
        self.lbl_ret.grid(row=0, column=1, pady=(0, 8))

        self.lbl_hex = tk.Label(top, bg="#1e293b")
        self.lbl_hex.grid(row=1, column=1)

        ctrl = tk.Frame(self.root, bg="#1e293b", padx=10, pady=8)
        ctrl.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.mode_var = tk.StringVar(value=init_mode)
        for txt, val in [
            ("Bewegung (Hand)", "motion"),
            ("Hell/Lampe", "bright"),
            ("Rot", "color_red"),
            ("Blau", "color_blue"),
            ("Grün", "color_green"),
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

    def _next_frame_bgr(self) -> np.ndarray:
        if not self.demo_sim and self._cap is not None:
            ret, frame = self._cap.read()
            if ret and frame is not None:
                return cv2.flip(frame, 1)  # Spiegelansicht für natürliche Laptop-Handhabung
        # Simuliertes bewegtes Real-Pixel-Ziel falls Demo-Sim aktiv
        tr = int(round(6.0 + 3.5 * np.sin(self.step_idx * 0.08)))
        tc = int(round(6.0 + 3.5 * np.cos(self.step_idx * 0.06)))
        to = (self.step_idx // 30) % 4
        rgb, _ = render_real_pixel_camera_frame(
            tr, tc, to, 12, 12, 360, 480, regime="clutter_distractors", rng=np.random.default_rng(self.step_idx)
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _tick(self) -> None:
        frame_bgr = self._next_frame_bgr()
        fe = self.frontend.process_frame(frame_bgr, color_order="bgr")
        res = self.engine.step(fe["sensor_words"], self.robot_r, self.robot_c, self.robot_ori)

        if (self.step_idx % 2 == 0) and res["valid"] and res["target_ori"] >= 0:
            self.robot_r = int(np.clip(self.robot_r + int(res["cmd_r"]), 1, 10))
            self.robot_c = int(np.clip(self.robot_c + int(res["cmd_c"]), 1, 10))
            self.robot_ori = int(np.clip(self.robot_ori + int(res["cmd_ori"]), 0, 3))

        cam_ov = draw_webcam_hex_overlay(frame_bgr, self.frontend, fe, res, self.robot_r, self.robot_c, self.robot_ori)
        cam_ov = cv2.resize(cam_ov, (640, 480), interpolation=cv2.INTER_AREA)
        ret_pan = draw_hex_sensor_panel(fe["hex_vals"], fe["active_mask"], res, width=340, height=230)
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
    parser.add_argument("--headless-frames", type=int, default=0, help="Führt N Headless-Frames ohne GUI aus und beendet")
    args = parser.parse_args()

    if args.headless_frames > 0:
        stats = run_headless_smoke(frames=args.headless_frames)
        print(f"Headless OK: {len(stats)} frames, last={stats[-1]}")
        return

    app = WebcamServoApp(camera_index=args.camera, mode=args.mode, demo_sim=args.demo_sim)
    app.run()


if __name__ == "__main__":
    main()
