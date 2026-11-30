"""Visueller CartPole-Simulator: Dual-Frame Pillow-Renderer & interaktive Tkinter-GUI."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.robot_control import (
    DT,
    MAX_FORCE,
    THETA_LIMIT,
    X_LIMIT,
    LQRController,
    MLPController,
    ElmanRNNController,
    ProveNetController,
    format_control_rom,
    step_cartpole_physics,
)


def _get_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for fname in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(fname, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _world_to_px(x_val: float, x_left: int, x_right: int) -> int:
    frac = (x_val + X_LIMIT) / (2.0 * X_LIMIT)
    frac = max(0.0, min(1.0, frac))
    return int(round(x_left + frac * (x_right - x_left)))


def render_duel_frame_pil(
    tel_top: dict[str, Any],
    tel_bot: dict[str, Any],
    title_top: str,
    title_bot: str,
    step_idx: int,
    width: int = 900,
    height: int = 520,
) -> Image.Image:
    """Rendert ein hochaufloesendes Dual-CartPole-Vergleichsbild (ProveNet vs. NN) via Pillow."""
    img = Image.new("RGB", (width, height), (15, 23, 42))  # #0f172a
    draw = ImageDraw.Draw(img)

    font_title = _get_font(16)
    font_sub = _get_font(13)
    font_small = _get_font(11)

    t_sec = step_idx * DT
    wind_val = float(tel_top["wind"][step_idx])
    xref_val = float(tel_top["x_ref"][step_idx])

    # Kopfzeile
    draw.rectangle((0, 0, width, 40), fill=(30, 41, 59))
    draw.text(
        (16, 10),
        f"ProveNet Track B — Zertifizierte Roboter-Steuerung  |  t = {t_sec:.2f} s  |  Soll x_ref = {xref_val:+.2f} m",
        fill=(248, 250, 252),
        font=font_title,
    )
    if abs(wind_val) > 0.5:
        w_col = (244, 63, 94) if abs(wind_val) >= 8.0 else (56, 189, 248)
        arrow = ">>>" if wind_val > 0 else "<<<"
        draw.text(
            (width - 205, 11),
            f"WIND {arrow} {wind_val:+.1f} N",
            fill=w_col,
            font=font_title,
        )
    else:
        draw.text((width - 150, 12), "Wind: ruhig", fill=(148, 163, 184), font=font_sub)

    panels = [
        (48, 260, tel_top, title_top, (56, 189, 248), (245, 158, 11), True),
        (274, 486, tel_bot, title_bot, (168, 85, 247), (52, 211, 153), False),
    ]

    for y0, y1, tel, title, cart_col, pole_col, show_brain in panels:
        draw.rounded_rectangle(
            (14, y0, width - 14, y1), radius=10, fill=(22, 32, 52), outline=(51, 65, 85), width=2
        )
        draw.text((28, y0 + 10), title, fill=(241, 245, 249), font=font_title)

        x_val = float(tel["x"][step_idx])
        th_val = float(tel["theta"][step_idx])
        f_val = float(tel["force"][step_idx])
        surv = int(tel["survival_steps"])
        crashed = step_idx >= surv and surv < len(tel["x"])
        deg = math.degrees(th_val)

        # Status-Badge rechts oben im Panel
        status_txt = "CRASH!" if crashed else f"Winkel {deg:+5.1f}°  |  Kraft {f_val:+5.1f} N"
        status_col = (248, 113, 113) if crashed else (203, 213, 225)
        draw.text((width - 285, y0 + 12), status_txt, fill=status_col, font=font_sub)

        # Schiene
        track_left = 60
        track_right = width - 210 if show_brain else width - 60
        rail_y = y1 - 44
        draw.line((track_left, rail_y, track_right, rail_y), fill=(100, 116, 139), width=4)
        for tick_x in (-2.0, -1.0, 0.0, 1.0, 2.0):
            px_t = _world_to_px(tick_x, track_left, track_right)
            draw.line((px_t, rail_y - 5, px_t, rail_y + 5), fill=(100, 116, 139), width=2)

        # Ziel-Flagge bei x_ref
        ref_px = _world_to_px(xref_val, track_left, track_right)
        draw.line((ref_px, rail_y - 48, ref_px, rail_y + 8), fill=(34, 197, 94), width=3)
        draw.polygon(
            [(ref_px, rail_y - 48), (ref_px + 22, rail_y - 40), (ref_px, rail_y - 32)],
            fill=(34, 197, 94),
        )

        # Wagen & Pendel
        cart_px = _world_to_px(max(-X_LIMIT, min(X_LIMIT, x_val)), track_left, track_right)
        cw, ch = 52, 22
        c_fill = (127, 29, 29) if crashed else cart_col
        draw.rounded_rectangle(
            (cart_px - cw // 2, rail_y - ch // 2, cart_px + cw // 2, rail_y + ch // 2),
            radius=5,
            fill=c_fill,
            outline=(226, 232, 240),
            width=2,
        )

        # Kraftpfeil am Wagen
        if abs(f_val) > 0.4 and not crashed:
            arr_len = int(round((f_val / MAX_FORCE) * 44))
            ay = rail_y
            ax0 = cart_px + (cw // 2 + 2 if arr_len > 0 else -cw // 2 - 2)
            ax1 = ax0 + arr_len
            draw.line((ax0, ay, ax1, ay), fill=(250, 204, 21), width=3)

        # Pendelstab (theta > 0 = nach rechts geneigt)
        pole_len_px = 92
        tip_x = cart_px + pole_len_px * math.sin(th_val)
        tip_y = (rail_y - 4) - pole_len_px * math.cos(th_val)
        draw.line(
            (cart_px, rail_y - 4, int(round(tip_x)), int(round(tip_y))),
            fill=(239, 68, 68) if crashed else pole_col,
            width=7,
        )
        draw.ellipse(
            (int(round(tip_x)) - 7, int(round(tip_y)) - 7, int(round(tip_x)) + 7, int(round(tip_y)) + 7),
            fill=(248, 250, 252),
            outline=pole_col,
            width=2,
        )
        draw.ellipse((cart_px - 4, rail_y - 8, cart_px + 4, rail_y), fill=(15, 23, 42))

        # Wind-Pfeil ueber dem Pendel bei Boee
        if abs(wind_val) > 0.5 and not crashed:
            w_dir = 1 if wind_val > 0 else -1
            wx0 = int(round(tip_x)) - w_dir * 42
            wx1 = int(round(tip_x)) - w_dir * 10
            wy = int(round(tip_y))
            draw.line((wx0, wy, wx1, wy), fill=(56, 189, 248), width=3)
            draw.polygon(
                [(wx1 + w_dir * 8, wy), (wx1, wy - 5), (wx1, wy + 5)],
                fill=(56, 189, 248),
            )

        # Live 4x2 Zell-Zustandskarte fuer ProveNet
        if show_brain and "cell_o" in tel:
            bx0, by0 = width - 190, y0 + 52
            draw.text((bx0, by0 - 18), "ProveNet 8-Zell L0.o:", fill=(148, 163, 184), font=font_small)
            o_row = np.asarray(tel["cell_o"][step_idx], dtype=np.uint16).astype(np.int16)
            for c_i in range(8):
                r_g, c_g = c_i // 4, c_i % 4
                cx = bx0 + c_g * 42
                cy = by0 + r_g * 44
                val_s = int(o_row[c_i])
                intensity = min(255, int(abs(val_s) / 14.0))
                if val_s > 0:
                    cell_rgb = (20, min(220, 60 + intensity), 140)
                elif val_s < 0:
                    cell_rgb = (min(230, 80 + intensity), 50, 90)
                else:
                    cell_rgb = (35, 47, 70)
                outline_c = (250, 204, 21) if c_i == 2 else (71, 85, 105)
                draw.rounded_rectangle((cx, cy, cx + 38, cy + 38), radius=5, fill=cell_rgb, outline=outline_c, width=2 if c_i == 2 else 1)
                draw.text((cx + 4, cy + 12), f"{val_s:d}"[:5], fill=(241, 245, 249), font=font_small)

    # Fusszeile
    draw.text(
        (16, height - 24),
        "Gruen = Soll-Flagge x_ref  |  Gelb am Wagen = Motor-Schub  |  Blau = Windboee  |  Goldrand (Zelle 2) = Motor-Output",
        fill=(148, 163, 184),
        font=font_small,
    )
    return img


class ControlSimGUI:
    """Interaktive Live-Tkinter-GUI: ProveNet vs. NN mit manuellen Windstoessen & Sollwert-Schieber."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ProveNet Track B — Interaktiver CartPole-Regelvergleich (ProveNet vs. NN)")
        self.root.configure(bg="#0f172a")

        self.mode_var = tk.StringVar(value="full")
        self.xref_var = tk.DoubleVar(value=0.0)
        self.mass_var = tk.DoubleVar(value=0.10)
        self.manual_wind = 0.0
        self.wind_frames = 0
        self.paused = False

        self.controllers = self._load_controllers()
        self._build_ui()
        self._reset_sim()
        self._tick_loop()

    def _load_controllers(self) -> dict[str, tuple[Any, Any]]:
        brains_dir = _PROJECT_ROOT / "experiments" / "brains"
        full_p = brains_dir / "exp18_control_cartpole_full.json"
        blind_p = brains_dir / "exp18_control_cartpole_blind.json"

        out: dict[str, tuple[Any, Any]] = {}
        if full_p.exists():
            d = json.loads(full_p.read_text(encoding="utf-8"))
            pg = np.array(d["provenet"]["pruned_genome"], dtype=np.uint16)
            p_ctrl = ProveNetController(
                pg,
                num_layers=int(d["provenet"]["num_layers"]),
                ticks_per_step=int(d["provenet"]["ticks"]),
                stateful=False,
                blind_vel=False,
                name=f"ProveNet {d['provenet']['label']} ({d['provenet']['active_words']}W)",
            )
            mlp_d = d["mlp_baseline"]
            nn_ctrl = MLPController(
                4, tuple(mlp_d["hidden_dims"]), np.array(mlp_d["weights"]), blind_vel=False,
                name=f"Std-MLP ({mlp_d['num_params']}P = {mlp_d['bytes_fp32']} B)",
            )
            out["full"] = (p_ctrl, nn_ctrl)
        else:
            out["full"] = (LQRController("LQR Demo"), MLPController(4, (4,), blind_vel=False, name="Untrained MLP"))

        if blind_p.exists():
            db = json.loads(blind_p.read_text(encoding="utf-8"))
            pg_b = np.array(db["provenet"]["pruned_genome"], dtype=np.uint16)
            pb_ctrl = ProveNetController(
                pg_b,
                num_layers=int(db["provenet"]["num_layers"]),
                ticks_per_step=int(db["provenet"]["ticks"]),
                stateful=True,
                blind_vel=True,
                name=f"ProveNet Stateful ({db['provenet']['active_words']}W)",
            )
            rnn_d = db["rnn_baseline"]
            rnn_ctrl = ElmanRNNController(
                2, int(rnn_d["hidden_dim"]), np.array(rnn_d["weights"]), blind_vel=True,
                name=f"Elman-RNN ({rnn_d['num_params']}P = {rnn_d['bytes_fp32']} B)",
            )
            out["blind"] = (pb_ctrl, rnn_ctrl)
        else:
            out["blind"] = out["full"]
        return out

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, bg="#1e293b", padx=10, pady=8)
        top.pack(fill=tk.X)

        tk.Radiobutton(
            top, text="4-Sensor Voll", variable=self.mode_var, value="full",
            command=self._reset_sim, bg="#1e293b", fg="#f8fafc", selectcolor="#0f172a"
        ).pack(side=tk.LEFT, padx=6)
        tk.Radiobutton(
            top, text="2-Sensor Blind (Stateful)", variable=self.mode_var, value="blind",
            command=self._reset_sim, bg="#1e293b", fg="#f8fafc", selectcolor="#0f172a"
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(top, text="Stoss Links (-12N)", command=lambda: self._apply_gust(-12.0), bg="#0284c7", fg="white").pack(side=tk.LEFT, padx=6)
        tk.Button(top, text="Stoss Rechts (+12N)", command=lambda: self._apply_gust(12.0), bg="#e11d48", fg="white").pack(side=tk.LEFT, padx=6)
        tk.Button(top, text="Reset", command=self._reset_sim, bg="#334155", fg="white").pack(side=tk.LEFT, padx=6)

        tk.Label(top, text="Soll x_ref:", bg="#1e293b", fg="#cbd5e1").pack(side=tk.LEFT, padx=(12, 2))
        ttk.Scale(top, from_=-1.0, to=1.0, variable=self.xref_var, length=120).pack(side=tk.LEFT)
        tk.Label(top, text="Masse (kg):", bg="#1e293b", fg="#cbd5e1").pack(side=tk.LEFT, padx=(12, 2))
        ttk.Scale(top, from_=0.05, to=0.30, variable=self.mass_var, length=100).pack(side=tk.LEFT)

        self.canvas = tk.Canvas(self.root, width=900, height=450, bg="#0f172a", highlightthickness=0)
        self.canvas.pack(padx=8, pady=6)

        self.rom_label = tk.Label(
            self.root, text="", bg="#0f172a", fg="#94a3b8", justify=tk.LEFT, font=("Consolas", 9), anchor="w"
        )
        self.rom_label.pack(fill=tk.X, padx=14, pady=(0, 8))

    def _apply_gust(self, amp: float) -> None:
        self.manual_wind = float(amp)
        self.wind_frames = 18

    def _reset_sim(self) -> None:
        p_c, n_c = self.controllers[self.mode_var.get()]
        p_c.reset()
        n_c.reset()
        init = np.array([[0.0, 0.0, 0.14, 0.0]], dtype=np.float64)
        self.st_top = init.copy()
        self.st_bot = init.copy()
        self.alive_top = True
        self.alive_bot = True
        self.manual_wind = 0.0
        self.wind_frames = 0
        if isinstance(p_c, ProveNetController):
            self.rom_label.config(text=f"Aktives ROM [{p_c.name}]:\n" + format_control_rom(p_c.genome))
        else:
            self.rom_label.config(text=f"Controller: {p_c.name}")

    def _step_one(self, ctrl: Any, state: np.ndarray, alive: bool, wind: float, x_ref: float, mp: float) -> tuple[np.ndarray, float, bool]:
        if not alive:
            return state, 0.0, False
        f = float(ctrl.act(float(state[0, 0]), float(state[0, 1]), float(state[0, 2]), float(state[0, 3]), x_ref))
        nxt = step_cartpole_physics(
            state, np.array([f]), np.array([wind]), mass_pole=mp, half_length=0.50
        )
        ok = bool(abs(nxt[0, 0]) <= X_LIMIT and abs(nxt[0, 2]) <= THETA_LIMIT)
        return nxt, f, ok

    def _draw_track(self, y_mid: int, state: np.ndarray, title: str, f_val: float, alive: bool, cart_col: str, pole_col: str, x_ref: float) -> None:
        self.canvas.create_line(70, y_mid, 830, y_mid, fill="#475569", width=4)
        ref_px = _world_to_px(x_ref, 70, 830)
        self.canvas.create_line(ref_px, y_mid - 42, ref_px, y_mid + 8, fill="#22c55e", width=3)
        cx = _world_to_px(float(state[0, 0]), 70, 830)
        self.canvas.create_rectangle(cx - 26, y_mid - 11, cx + 26, y_mid + 11, fill=cart_col if alive else "#7f1d1d", outline="#e2e8f0")
        th = float(state[0, 2])
        tx = cx + 88 * math.sin(th)
        ty = y_mid - 88 * math.cos(th)
        self.canvas.create_line(cx, y_mid - 4, tx, ty, fill=pole_col if alive else "#ef4444", width=6)
        self.canvas.create_oval(tx - 6, ty - 6, tx + 6, ty + 6, fill="#f8fafc", outline=pole_col)
        self.canvas.create_text(22, y_mid - 88, text=title, anchor="w", fill="#f8fafc", font=("Segoe UI", 12, "bold"))
        self.canvas.create_text(880, y_mid - 88, text=f"Winkel {math.degrees(th):+5.1f}° | Kraft {f_val:+5.1f} N" + ("" if alive else " [CRASH]"), anchor="e", fill="#cbd5e1", font=("Segoe UI", 10))

    def _tick_loop(self) -> None:
        p_c, n_c = self.controllers[self.mode_var.get()]
        wind = self.manual_wind if self.wind_frames > 0 else 0.0
        if self.wind_frames > 0:
            self.wind_frames -= 1
        xref = float(self.xref_var.get())
        mp = float(self.mass_var.get())

        self.st_top, f_t, self.alive_top = self._step_one(p_c, self.st_top, self.alive_top, wind, xref, mp)
        self.st_bot, f_b, self.alive_bot = self._step_one(n_c, self.st_bot, self.alive_bot, wind, xref, mp)

        self.canvas.delete("all")
        self._draw_track(140, self.st_top, p_c.name, f_t, self.alive_top, "#38bdf8", "#f59e0b", xref)
        self._draw_track(360, self.st_bot, n_c.name, f_b, self.alive_bot, "#a855f7", "#34d399", xref)
        if abs(wind) > 0.5:
            self.canvas.create_text(450, 22, text=f"AKTIVER WINDSTOSS: {wind:+.1f} N", fill="#38bdf8", font=("Segoe UI", 12, "bold"))
        self.root.after(20, self._tick_loop)


def main() -> None:
    root = tk.Tk()
    ControlSimGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
