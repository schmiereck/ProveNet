"""Visueller Track-A Vision-Simulator: Pillow-Wellen-Duell-Renderer & Tkinter-Live-GUI."""

from __future__ import annotations

import json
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

from src.topology import HexGrid2D
from src.vision_tasks import (
    DIGIT_CLASSES,
    DIGITS_TOPO,
    build_topo_wave_cert_genome,
    decode_digits_nibbles,
    evaluate_vision_genome,
    hex_bfs_reachable,
    rollout_topo_wave_trace,
    sample_digits_batch,
    sample_topo_reach_batch,
)


def _get_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for fname in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(fname, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_vision_duel_frame_pil(
    grid_codes: np.ndarray,
    l0_o_step: np.ndarray,
    step_idx: int,
    total_ticks: int,
    true_label: int,
    provenet_pred: int,
    cnn_pred: int,
    cnn_conf: float = 0.0,
    cnn_rf_radius: int = 4,
    title_left: str = "ProveNet L1_hom_cert (21 B | PROVED)",
    title_right: str = "Deep-CNN 4-Layer (15.9 KB fp32 | RF=4)",
    width: int = 920,
    height: int = 480,
) -> Image.Image:
    """Rendert das Side-by-Side Duell ProveNet Hex-Welle vs. CNN-Rezeptivfeld via Pillow."""
    img = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    font_title = _get_font(15)
    font_sub = _get_font(12)
    font_small = _get_font(11)

    h_g, w_g = grid_codes.shape
    gt_txt = "VERBUNDEN (1)" if true_label == 1 else "GETRENNT (0)"

    draw.rectangle((0, 0, width, 40), fill=(30, 41, 59))
    draw.text(
        (16, 10),
        f"ProveNet Track A — {w_g}x{h_g} Hex-Topologie (Zero-Shot Transfer)  |  Takt {step_idx:03d}/{total_ticks:03d}  |  Ground Truth: {gt_txt}",
        fill=(248, 250, 252),
        font=font_title,
    )

    l0_mat = np.asarray(l0_o_step, dtype=np.uint16).reshape(h_g, w_g)
    wave_mask = ((l0_mat >> np.uint16(15)) & np.uint16(1)) == 1
    dst_pos = np.argwhere(grid_codes == 3)
    dst_r, dst_c = (int(dst_pos[0, 0]), int(dst_pos[0, 1])) if len(dst_pos) else (h_g // 2, w_g // 2)

    panel_w = (width - 48) // 2
    box_top = 54
    box_h = height - 108

    # ---------- Linkes Panel: ProveNet Hex-Wellenfront ----------
    lx0 = 16
    draw.rectangle((lx0, box_top, lx0 + panel_w, box_top + box_h), fill=(22, 32, 50), outline=(51, 65, 85))
    draw.text((lx0 + 12, box_top + 8), title_left, fill=(52, 211, 153), font=font_sub)

    avail_w = panel_w - 40
    avail_h = box_h - 46
    cell_sz = min(avail_w / (w_g + 0.6), avail_h / h_g)
    gx_off = lx0 + (panel_w - cell_sz * (w_g + 0.5)) / 2.0
    gy_off = box_top + 34 + (avail_h - cell_sz * h_g) / 2.0

    for r in range(h_g):
        shift_x = 0.5 * cell_sz if (r & 1) else 0.0
        for c in range(w_g):
            code = int(grid_codes[r, c])
            lit = bool(wave_mask[r, c])
            cx = gx_off + c * cell_sz + shift_x
            cy = gy_off + r * cell_sz
            pad = max(1.0, cell_sz * 0.08)
            rect = (cx + pad, cy + pad, cx + cell_sz - pad, cy + cell_sz - pad)

            if code == 0:
                fill = (30, 41, 59)
                outl = (45, 58, 79)
            elif code == 2:
                fill = (22, 163, 74)
                outl = (134, 239, 172)
            elif code == 3:
                fill = (16, 185, 129) if lit else (217, 119, 6)
                outl = (250, 204, 21)
            else:
                fill = (16, 185, 129) if lit else (71, 85, 105)
                outl = (110, 231, 183) if lit else (100, 116, 139)

            draw.rounded_rectangle(rect, radius=max(2, int(cell_sz * 0.22)), fill=fill, outline=outl, width=2 if code in (2, 3) else 1)
            if code in (2, 3) and cell_sz >= 14:
                lbl = "S" if code == 2 else "T"
                draw.text((cx + cell_sz * 0.34, cy + cell_sz * 0.20), lbl, fill=(255, 255, 255), font=font_small)

    # ---------- Rechtes Panel: Deep-CNN mit Rezeptivfeld um Target ----------
    rx0 = lx0 + panel_w + 16
    draw.rectangle((rx0, box_top, rx0 + panel_w, box_top + box_h), fill=(22, 32, 50), outline=(51, 65, 85))
    draw.text((rx0 + 12, box_top + 8), title_right, fill=(192, 132, 252), font=font_sub)

    cell_sq = min(avail_w / w_g, avail_h / h_g)
    rx_off = rx0 + (panel_w - cell_sq * w_g) / 2.0
    ry_off = box_top + 34 + (avail_h - cell_sq * h_g) / 2.0

    for r in range(h_g):
        for c in range(w_g):
            code = int(grid_codes[r, c])
            in_rf = abs(r - dst_r) <= cnn_rf_radius and abs(c - dst_c) <= cnn_rf_radius
            cx = rx_off + c * cell_sq
            cy = ry_off + r * cell_sq
            pad = max(1.0, cell_sq * 0.08)
            rect = (cx + pad, cy + pad, cx + cell_sq - pad, cy + cell_sq - pad)

            if code == 0:
                fill = (44, 34, 66) if in_rf else (30, 41, 59)
                outl = (126, 34, 206) if in_rf else (45, 58, 79)
            elif code == 2:
                fill = (22, 163, 74)
                outl = (134, 239, 172)
            elif code == 3:
                fill = (217, 119, 6)
                outl = (250, 204, 21)
            else:
                fill = (126, 34, 206) if in_rf else (71, 85, 105)
                outl = (216, 180, 254) if in_rf else (100, 116, 139)

            draw.rectangle(rect, fill=fill, outline=outl, width=2 if code in (2, 3) else 1)
            if code in (2, 3) and cell_sq >= 14:
                lbl = "S" if code == 2 else "T"
                draw.text((cx + cell_sq * 0.34, cy + cell_sq * 0.20), lbl, fill=(255, 255, 255), font=font_small)

    # Markiere Rezeptivfeld-Rahmen um Target
    rf_r0 = max(0, dst_r - cnn_rf_radius)
    rf_r1 = min(h_g - 1, dst_r + cnn_rf_radius)
    rf_c0 = max(0, dst_c - cnn_rf_radius)
    rf_c1 = min(w_g - 1, dst_c + cnn_rf_radius)
    draw.rectangle(
        (
            rx_off + rf_c0 * cell_sq,
            ry_off + rf_r0 * cell_sq,
            rx_off + (rf_c1 + 1) * cell_sq,
            ry_off + (rf_r1 + 1) * cell_sq,
        ),
        outline=(216, 180, 254),
        width=2,
    )

    # Fusszeilen-Auswertung
    foot_y = height - 44
    p_ok = provenet_pred == true_label
    c_ok = cnn_pred == true_label
    p_col = (52, 211, 153) if p_ok else (248, 113, 113)
    c_col = (52, 211, 153) if c_ok else (248, 113, 113)
    p_txt = f"ProveNet Finale Entscheidung: {'VERBUNDEN' if provenet_pred == 1 else 'GETRENNT'} ({'KORREKT' if p_ok else 'FALSCH'}) | Aktive Wellenpixel: {int(wave_mask.sum())}"
    c_txt = f"Deep-CNN Entscheidung: {'VERBUNDEN' if cnn_pred == 1 else 'GETRENNT'} ({'KORREKT' if c_ok else 'FALSCH'}, Konf={cnn_conf:.2f})"
    draw.text((lx0 + 8, foot_y + 4), p_txt, fill=p_col, font=font_sub)
    draw.text((rx0 + 8, foot_y + 4), c_txt, fill=c_col, font=font_sub)

    return img


class VisionSimGUI:
    """Interaktive Live-GUI fuer Track A: Hex-Pfad-Welle & 8x8 Ziffernklassifikation."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ProveNet Track A — Vision & Topologie-Wellen-Simulator")
        self.root.configure(bg="#0f172a")

        self.rng = np.random.default_rng(2026)
        self.task_var = tk.StringVar(value="topo_10x10")
        self.ood_var = tk.BooleanVar(value=False)
        self.playing = False
        self.after_id: str | None = None

        self.wave_genome = build_topo_wave_cert_genome()
        self.digits_genome = self._load_digits_genome()

        self.grid_codes = np.zeros((10, 10), dtype=np.int8)
        self.digit_img = np.zeros((8, 8), dtype=np.float64)
        self.true_label = 1
        self.wave_trace = np.zeros((1, 100), dtype=np.uint16)
        self.tick_idx = 0
        self.src_idx = 0
        self.dst_idx = 0

        self._build_ui()
        self._new_sample()

    def _load_digits_genome(self) -> np.ndarray:
        p = _PROJECT_ROOT / "experiments" / "brains" / "exp19_vision_digits8x8.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if "L1_hom" in data:
                return np.asarray(data["L1_hom"]["genome"], dtype=np.uint16)
        return np.zeros((1, 16), dtype=np.uint16)

    def _build_ui(self) -> None:
        ctrl = ttk.Frame(self.root, padding=8)
        ctrl.pack(fill=tk.X)

        ttk.Label(ctrl, text="Aufgabe:").pack(side=tk.LEFT, padx=(0, 6))
        box = ttk.Combobox(
            ctrl,
            textvariable=self.task_var,
            values=["topo_6x6", "topo_10x10", "topo_14x14", "digits_8x8"],
            state="readonly",
            width=14,
        )
        box.pack(side=tk.LEFT, padx=(0, 10))
        box.bind("<<ComboboxSelected>>", lambda _e: self._new_sample())

        ttk.Checkbutton(ctrl, text="OOD-Rauschen (Ziffern)", variable=self.ood_var, command=self._new_sample).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(ctrl, text="Neues Beispiel", command=self._new_sample).pack(side=tk.LEFT, padx=4)
        ttk.Button(ctrl, text="Play / Pause", command=self._toggle_play).pack(side=tk.LEFT, padx=4)
        ttk.Button(ctrl, text="Schritt +1", command=self._step_once).pack(side=tk.LEFT, padx=4)
        ttk.Button(ctrl, text="Reset t=0", command=self._reset_ticks).pack(side=tk.LEFT, padx=4)

        self.status_lbl = ttk.Label(self.root, text="", padding=6)
        self.status_lbl.pack(fill=tk.X)

        self.canvas = tk.Canvas(self.root, width=640, height=560, bg="#0f172a", highlightthickness=0)
        self.canvas.pack(padx=12, pady=8)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        ttk.Label(
            self.root,
            text="Tipp: Klicke auf Zellen im Gitter, um Waende/Pfade bzw. Ziffern-Pixel interaktiv zu veraendern!",
            padding=(8, 0, 8, 8),
        ).pack(fill=tk.X)

    def _recompute_trace(self) -> None:
        mode = self.task_var.get()
        if mode.startswith("topo_"):
            h, w = self.grid_codes.shape
            topo = HexGrid2D(w, h)
            down = np.zeros(topo.num_cells, dtype=np.uint16)
            flat = self.grid_codes.ravel()
            down[flat > 0] = np.uint16(0x7FFF)
            down[self.src_idx] = np.uint16(0xFFFF)
            ticks = 96 if w == 6 else (224 if w == 10 else 384)
            self.wave_trace = rollout_topo_wave_trace(self.wave_genome, topo, down, ticks=ticks)
            self.true_label = int(hex_bfs_reachable(flat > 0, self.src_idx, self.dst_idx, topo.neighbors))
        else:
            down = np.round(np.clip(self.digit_img, 0.0, 1.0).ravel() * 65535.0).astype(np.uint16)
            self.wave_trace = rollout_topo_wave_trace(self.digits_genome, DIGITS_TOPO, down, ticks=8)
        self.tick_idx = 0
        self._draw()

    def _new_sample(self) -> None:
        self.playing = False
        mode = self.task_var.get()
        if mode.startswith("topo_"):
            sz = int(mode.split("_")[1].split("x")[0])
            tb = sample_topo_reach_batch(1, sz, sz, self.rng)
            self.grid_codes = tb.grid_codes[0].copy()
            self.src_idx = int(tb.src_idx[0])
            self.dst_idx = int(tb.dst_idx[0])
            self.true_label = int(tb.labels[0])
        else:
            db = sample_digits_batch(1, self.rng, ood=bool(self.ood_var.get()))
            self.digit_img = db.images[0].copy()
            self.true_label = int(db.labels[0])
        self._recompute_trace()

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        if self.playing:
            self._animate()

    def _animate(self) -> None:
        if not self.playing:
            return
        if self.tick_idx < len(self.wave_trace) - 1:
            self.tick_idx += 2 if len(self.wave_trace) > 100 else 1
            self.tick_idx = min(self.tick_idx, len(self.wave_trace) - 1)
            self._draw()
            self.after_id = self.root.after(45, self._animate)
        else:
            self.playing = False

    def _step_once(self) -> None:
        self.playing = False
        if self.tick_idx < len(self.wave_trace) - 1:
            self.tick_idx += 1
            self._draw()

    def _reset_ticks(self) -> None:
        self.playing = False
        self.tick_idx = 0
        self._draw()

    def _on_canvas_click(self, event: tk.Event[Any]) -> None:
        mode = self.task_var.get()
        if mode.startswith("topo_"):
            h, w = self.grid_codes.shape
            cell = min(560 / (w + 0.6), 520 / h)
            x0 = (640 - cell * (w + 0.5)) / 2.0
            y0 = (560 - cell * h) / 2.0
            r = int((event.y - y0) // cell)
            shift = 0.5 * cell if (r & 1) else 0.0
            c = int((event.x - x0 - shift) // cell)
            if 1 <= r <= h - 2 and 1 <= c <= w - 2:
                idx = r * w + c
                if idx not in (self.src_idx, self.dst_idx):
                    self.grid_codes[r, c] = 0 if self.grid_codes[r, c] > 0 else 1
                    self._recompute_trace()
        else:
            cell = 500 / 8.0
            x0, y0 = 70.0, 30.0
            r = int((event.y - y0) // cell)
            c = int((event.x - x0) // cell)
            if 0 <= r < 8 and 0 <= c < 8:
                self.digit_img[r, c] = 0.0 if self.digit_img[r, c] > 0.5 else 1.0
                self._recompute_trace()

    def _draw(self) -> None:
        self.canvas.delete("all")
        mode = self.task_var.get()
        l0 = self.wave_trace[self.tick_idx]

        if mode.startswith("topo_"):
            h, w = self.grid_codes.shape
            cell = min(560 / (w + 0.6), 520 / h)
            x0 = (640 - cell * (w + 0.5)) / 2.0
            y0 = (560 - cell * h) / 2.0
            l0_mat = l0.reshape(h, w)
            wave = ((l0_mat >> 15) & 1) == 1
            for r in range(h):
                shift = 0.5 * cell if (r & 1) else 0.0
                for c in range(w):
                    code = int(self.grid_codes[r, c])
                    lit = bool(wave[r, c])
                    cx = x0 + c * cell + shift
                    cy = y0 + r * cell
                    if code == 0:
                        col = "#1e293b"
                    elif code == 2:
                        col = "#22c55e"
                    elif code == 3:
                        col = "#10b981" if lit else "#d97706"
                    else:
                        col = "#10b981" if lit else "#475569"
                    self.canvas.create_rectangle(cx + 1, cy + 1, cx + cell - 1, cy + cell - 1, fill=col, outline="#64748b")
                    if code in (2, 3):
                        self.canvas.create_text(cx + cell / 2, cy + cell / 2, text="S" if code == 2 else "T", fill="white", font=("Segoe UI", 10, "bold"))
            pred = int((l0[self.dst_idx] >> 15) & 1)
            self.status_lbl.config(
                text=f"Topo {w}x{h} | Takt {self.tick_idx}/{len(self.wave_trace)-1} | BFS Truth={self.true_label} | ProveNet Welle={pred}"
            )
        else:
            cell = 500 / 8.0
            x0, y0 = 70.0, 30.0
            for r in range(8):
                for c in range(8):
                    v = int(round(self.digit_img[r, c] * 255))
                    hx = f"#{v:02x}{v:02x}{v:02x}"
                    self.canvas.create_rectangle(x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell, fill=hx, outline="#334155")
            scores = decode_digits_nibbles(l0[None, :])[0]
            pred_c = DIGIT_CLASSES[int(np.argmax(scores))]
            self.status_lbl.config(
                text=f"8x8 Ziffern | Takt {self.tick_idx}/8 | Truth='{DIGIT_CLASSES[self.true_label]}' | ProveNet='{pred_c}' | Nibbles={scores.astype(int).tolist()}"
            )


def main() -> None:
    root = tk.Tk()
    VisionSimGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
