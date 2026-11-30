"""Visueller Track-C NP-Graphen-Simulator: Pillow-Duell-Renderer & Tkinter-Live-GUI."""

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

from src.graph_np import (
    LANES7,
    LANES16,
    GraphPIGNN,
    build_maxcut_cert_genome,
    build_mis_cert_genome,
    compute_spring_layout,
    eval_pignn_maxcut,
    eval_pignn_mis,
    evaluate_maxcut_o,
    evaluate_mis_o,
    exact_maxcut_3reg,
    exact_mis_3reg,
    rollout_graph_trace,
    sample_3regular_graphs,
)


def _get_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for fname in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(fname, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_graph_panel(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    panel_w: int,
    panel_h: int,
    nbrs: np.ndarray,
    pos: np.ndarray,
    state: np.ndarray,
    task: str,
    title: str,
    title_col: tuple[int, int, int],
    font_sub: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    draw.rectangle((x0, y0, x0 + panel_w, y0 + panel_h), fill=(22, 32, 50), outline=(51, 65, 85))
    draw.text((x0 + 12, y0 + 8), title, fill=title_col, font=font_sub)

    pad_x = 30
    pad_top = 42
    pad_bot = 22
    cx0 = x0 + pad_x
    cy0 = y0 + pad_top
    cw = panel_w - 2 * pad_x
    ch = panel_h - pad_top - pad_bot

    px = cx0 + (pos[:, 0] + 1.0) * 0.5 * cw
    py = cy0 + (1.0 - (pos[:, 1] + 1.0) * 0.5) * ch

    n = int(nbrs.shape[0])
    # Kanten zeichnen (nur u < v)
    for u in range(n):
        for v_raw in nbrs[u]:
            v = int(v_raw)
            if u >= v:
                continue
            if task == "maxcut_3reg":
                is_cut = int(state[u]) != int(state[v])
                col_e = (16, 185, 129) if is_cut else (185, 28, 28)
                w_e = 2 if is_cut else 1
            else:
                conflict = int(state[u]) == 1 and int(state[v]) == 1
                col_e = (239, 68, 68) if conflict else (71, 85, 105)
                w_e = 2 if conflict else 1
            draw.line((float(px[u]), float(py[u]), float(px[v]), float(py[v])), fill=col_e, width=w_e)

    rad = max(5, min(11, int(200 / max(10, n))))
    for u in range(n):
        s_u = int(state[u])
        if task == "maxcut_3reg":
            fill = (56, 189, 248) if s_u == 0 else (245, 158, 11)
            outl = (224, 242, 254) if s_u == 0 else (254, 243, 199)
        else:
            fill = (16, 185, 129) if s_u == 1 else (71, 85, 105)
            outl = (167, 243, 208) if s_u == 1 else (148, 163, 184)
        draw.ellipse((float(px[u]) - rad, float(py[u]) - rad, float(px[u]) + rad, float(py[u]) + rad), fill=fill, outline=outl, width=2)


def render_graph_duel_frame_pil(
    nbrs: np.ndarray,
    pos: np.ndarray,
    pn_state: np.ndarray,
    gnn_state: np.ndarray,
    task: str,
    round_idx: int,
    total_rounds: int,
    pn_score: float,
    gnn_score: float,
    opt_score: float | None = None,
    title_left: str = "ProveNet L1_hom_cert (4W = 6.0 B | PROVED)",
    title_right: str = "PI-GNN 2-Layer (2.76 KB fp32 | Zero-Shot)",
    width: int = 920,
    height: int = 480,
) -> Image.Image:
    """Rendert das Side-by-Side Graphen-Relaxations-Duell (ProveNet vs. PI-GNN) via Pillow."""
    img = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    font_title = _get_font(15)
    font_sub = _get_font(12)

    n = int(nbrs.shape[0])
    task_lbl = "Max-Cut (3-reg)" if task == "maxcut_3reg" else "Maximum Independent Set (3-reg)"
    opt_txt = f"  |  Exact-OPT = {opt_score*100:.1f}%" if opt_score is not None else ""

    draw.rectangle((0, 0, width, 40), fill=(30, 41, 59))
    draw.text(
        (16, 10),
        f"ProveNet Track C — {task_lbl}, N={n} Knoten  |  Luby-Runde {round_idx:02d}/{total_rounds:02d}{opt_txt}",
        fill=(248, 250, 252),
        font=font_title,
    )

    panel_w = (width - 48) // 2
    box_top = 54
    box_h = height - 108

    _draw_graph_panel(draw, 16, box_top, panel_w, box_h, nbrs, pos, pn_state, task, title_left, (52, 211, 153), font_sub)
    rx0 = 32 + panel_w
    _draw_graph_panel(draw, rx0, box_top, panel_w, box_h, nbrs, pos, gnn_state, task, title_right, (192, 132, 252), font_sub)

    foot_y = height - 42
    metric_lbl = "Geschnittene Kanten" if task == "maxcut_3reg" else "Unabhaengige Knoten"
    pn_ok = pn_score >= gnn_score - 1e-9
    p_col = (52, 211, 153) if pn_ok else (248, 113, 113)
    c_col = (192, 132, 252)
    draw.text((22, foot_y + 4), f"ProveNet {metric_lbl}: {pn_score*100:.1f}%", fill=p_col, font=font_sub)
    draw.text((rx0 + 6, foot_y + 4), f"PI-GNN {metric_lbl}: {gnn_score*100:.1f}%", fill=c_col, font=font_sub)
    return img


class GraphSimGUI:
    """Interaktive Live-GUI fuer Track C (Max-Cut 7-Way SIMD & MIS 16-Way SIMD)."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ProveNet Track C — Bit-Parallele NP-Graphenoptimierung")
        self.root.configure(bg="#0f172a")

        self.rng = np.random.default_rng(2026)
        self.task_var = tk.StringVar(value="maxcut_3reg")
        self.size_var = tk.IntVar(value=40)
        self.lane_var = tk.StringVar(value="Best")
        self.playing = False

        self.mc_genome = build_maxcut_cert_genome()
        self.mis_genome = build_mis_cert_genome()
        self.pignn_mc = self._load_pignn("exp20_graph_maxcut.json")
        self.pignn_mis = self._load_pignn("exp20_graph_mis.json")

        self.nbrs = np.zeros((40, 3), dtype=np.int32)
        self.pos = np.zeros((40, 2), dtype=np.float64)
        self.trace = np.zeros((25, 40), dtype=np.uint16)
        self.gnn_state = np.zeros(40, dtype=np.int32)
        self.gnn_score = 0.0
        self.opt_score: float | None = None
        self.round_idx = 0

        self._build_ui()
        self._new_graph()

    def _load_pignn(self, fname: str) -> GraphPIGNN:
        net = GraphPIGNN(4, 16, "PI-GNN", np.random.default_rng(42))
        p = _PROJECT_ROOT / "experiments" / "brains" / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if "pignn_params" in data:
                for arr, saved in zip(net.params_list(), data["pignn_params"]):
                    arr[...] = np.asarray(saved, dtype=np.float64)
        return net

    def _build_ui(self) -> None:
        ctrl = ttk.Frame(self.root, padding=8)
        ctrl.pack(fill=tk.X)

        ttk.Label(ctrl, text="Aufgabe:").pack(side=tk.LEFT, padx=(0, 4))
        t_box = ttk.Combobox(ctrl, textvariable=self.task_var, values=["maxcut_3reg", "mis_3reg"], state="readonly", width=13)
        t_box.pack(side=tk.LEFT, padx=(0, 8))
        t_box.bind("<<ComboboxSelected>>", lambda _e: self._new_graph())

        ttk.Label(ctrl, text="Knoten N:").pack(side=tk.LEFT, padx=(0, 4))
        s_box = ttk.Combobox(ctrl, textvariable=self.size_var, values=[10, 20, 40, 80], state="readonly", width=5)
        s_box.pack(side=tk.LEFT, padx=(0, 8))
        s_box.bind("<<ComboboxSelected>>", lambda _e: self._new_graph())

        ttk.Label(ctrl, text="SIMD-Lane:").pack(side=tk.LEFT, padx=(0, 4))
        l_box = ttk.Combobox(ctrl, textvariable=self.lane_var, values=["Best"] + [f"Lane {i}" for i in range(16)], state="readonly", width=8)
        l_box.pack(side=tk.LEFT, padx=(0, 8))
        l_box.bind("<<ComboboxSelected>>", lambda _e: self._draw())

        ttk.Button(ctrl, text="Neuer Graph", command=self._new_graph).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Play / Pause", command=self._toggle_play).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Runde +1", command=self._step_once).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="Reset r=0", command=self._reset_rounds).pack(side=tk.LEFT, padx=3)

        self.status_lbl = ttk.Label(self.root, text="", padding=6)
        self.status_lbl.pack(fill=tk.X)

        self.canvas = tk.Canvas(self.root, width=880, height=480, bg="#0f172a", highlightthickness=0)
        self.canvas.pack(padx=10, pady=8)

    def _new_graph(self) -> None:
        self.playing = False
        task = self.task_var.get()
        n = int(self.size_var.get())
        self.nbrs = sample_3regular_graphs(1, n, self.rng)[0]
        self.pos = compute_spring_layout(self.nbrs)
        rounds = 24 if n <= 40 else 32
        g = self.mc_genome if task == "maxcut_3reg" else self.mis_genome
        self.trace = rollout_graph_trace(g, self.nbrs, task, rounds=rounds, rng=self.rng)
        if task == "maxcut_3reg":
            self.gnn_score, self.gnn_state = eval_pignn_maxcut(self.pignn_mc, self.nbrs, self.rng, restarts=7)
            self.opt_score = exact_maxcut_3reg(self.nbrs) / (1.5 * n) if n <= 20 else None
        else:
            sc, bset = eval_pignn_mis(self.pignn_mis, self.nbrs, self.rng, restarts=16)
            self.gnn_score, self.gnn_state = sc, bset.astype(np.int32)
            self.opt_score = exact_mis_3reg(self.nbrs) / float(n) if n <= 20 else None
        self.round_idx = 0
        self._draw()

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        if self.playing:
            self._animate()

    def _animate(self) -> None:
        if not self.playing:
            return
        if self.round_idx < len(self.trace) - 1:
            self.round_idx += 1
            self._draw()
            self.root.after(140, self._animate)
        else:
            self.playing = False

    def _step_once(self) -> None:
        self.playing = False
        if self.round_idx < len(self.trace) - 1:
            self.round_idx += 1
            self._draw()

    def _reset_rounds(self) -> None:
        self.playing = False
        self.round_idx = 0
        self._draw()

    def _draw(self) -> None:
        self.canvas.delete("all")
        task = self.task_var.get()
        o_cur = self.trace[self.round_idx]
        lane_sel = self.lane_var.get()

        if task == "maxcut_3reg":
            cuts7, best7, _ = evaluate_maxcut_o(o_cur, self.nbrs)
            l_idx = int(np.argmax(cuts7)) if lane_sel == "Best" else min(6, int(lane_sel.split()[1]))
            bit_pos = LANES7[l_idx]
            pn_state = ((o_cur >> bit_pos) & 1).astype(np.int32)
            pn_sc = float(cuts7[l_idx]) if lane_sel != "Best" else best7
        else:
            val16, _c16, best16 = evaluate_mis_o(o_cur, self.nbrs)
            l_idx = int(np.argmax(val16)) if lane_sel == "Best" else int(lane_sel.split()[1])
            bit_pos = LANES16[l_idx]
            pn_state = ((o_cur >> bit_pos) & 1).astype(np.int32)
            pn_sc = float(val16[l_idx]) if lane_sel != "Best" else best16

        opt_txt = f" | OPT={self.opt_score*100:.1f}%" if self.opt_score is not None else ""
        self.status_lbl.config(
            text=f"{task} N={self.nbrs.shape[0]} | Runde {self.round_idx}/{len(self.trace)-1} | Lane={l_idx} | ProveNet={pn_sc*100:.1f}% vs PI-GNN={self.gnn_score*100:.1f}%{opt_txt}"
        )

        # Zeichne beide Graphen in Canvas
        n = int(self.nbrs.shape[0])
        for x_off, st_arr, heading in ((20, pn_state, "ProveNet (L1_hom_cert)"), (450, self.gnn_state, "PI-GNN (2.76 KB)")):
            self.canvas.create_text(x_off + 200, 16, text=heading, fill="#e2e8f0", font=("Segoe UI", 11, "bold"))
            px = x_off + 20 + (self.pos[:, 0] + 1.0) * 0.5 * 370
            py = 36 + (1.0 - (self.pos[:, 1] + 1.0) * 0.5) * 410
            for u in range(n):
                for v_raw in self.nbrs[u]:
                    v = int(v_raw)
                    if u < v:
                        col = ("#10b981" if st_arr[u] != st_arr[v] else "#991b1b") if task == "maxcut_3reg" else ("#ef4444" if (st_arr[u] and st_arr[v]) else "#475569")
                        self.canvas.create_line(px[u], py[u], px[v], py[v], fill=col, width=2 if col in ("#10b981", "#ef4444") else 1)
            rad = max(4, min(9, int(180 / max(10, n))))
            for u in range(n):
                col = ("#38bdf8" if st_arr[u] == 0 else "#f59e0b") if task == "maxcut_3reg" else ("#10b981" if st_arr[u] else "#475569")
                self.canvas.create_oval(px[u] - rad, py[u] - rad, px[u] + rad, py[u] + rad, fill=col, outline="#e2e8f0")


def main() -> None:
    root = tk.Tk()
    GraphSimGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
