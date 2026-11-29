"""Leichtgewichtige, speichersparende Tkinter-Observer-GUI für ProveNet."""

from __future__ import annotations

from collections import deque
import colorsys
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np

# Ermöglicht sowohl `python src/gui.py` als auch `python -m src.gui`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.env import Environment
from src.isa import disassemble_instruction
from src.physics_eval import load_universe_genome
from src.stack import LayerStack
from src.topology import HexGrid2D, Ring1D, Topology

VIEW_R = "R (Energie + Pumpen)"
VIEW_L0 = "L0 (Aktor-Zustand)"
VIEW_L1 = "L1 (Steuer-Opcode)"
VIEW_TICKS = "Takte (Rechenzeit)"
VIEW_LINEAGE = "Linien (Genom-Ausbreitung)"
VIEW_MODES: tuple[str, ...] = (VIEW_R, VIEW_L0, VIEW_L1, VIEW_TICKS, VIEW_LINEAGE)

TOPO_PRESETS: dict[str, tuple[str, tuple[int, ...]]] = {
    "Tri 8x8": ("hex", (8, 8)),
    "Tri 12x12": ("hex", (12, 12)),
    "Tri 16x16": ("hex", (16, 16)),
    "Tri 32x32": ("hex", (32, 32)),
    "Tri 64x64": ("hex", (64, 64)),
    "Tri 128x128": ("hex", (128, 128)),
    "Tri 256x256": ("hex", (256, 256)),
    "Ring 32": ("ring", (32,)),
    "Ring 64": ("ring", (64,)),
}

RASTER_CELL_THRESHOLD = 1024

_TRI_UNIT_DIRS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),                        # N0: Ost (0°)
    (0.5, -0.8660254037844386),        # N1: Nordost (60°)
    (-0.5, -0.8660254037844386),       # N2: Nordwest (120°)
    (-1.0, 0.0),                       # N3: West (180°)
    (-0.5, 0.8660254037844386),        # N4: Südwest (240°)
    (0.5, 0.8660254037844386),         # N5: Südost (300°)
)

_RAMP_STOPS: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.00, (11, 16, 38)),     # #0b1026 tiefblau
    (0.33, (19, 111, 138)),   # #136f8a petrol
    (0.66, (224, 142, 38)),   # #e08e26 bernstein
    (1.00, (255, 243, 107)),  # #fff36b hellgelb
)

_OPCODE_COLORS: tuple[str, ...] = (
    "#334155",  # 0: NOP (schiefergrau)
    "#2563eb",  # 1: AND (blau)
    "#0891b2",  # 2: OR (cyan)
    "#0d9488",  # 3: XOR (türkis)
    "#16a34a",  # 4: ADD (grün)
    "#65a30d",  # 5: SHL (limette)
    "#ca8a04",  # 6: SHR (oliv/gold)
    "#d97706",  # 7: ROL (amber)
    "#ea580c",  # 8: ROR (orange)
    "#e11d48",  # 9: SET_ONE (karmesin)
    "#9333ea",  # 10: COND_NZ (violett)
    "#a855f7",  # 11: COND_EQ (lavendel)
    "#c026d3",  # 12: COND_LT (magenta)
    "#0284c7",  # 13: SELECT (himmelblau)
    "#f43f5e",  # 14: JUMP (koralle)
    "#facc15",  # 15: MOD (gelb)
)


def value_to_hex_color(val: float, vmax: float) -> str:
    """Bildet einen nicht-negativen Skalarwert auf eine 4-Stopp-Farbskala ab."""
    if vmax <= 0.0:
        t = 0.0
    else:
        t = max(0.0, min(1.0, float(val) / float(vmax)))

    for idx in range(len(_RAMP_STOPS) - 1):
        t0, c0 = _RAMP_STOPS[idx]
        t1, c1 = _RAMP_STOPS[idx + 1]
        if t <= t1:
            local = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            r = int(round(c0[0] + local * (c1[0] - c0[0])))
            g = int(round(c0[1] + local * (c1[1] - c0[1])))
            b = int(round(c0[2] + local * (c1[2] - c0[2])))
            return f"#{r:02x}{g:02x}{b:02x}"
    r, g, b = _RAMP_STOPS[-1][1]
    return f"#{r:02x}{g:02x}{b:02x}"


def opcode_to_hex_color(word: int) -> str:
    """Liefert eine eindeutige kategoriale Farbe für den Opcode (untere 4 Bit)."""
    return _OPCODE_COLORS[int(word) & 0x0F]


_SEED_LINEAGE_COLORS: tuple[str, ...] = ("#facc15", "#f43f5e", "#22d3ee", "#a3e635")


def lineage_to_hex_color(
    lineage_id: int, seed_positions: tuple[int, ...] = ()
) -> str:
    """Liefert eine unterscheidbare Linien-Farbe; gesäte Linien leuchten besonders hell."""
    lid = int(lineage_id)
    if seed_positions and lid in seed_positions:
        return _SEED_LINEAGE_COLORS[seed_positions.index(lid) % len(_SEED_LINEAGE_COLORS)]
    hue = (lid * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.62, 0.72)
    return f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}"


def decode_pump_info(
    o_word: int, num_neighbors: int, p_max: float
) -> tuple[str, int, float]:
    """Dekodiert Modus ('PUSH'/'PULL'), Ziel-Nachbar-Slot und Pumpstärke aus L0.o."""
    word = int(o_word) & 0xFFFF
    dir_slot = (word & 0x07) % max(1, int(num_neighbors))
    is_push = bool((word >> 3) & 0x01)
    strength = ((word >> 4) & 0x0F) / 15.0 * float(p_max)
    return ("PUSH" if is_push else "PULL", dir_slot, strength)


def compute_hex_layout(
    width: int, height: int, canvas_w: int, canvas_h: int
) -> tuple[float, np.ndarray]:
    """Berechnet Hexagon-Radius und (N, 2)-Zentren für ein Odd-r Zickzack-Dreiecksgitter."""
    cols = np.arange(width, dtype=np.float64)
    rows = np.arange(height, dtype=np.float64)
    cc, rr = np.meshgrid(cols, rows, indexing="xy")
    parity = rr.astype(np.int32) & 1

    ux = (cc + 0.5 * parity).ravel()
    uy = (rr * (np.sqrt(3.0) / 2.0)).ravel()

    span_x = float(width) + 0.5
    span_y = max(1.0, float(height - 1) * (np.sqrt(3.0) / 2.0) + 2.0 / np.sqrt(3.0))
    pad = 18.0
    avail_w = max(40.0, float(canvas_w) - 2.0 * pad)
    avail_h = max(40.0, float(canvas_h) - 2.0 * pad)
    spacing = max(6.0, min(avail_w / span_x, avail_h / span_y))
    hex_r = spacing / np.sqrt(3.0)

    px = ux * spacing
    py = uy * spacing
    cx = px - 0.5 * (px.min() + px.max()) + canvas_w * 0.5
    cy = py - 0.5 * (py.min() + py.max()) + canvas_h * 0.5
    return float(hex_r), np.column_stack((cx, cy))


compute_triangular_layout = compute_hex_layout


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


_RAMP_LUT = np.array(
    [_hex_to_rgb(value_to_hex_color(i, 255.0)) for i in range(256)], dtype=np.uint8
)
_OPCODE_RGB_LUT = np.array(
    [_hex_to_rgb(c) for c in _OPCODE_COLORS], dtype=np.uint8
)
_SEED_LINEAGE_RGB = np.array(
    [_hex_to_rgb(c) for c in _SEED_LINEAGE_COLORS], dtype=np.uint8
)
_LINEAGE_RGB_LUT = np.array(
    [
        [
            int(round(c * 255))
            for c in colorsys.hsv_to_rgb((i * 0.618033988749895) % 1.0, 0.62, 0.72)
        ]
        for i in range(1024)
    ],
    dtype=np.uint8,
)


def render_grid_rgb(
    env: Environment, stack: LayerStack, mode: str
) -> np.ndarray:
    """Erzeugt ein vektorisiertes (height, width, 3) uint8-Farbbild für große Gitter."""
    topo = env.topology
    if not isinstance(topo, HexGrid2D):
        raise TypeError("render_grid_rgb requires HexGrid2D")
    h, w = topo.height, topo.width

    if mode == VIEW_R:
        vmax = max(2.0, float(env.R.max()))
        idx = np.clip((env.R / vmax) * 255.0, 0, 255).astype(np.intp)
        rgb = _RAMP_LUT[idx]
    elif mode == VIEW_L0:
        idx = np.clip(
            (stack.o[0].astype(np.float64) / 65535.0) * 255.0, 0, 255
        ).astype(np.intp)
        rgb = _RAMP_LUT[idx]
    elif mode == VIEW_L1:
        idx = (stack.o[1] & np.uint16(0x0F)).astype(np.intp)
        rgb = _OPCODE_RGB_LUT[idx]
    elif mode == VIEW_LINEAGE:
        rgb = _LINEAGE_RGB_LUT[env.lineage % len(_LINEAGE_RGB_LUT)].copy()
        for k, seed_id in enumerate(stack.seed_positions):
            rgb[env.lineage == seed_id] = _SEED_LINEAGE_RGB[
                k % len(_SEED_LINEAGE_RGB)
            ]
    else:
        vmax = max(1.0, float(env.total_ticks.max()))
        idx = np.clip(
            (env.total_ticks.astype(np.float64) / vmax) * 255.0, 0, 255
        ).astype(np.intp)
        rgb = _RAMP_LUT[idx]

    return rgb.reshape(h, w, 3)


def build_raster_ppm(
    rgb: np.ndarray, scale: int, selected_cell: int | None = None
) -> tuple[bytes, int, int]:
    """Skaliert (H, W, 3) mit Zickzack-Zeilenversatz in ein binäres PPM-Bild."""
    h, w, _ = rgb.shape
    s = max(1, int(scale))
    up = np.repeat(np.repeat(rgb, s, axis=0), s, axis=1)
    half = s // 2

    if half > 0:
        img_h = h * s
        img_w = w * s + half
        out = np.empty((img_h, img_w, 3), dtype=np.uint8)
        out[:] = np.array([11, 16, 32], dtype=np.uint8)
        out_v = out.reshape(h, s, img_w, 3)
        up_v = up.reshape(h, s, w * s, 3)
        out_v[0::2, :, : w * s, :] = up_v[0::2]
        out_v[1::2, :, half : half + w * s, :] = up_v[1::2]
    else:
        img_h = h * s
        img_w = w * s
        out = np.ascontiguousarray(up)

    if selected_cell is not None and 0 <= selected_cell < h * w:
        sr, sc = divmod(int(selected_cell), w)
        y0 = sr * s
        y1 = y0 + s
        x0 = sc * s + (half if (sr & 1) else 0)
        x1 = x0 + s
        if s >= 3:
            out[y0:y1, x0, :] = 255
            out[y0:y1, x1 - 1, :] = 255
            out[y0, x0:x1, :] = 255
            out[y1 - 1, x0:x1, :] = 255
        else:
            out[y0:y1, x0:x1, :] = 255

    header = f"P6\n{img_w} {img_h}\n255\n".encode("ascii")
    return header + out.tobytes(), img_w, img_h


def compute_ring_layout(
    size: int, canvas_w: int, canvas_h: int
) -> tuple[float, np.ndarray]:
    """Berechnet Zell-Radius und (N, 2)-Zentren für Ring1D in der oberen Canvas-Hälfte."""
    top_h = max(80.0, float(canvas_h) * 0.50)
    cx0 = float(canvas_w) * 0.5
    cy0 = top_h * 0.5
    ring_r = max(24.0, min(float(canvas_w), top_h) * 0.38)
    theta = (2.0 * np.pi * np.arange(size, dtype=np.float64) / max(1, size)) - (
        np.pi * 0.5
    )
    cx = cx0 + ring_r * np.cos(theta)
    cy = cy0 + ring_r * np.sin(theta)
    cell_r = max(3.0, min(16.0, (np.pi * ring_r / max(1, size)) * 0.85))
    return float(cell_r), np.column_stack((cx, cy))


def _shannon_entropy_field(R: np.ndarray) -> float:
    total = float(R.sum())
    if total <= 0.0:
        return 0.0
    p = R[R > 0.0] / total
    return float(-np.sum(p * np.log2(p)))


def _shannon_entropy_states(states: np.ndarray) -> float:
    if states.size == 0:
        return 0.0
    _, counts = np.unique(states, return_counts=True)
    p = counts.astype(np.float64) / float(states.size)
    return float(-np.sum(p * np.log2(p)))


class ProveNetApp:
    """Ressourcenschonende Live-Beobachtungs-GUI für ProveNet (reines Tkinter)."""

    CANVAS_W = 660
    CANVAS_H = 620
    SPARK_W = 320
    SPARK_H = 100
    KYMO_ROWS = 120

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ProveNet Observer")
        self.root.configure(bg="#0f172a")

        self.running = False
        self._after_id: str | None = None
        self.selected_cell = 0
        self.step_count = 0
        self.last_active_mask = np.zeros(64, dtype=np.bool_)

        # Gekapselte Historie für Sparklines (kein unbegrenztes RAM-Wachstum)
        self.hist_hr: deque[float] = deque(maxlen=200)
        self.hist_rmax: deque[float] = deque(maxlen=200)
        self.hist_hl0: deque[float] = deque(maxlen=200)
        self.hist_hl1: deque[float] = deque(maxlen=200)
        self.kymo_history: deque[list[str]] = deque(maxlen=self.KYMO_ROWS)

        # Tk-Variablen
        self.topo_var = tk.StringVar(value="Tri 8x8")
        self.init_var = tk.StringVar(value="random")
        self.layers_var = tk.IntVar(value=2)
        self.seed_var = tk.IntVar(value=42)
        self.speed_var = tk.IntVar(value=1)
        self.view_var = tk.StringVar(value=VIEW_R)
        self.show_active_border_var = tk.BooleanVar(value=False)

        self.alpha_var = tk.StringVar(value="0.10")
        self.pmax_var = tk.StringVar(value="0.25")
        self.beta_var = tk.StringVar(value="0.02")
        self.thresh_var = tk.StringVar(value="1.0")
        self.mut_var = tk.StringVar(value="0.0001")
        self.starve_var = tk.StringVar(value="0.25")
        self.gamma_var = tk.StringVar(value="2.0")
        self.copymut_var = tk.StringVar(value="0.10")

        self.metrics_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Bereit")

        self.topology: Topology
        self.stack: LayerStack
        self.env: Environment
        self.loaded_genome: np.ndarray | None = None
        self.loaded_genome_name: str = ""
        self.initial_sum = 0.0
        self.cell_radius = 10.0
        self.grid_spacing = 24.0
        self.cell_centers = np.zeros((1, 2), dtype=np.float64)
        self.cell_item_ids: list[int] = []
        self.arrow_item_ids: list[int] = []
        self.raster_mode = False
        self.raster_scale = 1
        self.raster_origin = (0.0, 0.0)
        self.raster_img: tk.PhotoImage | None = None
        self.raster_canvas_id: int | None = None
        self.kymo_img: tk.PhotoImage | None = None
        self.kymo_canvas_id: int | None = None

        self._build_ui()
        self.reset_sim()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=6)
        main.pack(fill=tk.BOTH, expand=True)

        # Linker Bereich: Haupt-Canvas + Legende
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            left,
            width=self.CANVAS_W,
            height=self.CANVAS_H,
            bg="#0b1020",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        legend = ttk.Label(
            left,
            text=(
                "Sechseck-Zellen (Dreiecksgitter-Torus, 6 Nachbarn): rot = Übernahme | "
                "grün = PULL, orange = PUSH | Klick = Inspektor"
            ),
        )
        legend.pack(anchor=tk.W, pady=(4, 0))

        # Rechter Bereich: Steuerung, Metriken, Sparkline, Inspektor
        right = ttk.Frame(main, padding=(8, 0, 0, 0))
        right.pack(side=tk.RIGHT, fill=tk.Y)

        # 1. Setup & Simulation
        setup_box = ttk.LabelFrame(right, text="Setup & Steuerung", padding=6)
        setup_box.pack(fill=tk.X, pady=(0, 6))

        row0 = ttk.Frame(setup_box)
        row0.pack(fill=tk.X, pady=2)
        ttk.Label(row0, text="Gitter:").pack(side=tk.LEFT)
        topo_cb = ttk.Combobox(
            row0,
            textvariable=self.topo_var,
            values=list(TOPO_PRESETS.keys()),
            state="readonly",
            width=10,
        )
        topo_cb.pack(side=tk.LEFT, padx=(4, 6))
        ttk.Label(row0, text="Init:").pack(side=tk.LEFT)
        ttk.Combobox(
            row0,
            textvariable=self.init_var,
            values=["random", "seeded", "homogeneous"],
            state="readonly",
            width=11,
        ).pack(side=tk.LEFT, padx=(4, 6))
        ttk.Label(row0, text="Eb:").pack(side=tk.LEFT)
        ttk.Spinbox(
            row0, from_=2, to=4, textvariable=self.layers_var, width=2
        ).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(row0, text="Seed:").pack(side=tk.LEFT)
        ttk.Entry(row0, textvariable=self.seed_var, width=5).pack(
            side=tk.LEFT, padx=(2, 0)
        )

        row1 = ttk.Frame(setup_box)
        row1.pack(fill=tk.X, pady=4)
        self.play_btn = ttk.Button(row1, text="Start", command=self.toggle_run, width=7)
        self.play_btn.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(row1, text="+1", command=lambda: self.step_n(1), width=4).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(row1, text="+10", command=lambda: self.step_n(10), width=5).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(
            row1, text="Genom...", command=self._on_load_genome_click, width=8
        ).pack(side=tk.LEFT, padx=(6, 2))
        ttk.Button(row1, text="Reset", command=self.reset_sim, width=7).pack(
            side=tk.RIGHT
        )

        row2 = ttk.Frame(setup_box)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="Ansicht:").pack(side=tk.LEFT)
        view_cb = ttk.Combobox(
            row2,
            textvariable=self.view_var,
            values=list(VIEW_MODES),
            state="readonly",
            width=18,
        )
        view_cb.pack(side=tk.LEFT, padx=(4, 6))
        view_cb.bind("<<ComboboxSelected>>", lambda _e: self._redraw_all())
        ttk.Label(row2, text="Takt:").pack(side=tk.LEFT)
        ttk.Combobox(
            row2,
            textvariable=self.speed_var,
            values=[1, 5, 20, 50],
            state="readonly",
            width=3,
        ).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Checkbutton(
            row2,
            text="Aktiv-Rand",
            variable=self.show_active_border_var,
            command=self._redraw_all,
        ).pack(side=tk.LEFT)

        # 2. Live-Parameter
        param_box = ttk.LabelFrame(right, text="Physik & Selektion", padding=6)
        param_box.pack(fill=tk.X, pady=(0, 6))
        params = [
            ("alpha", self.alpha_var, "p_max", self.pmax_var),
            ("beta", self.beta_var, "thresh", self.thresh_var),
            ("starve", self.starve_var, "gamma", self.gamma_var),
        ]
        for l1, v1, l2, v2 in params:
            prow = ttk.Frame(param_box)
            prow.pack(fill=tk.X, pady=1)
            ttk.Label(prow, text=f"{l1}:", width=7).pack(side=tk.LEFT)
            ttk.Entry(prow, textvariable=v1, width=8).pack(side=tk.LEFT, padx=(0, 8))
            ttk.Label(prow, text=f"{l2}:", width=7).pack(side=tk.LEFT)
            ttk.Entry(prow, textvariable=v2, width=8).pack(side=tk.LEFT)

        mrow = ttk.Frame(param_box)
        mrow.pack(fill=tk.X, pady=(2, 0))
        ttk.Label(mrow, text="mut:", width=5).pack(side=tk.LEFT)
        ttk.Entry(mrow, textvariable=self.mut_var, width=7).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(mrow, text="cmut:", width=5).pack(side=tk.LEFT)
        ttk.Entry(mrow, textvariable=self.copymut_var, width=6).pack(side=tk.LEFT)
        ttk.Button(mrow, text="Übernehmen", command=self.apply_parameters).pack(
            side=tk.RIGHT
        )

        # 3. Live-Metriken + Sparklines
        met_box = ttk.LabelFrame(right, text="Metriken & Verlauf", padding=6)
        met_box.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            met_box,
            textvariable=self.metrics_var,
            font=("Consolas", 9),
            justify=tk.LEFT,
        ).pack(anchor=tk.W)

        self.spark_canvas = tk.Canvas(
            met_box,
            width=self.SPARK_W,
            height=self.SPARK_H,
            bg="#0b1020",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.spark_canvas.pack(fill=tk.X, pady=(4, 0))

        # 4. Zell-Inspektor
        insp_box = ttk.LabelFrame(right, text="Zell-Inspektor", padding=6)
        insp_box.pack(fill=tk.BOTH, expand=True)
        self.inspector_text = tk.Text(
            insp_box,
            width=40,
            height=16,
            font=("Consolas", 9),
            bg="#0b1020",
            fg="#e2e8f0",
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.inspector_text.pack(fill=tk.BOTH, expand=True)

        ttk.Label(right, textvariable=self.status_var).pack(anchor=tk.W, pady=(4, 0))

    def _create_topology(self) -> Topology:
        kind, dims = TOPO_PRESETS.get(self.topo_var.get(), ("hex", (8, 8)))
        if kind == "ring":
            return Ring1D(dims[0])
        return HexGrid2D(dims[0], dims[1])

    def reset_sim(self, keep_loaded_genome: bool = False) -> None:
        self.pause()
        init_mode = self.init_var.get()
        if not keep_loaded_genome and init_mode != "homogeneous":
            self.loaded_genome = None
            self.loaded_genome_name = ""

        self.topology = self._create_topology()
        seed = int(self.seed_var.get())
        num_layers = max(2, int(self.layers_var.get()))
        rng = np.random.default_rng(seed)
        shared = self.loaded_genome if init_mode == "homogeneous" else None
        self.stack = LayerStack(
            topology=self.topology,
            num_layers=num_layers,
            autonomous_top=True,
            num_mods=4,
            mod_len=16,
            init_mode=init_mode,
            shared_genome=shared,
            rng=rng,
        )
        self.env = Environment(
            topology=self.topology,
            stack=self.stack,
            rng=rng,
        )
        self.apply_parameters()
        self.initial_sum = float(self.env.R.sum())
        self.step_count = 0
        self.selected_cell = min(self.selected_cell, self.topology.num_cells - 1)
        self.last_active_mask = np.zeros(self.topology.num_cells, dtype=np.bool_)

        self.hist_hr.clear()
        self.hist_rmax.clear()
        self.hist_hl0.clear()
        self.hist_hl1.clear()
        self.kymo_history.clear()

        self._rebuild_canvas_geometry()
        self._record_metrics()
        self._redraw_all()
        if shared is not None and self.loaded_genome_name:
            self.status_var.set(f"Genom aktiv: {self.loaded_genome_name}")
        else:
            self.status_var.set("Zurückgesetzt")

    def _on_load_genome_click(self) -> None:
        init_dir = _PROJECT_ROOT / "experiments" / "genomes"
        path = filedialog.askopenfilename(
            title="Universums-Genom laden",
            initialdir=str(init_dir if init_dir.exists() else _PROJECT_ROOT),
            filetypes=[("ProveNet Genome JSON", "*.json"), ("Alle Dateien", "*.*")],
        )
        if path:
            self.load_genome_file(path)

    def load_genome_file(self, path: Path | str) -> None:
        data = load_universe_genome(path)
        self.loaded_genome = data["genome"]
        self.loaded_genome_name = str(data.get("name", Path(path).stem))
        phys = data.get("physics", {})
        if "alpha" in phys:
            self.alpha_var.set(str(phys["alpha"]))
        if "p_max" in phys:
            self.pmax_var.set(str(phys["p_max"]))
        if "beta" in phys:
            self.beta_var.set(str(phys["beta"]))
        if "clock_threshold" in phys:
            self.thresh_var.set(str(phys["clock_threshold"]))
        if "mutation_rate" in phys:
            self.mut_var.set(str(phys["mutation_rate"]))
        if "r_starve" in phys:
            self.starve_var.set(str(phys["r_starve"]))
        if "gamma" in phys:
            self.gamma_var.set(str(phys["gamma"]))
        if "copy_mutation_rate" in phys:
            self.copymut_var.set(str(phys["copy_mutation_rate"]))

        hint = data.get("topology_hint")
        if isinstance(hint, str) and hint in TOPO_PRESETS:
            self.topo_var.set(hint)
        self.init_var.set("homogeneous")
        self.reset_sim(keep_loaded_genome=True)

    def apply_parameters(self) -> None:
        try:
            alpha = float(self.alpha_var.get())
            p_max = float(self.pmax_var.get())
            beta = float(self.beta_var.get())
            thresh = float(self.thresh_var.get())
            mut = float(self.mut_var.get())
            starve = float(self.starve_var.get())
            gamma = float(self.gamma_var.get())
            cmut = float(self.copymut_var.get())
            if not (0.0 <= alpha < 1.0 and 0.0 <= p_max <= 1.0 and 0.0 <= beta <= 1.0):
                raise ValueError("alpha/p_max/beta außerhalb [0, 1)")
            if (
                thresh <= 0.0
                or not (0.0 <= mut <= 1.0)
                or starve < 0.0
                or gamma <= 0.0
                or not (0.0 <= cmut <= 1.0)
            ):
                raise ValueError("ungültige Selektions-/Mutationsparameter")
        except ValueError as exc:
            self.status_var.set(f"Ungültige Parameter: {exc}")
            return

        self.env.alpha = alpha
        self.env.p_max = p_max
        self.env.beta = beta
        self.env.clock_threshold = thresh
        self.env.mutation_rate = mut
        self.env.r_starve = starve
        self.env.gamma = gamma
        self.env.copy_mutation_rate = cmut
        self.status_var.set("Parameter aktiv")

    def toggle_run(self) -> None:
        if self.running:
            self.pause()
        else:
            self.running = True
            self.play_btn.config(text="Pause")
            self._schedule_loop()

    def pause(self) -> None:
        self.running = False
        self.play_btn.config(text="Start")
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

    def _schedule_loop(self) -> None:
        if not self.running:
            return
        steps = max(1, int(self.speed_var.get()))
        self.step_n(steps)
        self._after_id = self.root.after(40, self._schedule_loop)

    def step_once(self) -> None:
        self.last_active_mask = self.env.step()
        self.step_count += 1
        if isinstance(self.topology, Ring1D):
            colors = self._compute_cell_colors()
            self.kymo_history.append(colors)
        self._record_metrics()

    def step_n(self, count: int) -> None:
        for _ in range(count):
            self.last_active_mask = self.env.step()
            self.step_count += 1
            if isinstance(self.topology, Ring1D):
                self.kymo_history.append(self._compute_cell_colors())
        self._record_metrics()
        self._redraw_all()

    def set_view_mode(self, mode: str) -> None:
        if mode in VIEW_MODES:
            self.view_var.set(mode)
            self._redraw_all()

    def select_cell(self, cell_id: int) -> None:
        if 0 <= cell_id < self.topology.num_cells:
            self.selected_cell = cell_id
            self._redraw_all()

    def _rebuild_canvas_geometry(self) -> None:
        self.canvas.delete("all")
        self.cell_item_ids.clear()
        self.arrow_item_ids.clear()
        self.raster_mode = False
        self.raster_img = None
        self.raster_canvas_id = None
        self.kymo_img = None
        self.kymo_canvas_id = None

        if isinstance(self.topology, HexGrid2D):
            if self.topology.num_cells > RASTER_CELL_THRESHOLD:
                self.raster_mode = True
                self.raster_scale = max(
                    1,
                    min(
                        (self.CANVAS_W - 24) // max(1, self.topology.width),
                        (self.CANVAS_H - 24) // max(1, self.topology.height),
                    ),
                )
                rgb = render_grid_rgb(self.env, self.stack, self.view_var.get())
                ppm, img_w, img_h = build_raster_ppm(
                    rgb, self.raster_scale, self.selected_cell
                )
                self.raster_img = tk.PhotoImage(data=ppm, format="PPM")
                ox = (self.CANVAS_W - img_w) * 0.5
                oy = (self.CANVAS_H - img_h) * 0.5
                self.raster_origin = (ox, oy)
                self.raster_canvas_id = self.canvas.create_image(
                    ox, oy, image=self.raster_img, anchor=tk.NW
                )
                self.cell_centers = np.zeros((0, 2), dtype=np.float64)
            else:
                rad, centers = compute_hex_layout(
                    self.topology.width,
                    self.topology.height,
                    self.CANVAS_W,
                    self.CANVAS_H,
                )
                self.cell_radius = rad
                self.cell_centers = centers
                self.grid_spacing = rad * np.sqrt(3.0)

                angles = np.deg2rad(
                    np.array([30, 90, 150, 210, 270, 330], dtype=np.float64)
                )
                dx = rad * 0.96 * np.cos(angles)
                dy = rad * 0.96 * np.sin(angles)
                for idx in range(self.topology.num_cells):
                    cx, cy = centers[idx]
                    pts: list[float] = []
                    for vx, vy in zip(dx, dy):
                        pts.extend((cx + vx, cy + vy))
                    item = self.canvas.create_polygon(
                        pts, fill="#0b1026", outline="#141d31", width=1
                    )
                    self.cell_item_ids.append(item)
        else:
            rad, centers = compute_ring_layout(
                self.topology.num_cells, self.CANVAS_W, self.CANVAS_H
            )
            self.cell_radius = rad
            self.cell_centers = centers
            for idx in range(self.topology.num_cells):
                cx, cy = centers[idx]
                item = self.canvas.create_oval(
                    cx - rad,
                    cy - rad,
                    cx + rad,
                    cy + rad,
                    fill="#0b1026",
                    outline="#1e293b",
                    width=1,
                )
                self.cell_item_ids.append(item)

            # Kymograph-Bereich in der unteren Hälfte
            kymo_w = min(600, max(128, self.topology.num_cells * 8))
            self.kymo_img = tk.PhotoImage(width=kymo_w, height=self.KYMO_ROWS)
            kx0 = self.CANVAS_W * 0.5
            ky0 = self.CANVAS_H * 0.76
            self.canvas.create_text(
                kx0,
                ky0 - self.KYMO_ROWS - 12,
                text="Raum-Zeit-Kymograph (unten = neu)",
                fill="#94a3b8",
                font=("Consolas", 9),
            )
            self.kymo_canvas_id = self.canvas.create_image(
                kx0, ky0, image=self.kymo_img, anchor=tk.CENTER
            )

    def _compute_cell_colors(self) -> list[str]:
        mode = self.view_var.get()
        n = self.topology.num_cells
        if mode == VIEW_R:
            vmax = max(2.0, float(self.env.R.max()))
            return [value_to_hex_color(float(self.env.R[i]), vmax) for i in range(n)]
        if mode == VIEW_L0:
            return [
                value_to_hex_color(float(self.stack.o[0, i]), 65535.0) for i in range(n)
            ]
        if mode == VIEW_L1:
            return [opcode_to_hex_color(int(self.stack.o[1, i])) for i in range(n)]
        if mode == VIEW_LINEAGE:
            seeds = self.stack.seed_positions
            return [
                lineage_to_hex_color(int(self.env.lineage[i]), seeds)
                for i in range(n)
            ]
        # VIEW_TICKS
        vmax = max(1.0, float(self.env.total_ticks.max()))
        return [
            value_to_hex_color(float(self.env.total_ticks[i]), vmax) for i in range(n)
        ]

    def _redraw_all(self) -> None:
        if self.raster_mode and self.raster_canvas_id is not None:
            rgb = render_grid_rgb(self.env, self.stack, self.view_var.get())
            ppm, _w, _h = build_raster_ppm(
                rgb, self.raster_scale, self.selected_cell
            )
            self.raster_img = tk.PhotoImage(data=ppm, format="PPM")
            self.canvas.itemconfigure(self.raster_canvas_id, image=self.raster_img)
        else:
            colors = self._compute_cell_colors()
            show_active = self.show_active_border_var.get()
            for idx, item in enumerate(self.cell_item_ids):
                if idx == self.selected_cell:
                    outline, width = "#ffffff", 2.5
                elif self.env.last_takeover_mask[idx]:
                    outline, width = "#f43f5e", 2.0
                elif show_active and self.last_active_mask[idx]:
                    outline, width = "#38bdf8", 1.5
                else:
                    outline, width = "#141d31", 1.0
                self.canvas.itemconfigure(
                    item, fill=colors[idx], outline=outline, width=width
                )

            # Pump-Pfeile neu zeichnen (nur für aktive Zellen mit p > 0)
            for item in self.arrow_item_ids:
                self.canvas.delete(item)
            self.arrow_item_ids.clear()

            if self.view_var.get() in (VIEW_R, VIEW_L0):
                self._draw_pump_arrows()

            if isinstance(self.topology, Ring1D) and self.kymo_img is not None:
                self._update_kymograph()

        self._update_metrics_display()
        self._redraw_sparklines()
        self._update_inspector()

    def _draw_pump_arrows(self) -> None:
        deg = self.topology.num_neighbors
        active_idx = np.flatnonzero(self.last_active_mask)
        if active_idx.size == 0 or self.env.p_max <= 0.0:
            return

        is_tri = isinstance(self.topology, HexGrid2D)
        max_dist = self.grid_spacing * 1.18 if is_tri else self.cell_radius * 3.0
        for idx in active_idx:
            o_word = int(self.stack.o[0, idx])
            mode_str, dir_slot, strength = decode_pump_info(
                o_word, deg, self.env.p_max
            )
            if strength <= 0.0:
                continue
            nbr = int(self.topology.neighbors[idx, dir_slot])
            x0, y0 = self.cell_centers[idx]
            x1, y1 = self.cell_centers[nbr]
            dx, dy = x1 - x0, y1 - y0
            dist = float(np.hypot(dx, dy))
            if dist < 1e-6:
                continue

            if dist > max_dist:
                if is_tri:
                    ux, uy = _TRI_UNIT_DIRS[dir_slot]
                    start_off = self.grid_spacing * 0.12
                    end_off = self.grid_spacing * 0.48
                else:
                    ux, uy = dx / dist, dy / dist
                    start_off = 0.0
                    end_off = self.cell_radius * 0.75
                sx, sy = x0 + ux * start_off, y0 + uy * start_off
                ex, ey = x0 + ux * end_off, y0 + uy * end_off
            else:
                ux, uy = dx / dist, dy / dist
                if is_tri:
                    sx, sy = x0 + ux * dist * 0.15, y0 + uy * dist * 0.15
                    ex, ey = x0 + ux * dist * 0.72, y0 + uy * dist * 0.72
                else:
                    sx, sy = x0 + ux * self.cell_radius * 0.25, y0 + uy * self.cell_radius * 0.25
                    ex, ey = x0 + ux * dist * 0.65, y0 + uy * dist * 0.65

            if mode_str == "PULL":
                sx, sy, ex, ey = ex, ey, sx, sy
                color = "#4ade80"
            else:
                color = "#fb923c"

            arrow_id = self.canvas.create_line(
                sx, sy, ex, ey, fill=color, width=1.6, arrow=tk.LAST, arrowshape=(6, 7, 3)
            )
            self.arrow_item_ids.append(arrow_id)

    def _update_kymograph(self) -> None:
        assert self.kymo_img is not None
        n = self.topology.num_cells
        kymo_w = self.kymo_img.width()
        scale_x = max(1, kymo_w // n)
        rows = list(self.kymo_history)
        start_y = self.KYMO_ROWS - len(rows)
        for row_offset, cell_colors in enumerate(rows):
            expanded = []
            for c in cell_colors:
                expanded.extend([c] * scale_x)
            row_str = "{" + " ".join(expanded[:kymo_w]) + "}"
            self.kymo_img.put(row_str, to=(0, start_y + row_offset))

    def _record_metrics(self) -> None:
        h_r = _shannon_entropy_field(self.env.R)
        h_max = float(np.log2(max(2, self.topology.num_cells)))
        self.hist_hr.append(h_r / h_max)
        self.hist_rmax.append(float(self.env.R.max()))
        self.hist_hl0.append(_shannon_entropy_states(self.stack.o[0]))
        self.hist_hl1.append(_shannon_entropy_states(self.stack.o[1]))

    def _update_metrics_display(self) -> None:
        h_r = _shannon_entropy_field(self.env.R)
        r_max = float(self.env.R.max())
        r_var = float(self.env.R.var())
        t_min = int(self.env.total_ticks.min())
        t_avg = float(self.env.total_ticks.mean())
        t_max = int(self.env.total_ticks.max())
        h_l0 = self.hist_hl0[-1] if self.hist_hl0 else 0.0
        h_l1 = self.hist_hl1[-1] if self.hist_hl1 else 0.0
        drift = abs(float(self.env.R.sum()) - self.initial_sum)
        act_pct = 100.0 * float(np.mean(self.last_active_mask))
        n_lineages = int(np.unique(self.env.lineage).size)

        self.metrics_var.set(
            f"Takt: {self.step_count:>6d} | Aktiv: {act_pct:5.1f}%\n"
            f"H(R): {h_r:6.3f} Bit | max(R): {r_max:6.3f}\n"
            f"var(R): {r_var:7.4f} | Drift: {drift:.1e}\n"
            f"Takte min/avg/max: {t_min}/{t_avg:.1f}/{t_max}\n"
            f"H(L0): {h_l0:5.2f} | H(L1): {h_l1:5.2f} | Lin: {n_lineages} | Üb: {self.env.total_takeovers}"
        )

    def _redraw_sparklines(self) -> None:
        self.spark_canvas.delete("all")
        if len(self.hist_hr) < 2:
            return
        w = self.SPARK_W - 8
        h = self.SPARK_H - 8
        n_pts = len(self.hist_hr)

        def draw_series(vals: list[float], vmax: float, color: str) -> None:
            pts: list[float] = []
            scale = max(1e-9, vmax)
            for i, v in enumerate(vals):
                x = 4.0 + (i / max(1, n_pts - 1)) * w
                y = 4.0 + (1.0 - min(1.0, max(0.0, v / scale))) * h
                pts.extend((x, y))
            self.spark_canvas.create_line(pts, fill=color, width=1.5)

        draw_series(list(self.hist_hr), 1.0, "#38bdf8")
        draw_series(list(self.hist_rmax), max(4.0, max(self.hist_rmax)), "#facc15")
        h_state_max = float(np.log2(max(2, self.topology.num_cells)))
        draw_series(list(self.hist_hl0), h_state_max, "#4ade80")
        draw_series(list(self.hist_hl1), h_state_max, "#e879f9")
        for lx, lbl, col in (
            (6, "H(R)", "#38bdf8"),
            (54, "max(R)", "#facc15"),
            (114, "H(L0)", "#4ade80"),
            (170, "H(L1)", "#e879f9"),
        ):
            self.spark_canvas.create_text(
                lx,
                6,
                anchor=tk.NW,
                text=lbl,
                fill=col,
                font=("Consolas", 8, "bold"),
            )

    def _update_inspector(self) -> None:
        cid = self.selected_cell
        coord_str = ""
        if isinstance(self.topology, HexGrid2D):
            col = cid % self.topology.width
            row = cid // self.topology.width
            coord_str = f" (col={col}, row={row})"

        o0 = int(self.stack.o[0, cid])
        o1 = int(self.stack.o[1, cid])
        mode_str, dir_slot, strength = decode_pump_info(
            o0, self.topology.num_neighbors, self.env.p_max
        )
        pc = int(self.stack.pc[cid]) if self.stack.pc is not None else 0
        mod = int(self.stack.mod[cid]) if self.stack.mod is not None else 0
        cond_top = bool(self.stack.cond[-1, cid])

        lines = [
            f"Zelle {cid}{coord_str} | aktiv={bool(self.last_active_mask[cid])}",
            f"R={self.env.R[cid]:.4f} | clock={self.env.clock_acc[cid]:.3f} | Takte={int(self.env.total_ticks[cid])}",
            f"Linie={int(self.env.lineage[cid])} | Übernommen={int(self.env.cell_takeovers[cid])}x",
            f"L0.o=0x{o0:04X} ({mode_str} N{dir_slot} p={strength:.3f})",
            f"L0 Opcode (von L1): {disassemble_instruction(o1)}",
            f"L1.o=0x{o1:04X} | cond={cond_top} | mod={mod} pc={pc}",
        ]
        if self.stack.memory is not None:
            lines.append(f"--- Genom-Speicher L_top Modul {mod} (ROM) ---")
            mem_mod = self.stack.memory[cid, mod]
            for pos in range(self.stack.mod_len):
                marker = "->" if pos == pc else "  "
                word = int(mem_mod[pos])
                lines.append(
                    f"{marker}{pos:02d}: 0x{word:03X} {disassemble_instruction(word)}"
                )

        self.inspector_text.configure(state=tk.NORMAL)
        self.inspector_text.delete("1.0", tk.END)
        self.inspector_text.insert("1.0", "\n".join(lines))
        self.inspector_text.configure(state=tk.DISABLED)

    def _on_canvas_click(self, event: tk.Event) -> None:
        if self.raster_mode and isinstance(self.topology, HexGrid2D):
            ox, oy = self.raster_origin
            s = max(1, self.raster_scale)
            rx = int(event.x - ox)
            ry = int(event.y - oy)
            row = ry // s
            if 0 <= row < self.topology.height:
                half = s // 2
                col = (rx - (half if (row & 1) else 0)) // s
                if 0 <= col < self.topology.width:
                    self.select_cell(row * self.topology.width + col)
            return
        if self.cell_centers.size == 0:
            return
        d2 = (self.cell_centers[:, 0] - event.x) ** 2 + (
            self.cell_centers[:, 1] - event.y
        ) ** 2
        nearest = int(np.argmin(d2))
        if d2[nearest] <= (self.cell_radius * 1.4) ** 2:
            self.select_cell(nearest)


def main() -> None:
    root = tk.Tk()
    ProveNetApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
