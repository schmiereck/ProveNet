"""Experiment 19 (Track A): Bilderkennung (8x8 Ziffern) & Skalierende 2D-Pfadtopologie vs. MLP/CNN."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw

from src.isa import Op, Src, disassemble_instruction, encode_instruction
from src.ladder_tasks import crossover_genomes, lexicase_select, mutate_genome
from src.stack import LayerStack
from src.topology import BatchedTopology, HexGrid2D, Topology

DIGITS_TOPO = HexGrid2D(8, 8)
DIGIT_CLASSES = ("0", "1", "3", "7")


# ---------------------------------------------------------------------------
# Aufgabe A1: 8x8-Ziffernerkennung (0, 1, 3, 7) mit ID- & OOD-Rauschtests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DigitsBatch:
    """Klassenbalancierter Batch aus 8x8-Grauwert-Ziffern."""

    images: np.ndarray   # (B, 8, 8) float64 in [0, 1]
    labels: np.ndarray   # (B,) int64 in {0, 1, 2, 3}
    i_down: np.ndarray   # (B, 64) uint16 in [0, 65535]


def _render_digit_8x8(digit_char: str, rng: np.random.Generator, ood: bool) -> np.ndarray:
    """Rendert prozedural eine jitternde 16x16-Ziffer und skaliert auf 8x8 herunter."""
    img = Image.new("L", (16, 16), 0)
    draw = ImageDraw.Draw(img)

    dx = int(rng.integers(-1, 2))
    dy = int(rng.integers(-1, 2))
    w_line = int(rng.integers(2, 4))
    jitter_w = int(rng.integers(-1, 2))

    if digit_char == "0":
        x0 = 3 + dx
        y0 = 2 + dy
        x1 = 12 + dx + jitter_w
        y1 = 13 + dy
        draw.ellipse((x0, y0, x1, y1), outline=255, width=w_line)
    elif digit_char == "1":
        cx = 8 + dx
        draw.line((cx, 2 + dy, cx, 13 + dy), fill=255, width=w_line)
        draw.line((cx - 3, 5 + dy, cx, 2 + dy), fill=255, width=max(2, w_line - 1))
        if rng.random() < 0.7:
            draw.line((cx - 2, 13 + dy, cx + 2, 13 + dy), fill=255, width=2)
    elif digit_char == "3":
        x_l = 4 + dx
        x_r = 12 + dx
        y_t = 3 + dy
        y_m = 7 + dy
        y_b = 12 + dy
        draw.line((x_l, y_t, x_r - 1, y_t), fill=255, width=w_line)
        draw.line((x_r - 1, y_t, x_r, y_m), fill=255, width=w_line)
        draw.line((x_l + 2, y_m, x_r - 1, y_m), fill=255, width=w_line)
        draw.line((x_r - 1, y_m, x_r, y_b), fill=255, width=w_line)
        draw.line((x_l, y_b, x_r - 1, y_b), fill=255, width=w_line)
    elif digit_char == "7":
        x_l = 3 + dx
        x_r = 12 + dx
        y_t = 3 + dy
        y_b = 13 + dy
        draw.line((x_l, y_t, x_r, y_t), fill=255, width=w_line)
        draw.line((x_r, y_t, 5 + dx + jitter_w, y_b), fill=255, width=w_line)
    else:
        raise ValueError(f"Unsupported digit {digit_char!r}")

    small = img.resize((8, 8), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float64) / 255.0

    if not ood:
        arr = arr + rng.normal(0.0, 0.04, size=arr.shape)
        flip_mask = rng.random(arr.shape) < 0.02
        arr = np.where(flip_mask, (rng.random(arr.shape) < 0.5).astype(np.float64), arr)
    else:
        # OOD: Kontrastverlust (0.65) + 10% Salt-&-Pepper-Pixelausfaelle
        arr = (arr - 0.5) * 0.65 + 0.5
        flip_mask = rng.random(arr.shape) < 0.10
        salt = (rng.random(arr.shape) < 0.5).astype(np.float64)
        arr = np.where(flip_mask, salt, arr)

    arr = np.clip(arr, 0.0, 1.0)
    return arr


def sample_digits_batch(
    batch_size: int,
    rng: np.random.Generator,
    ood: bool = False,
) -> DigitsBatch:
    """Erzeugt einen balancierten 8x8-Ziffern-Batch fuer ID oder OOD-Rauschen."""
    b = int(batch_size)
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    labels = np.arange(b, dtype=np.int64) % len(DIGIT_CLASSES)
    rng.shuffle(labels)

    imgs = np.empty((b, 8, 8), dtype=np.float64)
    for i in range(b):
        imgs[i] = _render_digit_8x8(DIGIT_CLASSES[int(labels[i])], rng, ood=ood)

    i_down = np.round(imgs.reshape(b, 64) * 65535.0).astype(np.uint16)
    return DigitsBatch(images=imgs, labels=labels, i_down=i_down)


def decode_digits_nibbles(l0_o: np.ndarray) -> np.ndarray:
    """Globales 4-Nibble-Pooling ueber alle 64 Zellen (translationsinvariant)."""
    # l0_o: (B, 64) uint16 -> (B, 4) float64
    scores = np.empty((l0_o.shape[0], 4), dtype=np.float64)
    for c in range(4):
        scores[:, c] = ((l0_o >> np.uint16(4 * c)) & np.uint16(0xF)).sum(axis=1)
    return scores


# ---------------------------------------------------------------------------
# Aufgabe A2: Skalierende 2D-Pfad-Konnektivitaet auf HexGrid2D (Minsky-Papert)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TopoReachBatch:
    """Batch aus 2D-Hex-Labyrinthen mit Source, Target, Waenden und Sehnenfrei-Pfad."""

    width: int
    height: int
    grid_codes: np.ndarray  # (B, H, W) int8: 0=Wall, 1=Path, 2=Source, 3=Target
    src_idx: np.ndarray     # (B,) int64 Zellindex
    dst_idx: np.ndarray     # (B,) int64 Zellindex
    labels: np.ndarray      # (B,) int64 in {0, 1}
    i_down: np.ndarray      # (B, H*W) uint16: 0x0000, 0x7FFF, 0xFFFF
    nn_inputs: np.ndarray   # (B, 3, H, W) float64: [walkable, is_source, is_target]


def hex_bfs_reachable(
    walkable: np.ndarray,
    src_idx: int,
    dst_idx: int,
    neighbors: np.ndarray,
) -> bool:
    """Exakter BFS-Erreichbarkeitstest auf der 6er-Hex-Nachbarschaft."""
    if not walkable[src_idx] or not walkable[dst_idx]:
        return False
    if src_idx == dst_idx:
        return True
    visited = np.zeros(walkable.shape[0], dtype=bool)
    visited[src_idx] = True
    q = deque([int(src_idx)])
    while q:
        cur = q.popleft()
        for nb in neighbors[cur]:
            ni = int(nb)
            if ni == dst_idx:
                return True
            if walkable[ni] and not visited[ni]:
                visited[ni] = True
                q.append(ni)
    return False


def _is_interior(cell: int, width: int, height: int) -> bool:
    r, c = divmod(cell, width)
    return 1 <= r <= height - 2 and 1 <= c <= width - 2


def _build_chordless_hex_path(
    topo: HexGrid2D,
    target_len: int,
    rng: np.random.Generator,
) -> list[int] | None:
    """Erzeugt einen sehnenfreien Hex-Pfad im nicht-periodischen Innenraum."""
    w, h = topo.width, topo.height
    interiors = [
        r * w + c for r in range(1, h - 1) for c in range(1, w - 1)
    ]
    start = int(interiors[int(rng.integers(0, len(interiors)))])
    path = [start]
    in_path = {start}

    for _ in range(target_len):
        cur = path[-1]
        cands = []
        for nb in topo.neighbors[cur]:
            ni = int(nb)
            if ni in in_path or not _is_interior(ni, w, h):
                continue
            # Darf in der Hex-Nachbarschaft nur exakt cur als Pfad-Nachbarn beruehren
            adj_count = sum(1 for x in topo.neighbors[ni] if int(x) in in_path)
            if adj_count == 1:
                cands.append(ni)
        if not cands:
            break
        nxt = int(cands[int(rng.integers(0, len(cands)))])
        path.append(nxt)
        in_path.add(nxt)

    if len(path) - 1 < max(3, target_len - 1):
        return None
    return path


def sample_topo_reach_batch(
    batch_size: int,
    width: int,
    height: int,
    rng: np.random.Generator,
    len_range: tuple[int, int] | None = None,
) -> TopoReachBatch:
    """Erzeugt einen balancierten, BFS-verifizierten Hex-Konnektivitaets-Batch."""
    b = int(batch_size)
    topo = HexGrid2D(width, height)
    n_cells = topo.num_cells
    if len_range is None:
        if width <= 6:
            len_range = (4, 6)
        elif width <= 10:
            len_range = (8, 14)
        else:
            len_range = (14, 24)

    interiors = [
        r * width + c for r in range(1, height - 1) for c in range(1, width - 1)
    ]

    labels = np.arange(b, dtype=np.int64) % 2
    rng.shuffle(labels)

    grid_codes = np.zeros((b, height, width), dtype=np.int8)
    src_arr = np.empty(b, dtype=np.int64)
    dst_arr = np.empty(b, dtype=np.int64)
    i_down = np.zeros((b, n_cells), dtype=np.uint16)
    nn_inputs = np.zeros((b, 3, height, width), dtype=np.float64)

    for i in range(b):
        lbl = int(labels[i])
        want_len = int(rng.integers(len_range[0], len_range[1] + 1))

        path: list[int] | None = None
        for _attempt in range(250):
            cand = _build_chordless_hex_path(topo, want_len, rng)
            if cand is not None and len(cand) >= 4:
                path = cand
                break
        if path is None:
            # Deterministischer Schlangen-Fallback im Innenraum
            path = []
            for rr in range(1, height - 1, 2):
                cols = range(1, width - 1) if ((rr // 2) % 2 == 0) else range(width - 2, 0, -1)
                for cc in cols:
                    path.append(rr * width + cc)
                    if len(path) > want_len:
                        break
                if len(path) > want_len:
                    break

        src = path[0]
        dst = path[-1]
        walkable = np.zeros(n_cells, dtype=bool)
        for p in path:
            walkable[p] = True

        # Sackgasse an Pfadanfang haengen (nie nahe Pfadmitte/Ende)
        dead_candidates = [
            int(nb)
            for nb in topo.neighbors[path[1]]
            if _is_interior(int(nb), width, height)
            and not walkable[int(nb)]
            and sum(1 for x in topo.neighbors[int(nb)] if walkable[int(x)]) == 1
        ]
        if dead_candidates:
            d_cell = int(dead_candidates[int(rng.integers(0, len(dead_candidates)))])
            walkable[d_cell] = True

        if lbl == 1:
            # 1 isolierter Distraktor fuer exakt balancierte Pixelzahl
            iso_cands = [
                c
                for c in interiors
                if not walkable[c] and not any(walkable[int(nb)] for nb in topo.neighbors[c])
            ]
            if iso_cands:
                walkable[int(iso_cands[int(rng.integers(0, len(iso_cands)))])] = True
            assert hex_bfs_reachable(walkable, src, dst, topo.neighbors)
        else:
            # Trenne genau in Pfadmitte + 1 isolierter Distraktor (gleiche Pixelzahl!)
            cut_idx = len(path) // 2
            walkable[path[cut_idx]] = False
            iso_cands = [
                c
                for c in interiors
                if not walkable[c]
                and c != path[cut_idx]
                and not any(walkable[int(nb)] for nb in topo.neighbors[c])
            ]
            # Zwei Distraktoren kompensieren die fehlende Luecke + entsprechen dem lbl==1-Distraktor
            for _k in range(2):
                if iso_cands:
                    pick = int(iso_cands[int(rng.integers(0, len(iso_cands)))])
                    walkable[pick] = True
                    iso_cands = [
                        c
                        for c in iso_cands
                        if c != pick and not any(walkable[int(nb)] for nb in topo.neighbors[c])
                    ]
            if hex_bfs_reachable(walkable, src, dst, topo.neighbors):
                raise RuntimeError("Path cut failed to disconnect source from target")

        src_arr[i] = src
        dst_arr[i] = dst

        codes_flat = np.zeros(n_cells, dtype=np.int8)
        codes_flat[walkable] = 1
        codes_flat[src] = 2
        codes_flat[dst] = 3
        grid_codes[i] = codes_flat.reshape(height, width)

        down_row = np.zeros(n_cells, dtype=np.uint16)
        down_row[walkable] = np.uint16(0x7FFF)
        down_row[src] = np.uint16(0xFFFF)
        i_down[i] = down_row

        nn_inputs[i, 0] = walkable.astype(np.float64).reshape(height, width)
        nn_inputs[i, 1, src // width, src % width] = 1.0
        nn_inputs[i, 2, dst // width, dst % width] = 1.0

    return TopoReachBatch(
        width=width,
        height=height,
        grid_codes=grid_codes,
        src_idx=src_arr,
        dst_idx=dst_arr,
        labels=labels,
        i_down=i_down,
        nn_inputs=nn_inputs,
    )


def build_topo_wave_cert_genome(num_mods: int = 1, mod_len: int = 16) -> np.ndarray:
    """Erzeugt den 14-Befehle-Hex-Wellenausbreiter (21.0 B aktiv / 24 B ROM).

    Pro PC-Zyklus:
      0: COND_NZ(down)       -> True fuer Path/Source, False fuer Wall (0)
      1: OR(o, down)         -> setzt Bit 15 auf Source (0xFFFF), behaelt Bit 15 auf Path
      2..13: je N0..N5 -> OR(o, Nk) gefolgt von SELECT(o, down) (loescht Leck auf Waenden)
    """
    if mod_len < 14:
        raise ValueError(f"mod_len must be >= 14, got {mod_len}")
    g = np.zeros((num_mods, mod_len), dtype=np.uint16)
    prog = [
        encode_instruction(Op.COND_NZ, Src.DOWN, 0, Src.O, 0),
        encode_instruction(Op.OR, Src.O, 0, Src.DOWN, 0),
    ]
    for nb_src in (Src.N0, Src.N1, Src.N2, Src.N3, Src.N4, Src.N5):
        prog.append(encode_instruction(Op.OR, Src.O, 0, nb_src, 0))
        prog.append(encode_instruction(Op.SELECT, Src.O, 0, Src.DOWN, 0))
    g[0, : len(prog)] = np.asarray(prog, dtype=np.uint16)
    return g


# ---------------------------------------------------------------------------
# NumPy CNN / MLP Baselines mit exaktem Backprop + Adam
# ---------------------------------------------------------------------------


def _softmax_ce_loss_and_grad(
    logits: np.ndarray, labels: np.ndarray
) -> tuple[float, np.ndarray, float]:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    b = logits.shape[0]
    p_true = np.clip(probs[np.arange(b), labels], 1e-12, 1.0)
    loss = float(-np.mean(np.log(p_true)))
    dlogits = probs.copy()
    dlogits[np.arange(b), labels] -= 1.0
    dlogits /= float(b)
    acc = float(np.mean(np.argmax(logits, axis=1) == labels))
    return loss, dlogits, acc


class _Conv2d3x3:
    """Vektorisierter 3x3-Conv2D (padding=1, stride=1) mit exaktem Backprop."""

    def __init__(self, in_ch: int, out_ch: int, rng: np.random.Generator) -> None:
        scale = np.sqrt(2.0 / (in_ch * 9.0))
        self.w = (rng.normal(0.0, scale, size=(out_ch, in_ch, 3, 3))).astype(np.float64)
        self.b = np.zeros(out_ch, dtype=np.float64)
        self._cols: np.ndarray | None = None

    def params_list(self) -> list[np.ndarray]:
        return [self.w, self.b]

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_pad = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
        cols = sliding_window_view(x_pad, (3, 3), axis=(2, 3))
        self._cols = cols
        out = np.einsum("bihwkl,oikl->bohw", cols, self.w, optimize=True)
        return out + self.b[None, :, None, None]

    def backward(self, dy: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        assert self._cols is not None
        db = np.sum(dy, axis=(0, 2, 3))
        dw = np.einsum("bohw,bihwkl->oikl", dy, self._cols, optimize=True)
        dy_pad = np.pad(dy, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
        dy_cols = sliding_window_view(dy_pad, (3, 3), axis=(2, 3))
        dx = np.einsum(
            "bohwkl,oikl->bihw", dy_cols, self.w[:, :, ::-1, ::-1], optimize=True
        )
        return dx, [dw, db]


class _LinearLayer:
    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        scale = np.sqrt(2.0 / max(1, in_dim))
        self.w = (rng.normal(0.0, scale, size=(in_dim, out_dim))).astype(np.float64)
        self.b = np.zeros(out_dim, dtype=np.float64)
        self._x: np.ndarray | None = None

    def params_list(self) -> list[np.ndarray]:
        return [self.w, self.b]

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.w + self.b[None, :]

    def backward(self, dy: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        assert self._x is not None
        dw = self._x.T @ dy
        db = np.sum(dy, axis=0)
        dx = dy @ self.w.T
        return dx, [dw, db]


class _AdamOptimizer:
    def __init__(self, params: list[np.ndarray], lr: float = 3e-3, wd: float = 1e-4) -> None:
        self.params = params
        self.lr = float(lr)
        self.wd = float(wd)
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr_t = self.lr * np.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for idx, (p, g) in enumerate(zip(self.params, grads)):
            grad = g + self.wd * p
            self.m[idx] = b1 * self.m[idx] + (1.0 - b1) * grad
            self.v[idx] = b2 * self.v[idx] + (1.0 - b2) * (grad * grad)
            p -= lr_t * self.m[idx] / (np.sqrt(self.v[idx]) + eps)


class VisionMLPBaseline:
    """MLP (1 oder 2 Schichten) auf geflatteten Bildkanaelen."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int | None,
        out_dim: int,
        name: str,
        rng: np.random.Generator,
    ) -> None:
        self.name = name
        self.layers: list[_LinearLayer] = []
        if hidden_dim is None:
            self.layers.append(_LinearLayer(in_dim, out_dim, rng))
        else:
            self.layers.append(_LinearLayer(in_dim, hidden_dim, rng))
            self.layers.append(_LinearLayer(hidden_dim, out_dim, rng))
        self._relu_masks: list[np.ndarray] = []

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for lyr in self.layers for p in lyr.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def params_list(self) -> list[np.ndarray]:
        return [p for lyr in self.layers for p in lyr.params_list()]

    def forward(self, x_img: np.ndarray) -> np.ndarray:
        h = x_img.reshape(x_img.shape[0], -1)
        self._relu_masks = []
        for idx, lyr in enumerate(self.layers):
            h = lyr.forward(h)
            if idx < len(self.layers) - 1:
                mask = h > 0.0
                self._relu_masks.append(mask)
                h = h * mask
        return h

    def backward(self, dlogits: np.ndarray) -> list[np.ndarray]:
        dh = dlogits
        grads_rev: list[list[np.ndarray]] = []
        for idx in range(len(self.layers) - 1, -1, -1):
            if idx < len(self.layers) - 1:
                dh = dh * self._relu_masks[idx]
            dh, g_lyr = self.layers[idx].backward(dh)
            grads_rev.append(g_lyr)
        grads: list[np.ndarray] = []
        for g_lyr in reversed(grads_rev):
            grads.extend(g_lyr)
        return grads

    def predict(self, x_img: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(x_img), axis=1)


class VisionCNNBaseline:
    """Aufloesungsunabhaengiges 2D-CNN (N x Conv3x3+ReLU -> Readout -> Linear)."""

    def __init__(
        self,
        in_ch: int,
        channels: Sequence[int],
        out_dim: int,
        readout_mode: str,
        name: str,
        rng: np.random.Generator,
    ) -> None:
        self.name = name
        self.readout_mode = readout_mode  # "global_avg" oder "target_plus_avg"
        self.convs: list[_Conv2d3x3] = []
        c_prev = int(in_ch)
        for c_out in channels:
            self.convs.append(_Conv2d3x3(c_prev, int(c_out), rng))
            c_prev = int(c_out)
        head_in = c_prev if readout_mode == "global_avg" else 2 * c_prev
        self.head = _LinearLayer(head_in, out_dim, rng)

        self._relu_masks: list[np.ndarray] = []
        self._feat_shape: tuple[int, int, int, int] | None = None
        self._dst_rc: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for p in self.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def params_list(self) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for conv in self.convs:
            out.extend(conv.params_list())
        out.extend(self.head.params_list())
        return out

    def forward(self, x: np.ndarray, dst_idx: np.ndarray | None = None) -> np.ndarray:
        h = x
        self._relu_masks = []
        for conv in self.convs:
            h = conv.forward(h)
            mask = h > 0.0
            self._relu_masks.append(mask)
            h = h * mask
        self._feat_shape = h.shape
        g_avg = np.mean(h, axis=(2, 3))
        if self.readout_mode == "global_avg":
            feat = g_avg
            self._dst_rc = None
        else:
            assert dst_idx is not None
            _, _, height, width = h.shape
            b_idx = np.arange(h.shape[0], dtype=np.intp)
            dst_r = (dst_idx // width).astype(np.intp)
            dst_c = (dst_idx % width).astype(np.intp)
            self._dst_rc = (dst_r, dst_c)
            t_feat = h[b_idx, :, dst_r, dst_c]
            feat = np.concatenate((t_feat, g_avg), axis=1)
        return self.head.forward(feat)

    def backward(self, dlogits: np.ndarray) -> list[np.ndarray]:
        assert self._feat_shape is not None
        dfeat, g_head = self.head.backward(dlogits)
        b_sz, c_sz, height, width = self._feat_shape
        dh = np.zeros((b_sz, c_sz, height, width), dtype=np.float64)
        inv_hw = 1.0 / float(height * width)

        if self.readout_mode == "global_avg":
            dh += dfeat[:, :, None, None] * inv_hw
        else:
            assert self._dst_rc is not None
            dt = dfeat[:, :c_sz]
            dg = dfeat[:, c_sz:]
            dh += dg[:, :, None, None] * inv_hw
            b_idx = np.arange(b_sz, dtype=np.intp)
            dst_r, dst_c = self._dst_rc
            dh[b_idx, :, dst_r, dst_c] += dt

        conv_grads_rev: list[list[np.ndarray]] = []
        for idx in range(len(self.convs) - 1, -1, -1):
            dh = dh * self._relu_masks[idx]
            dh, g_c = self.convs[idx].backward(dh)
            conv_grads_rev.append(g_c)

        grads: list[np.ndarray] = []
        for g_c in reversed(conv_grads_rev):
            grads.extend(g_c)
        grads.extend(g_head)
        return grads

    def predict(self, x: np.ndarray, dst_idx: np.ndarray | None = None) -> np.ndarray:
        return np.argmax(self.forward(x, dst_idx=dst_idx), axis=1)


def train_vision_nn(
    model: VisionMLPBaseline | VisionCNNBaseline,
    x_train: np.ndarray,
    y_train: np.ndarray,
    dst_train: np.ndarray | None = None,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 4e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Trainiert eine NumPy-MLP/CNN-Baseline mit Mini-Batch-Adam."""
    rng = np.random.default_rng(seed)
    opt = _AdamOptimizer(model.params_list(), lr=lr, wd=1e-4)
    n = x_train.shape[0]
    last_loss, last_acc = 0.0, 0.0

    for _ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            if isinstance(model, VisionCNNBaseline):
                db = None if dst_train is None else dst_train[idx]
                logits = model.forward(xb, dst_idx=db)
            else:
                logits = model.forward(xb)
            loss, dlogits, acc = _softmax_ce_loss_and_grad(logits, yb)
            grads = model.backward(dlogits)
            opt.step(grads)
            last_loss, last_acc = loss, acc
    return {"train_loss": float(last_loss), "train_batch_acc": float(last_acc)}


# ---------------------------------------------------------------------------
# ProveNet Vision-Evaluator, Evolution & Verlustfreies Pruning
# ---------------------------------------------------------------------------


class PopulationVisionEvaluator:
    """Vektorisierter Batch-Evaluator fuer Populationen auf 2D-Bildaufgaben."""

    def __init__(
        self,
        base_topo: Topology,
        task: str,
        pop_size: int,
        batch_size: int,
        num_layers: int = 1,
        num_mods: int = 1,
        mod_len: int = 16,
    ) -> None:
        if task not in ("digits_8x8", "topo_reach"):
            raise ValueError(f"Unknown vision task {task!r}")
        self.base_topo = base_topo
        self.task = task
        self.pop_size = int(pop_size)
        self.batch_size = int(batch_size)
        self.num_layers = int(num_layers)
        self.num_mods = int(num_mods)
        self.mod_len = int(mod_len)
        self.base_cells = base_topo.num_cells

        total_inst = self.pop_size * self.batch_size
        self.btopo = BatchedTopology(base_topo, total_inst)
        self.stack = LayerStack(
            topology=self.btopo,
            num_layers=self.num_layers,
            autonomous_top=True,
            num_mods=self.num_mods,
            mod_len=self.mod_len,
            init_mode="zero",
            rng=np.random.default_rng(0),
        )

    def evaluate(
        self,
        genomes: np.ndarray,
        i_down_batch: np.ndarray,
        labels: np.ndarray,
        ticks: int,
        dst_idx: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gibt `(fitness[Pop], sample_scores[Pop, Batch])` zurueck."""
        g = np.asarray(genomes, dtype=np.uint16) & np.uint16(0x0FFF)
        p, b, c = self.pop_size, self.batch_size, self.base_cells
        m, l = self.num_mods, self.mod_len

        assert self.stack.memory is not None
        assert self.stack.pc is not None and self.stack.mod is not None
        if g.ndim == 3:
            g_exp = np.broadcast_to(g[:, None, :, :], (p, b, m, l)).reshape(p * b, m, l)
            mem = np.repeat(g_exp[:, None, :, :], c, axis=1).reshape(p * b * c, m, l)
        elif g.ndim == 4:
            g_exp = np.broadcast_to(g[:, None, :, :, :], (p, b, c, m, l)).reshape(
                p * b * c, m, l
            )
            mem = g_exp.copy()
        else:
            raise ValueError(f"Unexpected genomes shape {g.shape}")

        self.stack.memory[:] = mem
        self.stack.o.fill(0)
        self.stack.cond.fill(False)
        self.stack.pc.fill(0)
        self.stack.mod.fill(0)

        down_tile = np.tile(np.asarray(i_down_batch, dtype=np.uint16), (p, 1)).ravel()
        for _ in range(ticks):
            self.stack.step(i_down_bottom=down_tile)

        l0 = self.stack.o[0].reshape(p * b, c)
        y_tile = np.tile(labels, p)

        if self.task == "digits_8x8":
            scores = decode_digits_nibbles(l0)
            preds = np.argmax(scores, axis=1)
            correct = (preds == y_tile).astype(np.float64)
            shifted = (scores - np.max(scores, axis=1, keepdims=True)) / 48.0
            exps = np.exp(shifted)
            probs = exps / np.sum(exps, axis=1, keepdims=True)
            p_true = probs[np.arange(p * b), y_tile]
            sample_flat = 0.85 * correct + 0.15 * p_true
        else:
            assert dst_idx is not None
            dst_tile = np.tile(dst_idx.astype(np.intp), p)
            bits = ((l0[np.arange(p * b), dst_tile] >> np.uint16(15)) & np.uint16(1)).astype(
                np.int64
            )
            sample_flat = (bits == y_tile).astype(np.float64)

        sample_scores = sample_flat.reshape(p, b)
        fitness = sample_scores.mean(axis=1)
        return fitness, sample_scores


def evaluate_vision_genome(
    genome: np.ndarray,
    topo: Topology,
    task: str,
    i_down_batch: np.ndarray,
    labels: np.ndarray,
    ticks: int,
    num_layers: int = 1,
    dst_idx: np.ndarray | None = None,
) -> dict[str, float | np.ndarray]:
    """Evaluiert ein einzelnes ProveNet-Vision-Genom deterministisch."""
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    m, l = g.shape[-2], g.shape[-1]
    ev = PopulationVisionEvaluator(
        base_topo=topo,
        task=task,
        pop_size=1,
        batch_size=i_down_batch.shape[0],
        num_layers=num_layers,
        num_mods=m,
        mod_len=l,
    )
    ev.evaluate(g[None, ...], i_down_batch, labels, ticks=ticks, dst_idx=dst_idx)
    l0 = ev.stack.o[0].reshape(i_down_batch.shape[0], topo.num_cells)

    if task == "digits_8x8":
        preds = np.argmax(decode_digits_nibbles(l0), axis=1)
    else:
        assert dst_idx is not None
        preds = (
            (l0[np.arange(i_down_batch.shape[0]), dst_idx.astype(np.intp)] >> np.uint16(15))
            & np.uint16(1)
        ).astype(np.int64)
    acc = float(np.mean(preds == labels))
    return {"acc": acc, "preds": preds, "l0_o": l0}


def rollout_topo_wave_trace(
    genome: np.ndarray,
    topo: HexGrid2D,
    i_down_single: np.ndarray,
    ticks: int,
    num_layers: int = 1,
) -> np.ndarray:
    """Protokolliert `(ticks+1, num_cells)` Ausgaben `L0.o` fuer eine 2D-Wellen-Animation."""
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    m, l = g.shape[-2], g.shape[-1]
    if g.ndim == 2:
        st = LayerStack(
            topo, num_layers=num_layers, autonomous_top=True, num_mods=m, mod_len=l,
            init_mode="zero", shared_genome=g,
        )
    else:
        st = LayerStack(
            topo, num_layers=num_layers, autonomous_top=True, num_mods=m, mod_len=l,
            init_mode="zero",
        )
        assert st.memory is not None
        st.memory[:] = g
    hist = np.zeros((ticks + 1, topo.num_cells), dtype=np.uint16)
    hist[0] = st.o[0]
    down = np.asarray(i_down_single, dtype=np.uint16)
    for t in range(ticks):
        st.step(i_down_bottom=down)
        hist[t + 1] = st.o[0]
    return hist


def prune_vision_genome_exact(
    genome: np.ndarray,
    topo: Topology,
    task: str,
    i_down_batch: np.ndarray,
    labels: np.ndarray,
    ticks: int,
    num_layers: int = 1,
    dst_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Ersetzt alle ROM-Wörter durch NOP, die keine Vorhersage auf dem Batch verändern."""
    cur = (np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)).copy()
    ref_preds = evaluate_vision_genome(
        cur, topo, task, i_down_batch, labels, ticks, num_layers=num_layers, dst_idx=dst_idx
    )["preds"]
    assert isinstance(ref_preds, np.ndarray)

    it = np.ndindex(cur.shape)
    for idx in it:
        if cur[idx] == 0:
            continue
        old = cur[idx]
        cur[idx] = 0
        test_preds = evaluate_vision_genome(
            cur, topo, task, i_down_batch, labels, ticks, num_layers=num_layers, dst_idx=dst_idx
        )["preds"]
        assert isinstance(test_preds, np.ndarray)
        if not np.array_equal(test_preds, ref_preds):
            cur[idx] = old
    return cur


def count_active_instructions(genome: np.ndarray) -> int:
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    return int(np.count_nonzero(g))


def format_vision_rom(genome: np.ndarray, max_lines: int = 24) -> str:
    """Formatiert ein Vision-ROM kompakt (homogen 2D oder heterogen 3D)."""
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    lines: list[str] = []
    if g.ndim == 2:
        for m in range(g.shape[0]):
            parts = [
                f"pc{p}={disassemble_instruction(int(g[m, p]))}"
                for p in range(g.shape[1])
                if g[m, p] != 0
            ]
            lines.append(f"mod{m}: " + (", ".join(parts) if parts else "(all NOP)"))
    else:
        for c in range(g.shape[0]):
            c_parts: list[str] = []
            for m in range(g.shape[1]):
                for p in range(g.shape[2]):
                    if g[c, m, p] != 0:
                        c_parts.append(f"m{m}.pc{p}={disassemble_instruction(int(g[c, m, p]))}")
            if c_parts:
                lines.append(f"cell{c}: " + ", ".join(c_parts))
                if len(lines) >= max_lines:
                    lines.append("... (gekuerzt)")
                    break
    return "\n".join(lines)


def evolve_vision_genome(
    task: str,
    topo: Topology,
    homogeneous: bool = True,
    num_layers: int = 1,
    num_mods: int = 1,
    mod_len: int = 16,
    pop_size: int = 48,
    generations: int = 100,
    batch_size: int = 64,
    ticks: int = 8,
    seed: int = 42,
    val_batch: DigitsBatch | TopoReachBatch | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evolviert ein ProveNet-Vision-Genom mittels Rolling Batches + Lexicase Selection."""
    rng = np.random.default_rng(seed)
    c = topo.num_cells
    shape = (pop_size, num_mods, mod_len) if homogeneous else (pop_size, c, num_mods, mod_len)
    pop = rng.integers(0, 4096, size=shape, dtype=np.uint16)

    ev = PopulationVisionEvaluator(
        base_topo=topo,
        task=task,
        pop_size=pop_size,
        batch_size=batch_size,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
    )

    best_genome = pop[0].copy()
    best_val_acc = -1.0

    if val_batch is None:
        if task == "digits_8x8":
            val_batch = sample_digits_batch(160, np.random.default_rng(seed + 1000))
        else:
            assert isinstance(topo, HexGrid2D)
            val_batch = sample_topo_reach_batch(
                160, topo.width, topo.height, np.random.default_rng(seed + 1000)
            )

    for gen in range(1, generations + 1):
        if task == "digits_8x8":
            tr = sample_digits_batch(batch_size, rng, ood=False)
            dst_tr = None
        else:
            assert isinstance(topo, HexGrid2D)
            tr = sample_topo_reach_batch(batch_size, topo.width, topo.height, rng)
            dst_tr = tr.dst_idx

        fit, sample_scores = ev.evaluate(
            pop, tr.i_down, tr.labels, ticks=ticks, dst_idx=dst_tr
        )

        # Regelmaessiger Val-Check der Top-4 Kandidaten
        if gen == 1 or gen % 10 == 0 or gen == generations:
            top_k = np.argsort(fit)[::-1][:4]
            for cand_i in top_k:
                dst_v = val_batch.dst_idx if isinstance(val_batch, TopoReachBatch) else None
                res_v = evaluate_vision_genome(
                    pop[cand_i], topo, task, val_batch.i_down, val_batch.labels,
                    ticks=ticks, num_layers=num_layers, dst_idx=dst_v,
                )
                acc_v = float(res_v["acc"])
                if acc_v > best_val_acc:
                    best_val_acc = acc_v
                    best_genome = pop[cand_i].copy()

        # Elitismus + Lexicase-Selection
        elite_n = max(2, pop_size // 12)
        elites = np.argsort(fit)[::-1][:elite_n]
        next_pop = np.empty_like(pop)
        for e_i, idx in enumerate(elites):
            next_pop[e_i] = pop[idx].copy()

        correct_bool = sample_scores >= 0.85
        parents = lexicase_select(correct_bool, pop_size - elite_n, rng)
        for k in range(elite_n, pop_size):
            p1 = pop[int(parents[k - elite_n])]
            if rng.random() < 0.6:
                p2 = pop[int(rng.integers(0, pop_size))]
                child = crossover_genomes(p1, p2, rng)
            else:
                child = p1.copy()
            child = mutate_genome(child, rng)
            next_pop[k] = child
        pop = next_pop

    return best_genome, {"best_val_acc": best_val_acc}
