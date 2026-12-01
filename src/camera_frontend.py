"""Real-Pixel Kamera-Frontend für ProveNet: Odd-r Hex-Retina, Saliency & Real-Pixel Benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.topology import HexGrid2D


@dataclass
class HexRetinaConfig:
    """Konfiguration der Odd-r Hex-Retina Vorverarbeitung."""

    height: int = 12
    width: int = 12
    mode: str = "motion"  # "bright" | "color_red" | "color_blue" | "color_green" | "motion" | "auto_salient"
    extraction: str = "peak_skeleton"  # "peak_skeleton" | "raw_threshold"
    sensitivity: float = 0.55  # [0.0 .. 1.0], höher -> selektiverer Schwellwert
    min_response: float = 18.0
    margin_cells: int = 1


class HexRetinaFrontend:
    """Wandelt beliebige RGB-/BGR-/Graustufen-Kamerabilder in `uint16` Hex-Sensorwörter um."""

    def __init__(self, config: HexRetinaConfig | None = None) -> None:
        self.cfg = HexRetinaConfig() if config is None else config
        self.topo = HexGrid2D(self.cfg.width, self.cfg.height)
        self.h = int(self.cfg.height)
        self.w = int(self.cfg.width)
        self.n_cells = self.h * self.w

        # Normierte Odd-r Zellzentren (u, v) in [0, 1]^2 passend zu HexGrid2D
        rr, cc = np.meshgrid(np.arange(self.h), np.arange(self.w), indexing="ij")
        self.centers_u = ((cc.astype(np.float32) + 0.5 + 0.5 * (rr & 1)) / (float(self.w) + 0.5)).ravel()
        self.centers_v = ((rr.astype(np.float32) + 0.5) / float(self.h)).ravel()

        self._voronoi_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._bg_ema: np.ndarray | None = None

    def reset_motion_state(self) -> None:
        """Setzt den zeitlichen Bewegungs-Hintergrund zurück."""
        self._bg_ema = None

    def _get_voronoi_lut(self, img_h: int, img_w: int) -> tuple[np.ndarray, np.ndarray]:
        key = (int(img_h), int(img_w))
        cached = self._voronoi_cache.get(key)
        if cached is not None:
            return cached

        py = (np.arange(img_h, dtype=np.float32) + 0.5) / float(img_h)
        px = (np.arange(img_w, dtype=np.float32) + 0.5) / float(img_w)
        # Geometrisch korrekte Skalierung (Aspect-gewichtet entlang u/v)
        scale_x = float(self.w) + 0.5
        scale_y = float(self.h) * (np.sqrt(3.0) * 0.5)
        gy, gx = np.meshgrid(py * scale_y, px * scale_x, indexing="ij")
        cu = self.centers_u * scale_x
        cv_ = self.centers_v * scale_y

        dx = gx.ravel()[:, None] - cu[None, :]
        dy = gy.ravel()[:, None] - cv_[None, :]
        nearest = np.argmin(dx * dx + dy * dy, axis=1).astype(np.int32)
        counts = np.maximum(np.bincount(nearest, minlength=self.n_cells).astype(np.float32), 1.0)
        self._voronoi_cache[key] = (nearest, counts)
        return nearest, counts

    def compute_saliency_map(
        self,
        frame: np.ndarray,
        mode: str | None = None,
        color_order: str = "bgr",
    ) -> np.ndarray:
        """Extrahiert eine 2D-Saliency-Karte (`float32` in `[0, 255]`) aus RGB/BGR/Gray."""
        active_mode = self.cfg.mode if mode is None else mode
        arr = np.asarray(frame)

        if arr.ndim == 2:
            gray = arr.astype(np.float32)
            r = g = b = gray
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            c0 = arr[:, :, 0].astype(np.float32)
            c1 = arr[:, :, 1].astype(np.float32)
            c2 = arr[:, :, 2].astype(np.float32)
            if color_order.lower() == "bgr":
                b, g, r = c0, c1, c2
            elif color_order.lower() == "rgb":
                r, g, b = c0, c1, c2
            else:
                raise ValueError(f"Unsupported color_order: {color_order!r}")
            gray = 0.299 * r + 0.587 * g + 0.114 * b
        else:
            raise ValueError(f"Expected 2D or 3-channel frame, got shape {arr.shape}")

        if active_mode == "bright":
            med = float(np.median(gray))
            return np.clip(gray - med, 0.0, 255.0).astype(np.float32)
        if active_mode == "color_red":
            return np.clip(r - np.maximum(g, b), 0.0, 255.0).astype(np.float32)
        if active_mode == "color_blue":
            return np.clip(b - np.maximum(r, g), 0.0, 255.0).astype(np.float32)
        if active_mode == "color_green":
            return np.clip(g - np.maximum(r, b), 0.0, 255.0).astype(np.float32)
        if active_mode == "auto_salient":
            bgr_u8 = np.stack([b, g, r], axis=2).clip(0.0, 255.0).astype(np.uint8)
            lab = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
            bg_lab = np.median(lab.reshape(-1, 3), axis=0)
            dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2) * 2.2
            return np.clip(dist, 0.0, 255.0).astype(np.float32)
        if active_mode == "motion":
            if self._bg_ema is None or self._bg_ema.shape != gray.shape:
                self._bg_ema = gray.copy()
                # Fallback auf lokalen Kontrast im allerersten Frame
                med = float(np.median(gray))
                return np.clip(gray - med, 0.0, 255.0).astype(np.float32)
            diff = np.abs(gray - self._bg_ema)
            self._bg_ema = 0.85 * self._bg_ema + 0.15 * gray
            return np.clip(diff * 2.0, 0.0, 255.0).astype(np.float32)

        raise ValueError(f"Unknown detector mode: {active_mode!r}")

    def sample_hex_cells(self, saliency: np.ndarray) -> np.ndarray:
        """Aggregiert eine 2D-Saliency-Karte mittels Odd-r Voronoi-Retina auf `(H, W)`."""
        sal = np.asarray(saliency, dtype=np.float32)
        nearest, counts = self._get_voronoi_lut(sal.shape[0], sal.shape[1])
        sums = np.bincount(nearest, weights=sal.ravel(), minlength=self.n_cells).astype(np.float32)
        return (sums / counts).reshape(self.h, self.w)

    def process_frame(
        self,
        frame: np.ndarray,
        color_order: str = "bgr",
    ) -> dict[str, Any]:
        """Berechnet Hex-Retina + `uint16` ProveNet-Sensorwörter aus einem Kamerabild."""
        sal = self.compute_saliency_map(frame, mode=self.cfg.mode, color_order=color_order)
        hex_vals = self.sample_hex_cells(sal)

        h, w = self.h, self.w
        margin = max(1, int(self.cfg.margin_cells))
        interior = np.zeros((h, w), dtype=bool)
        interior[margin : h - margin, margin : w - margin] = True

        int_vals = hex_vals[interior]
        mean_v = float(np.mean(int_vals))
        std_v = float(np.std(int_vals))
        k_std = 0.6 + 2.4 * float(np.clip(self.cfg.sensitivity, 0.0, 1.0))
        thr = max(float(self.cfg.min_response), mean_v + k_std * std_v)

        active = np.zeros((h, w), dtype=bool)
        flat_vals = hex_vals.ravel()
        peak_val = float(np.max(int_vals)) if int_vals.size > 0 else 0.0

        if self.cfg.extraction == "raw_threshold":
            # Streng auf Randbereich achten, sonst Torus-Wrap bei OOD/Noise
            active = (hex_vals >= thr) & interior
        elif self.cfg.extraction == "peak_skeleton":
            masked_int = np.where(interior, hex_vals, -1.0)
            peak_cell = int(np.argmax(masked_int))
            pr, pc = divmod(peak_cell, w)
            if peak_val >= thr:
                nbrs = self.topo.neighbors[peak_cell]
                nb_vals = flat_vals[nbrs]
                axis_pairs = ((0, 3), (1, 4), (2, 5))
                pair_scores = [float(min(nb_vals[a], nb_vals[b])) for a, b in axis_pairs]
                best_k = int(np.argmax(pair_scores))
                best_s = pair_scores[best_k]
                min_s = min(pair_scores)

                active[pr, pc] = True
                if min_s >= 0.45 * best_s and best_s >= 0.30 * peak_val:
                    # Hub / runde Form -> Zentrum + alle 6 Nachbarn
                    for nk in nbrs:
                        active[int(nk) // w, int(nk) % w] = True
                elif best_s >= 0.22 * peak_val:
                    # Orientierter Balken -> Zentrum + dominantes Gegenpaar
                    a, b = axis_pairs[best_k]
                    na, nb = int(nbrs[a]), int(nbrs[b])
                    active[na // w, na % w] = True
                    active[nb // w, nb % w] = True
                elif float(np.mean(nb_vals)) >= 0.35 * peak_val:
                    for nk in nbrs:
                        active[int(nk) // w, int(nk) % w] = True
                # Isolierte Ausreißer im Abstand >= 2 bleiben absichtlich erhalten, damit ProveNet sie formal wegfiltert
                hi = (hex_vals >= max(thr * 1.15, 0.72 * peak_val)) & interior
                hi_idx = np.flatnonzero(hi.ravel())
                near_set = {peak_cell, *[int(x) for x in nbrs]}
                for nb_id in list(near_set):
                    near_set.update(int(x) for x in self.topo.neighbors[nb_id])
                for cid in hi_idx:
                    if int(cid) not in near_set:
                        active[int(cid) // w, int(cid) % w] = True
        else:
            raise ValueError(f"Unknown extraction mode: {self.cfg.extraction!r}")

        # Sensorwörter kodieren: (1 << 15) | (r << 8) | (c << 4) | 1
        swords = np.zeros(self.n_cells, dtype=np.uint16)
        act_idx = np.flatnonzero(active.ravel())
        for cid in act_idx:
            rr, cc = divmod(int(cid), w)
            swords[int(cid)] = np.uint16((1 << 15) | ((rr & 0xF) << 8) | ((cc & 0xF) << 4) | 1)

        return {
            "sensor_words": swords,
            "hex_vals": hex_vals,
            "active_mask": active,
            "saliency": sal,
            "peak_val": peak_val,
            "threshold": thr,
        }


def render_real_pixel_camera_frame(
    pos_r: int,
    pos_c: int,
    orient_cls: int,
    hex_h: int = 12,
    hex_w: int = 12,
    img_h: int = 120,
    img_w: int = 160,
    regime: str = "clean_rgb",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rendert ein synthetisches Real-Pixel-Kamerabild `(img_h, img_w, 3)` RGB + Referenz-GT-Hex-Maske.

    Unterstützte Regimes:
      - `clean_rgb`: klares rotes Zielobjekt auf leicht texturiertem Hintergrund
      - `gauss_noise_blur`: starkes optisches Blur (5x5) + Sensorrauschen (`sigma=24`)
      - `low_contrast_grad`: linearer Beleuchtungsgradient (`+65`) + reduzierter Kontrast (`0.55x`)
      - `clutter_distractors`: `5` helle isolierte Stör-Hotpixel + Sensorrauschen (`sigma=14`)
      - `ood_quad_dark_noise`: Unterbelichtung (`0.45x`) + Blur + Rauschen (`sigma=20`) + `4` Störpixel
    """
    r_gen = np.random.default_rng(0) if rng is None else rng
    topo = HexGrid2D(hex_w, hex_h)
    center = int(pos_r) * hex_w + int(pos_c)

    def _cell_xy(cid: int) -> tuple[int, int]:
        rr, cc = divmod(cid, hex_w)
        u = (float(cc) + 0.5 + 0.5 * (rr & 1)) / (float(hex_w) + 0.5)
        v = (float(rr) + 0.5) / float(hex_h)
        return int(round(u * img_w)), int(round(v * img_h))

    axis_pairs = ((0, 3), (1, 4), (2, 5))
    img = np.full((img_h, img_w, 3), 26.0, dtype=np.float32)

    if regime in ("low_contrast_grad", "ood_quad_dark_noise"):
        grad_x = np.linspace(0.0, 65.0 if regime == "low_contrast_grad" else 38.0, img_w, dtype=np.float32)
        img[:, :, :] += grad_x[None, :, None]

    gain = 1.0
    if regime == "low_contrast_grad":
        gain = 0.55
    elif regime == "ood_quad_dark_noise":
        gain = 0.45

    fg_col = (int(225 * gain), int(40 * gain), int(40 * gain))  # RGB Rot
    canvas = np.clip(img, 0, 255).astype(np.uint8)
    step_px = min(img_w / (hex_w + 0.5), img_h / hex_h)

    cx, cy = _cell_xy(center)
    gt_cells = {center}
    if 0 <= int(orient_cls) <= 2:
        a, b = axis_pairs[int(orient_cls)]
        na, nb = int(topo.neighbors[center, a]), int(topo.neighbors[center, b])
        gt_cells.update((na, nb))
        ax, ay = _cell_xy(na)
        bx, by = _cell_xy(nb)
        cv2.line(canvas, (ax, ay), (bx, by), fg_col, thickness=max(3, int(round(step_px * 0.68))), lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), max(3, int(round(step_px * 0.42))), fg_col, thickness=-1, lineType=cv2.LINE_AA)
    else:
        for nk in topo.neighbors[center]:
            gt_cells.add(int(nk))
        cv2.circle(canvas, (cx, cy), max(6, int(round(step_px * 1.15))), fg_col, thickness=-1, lineType=cv2.LINE_AA)

    f_img = canvas.astype(np.float32)

    if regime in ("clutter_distractors", "ood_quad_dark_noise"):
        n_dist = 5 if regime == "clutter_distractors" else 4
        for _ in range(n_dist):
            dr = int(r_gen.integers(1, hex_h - 1))
            dc = int(r_gen.integers(1, hex_w - 1))
            if abs(dr - pos_r) <= 2 and abs(dc - pos_c) <= 2:
                continue
            dx, dy = _cell_xy(dr * hex_w + dc)
            cv2.circle(
                f_img,
                (dx, dy),
                max(2, int(round(step_px * 0.28))),
                (215.0 * gain, 35.0 * gain, 35.0 * gain),
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

    if regime in ("gauss_noise_blur", "ood_quad_dark_noise"):
        f_img = cv2.GaussianBlur(f_img, (5, 5), 1.4)

    sigma_map = {
        "clean_rgb": 4.0,
        "gauss_noise_blur": 24.0,
        "low_contrast_grad": 12.0,
        "clutter_distractors": 14.0,
        "ood_quad_dark_noise": 20.0,
    }
    if regime not in sigma_map:
        raise ValueError(f"Unknown real-pixel regime: {regime!r}")

    noise = r_gen.normal(0.0, sigma_map[regime], size=f_img.shape).astype(np.float32)
    out_rgb = np.clip(f_img + noise, 0.0, 255.0).astype(np.uint8)
    gt_mask = np.zeros((hex_h, hex_w), dtype=bool)
    for cid in gt_cells:
        rr, cc = divmod(cid, hex_w)
        gt_mask[rr, cc] = True
    return out_rgb, gt_mask
