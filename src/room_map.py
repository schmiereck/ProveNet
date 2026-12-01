"""Latent-Space Raumkarte (Ziele 3 & 4): Fovea-Objektgedächtnis, Persistenz, Relokalisation & ProveNet-Wellenplanung."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Protocol, Sequence

import cv2
import numpy as np

from src.object_discovery import (
    LatentClassMemory,
    ObjectClassPrototype,
    ObjectProposal,
    discover_frame_proposals,
)
from src.topology import HexGrid2D
from src.vision_tasks import build_topo_wave_cert_genome, rollout_topo_wave_trace


# ---------------------------------------------------------------------------
# Warped Fovea Sampler (NetResearch-kompatible Log-Polar/Hex-Geometrie)
# ---------------------------------------------------------------------------

_FOVEA_D0 = 5.0
_FOVEA_B = 1.0
_FOVEA_HEX_DY = 0.8660254


def _warp_offset(t: np.ndarray) -> np.ndarray:
    a = np.abs(t)
    return np.sign(t) * (a + _FOVEA_B * np.maximum(0.0, a - _FOVEA_D0) ** 2)


def _warp_spacing(t: np.ndarray) -> np.ndarray:
    return 1.0 + 2.0 * _FOVEA_B * np.maximum(0.0, np.abs(t) - _FOVEA_D0)


def sample_warped_fovea_rgb(
    frame_bgr: np.ndarray,
    gaze_xy: tuple[float, float] | None = None,
    size: int = 32,
) -> np.ndarray:
    """Extrahiert ein `(3, size, size)` `uint8`-RGB-Fovea-Bild mit zentraler Schärfezone.

    Nutzt dieselbe gewölbte Gittergeometrie wie NetResearch (`fovea.py`: zentral dicht,
    zum Rand hin quadratisch aufgeweitet) über eine schnelle Integralbild-Abtastung.
    """
    arr = np.asarray(frame_bgr)
    if arr.ndim == 2:
        rgb = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, 2::-1]
    else:
        raise ValueError(f"Expected 2D or 3-channel image, got shape {arr.shape}")

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    gx = (w - 1) * 0.5 if gaze_xy is None else float(np.clip(gaze_xy[0], 0.0, max(0, w - 1)))
    gy = (h - 1) * 0.5 if gaze_xy is None else float(np.clip(gaze_xy[1], 0.0, max(0, h - 1)))

    n_side = max(4, int(size))
    scale_base = float(min(h, w)) / 240.0
    k_eff = 4.0 * max(0.35, scale_base) * (16.0 / float(n_side))

    ctr = (n_side - 1) * 0.5
    r = np.arange(n_side, dtype=np.float64)
    ir = (r - ctr) * (16.0 / float(n_side))
    ic = (np.arange(n_side, dtype=np.float64)[None, :] + 0.5 * (r[:, None].astype(np.int64) & 1) - ctr) * (
        16.0 / float(n_side)
    )

    cx = gx + _warp_offset(ic) * k_eff
    cy = gy + np.broadcast_to((_warp_offset(ir) * k_eff * _FOVEA_HEX_DY)[:, None], ic.shape)

    sx = _warp_spacing(ic) * k_eff
    sy = _warp_spacing(ir) * k_eff * _FOVEA_HEX_DY
    half = np.maximum(1, np.round(0.25 * (sx + sy[:, None])).astype(np.int64))

    sat = np.zeros((h + 1, w + 1, 3), dtype=np.int64)
    sat[1:, 1:] = rgb.astype(np.int64).cumsum(axis=0).cumsum(axis=1)

    x0 = np.clip(np.round(cx - half).astype(np.int64), 0, w - 1)
    y0 = np.clip(np.round(cy - half).astype(np.int64), 0, h - 1)
    x1 = np.clip(x0 + 2 * half + 1, x0 + 1, w)
    y1 = np.clip(y0 + 2 * half + 1, y0 + 1, h)

    tot = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
    cnt = np.maximum(1, (x1 - x0) * (y1 - y0))[..., None]
    out = np.clip(np.round(tot / cnt), 0, 255).astype(np.uint8)
    return out.transpose(2, 0, 1)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(v))
    if norm <= 1e-8:
        out = np.zeros_like(v, dtype=np.float32)
        if out.size > 0:
            out[0] = 1.0
        return out
    return (v / norm).astype(np.float32)


def wrap_angle_deg(deg: float) -> float:
    """Normalisiert einen Winkel auf `(-180.0, 180.0]`."""
    a = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if a <= -180.0 else a


def estimate_distance_m(target_fill: float) -> float:
    """Grobe monokulare Entfernungsschätzung (m) aus dem Retina-Füllgrad."""
    return float(np.clip(0.18 / max(float(target_fill), 0.01) ** 0.5, 0.15, 2.0))


# ---------------------------------------------------------------------------
# Latent-Encoder-Protokoll + Standard-Shape/Color-Encoder + Spezialist-Adapter
# ---------------------------------------------------------------------------


class LatentEncoderProtocol(Protocol):
    """Austauschbare Schnittstelle für unüberwachte Objekt- und Szenen-Latent-Encoder."""

    latent_dim: int
    view_dim: int

    def encode_object(
        self,
        frame_bgr: np.ndarray,
        focus_xy: tuple[float, float] | None = None,
    ) -> dict[str, Any]: ...

    def encode_view(self, frame_bgr: np.ndarray) -> np.ndarray: ...


class ShapeColorLatentEncoder:
    """Leichtgewichtiger NumPy/OpenCV-Latent-Encoder für Form + Farbe im 20D/32D Latent-Space.

    Komplett ohne feste Objekt-Klassenlabels: trennt Objekte nach Farbton/Kontrast (12 Dims)
    und Silhouette/Hu-Momenten/Konkavität (8 Dims) sowie ganze Blickwinkel nach Farb-/Kanten-Layout (32 Dims).
    """

    def __init__(self, fovea_size: int = 32, color_weight: float = 0.52, shape_weight: float = 0.48) -> None:
        self.fovea_size = int(fovea_size)
        self.color_weight = float(color_weight)
        self.shape_weight = float(shape_weight)
        self.latent_dim = 20
        self.view_dim = 32

    @staticmethod
    def _extract_roi(frame_bgr: np.ndarray, focus_xy: tuple[float, float] | None) -> np.ndarray:
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        fx = w * 0.5 if focus_xy is None else float(np.clip(focus_xy[0], 0.0, max(0, w - 1)))
        fy = h * 0.5 if focus_xy is None else float(np.clip(focus_xy[1], 0.0, max(0, h - 1)))
        rw = max(24, int(round(w * 0.5)))
        rh = max(24, int(round(h * 0.5)))
        x0 = max(0, min(w - rw, int(round(fx - rw * 0.5))))
        y0 = max(0, min(h - rh, int(round(fy - rh * 0.5))))
        return frame_bgr[y0 : y0 + rh, x0 : x0 + rw]

    @staticmethod
    def _segment_foreground(roi_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        rh, rw = roi_bgr.shape[:2]
        ring = max(2, min(4, min(rh, rw) // 8))
        border_lab = np.concatenate(
            [
                lab[:ring, :, :].reshape(-1, 3),
                lab[-ring:, :, :].reshape(-1, 3),
                lab[:, :ring, :].reshape(-1, 3),
                lab[:, -ring:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_lab = np.median(border_lab, axis=0)
        dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
        dist = cv2.GaussianBlur(dist, (3, 3), 0.0)
        max_dist = float(np.max(dist))

        fg_mask = np.zeros((rh, rw), dtype=np.uint8)
        if max_dist >= 12.0:
            norm_u8 = np.clip(dist / max(max_dist, 1e-6) * 255.0, 0.0, 255.0).astype(np.uint8)
            otsu_thr, _ = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            abs_thr = max(10.0, 0.45 * (float(otsu_thr) / 255.0) * max_dist)
            cand = (dist >= abs_thr).astype(np.uint8)
            n_lbl, lbl_img, stats, centroids = cv2.connectedComponentsWithStats(cand, connectivity=8)
            if n_lbl > 1:
                best_lbl = -1
                best_score = -1.0
                cy, cx = rh * 0.5, rw * 0.5
                min_area = max(12.0, 0.01 * rh * rw)
                for lbl in range(1, n_lbl):
                    area = float(stats[lbl, cv2.CC_STAT_AREA])
                    if area < min_area:
                        continue
                    dx = float(centroids[lbl, 0]) - cx
                    dy = float(centroids[lbl, 1]) - cy
                    score = area / (1.0 + math.hypot(dx, dy) / max(6.0, 0.15 * min(rh, rw)))
                    if score > best_score:
                        best_score = score
                        best_lbl = lbl
                if best_lbl >= 1:
                    fg_mask[lbl_img == best_lbl] = 255

        if float(np.mean(fg_mask > 0)) < 0.015:
            # Rückfall für einfarbige Vollbild-Nahaufnahmen: zentrale Scheibe
            cv2.circle(fg_mask, (rw // 2, rh // 2), max(6, min(rh, rw) // 3), 255, -1)

        return fg_mask, lab, bg_lab

    def encode_view(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Berechnet einen 32D-Kontext-Latentvektor für ein gesamtes Kamerabild (Farben + 2×3-Kantenstruktur)."""
        small = cv2.resize(frame_bgr, (48, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
        h_idx = (hsv[:, :, 0] / 180.0) * 8.0
        sat = hsv[:, :, 1] / 255.0
        w_pix = (0.15 + 0.85 * sat).ravel()
        b0 = np.floor(h_idx).astype(np.int64).ravel() % 8
        frac = (h_idx.ravel() - np.floor(h_idx.ravel())).astype(np.float32)
        b1 = (b0 + 1) % 8
        hue_hist = np.zeros(8, dtype=np.float32)
        np.add.at(hue_hist, b0, w_pix * (1.0 - frac))
        np.add.at(hue_hist, b1, w_pix * frac)
        mean_sat = float(np.mean(sat))
        hue_hist = hue_hist / (float(np.sum(hue_hist)) + 1e-6)
        hue_hist *= float(np.clip(mean_sat * 1.5, 0.10, 1.0))

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.sqrt(gx * gx + gy * gy)

        rgb_norm = small[:, :, ::-1].astype(np.float32) / 255.0
        sector_feats: list[float] = []
        ys = np.array_split(np.arange(small.shape[0]), 2)
        xs = np.array_split(np.arange(small.shape[1]), 3)
        for yr in ys:
            for xc in xs:
                patch_rgb = rgb_norm[np.ix_(yr, xc)]
                patch_edge = edge_mag[np.ix_(yr, xc)]
                sector_feats.append(float(np.mean(patch_rgb[:, :, 0])))
                sector_feats.append(float(np.mean(patch_rgb[:, :, 1])))
                sector_feats.append(float(np.mean(patch_rgb[:, :, 2])))
                sector_feats.append(float(min(1.0, np.mean(patch_edge) * 1.5)))

        raw = np.concatenate([hue_hist * 1.5, np.asarray(sector_feats, dtype=np.float32)], axis=0)
        return _l2_normalize(raw)

    def encode_object(
        self,
        frame_bgr: np.ndarray,
        focus_xy: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Codiert das fokussierte Objekt in einen L2-normierten 20D-Form+Farb-Latentvektor."""
        roi = self._extract_roi(frame_bgr, focus_xy)
        fg_mask, lab, bg_lab = self._segment_foreground(roi)
        fg_bool = fg_mask > 0
        fg_ratio = float(np.mean(fg_bool))

        # --- Farb-Block (12 Dimensionen) ---
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.float32)
        h_vals = hsv[:, :, 0][fg_bool]
        s_vals = hsv[:, :, 1][fg_bool] / 255.0
        v_vals = hsv[:, :, 2][fg_bool] / 255.0

        h_idx = (h_vals / 180.0) * 8.0
        w_pix = 0.15 + 0.85 * s_vals
        b0 = np.floor(h_idx).astype(np.int64) % 8
        frac = (h_idx - np.floor(h_idx)).astype(np.float32)
        b1 = (b0 + 1) % 8
        hue_hist = np.zeros(8, dtype=np.float32)
        np.add.at(hue_hist, b0, w_pix * (1.0 - frac))
        np.add.at(hue_hist, b1, w_pix * frac)
        mean_s = float(np.mean(s_vals))
        hue_hist = hue_hist / (float(np.sum(hue_hist)) + 1e-6)
        hue_hist *= float(np.clip(mean_s * 1.6, 0.06, 1.0))

        bg_v = float(bg_lab[0]) / 255.0
        mean_v = float(np.mean(v_vals))
        fg_lab = lab[fg_bool]
        lab_a = float(math.tanh((float(np.mean(fg_lab[:, 1])) - 128.0) / 48.0))
        lab_b = float(math.tanh((float(np.mean(fg_lab[:, 2])) - 128.0) / 48.0))
        v_contrast = float(np.clip((mean_v - bg_v) * 0.5 + 0.5, 0.0, 1.0))

        color_vec = np.concatenate(
            [hue_hist, np.asarray([mean_s, v_contrast, lab_a, lab_b], dtype=np.float32)],
            axis=0,
        )
        color_vec = _l2_normalize(color_vec) * self.color_weight

        # --- Form-Block (8 Dimensionen, glatt um Neutralpunkte zentriert ohne Hu-Nullpunkt-Rauschen) ---
        hu = np.abs(cv2.HuMoments(cv2.moments(fg_mask)).ravel()[:2])
        hu0_spread = float(math.tanh(float(hu[0]) * 3.0))
        ecc_asym = float(math.tanh(math.sqrt(max(0.0, float(hu[1]))) * 8.0))

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(cnt))
            perim = float(cv2.arcLength(cnt, True))
            _, _, bw, bh = cv2.boundingRect(cnt)
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
        else:
            area = float(np.sum(fg_bool))
            perim = 1.0
            bw = roi.shape[1]
            bh = roi.shape[0]
            hull_area = area

        aspect_signed = float(math.tanh(math.log((bw + 1.0) / (bh + 1.0)))) * 2.0
        circularity = float(min(1.0, (4.0 * math.pi * area) / (perim * perim + 1e-6)))
        solidity = float(min(1.0, area / (hull_area + 1e-6)))
        extent = float(min(1.0, area / (float(max(1, bw * bh)) + 1e-6)))

        circ_centered = (circularity - 0.68) * 3.0
        solidity_centered = (solidity - 0.85) * 4.0
        concave_deficit = (1.0 - solidity) * 3.0
        extent_centered = (extent - 0.65) * 2.2
        squareness = 1.0 - min(1.0, abs(float(bw - bh)) / float(max(1, bw, bh)))

        shape_raw = np.asarray(
            [
                hu0_spread,
                ecc_asym,
                aspect_signed,
                circ_centered,
                solidity_centered,
                concave_deficit,
                extent_centered,
                squareness,
            ],
            dtype=np.float32,
        )
        shape_vec = _l2_normalize(shape_raw) * self.shape_weight

        latent = _l2_normalize(np.concatenate([color_vec, shape_vec], axis=0))

        if solidity < 0.80:
            shape_hint = "konkav"
        elif circularity > 0.78 and abs(bw - bh) <= 0.35 * max(1, bw, bh):
            shape_hint = "rund"
        elif bw > 1.35 * bh:
            shape_hint = "breit"
        elif bh > 1.35 * bw:
            shape_hint = "hoch"
        else:
            shape_hint = "kompakt"

        fg_bgr = roi[fg_bool]
        mean_bgr = np.mean(fg_bgr, axis=0)
        mean_rgb = (int(round(mean_bgr[2])), int(round(mean_bgr[1])), int(round(mean_bgr[0])))

        return {
            "latent": latent,
            "view_latent": self.encode_view(frame_bgr),
            "fovea_rgb": sample_warped_fovea_rgb(frame_bgr, gaze_xy=focus_xy, size=self.fovea_size),
            "mean_rgb": mean_rgb,
            "shape_hint": shape_hint,
            "fg_ratio": fg_ratio,
        }


class NumpySpecialistAdapter:
    """Adapter für kompakte NetResearch-MLP-Spezialisten (`.npz` Gewichte auf 32×32-Fovea -> Latent)."""

    def __init__(
        self,
        layers: Sequence[tuple[np.ndarray, np.ndarray]],
        fovea_size: int = 32,
        view_encoder: LatentEncoderProtocol | None = None,
    ) -> None:
        if not layers:
            raise ValueError("NumpySpecialistAdapter expects at least one (weight, bias) layer")
        self.layers = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in layers]
        self.fovea_size = int(fovea_size)
        self._fallback = ShapeColorLatentEncoder(fovea_size=self.fovea_size)
        self._view_encoder = self._fallback if view_encoder is None else view_encoder
        self.latent_dim = int(self.layers[-1][1].shape[0])
        self.view_dim = int(self._view_encoder.view_dim)

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        fovea_size: int = 32,
        view_encoder: LatentEncoderProtocol | None = None,
    ) -> NumpySpecialistAdapter:
        data = np.load(Path(path))
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        while f"W_{idx}" in data and f"b_{idx}" in data:
            layers.append((data[f"W_{idx}"], data[f"b_{idx}"]))
            idx += 1
        return cls(layers=layers, fovea_size=fovea_size, view_encoder=view_encoder)

    def encode_view(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self._view_encoder.encode_view(frame_bgr)

    def encode_object(
        self,
        frame_bgr: np.ndarray,
        focus_xy: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        fovea_rgb = sample_warped_fovea_rgb(frame_bgr, gaze_xy=focus_xy, size=self.fovea_size)
        h = (fovea_rgb.astype(np.float32).ravel()) / 255.0
        for idx, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if idx + 1 < len(self.layers):
                h = np.maximum(0.0, h)
        latent = _l2_normalize(h)
        meta = self._fallback.encode_object(frame_bgr, focus_xy=focus_xy)
        return {
            "latent": latent,
            "view_latent": self.encode_view(frame_bgr),
            "fovea_rgb": fovea_rgb,
            "mean_rgb": meta["mean_rgb"],
            "shape_hint": meta["shape_hint"],
            "fg_ratio": meta["fg_ratio"],
        }


# ---------------------------------------------------------------------------
# Datenstrukturen & Persistente Topologische Raumkarte
# ---------------------------------------------------------------------------


@dataclass
class LandmarkNode:
    landmark_id: str
    latent: np.ndarray
    view_latent: np.ndarray
    pos_xy: tuple[float, float]
    grid_rc: tuple[int, int]
    observations: int
    mean_rgb: tuple[int, int, int]
    shape_hint: str
    last_seen_ts: float
    class_id: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "landmark_id": self.landmark_id,
            "latent": [float(x) for x in self.latent.tolist()],
            "view_latent": [float(x) for x in self.view_latent.tolist()],
            "pos_xy": [float(self.pos_xy[0]), float(self.pos_xy[1])],
            "grid_rc": [int(self.grid_rc[0]), int(self.grid_rc[1])],
            "observations": int(self.observations),
            "mean_rgb": [int(c) for c in self.mean_rgb],
            "shape_hint": self.shape_hint,
            "last_seen_ts": float(self.last_seen_ts),
            "class_id": self.class_id,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LandmarkNode:
        return cls(
            landmark_id=str(d["landmark_id"]),
            latent=_l2_normalize(np.asarray(d["latent"], dtype=np.float32)),
            view_latent=_l2_normalize(np.asarray(d["view_latent"], dtype=np.float32)),
            pos_xy=(float(d["pos_xy"][0]), float(d["pos_xy"][1])),
            grid_rc=(int(d["grid_rc"][0]), int(d["grid_rc"][1])),
            observations=int(d["observations"]),
            mean_rgb=(int(d["mean_rgb"][0]), int(d["mean_rgb"][1]), int(d["mean_rgb"][2])),
            shape_hint=str(d["shape_hint"]),
            last_seen_ts=float(d["last_seen_ts"]),
            class_id=str(d.get("class_id", "")),
            note=str(d.get("note", "")),
        )


@dataclass
class PlaceNode:
    place_id: str
    pos_xy: tuple[float, float]
    heading_deg: float
    grid_rc: tuple[int, int]
    pan_views: dict[int, list[float]] = field(default_factory=dict)
    visible_landmarks: list[dict[str, Any]] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "place_id": self.place_id,
            "pos_xy": [float(self.pos_xy[0]), float(self.pos_xy[1])],
            "heading_deg": float(self.heading_deg),
            "grid_rc": [int(self.grid_rc[0]), int(self.grid_rc[1])],
            "pan_views": {str(int(k)): [float(x) for x in v] for k, v in self.pan_views.items()},
            "visible_landmarks": list(self.visible_landmarks),
            "timestamp": float(self.timestamp),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlaceNode:
        return cls(
            place_id=str(d["place_id"]),
            pos_xy=(float(d["pos_xy"][0]), float(d["pos_xy"][1])),
            heading_deg=float(d["heading_deg"]),
            grid_rc=(int(d["grid_rc"][0]), int(d["grid_rc"][1])),
            pan_views={int(k): [float(x) for x in v] for k, v in d.get("pan_views", {}).items()},
            visible_landmarks=list(d.get("visible_landmarks", [])),
            timestamp=float(d.get("timestamp", 0.0)),
        )


@dataclass
class LocalizationResult:
    pos_xy: tuple[float, float]
    heading_deg: float
    grid_rc: tuple[int, int]
    confidence: float
    matched_landmarks: list[tuple[str, float]]
    best_place_id: str | None
    method: str


class RoomMap:
    """Persistente Raum-/Tischkarte mit unüberwachtem Objekt-Latentgedächtnis und ProveNet-Wellenplanung."""

    def __init__(
        self,
        grid_h: int = 12,
        grid_w: int = 12,
        cell_size_m: float = 0.25,
        origin_xy: tuple[float, float] | None = None,
        pan_deg_per_step: float = 7.0,
        encoder: LatentEncoderProtocol | None = None,
    ) -> None:
        self.grid_h = max(4, int(grid_h))
        self.grid_w = max(4, int(grid_w))
        self.cell_size_m = max(0.05, float(cell_size_m))
        if origin_xy is None:
            self.origin_xy = (-0.5 * self.grid_w * self.cell_size_m, -0.5 * self.grid_h * self.cell_size_m)
        else:
            self.origin_xy = (float(origin_xy[0]), float(origin_xy[1]))
        self.pan_deg_per_step = float(pan_deg_per_step)
        self.encoder: LatentEncoderProtocol = ShapeColorLatentEncoder() if encoder is None else encoder

        # -1 = unbekannt, 0 = blockiert/Rand, 1 = begehbar/frei
        self.occupancy = np.full((self.grid_h, self.grid_w), -1, dtype=np.int8)
        self.occupancy[0, :] = 0
        self.occupancy[-1, :] = 0
        self.occupancy[:, 0] = 0
        self.occupancy[:, -1] = 0

        self.robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.landmarks: dict[str, LandmarkNode] = {}
        self.places: dict[str, PlaceNode] = {}
        self.class_memory = LatentClassMemory()
        self._next_obj_idx = 0
        self._next_place_idx = 0

        r0, c0 = self.xy_to_grid(0.0, 0.0)
        self.occupancy[r0, c0] = 1

    def xy_to_grid(self, x: float, y: float) -> tuple[int, int]:
        c_raw = int(math.floor((float(x) - self.origin_xy[0]) / self.cell_size_m))
        r_raw = int(math.floor((float(y) - self.origin_xy[1]) / self.cell_size_m))
        r = int(np.clip(r_raw, 1, self.grid_h - 2))
        c = int(np.clip(c_raw, 1, self.grid_w - 2))
        return r, c

    def grid_to_xy(self, r: int, c: int) -> tuple[float, float]:
        x = self.origin_xy[0] + (int(c) + 0.5) * self.cell_size_m
        y = self.origin_xy[1] + (int(r) + 0.5) * self.cell_size_m
        return float(x), float(y)

    def set_pose(self, x: float, y: float, heading_deg: float) -> None:
        self.robot_pose = (float(x), float(y), wrap_angle_deg(heading_deg))
        rr, cc = self.xy_to_grid(x, y)
        self.occupancy[rr, cc] = 1

    def update_pose_odometry(self, dx_forward_m: float = 0.0, d_heading_deg: float = 0.0) -> tuple[float, float, float]:
        x, y, h = self.robot_pose
        new_h = wrap_angle_deg(h + float(d_heading_deg))
        rad = math.radians(new_h)
        nx = x + float(dx_forward_m) * math.cos(rad)
        ny = y + float(dx_forward_m) * math.sin(rad)
        self.set_pose(nx, ny, new_h)
        return self.robot_pose

    def set_cell_occupancy(self, r: int, c: int, state: int) -> None:
        ri, ci = int(r), int(c)
        if ri <= 0 or ri >= self.grid_h - 1 or ci <= 0 or ci >= self.grid_w - 1:
            return
        val = int(state)
        if val not in (-1, 0, 1):
            raise ValueError(f"Occupancy state must be -1, 0, or 1, got {state}")
        self.occupancy[ri, ci] = np.int8(val)

    def match_object_latent(
        self,
        latent: np.ndarray,
        est_pos_xy: tuple[float, float] | None = None,
        match_threshold: float = 0.84,
        max_same_object_dist_m: float = 0.85,
    ) -> tuple[str | None, float]:
        """Sucht den ähnlichsten gespeicherten Objekt-Knoten im L2-normierten Latent-Space."""
        q = _l2_normalize(latent)
        best_id: str | None = None
        best_score = -1.0
        for lm_id, node in self.landmarks.items():
            cos_sim = float(np.dot(q, node.latent))
            score = cos_sim
            if est_pos_xy is not None:
                dist = math.hypot(float(est_pos_xy[0]) - node.pos_xy[0], float(est_pos_xy[1]) - node.pos_xy[1])
                if dist > max_same_object_dist_m:
                    # Weit entfernte Zwillinge (z. B. zwei identische rote Blätter) sauber getrennt halten
                    score -= min(0.80, 0.65 * (dist - max_same_object_dist_m))
            if score > best_score:
                best_score = score
                best_id = lm_id
        if best_id is not None and best_score >= float(match_threshold):
            return best_id, best_score
        return None, max(0.0, best_score)

    def observe_frame_object(
        self,
        frame_bgr: np.ndarray,
        pan_steps: int = 0,
        target_fill: float = 0.25,
        focus_xy: tuple[float, float] | None = None,
        match_threshold: float = 0.84,
        note: str = "",
        extra_bearing_deg: float = 0.0,
    ) -> tuple[LandmarkNode, bool, float]:
        """Codiert das fokussierte Objekt im Latent-Space, lernt/erkennt die Klasse & pflegt den Kartenknoten."""
        enc = self.encoder.encode_object(frame_bgr, focus_xy=focus_xy)
        cls_node, _cls_new, _cls_sim = self.class_memory.observe(
            enc["latent"],
            enc["mean_rgb"],
            enc["shape_hint"],
            fovea_rgb=enc.get("fovea_rgb"),
        )
        x, y, h_deg = self.robot_pose
        world_bearing = math.radians(h_deg + int(pan_steps) * self.pan_deg_per_step + float(extra_bearing_deg))
        dist = estimate_distance_m(target_fill)
        ox = x + dist * math.cos(world_bearing)
        oy = y + dist * math.sin(world_bearing)
        grid_rc = self.xy_to_grid(ox, oy)
        now_ts = time.time()

        matched_id, sim = self.match_object_latent(
            enc["latent"],
            est_pos_xy=(ox, oy),
            match_threshold=match_threshold,
        )
        if matched_id is not None:
            node = self.landmarks[matched_id]
            n = float(node.observations)
            new_lat = _l2_normalize(0.75 * node.latent + 0.25 * enc["latent"])
            new_view = _l2_normalize(0.75 * node.view_latent + 0.25 * enc["view_latent"])
            nx = (node.pos_xy[0] * n + ox) / (n + 1.0)
            ny = (node.pos_xy[1] * n + oy) / (n + 1.0)
            node.latent = new_lat
            node.view_latent = new_view
            node.pos_xy = (float(nx), float(ny))
            node.grid_rc = self.xy_to_grid(nx, ny)
            node.observations += 1
            node.mean_rgb = enc["mean_rgb"]
            node.shape_hint = enc["shape_hint"]
            node.last_seen_ts = now_ts
            node.class_id = cls_node.class_id
            if note:
                node.note = note
            return node, False, sim

        lm_id = f"obj_{self._next_obj_idx:02d}"
        while lm_id in self.landmarks:
            self._next_obj_idx += 1
            lm_id = f"obj_{self._next_obj_idx:02d}"
        self._next_obj_idx += 1
        node = LandmarkNode(
            landmark_id=lm_id,
            latent=enc["latent"],
            view_latent=enc["view_latent"],
            pos_xy=(float(ox), float(oy)),
            grid_rc=grid_rc,
            observations=1,
            mean_rgb=enc["mean_rgb"],
            shape_hint=enc["shape_hint"],
            last_seen_ts=now_ts,
            class_id=cls_node.class_id,
            note=note,
        )
        self.landmarks[lm_id] = node
        return node, True, sim

    def discover_and_map_frame(
        self,
        frame_bgr: np.ndarray,
        pan_steps: int = 0,
        heading_offset_deg: float = 0.0,
        min_cells: int = 2,
        match_threshold: float = 0.84,
    ) -> list[dict[str, Any]]:
        """Entdeckt automatisch ALLE auffälligen Objekte unabhängig von ihrer Farbe & lernt Klassen + Karte."""
        _labels, proposals = discover_frame_proposals(frame_bgr, min_cells=min_cells)
        img_w = max(1.0, float(frame_bgr.shape[1]))
        found: list[dict[str, Any]] = []
        for prop in proposals:
            dx_norm = (prop.centroid_xy[0] - 0.5 * img_w) / (0.5 * img_w)
            rel_offset = float(heading_offset_deg) + float(dx_norm * 26.0)
            node, is_new, sim = self.observe_frame_object(
                frame_bgr,
                pan_steps=pan_steps,
                target_fill=prop.fill_ratio,
                focus_xy=prop.centroid_xy,
                match_threshold=match_threshold,
                extra_bearing_deg=rel_offset,
            )
            found.append(
                {
                    "landmark": node,
                    "is_new_landmark": is_new,
                    "similarity": sim,
                    "class_id": node.class_id,
                    "proposal": prop,
                }
            )
        return found

    def consolidate_classes(self) -> dict[str, Any]:
        """Führt Schlaf-Konsolidierung der Objektklassen aus & aktualisiert alle Landmarken-Klassen-IDs."""
        res = self.class_memory.consolidate()
        remap: dict[str, str] = res["remap"]
        split_sources = {src_cid for src_cid, _ in res["split"]}
        for lm in self.landmarks.values():
            if lm.class_id in remap:
                lm.class_id = remap[lm.class_id]
            elif lm.class_id in split_sources or (lm.class_id and lm.class_id not in self.class_memory.classes):
                cid, _ = self.class_memory.classify(lm.latent)
                if cid is not None:
                    lm.class_id = cid
        return res

    def record_place(
        self,
        pan_frames: dict[int, np.ndarray] | None = None,
        observed_objects: list[dict[str, Any]] | None = None,
        merge_dist_m: float = 0.20,
        angle_frames: dict[int, np.ndarray] | None = None,
    ) -> PlaceNode:
        """Speichert oder aktualisiert einen Panorama-Ortsknoten aus Kopf- oder 360°-Körperblicken."""
        x, y, h_deg = self.robot_pose
        grid_rc = self.xy_to_grid(x, y)
        self.occupancy[grid_rc[0], grid_rc[1]] = 1

        pan_views: dict[int, list[float]] = {}
        if pan_frames:
            for pan_s, frame in pan_frames.items():
                ang = int(round(wrap_angle_deg(int(pan_s) * self.pan_deg_per_step)))
                pan_views[ang] = [float(v) for v in self.encoder.encode_view(frame).tolist()]
        if angle_frames:
            for deg, frame in angle_frames.items():
                ang = int(round(wrap_angle_deg(float(deg))))
                pan_views[ang] = [float(v) for v in self.encoder.encode_view(frame).tolist()]

        vis_lms: list[dict[str, Any]] = []
        if observed_objects:
            for item in observed_objects:
                ps = int(item.get("pan_steps", 0))
                tf = float(item.get("target_fill", 0.25))
                extra_b = float(item.get("extra_bearing_deg", 0.0))
                node, _is_new, _sim = self.observe_frame_object(
                    item["frame_bgr"],
                    pan_steps=ps,
                    target_fill=tf,
                    focus_xy=item.get("focus_xy"),
                    extra_bearing_deg=extra_b,
                )
                vis_lms.append(
                    {
                        "landmark_id": node.landmark_id,
                        "rel_bearing_deg": float(ps * self.pan_deg_per_step + extra_b),
                        "est_dist_m": estimate_distance_m(tf),
                    }
                )

        # Nahegelegenen PlaceNode gleicher Blickrichtung aktualisieren statt duplizieren
        for pid, place in self.places.items():
            dist = math.hypot(x - place.pos_xy[0], y - place.pos_xy[1])
            d_ang = abs(wrap_angle_deg(h_deg - place.heading_deg))
            if dist <= merge_dist_m and d_ang <= 25.0:
                place.pos_xy = (0.5 * (place.pos_xy[0] + x), 0.5 * (place.pos_xy[1] + y))
                place.grid_rc = self.xy_to_grid(*place.pos_xy)
                place.pan_views.update(pan_views)
                if vis_lms:
                    place.visible_landmarks = vis_lms
                place.timestamp = time.time()
                return place

        place_id = f"place_{self._next_place_idx:02d}"
        while place_id in self.places:
            self._next_place_idx += 1
            place_id = f"place_{self._next_place_idx:02d}"
        self._next_place_idx += 1
        place = PlaceNode(
            place_id=place_id,
            pos_xy=(float(x), float(y)),
            heading_deg=float(h_deg),
            grid_rc=grid_rc,
            pan_views=pan_views,
            visible_landmarks=vis_lms,
            timestamp=time.time(),
        )
        self.places[place_id] = place
        return place

    def localize(
        self,
        pan_frames: dict[int, np.ndarray] | None = None,
        observed_objects: list[dict[str, Any]] | None = None,
        object_match_threshold: float = 0.78,
        update_robot_pose: bool = True,
        angle_frames: dict[int, np.ndarray] | None = None,
    ) -> LocalizationResult:
        """Ziel 4: Schätzt globale `(x, y, heading_deg)` aus Landmarken-Konstellation und/oder 360°-Panorama-Ring."""
        # --- Kanal A: Objekt-Konstellation im Latent-Space ---
        best_per_lm: dict[str, tuple[float, float, float]] = {}  # lm_id -> (sim, rel_bearing_deg, est_dist_m)
        if observed_objects and self.landmarks:
            for item in observed_objects:
                if "latent" in item:
                    q = _l2_normalize(np.asarray(item["latent"], dtype=np.float32))
                else:
                    q = self.encoder.encode_object(item["frame_bgr"], focus_xy=item.get("focus_xy"))["latent"]
                rel_b = float(
                    item["rel_bearing_deg"]
                    if "rel_bearing_deg" in item
                    else int(item.get("pan_steps", 0)) * self.pan_deg_per_step
                )
                dist_m = float(
                    item["est_dist_m"]
                    if "est_dist_m" in item
                    else estimate_distance_m(float(item.get("target_fill", 0.25)))
                )
                lm_id, sim = self.match_object_latent(q, est_pos_xy=None, match_threshold=object_match_threshold)
                if lm_id is not None:
                    prev = best_per_lm.get(lm_id)
                    if prev is None or sim > prev[0]:
                        best_per_lm[lm_id] = (sim, rel_b, dist_m)

        matched_list = sorted(((lm_id, v[0]) for lm_id, v in best_per_lm.items()), key=lambda t: -t[1])

        # --- Kanal B: Rotationsinvarianter Panorama-Latent-Ring ---
        best_place_id: str | None = None
        pano_heading_deg = self.robot_pose[2]
        pano_score = 0.0
        if (pan_frames or angle_frames) and self.places:
            cur_views: dict[float, np.ndarray] = {}
            if pan_frames:
                for ps, frame in pan_frames.items():
                    cur_views[float(wrap_angle_deg(int(ps) * self.pan_deg_per_step))] = self.encoder.encode_view(frame)
            if angle_frames:
                for deg, frame in angle_frames.items():
                    cur_views[float(wrap_angle_deg(float(deg)))] = self.encoder.encode_view(frame)

            best_p_score = -1.0
            for pid, place in self.places.items():
                if not place.pan_views:
                    continue
                stored = {float(a): _l2_normalize(np.asarray(v, dtype=np.float32)) for a, v in place.pan_views.items()}
                for d_theta in range(-180, 180, 15):
                    sims: list[float] = []
                    for rel_a, z_cur in cur_views.items():
                        shifted = wrap_angle_deg(rel_a + d_theta)
                        nearest_a = min(stored.keys(), key=lambda sa: abs(wrap_angle_deg(shifted - sa)))
                        if abs(wrap_angle_deg(shifted - nearest_a)) <= 25.0:
                            sims.append(float(np.dot(z_cur, stored[nearest_a])))
                    if sims:
                        mean_s = float(np.mean(sims))
                        if mean_s > best_p_score:
                            best_p_score = mean_s
                            best_place_id = pid
                            pano_heading_deg = wrap_angle_deg(place.heading_deg + d_theta)
            pano_score = max(0.0, best_p_score)

        # --- Fusion ---
        if len(best_per_lm) >= 2:
            items = list(best_per_lm.items())
            sin_sum = 0.0
            cos_sum = 0.0
            for i in range(len(items)):
                lm_i, (sim_i, b_i, d_i) = items[i]
                pi = self.landmarks[lm_i].pos_xy
                vi_x = d_i * math.cos(math.radians(b_i))
                vi_y = d_i * math.sin(math.radians(b_i))
                for j in range(i + 1, len(items)):
                    lm_j, (sim_j, b_j, d_j) = items[j]
                    pj = self.landmarks[lm_j].pos_xy
                    vj_x = d_j * math.cos(math.radians(b_j))
                    vj_y = d_j * math.sin(math.radians(b_j))
                    wx, wy = pj[0] - pi[0], pj[1] - pi[1]
                    ox, oy = vj_x - vi_x, vj_y - vi_y
                    if math.hypot(wx, wy) < 0.05 or math.hypot(ox, oy) < 0.05:
                        continue
                    theta_ij = math.atan2(wy, wx) - math.atan2(oy, ox)
                    wt = 0.5 * (sim_i + sim_j)
                    sin_sum += wt * math.sin(theta_ij)
                    cos_sum += wt * math.cos(theta_ij)

            heading_est = (
                wrap_angle_deg(math.degrees(math.atan2(sin_sum, cos_sum)))
                if (abs(sin_sum) + abs(cos_sum) > 1e-8)
                else (pano_heading_deg if best_place_id is not None else self.robot_pose[2])
            )
            h_rad = math.radians(heading_est)
            w_sum = 0.0
            px_sum = 0.0
            py_sum = 0.0
            for lm_id, (sim_k, b_k, d_k) in items:
                p_lm = self.landmarks[lm_id].pos_xy
                vx = d_k * math.cos(math.radians(b_k))
                vy = d_k * math.sin(math.radians(b_k))
                rx = p_lm[0] - (vx * math.cos(h_rad) - vy * math.sin(h_rad))
                ry = p_lm[1] - (vx * math.sin(h_rad) + vy * math.cos(h_rad))
                px_sum += sim_k * rx
                py_sum += sim_k * ry
                w_sum += sim_k
            pos_est = (px_sum / max(w_sum, 1e-6), py_sum / max(w_sum, 1e-6))
            mean_lm = float(np.mean([v[0] for v in best_per_lm.values()]))
            conf = float(min(1.0, mean_lm * (0.85 + 0.15 * pano_score)))
            method = "fused" if best_place_id is not None else "landmark_constellation"
        elif len(best_per_lm) == 1:
            lm_id, (lm_sim, b_k, d_k) = next(iter(best_per_lm.items()))
            heading_est = pano_heading_deg if best_place_id is not None else self.robot_pose[2]
            h_rad = math.radians(heading_est)
            p_lm = self.landmarks[lm_id].pos_xy
            vx = d_k * math.cos(math.radians(b_k))
            vy = d_k * math.sin(math.radians(b_k))
            pos_est = (
                p_lm[0] - (vx * math.cos(h_rad) - vy * math.sin(h_rad)),
                p_lm[1] - (vx * math.sin(h_rad) + vy * math.cos(h_rad)),
            )
            conf = float(np.clip(0.65 * lm_sim + 0.35 * pano_score, 0.0, 1.0))
            method = "single_landmark_fused"
        elif best_place_id is not None:
            place = self.places[best_place_id]
            pos_est = place.pos_xy
            heading_est = pano_heading_deg
            conf = float(np.clip(pano_score, 0.0, 1.0))
            method = "panorama_place"
        else:
            pos_est = self.robot_pose[:2]
            heading_est = self.robot_pose[2]
            conf = 0.0
            method = "none"

        if update_robot_pose and conf >= 0.55 and method != "none":
            self.set_pose(pos_est[0], pos_est[1], heading_est)

        return LocalizationResult(
            pos_xy=(float(pos_est[0]), float(pos_est[1])),
            heading_deg=wrap_angle_deg(heading_est),
            grid_rc=self.xy_to_grid(pos_est[0], pos_est[1]),
            confidence=conf,
            matched_landmarks=matched_list,
            best_place_id=best_place_id,
            method=method,
        )

    def plan_path_provenet(
        self,
        src_rc: tuple[int, int] | None = None,
        dst_rc: tuple[int, int] | None = None,
        target_landmark_id: str | None = None,
    ) -> dict[str, Any]:
        """Plant einen kollisionsfreien Hex-Pfad mit ProveNets formal bewiesenem 21B-Wellen-Genom."""
        if src_rc is None:
            src_rc = self.xy_to_grid(*self.robot_pose[:2])
        if dst_rc is None:
            if target_landmark_id is None:
                raise ValueError("Either dst_rc or target_landmark_id must be provided")
            dst_rc = self.landmarks[target_landmark_id].grid_rc

        sr, sc = int(np.clip(src_rc[0], 1, self.grid_h - 2)), int(np.clip(src_rc[1], 1, self.grid_w - 2))
        dr, dc = int(np.clip(dst_rc[0], 1, self.grid_h - 2)), int(np.clip(dst_rc[1], 1, self.grid_w - 2))

        topo = HexGrid2D(self.grid_w, self.grid_h)
        walkable = (self.occupancy != 0).ravel()
        walkable = walkable.copy()
        src_idx = sr * self.grid_w + sc
        dst_idx = dr * self.grid_w + dc
        walkable[src_idx] = True
        walkable[dst_idx] = True

        i_down = np.zeros(topo.num_cells, dtype=np.uint16)
        i_down[walkable] = np.uint16(0x7FFF)
        i_down[dst_idx] = np.uint16(0xFFFF)

        ticks = max((self.grid_w + self.grid_h) * 14, self.grid_w * self.grid_h * 4)
        wave_g = build_topo_wave_cert_genome()
        tr = rollout_topo_wave_trace(wave_g, topo, i_down, ticks=ticks)
        reachable = bool((int(tr[-1, src_idx]) >> 15) & 1)

        path_rc: list[tuple[int, int]] = []
        target_heading_deg: float | None = None
        if reachable:
            bits = ((tr >> np.uint16(15)) & np.uint16(1)).astype(bool)
            arrival = np.full(topo.num_cells, ticks + 1, dtype=np.int32)
            for cid in range(topo.num_cells):
                if walkable[cid]:
                    hits = np.flatnonzero(bits[:, cid])
                    if hits.size > 0:
                        arrival[cid] = int(hits[0])

            cur = src_idx
            visited = {cur}
            path_rc.append((cur // self.grid_w, cur % self.grid_w))
            for _ in range(topo.num_cells):
                if cur == dst_idx:
                    break
                cands = [
                    int(nb)
                    for nb in topo.neighbors[cur]
                    if walkable[int(nb)] and int(nb) not in visited and arrival[int(nb)] < arrival[cur]
                ]
                if not cands:
                    break
                nxt = min(cands, key=lambda idx: (int(arrival[idx]), idx))
                visited.add(nxt)
                path_rc.append((nxt // self.grid_w, nxt % self.grid_w))
                cur = nxt

            if len(path_rc) >= 2:
                p0 = self.grid_to_xy(*path_rc[0])
                p1 = self.grid_to_xy(*path_rc[1])
                target_heading_deg = wrap_angle_deg(math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])))

        return {
            "reachable": reachable,
            "src_rc": (sr, sc),
            "dst_rc": (dr, dc),
            "path_rc": path_rc,
            "target_heading_deg": target_heading_deg,
            "wave_ticks": ticks,
        }

    # --- Persistenz ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "grid_h": self.grid_h,
            "grid_w": self.grid_w,
            "cell_size_m": self.cell_size_m,
            "origin_xy": [self.origin_xy[0], self.origin_xy[1]],
            "pan_deg_per_step": self.pan_deg_per_step,
            "robot_pose": [self.robot_pose[0], self.robot_pose[1], self.robot_pose[2]],
            "occupancy": self.occupancy.astype(int).tolist(),
            "landmarks": {k: v.to_dict() for k, v in self.landmarks.items()},
            "places": {k: v.to_dict() for k, v in self.places.items()},
            "class_memory": self.class_memory.to_dict(),
            "next_obj_idx": self._next_obj_idx,
            "next_place_idx": self._next_place_idx,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], encoder: LatentEncoderProtocol | None = None) -> RoomMap:
        rm = cls(
            grid_h=int(data["grid_h"]),
            grid_w=int(data["grid_w"]),
            cell_size_m=float(data["cell_size_m"]),
            origin_xy=(float(data["origin_xy"][0]), float(data["origin_xy"][1])),
            pan_deg_per_step=float(data.get("pan_deg_per_step", 7.0)),
            encoder=encoder,
        )
        rm.occupancy = np.asarray(data["occupancy"], dtype=np.int8)
        rp = data.get("robot_pose", [0.0, 0.0, 0.0])
        rm.robot_pose = (float(rp[0]), float(rp[1]), wrap_angle_deg(float(rp[2])))
        rm.landmarks = {k: LandmarkNode.from_dict(v) for k, v in data.get("landmarks", {}).items()}
        rm.places = {k: PlaceNode.from_dict(v) for k, v in data.get("places", {}).items()}
        if "class_memory" in data:
            rm.class_memory = LatentClassMemory.from_dict(data["class_memory"])
        rm._next_obj_idx = int(data.get("next_obj_idx", len(rm.landmarks)))
        rm._next_place_idx = int(data.get("next_place_idx", len(rm.places)))
        return rm

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path, encoder: LatentEncoderProtocol | None = None) -> RoomMap:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, encoder=encoder)


# ---------------------------------------------------------------------------
# Sicherer reiner Kopf-Panoramascan & 2D-Raumkarten-Renderer
# ---------------------------------------------------------------------------


def _move_head_pan_to(robot: Any, target_pan: int, step_pause_sec: float = 0.05) -> None:
    """Bewegt nur Servo 12 (Kamerakopf horizontal) schrittweise auf `target_pan`."""
    for _ in range(30):
        cur = int(robot.head_pan_steps)
        if cur == target_pan:
            break
        if cur < target_pan:
            robot.look_right()
        else:
            robot.look_left()
        if step_pause_sec > 0.0:
            time.sleep(step_pause_sec)


def capture_head_panorama(
    robot: Any,
    pan_steps_seq: Sequence[int] = (-6, -3, 0, 3, 6),
    step_delay_sec: float = 0.14,
) -> dict[int, np.ndarray]:
    """Schwenkt NUR den Kamerakopf (Beine bleiben weich/unberührt) und sammelt Ansichten je Pan-Stufe."""
    frames: dict[int, np.ndarray] = {}
    if robot is None or not robot.is_connected():
        return frames

    for target in pan_steps_seq:
        _move_head_pan_to(robot, int(target))
        time.sleep(max(0.04, float(step_delay_sec)))
        fr = robot.capture_bgr(timeout_ms=600)
        if fr is not None:
            frames[int(target)] = fr

    _move_head_pan_to(robot, 0)
    return frames


def estimate_yaw_step_deg(
    prev_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    hfov_deg: float = 58.0,
) -> tuple[float, float]:
    """Schätzt horizontale Rechtsdrehung (`+deg`) zweier Kamerabilder via OpenCV-Phasenkorrelation."""
    w_px, h_px = 160, 120
    p0 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY) if prev_bgr.ndim == 3 else prev_bgr
    p1 = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY) if cur_bgr.ndim == 3 else cur_bgr
    g0 = cv2.resize(p0, (w_px, h_px), interpolation=cv2.INTER_AREA).astype(np.float32)
    g1 = cv2.resize(p1, (w_px, h_px), interpolation=cv2.INTER_AREA).astype(np.float32)
    if float(np.std(g0)) < 1.0 or float(np.std(g1)) < 1.0:
        return 0.0, 0.0
    win = cv2.createHanningWindow((w_px, h_px), cv2.CV_32F)
    (dx, _dy), resp = cv2.phaseCorrelate(g0 * win, g1 * win)
    dyaw_deg = float((-dx / float(w_px)) * float(hfov_deg))
    return dyaw_deg, float(resp)


def capture_360_room_scan(
    robot: Any,
    n_sectors: int = 4,
    turn_sec: float = 1.6,
    wakeup_settle_sec: float = 0.65,
    stop_settle_sec: float = 0.85,
    head_pans: Sequence[int] = (-5, 0, 5),
    pan_deg_per_step: float = 7.0,
    step_delay_sec: float = 0.14,
    sector_turn_deg: float = 90.0,
    standby_after: bool = True,
    use_visual_yaw: bool = True,
    hfov_deg: float = 58.0,
    max_sector_turn_sec: float | None = None,
    flow_sample_sec: float = 0.12,
    progress_cb: Callable[[str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> dict[int, np.ndarray]:
    """Führt einen vollständigen 360°-Körper+Kopf-Raumscan aus (visuelles Yaw-Feedback + steife Beine)."""
    angle_frames: dict[int, np.ndarray] = {}
    if robot is None or not robot.is_connected():
        return angle_frames

    if not bool(getattr(robot, "_awake", False)):
        robot.wakeup(wait_timeout=1.5)
        if wakeup_settle_sec > 0.0:
            time.sleep(float(wakeup_settle_sec))

    sectors = max(1, int(n_sectors))
    eff_turn_sec = max(0.05, float(turn_sec))
    eff_max_turn_sec = max(18.0, eff_turn_sec * 6.0) if max_sector_turn_sec is None else max(eff_turn_sec, float(max_sector_turn_sec))
    sample_dt = max(0.03, float(flow_sample_sec))
    cum_yaw_deg = 0.0

    for k in range(sectors):
        if stop_check is not None and stop_check():
            break
        for target_pan in head_pans:
            if stop_check is not None and stop_check():
                break
            _move_head_pan_to(robot, int(target_pan))
            time.sleep(max(0.04, float(step_delay_sec)))
            fr = robot.capture_bgr(timeout_ms=600)
            if fr is not None:
                ang = int(round(wrap_angle_deg(cum_yaw_deg + int(target_pan) * float(pan_deg_per_step))))
                angle_frames[ang] = fr
        _move_head_pan_to(robot, 0)
        if stop_check is not None and stop_check():
            break

        if k + 1 < sectors:
            # Warten bis SmoothCam-Zentrierung fertig ist, dann sauberen Start-Frame holen
            time.sleep(0.12)
            prev_fr = robot.capture_bgr(timeout_ms=400) if use_visual_yaw else None
            robot.right()
            t0 = time.monotonic()
            turned_deg = 0.0
            visual_hits = 0
            aborted = False

            while True:
                if stop_check is not None and stop_check():
                    aborted = True
                    break
                elapsed = time.monotonic() - t0
                rem_fallback = eff_turn_sec - elapsed
                sleep_dt = min(sample_dt, max(0.01, rem_fallback)) if (not use_visual_yaw or visual_hits == 0) else sample_dt
                time.sleep(sleep_dt)
                elapsed = time.monotonic() - t0

                if use_visual_yaw:
                    cur_fr = robot.capture_bgr(timeout_ms=250)
                    if prev_fr is not None and cur_fr is not None:
                        dyaw, resp = estimate_yaw_step_deg(prev_fr, cur_fr, hfov_deg=hfov_deg)
                        if resp >= 0.12 and 0.15 < dyaw <= 25.0:
                            turned_deg += dyaw
                            visual_hits += 1
                    if cur_fr is not None:
                        prev_fr = cur_fr

                if progress_cb is not None:
                    progress_cb(
                        f"360°-Scan: Sektor {k + 1}/{sectors} | {turned_deg:.0f}°/{float(sector_turn_deg):.0f}° ({elapsed:.1f}s)"
                    )

                if use_visual_yaw and visual_hits >= 3 and turned_deg >= float(sector_turn_deg):
                    break
                if (not use_visual_yaw or visual_hits == 0) and elapsed >= eff_turn_sec:
                    break
                if elapsed >= eff_max_turn_sec:
                    break

            robot.stop_turn()
            if stop_settle_sec > 0.0:
                time.sleep(float(stop_settle_sec))
            cum_yaw_deg += turned_deg if (use_visual_yaw and visual_hits >= 3) else float(sector_turn_deg)
            if aborted:
                break

    if standby_after:
        if stop_settle_sec > 0.0:
            time.sleep(float(stop_settle_sec))
        robot.standby(wait_timeout=1.2, retries=3)

    return angle_frames


def draw_room_map_panel(
    room_map: RoomMap,
    planned_path: Sequence[tuple[int, int]] | None = None,
    last_loc: LocalizationResult | None = None,
    width: int = 340,
    height: int = 250,
) -> np.ndarray:
    """Zeichnet die persistente 12×12 Hex-Raumkarte inkl. Landmarken, Orten, Roboterpose und Wellenpfad."""
    panel = np.full((height, width, 3), (15, 23, 42), dtype=np.uint8)
    gw, gh = room_map.grid_w, room_map.grid_h
    margin_x, margin_top, margin_bot = 16.0, 28.0, 26.0
    usable_w = max(20.0, width - 2.0 * margin_x)
    usable_h = max(20.0, height - margin_top - margin_bot)

    def _rc_px(rr: float, cc: float) -> tuple[int, int]:
        u = (float(cc) + 0.5 + 0.5 * (int(round(rr)) & 1)) / (float(gw) + 0.5)
        v = (float(rr) + 0.5) / float(gh)
        return int(round(margin_x + u * usable_w)), int(round(margin_top + v * usable_h))

    cell_rad = max(5, int(round(min(usable_w / (gw + 1.0), usable_h / gh) * 0.44)))

    for rr in range(gh):
        for cc in range(gw):
            occ = int(room_map.occupancy[rr, cc])
            cx, cy = _rc_px(rr, cc)
            if occ == 0:
                col = (51, 65, 85) if (rr in (0, gh - 1) or cc in (0, gw - 1)) else (71, 85, 105)
                cv2.circle(panel, (cx, cy), cell_rad, col, thickness=-1, lineType=cv2.LINE_AA)
            elif occ == 1:
                cv2.circle(panel, (cx, cy), cell_rad, (30, 58, 95), thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(panel, (cx, cy), cell_rad, (56, 189, 248), thickness=1, lineType=cv2.LINE_AA)
            else:
                cv2.circle(panel, (cx, cy), max(2, cell_rad // 2), (30, 41, 59), thickness=-1, lineType=cv2.LINE_AA)

    # Geplanter ProveNet-Wellenpfad
    if planned_path and len(planned_path) >= 2:
        pts = np.array([_rc_px(r, c) for r, c in planned_path], dtype=np.int32)
        cv2.polylines(panel, [pts], False, (34, 197, 94), thickness=3, lineType=cv2.LINE_AA)

    # Gespeicherte Place-Knoten
    for place in room_map.places.values():
        px, py = _rc_px(*place.grid_rc)
        cv2.circle(panel, (px, py), max(4, cell_rad // 2 + 1), (250, 204, 21), thickness=1, lineType=cv2.LINE_AA)

    # Gespeicherte Objekt-Landmarken (Latent-Knoten)
    for node in room_map.landmarks.values():
        lx, ly = _rc_px(*node.grid_rc)
        bgr = (int(node.mean_rgb[2]), int(node.mean_rgb[1]), int(node.mean_rgb[0]))
        cv2.circle(panel, (lx, ly), cell_rad + 1, bgr, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(panel, (lx, ly), cell_rad + 1, (248, 250, 252), thickness=1, lineType=cv2.LINE_AA)
        short = node.landmark_id.replace("obj_", "O")
        cls_tag = node.class_id.replace("class_", "C") if node.class_id else node.shape_hint[:3]
        cv2.putText(
            panel,
            f"{short}/{cls_tag}",
            (max(4, lx - 16), max(18, ly - cell_rad - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

    # Roboterpose (Pfeil)
    rr, cc = room_map.xy_to_grid(*room_map.robot_pose[:2])
    rx, ry = _rc_px(rr, cc)
    hr = math.radians(room_map.robot_pose[2])
    ax = int(round(rx + math.cos(hr) * (cell_rad + 9)))
    ay = int(round(ry + math.sin(hr) * (cell_rad + 9)))
    cv2.circle(panel, (rx, ry), cell_rad, (2, 132, 199), thickness=-1, lineType=cv2.LINE_AA)
    cv2.arrowedLine(panel, (rx, ry), (ax, ay), (56, 189, 248), thickness=2, tipLength=0.45, line_type=cv2.LINE_AA)

    cv2.putText(
        panel,
        f"Raumkarte | Obj={len(room_map.landmarks)} Kls={len(room_map.class_memory.classes)} Orte={len(room_map.places)}",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    if last_loc is not None and last_loc.method != "none":
        foot = f"Loc [{last_loc.method}] conf={last_loc.confidence:.2f} -> ({last_loc.pos_xy[0]:+.2f},{last_loc.pos_xy[1]:+.2f})"
    else:
        foot = f"Pose=({room_map.robot_pose[0]:+.2f},{room_map.robot_pose[1]:+.2f}) h={room_map.robot_pose[2]:+.0f}deg"
    cv2.putText(
        panel,
        foot,
        (10, height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    return panel
