"""Farbunabhängige Objekt-Entdeckung (24B ProveNet-Zellnetz) & unüberwachte Objekt-Klassenbildung im Latent-Space."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.camera_frontend import HexRetinaConfig, HexRetinaFrontend
from src.isa import Op, Src, encode_instruction
from src.stack import LayerStack
from src.topology import HexGrid2D


# ---------------------------------------------------------------------------
# ProveNet 24-Byte 2-Modul Zell-Segmentierer (Multi-Objekt Connected Components)
# ---------------------------------------------------------------------------


def build_provenet_cc_segmenter_genome(mod_len: int = 16) -> np.ndarray:
    """Erzeugt ein 2-Modul 12-Bit-Zellnetz (16 aktive Befehle = 24.0 B) für Hex-Komponenten-Labeling.

    Modul 0 (Router):
      - Hintergrundzellen (`down == 0`): `COND_NZ(down)` bleibt `False` -> verharrt ewig in Modul 0 mit `o == 0`
        (kein Auslaufen / Null-Leck über 1-Zellen-Hintergrundlücken).
      - Vordergrundzellen (`down = (2 * (cid + 1)) | 1`, immer ungerade): `MOD(down)` springt in Modul 1.
    Modul 1 (Max-Label-Welle):
      - `COND_LT(o, down)`, `SELECT(down, o)` -> lädt eigene ID.
      - Für `N0..N5`: `COND_LT(o, Nk)`, `SELECT(Nk, o)` -> propagiert größte Komponenten-ID synchron über das Objekt.
    """
    if int(mod_len) < 14:
        raise ValueError(f"mod_len must be >= 14, got {mod_len}")
    g = np.zeros((2, int(mod_len)), dtype=np.uint16)

    # Modul 0: Gated Switch anhand ungerader Vordergrund-Eingabe
    g[0, 0] = encode_instruction(Op.COND_NZ, Src.DOWN, 0, Src.O, 0)
    g[0, 1] = encode_instruction(Op.MOD, Src.DOWN, 0, Src.O, 0)

    # Modul 1: Synchrone Maximum-Welle über HexGrid2D-Nachbarn
    prog1 = [
        encode_instruction(Op.COND_LT, Src.O, 0, Src.DOWN, 0),
        encode_instruction(Op.SELECT, Src.DOWN, 0, Src.O, 0),
    ]
    for nb_src in (Src.N0, Src.N1, Src.N2, Src.N3, Src.N4, Src.N5):
        prog1.append(encode_instruction(Op.COND_LT, Src.O, 0, nb_src, 0))
        prog1.append(encode_instruction(Op.SELECT, nb_src, 0, Src.O, 0))
    g[1, : len(prog1)] = np.asarray(prog1, dtype=np.uint16)
    return g


@dataclass
class ObjectProposal:
    component_id: int
    cells_rc: list[tuple[int, int]]
    centroid_rc: tuple[float, float]
    centroid_xy: tuple[float, float]
    bbox_xywh: tuple[int, int, int, int]
    fill_ratio: float


def segment_objects_provenet(
    salient_mask: np.ndarray,
    topo: HexGrid2D | None = None,
    img_shape: tuple[int, int] = (480, 640),
    min_cells: int = 2,
    ticks: int | None = None,
) -> tuple[np.ndarray, list[ObjectProposal]]:
    """Segmentiert beliebig viele getrennte Objekte auf `HexGrid2D` mit dem 24B-ProveNet-Genom."""
    mask = np.asarray(salient_mask, dtype=bool)
    h, w = int(mask.shape[0]), int(mask.shape[1])
    grid = HexGrid2D(w, h) if topo is None else topo
    if grid.height != h or grid.width != w:
        raise ValueError(f"salient_mask shape {(h, w)} does not match topology {(grid.height, grid.width)}")

    # Randring bleibt 0, damit Torus-Wrapping von HexGrid2D gegenüberliegende Bildränder nie verbindet
    interior_mask = mask.copy()
    if h >= 3 and w >= 3:
        interior_mask[0, :] = False
        interior_mask[-1, :] = False
        interior_mask[:, 0] = False
        interior_mask[:, -1] = False

    flat_fg = interior_mask.ravel()
    i_down = np.zeros(grid.num_cells, dtype=np.uint16)
    fg_idx = np.flatnonzero(flat_fg)
    if fg_idx.size == 0:
        return np.zeros((h, w), dtype=np.uint16), []

    i_down[fg_idx] = ((2 * (fg_idx + 1)) | 1).astype(np.uint16)

    genome = build_provenet_cc_segmenter_genome(mod_len=16)
    st = LayerStack(
        grid,
        num_layers=1,
        autonomous_top=True,
        num_mods=2,
        mod_len=16,
        init_mode="zero",
        shared_genome=genome,
    )
    n_ticks = (2 + (h + w) * 16) if ticks is None else max(4, int(ticks))
    for _ in range(n_ticks):
        st.step(i_down_bottom=i_down)

    labels_2d = np.where(interior_mask, st.o[0].reshape(h, w), np.uint16(0)).astype(np.uint16)
    img_h, img_w = int(img_shape[0]), int(img_shape[1])

    proposals: list[ObjectProposal] = []
    unique_ids = [int(v) for v in np.unique(labels_2d) if int(v) != 0]
    for cid in unique_ids:
        rr, cc = np.where(labels_2d == cid)
        if rr.size < int(min_cells):
            continue
        cells_rc = [(int(r), int(c)) for r, c in zip(rr.tolist(), cc.tolist())]
        mean_r = float(np.mean(rr))
        mean_c = float(np.mean(cc))
        xs = ((cc.astype(np.float64) + 0.5 + 0.5 * (rr & 1)) / (float(w) + 0.5)) * float(img_w)
        ys = ((rr.astype(np.float64) + 0.5) / float(h)) * float(img_h)
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        cell_w = float(img_w) / float(w)
        cell_h = float(img_h) / float(h)
        x0 = max(0, int(math.floor(float(np.min(xs)) - 0.5 * cell_w)))
        y0 = max(0, int(math.floor(float(np.min(ys)) - 0.5 * cell_h)))
        x1 = min(img_w, int(math.ceil(float(np.max(xs)) + 0.5 * cell_w)))
        y1 = min(img_h, int(math.ceil(float(np.max(ys)) + 0.5 * cell_h)))
        proposals.append(
            ObjectProposal(
                component_id=cid,
                cells_rc=cells_rc,
                centroid_rc=(mean_r, mean_c),
                centroid_xy=(cx, cy),
                bbox_xywh=(x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
                fill_ratio=float(rr.size) / float(h * w),
            )
        )

    proposals.sort(key=lambda p: (-len(p.cells_rc), p.component_id))
    return labels_2d, proposals


def discover_frame_proposals(
    frame_bgr: np.ndarray,
    frontend: HexRetinaFrontend | None = None,
    min_cells: int = 2,
) -> tuple[np.ndarray, list[ObjectProposal]]:
    """Entdeckt alle farbunabhängig auffälligen Objekte im Kamerabild per `auto_salient` + ProveNet-CC."""
    fe_engine = (
        HexRetinaFrontend(
            HexRetinaConfig(
                height=12,
                width=12,
                mode="auto_salient",
                extraction="raw_threshold",
                sensitivity=0.35,
                min_response=28.0,
            )
        )
        if frontend is None
        else frontend
    )
    fe = fe_engine.process_frame(frame_bgr, color_order="bgr")
    return segment_objects_provenet(
        fe["active_mask"],
        topo=fe_engine.topo,
        img_shape=(int(frame_bgr.shape[0]), int(frame_bgr.shape[1])),
        min_cells=min_cells,
    )


# ---------------------------------------------------------------------------
# Unüberwachte Objekt-Klassenbildung im Latent-Space (Vigilanz + Split/Merge)
# ---------------------------------------------------------------------------

import math  # noqa: E402


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).ravel()
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-8:
        out = np.zeros_like(v, dtype=np.float32)
        if out.size > 0:
            out[0] = 1.0
        return out
    return (v / nrm).astype(np.float32)


@dataclass
class ObjectClassPrototype:
    class_id: str
    prototype: np.ndarray
    observations: int
    mean_rgb: tuple[int, int, int]
    shape_hint: str
    mean_cohesion: float = 1.0
    exemplars: list[list[float]] = field(default_factory=list)
    last_seen_ts: float = field(default_factory=time.time)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "prototype": [float(x) for x in self.prototype.tolist()],
            "observations": int(self.observations),
            "mean_rgb": [int(c) for c in self.mean_rgb],
            "shape_hint": self.shape_hint,
            "mean_cohesion": float(self.mean_cohesion),
            "exemplars": [[float(x) for x in ex] for ex in self.exemplars],
            "last_seen_ts": float(self.last_seen_ts),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ObjectClassPrototype:
        return cls(
            class_id=str(d["class_id"]),
            prototype=_l2_norm(np.asarray(d["prototype"], dtype=np.float32)),
            observations=int(d["observations"]),
            mean_rgb=(int(d["mean_rgb"][0]), int(d["mean_rgb"][1]), int(d["mean_rgb"][2])),
            shape_hint=str(d["shape_hint"]),
            mean_cohesion=float(d.get("mean_cohesion", 1.0)),
            exemplars=[[float(x) for x in ex] for ex in d.get("exemplars", [])],
            last_seen_ts=float(d.get("last_seen_ts", 0.0)),
            note=str(d.get("note", "")),
        )


class LatentClassMemory:
    """Unüberwachter Online-Objektklassenbildner (ART-Vigilanz + Schlaf-Merge/Split im Latent-Space)."""

    def __init__(
        self,
        vigilance: float = 0.86,
        merge_threshold: float = 0.93,
        split_threshold: float = 0.80,
        max_exemplars: int = 16,
    ) -> None:
        self.vigilance = float(vigilance)
        self.merge_threshold = float(merge_threshold)
        self.split_threshold = float(split_threshold)
        self.max_exemplars = max(4, int(max_exemplars))
        self.classes: dict[str, ObjectClassPrototype] = {}
        self._next_cls_idx = 0
        self._fovea_buffer: list[tuple[np.ndarray, str, np.ndarray]] = []

    def classify(self, latent: np.ndarray) -> tuple[str | None, float]:
        q = _l2_norm(latent)
        best_id: str | None = None
        best_sim = -1.0
        for cid, proto in self.classes.items():
            sim = float(np.dot(q, proto.prototype))
            if sim > best_sim:
                best_sim = sim
                best_id = cid
        if best_id is not None and best_sim >= self.vigilance:
            return best_id, best_sim
        return None, max(0.0, best_sim)

    def _next_class_id(self) -> str:
        cid = f"class_{self._next_cls_idx:02d}"
        while cid in self.classes:
            self._next_cls_idx += 1
            cid = f"class_{self._next_cls_idx:02d}"
        self._next_cls_idx += 1
        return cid

    def observe(
        self,
        latent: np.ndarray,
        mean_rgb: tuple[int, int, int],
        shape_hint: str,
        fovea_rgb: np.ndarray | None = None,
    ) -> tuple[ObjectClassPrototype, bool, float]:
        q = _l2_norm(latent)
        matched_id, sim = self.classify(q)
        now_ts = time.time()

        if matched_id is not None:
            proto = self.classes[matched_id]
            proto.prototype = _l2_norm(0.75 * proto.prototype + 0.25 * q)
            n = float(proto.observations)
            proto.mean_cohesion = float((proto.mean_cohesion * n + sim) / (n + 1.0))
            proto.observations += 1
            proto.mean_rgb = tuple(int(c) for c in mean_rgb)  # type: ignore[assignment]
            proto.shape_hint = str(shape_hint)
            proto.last_seen_ts = now_ts
            proto.exemplars.append([float(x) for x in q.tolist()])
            if len(proto.exemplars) > self.max_exemplars:
                proto.exemplars.pop(0)
            out_proto, is_new = proto, False
        else:
            cid = self._next_class_id()
            proto = ObjectClassPrototype(
                class_id=cid,
                prototype=q,
                observations=1,
                mean_rgb=tuple(int(c) for c in mean_rgb),  # type: ignore[assignment]
                shape_hint=str(shape_hint),
                mean_cohesion=1.0,
                exemplars=[[float(x) for x in q.tolist()]],
                last_seen_ts=now_ts,
            )
            self.classes[cid] = proto
            out_proto, is_new, sim = proto, True, 1.0

        if fovea_rgb is not None:
            self._fovea_buffer.append((np.asarray(fovea_rgb, dtype=np.uint8).copy(), out_proto.class_id, q.copy()))
            if len(self._fovea_buffer) > 64:
                self._fovea_buffer.pop(0)
        return out_proto, is_new, float(sim)

    def consolidate(self) -> dict[str, Any]:
        """Schlaf-Konsolidierung: verschmilzt überlappende Klassen und teilt heterogene Cluster auf."""
        merged: list[tuple[str, str]] = []
        split: list[tuple[str, str]] = []
        remap: dict[str, str] = {}

        # --- Pass 1: Merge sehr ähnlicher Prototypen ---
        while True:
            cids = list(self.classes.keys())
            best_pair: tuple[str, str] | None = None
            best_sim = -1.0
            for i in range(len(cids)):
                for j in range(i + 1, len(cids)):
                    ca, cb = cids[i], cids[j]
                    sim = float(np.dot(self.classes[ca].prototype, self.classes[cb].prototype))
                    if sim >= self.merge_threshold and sim > best_sim:
                        best_sim = sim
                        best_pair = (ca, cb)
            if best_pair is None:
                break
            ca, cb = best_pair
            pa, pb = self.classes[ca], self.classes[cb]
            keep, drop = (pa, pb) if pa.observations >= pb.observations else (pb, pa)
            wa, wb = float(keep.observations), float(drop.observations)
            keep.prototype = _l2_norm(wa * keep.prototype + wb * drop.prototype)
            keep.observations += drop.observations
            keep.exemplars = (keep.exemplars + drop.exemplars)[-self.max_exemplars :]
            keep.last_seen_ts = max(keep.last_seen_ts, drop.last_seen_ts)
            del self.classes[drop.class_id]
            remap[drop.class_id] = keep.class_id
            for k, v in list(remap.items()):
                if v == drop.class_id:
                    remap[k] = keep.class_id
            merged.append((drop.class_id, keep.class_id))

        # --- Pass 2: Split inhomogener Cluster über sphärisches 2-Means ---
        for cid in list(self.classes.keys()):
            proto = self.classes[cid]
            if len(proto.exemplars) < 4:
                continue
            exs = np.asarray(proto.exemplars, dtype=np.float32)
            norms = np.linalg.norm(exs, axis=1, keepdims=True)
            exs = exs / np.maximum(norms, 1e-8)
            sim_mat = exs @ exs.T
            min_idx = int(np.argmin(sim_mat))
            i0, i1 = divmod(min_idx, exs.shape[0])
            min_sim = float(sim_mat[i0, i1])
            if min_sim >= self.split_threshold:
                continue

            c0 = exs[i0].copy()
            c1 = exs[i1].copy()
            assign = np.zeros(exs.shape[0], dtype=np.int64)
            for _ in range(5):
                s0 = exs @ c0
                s1 = exs @ c1
                assign = (s1 > s0).astype(np.int64)
                if np.any(assign == 0):
                    c0 = _l2_norm(np.mean(exs[assign == 0], axis=0))
                if np.any(assign == 1):
                    c1 = _l2_norm(np.mean(exs[assign == 1], axis=0))

            n0 = int(np.sum(assign == 0))
            n1 = int(np.sum(assign == 1))
            if n0 < 2 or n1 < 2 or float(np.dot(c0, c1)) >= self.merge_threshold:
                continue

            proto.prototype = c0
            proto.observations = max(n0, int(round(proto.observations * (n0 / float(n0 + n1)))))
            proto.exemplars = [exs[k].tolist() for k in range(exs.shape[0]) if assign[k] == 0]
            proto.mean_cohesion = float(np.mean((exs[assign == 0] @ c0)))

            new_cid = self._next_class_id()
            self.classes[new_cid] = ObjectClassPrototype(
                class_id=new_cid,
                prototype=c1,
                observations=max(n1, int(round(proto.observations * (n1 / float(max(1, n0)))))),
                mean_rgb=proto.mean_rgb,
                shape_hint=proto.shape_hint,
                mean_cohesion=float(np.mean((exs[assign == 1] @ c1))),
                exemplars=[exs[k].tolist() for k in range(exs.shape[0]) if assign[k] == 1],
                last_seen_ts=proto.last_seen_ts,
                note=f"split_from:{cid}",
            )
            split.append((cid, new_cid))

        return {
            "merged": merged,
            "split": split,
            "remap": remap,
            "num_classes": len(self.classes),
        }

    def export_fovea_dataset(self, path: str | Path) -> Path:
        """Speichert gesammelte `32×32`-Fovea-Crops + Klassen-IDs für NetResearch-Training als `.npz`."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not self._fovea_buffer:
            np.savez(
                p,
                foveas=np.zeros((0, 3, 32, 32), dtype=np.uint8),
                latents=np.zeros((0, 20), dtype=np.float32),
                class_ids=np.asarray([], dtype=str),
            )
            return p
        foveas = np.stack([item[0] for item in self._fovea_buffer], axis=0)
        class_ids = np.asarray([item[1] for item in self._fovea_buffer], dtype=str)
        latents = np.stack([item[2] for item in self._fovea_buffer], axis=0)
        np.savez(p, foveas=foveas, latents=latents, class_ids=class_ids)
        return p

    def to_dict(self) -> dict[str, Any]:
        return {
            "vigilance": self.vigilance,
            "merge_threshold": self.merge_threshold,
            "split_threshold": self.split_threshold,
            "max_exemplars": self.max_exemplars,
            "next_cls_idx": self._next_cls_idx,
            "classes": {k: v.to_dict() for k, v in self.classes.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LatentClassMemory:
        mem = cls(
            vigilance=float(data.get("vigilance", 0.86)),
            merge_threshold=float(data.get("merge_threshold", 0.93)),
            split_threshold=float(data.get("split_threshold", 0.80)),
            max_exemplars=int(data.get("max_exemplars", 16)),
        )
        mem._next_cls_idx = int(data.get("next_cls_idx", 0))
        mem.classes = {k: ObjectClassPrototype.from_dict(v) for k, v in data.get("classes", {}).items()}
        return mem
