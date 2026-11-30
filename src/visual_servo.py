"""Experiment 25: End-to-End 2D Visual-Servoing (Kamera -> 16-Bit Latent -> Zertifizierter Motor-Servo)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import numpy as np

from src.compression_tasks import (
    build_l2_mod_latent_cert_genome,
    decode_latent_words,
    verify_latent_encoder_formal,
)
from src.export import (
    compile_and_verify_c99,
    estimate_hardware_resources,
    export_to_c99,
    export_to_verilog,
    export_verilog_testbench,
    measure_c_object_size,
)
from src.isa import Op, Src, encode_instruction
from src.prove import AIGManager, BV16, prove_always_true, unroll_stack_symbolic
from src.stack import LayerStack
from src.topology import BatchedTopology, HexGrid2D, Ring1D
from src.vision_tasks import _AdamOptimizer, _Conv2d3x3, _LinearLayer


def build_motor_servo_cert_genome(mod_len: int = 8) -> np.ndarray:
    """6-Befehle-Homogen-ROM (`9.0 B`, `L1_hom`) für exakten 3-Wege-Signum-Servo on `Ring1D(2)`.

    Eingang: `i_down = [target, robot]`.
    Ausgang `L0.o[0]` nach `ticks = 6`:
      - `0x0001 (+1)` falls `target > robot`
      - `0x0000 ( 0)` falls `target == robot`
      - `0xFFFF (-1)` falls `target < robot`
    """
    if mod_len < 6:
        raise ValueError(f"mod_len must be >= 6, got {mod_len}")
    g = np.zeros((1, mod_len), dtype=np.uint16)
    g[0, :6] = np.asarray(
        [
            encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0),
            encode_instruction(Op.COND_LT, Src.O, 0, Src.N0, 0),
            encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),
            encode_instruction(Op.SELECT, Src.O, 1, Src.O, 0),
            encode_instruction(Op.SHR, Src.N0, 0, Src.N0, 0),
            encode_instruction(Op.SELECT, Src.O, 1, Src.O, 0),
        ],
        dtype=np.uint16,
    )
    return g


def run_motor_servo_provenet(
    target_coords: np.ndarray,
    robot_coords: np.ndarray,
    motor_genome: np.ndarray | None = None,
) -> np.ndarray:
    """Führt den zertifizierten 9.0-B-Motor-Servo vektorisiert über beliebige `(...,)`-Achsen aus."""
    t_arr = np.asarray(target_coords, dtype=np.uint16)
    r_arr = np.asarray(robot_coords, dtype=np.uint16)
    if t_arr.shape != r_arr.shape:
        raise ValueError(f"Shape mismatch: target={t_arr.shape}, robot={r_arr.shape}")

    flat_t = t_arr.ravel()
    flat_r = r_arr.ravel()
    n_axes = int(flat_t.size)
    g = build_motor_servo_cert_genome() if motor_genome is None else motor_genome
    btopo = BatchedTopology(Ring1D(2), n_axes)
    stack = LayerStack(
        topology=btopo,
        num_layers=1,
        autonomous_top=True,
        num_mods=1,
        mod_len=int(g.shape[1]),
        init_mode="zero",
        shared_genome=g,
    )
    i_down = np.stack((flat_t, flat_r), axis=1).ravel()
    for _ in range(6):
        stack.step(i_down_bottom=i_down)

    c0_idx = np.arange(n_axes, dtype=np.intp) * 2
    signed = stack.o[0, c0_idx].astype(np.int16).astype(np.int32)
    return signed.reshape(t_arr.shape)


@dataclass(frozen=True)
class VisualServoConfig:
    """Konfiguration eines Closed-Loop 2D-Visual-Servoing-Regimes."""

    name: str
    height: int = 8
    width: int = 8
    quadrants: tuple[int, ...] = (0, 1, 2, 3)
    n_noise: int = 0
    steps: int = 24
    move_every: int = 4
    n_episodes: int = 60
    vision_ticks: int = 44


def render_hex_camera_frame(
    height: int,
    width: int,
    pos_r: int,
    pos_c: int,
    orient_cls: int,
    n_noise: int = 0,
    isolated_noise: bool = True,
    rng: np.random.Generator | None = None,
    topo: HexGrid2D | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rendert ein einzelnes (evtl. verrauschtes) Hex-Kamera-Frame `(image, sensor_words)`."""
    grid = HexGrid2D(width, height) if topo is None else topo
    nbrs = grid.neighbors
    center = int(pos_r) * width + int(pos_c)
    obj_cells = {center}
    axis_pairs = ((0, 3), (1, 4), (2, 5))
    if 0 <= int(orient_cls) <= 2:
        a, b = axis_pairs[int(orient_cls)]
        obj_cells.update((int(nbrs[center, a]), int(nbrs[center, b])))
    else:
        obj_cells.update(int(nbrs[center, k]) for k in range(6))

    active = set(obj_cells)
    if n_noise > 0:
        r_gen = np.random.default_rng(0) if rng is None else rng
        forbidden = set(obj_cells)
        if isolated_noise:
            for oc in obj_cells:
                forbidden.update(int(nbrs[oc, k]) for k in range(6))
        avail = [c for c in range(height * width) if c not in forbidden]
        r_gen.shuffle(avail)
        picked: list[int] = []
        for cand in avail:
            if len(picked) >= n_noise:
                break
            if isolated_noise and any(cand in [int(nbrs[pk, k]) for k in range(6)] for pk in picked):
                continue
            picked.append(cand)
        active.update(picked)

    img = np.zeros((height, width), dtype=np.float32)
    swords = np.zeros(height * width, dtype=np.uint16)
    for c_on in active:
        rr, cc = c_on // width, c_on % width
        img[rr, cc] = 1.0
        swords[c_on] = np.uint16((1 << 15) | (rr << 8) | (cc << 4) | 1)
    return img, swords


def _interior_quadrant_pool(height: int, width: int, quadrants: tuple[int, ...]) -> list[tuple[int, int]]:
    q_map: dict[int, list[tuple[int, int]]] = {0: [], 1: [], 2: [], 3: []}
    for rr in range(1, height - 1):
        for cc in range(1, width - 1):
            q = (2 if rr >= height // 2 else 0) + (1 if cc >= width // 2 else 0)
            q_map[q].append((rr, cc))
    pool = [pt for q in quadrants for pt in q_map[int(q)]]
    if not pool:
        raise ValueError(f"Empty interior pool for ({height}, {width}), quadrants={quadrants}")
    return pool


def _generate_episodes_initial_states(
    cfg: VisualServoConfig, seed: int
) -> list[dict[str, Any]]:
    """Erzeugt deterministische Startzustände & Ziel-Trajektorien für faire A/B-Tests."""
    rng = np.random.default_rng(seed)
    pool = _interior_quadrant_pool(cfg.height, cfg.width, cfg.quadrants)
    all_pool = _interior_quadrant_pool(cfg.height, cfg.width, (0, 1, 2, 3))
    topo = HexGrid2D(cfg.width, cfg.height)
    episodes: list[dict[str, Any]] = []

    drift_dirs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1))
    for ep in range(cfg.n_episodes):
        tr, tc = pool[int(rng.integers(0, len(pool)))]
        t_cls = int(rng.integers(0, 4))

        # Robot startet typischerweise weit weg (im Rahmen des inneren Bereichs)
        cands = [pt for pt in all_pool if abs(pt[0] - tr) + abs(pt[1] - tc) >= 2]
        rr0, rc0 = cands[int(rng.integers(0, len(cands)))] if cands else (1, 1)
        r_ori0 = (t_cls + int(rng.integers(1, 4))) % 4

        dr, dc = drift_dirs[int(rng.integers(0, len(drift_dirs)))]
        # Ziel-Trajektorie vorab simulieren (innerhalb der Ziel-Quadranten oder Innenbereich)
        t_traj: list[tuple[int, int, int]] = []
        noise_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(cfg.steps)]
        cur_tr, cur_tc = tr, tc
        allowed_set = set(pool)
        for t in range(cfg.steps):
            if t > 0 and cfg.move_every > 0 and t % cfg.move_every == 0:
                nxt_r, nxt_c = cur_tr + dr, cur_tc + dc
                if (nxt_r, nxt_c) not in allowed_set:
                    dr, dc = -dr, -dc
                    nxt_r, nxt_c = cur_tr + dr, cur_tc + dc
                if (nxt_r, nxt_c) in allowed_set:
                    cur_tr, cur_tc = nxt_r, nxt_c
            t_traj.append((cur_tr, cur_tc, t_cls))

        episodes.append(
            {
                "ep": ep,
                "robot_init": (rr0, rc0, r_ori0),
                "target_traj": t_traj,
                "noise_seeds": noise_seeds,
                "topo": topo,
            }
        )
    return episodes


def _summarize_closed_loop(
    final_l1s: list[float],
    final_ori_hits: list[float],
    captures: list[bool],
    action_hits: list[float],
    latent_hits: list[float] | None = None,
) -> dict[str, float]:
    out = {
        "capture_rate": float(np.mean(captures)),
        "mean_final_l1": float(np.mean(final_l1s)),
        "ori_lock_acc": float(np.mean(final_ori_hits)),
        "action_acc": float(np.mean(action_hits)),
    }
    if latent_hits is not None:
        out["latent_exact_acc"] = float(np.mean(latent_hits))
    return out


def run_closed_loop_provenet(
    cfg: VisualServoConfig,
    vision_genome: np.ndarray | None = None,
    motor_genome: np.ndarray | None = None,
    seed: int = 101,
) -> dict[str, float]:
    """Closed-Loop End-to-End ProveNet: `Kamera -> L2_mod Latent -> L1_hom Motor Servo`."""
    vg = build_l2_mod_latent_cert_genome() if vision_genome is None else vision_genome
    mg = build_motor_servo_cert_genome() if motor_genome is None else motor_genome
    episodes = _generate_episodes_initial_states(cfg, seed=seed)
    topo = episodes[0]["topo"]
    b = len(episodes)

    btopo_v = BatchedTopology(topo, b)
    v_stack = LayerStack(
        topology=btopo_v,
        num_layers=2,
        autonomous_top=True,
        num_mods=int(vg.shape[1]),
        mod_len=int(vg.shape[2]),
        init_mode="zero",
        coupling_mode="modulative",
        layer_genomes=vg,
    )
    btopo_m = BatchedTopology(Ring1D(2), b * 3)
    m_stack = LayerStack(
        topology=btopo_m,
        num_layers=1,
        autonomous_top=True,
        num_mods=1,
        mod_len=int(mg.shape[1]),
        init_mode="zero",
        shared_genome=mg,
    )

    n_c = topo.num_cells
    v_c0 = np.arange(b, dtype=np.intp) * n_c
    m_c0 = np.arange(b * 3, dtype=np.intp) * 2

    rr = np.array([e["robot_init"][0] for e in episodes], dtype=np.int32)
    rc = np.array([e["robot_init"][1] for e in episodes], dtype=np.int32)
    r_ori = np.array([e["robot_init"][2] for e in episodes], dtype=np.int32)

    all_l1: list[np.ndarray] = []
    all_ori_hit: list[np.ndarray] = []
    exact_reached = np.zeros(b, dtype=bool)
    action_hits: list[float] = []
    latent_hits: list[float] = []

    for t in range(cfg.steps):
        swords = np.empty((b, n_c), dtype=np.uint16)
        tr_t = np.empty(b, dtype=np.int32)
        tc_t = np.empty(b, dtype=np.int32)
        to_t = np.empty(b, dtype=np.int32)
        for i, ep in enumerate(episodes):
            tr_i, tc_i, to_i = ep["target_traj"][t]
            tr_t[i], tc_t[i], to_t[i] = tr_i, tc_i, to_i
            _, sw = render_hex_camera_frame(
                cfg.height, cfg.width, tr_i, tc_i, to_i,
                n_noise=cfg.n_noise, isolated_noise=True,
                rng=np.random.default_rng(ep["noise_seeds"][t]),
                topo=topo,
            )
            swords[i] = sw

        # Reset Vision Stack & run cellular wave
        v_stack.o.fill(0)
        v_stack.cond.fill(False)
        assert v_stack.layer_pc is not None and v_stack.layer_mod is not None
        v_stack.layer_pc.fill(0)
        v_stack.layer_mod.fill(0)
        i_flat = swords.ravel()
        for _ in range(cfg.vision_ticks):
            v_stack.step(i_down_bottom=i_flat)

        o_l0_c0 = v_stack.o[0, v_c0]
        o_l1_c0 = v_stack.o[1, v_c0]
        valid = ((o_l0_c0 >> np.uint16(15)) & np.uint16(1)) == 1
        pr, pc, pcls = decode_latent_words(o_l0_c0, o_l1_c0)
        valid_joint = valid & (pr == tr_t) & (pc == tc_t) & (pcls == to_t)
        latent_hits.append(float(np.mean(valid_joint)))

        # Fail-Safe: bei ungültigem Frame target = robot -> Befehl (0, 0, 0)
        tgt_r = np.where(valid & (pcls >= 0), pr, rr)
        tgt_c = np.where(valid & (pcls >= 0), pc, rc)
        tgt_o = np.where(valid & (pcls >= 0), pcls, r_ori)

        # Motor Servo Chip (6 Zellen pro Episode)
        m_stack.o.fill(0)
        m_stack.cond.fill(False)
        assert m_stack.pc is not None and m_stack.mod is not None
        m_stack.pc.fill(0)
        m_stack.mod.fill(0)
        m_in = np.stack((tgt_r, rr, tgt_c, rc, tgt_o, r_ori), axis=1).astype(np.uint16).ravel()
        for _ in range(6):
            m_stack.step(i_down_bottom=m_in)
        cmds = m_stack.o[0, m_c0].astype(np.int16).astype(np.int32).reshape(b, 3)

        oracle = np.stack(
            (np.sign(tr_t - rr), np.sign(tc_t - rc), np.sign(to_t - r_ori)), axis=1
        )
        action_hits.append(float(np.mean(np.all(cmds == oracle, axis=1))))

        rr = np.clip(rr + cmds[:, 0], 1, cfg.height - 2)
        rc = np.clip(rc + cmds[:, 1], 1, cfg.width - 2)
        r_ori = np.clip(r_ori + cmds[:, 2], 0, 3)

        l1 = np.abs(tr_t - rr) + np.abs(tc_t - rc)
        ori_ok = r_ori == to_t
        exact_reached |= (l1 == 0) & ori_ok
        all_l1.append(l1.astype(np.float64))
        all_ori_hit.append(ori_ok.astype(np.float64))

    l1_mat = np.stack(all_l1, axis=1)        # (B, T)
    ori_mat = np.stack(all_ori_hit, axis=1)  # (B, T)
    tail = max(1, min(6, cfg.steps // 3))
    caps = [
        bool(exact_reached[i] and np.all(l1_mat[i, -tail:] <= 1.0) and np.all(ori_mat[i, -tail:] > 0.5))
        for i in range(b)
    ]
    return _summarize_closed_loop(
        final_l1s=l1_mat[:, -tail:].mean(axis=1).tolist(),
        final_ori_hits=ori_mat[:, -tail:].mean(axis=1).tolist(),
        captures=caps,
        action_hits=action_hits,
        latent_hits=latent_hits,
    )


def _resize_nn_image(img: np.ndarray, out_h: int = 8, out_w: int = 8) -> np.ndarray:
    """Nearest-Neighbor-Resampling einer `(H, W)`-Kameraaufnahme für fixgroße NN-Baselines."""
    in_h, in_w = img.shape
    if in_h == out_h and in_w == out_w:
        return img.astype(np.float64)
    ri = np.clip(np.rint(np.linspace(0, in_h - 1, out_h)).astype(int), 0, in_h - 1)
    ci = np.clip(np.rint(np.linspace(0, in_w - 1, out_w)).astype(int), 0, in_w - 1)
    return img[np.ix_(ri, ci)].astype(np.float64)


class VisionServoMLP:
    """End-to-End Pixel+State MLP (`64+3 -> 64 -> 9` Aktions-Logits für 3 Achsen × `{-1, 0, +1}`)."""

    def __init__(self, height: int = 8, width: int = 8, hidden: int = 64, rng: np.random.Generator | None = None) -> None:
        r = np.random.default_rng(0) if rng is None else rng
        self.height = int(height)
        self.width = int(width)
        self.l1 = _LinearLayer(self.height * self.width + 3, hidden, r)
        self.l2 = _LinearLayer(hidden, 9, r)
        self._mask1: np.ndarray | None = None

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for p in self.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def params_list(self) -> list[np.ndarray]:
        return self.l1.params_list() + self.l2.params_list()

    def forward(self, images: np.ndarray, robot_state: np.ndarray) -> np.ndarray:
        x_img = images.reshape(images.shape[0], -1).astype(np.float64)
        x = np.concatenate((x_img, robot_state.astype(np.float64)), axis=1)
        h1 = self.l1.forward(x)
        self._mask1 = h1 > 0.0
        return self.l2.forward(h1 * self._mask1)

    def backward(self, dy: np.ndarray) -> list[np.ndarray]:
        assert self._mask1 is not None
        dh1, g2 = self.l2.backward(dy)
        _, g1 = self.l1.backward(dh1 * self._mask1)
        return g1 + g2


class VisionServoCNN:
    """End-to-End Pixel+State CNN (`3x3 Conv(8)` + ReLU + State -> `9` Aktions-Logits)."""

    def __init__(self, height: int = 8, width: int = 8, channels: int = 8, rng: np.random.Generator | None = None) -> None:
        r = np.random.default_rng(0) if rng is None else rng
        self.height = int(height)
        self.width = int(width)
        self.channels = int(channels)
        self.conv = _Conv2d3x3(1, self.channels, r)
        self.head = _LinearLayer(self.channels * self.height * self.width + 3, 9, r)
        self._mask_c: np.ndarray | None = None

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for p in self.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def params_list(self) -> list[np.ndarray]:
        return self.conv.params_list() + self.head.params_list()

    def forward(self, images: np.ndarray, robot_state: np.ndarray) -> np.ndarray:
        x = images[:, None, :, :].astype(np.float64)
        h = self.conv.forward(x)
        self._mask_c = h > 0.0
        flat = (h * self._mask_c).reshape(images.shape[0], -1)
        feat = np.concatenate((flat, robot_state.astype(np.float64)), axis=1)
        return self.head.forward(feat)

    def backward(self, dy: np.ndarray) -> list[np.ndarray]:
        assert self._mask_c is not None
        dfeat, g_h = self.head.backward(dy)
        n_conv = self.channels * self.height * self.width
        dflat = dfeat[:, :n_conv]
        dh = dflat.reshape(dy.shape[0], self.channels, self.height, self.width) * self._mask_c
        _, g_c = self.conv.backward(dh)
        return g_c + g_h


def train_vision_servo_nn(
    model: VisionServoMLP | VisionServoCNN,
    n_samples: int = 480,
    quadrants: tuple[int, ...] = (0, 3),
    epochs: int = 140,
    lr: float = 5e-3,
    seed: int = 19,
) -> list[float]:
    """Trainiert eine Pixel->Motor-NN-Baseline auf sauberen 8x8-Frames aus `Q0/Q3`."""
    rng = np.random.default_rng(seed)
    h, w = model.height, model.width
    topo = HexGrid2D(w, h)
    pool = _interior_quadrant_pool(h, w, quadrants)

    imgs = np.zeros((n_samples, h, w), dtype=np.float32)
    r_state = np.zeros((n_samples, 3), dtype=np.float64)
    y_idx = np.zeros((n_samples, 3), dtype=np.int32)  # Klasse in {0:-1, 1:0, 2:+1}
    for i in range(n_samples):
        tr, tc = pool[int(rng.integers(0, len(pool)))]
        to = int(rng.integers(0, 4))
        img, _ = render_hex_camera_frame(h, w, tr, tc, to, n_noise=0, topo=topo)
        imgs[i] = img
        rr = int(rng.integers(1, h - 1))
        rc = int(rng.integers(1, w - 1))
        ro = int(rng.integers(0, 4))
        r_state[i] = (rr / float(h - 1), rc / float(w - 1), ro / 3.0)
        y_idx[i, 0] = int(np.sign(tr - rr)) + 1
        y_idx[i, 1] = int(np.sign(tc - rc)) + 1
        y_idx[i, 2] = int(np.sign(to - ro)) + 1

    opt = _AdamOptimizer(model.params_list(), lr=lr, wd=1e-4)
    losses: list[float] = []
    idx_b = np.arange(n_samples)
    for _ in range(epochs):
        out = model.forward(imgs, r_state)  # (B, 9)
        dy = np.zeros_like(out)
        total_loss = 0.0
        for ax in range(3):
            logits = out[:, ax * 3 : (ax + 1) * 3]
            sh = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(sh)
            pr = ex / np.sum(ex, axis=1, keepdims=True)
            total_loss += float(-np.mean(np.log(np.maximum(1e-12, pr[idx_b, y_idx[:, ax]]))))
            grad_ax = pr.copy()
            grad_ax[idx_b, y_idx[:, ax]] -= 1.0
            dy[:, ax * 3 : (ax + 1) * 3] = grad_ax / float(n_samples)
        losses.append(total_loss / 3.0)
        opt.step(model.backward(dy))
    return losses


def run_closed_loop_nn(
    model: VisionServoMLP | VisionServoCNN,
    cfg: VisualServoConfig,
    seed: int = 101,
) -> dict[str, float]:
    """Closed-Loop-Auswertung einer trainierten Pixel->Motor-NN-Baseline."""
    episodes = _generate_episodes_initial_states(cfg, seed=seed)
    topo = episodes[0]["topo"]
    b = len(episodes)

    rr = np.array([e["robot_init"][0] for e in episodes], dtype=np.int32)
    rc = np.array([e["robot_init"][1] for e in episodes], dtype=np.int32)
    r_ori = np.array([e["robot_init"][2] for e in episodes], dtype=np.int32)

    all_l1: list[np.ndarray] = []
    all_ori_hit: list[np.ndarray] = []
    exact_reached = np.zeros(b, dtype=bool)
    action_hits: list[float] = []

    for t in range(cfg.steps):
        imgs = np.empty((b, model.height, model.width), dtype=np.float64)
        tr_t = np.empty(b, dtype=np.int32)
        tc_t = np.empty(b, dtype=np.int32)
        to_t = np.empty(b, dtype=np.int32)
        for i, ep in enumerate(episodes):
            tr_i, tc_i, to_i = ep["target_traj"][t]
            tr_t[i], tc_t[i], to_t[i] = tr_i, tc_i, to_i
            im, _ = render_hex_camera_frame(
                cfg.height, cfg.width, tr_i, tc_i, to_i,
                n_noise=cfg.n_noise, isolated_noise=True,
                rng=np.random.default_rng(ep["noise_seeds"][t]),
                topo=topo,
            )
            imgs[i] = _resize_nn_image(im, model.height, model.width)

        r_state = np.stack(
            (rr / float(cfg.height - 1), rc / float(cfg.width - 1), r_ori / 3.0), axis=1
        )
        out = model.forward(imgs, r_state)
        cmds = np.stack(
            [np.argmax(out[:, ax * 3 : (ax + 1) * 3], axis=1) - 1 for ax in range(3)], axis=1
        ).astype(np.int32)

        oracle = np.stack(
            (np.sign(tr_t - rr), np.sign(tc_t - rc), np.sign(to_t - r_ori)), axis=1
        )
        action_hits.append(float(np.mean(np.all(cmds == oracle, axis=1))))

        rr = np.clip(rr + cmds[:, 0], 1, cfg.height - 2)
        rc = np.clip(rc + cmds[:, 1], 1, cfg.width - 2)
        r_ori = np.clip(r_ori + cmds[:, 2], 0, 3)

        l1 = np.abs(tr_t - rr) + np.abs(tc_t - rc)
        ori_ok = r_ori == to_t
        exact_reached |= (l1 == 0) & ori_ok
        all_l1.append(l1.astype(np.float64))
        all_ori_hit.append(ori_ok.astype(np.float64))

    l1_mat = np.stack(all_l1, axis=1)
    ori_mat = np.stack(all_ori_hit, axis=1)
    tail = max(1, min(6, cfg.steps // 3))
    caps = [
        bool(exact_reached[i] and np.all(l1_mat[i, -tail:] <= 1.0) and np.all(ori_mat[i, -tail:] > 0.5))
        for i in range(b)
    ]
    return _summarize_closed_loop(
        final_l1s=l1_mat[:, -tail:].mean(axis=1).tolist(),
        final_ori_hits=ori_mat[:, -tail:].mean(axis=1).tolist(),
        captures=caps,
        action_hits=action_hits,
    )


def rollout_visual_servo_episode(
    cfg: VisualServoConfig,
    nn_model: VisionServoMLP | VisionServoCNN,
    ep_idx: int = 0,
    seed: int = 202,
) -> list[dict[str, Any]]:
    """Protokolliert eine einzelne Visual-Servoing-Episode Schritt für Schritt (ProveNet vs. NN)."""
    episodes = _generate_episodes_initial_states(cfg, seed=seed)
    ep = episodes[int(ep_idx) % len(episodes)]
    topo: HexGrid2D = ep["topo"]
    vg = build_l2_mod_latent_cert_genome()
    mg = build_motor_servo_cert_genome()

    rr_p, rc_p, ro_p = ep["robot_init"]
    rr_n, rc_n, ro_n = ep["robot_init"]

    v_stack = LayerStack(
        topology=topo, num_layers=2, autonomous_top=True,
        num_mods=int(vg.shape[1]), mod_len=int(vg.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=vg,
    )
    m_stack = LayerStack(
        topology=BatchedTopology(Ring1D(2), 3), num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=int(mg.shape[1]), init_mode="zero", shared_genome=mg,
    )
    m_c0 = np.array([0, 2, 4], dtype=np.intp)

    frames: list[dict[str, Any]] = []
    for t in range(cfg.steps):
        tr, tc, to = ep["target_traj"][t]
        img, sw = render_hex_camera_frame(
            cfg.height, cfg.width, tr, tc, to,
            n_noise=cfg.n_noise, isolated_noise=True,
            rng=np.random.default_rng(ep["noise_seeds"][t]),
            topo=topo,
        )

        # ProveNet
        v_stack.o.fill(0)
        v_stack.cond.fill(False)
        assert v_stack.layer_pc is not None and v_stack.layer_mod is not None
        v_stack.layer_pc.fill(0)
        v_stack.layer_mod.fill(0)
        for _ in range(cfg.vision_ticks):
            v_stack.step(i_down_bottom=sw)
        o0 = v_stack.o[0, :1]
        o1 = v_stack.o[1, :1]
        pr_arr, pc_arr, pcls_arr = decode_latent_words(o0, o1)
        pr_i, pc_i, pcls_i = int(pr_arr[0]), int(pc_arr[0]), int(pcls_arr[0])

        m_stack.o.fill(0)
        m_stack.cond.fill(False)
        assert m_stack.pc is not None and m_stack.mod is not None
        m_stack.pc.fill(0)
        m_stack.mod.fill(0)
        m_in = np.array([pr_i, rr_p, pc_i, rc_p, pcls_i, ro_p], dtype=np.uint16)
        for _ in range(6):
            m_stack.step(i_down_bottom=m_in)
        cmd_p = m_stack.o[0, m_c0].astype(np.int16).astype(np.int32)

        # NN Baseline
        rs_n = np.array([[rr_n / float(cfg.height - 1), rc_n / float(cfg.width - 1), ro_n / 3.0]], dtype=np.float64)
        out_n = nn_model.forward(_resize_nn_image(img, nn_model.height, nn_model.width)[None, :, :], rs_n)
        cmd_n = np.array([int(np.argmax(out_n[0, ax * 3 : (ax + 1) * 3])) - 1 for ax in range(3)], dtype=np.int32)

        frames.append(
            {
                "step": t,
                "image": img.copy(),
                "o_l0_grid": v_stack.o[0].reshape(cfg.height, cfg.width).copy(),
                "target": (tr, tc, to),
                "provenet_robot_before": (rr_p, rc_p, ro_p),
                "nn_robot_before": (rr_n, rc_n, ro_n),
                "provenet_cmd": tuple(int(v) for v in cmd_p),
                "nn_cmd": tuple(int(v) for v in cmd_n),
                "latent_decoded": (pr_i, pc_i, pcls_i),
            }
        )
        rr_p = int(np.clip(rr_p + int(cmd_p[0]), 1, cfg.height - 2))
        rc_p = int(np.clip(rc_p + int(cmd_p[1]), 1, cfg.width - 2))
        ro_p = int(np.clip(ro_p + int(cmd_p[2]), 0, 3))

        rr_n = int(np.clip(rr_n + int(cmd_n[0]), 1, cfg.height - 2))
        rc_n = int(np.clip(rc_n + int(cmd_n[1]), 1, cfg.width - 2))
        ro_n = int(np.clip(ro_n + int(cmd_n[2]), 0, 3))

    return frames


def _pack_proof_entry(res: Any) -> dict[str, Any]:
    return {
        "status": res.status,
        "tier": res.tier,
        "vars": res.cone_vars,
        "gates": res.cone_gates,
        "time_sec": res.time_sec,
    }


def verify_visual_servo_formal(
    vision_genome: np.ndarray | None = None,
    motor_genome: np.ndarray | None = None,
) -> dict[str, Any]:
    """Formale End-to-End-Verifikation von Kamera-Latent (5/5) + Motor-Servo + Lyapunov-Kontraktion."""
    vg = build_l2_mod_latent_cert_genome() if vision_genome is None else vision_genome
    mg = build_motor_servo_cert_genome() if motor_genome is None else motor_genome
    vision_res = verify_latent_encoder_formal(vg)

    # Thm-VS-2: target > robot => o0 == 0x0001 über alle 2^32 uint16-Paare
    mgr2 = AIGManager()
    t2 = mgr2.new_bv16("target")
    r2 = mgr2.new_bv16("robot")
    tr2 = unroll_stack_symbolic(
        mgr2, Ring1D(2), mg, num_layers=1, ticks=6,
        i_down_per_tick=[[t2, r2] for _ in range(6)], o_init_mode="zero",
    )
    gt_cond = mgr2.bv_ult(r2, t2)
    eq_pos1 = mgr2.bv_eq(tr2.o_layers[0][0], mgr2.bv_const(1))
    thm2 = prove_always_true(mgr2, mgr2.or_(gt_cond ^ 1, eq_pos1))

    # Thm-VS-3: target < robot => o0 == 0xFFFF über alle 2^32 uint16-Paare
    mgr3 = AIGManager()
    t3 = mgr3.new_bv16("target")
    r3 = mgr3.new_bv16("robot")
    tr3 = unroll_stack_symbolic(
        mgr3, Ring1D(2), mg, num_layers=1, ticks=6,
        i_down_per_tick=[[t3, r3] for _ in range(6)], o_init_mode="zero",
    )
    lt_cond = mgr3.bv_ult(t3, r3)
    eq_neg1 = mgr3.bv_eq(tr3.o_layers[0][0], mgr3.bv_const(0xFFFF))
    thm3 = prove_always_true(mgr3, mgr3.or_(lt_cond ^ 1, eq_neg1))

    # Thm-VS-4: target == robot => o0 == 0x0000 über alle 2^16 Koordinaten
    mgr4 = AIGManager()
    t4 = mgr4.new_bv16("x")
    tr4 = unroll_stack_symbolic(
        mgr4, Ring1D(2), mg, num_layers=1, ticks=6,
        i_down_per_tick=[[t4, t4] for _ in range(6)], o_init_mode="zero",
    )
    thm4 = prove_always_true(mgr4, mgr4.bv_eq(tr4.o_layers[0][0], mgr4.bv_const(0)))

    # Thm-VS-5: Strikte Lyapunov-Abstandskontraktion über alle 4-Bit-Gitterkoordinaten (0..15)^2
    mgr5 = AIGManager()
    t4b = tuple(mgr5.new_var(f"tg[{i}]") for i in range(4)) + (0,) * 12
    r4b = tuple(mgr5.new_var(f"rb[{i}]") for i in range(4)) + (0,) * 12
    tr5 = unroll_stack_symbolic(
        mgr5, Ring1D(2), mg, num_layers=1, ticks=6,
        i_down_per_tick=[[t4b, r4b] for _ in range(6)], o_init_mode="zero",
    )
    u_bv = tr5.o_layers[0][0]
    r_next = mgr5.bv_add(r4b, u_bv)

    def _bv_sub(a: BV16, b: BV16) -> BV16:
        return mgr5.bv_add(a, mgr5.bv_add(mgr5.bv_not(b), mgr5.bv_const(1)))

    def _abs_diff_8(a: BV16, b: BV16) -> BV16:
        d_ab = _bv_sub(a, b)
        d_ba = _bv_sub(b, a)
        return mgr5.bv_mux(mgr5.bv_ult(a, b), d_ba, d_ab)

    dist_before = _abs_diff_8(t4b, r4b)
    dist_after = _abs_diff_8(t4b, r_next)
    neq = mgr5.bv_eq(t4b, r4b) ^ 1
    decreases_by_1 = mgr5.bv_eq(mgr5.bv_add(dist_after, mgr5.bv_const(1)), dist_before)
    thm5 = prove_always_true(mgr5, mgr5.or_(neq ^ 1, decreases_by_1))

    motor_theorems = {
        "thm2_gt_pos1": _pack_proof_entry(thm2),
        "thm3_lt_neg1": _pack_proof_entry(thm3),
        "thm4_eq_zero": _pack_proof_entry(thm4),
        "thm5_lyapunov_contraction": _pack_proof_entry(thm5),
    }
    all_ok = bool(vision_res["all_proved"]) and all(v["status"] == "PROVED" for v in motor_theorems.values())
    return {
        "vision": vision_res,
        "motor": motor_theorems,
        "all_proved": all_ok,
    }


def export_and_verify_visual_servo_hw(
    export_dir: Path,
    n_test_frames: int = 100,
    seed: int = 303,
) -> dict[str, Any]:
    """Exportiert Vision- & Motor-Chips nach C99 + Verilog und verifiziert den End-to-End C99-Build."""
    export_dir.mkdir(parents=True, exist_ok=True)
    vg = build_l2_mod_latent_cert_genome()
    mg = build_motor_servo_cert_genome()
    topo_v = HexGrid2D(8, 8)
    topo_m = BatchedTopology(Ring1D(2), 3)

    v_hw = estimate_hardware_resources(vg, topo_v, num_layers=2, coupling_mode="modulative")
    m_hw = estimate_hardware_resources(mg, topo_m, num_layers=1, coupling_mode="opcode")

    v_c = export_to_c99(
        "visual_servo_vision", vg, topo_v, num_layers=2, coupling_mode="modulative",
        ticks=44, out_cell=0, certificate_summary="5/5 PROVED (Exp. 24/25)",
    )
    m_c = export_to_c99(
        "visual_servo_motor", mg, topo_m, num_layers=1, coupling_mode="opcode",
        ticks=6, out_cell=0, certificate_summary="4/4 PROVED (Signum + Lyapunov, Exp. 25)",
    )
    (export_dir / "visual_servo_vision.c").write_text(v_c, encoding="utf-8")
    (export_dir / "visual_servo_motor.c").write_text(m_c, encoding="utf-8")

    # Verilog-2001 + Testbenches generieren
    (export_dir / "visual_servo_vision.v").write_text(
        export_to_verilog("visual_servo_vision", vg, topo_v, num_layers=2, coupling_mode="modulative"),
        encoding="utf-8",
    )
    (export_dir / "visual_servo_motor.v").write_text(
        export_to_verilog("visual_servo_motor", mg, topo_m, num_layers=1, coupling_mode="opcode"),
        encoding="utf-8",
    )

    # Testvektoren erzeugen (verrauschte 8x8 Kamera + Motor-Zustände)
    rng = np.random.default_rng(seed)
    v_inputs = np.empty((n_test_frames, 64), dtype=np.uint16)
    m_inputs = np.empty((n_test_frames, 6), dtype=np.uint16)
    py_cmds = np.empty((n_test_frames, 3), dtype=np.int32)
    v_ref_out = np.empty(8, dtype=np.uint16)

    v_stack = LayerStack(
        topology=topo_v, num_layers=2, autonomous_top=True,
        num_mods=int(vg.shape[1]), mod_len=int(vg.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=vg,
    )
    for vi in range(n_test_frames):
        tr = int(rng.integers(1, 7))
        tc = int(rng.integers(1, 7))
        to = int(rng.integers(0, 4))
        _, sw = render_hex_camera_frame(8, 8, tr, tc, to, n_noise=3, isolated_noise=True, rng=rng, topo=topo_v)
        v_inputs[vi] = sw
        rr, rc, ro = int(rng.integers(1, 7)), int(rng.integers(1, 7)), int(rng.integers(0, 4))

        v_stack.o.fill(0)
        v_stack.cond.fill(False)
        assert v_stack.layer_pc is not None and v_stack.layer_mod is not None
        v_stack.layer_pc.fill(0)
        v_stack.layer_mod.fill(0)
        for _ in range(44):
            v_stack.step(i_down_bottom=sw)
        if vi < 8:
            v_ref_out[vi] = v_stack.o[0, 0]
        pr_a, pc_a, pcls_a = decode_latent_words(v_stack.o[0, :1], v_stack.o[1, :1])
        pr_i, pc_i, pcls_i = int(pr_a[0]), int(pc_a[0]), int(pcls_a[0])
        tgt_r = pr_i if pcls_i >= 0 else rr
        tgt_c = pc_i if pcls_i >= 0 else rc
        tgt_o = pcls_i if pcls_i >= 0 else ro
        m_inputs[vi] = np.array([tgt_r, rr, tgt_c, rc, tgt_o, ro], dtype=np.uint16)
        py_cmds[vi] = run_motor_servo_provenet(
            np.array([tgt_r, tgt_c, tgt_o]), np.array([rr, rc, ro]), motor_genome=mg
        )

    v_c99 = compile_and_verify_c99(
        v_c, "visual_servo_vision", vg, topo_v, v_inputs[:24],
        num_layers=2, coupling_mode="modulative", ticks=44, bench_iters=20_000,
    )
    m_c99 = compile_and_verify_c99(
        m_c, "visual_servo_motor", mg, topo_m, m_inputs[:48],
        num_layers=1, coupling_mode="opcode", ticks=6, bench_iters=100_000,
    )
    (export_dir / "visual_servo_vision_tb.v").write_text(
        export_verilog_testbench("visual_servo_vision", topo_v, v_inputs[:8], v_ref_out, ticks=44),
        encoding="utf-8",
    )
    (export_dir / "visual_servo_motor_tb.v").write_text(
        export_verilog_testbench(
            "visual_servo_motor", topo_m, m_inputs[:8],
            py_cmds[:8, 0].astype(np.int16).astype(np.uint16), ticks=6,
        ),
        encoding="utf-8",
    )

    # Kombinierter End-to-End C99 Pipeline-Treiber in TemporaryDirectory
    cam_rows = ",\n    ".join(
        "{" + ", ".join(f"0x{int(v_inputs[vi, c]):04X}u" for c in range(64)) + "}"
        for vi in range(n_test_frames)
    )
    rob_rows = ",\n    ".join(
        f"{{{int(m_inputs[vi, 1])}u, {int(m_inputs[vi, 3])}u, {int(m_inputs[vi, 5])}u}}"
        for vi in range(n_test_frames)
    )
    exp_rows = ",\n    ".join(
        f"{{{int(py_cmds[vi, 0])}, {int(py_cmds[vi, 1])}, {int(py_cmds[vi, 2])}}}"
        for vi in range(n_test_frames)
    )

    comb_driver = f"""#include <stdio.h>
#include <stdint.h>
#include <windows.h>
#include "visual_servo_vision.c"
#include "visual_servo_motor.c"

static const uint16_t CAM_FRAMES[{n_test_frames}][64] = {{
    {cam_rows}
}};
static const uint16_t ROBOT_STATES[{n_test_frames}][3] = {{
    {rob_rows}
}};
static const int32_t EXP_CMDS[{n_test_frames}][3] = {{
    {exp_rows}
}};

static void e2e_step(
    visual_servo_vision_state_t *vst,
    visual_servo_motor_state_t *mst,
    const uint16_t cam[64],
    const uint16_t rob[3],
    int32_t out_cmd[3]
) {{
    visual_servo_vision_reset(vst);
    (void)visual_servo_vision_run_ticks(vst, cam, 44u);
    uint16_t z_pose = vst->o[0][0];
    uint16_t z_ori  = vst->o[1][0];
    uint16_t pr = (uint16_t)((z_pose >> 8u) & 0x0Fu);
    uint16_t pc = (uint16_t)((z_pose >> 4u) & 0x0Fu);
    uint16_t obits = (uint16_t)((z_ori >> 1u) & 0x07u);
    uint16_t pcls = 0u;
    if (obits == 4u) pcls = 0u;
    else if (obits == 2u) pcls = 1u;
    else if (obits == 1u) pcls = 2u;
    else if (obits == 7u) pcls = 3u;
    else pcls = rob[2];

    uint16_t minput[6] = {{ pr, rob[0], pc, rob[1], pcls, rob[2] }};
    visual_servo_motor_reset(mst);
    (void)visual_servo_motor_run_ticks(mst, minput, 6u);
    out_cmd[0] = (int32_t)(int16_t)mst->o[0][0];
    out_cmd[1] = (int32_t)(int16_t)mst->o[0][2];
    out_cmd[2] = (int32_t)(int16_t)mst->o[0][4];
}}

int main(void) {{
    visual_servo_vision_state_t vst;
    visual_servo_motor_state_t mst;
    uint32_t mismatches = 0u;
    int32_t cmd[3];
    for (int vi = 0; vi < {n_test_frames}; ++vi) {{
        e2e_step(&vst, &mst, CAM_FRAMES[vi], ROBOT_STATES[vi], cmd);
        if (cmd[0] != EXP_CMDS[vi][0] || cmd[1] != EXP_CMDS[vi][1] || cmd[2] != EXP_CMDS[vi][2]) {{
            ++mismatches;
        }}
    }}
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    volatile int32_t sink = 0;
    QueryPerformanceCounter(&t0);
    for (int it = 0; it < 2000; ++it) {{
        e2e_step(&vst, &mst, CAM_FRAMES[it % {n_test_frames}], ROBOT_STATES[it % {n_test_frames}], cmd);
        sink += cmd[0] + cmd[1] + cmd[2];
    }}
    QueryPerformanceCounter(&t1);
    double us_per_frame = ((double)(t1.QuadPart - t0.QuadPart) * 1e6) / ((double)freq.QuadPart * 2000.0);
    printf("E2E_MISMATCHES=%u US_PER_FRAME=%.3f SINK=%d\\n", mismatches, us_per_frame, (int)sink);
    return mismatches == 0u ? 0 : 2;
}}
"""
    with tempfile.TemporaryDirectory() as tmp_d:
        td = Path(tmp_d)
        (td / "visual_servo_vision.c").write_text(v_c, encoding="utf-8")
        (td / "visual_servo_motor.c").write_text(m_c, encoding="utf-8")
        comb_unit = td / "visual_servo_combined.c"
        comb_unit.write_text('#include "visual_servo_vision.c"\n#include "visual_servo_motor.c"\n', encoding="utf-8")
        comb_sz = measure_c_object_size(comb_unit)
        drv_p = td / "e2e_drv.c"
        exe_p = td / "e2e_drv.exe"
        drv_p.write_text(comb_driver, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", str(drv_p), "-o", str(exe_p)],
            check=True, capture_output=True, text=True,
        )
        proc = subprocess.run([str(exe_p)], check=True, capture_output=True, text=True)
        m = re.search(r"E2E_MISMATCHES=(\d+)\s+US_PER_FRAME=([0-9.]+)", proc.stdout)
        if not m:
            raise RuntimeError(f"Unexpected E2E C99 output: {proc.stdout!r}")
        e2e_res = {
            "mismatches": int(m.group(1)),
            "frames_checked": n_test_frames,
            "us_per_frame": float(m.group(2)),
            **comb_sz,
        }

    return {
        "vision_hw": v_hw,
        "motor_hw": m_hw,
        "vision_c99": v_c99,
        "motor_c99": m_c99,
        "e2e_c99": e2e_res,
    }
