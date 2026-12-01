"""Experiment 27: End-to-End 3D-FCC Visual Servoing (3D Voxel-Kamera -> 3D Latent -> 4-Achsen Motor)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import numpy as np

from src.export import (
    compile_and_verify_c99,
    estimate_hardware_resources,
    export_to_c99,
    export_to_verilog,
    export_verilog_testbench,
    measure_c_object_size,
)
from src.fcc_tasks import (
    _FCC_CLS_NAMES,
    build_l2_mod_fcc_latent_cert_genome,
    decode_fcc_latent_words,
    fcc_interior_octant_pool,
    render_fcc_scene_frame,
    verify_fcc_latent_formal,
)
from src.stack import LayerStack
from src.topology import BatchedTopology, FCCGrid3D, Ring1D
from src.vision_tasks import _AdamOptimizer, _LinearLayer
from src.visual_servo import (
    build_motor_servo_cert_genome,
    run_motor_servo_provenet,
    verify_visual_servo_formal,
)


@dataclass(frozen=True)
class VisualServo3DConfig:
    """Konfiguration eines Closed-Loop 3D-FCC Visual-Servoing-Regimes."""

    name: str
    nx: int = 6
    octants: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    n_noise: int = 0
    steps: int = 24
    move_every: int = 4
    n_episodes: int = 50
    vision_ticks: int = 119


def _generate_3d_episodes(cfg: VisualServo3DConfig, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    topo = FCCGrid3D(cfg.nx, cfg.nx, cfg.nx)
    pool = fcc_interior_octant_pool(topo, cfg.octants)
    all_pool = fcc_interior_octant_pool(topo, (0, 1, 2, 3, 4, 5, 6, 7))
    allowed = set(pool)
    episodes: list[dict[str, Any]] = []

    for ep in range(cfg.n_episodes):
        t_idx = pool[int(rng.integers(0, len(pool)))]
        tx0, ty0, tz0 = (int(v) for v in topo.coords[t_idx])
        t_cls = int(rng.integers(0, 7))

        far_cands = [
            idx for idx in all_pool
            if abs(int(topo.coords[idx, 0]) - tx0)
            + abs(int(topo.coords[idx, 1]) - ty0)
            + abs(int(topo.coords[idx, 2]) - tz0) >= 2
        ]
        r_idx = far_cands[int(rng.integers(0, len(far_cands)))] if far_cands else all_pool[0]
        rx0, ry0, rz0 = (int(v) for v in topo.coords[r_idx])
        ro0 = (t_cls + int(rng.integers(1, 7))) % 7

        t_traj: list[tuple[int, int, int, int, int]] = []
        noise_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(cfg.steps)]
        cur_idx = t_idx
        for t in range(cfg.steps):
            if t > 0 and cfg.move_every > 0 and t % cfg.move_every == 0:
                valid_nbs = [int(v) for v in topo.neighbors[cur_idx] if int(v) in allowed]
                if valid_nbs:
                    cur_idx = valid_nbs[int(rng.integers(0, len(valid_nbs)))]
            cx, cy, cz = (int(v) for v in topo.coords[cur_idx])
            t_traj.append((cur_idx, cx, cy, cz, t_cls))

        episodes.append(
            {
                "ep": ep,
                "topo": topo,
                "robot_init": (rx0, ry0, rz0, ro0),
                "target_traj": t_traj,
                "noise_seeds": noise_seeds,
            }
        )
    return episodes


def _summarize_3d_closed_loop(
    l1_mat: np.ndarray,
    ori_mat: np.ndarray,
    exact_reached: np.ndarray,
    action_hits: list[float],
    tail: int,
    latent_hits: list[float] | None = None,
) -> dict[str, float]:
    caps = [
        bool(
            exact_reached[i]
            and np.all(l1_mat[i, -tail:] <= 2.0)
            and np.all(ori_mat[i, -tail:] > 0.5)
        )
        for i in range(l1_mat.shape[0])
    ]
    out = {
        "capture_rate": float(np.mean(caps)),
        "mean_final_l1": float(np.mean(l1_mat[:, -tail:])),
        "ori_lock_acc": float(np.mean(ori_mat[:, -tail:])),
        "action_acc": float(np.mean(action_hits)),
    }
    if latent_hits is not None:
        out["latent_exact_acc"] = float(np.mean(latent_hits))
    return out


def run_closed_loop_3d_provenet(
    cfg: VisualServo3DConfig,
    vision_genome: np.ndarray | None = None,
    motor_genome: np.ndarray | None = None,
    seed: int = 808,
) -> dict[str, float]:
    """Closed-Loop End-to-End 3D-FCC ProveNet: `3D Voxel -> 14-Bit Latent -> 12-Bit Motor (4 Achsen)`."""
    vg = build_l2_mod_fcc_latent_cert_genome() if vision_genome is None else vision_genome
    mg = build_motor_servo_cert_genome() if motor_genome is None else motor_genome
    episodes = _generate_3d_episodes(cfg, seed=seed)
    topo: FCCGrid3D = episodes[0]["topo"]
    b = len(episodes)
    n_c = topo.num_cells

    v_stack = LayerStack(
        topology=BatchedTopology(topo, b),
        num_layers=2,
        autonomous_top=True,
        num_mods=int(vg.shape[1]),
        mod_len=int(vg.shape[2]),
        init_mode="zero",
        coupling_mode="modulative",
        layer_genomes=vg,
        isa_bits=14,
    )
    m_stack = LayerStack(
        topology=BatchedTopology(Ring1D(2), b * 4),
        num_layers=1,
        autonomous_top=True,
        num_mods=1,
        mod_len=int(mg.shape[1]),
        init_mode="zero",
        shared_genome=mg,
        isa_bits=12,
    )

    v_c0 = np.arange(b, dtype=np.intp) * n_c
    m_c0 = np.arange(b * 4, dtype=np.intp) * 2

    rx = np.array([e["robot_init"][0] for e in episodes], dtype=np.int32)
    ry = np.array([e["robot_init"][1] for e in episodes], dtype=np.int32)
    rz = np.array([e["robot_init"][2] for e in episodes], dtype=np.int32)
    ro = np.array([e["robot_init"][3] for e in episodes], dtype=np.int32)

    all_l1: list[np.ndarray] = []
    all_ori: list[np.ndarray] = []
    exact_reached = np.zeros(b, dtype=bool)
    action_hits: list[float] = []
    latent_hits: list[float] = []

    for t in range(cfg.steps):
        swords = np.empty((b, n_c), dtype=np.uint16)
        tx_t = np.empty(b, dtype=np.int32)
        ty_t = np.empty(b, dtype=np.int32)
        tz_t = np.empty(b, dtype=np.int32)
        to_t = np.empty(b, dtype=np.int32)
        for i, ep in enumerate(episodes):
            c_idx, tx_i, ty_i, tz_i, to_i = ep["target_traj"][t]
            tx_t[i], ty_t[i], tz_t[i], to_t[i] = tx_i, ty_i, tz_i, to_i
            _, sw = render_fcc_scene_frame(
                topo, c_idx, to_i, n_noise=cfg.n_noise, isolated_noise=True,
                rng=np.random.default_rng(ep["noise_seeds"][t]),
            )
            swords[i] = sw

        v_stack.o.fill(0)
        v_stack.cond.fill(False)
        assert v_stack.layer_pc is not None and v_stack.layer_mod is not None
        v_stack.layer_pc.fill(0)
        v_stack.layer_mod.fill(0)
        i_flat = swords.ravel()
        for _ in range(cfg.vision_ticks):
            v_stack.step(i_down_bottom=i_flat)

        o0 = v_stack.o[0, v_c0]
        o1 = v_stack.o[1, v_c0]
        valid = ((o0 >> np.uint16(15)) & np.uint16(1)) == 1
        px, py, pz, pcls = decode_fcc_latent_words(o0, o1)
        latent_hits.append(float(np.mean(valid & (px == tx_t) & (py == ty_t) & (pz == tz_t) & (pcls == to_t))))

        ok_mask = valid & (pcls >= 0)
        tgt_x = np.where(ok_mask, px, rx)
        tgt_y = np.where(ok_mask, py, ry)
        tgt_z = np.where(ok_mask, pz, rz)
        tgt_o = np.where(ok_mask, pcls, ro)

        m_stack.o.fill(0)
        m_stack.cond.fill(False)
        assert m_stack.pc is not None and m_stack.mod is not None
        m_stack.pc.fill(0)
        m_stack.mod.fill(0)
        m_in = np.stack((tgt_x, rx, tgt_y, ry, tgt_z, rz, tgt_o, ro), axis=1).astype(np.uint16).ravel()
        for _ in range(6):
            m_stack.step(i_down_bottom=m_in)
        cmds = m_stack.o[0, m_c0].astype(np.int16).astype(np.int32).reshape(b, 4)

        oracle = np.stack(
            (np.sign(tx_t - rx), np.sign(ty_t - ry), np.sign(tz_t - rz), np.sign(to_t - ro)), axis=1
        )
        action_hits.append(float(np.mean(np.all(cmds == oracle, axis=1))))

        rx = np.clip(rx + cmds[:, 0], 1, cfg.nx - 2)
        ry = np.clip(ry + cmds[:, 1], 1, cfg.nx - 2)
        rz = np.clip(rz + cmds[:, 2], 1, cfg.nx - 2)
        ro = np.clip(ro + cmds[:, 3], 0, 6)

        l1 = np.abs(tx_t - rx) + np.abs(ty_t - ry) + np.abs(tz_t - rz)
        ori_ok = ro == to_t
        exact_reached |= (l1 == 0) & ori_ok
        all_l1.append(l1.astype(np.float64))
        all_ori.append(ori_ok.astype(np.float64))

    tail = max(1, min(6, cfg.steps // 3))
    return _summarize_3d_closed_loop(
        np.stack(all_l1, axis=1), np.stack(all_ori, axis=1), exact_reached, action_hits, tail, latent_hits
    )


def _project_fcc_voxels_to_ref(voxels: np.ndarray, src_topo: FCCGrid3D, dst_nx: int = 6) -> np.ndarray:
    """Projiziert `FCCGrid3D(nx,nx,nx)`-Voxel auf `FCCGrid3D(6,6,6)` (108 Zellen) für die 3D-MLP Baseline."""
    if src_topo.nx == dst_nx:
        return voxels.astype(np.float64)
    dst_topo = FCCGrid3D(dst_nx, dst_nx, dst_nx)
    out = np.zeros((voxels.shape[0], dst_topo.num_cells), dtype=np.float64)
    scale = float(dst_nx - 1) / float(max(1, src_topo.nx - 1))
    map_idx = np.empty(src_topo.num_cells, dtype=np.int32)
    for si in range(src_topo.num_cells):
        dx = int(np.clip(np.rint(src_topo.coords[si, 0] * scale), 0, dst_nx - 1))
        dy = int(np.clip(np.rint(src_topo.coords[si, 1] * scale), 0, dst_nx - 1))
        dz = int(np.clip(np.rint(src_topo.coords[si, 2] * scale), 0, dst_nx - 1))
        if (dx + dy + dz) % 2 != 0:
            dz = dz - 1 if dz > 0 else dz + 1
        map_idx[si] = dst_topo.coord_to_idx[(dx, dy, dz)]
    for si in range(src_topo.num_cells):
        out[:, map_idx[si]] = np.maximum(out[:, map_idx[si]], voxels[:, si])
    return out


class VisionServo3DMLP:
    """End-to-End 3D-Voxel+State MLP (`108 + 4 -> 96 -> 12` für 4 Achsen × `{-1, 0, +1}`)."""

    def __init__(self, in_cells: int = 108, hidden: int = 96, rng: np.random.Generator | None = None) -> None:
        r = np.random.default_rng(0) if rng is None else rng
        self.in_cells = int(in_cells)
        self.l1 = _LinearLayer(self.in_cells + 4, hidden, r)
        self.l2 = _LinearLayer(hidden, 12, r)
        self._mask1: np.ndarray | None = None

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for p in self.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def params_list(self) -> list[np.ndarray]:
        return self.l1.params_list() + self.l2.params_list()

    def forward(self, voxels: np.ndarray, robot_state: np.ndarray) -> np.ndarray:
        x = np.concatenate((voxels.astype(np.float64), robot_state.astype(np.float64)), axis=1)
        h1 = self.l1.forward(x)
        self._mask1 = h1 > 0.0
        return self.l2.forward(h1 * self._mask1)

    def backward(self, dy: np.ndarray) -> list[np.ndarray]:
        assert self._mask1 is not None
        dh1, g2 = self.l2.backward(dy)
        _, g1 = self.l1.backward(dh1 * self._mask1)
        return g1 + g2


def train_vision_servo_3d_nn(
    model: VisionServo3DMLP,
    n_samples: int = 480,
    octants: tuple[int, ...] = (0, 3, 5, 6),
    epochs: int = 140,
    lr: float = 5e-3,
    seed: int = 61,
) -> list[float]:
    rng = np.random.default_rng(seed)
    topo = FCCGrid3D(6, 6, 6)
    pool = fcc_interior_octant_pool(topo, octants)
    all_pool = fcc_interior_octant_pool(topo, (0, 1, 2, 3, 4, 5, 6, 7))

    vox = np.zeros((n_samples, topo.num_cells), dtype=np.float64)
    r_state = np.zeros((n_samples, 4), dtype=np.float64)
    y_idx = np.zeros((n_samples, 4), dtype=np.int32)
    for i in range(n_samples):
        c_t = pool[int(rng.integers(0, len(pool)))]
        tx, ty, tz = (int(v) for v in topo.coords[c_t])
        to = int(rng.integers(0, 7))
        v_i, _ = render_fcc_scene_frame(topo, c_t, to, n_noise=0)
        vox[i] = v_i

        c_r = all_pool[int(rng.integers(0, len(all_pool)))]
        rx, ry, rz = (int(v) for v in topo.coords[c_r])
        ro = int(rng.integers(0, 7))
        r_state[i] = (rx / 5.0, ry / 5.0, rz / 5.0, ro / 6.0)
        y_idx[i, 0] = int(np.sign(tx - rx)) + 1
        y_idx[i, 1] = int(np.sign(ty - ry)) + 1
        y_idx[i, 2] = int(np.sign(tz - rz)) + 1
        y_idx[i, 3] = int(np.sign(to - ro)) + 1

    opt = _AdamOptimizer(model.params_list(), lr=lr, wd=1e-4)
    losses: list[float] = []
    idx_b = np.arange(n_samples)
    for _ in range(epochs):
        out = model.forward(vox, r_state)
        dy = np.zeros_like(out)
        total_loss = 0.0
        for ax in range(4):
            logits = out[:, ax * 3 : (ax + 1) * 3]
            sh = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(sh)
            pr = ex / np.sum(ex, axis=1, keepdims=True)
            total_loss += float(-np.mean(np.log(np.maximum(1e-12, pr[idx_b, y_idx[:, ax]]))))
            g_ax = pr.copy()
            g_ax[idx_b, y_idx[:, ax]] -= 1.0
            dy[:, ax * 3 : (ax + 1) * 3] = g_ax / float(n_samples)
        losses.append(total_loss / 4.0)
        opt.step(model.backward(dy))
    return losses


def run_closed_loop_3d_nn(
    model: VisionServo3DMLP,
    cfg: VisualServo3DConfig,
    seed: int = 808,
) -> dict[str, float]:
    episodes = _generate_3d_episodes(cfg, seed=seed)
    topo: FCCGrid3D = episodes[0]["topo"]
    b = len(episodes)
    n_c = topo.num_cells

    rx = np.array([e["robot_init"][0] for e in episodes], dtype=np.int32)
    ry = np.array([e["robot_init"][1] for e in episodes], dtype=np.int32)
    rz = np.array([e["robot_init"][2] for e in episodes], dtype=np.int32)
    ro = np.array([e["robot_init"][3] for e in episodes], dtype=np.int32)

    all_l1: list[np.ndarray] = []
    all_ori: list[np.ndarray] = []
    exact_reached = np.zeros(b, dtype=bool)
    action_hits: list[float] = []
    denom = float(max(1, cfg.nx - 1))

    for t in range(cfg.steps):
        vox = np.empty((b, n_c), dtype=np.float32)
        tx_t = np.empty(b, dtype=np.int32)
        ty_t = np.empty(b, dtype=np.int32)
        tz_t = np.empty(b, dtype=np.int32)
        to_t = np.empty(b, dtype=np.int32)
        for i, ep in enumerate(episodes):
            c_idx, tx_i, ty_i, tz_i, to_i = ep["target_traj"][t]
            tx_t[i], ty_t[i], tz_t[i], to_t[i] = tx_i, ty_i, tz_i, to_i
            vi, _ = render_fcc_scene_frame(
                topo, c_idx, to_i, n_noise=cfg.n_noise, isolated_noise=True,
                rng=np.random.default_rng(ep["noise_seeds"][t]),
            )
            vox[i] = vi

        vox_proj = _project_fcc_voxels_to_ref(vox, topo, dst_nx=6)
        r_state = np.stack((rx / denom, ry / denom, rz / denom, ro / 6.0), axis=1)
        out = model.forward(vox_proj, r_state)
        cmds = np.stack(
            [np.argmax(out[:, ax * 3 : (ax + 1) * 3], axis=1) - 1 for ax in range(4)], axis=1
        ).astype(np.int32)

        oracle = np.stack(
            (np.sign(tx_t - rx), np.sign(ty_t - ry), np.sign(tz_t - rz), np.sign(to_t - ro)), axis=1
        )
        action_hits.append(float(np.mean(np.all(cmds == oracle, axis=1))))

        rx = np.clip(rx + cmds[:, 0], 1, cfg.nx - 2)
        ry = np.clip(ry + cmds[:, 1], 1, cfg.nx - 2)
        rz = np.clip(rz + cmds[:, 2], 1, cfg.nx - 2)
        ro = np.clip(ro + cmds[:, 3], 0, 6)

        l1 = np.abs(tx_t - rx) + np.abs(ty_t - ry) + np.abs(tz_t - rz)
        ori_ok = ro == to_t
        exact_reached |= (l1 == 0) & ori_ok
        all_l1.append(l1.astype(np.float64))
        all_ori.append(ori_ok.astype(np.float64))

    tail = max(1, min(6, cfg.steps // 3))
    return _summarize_3d_closed_loop(
        np.stack(all_l1, axis=1), np.stack(all_ori, axis=1), exact_reached, action_hits, tail
    )


def rollout_visual_servo_3d_episode(
    cfg: VisualServo3DConfig,
    nn_model: VisionServo3DMLP,
    ep_idx: int = 0,
    seed: int = 909,
) -> list[dict[str, Any]]:
    """Protokolliert eine einzelne 3D-FCC-Episode Schritt für Schritt (ProveNet 3D vs. 3D-MLP)."""
    episodes = _generate_3d_episodes(cfg, seed=seed)
    ep = episodes[int(ep_idx) % len(episodes)]
    topo: FCCGrid3D = ep["topo"]
    vg = build_l2_mod_fcc_latent_cert_genome()
    mg = build_motor_servo_cert_genome()

    rx_p, ry_p, rz_p, ro_p = ep["robot_init"]
    rx_n, ry_n, rz_n, ro_n = ep["robot_init"]

    v_stack = LayerStack(
        topology=topo, num_layers=2, autonomous_top=True,
        num_mods=int(vg.shape[1]), mod_len=int(vg.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=vg, isa_bits=14,
    )
    m_stack = LayerStack(
        topology=BatchedTopology(Ring1D(2), 4), num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=int(mg.shape[1]), init_mode="zero", shared_genome=mg, isa_bits=12,
    )
    m_c0 = np.array([0, 2, 4, 6], dtype=np.intp)
    denom = float(max(1, cfg.nx - 1))
    frames: list[dict[str, Any]] = []

    for t in range(cfg.steps):
        c_idx, tx, ty, tz, to = ep["target_traj"][t]
        vox, sw = render_fcc_scene_frame(
            topo, c_idx, to, n_noise=cfg.n_noise, isolated_noise=True,
            rng=np.random.default_rng(ep["noise_seeds"][t]),
        )
        v_stack.o.fill(0)
        v_stack.cond.fill(False)
        assert v_stack.layer_pc is not None and v_stack.layer_mod is not None
        v_stack.layer_pc.fill(0)
        v_stack.layer_mod.fill(0)
        for _ in range(cfg.vision_ticks):
            v_stack.step(i_down_bottom=sw)
        px_a, py_a, pz_a, pcls_a = decode_fcc_latent_words(v_stack.o[0, :1], v_stack.o[1, :1])
        px_i, py_i, pz_i, pcls_i = int(px_a[0]), int(py_a[0]), int(pz_a[0]), int(pcls_a[0])

        m_stack.o.fill(0)
        m_stack.cond.fill(False)
        assert m_stack.pc is not None and m_stack.mod is not None
        m_stack.pc.fill(0)
        m_stack.mod.fill(0)
        m_in = np.array([px_i, rx_p, py_i, ry_p, pz_i, rz_p, pcls_i, ro_p], dtype=np.uint16)
        for _ in range(6):
            m_stack.step(i_down_bottom=m_in)
        cmd_p = m_stack.o[0, m_c0].astype(np.int16).astype(np.int32)

        rs_n = np.array([[rx_n / denom, ry_n / denom, rz_n / denom, ro_n / 6.0]], dtype=np.float64)
        out_n = nn_model.forward(_project_fcc_voxels_to_ref(vox[None, :], topo, 6), rs_n)
        cmd_n = np.array([int(np.argmax(out_n[0, ax * 3 : (ax + 1) * 3])) - 1 for ax in range(4)], dtype=np.int32)

        frames.append(
            {
                "step": t,
                "topo": topo,
                "voxels": vox,
                "target": (tx, ty, tz, to),
                "provenet_robot": (rx_p, ry_p, rz_p, ro_p),
                "nn_robot": (rx_n, ry_n, rz_n, ro_n),
                "latent": (px_i, py_i, pz_i, pcls_i),
            }
        )
        rx_p = int(np.clip(rx_p + int(cmd_p[0]), 1, cfg.nx - 2))
        ry_p = int(np.clip(ry_p + int(cmd_p[1]), 1, cfg.nx - 2))
        rz_p = int(np.clip(rz_p + int(cmd_p[2]), 1, cfg.nx - 2))
        ro_p = int(np.clip(ro_p + int(cmd_p[3]), 0, 6))

        rx_n = int(np.clip(rx_n + int(cmd_n[0]), 1, cfg.nx - 2))
        ry_n = int(np.clip(ry_n + int(cmd_n[1]), 1, cfg.nx - 2))
        rz_n = int(np.clip(rz_n + int(cmd_n[2]), 1, cfg.nx - 2))
        ro_n = int(np.clip(ro_n + int(cmd_n[3]), 0, 6))

    return frames


def verify_visual_servo_3d_formal() -> dict[str, Any]:
    """Kombiniert 8/8 3D-FCC Latent-Beweise (14-Bit) + 4/4 Motor/Lyapunov-Beweise (12-Bit) = 12/12 PROVED."""
    vg = build_l2_mod_fcc_latent_cert_genome()
    mg = build_motor_servo_cert_genome()
    lat3d = verify_fcc_latent_formal(vg)
    mot2d = verify_visual_servo_formal(motor_genome=mg)["motor"]
    return {
        "vision_3d": lat3d,
        "motor_4axis": mot2d,
        "proved_count": (8 if lat3d["all_proved"] else 0) + sum(1 for v in mot2d.values() if v["status"] == "PROVED"),
        "all_proved": bool(lat3d["all_proved"]) and all(v["status"] == "PROVED" for v in mot2d.values()),
    }


def export_and_verify_visual_servo_3d_hw(
    export_dir: Path,
    n_test_frames: int = 60,
    seed: int = 707,
) -> dict[str, Any]:
    """Exportiert 14-Bit 3D-FCC Vision + 12-Bit 4-Achsen Motor nach C99/Verilog und verifiziert 0 Bit-Fehler."""
    export_dir.mkdir(parents=True, exist_ok=True)
    vg = build_l2_mod_fcc_latent_cert_genome()
    mg = build_motor_servo_cert_genome()
    topo_v = FCCGrid3D(6, 6, 6)
    topo_m = BatchedTopology(Ring1D(2), 4)

    v_hw = estimate_hardware_resources(vg, topo_v, num_layers=2, coupling_mode="modulative", isa_bits=14)
    m_hw = estimate_hardware_resources(mg, topo_m, num_layers=1, coupling_mode="opcode", isa_bits=12)

    v_c = export_to_c99(
        "fcc3d_latent_cert", vg, topo_v, num_layers=2, coupling_mode="modulative",
        ticks=119, out_cell=0, certificate_summary="8/8 PROVED (14-Bit 3D-FCC, Exp. 26/27)", isa_bits=14,
    )
    m_c = export_to_c99(
        "visual_servo_3d_motor", mg, topo_m, num_layers=1, coupling_mode="opcode",
        ticks=6, out_cell=0, certificate_summary="4/4 PROVED (4-Axis Lyapunov, Exp. 27)", isa_bits=12,
    )
    (export_dir / "fcc3d_latent_cert.c").write_text(v_c, encoding="utf-8")
    (export_dir / "visual_servo_3d_motor.c").write_text(m_c, encoding="utf-8")
    (export_dir / "visual_servo_3d_motor.v").write_text(
        export_to_verilog("visual_servo_3d_motor", mg, topo_m, num_layers=1, coupling_mode="opcode", isa_bits=12),
        encoding="utf-8",
    )

    rng = np.random.default_rng(seed)
    pool = fcc_interior_octant_pool(topo_v, (0, 1, 2, 3, 4, 5, 6, 7))
    v_inputs = np.empty((n_test_frames, topo_v.num_cells), dtype=np.uint16)
    m_inputs = np.empty((n_test_frames, 8), dtype=np.uint16)
    py_cmds = np.empty((n_test_frames, 4), dtype=np.int32)

    v_stack = LayerStack(
        topology=topo_v, num_layers=2, autonomous_top=True,
        num_mods=int(vg.shape[1]), mod_len=int(vg.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=vg, isa_bits=14,
    )
    for vi in range(n_test_frames):
        c_t = pool[int(rng.integers(0, len(pool)))]
        to = int(rng.integers(0, 7))
        _, sw = render_fcc_scene_frame(topo_v, c_t, to, n_noise=4, isolated_noise=True, rng=rng)
        v_inputs[vi] = sw
        c_r = pool[int(rng.integers(0, len(pool)))]
        rx, ry, rz = (int(v) for v in topo_v.coords[c_r])
        ro = int(rng.integers(0, 7))

        v_stack.o.fill(0)
        v_stack.cond.fill(False)
        assert v_stack.layer_pc is not None and v_stack.layer_mod is not None
        v_stack.layer_pc.fill(0)
        v_stack.layer_mod.fill(0)
        for _ in range(119):
            v_stack.step(i_down_bottom=sw)
        px_a, py_a, pz_a, pcls_a = decode_fcc_latent_words(v_stack.o[0, :1], v_stack.o[1, :1])
        px_i, py_i, pz_i, pcls_i = int(px_a[0]), int(py_a[0]), int(pz_a[0]), int(pcls_a[0])
        tx_s = px_i if pcls_i >= 0 else rx
        ty_s = py_i if pcls_i >= 0 else ry
        tz_s = pz_i if pcls_i >= 0 else rz
        to_s = pcls_i if pcls_i >= 0 else ro
        m_inputs[vi] = np.array([tx_s, rx, ty_s, ry, tz_s, rz, to_s, ro], dtype=np.uint16)
        py_cmds[vi] = run_motor_servo_provenet(
            np.array([tx_s, ty_s, tz_s, to_s]), np.array([rx, ry, rz, ro]), motor_genome=mg
        )

    (export_dir / "visual_servo_3d_motor_tb.v").write_text(
        export_verilog_testbench(
            "visual_servo_3d_motor", topo_m, m_inputs[:8],
            py_cmds[:8, 0].astype(np.int16).astype(np.uint16), ticks=6,
        ),
        encoding="utf-8",
    )
    m_c99 = compile_and_verify_c99(
        m_c, "visual_servo_3d_motor", mg, topo_m, m_inputs[:48],
        num_layers=1, coupling_mode="opcode", ticks=6, bench_iters=100_000, isa_bits=12,
    )

    cam_rows = ",\n    ".join(
        "{" + ", ".join(f"0x{int(v_inputs[vi, c]):04X}u" for c in range(topo_v.num_cells)) + "}"
        for vi in range(n_test_frames)
    )
    rob_rows = ",\n    ".join(
        f"{{{int(m_inputs[vi, 1])}u, {int(m_inputs[vi, 3])}u, {int(m_inputs[vi, 5])}u, {int(m_inputs[vi, 7])}u}}"
        for vi in range(n_test_frames)
    )
    exp_rows = ",\n    ".join(
        f"{{{int(py_cmds[vi, 0])}, {int(py_cmds[vi, 1])}, {int(py_cmds[vi, 2])}, {int(py_cmds[vi, 3])}}}"
        for vi in range(n_test_frames)
    )

    comb_driver = f"""#include <stdio.h>
#include <stdint.h>
#include <windows.h>
#include "fcc3d_latent_cert.c"
#include "visual_servo_3d_motor.c"

static const uint16_t CAM3D[{n_test_frames}][108] = {{
    {cam_rows}
}};
static const uint16_t ROB3D[{n_test_frames}][4] = {{
    {rob_rows}
}};
static const int32_t EXP3D[{n_test_frames}][4] = {{
    {exp_rows}
}};

static void e2e_3d_step(
    fcc3d_latent_cert_state_t *vst,
    visual_servo_3d_motor_state_t *mst,
    const uint16_t cam[108],
    const uint16_t rob[4],
    int32_t out_cmd[4]
) {{
    fcc3d_latent_cert_reset(vst);
    (void)fcc3d_latent_cert_run_ticks(vst, cam, 119u);
    uint16_t zp = vst->o[0][0];
    uint16_t zo = vst->o[1][0];
    uint16_t px = (uint16_t)((zp >> 9u) & 0x07u);
    uint16_t py = (uint16_t)((zp >> 6u) & 0x07u);
    uint16_t pz = (uint16_t)((zp >> 3u) & 0x07u);
    uint16_t mb = (uint16_t)((zo >> 1u) & 0x3Fu);
    uint16_t pcls = rob[3];
    if (mb == 32u) pcls = 0u;
    else if (mb == 16u) pcls = 1u;
    else if (mb == 8u) pcls = 2u;
    else if (mb == 4u) pcls = 3u;
    else if (mb == 2u) pcls = 4u;
    else if (mb == 1u) pcls = 5u;
    else if (mb == 63u) pcls = 6u;
    else {{ px = rob[0]; py = rob[1]; pz = rob[2]; }}

    uint16_t minput[8] = {{ px, rob[0], py, rob[1], pz, rob[2], pcls, rob[3] }};
    visual_servo_3d_motor_reset(mst);
    (void)visual_servo_3d_motor_run_ticks(mst, minput, 6u);
    out_cmd[0] = (int32_t)(int16_t)mst->o[0][0];
    out_cmd[1] = (int32_t)(int16_t)mst->o[0][2];
    out_cmd[2] = (int32_t)(int16_t)mst->o[0][4];
    out_cmd[3] = (int32_t)(int16_t)mst->o[0][6];
}}

int main(void) {{
    fcc3d_latent_cert_state_t vst;
    visual_servo_3d_motor_state_t mst;
    uint32_t mismatches = 0u;
    int32_t cmd[4];
    for (int vi = 0; vi < {n_test_frames}; ++vi) {{
        e2e_3d_step(&vst, &mst, CAM3D[vi], ROB3D[vi], cmd);
        for (int a = 0; a < 4; ++a) {{
            if (cmd[a] != EXP3D[vi][a]) ++mismatches;
        }}
    }}
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    volatile int32_t sink = 0;
    QueryPerformanceCounter(&t0);
    for (int it = 0; it < 500; ++it) {{
        e2e_3d_step(&vst, &mst, CAM3D[it % {n_test_frames}], ROB3D[it % {n_test_frames}], cmd);
        sink += cmd[0] + cmd[1] + cmd[2] + cmd[3];
    }}
    QueryPerformanceCounter(&t1);
    double us_per_frame = ((double)(t1.QuadPart - t0.QuadPart) * 1e6) / ((double)freq.QuadPart * 500.0);
    printf("E2E3D_MISMATCHES=%u US_PER_FRAME=%.3f SINK=%d\\n", mismatches, us_per_frame, (int)sink);
    return mismatches == 0u ? 0 : 2;
}}
"""
    with tempfile.TemporaryDirectory() as tmp_d:
        td = Path(tmp_d)
        (td / "fcc3d_latent_cert.c").write_text(v_c, encoding="utf-8")
        (td / "visual_servo_3d_motor.c").write_text(m_c, encoding="utf-8")
        comb_unit = td / "visual_servo_3d_combined.c"
        comb_unit.write_text('#include "fcc3d_latent_cert.c"\n#include "visual_servo_3d_motor.c"\n', encoding="utf-8")
        comb_sz = measure_c_object_size(comb_unit)
        drv_p = td / "e2e_3d_drv.c"
        exe_p = td / "e2e_3d_drv.exe"
        drv_p.write_text(comb_driver, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", str(drv_p), "-o", str(exe_p)],
            check=True, capture_output=True, text=True,
        )
        proc = subprocess.run([str(exe_p)], check=True, capture_output=True, text=True)
        m = re.search(r"E2E3D_MISMATCHES=(\d+)\s+US_PER_FRAME=([0-9.]+)", proc.stdout)
        if not m:
            raise RuntimeError(f"Unexpected E2E 3D C99 output: {proc.stdout!r}")
        e2e_res = {
            "mismatches": int(m.group(1)),
            "frames_checked": n_test_frames,
            "us_per_frame": float(m.group(2)),
            **comb_sz,
        }

    return {
        "vision_hw": v_hw,
        "motor_hw": m_hw,
        "motor_c99": m_c99,
        "e2e_c99": e2e_res,
    }
