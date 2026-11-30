"""Experiment 26: 3D-FCC Topologie (12 Nachbarn) & 14-Bit ISA — 3D Wellen-Skalierung & 3D Latent Encoder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.export import (
    compile_and_verify_c99,
    estimate_hardware_resources,
    export_to_c99,
    export_to_verilog,
    export_verilog_testbench,
)
from src.graph_np import GraphTopology
from src.isa import Op, Src14, encode_instruction_14
from src.prove import AIGManager, BV16, prove_always_true, unroll_stack_symbolic
from src.stack import LayerStack
from src.topology import BatchedTopology, FCCGrid3D
from src.vision_tasks import _AdamOptimizer, _LinearLayer

_FCC_CLS_NAMES = (
    "Axis_XY+", "Axis_XY-", "Axis_XZ+", "Axis_XZ-", "Axis_YZ+", "Axis_YZ-", "FCC_Cluster13"
)
_FCC_MASK_TO_CLS = {32: 0, 16: 1, 8: 2, 4: 3, 2: 4, 1: 5, 63: 6}


# ---------------------------------------------------------------------------
# Teil 1: 3D-FCC Hindernis-Wellenausbreitung & Skalierung (4x4x4 -> 8x8x8)
# ---------------------------------------------------------------------------


def build_fcc_wave_cert_genome(mod_len: int = 32) -> np.ndarray:
    """26-Befehle 14-Bit Homogen-ROM (`45.5 B`) für leckfreie 3D-FCC-Wellenausbreitung (`12` Nachbarn)."""
    if mod_len < 26:
        raise ValueError(f"mod_len must be >= 26, got {mod_len}")
    g = np.zeros((1, mod_len), dtype=np.uint16)
    prog = [
        encode_instruction_14(Op.COND_NZ, Src14.DOWN, 0, Src14.O, 0),
        encode_instruction_14(Op.OR, Src14.O, 0, Src14.DOWN, 0),
    ]
    nbrs_12 = (
        Src14.N0, Src14.N1, Src14.N2, Src14.N3, Src14.N4, Src14.N5,
        Src14.N6, Src14.N7, Src14.N8, Src14.N9, Src14.N10, Src14.N11,
    )
    for nb_src in nbrs_12:
        prog.append(encode_instruction_14(Op.OR, Src14.O, 0, nb_src, 0))
        prog.append(encode_instruction_14(Op.SELECT, Src14.O, 0, Src14.DOWN, 0))
    g[0, : len(prog)] = np.asarray(prog, dtype=np.uint16)
    return g


def fcc_bfs_reachable(walkable: np.ndarray, src: int, dst: int, neighbors: np.ndarray) -> bool:
    if not (walkable[src] and walkable[dst]):
        return False
    seen = np.zeros_like(walkable, dtype=bool)
    seen[src] = True
    q = [int(src)]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        if u == dst:
            return True
        for v in neighbors[u]:
            vi = int(v)
            if walkable[vi] and not seen[vi]:
                seen[vi] = True
                q.append(vi)
    return False


def evaluate_fcc_wave_scaling(
    nx: int,
    n_samples: int = 80,
    wall_prob: float = 0.45,
    sweeps: int = 6,
    seed: int = 17,
) -> dict[str, float]:
    """Evaluiert `build_fcc_wave_cert_genome` auf zufälligen 3D-FCC-Hindernissen gegen exakte 3D-BFS."""
    rng = np.random.default_rng(seed)
    topo = FCCGrid3D(nx, nx, nx)
    n_c = topo.num_cells
    g = build_fcc_wave_cert_genome(32)
    ticks = sweeps * 32

    i_down = np.zeros((n_samples, n_c), dtype=np.uint16)
    dsts = np.empty(n_samples, dtype=np.int32)
    labels = np.empty(n_samples, dtype=np.int32)

    for i in range(n_samples):
        walkable = rng.random(n_c) >= wall_prob
        src = int(rng.integers(0, n_c))
        dst = int(rng.integers(0, n_c))
        while dst == src:
            dst = int(rng.integers(0, n_c))
        walkable[src] = True
        walkable[dst] = True
        lbl = 1 if fcc_bfs_reachable(walkable, src, dst, topo.neighbors) else 0
        labels[i] = lbl
        dsts[i] = dst

        row = np.zeros(n_c, dtype=np.uint16)
        row[walkable] = np.uint16(0x7FFF)
        row[src] = np.uint16(0xFFFF)
        i_down[i] = row

    btopo = BatchedTopology(topo, n_samples)
    stack = LayerStack(
        topology=btopo, num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=32, init_mode="zero", shared_genome=g, isa_bits=14,
    )
    i_flat = i_down.ravel()
    for _ in range(ticks):
        stack.step(i_down_bottom=i_flat)

    dst_idx = np.arange(n_samples, dtype=np.intp) * n_c + dsts
    preds = ((stack.o[0, dst_idx] >> np.uint16(15)) & np.uint16(1)).astype(np.int32)
    acc = float(np.mean(preds == labels))
    pos_rate = float(np.mean(labels == 1))
    return {"nx": float(nx), "num_cells": float(n_c), "acc": acc, "pos_rate": pos_rate, "ticks": float(ticks)}


def verify_fcc_wave_formal(genome: np.ndarray | None = None) -> dict[str, Any]:
    """Beweist per 14-Bit `src/prove.py` Wall-Isolation (12 Nachbarn) & 1-Hop-Ausbreitung."""
    g = build_fcc_wave_cert_genome(32) if genome is None else genome
    # 13-Zellen-FCC-Stern: Zelle 0 im Zentrum, Nachbarn 1..12 = N0..N11
    nbrs = np.zeros((13, 12), dtype=np.int32)
    nbrs[0] = np.arange(1, 13, dtype=np.int32)
    for k in range(1, 13):
        nbrs[k, :] = k
        nbrs[k, (k - 1 + 6) % 12] = 0
    star13 = GraphTopology(nbrs)

    # Thm-FCC-W1: Wand-Zelle (down == 0) bleibt trotz beliebiger Nachbarwerte 0x0000
    mgr1 = AIGManager()
    z16 = mgr1.bv_const(0)
    nb_syms = [mgr1.new_bv16(f"nb{k}") for k in range(12)]
    tr1 = unroll_stack_symbolic(
        mgr1, star13, g, num_layers=1, ticks=26,
        i_down_per_tick=[[z16, *nb_syms] for _ in range(26)],
        o_init_mode="zero", isa_bits=14,
    )
    r1 = prove_always_true(mgr1, mgr1.bv_eq(tr1.o_layers[0][0], z16))

    # Thm-FCC-W2: Offene Zelle (down == 0x7FFF) neben einer aktiven Quelle (N_k) hat Bit 15 == 1
    open_w = mgr1.bv_const(0x7FFF)
    src_w = mgr1.bv_const(0xFFFF)
    mgr2 = AIGManager()
    z2 = mgr2.bv_const(0)
    o2 = mgr2.bv_const(0x7FFF)
    s2 = mgr2.bv_const(0xFFFF)
    # Test über alle 12 Richtungen einzeln
    all_dir_ok = True
    max_t2 = 0.0
    for k in range(12):
        mk = AIGManager()
        row = [mk.bv_const(0x7FFF)] + [mk.bv_const(0xFFFF) if j == k else mk.bv_const(0) for j in range(12)]
        trk = unroll_stack_symbolic(
            mk, star13, g, num_layers=1, ticks=26,
            i_down_per_tick=[row for _ in range(26)], o_init_mode="zero", isa_bits=14,
        )
        resk = prove_always_true(mk, trk.o_layers[0][0][15])
        all_dir_ok &= (resk.status == "PROVED")
        max_t2 = max(max_t2, resk.time_sec)
    del mgr2, z2, o2, s2, open_w, src_w

    return {
        "wall_isolation": {
            "status": r1.status,
            "tier": r1.tier,
            "vars": r1.cone_vars,
            "gates": r1.cone_gates,
            "time_sec": r1.time_sec,
        },
        "12dir_propagation": {
            "status": "PROVED" if all_dir_ok else "REFUTED",
            "dirs_proved": 12 if all_dir_ok else 0,
            "max_time_sec": max_t2,
        },
        "all_proved": (r1.status == "PROVED") and all_dir_ok,
    }


# ---------------------------------------------------------------------------
# Teil 2: 3D-FCC Semantik-Latent-Encoder (3D Voxel -> 16-Bit Pose (x,y,z) + 7 Klassen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FCCSceneBatch:
    """Batch verrauschter 3D-FCC-Voxel-Frames mit exakter 3D-Pose `(x, y, z)` und 7 Objektklassen."""

    nx: int
    voxels: np.ndarray        # (B, num_cells) float32 in {0.0, 1.0}
    sensor_words: np.ndarray  # (B, num_cells) uint16: (1<<15)|(x<<9)|(y<<6)|(z<<3)|1 bei ON
    pos_x: np.ndarray         # (B,) int32
    pos_y: np.ndarray         # (B,) int32
    pos_z: np.ndarray         # (B,) int32
    orient_class: np.ndarray  # (B,) int32 in {0..5: FCC-Achse, 6: FCC_Cluster13}

    @property
    def batch_size(self) -> int:
        return int(self.voxels.shape[0])


def fcc_interior_octant_pool(
    topo: FCCGrid3D, octants: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
) -> list[int]:
    """Liefert innere FCC-Zellindizes (`1 <= x,y,z <= nx-2`), gefiltert nach 3D-Oktanten `0..7`."""
    hx, hy, hz = topo.nx // 2, topo.ny // 2, topo.nz // 2
    pool: list[int] = []
    allowed = set(int(o) for o in octants)
    for idx in range(topo.num_cells):
        x, y, z = int(topo.coords[idx, 0]), int(topo.coords[idx, 1]), int(topo.coords[idx, 2])
        if not (1 <= x <= topo.nx - 2 and 1 <= y <= topo.ny - 2 and 1 <= z <= topo.nz - 2):
            continue
        oc = (4 if x >= hx else 0) + (2 if y >= hy else 0) + (1 if z >= hz else 0)
        if oc in allowed:
            pool.append(idx)
    return pool


def render_fcc_scene_frame(
    topo: FCCGrid3D,
    center_idx: int,
    orient_cls: int,
    n_noise: int = 0,
    isolated_noise: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rendert eine 3D-FCC-Szene `(voxels, sensor_words)` für Objekt `(center_idx, orient_cls)` + Rauschen."""
    nbrs = topo.neighbors
    c_i = int(center_idx)
    obj_cells = {c_i}
    if 0 <= int(orient_cls) <= 5:
        obj_cells.update((int(nbrs[c_i, int(orient_cls)]), int(nbrs[c_i, int(orient_cls) + 6])))
    else:
        obj_cells.update(int(nbrs[c_i, k]) for k in range(12))

    active = set(obj_cells)
    if n_noise > 0:
        r_gen = np.random.default_rng(0) if rng is None else rng
        forbidden = set(obj_cells)
        if isolated_noise:
            for oc in obj_cells:
                forbidden.update(int(nbrs[oc, k]) for k in range(12))
        avail = [c for c in range(topo.num_cells) if c not in forbidden]
        r_gen.shuffle(avail)
        picked: list[int] = []
        for cand in avail:
            if len(picked) >= n_noise:
                break
            if isolated_noise and any(cand in [int(nbrs[pk, k]) for k in range(12)] for pk in picked):
                continue
            picked.append(cand)
        active.update(picked)

    vox = np.zeros(topo.num_cells, dtype=np.float32)
    swords = np.zeros(topo.num_cells, dtype=np.uint16)
    for cell_id in active:
        x, y, z = int(topo.coords[cell_id, 0]), int(topo.coords[cell_id, 1]), int(topo.coords[cell_id, 2])
        vox[cell_id] = 1.0
        swords[cell_id] = np.uint16((1 << 15) | (x << 9) | (y << 6) | (z << 3) | 1)
    return vox, swords


def sample_fcc_pose_batch(
    batch_size: int,
    nx: int = 6,
    octants: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7),
    n_noise: int = 0,
    isolated_noise: bool = True,
    rng: np.random.Generator | None = None,
) -> FCCSceneBatch:
    """Erzeugt einen Batch 3D-FCC-Voxel-Szenen `(nx x nx x nx)` mit exakten `(x, y, z, Klasse)`-Labels."""
    r_gen = np.random.default_rng(0) if rng is None else rng
    topo = FCCGrid3D(nx, nx, nx)
    pool = fcc_interior_octant_pool(topo, octants)
    if not pool:
        raise ValueError(f"Empty FCC interior pool for nx={nx}, octants={octants}")

    b = int(batch_size)
    vox = np.zeros((b, topo.num_cells), dtype=np.float32)
    swords = np.zeros((b, topo.num_cells), dtype=np.uint16)
    px = np.empty(b, dtype=np.int32)
    py = np.empty(b, dtype=np.int32)
    pz = np.empty(b, dtype=np.int32)
    orients = np.empty(b, dtype=np.int32)

    for i in range(b):
        c_idx = pool[int(r_gen.integers(0, len(pool)))]
        cls_id = int(r_gen.integers(0, 7))
        px[i] = int(topo.coords[c_idx, 0])
        py[i] = int(topo.coords[c_idx, 1])
        pz[i] = int(topo.coords[c_idx, 2])
        orients[i] = cls_id
        v_i, sw_i = render_fcc_scene_frame(
            topo, c_idx, cls_id, n_noise=n_noise, isolated_noise=isolated_noise, rng=r_gen
        )
        vox[i] = v_i
        swords[i] = sw_i

    return FCCSceneBatch(
        nx=nx, voxels=vox, sensor_words=swords,
        pos_x=px, pos_y=py, pos_z=pz, orient_class=orients,
    )


def build_l2_mod_fcc_latent_cert_genome() -> np.ndarray:
    """Zertifizierter 14-Bit `L2_mod` 3D-FCC Latent Encoder (`(2, 2, 128)` -> `(x, y, z)` + 7 Klassen)."""
    g = np.zeros((2, 2, 128), dtype=np.uint16)

    # L0 pc 0..41 (6 FCC-Achsen x 7 Takte): reine 0x0001/0x0000 Achs-Treffer ohne Oberbit-Lecks
    axes = (
        (Src14.N0, Src14.N6),
        (Src14.N1, Src14.N7),
        (Src14.N2, Src14.N8),
        (Src14.N3, Src14.N9),
        (Src14.N4, Src14.N10),
        (Src14.N5, Src14.N11),
    )
    for ax_i, (na, nb) in enumerate(axes):
        base = ax_i * 7
        prog = [
            encode_instruction_14(Op.OR, Src14.DOWN, 0, Src14.DOWN, 0),
            encode_instruction_14(Op.AND, Src14.O, 0, na, 0),
            encode_instruction_14(Op.AND, Src14.O, 0, nb, 0),
            encode_instruction_14(Op.COND_NZ, Src14.O, 0, Src14.O, 0),
            encode_instruction_14(Op.XOR, Src14.O, 0, Src14.O, 0),
            encode_instruction_14(Op.SELECT, Src14.O, 1, Src14.O, 0),
            encode_instruction_14(Op.SHR, Src14.O, 0, Src14.O, 0),
        ]
        for mod_i in (0, 1):
            g[0, mod_i, base : base + 7] = prog

    # L1 mod0: sammelt an pc = 7, 14, 21, 28, 35, 42 die 6 reinen Achs-Bits -> 6-Bit-Maske M
    for ax_i in range(6):
        pc_collect = 7 + ax_i * 7
        g[1, 0, pc_collect] = encode_instruction_14(Op.OR, Src14.O, 0, Src14.DOWN, 0)
        if ax_i < 5:
            g[1, 0, pc_collect + 1] = encode_instruction_14(Op.ADD, Src14.O, 0, Src14.O, 0)

    g[1, 0, 43] = encode_instruction_14(Op.COND_NZ, Src14.O, 0, Src14.O, 0)
    g[1, 0, 44] = encode_instruction_14(Op.ADD, Src14.O, 0, Src14.O, 0)       # M << 1 (gerade)
    g[1, 0, 45] = encode_instruction_14(Op.SELECT, Src14.O, 1, Src14.O, 0)    # Zentrum ODD -> L0 mod1!
    g[1, 0, 46] = encode_instruction_14(Op.SELECT, Src14.O, 1, Src14.O, 0)    # zurück zu EVEN (M << 1)

    # L0 pc 46 Modulative Attention Gate
    g[0, 1, 46] = encode_instruction_14(Op.OR, Src14.DOWN, 0, Src14.DOWN, 0)
    g[0, 0, 46] = encode_instruction_14(Op.XOR, Src14.O, 0, Src14.O, 0)

    # pc 47..118: 6 Sweeps x 12 FCC-Nachbarn fluten L0 (Pose) & L1 (Orientierung) zu Zelle 0
    nb_srcs = (
        Src14.N0, Src14.N1, Src14.N2, Src14.N3, Src14.N4, Src14.N5,
        Src14.N6, Src14.N7, Src14.N8, Src14.N9, Src14.N10, Src14.N11,
    )
    for sw in range(6):
        for k_nb, nbs in enumerate(nb_srcs):
            pc = 47 + sw * 12 + k_nb
            w = encode_instruction_14(Op.OR, Src14.O, 0, nbs, 0)
            g[0, 0, pc] = w
            g[1, 0, pc] = w

    return g


def decode_fcc_latent_words(
    o_l0_c0: np.ndarray, o_l1_c0: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dekodiert `(pred_x, pred_y, pred_z, pred_class)` aus den zwei 16-Bit FCC-Latent-Registern."""
    px = ((o_l0_c0 >> np.uint16(9)) & np.uint16(0x7)).astype(np.int32)
    py = ((o_l0_c0 >> np.uint16(6)) & np.uint16(0x7)).astype(np.int32)
    pz = ((o_l0_c0 >> np.uint16(3)) & np.uint16(0x7)).astype(np.int32)
    mbits = ((o_l1_c0 >> np.uint16(1)) & np.uint16(0x3F)).astype(np.int32)
    pcls = np.array([_FCC_MASK_TO_CLS.get(int(v), -1) for v in mbits], dtype=np.int32)
    return px, py, pz, pcls


def evaluate_fcc_latent_provenet(
    genome: np.ndarray,
    batch: FCCSceneBatch,
    ticks: int = 119,
) -> dict[str, Any]:
    """Evaluiert das 14-Bit `L2_mod`-FCC-Netz auf einem 3D-Voxel-Batch."""
    topo = FCCGrid3D(batch.nx, batch.nx, batch.nx)
    b = batch.batch_size
    n_c = topo.num_cells
    btopo = BatchedTopology(topo, b)
    stack = LayerStack(
        topology=btopo, num_layers=2, autonomous_top=True,
        num_mods=int(genome.shape[1]), mod_len=int(genome.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=genome, isa_bits=14,
    )
    i_flat = batch.sensor_words.ravel()
    for _ in range(ticks):
        stack.step(i_down_bottom=i_flat)

    c0_idx = np.arange(b, dtype=np.intp) * n_c
    px, py, pz, pcls = decode_fcc_latent_words(stack.o[0, c0_idx], stack.o[1, c0_idx])
    cls_ok = pcls == batch.orient_class
    pos_ok = (px == batch.pos_x) & (py == batch.pos_y) & (pz == batch.pos_z)
    l1_err = np.abs(px - batch.pos_x) + np.abs(py - batch.pos_y) + np.abs(pz - batch.pos_z)
    return {
        "class_acc": float(np.mean(cls_ok)),
        "pos_exact_acc": float(np.mean(pos_ok)),
        "pos_l1_err": float(np.mean(l1_err)),
        "joint_exact_acc": float(np.mean(cls_ok & pos_ok)),
    }


def rollout_fcc_wave_frames(
    genome: np.ndarray,
    nx: int = 6,
    center_xyz: tuple[int, int, int] = (3, 3, 2),
    orient_cls: int = 6,
    n_noise: int = 3,
    ticks: int = 100,
    seed: int = 77,
) -> dict[str, Any]:
    """Protokolliert Takt für Takt 3D-FCC-Aktivität `(o_l0, o_l1)` für Visualisierung & GIF."""
    topo = FCCGrid3D(nx, nx, nx)
    c_idx = topo.coord_to_idx[center_xyz]
    vox, sw = render_fcc_scene_frame(
        topo, c_idx, orient_cls, n_noise=n_noise, isolated_noise=True, rng=np.random.default_rng(seed)
    )
    stack = LayerStack(
        topology=topo, num_layers=2, autonomous_top=True,
        num_mods=int(genome.shape[1]), mod_len=int(genome.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=genome, isa_bits=14,
    )
    frames: list[dict[str, Any]] = []
    for t in range(ticks):
        stack.step(i_down_bottom=sw)
        frames.append(
            {
                "tick": t + 1,
                "o_l0": stack.o[0].copy(),
                "o_l1": stack.o[1].copy(),
            }
        )
    return {"topo": topo, "voxels": vox, "center": center_xyz, "orient_cls": orient_cls, "frames": frames}


def verify_fcc_latent_formal(genome: np.ndarray | None = None) -> dict[str, Any]:
    """Beweist Rauschunterdrückung & exakte 7-Klassen-3D-Pose über alle 512 `(x,y,z)`-Koordinaten."""
    g = build_l2_mod_fcc_latent_cert_genome() if genome is None else genome
    # 14-Zellen-FCC-Stern: Zelle 0 im Zentrum, 1..12 = N0..N11, 13 = Außen (immer 0)
    nbrs = np.full((14, 12), 13, dtype=np.int32)
    nbrs[0] = np.arange(1, 13, dtype=np.int32)
    for k in range(12):
        # Nachbar k+1 hat Zelle 0 an seinem Gegenüber-Slot (k + 6) % 12
        nbrs[k + 1, (k + 6) % 12] = 0
    star14 = GraphTopology(nbrs)

    def _coord3d_bv(mgr: AIGManager) -> BV16:
        xb = [mgr.new_var(f"x[{i}]") for i in range(3)]
        yb = [mgr.new_var(f"y[{i}]") for i in range(3)]
        zb = [mgr.new_var(f"z[{i}]") for i in range(3)]
        # (1<<15) | (x<<9) | (y<<6) | (z<<3) | 1
        return (
            1, 0, 0,
            zb[0], zb[1], zb[2],
            yb[0], yb[1], yb[2],
            xb[0], xb[1], xb[2],
            0, 0, 0, 1,
        )

    # Thm-FCC-1: Isoliertes 3D-Rauschvoxel an (x, y, z) -> L0.o[0] == 0 & L1.o[0] == 0
    mgr1 = AIGManager()
    cbv1 = _coord3d_bv(mgr1)
    z16 = mgr1.bv_const(0)
    row1 = [cbv1] + [z16] * 13
    tr1 = unroll_stack_symbolic(
        mgr1, star14, g, num_layers=2, ticks=47,
        i_down_per_tick=[row1 for _ in range(47)],
        o_init_mode="zero", coupling_mode="modulative", isa_bits=14,
    )
    r1 = prove_always_true(mgr1, mgr1.and_(mgr1.bv_eq(tr1.o_layers[0][0], z16), mgr1.bv_eq(tr1.o_layers[1][0], z16)))

    # Thm-FCC-2: Alle 7 3D-Klassen über alle 512 (x, y, z)
    patterns = (
        ("Axis_XY+", (0, 6), 32),
        ("Axis_XY-", (1, 7), 16),
        ("Axis_XZ+", (2, 8), 8),
        ("Axis_XZ-", (3, 9), 4),
        ("Axis_YZ+", (4, 10), 2),
        ("Axis_YZ-", (5, 11), 1),
        ("FCC_Cluster13", tuple(range(12)), 63),
    )
    cls_res: dict[str, Any] = {}
    for cls_name, act_nbs, exp_mask in patterns:
        mgr2 = AIGManager()
        cbv2 = _coord3d_bv(mgr2)
        z2 = mgr2.bv_const(0)
        on_nb = mgr2.bv_const(0x8249)
        row2 = [cbv2] + [on_nb if k in act_nbs else z2 for k in range(12)] + [z2]
        tr2 = unroll_stack_symbolic(
            mgr2, star14, g, num_layers=2, ticks=47,
            i_down_per_tick=[row2 for _ in range(47)],
            o_init_mode="zero", coupling_mode="modulative", isa_bits=14,
        )
        ok_pose = mgr2.bv_eq(tr2.o_layers[0][0], cbv2)
        ok_cls = mgr2.bv_eq(tr2.o_layers[1][0][1:7], mgr2.bv_const(exp_mask, width=6))
        rc = prove_always_true(mgr2, mgr2.and_(ok_pose, ok_cls))
        cls_res[cls_name] = {
            "status": rc.status,
            "tier": rc.tier,
            "vars": rc.cone_vars,
            "gates": rc.cone_gates,
            "time_sec": rc.time_sec,
        }

    return {
        "thm1_noise_rejection": {
            "status": r1.status,
            "tier": r1.tier,
            "vars": r1.cone_vars,
            "gates": r1.cone_gates,
            "time_sec": r1.time_sec,
        },
        "thm2_classes": cls_res,
        "all_proved": (r1.status == "PROVED") and all(v["status"] == "PROVED" for v in cls_res.values()),
    }


class VisionPose3DMLP:
    """FP32-MLP Baseline (`num_cells -> 96 -> 10`: 7 Klassen + `(x, y, z)`) für 3D-FCC-Szenen."""

    def __init__(self, in_cells: int = 108, hidden: int = 96, rng: np.random.Generator | None = None) -> None:
        r = np.random.default_rng(0) if rng is None else rng
        self.in_cells = int(in_cells)
        self.l1 = _LinearLayer(self.in_cells, hidden, r)
        self.l2 = _LinearLayer(hidden, 10, r)
        self._mask1: np.ndarray | None = None

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for p in self.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def params_list(self) -> list[np.ndarray]:
        return self.l1.params_list() + self.l2.params_list()

    def forward(self, voxels: np.ndarray) -> np.ndarray:
        x = voxels.reshape(voxels.shape[0], -1).astype(np.float64)
        h = self.l1.forward(x)
        self._mask1 = h > 0.0
        return self.l2.forward(h * self._mask1)

    def backward(self, dy: np.ndarray) -> list[np.ndarray]:
        assert self._mask1 is not None
        dh, g2 = self.l2.backward(dy)
        _, g1 = self.l1.backward(dh * self._mask1)
        return g1 + g2


def train_vision_pose_3d_mlp(
    model: VisionPose3DMLP,
    train_batch: FCCSceneBatch,
    epochs: int = 140,
    lr: float = 5e-3,
) -> list[float]:
    opt = _AdamOptimizer(model.params_list(), lr=lr, wd=1e-4)
    b = train_batch.batch_size
    y_cls = train_batch.orient_class
    scale = float(max(1, train_batch.nx - 1))
    yx = train_batch.pos_x.astype(np.float64) / scale
    yy = train_batch.pos_y.astype(np.float64) / scale
    yz = train_batch.pos_z.astype(np.float64) / scale
    losses: list[float] = []
    idx_b = np.arange(b)

    for _ in range(epochs):
        out = model.forward(train_batch.voxels)
        logits = out[:, :7]
        sh = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(sh)
        pr = ex / np.sum(ex, axis=1, keepdims=True)
        ce = float(-np.mean(np.log(np.maximum(1e-12, pr[idx_b, y_cls]))))
        mse = float(np.mean((out[:, 7] - yx) ** 2 + (out[:, 8] - yy) ** 2 + (out[:, 9] - yz) ** 2))
        losses.append(ce + 4.0 * mse)

        dy = np.zeros_like(out)
        dy[:, :7] = pr
        dy[idx_b, y_cls] -= 1.0
        dy[:, :7] /= float(b)
        dy[:, 7] = 8.0 * (out[:, 7] - yx) / float(b)
        dy[:, 8] = 8.0 * (out[:, 8] - yy) / float(b)
        dy[:, 9] = 8.0 * (out[:, 9] - yz) / float(b)
        opt.step(model.backward(dy))
    return losses


def evaluate_vision_pose_3d_mlp(model: VisionPose3DMLP, batch: FCCSceneBatch) -> dict[str, float]:
    out = model.forward(batch.voxels)
    scale = float(max(1, batch.nx - 1))
    pcls = np.argmax(out[:, :7], axis=1)
    px = np.rint(out[:, 7] * scale).astype(np.int32)
    py = np.rint(out[:, 8] * scale).astype(np.int32)
    pz = np.rint(out[:, 9] * scale).astype(np.int32)
    cls_ok = pcls == batch.orient_class
    pos_ok = (px == batch.pos_x) & (py == batch.pos_y) & (pz == batch.pos_z)
    l1_err = np.abs(px - batch.pos_x) + np.abs(py - batch.pos_y) + np.abs(pz - batch.pos_z)
    return {
        "class_acc": float(np.mean(cls_ok)),
        "pos_exact_acc": float(np.mean(pos_ok)),
        "pos_l1_err": float(np.mean(l1_err)),
        "joint_exact_acc": float(np.mean(cls_ok & pos_ok)),
    }


def export_fcc_latent_hw(export_dir: Path, n_test: int = 60, seed: int = 505) -> dict[str, Any]:
    """Exportiert den 14-Bit 3D-FCC Latent Encoder (`FCCGrid3D(6,6,6)`) nach C99 & Verilog-2001."""
    export_dir.mkdir(parents=True, exist_ok=True)
    g = build_l2_mod_fcc_latent_cert_genome()
    topo = FCCGrid3D(6, 6, 6)
    hw_res = estimate_hardware_resources(g, topo, num_layers=2, coupling_mode="modulative", isa_bits=14)

    ticks = 119
    c_src = export_to_c99(
        "fcc3d_latent_cert", g, topo, num_layers=2, coupling_mode="modulative",
        ticks=ticks, out_cell=0, certificate_summary="8/8 PROVED (14-Bit 3D-FCC, Exp. 26)", isa_bits=14,
    )
    v_src = export_to_verilog(
        "fcc3d_latent_cert", g, topo, num_layers=2, coupling_mode="modulative",
        out_cell=0, certificate_summary="8/8 PROVED (14-Bit 3D-FCC, Exp. 26)", isa_bits=14,
    )
    (export_dir / "fcc3d_latent_cert.c").write_text(c_src, encoding="utf-8")
    (export_dir / "fcc3d_latent_cert.v").write_text(v_src, encoding="utf-8")

    batch = sample_fcc_pose_batch(n_test, nx=6, n_noise=3, isolated_noise=True, rng=np.random.default_rng(seed))
    stack = LayerStack(
        topology=topo, num_layers=2, autonomous_top=True,
        num_mods=int(g.shape[1]), mod_len=int(g.shape[2]),
        init_mode="zero", coupling_mode="modulative", layer_genomes=g, isa_bits=14,
    )
    ref_out = np.empty(min(8, n_test), dtype=np.uint16)
    for vi in range(min(8, n_test)):
        stack.o.fill(0)
        stack.cond.fill(False)
        assert stack.layer_pc is not None and stack.layer_mod is not None
        stack.layer_pc.fill(0)
        stack.layer_mod.fill(0)
        for _ in range(ticks):
            stack.step(i_down_bottom=batch.sensor_words[vi])
        ref_out[vi] = stack.o[0, 0]

    (export_dir / "fcc3d_latent_cert_tb.v").write_text(
        export_verilog_testbench("fcc3d_latent_cert", topo, batch.sensor_words[:8], ref_out, ticks=ticks),
        encoding="utf-8",
    )
    c99_res = compile_and_verify_c99(
        c_src, "fcc3d_latent_cert", g, topo, batch.sensor_words,
        num_layers=2, coupling_mode="modulative", ticks=ticks, bench_iters=2_000, isa_bits=14,
    )
    return {"hw_resources": hw_res, "c99": c99_res}
