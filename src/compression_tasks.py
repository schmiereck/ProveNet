"""Track D: Algorithmische MDL-Kompression & Visueller Semantik-Latent-Encoder für Robotik (Exp. 24)."""

from __future__ import annotations

from dataclasses import dataclass
import lzma
from typing import Any, Sequence
import zlib

import numpy as np

from src.continuous_tasks import epsilon_lexicase_select
from src.graph_np import GraphTopology
from src.isa import Op, Src, disassemble_instruction, encode_instruction
from src.ladder_tasks import crossover_genomes, mutate_genome
from src.prove import AIGManager, BV16, prove_always_true, unroll_stack_symbolic
from src.stack import LayerStack
from src.topology import BatchedTopology, HexGrid2D, Ring1D
from src.vision_tasks import _AdamOptimizer, _Conv2d3x3, _LinearLayer


# ---------------------------------------------------------------------------
# Teil 1: Prädiktive MDL-Kompression auf deterministischen & physikalischen Strömen
# ---------------------------------------------------------------------------


def generate_xorshift_stream(length: int = 1024, seed: int = 42) -> np.ndarray:
    """Erzeugt deterministischen, nichtlinearen ARX-Bitstrom x_{t+1} = ((rol16(x_t, 1) + x_t) & 0xFFFF) ^ x_{t-1}."""
    rng = np.random.default_rng(seed)
    s = np.empty(length, dtype=np.uint16)
    s[0] = np.uint16(rng.integers(1, 65536))
    s[1] = np.uint16(rng.integers(1, 65536))
    for t in range(1, length - 1):
        xt = int(s[t])
        xm = int(s[t - 1])
        rol1 = ((xt << 1) | (xt >> 15)) & 0xFFFF
        s[t + 1] = np.uint16(((rol1 + xt) & 0xFFFF) ^ xm)
    return s


def generate_pendulum_stream(length: int = 1024, seed: int = 42) -> np.ndarray:
    """Simuliert ein gedämpftes nichtlineares Pendel, quantisiert auf int16-Winkel (uint16-Bitmuster)."""
    rng = np.random.default_rng(seed)
    th = float(rng.uniform(0.6, 1.1))
    thd = float(rng.uniform(-0.3, 0.3))
    dt = 0.02
    g_over_l = 9.81
    out = np.empty(length, dtype=np.uint16)
    for t in range(length):
        q = int(np.clip(np.rint(th * 4096.0), -32767, 32767))
        out[t] = np.uint16(q & 0xFFFF)
        acc = -g_over_l * np.sin(th) - 0.05 * thd
        thd = thd + dt * acc
        th = th + dt * thd
    return out


def measure_mdl_bytes(
    stream: np.ndarray,
    preds: np.ndarray,
    model_bytes: float,
    residual_mode: str = "xor",
) -> dict[str, float]:
    """Berechnet exakte verlustfreie MDL = Model_Bytes + zlib(Residuen) auf `stream[2:]`."""
    target = np.asarray(stream[2:], dtype=np.uint16)
    pred_u = np.asarray(preds, dtype=np.uint16)
    if target.shape != pred_u.shape:
        raise ValueError(f"Shape mismatch: target={target.shape}, preds={pred_u.shape}")

    if residual_mode == "xor":
        res = (target ^ pred_u).astype(np.uint16)
    elif residual_mode == "sub":
        res = (
            (target.astype(np.int32) - pred_u.astype(np.int32)) & 0xFFFF
        ).astype(np.uint16)
    else:
        raise ValueError(f"Unknown residual_mode {residual_mode!r}")

    raw_bytes = int(target.nbytes)
    zlib_raw = len(zlib.compress(target.tobytes(), level=9))
    lzma_raw = len(lzma.compress(target.tobytes()))
    delta_raw = (
        (target.astype(np.int32) - stream[1:-1].astype(np.int32)) & 0xFFFF
    ).astype(np.uint16)
    delta_zlib = len(zlib.compress(delta_raw.tobytes(), level=9))
    res_zlib = len(zlib.compress(res.tobytes(), level=9))
    mdl_bytes = float(model_bytes) + float(res_zlib)

    exact_match = float(np.mean(pred_u == target))
    diff_signed = (
        (target.astype(np.int16).astype(np.int64) - pred_u.astype(np.int16).astype(np.int64))
    )
    return {
        "raw_bytes": float(raw_bytes),
        "zlib_raw_bytes": float(zlib_raw),
        "lzma_raw_bytes": float(lzma_raw),
        "delta_zlib_bytes": float(delta_zlib),
        "model_bytes": float(model_bytes),
        "residual_zlib_bytes": float(res_zlib),
        "mdl_bytes": mdl_bytes,
        "compression_ratio": float(raw_bytes) / max(1.0, mdl_bytes),
        "exact_match": exact_match,
        "signed_mae": float(np.mean(np.abs(diff_signed))),
    }


def _stream_predict_provenet_pop(
    pop: np.ndarray, stream: np.ndarray
) -> np.ndarray:
    """Vektorisierte 1-Schritt-Prädiktion `(P, N-2)` auf Ring1D(2): i_down=[x_t, x_{t-1}]."""
    p = int(pop.shape[0])
    mod_len = int(pop.shape[-1])
    b = int(stream.shape[0]) - 2
    base_topo = Ring1D(2)
    total = p * b
    btopo = BatchedTopology(base_topo, total)
    stack = LayerStack(
        topology=btopo,
        num_layers=1,
        autonomous_top=True,
        num_mods=1,
        mod_len=mod_len,
        init_mode="zero",
    )
    assert stack.memory is not None
    if pop.ndim == 4:
        # (P, 2, 1, mod_len) -> (P*B*2, 1, mod_len)
        mem = np.repeat(pop[:, None, :, :, :], b, axis=1).reshape(total * 2, 1, mod_len)
    else:
        mem_1 = np.repeat(pop[:, None, :, :], b, axis=1).reshape(total, 1, mod_len)
        mem = np.repeat(mem_1[:, None, :, :], 2, axis=1).reshape(total * 2, 1, mod_len)
    stack.memory[:] = mem
    stack.o.fill(0)

    i_base = np.stack((stream[1:-1], stream[:-2]), axis=1).astype(np.uint16)
    i_flat = np.tile(i_base, (p, 1)).ravel()

    for _ in range(mod_len):
        stack.step(i_down_bottom=i_flat)

    cell0_idx = np.arange(total, dtype=np.intp) * 2
    return stack.o[0, cell0_idx].reshape(p, b)


def build_xorshift_cert_genome(mod_len: int = 4) -> np.ndarray:
    """5-Befehle-ROM (7.5 B) auf Ring1D(2): Zelle 1 liefert 1 dann x_{t-1}, Zelle 0 berechnet (rol1(x_t)+x_t)^x_{t-1}."""
    g = np.zeros((2, 1, mod_len), dtype=np.uint16)
    g[1, 0, 0] = encode_instruction(Op.SET_ONE, Src.O, 0, Src.O, 0)
    g[1, 0, 1] = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    g[0, 0, 1] = encode_instruction(Op.ROL, Src.DOWN, 0, Src.N0, 0)
    g[0, 0, 2] = encode_instruction(Op.ADD, Src.O, 0, Src.DOWN, 0)
    g[0, 0, 3] = encode_instruction(Op.XOR, Src.O, 0, Src.N0, 0)
    return g


def verify_xorshift_predictor_formal(genome: np.ndarray) -> dict[str, Any]:
    """Beweist per `src/prove.py` exakte 16-Bit-Äquivalenz zu (rol1(x_t) + x_t) ^ x_{t-1} über 2^32 Eingaben."""
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    mod_len = int(g.shape[-1])
    mgr = AIGManager()
    xt = mgr.new_bv16("xt")
    xm = mgr.new_bv16("xm")
    tick_in = [xt, xm]
    tr = unroll_stack_symbolic(
        mgr,
        Ring1D(2),
        g,
        num_layers=1,
        ticks=mod_len,
        i_down_per_tick=[tick_in for _ in range(mod_len)],
        o_init_mode="zero",
    )
    pred_bv = tr.o_layers[0][0]
    rol1_bv = (xt[-1], *xt[:-1])
    spec_bv = mgr.bv_xor(mgr.bv_add(rol1_bv, xt), xm)
    res = prove_always_true(mgr, mgr.bv_eq(pred_bv, spec_bv))
    return {
        "status": res.status,
        "tier": res.tier,
        "vars": res.cone_vars,
        "gates": res.cone_gates,
        "time_sec": res.time_sec,
    }


def evolve_stream_predictor(
    stream_train: np.ndarray,
    residual_mode: str = "xor",
    pop_size: int = 96,
    generations: int = 120,
    mod_len: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Evolviert & prunt ein 2-Zellen Ring1D(2)-ROM `(2, 1, mod_len)` zur 1-Schritt-Stromprädiktion."""
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 4096, size=(pop_size, 2, 1, mod_len), dtype=np.uint16)
    target = stream_train[2:]
    bit_shifts = np.arange(16, dtype=np.uint16)[None, None, :]

    best_g = pop[0].copy()
    best_sc = -1e9
    sub_b = min(48, int(target.shape[0]))

    for _ in range(1, generations + 1):
        idx_s = rng.choice(int(target.shape[0]), size=sub_b, replace=False) + 2
        preds_all = _stream_predict_provenet_pop(pop, stream_train)
        preds_sub = preds_all[:, idx_s - 2]
        t_sub = target[idx_s - 2]

        if residual_mode == "xor":
            diff = preds_sub ^ t_sub[None, :]
            ham = ((diff[:, :, None] >> bit_shifts) & np.uint16(1)).sum(axis=2).astype(np.float64) / 16.0
            err_mat = 0.5 * (ham > 0.0).astype(np.float64) + 0.5 * ham
            fit = 1.0 - np.mean(err_mat, axis=1)
        else:
            d_s = (
                preds_sub.astype(np.int16).astype(np.float64)
                - t_sub[None, :].astype(np.int16).astype(np.float64)
            )
            err_mat = np.abs(d_s) / 4096.0
            fit = -np.mean(err_mat, axis=1)

        best_idx = int(np.argmax(fit))
        if float(fit[best_idx]) > best_sc:
            best_sc = float(fit[best_idx])
            best_g = pop[best_idx].copy()
        if residual_mode == "xor" and np.all(preds_all[best_idx] == target):
            best_g = pop[best_idx].copy()
            break

        elite_n = max(2, pop_size // 12)
        order = np.argsort(fit)[::-1]
        nxt = np.empty_like(pop)
        nxt[:elite_n] = pop[order[:elite_n]].copy()
        top_pool = max(4, pop_size // 4)
        p1_sel = epsilon_lexicase_select(err_mat, pop_size - elite_n, rng)
        for idx_out, k in enumerate(range(elite_n, pop_size)):
            p1 = pop[int(p1_sel[idx_out])]
            if rng.random() < 0.55:
                p2 = pop[int(order[int(rng.integers(0, top_pool))])]
                child = crossover_genomes(p1, p2, rng)
            else:
                child = p1.copy()
            mr = rng.random()
            if mr < 0.30:
                ci = int(rng.integers(0, 2))
                pi = int(rng.integers(0, mod_len))
                child[ci, 0, pi] = np.uint16(rng.integers(0, 4096))
                nxt[k] = child & np.uint16(0x0FFF)
            elif mr < 0.45:
                ci = int(rng.integers(0, 2))
                pi = int(rng.integers(0, mod_len))
                child[ci, 0, pi] = np.uint16(0)
                nxt[k] = child & np.uint16(0x0FFF)
            else:
                nxt[k] = mutate_genome(child, rng)
        pop = nxt

    pruned = (best_g & np.uint16(0x0FFF)).copy()
    ref_preds = _stream_predict_provenet_pop(pruned[None, ...], stream_train)[0]
    for idx in np.ndindex(pruned.shape):
        old_w = int(pruned[idx])
        if old_w == 0:
            continue
        pruned[idx] = np.uint16(0)
        tp = _stream_predict_provenet_pop(pruned[None, ...], stream_train)[0]
        if not np.array_equal(tp, ref_preds):
            pruned[idx] = np.uint16(old_w)

    active_words = int(np.count_nonzero(pruned))
    return {
        "genome": pruned,
        "active_words": active_words,
        "active_bytes": round(active_words * 1.5, 1),
        "disasm": [
            f"c{c}.pc{p}={disassemble_instruction(int(pruned[c, 0, p]))}"
            for c in range(2)
            for p in range(mod_len)
            if pruned[c, 0, p] != 0
        ],
    }


def train_mlp_stream_predictor(
    stream_train: np.ndarray,
    stream_test: np.ndarray,
    residual_mode: str = "xor",
    hidden: int = 16,
    epochs: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Trainiert kompaktes FP32-MLP als Next-Step-Prädiktor und misst MDL auf `stream_test`."""
    rng = np.random.default_rng(seed)

    def _encode_bits(arr: np.ndarray) -> np.ndarray:
        shifts = np.arange(16, dtype=np.uint16)[None, :]
        return ((arr[:, None] >> shifts) & np.uint16(1)).astype(np.float64)

    if residual_mode == "xor":
        x_tr = np.concatenate((_encode_bits(stream_train[1:-1]), _encode_bits(stream_train[:-2])), axis=1)
        y_tr = _encode_bits(stream_train[2:])
        x_te = np.concatenate((_encode_bits(stream_test[1:-1]), _encode_bits(stream_test[:-2])), axis=1)
        in_d, out_d = 32, 16
    else:
        x_tr = np.stack(
            (
                stream_train[1:-1].astype(np.int16).astype(np.float64) / 8192.0,
                stream_train[:-2].astype(np.int16).astype(np.float64) / 8192.0,
            ),
            axis=1,
        )
        y_tr = stream_train[2:].astype(np.int16).astype(np.float64)[:, None] / 8192.0
        x_te = np.stack(
            (
                stream_test[1:-1].astype(np.int16).astype(np.float64) / 8192.0,
                stream_test[:-2].astype(np.int16).astype(np.float64) / 8192.0,
            ),
            axis=1,
        )
        in_d, out_d = 2, 1

    l1 = _LinearLayer(in_d, hidden, rng)
    l2 = _LinearLayer(hidden, out_d, rng)
    params = l1.params_list() + l2.params_list()
    opt = _AdamOptimizer(params, lr=5e-3, wd=1e-5)

    for _ in range(epochs):
        h1 = l1.forward(x_tr)
        mask1 = h1 > 0.0
        a1 = h1 * mask1
        out = l2.forward(a1)
        if residual_mode == "xor":
            probs = 1.0 / (1.0 + np.exp(-np.clip(out, -20.0, 20.0)))
            d_out = (probs - y_tr) / float(x_tr.shape[0])
        else:
            d_out = 2.0 * (out - y_tr) / float(x_tr.shape[0])
        da1, g2 = l2.backward(d_out)
        _, g1 = l1.backward(da1 * mask1)
        opt.step(g1 + g2)

    h1_te = np.maximum(0.0, l1.forward(x_te))
    out_te = l2.forward(h1_te)
    if residual_mode == "xor":
        bits_pred = (out_te > 0.0).astype(np.uint16)
        shifts = np.arange(16, dtype=np.uint16)[None, :]
        preds = np.sum(bits_pred << shifts, axis=1).astype(np.uint16)
    else:
        q_pred = np.clip(np.rint(out_te[:, 0] * 8192.0), -32767, 32767).astype(np.int16)
        preds = q_pred.astype(np.uint16)

    n_params = sum(int(p.size) for p in params)
    mdl = measure_mdl_bytes(stream_test, preds, model_bytes=float(n_params * 4), residual_mode=residual_mode)
    return {"num_params": n_params, "model_bytes": float(n_params * 4), **mdl}


# ---------------------------------------------------------------------------
# Teil 2: Visuelle Semantik-Kompression (Kamera -> 16-Bit Latent Pose & Klasse)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraSceneBatch:
    """Batch verrauschter Hex-Kamera-Frames mit exakten Objekten `(r, c, Klasse)`."""

    height: int
    width: int
    images: np.ndarray        # (B, H, W) float32 in {0.0, 1.0}
    sensor_words: np.ndarray  # (B, H*W) uint16: (1<<15)|(r<<8)|(c<<4)|1 bei ON
    pos_r: np.ndarray         # (B,) int32
    pos_c: np.ndarray         # (B,) int32
    orient_class: np.ndarray  # (B,) int32 in {0=Hor, 1=Diag60, 2=Diag120, 3=Hub}

    @property
    def batch_size(self) -> int:
        return int(self.images.shape[0])


_ORIENT_NAMES = ("Hor_0", "Diag_60", "Diag_120", "Hex_Hub")
_ORIENT_BITS_MAP = {4: 0, 2: 1, 1: 2, 7: 3}


def sample_camera_pose_batch(
    batch_size: int,
    height: int = 8,
    width: int = 8,
    quadrants: tuple[int, ...] = (0, 1, 2, 3),
    n_noise: int = 0,
    isolated_noise: bool = True,
    rng: np.random.Generator | None = None,
) -> CameraSceneBatch:
    """Erzeugt Kamera-Bilder mit Zielobjekt (4 Klassen) an `(r, c)` + optionalem Rauschen."""
    r_gen = np.random.default_rng(0) if rng is None else rng
    topo = HexGrid2D(width, height)
    nbrs = topo.neighbors

    # Kandidaten-Zentren je Quadrant (Rand Abstand >= 1, damit Objekt im Grid bleibt)
    quad_centers: dict[int, list[tuple[int, int]]] = {0: [], 1: [], 2: [], 3: []}
    for rr in range(1, height - 1):
        for cc in range(1, width - 1):
            q = (2 if rr >= height // 2 else 0) + (1 if cc >= width // 2 else 0)
            quad_centers[q].append((rr, cc))
    pool = [pt for q in quadrants for pt in quad_centers[int(q)]]
    if not pool:
        raise ValueError(f"No valid object centers for grid ({height}, {width}) in quadrants {quadrants}")

    b = int(batch_size)
    imgs = np.zeros((b, height, width), dtype=np.float32)
    swords = np.zeros((b, height * width), dtype=np.uint16)
    pos_r = np.empty(b, dtype=np.int32)
    pos_c = np.empty(b, dtype=np.int32)
    orients = np.empty(b, dtype=np.int32)

    all_cells = np.arange(height * width, dtype=np.int32)
    # Vorab kodierte Positionswörter für alle Zellen (1<<15)|(r<<8)|(c<<4)|1
    cell_code = np.empty(height * width, dtype=np.uint16)
    for idx_c in range(height * width):
        rr_c, cc_c = idx_c // width, idx_c % width
        cell_code[idx_c] = np.uint16((1 << 15) | (rr_c << 8) | (cc_c << 4) | 1)

    for i in range(b):
        rr, cc = pool[int(r_gen.integers(0, len(pool)))]
        cls_id = int(r_gen.integers(0, 4))
        pos_r[i] = rr
        pos_c[i] = cc
        orients[i] = cls_id

        center_idx = rr * width + cc
        obj_cells = {center_idx}
        if cls_id == 0:
            obj_cells.update([int(nbrs[center_idx, 0]), int(nbrs[center_idx, 3])])
        elif cls_id == 1:
            obj_cells.update([int(nbrs[center_idx, 1]), int(nbrs[center_idx, 4])])
        elif cls_id == 2:
            obj_cells.update([int(nbrs[center_idx, 2]), int(nbrs[center_idx, 5])])
        else:
            obj_cells.update(int(nbrs[center_idx, k]) for k in range(6))

        if n_noise > 0:
            forbidden = set(obj_cells)
            if isolated_noise:
                for oc in obj_cells:
                    forbidden.update(int(nbrs[oc, k]) for k in range(6))
            avail = [int(c_x) for c_x in all_cells if int(c_x) not in forbidden]
            r_gen.shuffle(avail)
            picked: list[int] = []
            for cand in avail:
                if len(picked) >= n_noise:
                    break
                if isolated_noise and any(cand in [int(nbrs[pk, k]) for k in range(6)] for pk in picked):
                    continue
                picked.append(cand)
            active = obj_cells | set(picked)
        else:
            active = obj_cells

        for c_on in active:
            imgs[i, c_on // width, c_on % width] = 1.0
            swords[i, c_on] = cell_code[c_on]

    return CameraSceneBatch(
        height=height,
        width=width,
        images=imgs,
        sensor_words=swords,
        pos_r=pos_r,
        pos_c=pos_c,
        orient_class=orients,
    )


def build_l2_mod_latent_cert_genome() -> np.ndarray:
    """Zertifizierter 2-Layer Modulative Latent Encoder (`(2, 2, 64)` -> 16-Bit Pose & Orientierung)."""
    g = np.zeros((2, 2, 64), dtype=np.uint16)

    # L0 pc 0..14 identisch in mod0 & mod1: 3-Achsen-Symmetrie-Detektoren
    axes = ((Src.N0, Src.N3), (Src.N1, Src.N4), (Src.N2, Src.N5))
    for ax_i, (na, nb) in enumerate(axes):
        base = ax_i * 5
        prog = [
            encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0),
            encode_instruction(Op.AND, Src.O, 0, na, 0),
            encode_instruction(Op.AND, Src.O, 0, nb, 0),
            encode_instruction(Op.COND_NZ, Src.O, 0, Src.O, 0),
            encode_instruction(Op.SELECT, Src.DOWN, 0, Src.O, 0),
        ]
        for mod_i in (0, 1):
            g[0, mod_i, base : base + 5] = prog

    # L1 mod0 pc 5..19: sammelt 3 Achs-Treffer & steuert das L0-Aufmerksamkeits-Gate
    g[1, 0, 5] = encode_instruction(Op.OR, Src.O, 0, Src.DOWN, 0)
    g[1, 0, 6] = encode_instruction(Op.ADD, Src.O, 0, Src.O, 0)
    g[1, 0, 10] = encode_instruction(Op.OR, Src.O, 0, Src.DOWN, 0)
    g[1, 0, 11] = encode_instruction(Op.ADD, Src.O, 0, Src.O, 0)
    g[1, 0, 15] = encode_instruction(Op.OR, Src.O, 0, Src.DOWN, 0)
    g[1, 0, 16] = encode_instruction(Op.COND_NZ, Src.O, 0, Src.O, 0)
    g[1, 0, 17] = encode_instruction(Op.ADD, Src.O, 0, Src.O, 0)       # orient << 1 (gerade)
    g[1, 0, 18] = encode_instruction(Op.SELECT, Src.O, 1, Src.O, 0)    # Zentrum ODD -> L0 mod1!
    g[1, 0, 19] = encode_instruction(Op.SELECT, Src.O, 1, Src.O, 0)    # zurück zu EVEN orient<<1

    # L0 pc 19 Modulative Attention Gate: Zentrum behält Pose-Wort, Rest wird zu 0 genullt
    g[0, 1, 19] = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    g[0, 0, 19] = encode_instruction(Op.XOR, Src.O, 0, Src.O, 0)

    # pc 20..43 (4 x 6 Nachbarn): Wellenflutung von L0 (Pose) & L1 (Orientierung) zu Zelle 0
    nb_srcs = (Src.N0, Src.N1, Src.N2, Src.N3, Src.N4, Src.N5)
    for sw in range(4):
        for k_nb, nbs in enumerate(nb_srcs):
            pc = 20 + sw * 6 + k_nb
            w = encode_instruction(Op.OR, Src.O, 0, nbs, 0)
            g[0, 0, pc] = w
            g[1, 0, pc] = w

    return g


def decode_latent_words(o_l0_c0: np.ndarray, o_l1_c0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dekodiert `(pred_r, pred_c, pred_class)` aus den zwei 16-Bit Latent-Registern in Zelle 0."""
    pred_r = ((o_l0_c0 >> np.uint16(8)) & np.uint16(0xF)).astype(np.int32)
    pred_c = ((o_l0_c0 >> np.uint16(4)) & np.uint16(0xF)).astype(np.int32)
    obits = ((o_l1_c0 >> np.uint16(1)) & np.uint16(0x7)).astype(np.int32)
    pred_cls = np.array([_ORIENT_BITS_MAP.get(int(v), -1) for v in obits], dtype=np.int32)
    return pred_r, pred_c, pred_cls


def evaluate_latent_provenet(
    genome: np.ndarray,
    batch: CameraSceneBatch,
    num_layers: int = 2,
    coupling_mode: str = "modulative",
    ticks: int = 44,
) -> dict[str, Any]:
    """Evaluiert das zellulare Latent-Netz auf einem Kamera-Batch `(H, W)`."""
    base_topo = HexGrid2D(batch.width, batch.height)
    b = batch.batch_size
    n_c = base_topo.num_cells
    btopo = BatchedTopology(base_topo, b)
    stack = LayerStack(
        topology=btopo,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=int(genome.shape[-2]),
        mod_len=int(genome.shape[-1]),
        init_mode="zero",
        coupling_mode=coupling_mode,
        layer_genomes=genome if coupling_mode == "modulative" else None,
        shared_genome=genome if coupling_mode == "opcode" else None,
    )
    i_flat = batch.sensor_words.ravel()
    for _ in range(ticks):
        stack.step(i_down_bottom=i_flat)

    c0_idx = np.arange(b, dtype=np.intp) * n_c
    o_l0_c0 = stack.o[0, c0_idx]
    o_l1_c0 = stack.o[1, c0_idx] if num_layers > 1 else o_l0_c0
    pred_r, pred_c, pred_cls = decode_latent_words(o_l0_c0, o_l1_c0)

    cls_ok = pred_cls == batch.orient_class
    pos_ok = (pred_r == batch.pos_r) & (pred_c == batch.pos_c)
    l1_err = np.abs(pred_r - batch.pos_r) + np.abs(pred_c - batch.pos_c)
    return {
        "class_acc": float(np.mean(cls_ok)),
        "pos_exact_acc": float(np.mean(pos_ok)),
        "pos_l1_err": float(np.mean(l1_err)),
        "joint_exact_acc": float(np.mean(cls_ok & pos_ok)),
        "pred_r": pred_r,
        "pred_c": pred_c,
        "pred_cls": pred_cls,
    }


def rollout_latent_wave_frames(
    genome: np.ndarray,
    scene: CameraSceneBatch,
    ep_idx: int = 0,
    ticks: int = 34,
) -> list[dict[str, np.ndarray]]:
    """Protokolliert Takt für Takt `(o_l0, o_l1, active_mod_l0)` für Animation & Visualisierung."""
    h, w = scene.height, scene.width
    topo = HexGrid2D(w, h)
    stack = LayerStack(
        topology=topo,
        num_layers=2,
        autonomous_top=True,
        num_mods=int(genome.shape[1]),
        mod_len=int(genome.shape[2]),
        init_mode="zero",
        coupling_mode="modulative",
        layer_genomes=genome,
    )
    i_down = scene.sensor_words[ep_idx]
    frames: list[dict[str, np.ndarray]] = []
    for t in range(ticks):
        stack.step(i_down_bottom=i_down)
        frames.append(
            {
                "tick": np.array(t + 1),
                "o_l0": stack.o[0].reshape(h, w).copy(),
                "o_l1": stack.o[1].reshape(h, w).copy(),
            }
        )
    return frames


def verify_latent_encoder_formal(genome: np.ndarray) -> dict[str, Any]:
    """Beweist Rauschunterdrückung & exakte 4-Klassen-Pose-Erhaltung über alle `(r, c)`-Koordinaten."""
    # 8-Zellen-Stern: Zelle 0 hat Nachbarn 1..6; Zellen 1..6 haben außen Zelle 7 (immer 0)
    nbrs = np.array(
        [
            [1, 2, 3, 4, 5, 6],
            [7, 7, 7, 0, 7, 7],
            [7, 7, 7, 7, 0, 7],
            [7, 7, 7, 7, 7, 0],
            [0, 7, 7, 7, 7, 7],
            [7, 0, 7, 7, 7, 7],
            [7, 7, 0, 7, 7, 7],
            [7, 7, 7, 7, 7, 7],
        ],
        dtype=np.int32,
    )
    star8 = GraphTopology(nbrs)

    def _coord_bv(mgr: AIGManager) -> tuple[BV16, list[int], list[int]]:
        r_bits = [mgr.new_var(f"r[{i}]") for i in range(4)]
        c_bits = [mgr.new_var(f"c[{i}]") for i in range(4)]
        z = 0
        one = 1
        # (1<<15) | (r<<8) | (c<<4) | 1
        bv = (
            one, z, z, z,
            c_bits[0], c_bits[1], c_bits[2], c_bits[3],
            r_bits[0], r_bits[1], r_bits[2], r_bits[3],
            z, z, z, one,
        )
        return bv, r_bits, c_bits

    # Thm-Lat-1: Isolierter Rauschpixel an (r, c) (N0..N5 == 0) -> L0.o[0] == 0 & L1.o[0] == 0
    mgr1 = AIGManager()
    cbv1, _, _ = _coord_bv(mgr1)
    z16 = mgr1.bv_const(0)
    row1 = [cbv1, z16, z16, z16, z16, z16, z16, z16]
    tr1 = unroll_stack_symbolic(
        mgr1, star8, genome, num_layers=2, ticks=20,
        i_down_per_tick=[row1 for _ in range(20)], o_init_mode="zero", coupling_mode="modulative",
    )
    p1 = mgr1.and_(mgr1.bv_eq(tr1.o_layers[0][0], z16), mgr1.bv_eq(tr1.o_layers[1][0], z16))
    r1 = prove_always_true(mgr1, p1)

    # Thm-Lat-2: Exakte Pose & Orientierung über alle 256 (r, c) für alle 4 Objekt-Klassen
    patterns = (
        ("Hor_0", (0, 3), 4),
        ("Diag_60", (1, 4), 2),
        ("Diag_120", (2, 5), 1),
        ("Hex_Hub", (0, 1, 2, 3, 4, 5), 7),
    )
    cls_res: dict[str, Any] = {}
    for cls_name, act_nbs, exp_code in patterns:
        mgr2 = AIGManager()
        cbv2, _, _ = _coord_bv(mgr2)
        z2 = mgr2.bv_const(0)
        on_nb = mgr2.bv_const(0x8111)
        row2 = [cbv2] + [on_nb if k in act_nbs else z2 for k in range(6)] + [z2]
        tr2 = unroll_stack_symbolic(
            mgr2, star8, genome, num_layers=2, ticks=20,
            i_down_per_tick=[row2 for _ in range(20)], o_init_mode="zero", coupling_mode="modulative",
        )
        ok_pose = mgr2.bv_eq(tr2.o_layers[0][0], cbv2)
        # orient bits = L1.o[0][1..3]
        ok_or = mgr2.bv_eq(tr2.o_layers[1][0][1:4], mgr2.bv_const(exp_code, width=3))
        rc = prove_always_true(mgr2, mgr2.and_(ok_pose, ok_or))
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


def _decode_orient_word_only(o_arr: np.ndarray) -> np.ndarray:
    return (o_arr & np.uint16(3)).astype(np.int32)


def evolve_orient_l1_baseline(
    train_batch: CameraSceneBatch,
    pop_size: int = 48,
    generations: int = 40,
    mod_len: int = 16,
    seed: int = 77,
) -> dict[str, Any]:
    """Evolviert ein freies 1-Layer `L1_hom`-ROM als Orientierungs-Baseline (ohne Handcraft)."""
    rng = np.random.default_rng(seed)
    topo = HexGrid2D(train_batch.width, train_batch.height)
    n_c = topo.num_cells
    b = train_batch.batch_size
    btopo = BatchedTopology(topo, pop_size * b)
    stack = LayerStack(
        topology=btopo, num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=mod_len, init_mode="zero",
    )
    assert stack.memory is not None
    pop = rng.integers(0, 4096, size=(pop_size, 1, mod_len), dtype=np.uint16)
    i_flat = np.tile(train_batch.sensor_words, (pop_size, 1)).ravel()
    c0_idx = np.arange(pop_size * b, dtype=np.intp) * n_c

    best_g = pop[0].copy()
    best_acc = -1.0
    for _ in range(generations):
        mem = np.repeat(np.broadcast_to(pop[:, None, :, :], (pop_size, b, 1, mod_len)).reshape(pop_size * b, 1, mod_len)[:, None, :, :], n_c, axis=1).reshape(pop_size * b * n_c, 1, mod_len)
        stack.memory[:] = mem
        stack.o.fill(0)
        stack.cond.fill(False)
        assert stack.pc is not None and stack.mod is not None
        stack.pc.fill(0)
        stack.mod.fill(0)
        for _ in range(mod_len):
            stack.step(i_down_bottom=i_flat)
        preds = _decode_orient_word_only(stack.o[0, c0_idx]).reshape(pop_size, b)
        corr = (preds == train_batch.orient_class[None, :]).astype(np.float64)
        acc = corr.mean(axis=1)
        bi = int(np.argmax(acc))
        if float(acc[bi]) > best_acc:
            best_acc = float(acc[bi])
            best_g = pop[bi].copy()
        elite_n = max(2, pop_size // 12)
        order = np.argsort(acc)[::-1]
        nxt = np.empty_like(pop)
        nxt[:elite_n] = pop[order[:elite_n]].copy()
        p1_sel = epsilon_lexicase_select(1.0 - corr, pop_size - elite_n, rng)
        for idx_o, k in enumerate(range(elite_n, pop_size)):
            p1 = pop[int(p1_sel[idx_o])]
            p2 = pop[int(order[int(rng.integers(0, max(4, pop_size // 4)))])]
            ch = crossover_genomes(p1, p2, rng) if rng.random() < 0.55 else p1.copy()
            nxt[k] = mutate_genome(ch, rng)
        pop = nxt

    return {"genome": best_g, "train_class_acc": best_acc}


def evaluate_orient_l1(genome: np.ndarray, batch: CameraSceneBatch) -> float:
    topo = HexGrid2D(batch.width, batch.height)
    btopo = BatchedTopology(topo, batch.batch_size)
    stack = LayerStack(
        topology=btopo, num_layers=1, autonomous_top=True,
        num_mods=1, mod_len=int(genome.shape[1]), init_mode="zero", shared_genome=genome,
    )
    i_flat = batch.sensor_words.ravel()
    for _ in range(int(genome.shape[1])):
        stack.step(i_down_bottom=i_flat)
    c0_idx = np.arange(batch.batch_size, dtype=np.intp) * topo.num_cells
    preds = _decode_orient_word_only(stack.o[0, c0_idx])
    return float(np.mean(preds == batch.orient_class))


class VisionPoseMLP:
    """Kompaktes FP32-MLP (`H*W -> 64 -> 6`) für gemeinsame Pose `(r, c)` + Orientierung."""

    def __init__(self, height: int = 8, width: int = 8, hidden: int = 64, rng: np.random.Generator | None = None) -> None:
        r = np.random.default_rng(0) if rng is None else rng
        self.height = int(height)
        self.width = int(width)
        self.l1 = _LinearLayer(self.height * self.width, hidden, r)
        self.l2 = _LinearLayer(hidden, 6, r)  # [0..3]: class logits, [4..5]: norm r, c
        self._mask1: np.ndarray | None = None

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for p in self.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def params_list(self) -> list[np.ndarray]:
        return self.l1.params_list() + self.l2.params_list()

    def forward(self, images: np.ndarray) -> np.ndarray:
        x = images.reshape(images.shape[0], -1).astype(np.float64)
        h1 = self.l1.forward(x)
        self._mask1 = h1 > 0.0
        return self.l2.forward(h1 * self._mask1)

    def backward(self, dy: np.ndarray) -> list[np.ndarray]:
        assert self._mask1 is not None
        dh1, g2 = self.l2.backward(dy)
        _, g1 = self.l1.backward(dh1 * self._mask1)
        return g1 + g2


class VisionPoseCNN:
    """2D-CNN (`3x3 Conv(8)` + ReLU + Flatten -> `6`) für gemeinsame Pose `(r, c)` + Orientierung."""

    def __init__(self, height: int = 8, width: int = 8, channels: int = 8, rng: np.random.Generator | None = None) -> None:
        r = np.random.default_rng(0) if rng is None else rng
        self.height = int(height)
        self.width = int(width)
        self.channels = int(channels)
        self.conv = _Conv2d3x3(1, self.channels, r)
        self.head = _LinearLayer(self.channels * self.height * self.width, 6, r)
        self._mask_c: np.ndarray | None = None

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for p in self.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def params_list(self) -> list[np.ndarray]:
        return self.conv.params_list() + self.head.params_list()

    def forward(self, images: np.ndarray) -> np.ndarray:
        x = images[:, None, :, :].astype(np.float64)
        h = self.conv.forward(x)
        self._mask_c = h > 0.0
        flat = (h * self._mask_c).reshape(images.shape[0], -1)
        return self.head.forward(flat)

    def backward(self, dy: np.ndarray) -> list[np.ndarray]:
        assert self._mask_c is not None
        dflat, g_h = self.head.backward(dy)
        dh = dflat.reshape(dy.shape[0], self.channels, self.height, self.width) * self._mask_c
        _, g_c = self.conv.backward(dh)
        return g_c + g_h


def train_vision_pose_nn(
    model: VisionPoseMLP | VisionPoseCNN,
    train_batch: CameraSceneBatch,
    epochs: int = 120,
    lr: float = 5e-3,
) -> list[float]:
    """Trainiert gemeinsames Pose- & Klassifikations-NN per Cross-Entropy + MSE (Adam)."""
    opt = _AdamOptimizer(model.params_list(), lr=lr, wd=1e-4)
    b = train_batch.batch_size
    y_cls = train_batch.orient_class
    yr = train_batch.pos_r.astype(np.float64) / float(max(1, train_batch.height - 1))
    yc = train_batch.pos_c.astype(np.float64) / float(max(1, train_batch.width - 1))
    losses: list[float] = []

    for _ in range(epochs):
        out = model.forward(train_batch.images)
        logits = out[:, :4]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        ce = -np.mean(np.log(np.maximum(1e-12, probs[np.arange(b), y_cls])))
        mse = np.mean((out[:, 4] - yr) ** 2 + (out[:, 5] - yc) ** 2)
        losses.append(float(ce + 4.0 * mse))

        dy = np.zeros_like(out)
        dy[:, :4] = probs
        dy[np.arange(b), y_cls] -= 1.0
        dy[:, :4] /= float(b)
        dy[:, 4] = 8.0 * (out[:, 4] - yr) / float(b)
        dy[:, 5] = 8.0 * (out[:, 5] - yc) / float(b)
        opt.step(model.backward(dy))
    return losses


def evaluate_vision_pose_nn(
    model: VisionPoseMLP | VisionPoseCNN, batch: CameraSceneBatch
) -> dict[str, float]:
    """Wertet Orientierungs-Accuracy, exakte `(r, c)`-Treffer und L1-Fehler aus."""
    out = model.forward(batch.images)
    pred_cls = np.argmax(out[:, :4], axis=1)
    pred_r = np.rint(out[:, 4] * float(max(1, batch.height - 1))).astype(np.int32)
    pred_c = np.rint(out[:, 5] * float(max(1, batch.width - 1))).astype(np.int32)

    cls_ok = pred_cls == batch.orient_class
    pos_ok = (pred_r == batch.pos_r) & (pred_c == batch.pos_c)
    l1_err = np.abs(pred_r - batch.pos_r) + np.abs(pred_c - batch.pos_c)
    return {
        "class_acc": float(np.mean(cls_ok)),
        "pos_exact_acc": float(np.mean(pos_ok)),
        "pos_l1_err": float(np.mean(l1_err)),
        "joint_exact_acc": float(np.mean(cls_ok & pos_ok)),
    }
