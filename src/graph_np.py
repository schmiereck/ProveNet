"""Experiment 20 (Track C): Bit-parallele NP-Graphenheuristiken (Max-Cut & MIS vs. Greedy, Spektral & PI-GNN)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.isa import Op, Src, disassemble_instruction, encode_instruction
from src.ladder_tasks import crossover_genomes, mutate_genome
from src.stack import LayerStack
from src.topology import Topology

# 7 unabhaengige 2-Bit-Lanes (Bits 0, 4, 6, 8, 10, 12, 14) ohne Carry-Ueberlauf bei d=3
MAXCUT_MASK7 = np.uint16(0x5551)
LANES7 = np.array([0, 4, 6, 8, 10, 12, 14], dtype=np.uint16)
LANES16 = np.arange(16, dtype=np.uint16)


class GraphTopology(Topology):
    """Beliebige regulare Graph-Topologie über explizite Nachbartabelle (N, d)."""

    def __init__(self, neighbors: np.ndarray) -> None:
        nbrs = np.asarray(neighbors, dtype=np.int32)
        if nbrs.ndim != 2 or nbrs.shape[0] < 1 or nbrs.shape[1] < 1:
            raise ValueError(f"Expected 2D neighbors array, got shape {nbrs.shape}")
        self.neighbors = np.ascontiguousarray(nbrs, dtype=np.int32)
        self.num_cells = int(self.neighbors.shape[0])
        self.num_neighbors = int(self.neighbors.shape[1])
        self.neighbor_table_6 = self._build_neighbor_table_6()
        self.neighbor_table_12 = self._build_neighbor_table_12()


def sample_3regular_graphs(
    batch_size: int, n_nodes: int, rng: np.random.Generator
) -> np.ndarray:
    """Erzeugt einfache zufällige 3-reguläre Graphen `(B, N, 3)` via Configuration-Model."""
    b = int(batch_size)
    n = int(n_nodes)
    if n < 4 or n % 2 != 0:
        raise ValueError(f"3-regular graph requires even n_nodes >= 4, got {n}")
    out = np.empty((b, n, 3), dtype=np.int32)
    base_stubs = np.repeat(np.arange(n, dtype=np.int32), 3)

    for bi in range(b):
        for _ in range(1000):
            stubs = base_stubs.copy()
            rng.shuffle(stubs)
            pairs = stubs.reshape(-1, 2)
            if np.any(pairs[:, 0] == pairs[:, 1]):
                continue
            u = np.minimum(pairs[:, 0], pairs[:, 1])
            v = np.maximum(pairs[:, 0], pairs[:, 1])
            edges = np.stack((u, v), axis=1)
            if np.unique(edges, axis=0).shape[0] != edges.shape[0]:
                continue
            adj: list[list[int]] = [[] for _ in range(n)]
            for a, c in edges:
                ai, ci = int(a), int(c)
                adj[ai].append(ci)
                adj[ci].append(ai)
            out[bi] = np.asarray(adj, dtype=np.int32)
            break
        else:
            raise RuntimeError(f"Failed to sample simple 3-regular graph of size {n}")
    return out


def sample_luby_masks(
    nbrs_batch: np.ndarray, rounds: int, rng: np.random.Generator
) -> np.ndarray:
    """Erzeugt konfliktfreie lokale Luby-Unabhängige-Mengen-Takte `(rounds, B, N)`."""
    if nbrs_batch.ndim == 2:
        nbrs = nbrs_batch[None, :, :]
        squeeze = True
    else:
        nbrs = nbrs_batch
        squeeze = False
    b, n, d = nbrs.shape
    pr = rng.random((int(rounds), b, n))
    b_idx = np.arange(b, dtype=np.intp)[None, :, None]
    r_idx = np.arange(int(rounds), dtype=np.intp)[:, None, None]
    mask = np.ones((int(rounds), b, n), dtype=bool)
    for k in range(d):
        mask &= pr > pr[r_idx, b_idx, nbrs[None, :, :, k]]
    return mask[:, 0, :] if squeeze else mask


def compute_spring_layout(
    nbrs: np.ndarray, iters: int = 80, seed: int = 42
) -> np.ndarray:
    """Deterministisches Fruchterman-Reingold-Federlayout `(N, 2)` im Bereich `[-0.9, 0.9]`."""
    n = int(nbrs.shape[0])
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pos = np.stack((np.cos(angles), np.sin(angles)), axis=1) + rng.normal(0.0, 0.05, size=(n, 2))
    k_opt = np.sqrt(4.0 / max(1, n))

    for it in range(iters):
        diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 2)
        dist = np.sqrt(np.sum(diff * diff, axis=2) + 1e-6)
        np.fill_diagonal(dist, 1.0)
        # Abstoßung ~ k^2 / dist
        rep = (k_opt * k_opt) / (dist * dist)
        np.fill_diagonal(rep, 0.0)
        disp = np.sum(diff * rep[:, :, None], axis=1)

        # Anziehung entlang aller Kanten ~ dist^2 / k
        for d_i in range(nbrs.shape[1]):
            nb = nbrs[:, d_i]
            d_edge = pos - pos[nb]
            e_dist = np.sqrt(np.sum(d_edge * d_edge, axis=1) + 1e-6)
            disp -= d_edge * (e_dist[:, None] / k_opt) * 0.5

        step_max = 0.25 * (1.0 - it / float(max(1, iters))) + 0.01
        d_norm = np.sqrt(np.sum(disp * disp, axis=1, keepdims=True) + 1e-9)
        pos += (disp / d_norm) * np.minimum(d_norm, step_max)
        pos -= pos.mean(axis=0, keepdims=True)

    max_abs = float(np.max(np.abs(pos)))
    if max_abs > 1e-8:
        pos = pos * (0.88 / max_abs)
    return pos


# ---------------------------------------------------------------------------
# Exakte Grundwahrheit (N <= 20) & SIMD-Auswertungsfunktionen
# ---------------------------------------------------------------------------


def exact_maxcut_3reg(nbrs: np.ndarray) -> int:
    """Exaktes Max-Cut per vektorisierter Enumeration über alle `2^(N-1)` Zuweisungen."""
    n = int(nbrs.shape[0])
    if n > 22:
        raise ValueError(f"Exact enumeration supported for N <= 22, got {n}")
    u_all = np.repeat(np.arange(n, dtype=np.int32), nbrs.shape[1])
    v_all = nbrs.ravel()
    keep = u_all < v_all
    u, v = u_all[keep], v_all[keep]
    total = 1 << (n - 1)
    chunk = 1 << 16
    best = 0
    for start in range(0, total, chunk):
        idx = np.arange(start, min(start + chunk, total), dtype=np.uint32)
        cuts = np.sum(((idx[:, None] >> u[None, :]) ^ (idx[:, None] >> v[None, :])) & 1, axis=1)
        mx = int(np.max(cuts))
        if mx > best:
            best = mx
    return best


def exact_mis_3reg(nbrs: np.ndarray) -> int:
    """Exaktes Maximum Independent Set per Bitmask-Branch-and-Bound (N <= 22)."""
    n = int(nbrs.shape[0])
    if n > 24:
        raise ValueError(f"Exact MIS supported for N <= 24, got {n}")
    closed = [0] * n
    for u in range(n):
        m = 1 << u
        for v in nbrs[u]:
            m |= 1 << int(v)
        closed[u] = m

    best = 0
    all_nodes = (1 << n) - 1

    def _bnb(cur_size: int, cand: int) -> None:
        nonlocal best
        if cur_size + cand.bit_count() <= best:
            return
        if cand == 0:
            if cur_size > best:
                best = cur_size
            return
        # Wähle Knoten mit kleinster geschlossener Nachbarschaft im Restgraph (starke Schranke)
        rem = cand
        best_v = -1
        best_deg = 99
        while rem:
            lsb = rem & -rem
            v = lsb.bit_length() - 1
            deg = (closed[v] & cand).bit_count()
            if deg <= 2:
                # Grad 0 oder 1 in cand -> immer optimal, v sofort aufzunehmen (Reduktionsregel!)
                _bnb(cur_size + 1, cand & ~closed[v])
                return
            if deg < best_deg:
                best_deg = deg
                best_v = v
            rem ^= lsb
        # Zweig 1: best_v aufnehmen; Zweig 2: best_v ausschließen
        _bnb(cur_size + 1, cand & ~closed[best_v])
        _bnb(cur_size, cand & ~(1 << best_v))

    _bnb(0, all_nodes)
    return best


def evaluate_maxcut_o(o_arr: np.ndarray, nbrs: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Wertet alle 7 Spin-Lanes von `o_arr` `(N,)` aus -> `(cut_fracs_7, best7_cut, mean7_cut)`."""
    n = int(nbrs.shape[0])
    n_edges = 1.5 * float(n)
    s = (o_arr[:, None] >> LANES7[None, :]) & np.uint16(1)  # (N, 7)
    cuts = np.sum(s[:, None, :] != s[nbrs, :], axis=(0, 1)) / (2.0 * n_edges)
    return cuts.astype(np.float64), float(np.max(cuts)), float(np.mean(cuts))


def evaluate_mis_o(o_arr: np.ndarray, nbrs: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Wertet alle 16 Bit-Lanes von `o_arr` `(N,)` aus -> `(valid_fracs_16, conflicts_16, best16_frac)`."""
    n = float(nbrs.shape[0])
    s = (o_arr[:, None] >> LANES16[None, :]) & np.uint16(1)  # (N, 16)
    conflicts = np.sum(s[:, None, :] & s[nbrs, :], axis=(0, 1)) // 2
    sizes = np.sum(s, axis=0)
    valid = np.where(conflicts == 0, sizes / n, 0.0)
    return valid.astype(np.float64), conflicts.astype(np.int64), float(np.max(valid))


# ---------------------------------------------------------------------------
# Zertifizierte Minimal-ROMs (Max-Cut 6.0 B & MIS 3.0 B)
# ---------------------------------------------------------------------------


def build_maxcut_cert_genome(num_mods: int = 1, mod_len: int = 4) -> np.ndarray:
    """Erzeugt das 4-Befehle-Max-Cut-ROM (6.0 B aktiv): exakte 7-Wege Anti-Majority.

    pc0: ADD(N0, N1)      -> Teilsumme zweier Nachbar-Spins je 2-Bit-Lane
    pc1: ADD(o, N2)       -> Gesamtsumme in {0,1,2,3} je Lane (kein Überlauf in 0x5551)
    pc2: SHR(~o, down)    -> shiftet ~sum >> 1 (bit1 von ~sum == 1 iff sum <= 1)
    pc3: AND(o, down)     -> maskiert auf die 7 gültigen Spin-Lanes 0x5551
    """
    if mod_len < 4:
        raise ValueError(f"mod_len must be >= 4, got {mod_len}")
    g = np.zeros((num_mods, mod_len), dtype=np.uint16)
    g[0, :4] = np.asarray(
        [
            encode_instruction(Op.ADD, Src.N0, 0, Src.N1, 0),
            encode_instruction(Op.ADD, Src.O, 0, Src.N2, 0),
            encode_instruction(Op.SHR, Src.O, 1, Src.DOWN, 0),
            encode_instruction(Op.AND, Src.O, 0, Src.DOWN, 0),
        ],
        dtype=np.uint16,
    )
    return g


def build_mis_cert_genome(num_mods: int = 1, mod_len: int = 4) -> np.ndarray:
    """Erzeugt das 2-Befehle-MIS-ROM (3.0 B aktiv): 16-Wege Greedy-Luby Aufnahme.

    pc0: AND(~N0, ~N1)
    pc1: AND(o, ~N2)      -> 1 genau dann, wenn alle 3 Nachbarn in dieser Bit-Lane 0 sind
    """
    if mod_len < 2:
        raise ValueError(f"mod_len must be >= 2, got {mod_len}")
    g = np.zeros((num_mods, mod_len), dtype=np.uint16)
    g[0, :2] = np.asarray(
        [
            encode_instruction(Op.AND, Src.N0, 1, Src.N1, 1),
            encode_instruction(Op.AND, Src.O, 0, Src.N2, 1),
        ],
        dtype=np.uint16,
    )
    return g


# ---------------------------------------------------------------------------
# Klassische & Neuronale Baselines (Random, Greedy, Spektral, PI-GNN in NumPy)
# ---------------------------------------------------------------------------


def baseline_maxcut_random_best7(nbrs: np.ndarray, rng: np.random.Generator) -> float:
    n = int(nbrs.shape[0])
    s = rng.integers(0, 2, size=(n, 7))
    cuts = np.sum(s[:, None, :] != s[nbrs, :], axis=(0, 1)) / (2.0 * 1.5 * n)
    return float(np.max(cuts))


def baseline_maxcut_greedy_1pass(nbrs: np.ndarray) -> float:
    n = int(nbrs.shape[0])
    s = np.zeros(n, dtype=np.int32)
    for u in range(n):
        ones = int(np.sum(s[nbrs[u]]))
        s[u] = 0 if ones >= 2 else 1
    cut = float(np.sum(s[:, None] != s[nbrs])) / (2.0 * 1.5 * n)
    return cut


def baseline_maxcut_spectral(nbrs: np.ndarray) -> float:
    """Vorzeichen des Eigenvektors zum kleinsten (negativsten) Eigenwert von A."""
    n = int(nbrs.shape[0])
    adj = np.zeros((n, n), dtype=np.float64)
    for u in range(n):
        adj[u, nbrs[u]] = 1.0
    _, vecs = np.linalg.eigh(adj)
    s = (vecs[:, 0] >= 0.0).astype(np.int32)
    cut = float(np.sum(s[:, None] != s[nbrs])) / (2.0 * 1.5 * n)
    return cut


def baseline_mis_random_best16(nbrs: np.ndarray, rng: np.random.Generator) -> float:
    n = int(nbrs.shape[0])
    best = 0
    for _ in range(16):
        perm = rng.permutation(n)
        chosen = np.zeros(n, dtype=bool)
        for u in perm:
            if not np.any(chosen[nbrs[u]]):
                chosen[u] = True
        best = max(best, int(chosen.sum()))
    return best / float(n)


def baseline_mis_greedy_mindeg(nbrs: np.ndarray) -> float:
    """Iteratives Minimum-Degree Greedy MIS."""
    n = int(nbrs.shape[0])
    alive = np.ones(n, dtype=bool)
    chosen = np.zeros(n, dtype=bool)
    while np.any(alive):
        rem_idx = np.flatnonzero(alive)
        degs = [int(np.sum(alive[nbrs[u]])) for u in rem_idx]
        pick = int(rem_idx[int(np.argmin(degs))])
        chosen[pick] = True
        alive[pick] = False
        alive[nbrs[pick]] = False
    return float(chosen.sum()) / float(n)


class GraphPIGNN:
    """2-Layer Message-Passing GNN (4 -> 16 -> 16 -> 1, 689 Params = 2756 B fp32)."""

    def __init__(
        self,
        in_dim: int = 4,
        hidden_dim: int = 16,
        name: str = "PI-GNN",
        rng: np.random.Generator | None = None,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.name = name
        r = np.random.default_rng(0) if rng is None else rng

        s1 = np.sqrt(1.0 / max(1, in_dim))
        s2 = np.sqrt(1.0 / max(1, hidden_dim))
        self.w_self_1 = r.normal(0.0, s1, size=(in_dim, hidden_dim)).astype(np.float64)
        self.w_nbr_1 = r.normal(0.0, s1, size=(in_dim, hidden_dim)).astype(np.float64)
        self.b_1 = np.zeros(hidden_dim, dtype=np.float64)

        self.w_self_2 = r.normal(0.0, s2, size=(hidden_dim, hidden_dim)).astype(np.float64)
        self.w_nbr_2 = r.normal(0.0, s2, size=(hidden_dim, hidden_dim)).astype(np.float64)
        self.b_2 = np.zeros(hidden_dim, dtype=np.float64)

        self.w_out = r.normal(0.0, s2, size=(hidden_dim, 1)).astype(np.float64)
        self.b_out = np.zeros(1, dtype=np.float64)

        self._cache: dict[str, np.ndarray] = {}

    def params_list(self) -> list[np.ndarray]:
        return [
            self.w_self_1,
            self.w_nbr_1,
            self.b_1,
            self.w_self_2,
            self.w_nbr_2,
            self.b_2,
            self.w_out,
            self.b_out,
        ]

    @property
    def num_params(self) -> int:
        return sum(int(p.size) for p in self.params_list())

    @property
    def size_bytes(self) -> int:
        return self.num_params * 4

    def forward(self, x: np.ndarray, nbrs: np.ndarray) -> np.ndarray:
        """Berechnet weiche Knoten-Wahrscheinlichkeiten `p in (0, 1)^N`."""
        h0 = np.asarray(x, dtype=np.float64)
        h0_nbr = h0[nbrs].mean(axis=1)
        z1 = h0 @ self.w_self_1 + h0_nbr @ self.w_nbr_1 + self.b_1[None, :]
        m1 = z1 > 0.0
        h1 = z1 * m1

        h1_nbr = h1[nbrs].mean(axis=1)
        z2 = h1 @ self.w_self_2 + h1_nbr @ self.w_nbr_2 + self.b_2[None, :]
        m2 = z2 > 0.0
        h2 = z2 * m2

        z_out = (h2 @ self.w_out)[:, 0] + self.b_out[0]
        z_clip = np.clip(z_out, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z_clip))

        self._cache = {
            "h0": h0,
            "h0_nbr": h0_nbr,
            "m1": m1,
            "h1": h1,
            "h1_nbr": h1_nbr,
            "m2": m2,
            "h2": h2,
            "p": p,
            "nbrs": nbrs,
        }
        return p

    def loss_and_grad(self, p: np.ndarray, nbrs: np.ndarray, task: str) -> tuple[float, list[np.ndarray]]:
        """Exakter unüberwachter QUBO-/Ising-Loss + analytischer Backprop-Gradient."""
        n = float(nbrs.shape[0])
        if task == "maxcut_3reg":
            # L = -1/|E| sum_{(u,v)} (p_u(1-p_v) + (1-p_u)p_v)
            p_nb = p[nbrs]
            cut_soft = p[:, None] * (1.0 - p_nb) + (1.0 - p[:, None]) * p_nb
            loss = float(-np.sum(cut_soft) / (3.0 * n))
            dp = -(3.0 - 2.0 * np.sum(p_nb, axis=1)) / (1.5 * n)
        elif task == "mis_3reg":
            # L = -mean(p) + (2.0/N) * sum_{(u,v) in E} p_u p_v
            p_nb = p[nbrs]
            loss = float(-np.mean(p) + (1.0 / n) * np.sum(p[:, None] * p_nb))
            dp = -1.0 / n + (2.0 / n) * np.sum(p_nb, axis=1)
        else:
            raise ValueError(f"Unknown task {task!r}")

        dz_out = dp * p * (1.0 - p)
        h2 = self._cache["h2"]
        dw_out = h2.T @ dz_out[:, None]
        db_out = np.array([float(np.sum(dz_out))], dtype=np.float64)
        dh2 = dz_out[:, None] @ self.w_out.T

        dz2 = dh2 * self._cache["m2"]
        h1 = self._cache["h1"]
        h1_nbr = self._cache["h1_nbr"]
        dw_self_2 = h1.T @ dz2
        dw_nbr_2 = h1_nbr.T @ dz2
        db_2 = np.sum(dz2, axis=0)
        dh1_nbr = dz2 @ self.w_nbr_2.T
        dh1 = dz2 @ self.w_self_2.T + dh1_nbr[nbrs].mean(axis=1)

        dz1 = dh1 * self._cache["m1"]
        h0 = self._cache["h0"]
        h0_nbr = self._cache["h0_nbr"]
        dw_self_1 = h0.T @ dz1
        dw_nbr_1 = h0_nbr.T @ dz1
        db_1 = np.sum(dz1, axis=0)

        return loss, [dw_self_1, dw_nbr_1, db_1, dw_self_2, dw_nbr_2, db_2, dw_out, db_out]


def train_graph_pignn(
    model: GraphPIGNN,
    graphs_train: np.ndarray,
    task: str,
    epochs: int = 120,
    lr: float = 4e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Trainiert das PI-GNN unüberwacht mit Adam auf `N=10` Graphen."""
    rng = np.random.default_rng(seed)
    params = model.params_list()
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    step_t = 0
    n_g, n_nodes, _ = graphs_train.shape
    last_loss = 0.0

    for _ep in range(epochs):
        perm = rng.permutation(n_g)
        for s in range(0, n_g, 16):
            idx = perm[s : s + 16]
            accum = [np.zeros_like(p) for p in params]
            l_sum = 0.0
            for gi in idx:
                x_feat = rng.normal(0.0, 1.0, size=(n_nodes, model.in_dim))
                p = model.forward(x_feat, graphs_train[gi])
                loss, grads = model.loss_and_grad(p, graphs_train[gi], task)
                l_sum += loss
                for a, g in zip(accum, grads):
                    a += g
            inv_bs = 1.0 / float(len(idx))
            step_t += 1
            lr_t = lr * np.sqrt(1.0 - b2 ** step_t) / (1.0 - b1 ** step_t)
            for k, p_arr in enumerate(params):
                gk = accum[k] * inv_bs + 1e-4 * p_arr
                m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * gk
                v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * (gk * gk)
                p_arr -= lr_t * m_adam[k] / (np.sqrt(v_adam[k]) + eps)
            last_loss = l_sum * inv_bs
    return {"final_loss": float(last_loss)}


def eval_pignn_maxcut(
    model: GraphPIGNN,
    nbrs: np.ndarray,
    rng: np.random.Generator,
    restarts: int = 7,
) -> tuple[float, np.ndarray]:
    """Zero-Shot Max-Cut-Auswertung (Best-of-`restarts`) -> `(best_cut_frac, best_spins)`."""
    n = int(nbrs.shape[0])
    best_cut = -1.0
    best_spins = np.zeros(n, dtype=np.int32)
    for _ in range(restarts):
        x_feat = rng.normal(0.0, 1.0, size=(n, model.in_dim))
        p = model.forward(x_feat, nbrs)
        spins = (p >= 0.5).astype(np.int32)
        cut = float(np.sum(spins[:, None] != spins[nbrs])) / (2.0 * 1.5 * n)
        if cut > best_cut:
            best_cut = cut
            best_spins = spins
    return best_cut, best_spins


def eval_pignn_mis(
    model: GraphPIGNN,
    nbrs: np.ndarray,
    rng: np.random.Generator,
    restarts: int = 16,
) -> tuple[float, np.ndarray]:
    """Zero-Shot MIS via wahrscheinlichkeitsgeordnetem konfliktfreien Decoding (Best-of-`restarts`)."""
    n = int(nbrs.shape[0])
    best_sz = -1
    best_set = np.zeros(n, dtype=bool)
    for _ in range(restarts):
        x_feat = rng.normal(0.0, 1.0, size=(n, model.in_dim))
        p = model.forward(x_feat, nbrs)
        order = np.argsort(p)[::-1]
        chosen = np.zeros(n, dtype=bool)
        for u in order:
            if not np.any(chosen[nbrs[u]]):
                chosen[u] = True
        sz = int(chosen.sum())
        if sz > best_sz:
            best_sz = sz
            best_set = chosen
    return float(best_sz) / float(n), best_set


# ---------------------------------------------------------------------------
# Vektorisierte ProveNet-Graphen-Auswertung, Evolution, Pruning & Trace
# ---------------------------------------------------------------------------


def _build_batch_super_neighbors(nbrs_batch: np.ndarray) -> np.ndarray:
    b, n, d = nbrs_batch.shape
    offsets = (np.arange(b, dtype=np.int32) * n)[:, None, None]
    return np.ascontiguousarray((nbrs_batch + offsets).reshape(b * n, d), dtype=np.int32)


def evaluate_graph_genome(
    genome: np.ndarray,
    nbrs_batch: np.ndarray,
    task: str,
    rounds: int,
    num_layers: int = 1,
    rng: np.random.Generator | None = None,
) -> dict[str, float | np.ndarray]:
    """Evaluiert ein homogenes Graph-ROM vektorisiert über alle `B` Graphen im Batch."""
    r = np.random.default_rng(123) if rng is None else rng
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    m, mod_len = g.shape
    b, n, _ = nbrs_batch.shape

    super_topo = GraphTopology(_build_batch_super_neighbors(nbrs_batch))
    st = LayerStack(
        topology=super_topo,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=m,
        mod_len=mod_len,
        init_mode="zero",
        shared_genome=g,
        rng=r,
    )

    if task == "maxcut_3reg":
        st.o[0] = r.integers(0, 65536, size=b * n, dtype=np.uint16) & MAXCUT_MASK7
        down = np.full(b * n, MAXCUT_MASK7, dtype=np.uint16)
    elif task == "mis_3reg":
        st.o[0] = r.integers(0, 65536, size=b * n, dtype=np.uint16)
        down = np.zeros(b * n, dtype=np.uint16)
    else:
        raise ValueError(f"Unknown task {task!r}")

    acts = sample_luby_masks(nbrs_batch, rounds, r).reshape(rounds, b * n)
    for rd in range(rounds):
        act_mask = acts[rd]
        for _ in range(mod_len):
            st.step(i_down_bottom=down, active_mask=act_mask)

    o_end = st.o[0].reshape(b, n)
    if task == "maxcut_3reg":
        best_scores = np.array([evaluate_maxcut_o(o_end[i], nbrs_batch[i])[1] for i in range(b)])
        mean_scores = np.array([evaluate_maxcut_o(o_end[i], nbrs_batch[i])[2] for i in range(b)])
        return {
            "best_mean": float(np.mean(best_scores)),
            "lane_mean": float(np.mean(mean_scores)),
            "per_graph_best": best_scores,
        }

    best_scores = np.array([evaluate_mis_o(o_end[i], nbrs_batch[i])[2] for i in range(b)])
    zero_conf_frac = float(
        np.mean([np.mean(evaluate_mis_o(o_end[i], nbrs_batch[i])[1] == 0) for i in range(b)])
    )
    return {
        "best_mean": float(np.mean(best_scores)),
        "zero_conf_lane_frac": zero_conf_frac,
        "per_graph_best": best_scores,
    }


def _evaluate_population_graphs(
    pop: np.ndarray,
    nbrs_batch: np.ndarray,
    task: str,
    o_init_batch: np.ndarray,
    luby_batch: np.ndarray,
    num_layers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vektorisierte Populationsauswertung `(P, B, N)` in einem einzigen `LayerStack`."""
    p, m, mod_len = pop.shape
    b, n, d = nbrs_batch.shape
    total = p * b * n
    offsets = (np.arange(p * b, dtype=np.int32) * n)[:, None, None]
    super_nbrs = (np.tile(nbrs_batch, (p, 1, 1)) + offsets).reshape(total, d)
    super_topo = GraphTopology(super_nbrs)

    st = LayerStack(
        topology=super_topo,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=m,
        mod_len=mod_len,
        init_mode="zero",
    )
    assert st.memory is not None
    mem = np.repeat(
        np.broadcast_to(pop[:, None, :, :], (p, b, m, mod_len)).reshape(p * b, m, mod_len)[:, None, :, :],
        n,
        axis=1,
    ).reshape(total, m, mod_len)
    st.memory[:] = mem
    st.o[0] = np.tile(o_init_batch, (p, 1)).ravel()
    down = (
        np.full(total, MAXCUT_MASK7, dtype=np.uint16)
        if task == "maxcut_3reg"
        else np.zeros(total, dtype=np.uint16)
    )

    rounds = luby_batch.shape[0]
    for rd in range(rounds):
        act = np.tile(luby_batch[rd], (p, 1)).ravel()
        for _ in range(mod_len):
            st.step(i_down_bottom=down, active_mask=act)

    o_end = st.o[0].reshape(p, b, n)
    p_idx = np.arange(p, dtype=np.intp)[:, None, None, None]
    b_idx = np.arange(b, dtype=np.intp)[None, :, None, None]

    if task == "maxcut_3reg":
        s = (o_end[:, :, :, None] >> LANES7[None, None, None, :]) & np.uint16(1)
        s_nb = s[p_idx, b_idx, nbrs_batch[None, :, :, :], :]
        cuts = np.sum(s[:, :, :, None, :] != s_nb, axis=(2, 3)) / (2.0 * 1.5 * float(n))
        fit = (0.55 * np.max(cuts, axis=2) + 0.45 * np.mean(cuts, axis=2)).mean(axis=1)
        best7 = np.max(cuts, axis=2).mean(axis=1)
        return fit, best7

    s = (o_end[:, :, :, None] >> LANES16[None, None, None, :]) & np.uint16(1)
    s_nb = s[p_idx, b_idx, nbrs_batch[None, :, :, :], :]
    conflicts = np.sum(s[:, :, :, None, :] & s_nb, axis=(2, 3)) // 2
    sizes = np.sum(s, axis=2) / float(n)
    valid = np.where(conflicts == 0, sizes, 0.0)
    soft_pen = sizes - 0.5 * (conflicts / float(1.5 * n))
    fit = (0.60 * np.max(valid, axis=2) + 0.40 * np.mean(np.maximum(0.0, soft_pen), axis=2)).mean(axis=1)
    best16 = np.max(valid, axis=2).mean(axis=1)
    return fit, best16


def evolve_graph_genome(
    task: str,
    num_layers: int = 1,
    num_mods: int = 1,
    mod_len: int = 4,
    pop_size: int = 64,
    generations: int = 110,
    batch_size: int = 24,
    rounds: int = 18,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evolviert ein homogenes Graph-ROM auf `N=10` 3-regulären Graphen."""
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 4096, size=(pop_size, num_mods, mod_len), dtype=np.uint16)

    val_graphs = sample_3regular_graphs(30, 10, np.random.default_rng(seed + 5000))
    best_genome = pop[0].copy()
    best_val = -1.0

    for gen in range(1, generations + 1):
        gs = sample_3regular_graphs(batch_size, 10, rng)
        if task == "maxcut_3reg":
            o0 = rng.integers(0, 65536, size=(batch_size, 10), dtype=np.uint16) & MAXCUT_MASK7
        else:
            o0 = rng.integers(0, 65536, size=(batch_size, 10), dtype=np.uint16)
        luby = sample_luby_masks(gs, rounds, rng)

        fit, _ = _evaluate_population_graphs(pop, gs, task, o0, luby, num_layers=num_layers)
        if gen == 1 or gen % 10 == 0 or gen == generations:
            for ci in np.argsort(fit)[::-1][:4]:
                res_v = evaluate_graph_genome(
                    pop[ci], val_graphs, task, rounds=rounds + 4, num_layers=num_layers,
                    rng=np.random.default_rng(9000 + ci),
                )
                sc = float(res_v["best_mean"])
                if sc > best_val:
                    best_val = sc
                    best_genome = pop[ci].copy()

        elite_n = max(2, pop_size // 12)
        order = np.argsort(fit)[::-1]
        next_pop = np.empty_like(pop)
        next_pop[:elite_n] = pop[order[:elite_n]].copy()

        top_pool = max(4, pop_size // 4)
        for k in range(elite_n, pop_size):
            # Turnierselektion (size=4)
            t_idx = rng.integers(0, pop_size, size=4)
            p1 = pop[t_idx[int(np.argmax(fit[t_idx]))]]
            if rng.random() < 0.55:
                p2 = pop[order[int(rng.integers(0, top_pool))]]
                child = crossover_genomes(p1, p2, rng)
            else:
                child = p1.copy()
            next_pop[k] = mutate_genome(child, rng)
        pop = next_pop

    return best_genome, {"best_val_score": best_val}


def prune_graph_genome_exact(
    genome: np.ndarray,
    val_graphs: np.ndarray,
    task: str,
    rounds: int,
    num_layers: int = 1,
    seed: int = 999,
) -> np.ndarray:
    """Ersetzt alle ROM-Wörter durch NOP, die das Ergebnis auf `val_graphs` nicht verschlechtern."""
    cur = (np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)).copy()
    ref = float(
        evaluate_graph_genome(
            cur, val_graphs, task, rounds, num_layers=num_layers, rng=np.random.default_rng(seed)
        )["best_mean"]
    )
    for idx in np.ndindex(cur.shape):
        if cur[idx] == 0:
            continue
        old = cur[idx]
        cur[idx] = 0
        test_v = float(
            evaluate_graph_genome(
                cur, val_graphs, task, rounds, num_layers=num_layers, rng=np.random.default_rng(seed)
            )["best_mean"]
        )
        if test_v < ref - 1e-9:
            cur[idx] = old
    return cur


def rollout_graph_trace(
    genome: np.ndarray,
    nbrs: np.ndarray,
    task: str,
    rounds: int,
    num_layers: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Protokolliert `(rounds+1, N)` Registerzustände `L0.o` über `rounds` Luby-Takte."""
    r = np.random.default_rng(77) if rng is None else rng
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    m, mod_len = g.shape
    n = int(nbrs.shape[0])
    topo = GraphTopology(nbrs)
    st = LayerStack(
        topology=topo,
        num_layers=num_layers,
        autonomous_top=True,
        num_mods=m,
        mod_len=mod_len,
        init_mode="zero",
        shared_genome=g,
        rng=r,
    )
    if task == "maxcut_3reg":
        st.o[0] = r.integers(0, 65536, size=n, dtype=np.uint16) & MAXCUT_MASK7
        down = np.full(n, MAXCUT_MASK7, dtype=np.uint16)
    else:
        st.o[0] = r.integers(0, 65536, size=n, dtype=np.uint16)
        down = np.zeros(n, dtype=np.uint16)

    hist = np.zeros((rounds + 1, n), dtype=np.uint16)
    hist[0] = st.o[0]
    acts = sample_luby_masks(nbrs, rounds, r)
    for rd in range(rounds):
        for _ in range(mod_len):
            st.step(i_down_bottom=down, active_mask=acts[rd])
        hist[rd + 1] = st.o[0]
    return hist


def count_graph_active_words(genome: np.ndarray) -> int:
    return int(np.count_nonzero(np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)))


def format_graph_rom(genome: np.ndarray) -> str:
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    lines = []
    for m in range(g.shape[0]):
        parts = [f"pc{p}={disassemble_instruction(int(g[m, p]))}" for p in range(g.shape[1]) if g[m, p] != 0]
        lines.append(f"mod{m}: " + (", ".join(parts) if parts else "(all NOP)"))
    return "\n".join(lines)
