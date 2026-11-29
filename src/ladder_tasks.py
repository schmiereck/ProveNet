"""Generalisierungs-Leiter (sum2_eq -> subset_sum4), Populations-Evaluator & Synthese-Operatoren."""

from __future__ import annotations

import numpy as np

from src.stack import LayerStack
from src.topology import BatchedTopology, HexGrid2D, Topology

DEFAULT_BASE_TOPO = HexGrid2D(4, 4)

LADDER_TASKS: tuple[str, ...] = (
    "sum2_eq",
    "subset_sum2",
    "subset_sum3",
    "subset_sum4",
)

TASK_NUM_INPUTS: dict[str, int] = {
    "sum2_eq": 3,
    "subset_sum2": 3,
    "subset_sum3": 4,
    "subset_sum4": 5,
}


def _subset_sums(weights: np.ndarray) -> set[int]:
    """Liefert alle nicht-leeren Teilsummen eines positiven Gewichts-Vektors."""
    dp: set[int] = {0}
    for w in weights.tolist():
        dp |= {s + int(w) for s in dp}
    dp.discard(0)
    return dp


def sample_ladder_batch(
    task_name: str, batch_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Erzeugt einen exakt 50/50 balancierten Aufgaben-Batch (x, y) als uint16."""
    if task_name not in TASK_NUM_INPUTS:
        raise ValueError(f"Unknown task_name: {task_name!r}")
    if batch_size < 2 or batch_size % 2 != 0:
        raise ValueError(f"batch_size must be an even integer >= 2, got {batch_size}")

    half = batch_size // 2
    pos_rows: list[list[int]] = []
    neg_rows: list[list[int]] = []
    deltas = (-2, -1, 1, 2)

    if task_name == "sum2_eq":
        for i in range(half):
            w0 = int(rng.integers(1, 16))
            w1 = int(rng.integers(1, 16))
            pos_rows.append([w0, w1, w0 + w1])

        for i in range(half):
            w0 = int(rng.integers(1, 16))
            w1 = int(rng.integers(1, 16))
            s = w0 + w1
            if i < half // 2:
                delta = int(rng.choice(deltas))
                t = s + delta
                if t < 2 or t > 30:
                    t = s - delta
            else:
                t = int(rng.integers(2, 31))
                while t == s:
                    t = int(rng.integers(2, 31))
            neg_rows.append([w0, w1, t])

    elif task_name == "subset_sum2":
        for _ in range(half):
            w0 = int(rng.integers(1, 16))
            w1 = int(rng.integers(1, 16))
            t = int(rng.choice((w0, w1, w0 + w1)))
            pos_rows.append([w0, w1, t])

        for i in range(half):
            w0 = int(rng.integers(1, 16))
            w1 = int(rng.integers(1, 16))
            sums = _subset_sums(np.array([w0, w1], dtype=np.int32))
            t = -1
            if i < half // 2:
                base_s = int(rng.choice(tuple(sums)))
                cand = base_s + int(rng.choice(deltas))
                if 1 <= cand <= 30 and cand not in sums:
                    t = cand
            if t < 0:
                t = int(rng.integers(1, 31))
                while t in sums:
                    t = int(rng.integers(1, 31))
            neg_rows.append([w0, w1, t])

    else:
        n_weights = 3 if task_name == "subset_sum3" else 4
        while len(pos_rows) < half or len(neg_rows) < half:
            w = rng.integers(1, 16, size=n_weights, dtype=np.int32)
            t = int(rng.integers(2, 31))
            sums = _subset_sums(w)
            row = [int(v) for v in w.tolist()] + [t]
            if t in sums:
                if len(pos_rows) < half:
                    pos_rows.append(row)
            else:
                if len(neg_rows) < half:
                    neg_rows.append(row)

    x = np.array(pos_rows + neg_rows, dtype=np.uint16)
    y = np.array(([1] * half) + ([0] * half), dtype=np.uint16)
    perm = rng.permutation(batch_size)
    return x[perm], y[perm]


def compute_trivial_baselines(
    task_name: str, x: np.ndarray, y: np.ndarray
) -> dict[str, float]:
    """Berechnet einfache Schwellen- und Paritäts-Baselines auf einem Split."""
    if task_name not in TASK_NUM_INPUTS:
        raise ValueError(f"Unknown task_name: {task_name!r}")
    le_sum = (x[:, -1] <= np.sum(x[:, :-1], axis=1)).astype(np.uint16)
    parity_lsb = ((np.bitwise_xor.reduce(x, axis=1) & np.uint16(1)) == 0).astype(
        np.uint16
    )
    return {
        "le_sum": float(np.mean(le_sum == y)),
        "parity_lsb": float(np.mean(parity_lsb == y)),
    }


class PopulationEvaluator:
    """Vektorisierter Evaluator für gesamte Populationen × Batches in einem LayerStack."""

    def __init__(
        self,
        base_topo: Topology,
        pop_size: int,
        batch_size: int,
        num_layers: int = 1,
        num_mods: int = 2,
        mod_len: int = 8,
    ) -> None:
        if pop_size < 1 or batch_size < 1:
            raise ValueError(
                f"pop_size and batch_size must be >= 1, got {pop_size}, {batch_size}"
            )
        self.base_topo = base_topo
        self.pop_size = int(pop_size)
        self.batch_size = int(batch_size)
        self.num_layers = int(num_layers)
        self.num_mods = int(num_mods)
        self.mod_len = int(mod_len)
        self.base_cells = base_topo.num_cells

        total_instances = self.pop_size * self.batch_size
        self.btopo = BatchedTopology(base_topo, total_instances)
        self.stack = LayerStack(
            topology=self.btopo,
            num_layers=self.num_layers,
            autonomous_top=True,
            num_mods=self.num_mods,
            mod_len=self.mod_len,
            init_mode="zero",
            rng=np.random.default_rng(0),
        )
        o_base = np.random.default_rng(777).integers(
            1, 65536, size=(self.num_layers, self.base_cells), dtype=np.uint16
        )
        self._o_init = np.tile(o_base, (1, total_instances))
        self._out_idx = (
            np.arange(total_instances, dtype=np.intp) * self.base_cells
            + (self.base_cells - 1)
        )

    def evaluate(
        self,
        genomes: np.ndarray,
        x_data: np.ndarray,
        y_data: np.ndarray,
        ticks: int = 12,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bewertet alle Genome der Population parallel auf dem übergebenen Daten-Batch."""
        g = np.asarray(genomes, dtype=np.uint16) & np.uint16(0x0FFF)
        p, b, c = self.pop_size, self.batch_size, self.base_cells
        m, l = self.num_mods, self.mod_len

        if x_data.shape[0] != b or y_data.shape[0] != b:
            raise ValueError(
                f"Expected batch_size={b}, got x={x_data.shape}, y={y_data.shape}"
            )
        if g.ndim == 3:
            if g.shape != (p, m, l):
                raise ValueError(f"Expected shape {(p, m, l)}, got {g.shape}")
            mem = np.ascontiguousarray(
                np.broadcast_to(g[:, None, None, :, :], (p, b, c, m, l))
            ).reshape(p * b * c, m, l)
        elif g.ndim == 4:
            if g.shape != (p, c, m, l):
                raise ValueError(f"Expected shape {(p, c, m, l)}, got {g.shape}")
            mem = np.ascontiguousarray(
                np.broadcast_to(g[:, None, :, :, :], (p, b, c, m, l))
            ).reshape(p * b * c, m, l)
        else:
            raise ValueError(f"Expected 3D or 4D genomes, got shape {g.shape}")

        assert self.stack.pc is not None and self.stack.mod is not None
        self.stack.memory = mem
        self.stack.o = self._o_init.copy()
        self.stack.cond.fill(False)
        self.stack.pc.fill(0)
        self.stack.mod.fill(0)

        i_base = np.zeros((b, c), dtype=np.uint16)
        i_base[:, : x_data.shape[1]] = x_data
        i_flat = np.tile(i_base, (p, 1)).ravel()

        for _ in range(ticks):
            self.stack.step(i_down_bottom=i_flat)

        preds = (self.stack.o[0, self._out_idx] & np.uint16(1)).reshape(p, b)
        correct = preds == y_data[None, :]
        return preds, correct


def lexicase_select(
    correct: np.ndarray, num_select: int, rng: np.random.Generator
) -> np.ndarray:
    """Wählt Eltern per Standard-Lexicase-Selection auf der booleschen Erfolgsmatrix (P, B)."""
    if correct.ndim != 2:
        raise ValueError(f"Expected 2D correct matrix, got shape {correct.shape}")
    pop_size, batch_size = correct.shape
    if num_select <= 0:
        return np.empty(0, dtype=np.intp)

    selected = np.empty(num_select, dtype=np.intp)
    all_idx = np.arange(pop_size, dtype=np.intp)

    for k in range(num_select):
        cases = rng.permutation(batch_size)
        candidates = all_idx
        for case_idx in cases:
            passed = candidates[correct[candidates, case_idx]]
            if passed.size > 0:
                candidates = passed
                if candidates.size == 1:
                    break
        selected[k] = int(rng.choice(candidates))
    return selected


def mutate_genome(genome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Struktur- und ISA-bewusste Mutation eines 2D- (M, L) oder 3D-Genoms (C, M, L)."""
    child = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    if child.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D genome, got shape {child.shape}")

    max_edits = 3 if child.ndim == 3 else 2
    num_edits = int(rng.integers(1, max_edits + 1))
    flat = child.ravel()
    n_words = flat.size
    field_specs = ((0x000F, 0), (0x00F0, 4), (0x0F00, 8))

    for _ in range(num_edits):
        r = rng.random()
        if r < 0.50:
            # Gezielte Feld-Mutation (nur Opcode, SRC_A/NEG_A oder SRC_B/NEG_B)
            idx = int(rng.integers(0, n_words))
            mask, shift = field_specs[int(rng.integers(0, 3))]
            val = int(rng.integers(0, 16)) << shift
            flat[idx] = np.uint16((int(flat[idx]) & ~mask) | val)
        elif r < 0.85:
            # Einzelner Bit-Flip in 0..11
            idx = int(rng.integers(0, n_words))
            bit = int(rng.integers(0, 12))
            flat[idx] ^= np.uint16(1 << bit)
        else:
            # Struktureller Eingriff
            mode_roll = rng.random()
            if child.ndim == 3 and mode_roll < 0.34:
                # Kopiere ein Modul von einer Zelle in eine andere Zelle
                c_src, c_dst = rng.integers(0, child.shape[0], size=2)
                m_idx = int(rng.integers(0, child.shape[1]))
                child[c_dst, m_idx] = child[c_src, m_idx]
            elif mode_roll < 0.67:
                # Kopiere ein Befehlswort auf einen benachbarten PC-Slot
                mod_len = child.shape[-1]
                if child.ndim == 3:
                    ci = int(rng.integers(0, child.shape[0]))
                    mi = int(rng.integers(0, child.shape[1]))
                    pi = int(rng.integers(0, mod_len))
                    step = -1 if rng.random() < 0.5 else 1
                    child[ci, mi, (pi + step) % mod_len] = child[ci, mi, pi]
                else:
                    mi = int(rng.integers(0, child.shape[0]))
                    pi = int(rng.integers(0, mod_len))
                    step = -1 if rng.random() < 0.5 else 1
                    child[mi, (pi + step) % mod_len] = child[mi, pi]
            else:
                # Ersetze ein Befehlswort vollständig
                idx = int(rng.integers(0, n_words))
                flat[idx] = np.uint16(rng.integers(0, 4096))

    return child & np.uint16(0x0FFF)


def crossover_genomes(
    parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Rekombiniert zwei Eltern-Genome zell-, modul- oder blockweise."""
    if parent_a.shape != parent_b.shape:
        raise ValueError(
            f"Parent shapes must match, got {parent_a.shape} vs {parent_b.shape}"
        )
    child = np.array(parent_a, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    pb = np.asarray(parent_b, dtype=np.uint16) & np.uint16(0x0FFF)

    if child.ndim == 3:
        c, m, _ = child.shape
        if rng.random() < 0.5:
            mask = rng.random((c, 1, 1)) < 0.5
        else:
            mask = rng.random((c, m, 1)) < 0.5
        child = np.where(mask, pb, child)
    elif child.ndim == 2:
        m, l = child.shape
        if rng.random() < 0.5:
            for mi in range(m):
                cut = int(rng.integers(1, l)) if l > 1 else 1
                if rng.random() < 0.5:
                    child[mi, cut:] = pb[mi, cut:]
                else:
                    child[mi, :cut] = pb[mi, :cut]
        else:
            mask = rng.random((m, l)) < 0.5
            child[mask] = pb[mask]
    else:
        raise ValueError(f"Expected 2D or 3D genomes, got shape {child.shape}")

    return child & np.uint16(0x0FFF)
