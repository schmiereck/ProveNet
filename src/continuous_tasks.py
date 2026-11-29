"""Kontinuierliche 8-Bit-Aufgaben (Filter, Extrapolation, Online-Vorhersage, 4:1-Autoencoder)."""

from __future__ import annotations

import numpy as np

from src.ladder_tasks import DEFAULT_BASE_TOPO, crossover_genomes, mutate_genome
from src.stack import LayerStack
from src.topology import BatchedTopology, Topology

CONTINUOUS_TASKS: tuple[str, ...] = (
    "smooth_avg4",
    "extrapolate_lin",
    "predict_fib_online",
    "autoenc_4to1",
)


def sample_continuous_batch(
    task_name: str, batch_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Erzeugt einen kontinuierlichen 8-Bit-Aufgaben-Batch (x, y) als uint16."""
    if task_name not in CONTINUOUS_TASKS:
        raise ValueError(f"Unknown continuous task: {task_name!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    b = int(batch_size)
    if task_name == "smooth_avg4":
        x = rng.integers(0, 256, size=(b, 4), dtype=np.uint16)
        y = (np.sum(x.astype(np.int32), axis=1) // 4).astype(np.uint16)
        return x, y

    if task_name == "extrapolate_lin":
        x0 = rng.integers(100, 156, size=b, dtype=np.int32)
        d = rng.integers(-30, 31, size=b, dtype=np.int32)
        x = np.stack((x0, x0 + d, x0 + 2 * d), axis=1).astype(np.uint16)
        y = (x0 + 3 * d).astype(np.uint16)
        return x, y

    if task_name == "predict_fib_online":
        seq_len = 10
        seqs = np.empty((b, seq_len), dtype=np.uint16)
        seqs[:, 0] = rng.integers(0, 256, size=b, dtype=np.uint16)
        seqs[:, 1] = rng.integers(1, 256, size=b, dtype=np.uint16)
        for t in range(2, seq_len):
            seqs[:, t] = (seqs[:, t - 1] + seqs[:, t - 2]) & np.uint16(0xFF)
        return seqs, seqs[:, 2:].copy()

    # autoenc_4to1: 4-Element-Rampe x_i = base + half_slope * offset_i
    base = rng.integers(60, 196, size=b, dtype=np.int32)
    half_slope = rng.integers(-18, 19, size=b, dtype=np.int32)
    offsets = np.array([-3, -1, 1, 3], dtype=np.int32)
    x = (base[:, None] + half_slope[:, None] * offsets[None, :]).astype(np.uint16)
    return x, x.copy()


def compute_regression_metrics(
    preds: np.ndarray, targets: np.ndarray
) -> dict[str, float]:
    """Berechnet MAE, MSE, R² und Toleranztrefferquote (|err| <= 5)."""
    p = np.asarray(preds, dtype=np.float64).ravel()
    t = np.asarray(targets, dtype=np.float64).ravel()
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: preds {p.shape} vs targets {t.shape}")
    err = p - t
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err * err))
    var_t = max(float(np.var(t)), 1e-12)
    r2 = float(1.0 - mse / var_t)
    close5 = float(np.mean(np.abs(err) <= 5.0))
    return {"mae": mae, "mse": mse, "r2": r2, "close5": close5}


def compute_continuous_baselines(
    task_name: str, x: np.ndarray, y: np.ndarray
) -> dict[str, dict[str, float]]:
    """Berechnet konstante Mittelwert- und aufgabenspezifische Baselines."""
    if task_name not in CONTINUOUS_TASKS:
        raise ValueError(f"Unknown continuous task: {task_name!r}")
    const_val = int(round(float(np.mean(y))))
    const_pred = np.full_like(y, const_val)
    baselines = {
        "const_mean": compute_regression_metrics(const_pred, y),
    }
    if task_name == "smooth_avg4":
        baselines["copy_x0"] = compute_regression_metrics(x[:, 0], y)
    elif task_name == "extrapolate_lin":
        baselines["persist_x2"] = compute_regression_metrics(x[:, 2], y)
    elif task_name == "predict_fib_online":
        baselines["persist_st"] = compute_regression_metrics(x[:, 1:-1], y)
    else:
        mean_pred = np.repeat(
            np.round(np.mean(x.astype(np.float64), axis=1, keepdims=True)),
            4,
            axis=1,
        )
        baselines["mean_only"] = compute_regression_metrics(mean_pred, y)
    return baselines


class ContinuousEvaluator:
    """Vektorisierter Evaluator für kontinuierliche 8-Bit-Aufgaben auf Population × Batch."""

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

    def _load_and_reset(self, genomes: np.ndarray) -> None:
        g = np.asarray(genomes, dtype=np.uint16) & np.uint16(0x0FFF)
        p, b, c = self.pop_size, self.batch_size, self.base_cells
        m, l = self.num_mods, self.mod_len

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

    def evaluate(
        self,
        task_name: str,
        genomes: np.ndarray,
        x_data: np.ndarray,
        y_data: np.ndarray,
        ticks: int = 12,
        ticks_per_step: int = 3,
        autoenc_ticks: int = 8,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Bewertet Population × Batch für eine kontinuierliche Aufgabe."""
        if task_name not in CONTINUOUS_TASKS:
            raise ValueError(f"Unknown continuous task: {task_name!r}")
        p, b, c = self.pop_size, self.batch_size, self.base_cells
        if x_data.shape[0] != b or y_data.shape[0] != b:
            raise ValueError(
                f"Expected batch_size={b}, got x={x_data.shape}, y={y_data.shape}"
            )

        if task_name in ("smooth_avg4", "extrapolate_lin"):
            self._load_and_reset(genomes)
            i_base = np.zeros((b, c), dtype=np.uint16)
            i_base[:, : x_data.shape[1]] = x_data
            i_flat = np.tile(i_base, (p, 1)).ravel()
            for _ in range(ticks):
                self.stack.step(i_down_bottom=i_flat)
            preds = (self.stack.o[0, self._out_idx] & np.uint16(0xFF)).reshape(p, b)
            errors = np.abs(
                preds.astype(np.float64) - y_data[None, :].astype(np.float64)
            )
            return preds, errors, {}

        if task_name == "predict_fib_online":
            self._load_and_reset(genomes)
            seq_len = int(x_data.shape[1])
            preds = np.zeros((p, b, seq_len - 2), dtype=np.uint16)
            i_base = np.zeros((b, c), dtype=np.uint16)
            for t in range(seq_len - 1):
                i_base[:, 0] = x_data[:, t]
                i_flat = np.tile(i_base, (p, 1)).ravel()
                for _ in range(ticks_per_step):
                    self.stack.step(i_down_bottom=i_flat)
                if t >= 1:
                    preds[:, :, t - 1] = (
                        self.stack.o[0, self._out_idx] & np.uint16(0xFF)
                    ).reshape(p, b)
            errors = np.mean(
                np.abs(
                    preds.astype(np.float64) - y_data[None, :, :].astype(np.float64)
                ),
                axis=2,
            )
            return preds, errors, {}

        # autoenc_4to1: genomes shape (P, 2, ...)
        g = np.asarray(genomes, dtype=np.uint16)
        if g.ndim not in (4, 5) or g.shape[0] != p or g.shape[1] != 2:
            raise ValueError(
                f"autoenc_4to1 requires genomes of shape ({p}, 2, ...), got {g.shape}"
            )

        enc_genomes = g[:, 0]
        dec_genomes = g[:, 1]

        # 1) Encoder: 4x 8-Bit -> 1x 8-Bit Engpass (Zelle C-1)
        self._load_and_reset(enc_genomes)
        i_enc = np.zeros((b, c), dtype=np.uint16)
        i_enc[:, :4] = x_data
        i_enc_flat = np.tile(i_enc, (p, 1)).ravel()
        for _ in range(autoenc_ticks):
            self.stack.step(i_down_bottom=i_enc_flat)
        z = (self.stack.o[0, self._out_idx] & np.uint16(0xFF)).reshape(p, b)

        # 2) Decoder: 1x 8-Bit (Zelle 0) -> 4x 8-Bit Rekonstruktion (Zellen C-4..C-1)
        self._load_and_reset(dec_genomes)
        i_dec = np.zeros((p * b, c), dtype=np.uint16)
        i_dec[:, 0] = z.ravel()
        i_dec_flat = i_dec.ravel()
        for _ in range(autoenc_ticks):
            self.stack.step(i_down_bottom=i_dec_flat)
        recon = self.stack.o[0].reshape(p, b, c)[:, :, c - 4 : c] & np.uint16(0xFF)
        errors = np.mean(
            np.abs(recon.astype(np.float64) - y_data[None, :, :].astype(np.float64)),
            axis=2,
        )
        return recon, errors, {"z": z}


def epsilon_lexicase_select(
    errors: np.ndarray, num_select: int, rng: np.random.Generator
) -> np.ndarray:
    """MAD-basierte Epsilon-Lexicase-Selection (kleinerer Fehler = besser)."""
    err_arr = np.asarray(errors, dtype=np.float64)
    if err_arr.ndim != 2:
        raise ValueError(f"Expected 2D errors matrix, got shape {err_arr.shape}")
    pop_size, batch_size = err_arr.shape
    if num_select <= 0:
        return np.empty(0, dtype=np.intp)

    med = np.median(err_arr, axis=0, keepdims=True)
    eps = np.median(np.abs(err_arr - med), axis=0)

    selected = np.empty(num_select, dtype=np.intp)
    all_idx = np.arange(pop_size, dtype=np.intp)

    for k in range(num_select):
        cases = rng.permutation(batch_size)
        candidates = all_idx
        for case_idx in cases:
            errs_c = err_arr[candidates, case_idx]
            thresh = float(np.min(errs_c)) + float(eps[case_idx]) + 1e-12
            passed = candidates[errs_c <= thresh]
            if passed.size > 0:
                candidates = passed
                if candidates.size == 1:
                    break
        selected[k] = int(rng.choice(candidates))
    return selected


def mutate_autoenc_genome(
    genome_pair: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Mutiert ein (2, ...)-Encoder/Decoder-Genompaar (40% Enc, 40% Dec, 20% beide)."""
    pair = np.array(genome_pair, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    if pair.shape[0] != 2:
        raise ValueError(f"Expected pair shape (2, ...), got {pair.shape}")
    r = rng.random()
    if r < 0.40:
        pair[0] = mutate_genome(pair[0], rng)
    elif r < 0.80:
        pair[1] = mutate_genome(pair[1], rng)
    else:
        pair[0] = mutate_genome(pair[0], rng)
        pair[1] = mutate_genome(pair[1], rng)
    return pair


def crossover_autoenc_genomes(
    parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Rekombiniert zwei (2, ...)-Encoder/Decoder-Paare."""
    if parent_a.shape != parent_b.shape or parent_a.shape[0] != 2:
        raise ValueError(
            f"Expected matching (2, ...) pairs, got {parent_a.shape} vs {parent_b.shape}"
        )
    if rng.random() < 0.25:
        child = np.empty_like(parent_a, dtype=np.uint16)
        if rng.random() < 0.5:
            child[0] = parent_a[0]
            child[1] = parent_b[1]
        else:
            child[0] = parent_b[0]
            child[1] = parent_a[1]
        return child & np.uint16(0x0FFF)

    child = np.empty_like(parent_a, dtype=np.uint16)
    child[0] = crossover_genomes(parent_a[0], parent_b[0], rng)
    child[1] = crossover_genomes(parent_a[1], parent_b[1], rng)
    return child
