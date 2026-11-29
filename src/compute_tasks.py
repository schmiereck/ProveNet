"""Prio 2 (Stufe 1): Zelluläre Rechenaufgaben (Parität, 4:1-Kompression, Vorhersage, Mini-Subset-Sum)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.env import Environment
from src.stack import LayerStack
from src.topology import BatchedTopology, HexGrid2D, Topology

DEFAULT_BASE_TOPO = HexGrid2D(4, 4)


@dataclass(frozen=True)
class TaskResult:
    """Bewertungsergebnis einer Rechenaufgabe auf Train- und ungesehenem Test-Split."""

    fitness: float
    train_metric: float
    test_metric: float
    baseline_metric: float
    details: str


def _tile_genome_memory(
    genome: np.ndarray, base_cells: int, batch_size: int
) -> tuple[int, int, np.ndarray]:
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    if g.ndim == 2:
        num_mods, mod_len = g.shape
        mem = np.broadcast_to(
            g[None, :, :], (base_cells * batch_size, num_mods, mod_len)
        ).copy()
        return num_mods, mod_len, mem
    if g.ndim == 3:
        c, num_mods, mod_len = g.shape
        if c != base_cells:
            raise ValueError(f"Expected {base_cells} cells in genome, got {c}")
        mem = np.tile(g, (batch_size, 1, 1))
        return num_mods, mod_len, mem
    raise ValueError(f"Expected 2D or 3D genome, got shape {g.shape}")


def _make_runner(
    genome: np.ndarray,
    base_topo: Topology,
    batch_size: int,
    use_clocking: bool = False,
    alpha: float = 0.05,
    p_max: float = 0.25,
    beta: float = 0.01,
) -> tuple[LayerStack, Environment | None]:
    num_mods, mod_len, mem = _tile_genome_memory(
        genome, base_topo.num_cells, batch_size
    )
    btopo = BatchedTopology(base_topo, batch_size)
    stack = LayerStack(
        topology=btopo,
        num_layers=2,
        autonomous_top=True,
        num_mods=num_mods,
        mod_len=mod_len,
        init_mode="zero",
        rng=np.random.default_rng(0),
    )
    stack.memory = mem
    # Deterministisches Nicht-Null-Startrauschen (identisch über alle Batch-Elemente),
    # um den 0-Stillstand (Spec 8.2) beim Start zu vermeiden
    o_base = np.random.default_rng(777).integers(
        1, 65536, size=(stack.num_layers, base_topo.num_cells), dtype=np.uint16
    )
    stack.o = np.tile(o_base, (1, batch_size))

    if not use_clocking:
        return stack, None

    env = Environment(
        topology=btopo,
        stack=stack,
        alpha=alpha,
        p_max=p_max,
        clock_threshold=1.0,
        beta=beta,
        mutation_rate=0.0,
        sensor_scale=1000.0,
        r_starve=0.0,
        gamma=2.0,
        copy_mutation_rate=0.0,
        R_init=np.ones(btopo.num_cells, dtype=np.float64),
        rng=np.random.default_rng(0),
    )
    return stack, env


def _step_runner(
    stack: LayerStack,
    env: Environment | None,
    i_down_inputs: np.ndarray,
    sensor_mask: np.ndarray,
) -> None:
    if env is None:
        stack.step(i_down_bottom=i_down_inputs)
        return

    env.apply_diffusion()
    env.clock_acc += env.R
    active_mask = env.clock_acc >= env.clock_threshold
    env.clock_acc[active_mask] -= env.clock_threshold
    env.total_ticks[active_mask] += 1

    env.apply_pumping(stack.o[0], active_mask)
    env.apply_metabolism(active_mask)

    i_down = env.quantize_reality()
    i_down[sensor_mask] = i_down_inputs[sensor_mask]
    stack.step(i_down_bottom=i_down, active_mask=active_mask)


def eval_parity4(
    genome: np.ndarray,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    ticks: int = 8,
    use_clocking: bool = False,
) -> TaskResult:
    """Aufgabe 1: 4-Bit-XOR / Parität über alle 16 möglichen Eingaben."""
    batch_size = 16
    n_cells = base_topo.num_cells
    stack, env = _make_runner(genome, base_topo, batch_size, use_clocking=use_clocking)

    i_down = np.zeros((batch_size, n_cells), dtype=np.uint16)
    sensor_mask = np.zeros((batch_size, n_cells), dtype=np.bool_)
    targets = np.zeros(batch_size, dtype=np.uint16)

    for idx in range(batch_size):
        bits = np.array([(idx >> b) & 1 for b in range(4)], dtype=np.uint16)
        i_down[idx, :4] = np.where(bits == 1, np.uint16(0xFFFF), np.uint16(0x0000))
        sensor_mask[idx, :4] = True
        targets[idx] = np.uint16(int(np.sum(bits)) & 1)

    i_down_flat = i_down.ravel()
    sensor_flat = sensor_mask.ravel()

    for _ in range(ticks):
        _step_runner(stack, env, i_down_flat, sensor_flat)

    out_indices = np.arange(batch_size, dtype=np.intp) * n_cells + (n_cells - 1)
    pred = stack.o[0, out_indices] & np.uint16(1)
    acc = float(np.mean(pred == targets))
    diverse = 1.0 if float(np.std(pred)) > 0.0 else 0.0
    fitness = float(0.92 * acc + 0.08 * diverse)
    return TaskResult(
        fitness=fitness,
        train_metric=acc,
        test_metric=acc,
        baseline_metric=0.50,
        details=f"acc={acc:.3f}, uniq_pred={int(np.unique(pred).size)}",
    )


_COMPRESS_PATTERNS = np.array(
    [
        # 4 verschobene Spitzen
        [15, 0, 0, 0],
        [0, 15, 0, 0],
        [0, 0, 15, 0],
        [0, 0, 0, 15],
        # 4 Rampen
        [0, 5, 10, 15],
        [15, 10, 5, 0],
        [2, 6, 10, 14],
        [14, 10, 6, 2],
        # 4 Blockpaare
        [12, 12, 0, 0],
        [0, 0, 12, 12],
        [12, 0, 12, 0],
        [0, 12, 0, 12],
        # 4 homogene Niveaus
        [1, 1, 1, 1],
        [5, 5, 5, 5],
        [10, 10, 10, 10],
        [15, 15, 15, 15],
    ],
    dtype=np.uint16,
)


def eval_compress_4to1(
    genome_enc_dec: np.ndarray,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    ticks: int = 6,
) -> TaskResult:
    """Aufgabe 2: 4:1-Kompression (16 Bit -> 4-Bit-Engpass -> 16 Bit Rekonstruktion)."""
    g = np.asarray(genome_enc_dec, dtype=np.uint16)
    if g.shape[0] != 2:
        raise ValueError(f"Expected (2, ...) encoder/decoder pair, got {g.shape}")
    enc_genome, dec_genome = g[0], g[1]

    patterns = _COMPRESS_PATTERNS
    batch_size = patterns.shape[0]
    n_cells = base_topo.num_cells

    # 1) Encoder: 4x4 Bit -> 1x4 Bit (Zelle 15)
    enc_stack, _ = _make_runner(enc_genome, base_topo, batch_size, use_clocking=False)
    enc_in = np.zeros((batch_size, n_cells), dtype=np.uint16)
    enc_in[:, :4] = patterns
    enc_flat = enc_in.ravel()
    dummy_mask = np.zeros(batch_size * n_cells, dtype=np.bool_)

    for _ in range(ticks):
        _step_runner(enc_stack, None, enc_flat, dummy_mask)

    z_indices = np.arange(batch_size, dtype=np.intp) * n_cells + (n_cells - 1)
    z_codes = enc_stack.o[0, z_indices] & np.uint16(0x0F)

    # 2) Decoder: 1x4 Bit (Zelle 0) -> 4x4 Bit (Zellen 12..15)
    dec_stack, _ = _make_runner(dec_genome, base_topo, batch_size, use_clocking=False)
    dec_in = np.zeros((batch_size, n_cells), dtype=np.uint16)
    dec_in[:, 0] = z_codes
    dec_flat = dec_in.ravel()

    for _ in range(ticks):
        _step_runner(dec_stack, None, dec_flat, dummy_mask)

    recon = dec_stack.o[0].reshape(batch_size, n_cells)[:, n_cells - 4 : n_cells] & np.uint16(0x0F)
    shifts = np.arange(4, dtype=np.uint16)[None, None, :]
    recon_bits = (recon[:, :, None] >> shifts) & np.uint16(1)
    target_bits = (patterns[:, :, None] >> shifts) & np.uint16(1)

    bit_acc = float(np.mean(recon_bits == target_bits))
    exact_frac = float(np.mean(np.all(recon == patterns, axis=1)))
    unique_codes = int(np.unique(z_codes).size)
    code_util = unique_codes / float(batch_size)

    fitness = float(0.70 * bit_acc + 0.20 * code_util + 0.10 * exact_frac)
    return TaskResult(
        fitness=fitness,
        train_metric=bit_acc,
        test_metric=exact_frac,
        baseline_metric=0.50,
        details=f"bit_acc={bit_acc:.3f}, exact={int(exact_frac * 16)}/16, z_uniq={unique_codes}/16",
    )


def _generate_fib_mod16(a0: int, a1: int, length: int) -> np.ndarray:
    seq = [int(a0) & 0x0F, int(a1) & 0x0F]
    for _ in range(2, length):
        seq.append((seq[-1] + seq[-2]) & 0x0F)
    return np.array(seq, dtype=np.int32)


def eval_predict_fib(
    genome: np.ndarray,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    seq_len: int = 18,
    ticks_per_step: int = 3,
) -> TaskResult:
    """Aufgabe 3: Rekurrenter Online-Vorhersage-Test s_{t+1} = (s_t + s_{t-1}) mod 16."""
    train_seq = _generate_fib_mod16(1, 1, seq_len)
    test_seq = _generate_fib_mod16(1, 3, seq_len)
    seqs = np.stack((train_seq, test_seq), axis=0)  # (2, seq_len)

    batch_size = 2
    n_cells = base_topo.num_cells
    stack, _ = _make_runner(genome, base_topo, batch_size, use_clocking=False)
    dummy_mask = np.zeros(batch_size * n_cells, dtype=np.bool_)

    preds = np.zeros((2, seq_len - 2), dtype=np.int32)
    targets = seqs[:, 2:]

    for t in range(seq_len - 1):
        i_down = np.zeros((batch_size, n_cells), dtype=np.uint16)
        i_down[:, 0] = seqs[:, t].astype(np.uint16)
        i_flat = i_down.ravel()
        for _ in range(ticks_per_step):
            _step_runner(stack, None, i_flat, dummy_mask)
        if t >= 1:
            out_idx = np.arange(batch_size, dtype=np.intp) * n_cells + (n_cells - 1)
            preds[:, t - 1] = (stack.o[0, out_idx] & np.uint16(0x0F)).astype(np.int32)

    train_mae = float(np.mean(np.abs(preds[0] - targets[0]))) / 15.0
    test_mae = float(np.mean(np.abs(preds[1] - targets[1]))) / 15.0
    train_score = max(0.0, 1.0 - train_mae)
    test_score = max(0.0, 1.0 - test_mae)
    train_exact = float(np.mean(preds[0] == targets[0]))
    test_exact = float(np.mean(preds[1] == targets[1]))

    # Naive Persistenz-Baseline (pred = s_t) auf Testsequenz
    naive_mae = float(np.mean(np.abs(seqs[1, 1:-1] - targets[1]))) / 15.0
    naive_score = max(0.0, 1.0 - naive_mae)

    fitness = float(0.85 * train_score + 0.15 * train_exact)
    return TaskResult(
        fitness=fitness,
        train_metric=train_score,
        test_metric=test_score,
        baseline_metric=naive_score,
        details=f"train_ex={train_exact:.2f}, test_ex={test_exact:.2f}, naive={naive_score:.3f}",
    )


def _has_subset_sum(weights: np.ndarray, target: int) -> bool:
    dp = {0}
    for w in weights.tolist():
        dp |= {s + w for s in dp}
    return target in dp


def _build_subset_sum_dataset(
    n_train: int = 40, n_test: int = 24, seed: int = 1234
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_x: list[np.ndarray] = []
    neg_x: list[np.ndarray] = []
    half_total = (n_train + n_test) // 2

    while len(pos_x) < half_total or len(neg_x) < half_total:
        w = rng.integers(1, 16, size=4, dtype=np.int32)
        t = int(rng.integers(2, 31))
        row = np.array([w[0], w[1], w[2], w[3], t], dtype=np.uint16)
        if _has_subset_sum(w, t):
            if len(pos_x) < half_total:
                pos_x.append(row)
        else:
            if len(neg_x) < half_total:
                neg_x.append(row)

    n_tr_half = n_train // 2
    x_train = np.array(pos_x[:n_tr_half] + neg_x[:n_tr_half], dtype=np.uint16)
    y_train = np.array([1] * n_tr_half + [0] * n_tr_half, dtype=np.uint16)

    x_test = np.array(pos_x[n_tr_half:] + neg_x[n_tr_half:], dtype=np.uint16)
    y_test = np.array(
        [1] * (half_total - n_tr_half) + [0] * (half_total - n_tr_half), dtype=np.uint16
    )
    return x_train, y_train, x_test, y_test


_SS_X_TRAIN, _SS_Y_TRAIN, _SS_X_TEST, _SS_Y_TEST = _build_subset_sum_dataset()


def _run_subset_sum_split(
    genome: np.ndarray,
    base_topo: Topology,
    x_data: np.ndarray,
    y_data: np.ndarray,
    ticks: int,
    use_clocking: bool,
    alpha: float = 0.05,
    p_max: float = 0.25,
    beta: float = 0.01,
) -> tuple[float, np.ndarray]:
    batch_size = x_data.shape[0]
    n_cells = base_topo.num_cells
    stack, env = _make_runner(
        genome,
        base_topo,
        batch_size,
        use_clocking=use_clocking,
        alpha=alpha,
        p_max=p_max,
        beta=beta,
    )

    i_down = np.zeros((batch_size, n_cells), dtype=np.uint16)
    i_down[:, :5] = x_data
    sensor_mask = np.zeros((batch_size, n_cells), dtype=np.bool_)
    sensor_mask[:, :5] = True

    i_flat = i_down.ravel()
    s_flat = sensor_mask.ravel()
    for _ in range(ticks):
        _step_runner(stack, env, i_flat, s_flat)

    out_idx = np.arange(batch_size, dtype=np.intp) * n_cells + (n_cells - 1)
    pred = stack.o[0, out_idx] & np.uint16(1)
    acc = float(np.mean(pred == y_data))
    return acc, pred


build_subset_sum_dataset = _build_subset_sum_dataset


def eval_subset_sum4(
    genome: np.ndarray,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    ticks: int = 10,
    use_clocking: bool = False,
    evaluate_test: bool = True,
) -> TaskResult:
    """Aufgabe 4: 4-Element-Subset-Sum-Entscheidung (40 Train / 24 Test)."""
    train_acc, train_pred = _run_subset_sum_split(
        genome, base_topo, _SS_X_TRAIN, _SS_Y_TRAIN, ticks, use_clocking
    )
    diverse = 1.0 if float(np.std(train_pred)) > 0.0 else 0.0
    fitness = float(0.92 * train_acc + 0.08 * diverse)

    if evaluate_test:
        test_acc, _ = _run_subset_sum_split(
            genome, base_topo, _SS_X_TEST, _SS_Y_TEST, ticks, use_clocking
        )
    else:
        test_acc = 0.0

    return TaskResult(
        fitness=fitness,
        train_metric=train_acc,
        test_metric=test_acc,
        baseline_metric=0.50,
        details=f"train={train_acc:.3f}, test={test_acc:.3f}",
    )
