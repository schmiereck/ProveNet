"""Experiment 18 (Track B): Nichtlineare CartPole-Regelstrecke, Sensor-Motor-Interface, NN/LQR-Baselines & Evolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from src.isa import disassemble_instruction
from src.ladder_tasks import crossover_genomes, mutate_genome
from src.stack import LayerStack
from src.topology import BatchedTopology, HexGrid2D

CONTROL_TOPO = HexGrid2D(4, 2)  # 8 Zellen in zwei Reihen (0..3, 4..7)
MOTOR_CELL = 2
MAX_FORCE = 15.0
DT = 0.02
X_LIMIT = 2.4
THETA_LIMIT = 0.42  # ~24 Grad


@dataclass(frozen=True)
class CartPoleBatch:
    """Batch deterministischer CartPole-Episoden mit Windboeen & Sollwertspruengen."""

    init_state: np.ndarray    # (B, 4): [x, x_dot, theta, theta_dot]
    x_ref: np.ndarray         # (B, T)
    wind: np.ndarray          # (B, T)
    gravity: float
    mass_cart: float
    mass_pole: float
    half_length: float
    max_steps: int

    @property
    def batch_size(self) -> int:
        return int(self.init_state.shape[0])


def sample_cartpole_batch(
    batch_size: int,
    rng: np.random.Generator,
    max_steps: int = 250,
    ood: bool = False,
) -> CartPoleBatch:
    """Erzeugt ID-Trainings-/Test-Episoden oder schwere OOD-Stress-Episoden."""
    b = int(batch_size)
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    if not ood:
        gravity = 9.8
        mass_cart = 1.0
        mass_pole = 0.10
        half_length = 0.50
        x0 = rng.uniform(-0.8, 0.8, size=b)
        xd0 = rng.uniform(-0.5, 0.5, size=b)
        th0 = rng.uniform(-0.22, 0.22, size=b)
        thd0 = rng.uniform(-0.5, 0.5, size=b)
        wind_amp = 6.0
    else:
        gravity = 9.8
        mass_cart = 1.0
        mass_pole = 0.22
        half_length = 0.75
        x0 = rng.uniform(-0.8, 0.8, size=b)
        xd0 = rng.uniform(-0.6, 0.6, size=b)
        th0 = rng.uniform(-0.28, 0.28, size=b)
        thd0 = rng.uniform(-0.6, 0.6, size=b)
        wind_amp = 12.0

    init_state = np.stack((x0, xd0, th0, thd0), axis=1).astype(np.float64)
    x_ref = np.zeros((b, max_steps), dtype=np.float64)
    wind = np.zeros((b, max_steps), dtype=np.float64)

    for i in range(b):
        if ood:
            # Feste stufenweise Sollwertspruenge (0.0 -> +0.8 -> -0.6)
            t1 = max_steps // 3
            t2 = (2 * max_steps) // 3
            x_ref[i, :t1] = 0.0
            x_ref[i, t1:t2] = 0.8
            x_ref[i, t2:] = -0.6
        else:
            # 2 zufaellige Sollwert-Spruenge pro Episode in [-0.8, 0.8]
            t_q1 = max(1, max_steps // 4)
            t_q2 = max(t_q1 + 1, max_steps // 2)
            t_q3 = max(t_q2 + 1, (4 * max_steps) // 5)
            s1 = int(rng.integers(t_q1, t_q2))
            s2 = int(rng.integers(t_q2, t_q3))
            v0 = float(rng.uniform(-0.6, 0.6))
            v1 = float(rng.uniform(-0.8, 0.8))
            v2 = float(rng.uniform(-0.8, 0.8))
            x_ref[i, :s1] = v0
            x_ref[i, s1:s2] = v1
            x_ref[i, s2:] = v2

        # 2-3 Windboeen (je ~0.36 s = 18 Takte) pro Episode
        n_gusts = 3 if ood else 2
        for g_k in range(n_gusts):
            lo = 25 + g_k * max(30, (max_steps - 60) // n_gusts)
            hi = min(max_steps - 22, lo + 40)
            if hi > lo:
                t_g = int(rng.integers(lo, hi))
                sgn = -1.0 if (g_k % 2 == 1) else 1.0
                if not ood and rng.random() < 0.5:
                    sgn = -sgn
                amp = wind_amp if ood else float(rng.uniform(0.6 * wind_amp, wind_amp))
                wind[i, t_g : t_g + 18] += sgn * amp

    return CartPoleBatch(
        init_state=init_state,
        x_ref=x_ref,
        wind=wind,
        gravity=gravity,
        mass_cart=mass_cart,
        mass_pole=mass_pole,
        half_length=half_length,
        max_steps=int(max_steps),
    )


def step_cartpole_physics(
    state: np.ndarray,
    force_ctrl: np.ndarray,
    wind_force: np.ndarray,
    gravity: float = 9.8,
    mass_cart: float = 1.0,
    mass_pole: float = 0.10,
    half_length: float = 0.50,
    dt: float = DT,
) -> np.ndarray:
    """Nichtlineare Barto-Sutton-Anderson (1983) CartPole-Dynamik (semi-impliziter Euler)."""
    x = state[:, 0]
    x_dot = state[:, 1]
    theta = state[:, 2]
    theta_dot = state[:, 3]

    total_mass = mass_cart + mass_pole
    pole_ml = mass_pole * half_length
    f_total = np.clip(force_ctrl, -MAX_FORCE, MAX_FORCE) + wind_force

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    temp = (f_total + pole_ml * theta_dot * theta_dot * sin_t) / total_mass
    theta_acc = (gravity * sin_t - cos_t * temp) / (
        half_length * (4.0 / 3.0 - (mass_pole * cos_t * cos_t) / total_mass)
    )
    x_acc = temp - pole_ml * theta_acc * cos_t / total_mass

    new_x_dot = x_dot + dt * x_acc
    new_x = x + dt * new_x_dot
    new_theta_dot = theta_dot + dt * theta_acc
    new_theta = theta + dt * new_theta_dot
    return np.stack((new_x, new_x_dot, new_theta, new_theta_dot), axis=1)


def compute_step_reward(
    state: np.ndarray, x_ref: np.ndarray, force_ctrl: np.ndarray, alive: np.ndarray
) -> np.ndarray:
    """Berechnet stufenweisen Regelguete-Score in [0, 1] fuer lebende Episoden."""
    e_x = (state[:, 0] - x_ref) / X_LIMIT
    th = state[:, 2] / THETA_LIMIT
    xd = state[:, 1] / 3.0
    thd = state[:, 3] / 3.0
    u = force_ctrl / MAX_FORCE
    raw = 1.0 - 0.25 * e_x * e_x - 0.50 * th * th - 0.05 * xd * xd - 0.05 * thd * thd - 0.02 * u * u
    return np.where(alive, np.clip(raw, 0.0, 1.0), 0.0)


def encode_control_sensors(
    e_x: np.ndarray,
    x_dot: np.ndarray,
    theta: np.ndarray,
    theta_dot: np.ndarray,
    blind_vel: bool = False,
) -> np.ndarray:
    """Kodiert 4 physikalische Zustaende in vorzeichenbehaftete 12-Bit Fixpunkt-Sensoren auf HexGrid2D(4, 2)."""
    n = int(e_x.shape[0])
    out = np.zeros((n, 8), dtype=np.uint16)
    c0 = np.clip(np.rint(e_x * 512.0), -2048, 2047).astype(np.int16).astype(np.uint16)
    c2 = np.clip(np.rint(theta * 4096.0), -2048, 2047).astype(np.int16).astype(np.uint16)
    out[:, 0] = c0
    out[:, 2] = c2
    if not blind_vel:
        c1 = np.clip(np.rint(x_dot * 512.0), -2048, 2047).astype(np.int16).astype(np.uint16)
        c3 = np.clip(np.rint(theta_dot * 1024.0), -2048, 2047).astype(np.int16).astype(np.uint16)
        out[:, 1] = c1
        out[:, 3] = c3
    return out


def decode_motor_force(o_motor: np.ndarray) -> np.ndarray:
    """Dekodiert L0.o[MOTOR_CELL] (int16) in Stellkraft F in [-15.0, +15.0] N."""
    signed_val = np.asarray(o_motor, dtype=np.uint16).astype(np.int16).astype(np.float64)
    return np.clip(signed_val / 256.0, -MAX_FORCE, MAX_FORCE)


class BatchedControlEvaluator:
    """Vektorisierter CartPole-Evaluator ueber Population x Episode-Batch."""

    def __init__(
        self,
        pop_size: int,
        batch_size: int,
        num_layers: int = 1,
        num_mods: int = 2,
        mod_len: int = 8,
        ticks_per_step: int = 6,
        stateful: bool = False,
        blind_vel: bool = False,
    ) -> None:
        self.base_topo = CONTROL_TOPO
        self.pop_size = int(pop_size)
        self.batch_size = int(batch_size)
        self.n_total = self.pop_size * self.batch_size
        self.n_cells = self.base_topo.num_cells
        self.num_layers = int(num_layers)
        self.num_mods = int(num_mods)
        self.mod_len = int(mod_len)
        self.ticks_per_step = int(ticks_per_step)
        self.stateful = bool(stateful)
        self.blind_vel = bool(blind_vel)

        btopo = BatchedTopology(self.base_topo, self.n_total)
        self.stack = LayerStack(
            topology=btopo,
            num_layers=self.num_layers,
            autonomous_top=True,
            num_mods=self.num_mods,
            mod_len=self.mod_len,
            init_mode="zero",
            rng=np.random.default_rng(0),
        )
        self._motor_idx = np.arange(self.n_total, dtype=np.intp) * self.n_cells + MOTOR_CELL

    def _load_and_reset_memory(self, genomes: np.ndarray) -> None:
        g = np.asarray(genomes, dtype=np.uint16) & np.uint16(0x0FFF)
        p, b, c, m, l = self.pop_size, self.batch_size, self.n_cells, self.num_mods, self.mod_len
        if g.ndim == 3:
            # Homogen: (P, M, L)
            mem = np.ascontiguousarray(
                np.broadcast_to(g[:, None, None, :, :], (p, b, c, m, l))
            ).reshape(self.n_total * c, m, l)
        elif g.ndim == 4:
            # Heterogen: (P, C, M, L)
            mem = np.ascontiguousarray(
                np.broadcast_to(g[:, None, :, :, :], (p, b, c, m, l))
            ).reshape(self.n_total * c, m, l)
        else:
            raise ValueError(f"Expected 3D or 4D genome batch, got {g.shape}")

        self.stack.memory = mem
        self._reset_state()

    def _reset_state(self) -> None:
        assert self.stack.pc is not None and self.stack.mod is not None
        self.stack.o.fill(0)
        self.stack.cond.fill(False)
        self.stack.pc.fill(0)
        self.stack.mod.fill(0)

    def evaluate(
        self, genomes: np.ndarray, batch: CartPoleBatch
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Rollt `pop_size` Genome ueber alle `batch_size` Episoden parallel aus."""
        if batch.batch_size != self.batch_size:
            raise ValueError(f"Expected batch_size={self.batch_size}, got {batch.batch_size}")

        self._load_and_reset_memory(genomes)
        ep_idx = np.tile(np.arange(self.batch_size, dtype=np.intp), self.pop_size)

        state = batch.init_state[ep_idx].copy()
        alive = np.ones(self.n_total, dtype=np.bool_)
        reward_sum = np.zeros(self.n_total, dtype=np.float64)
        surv_steps = np.zeros(self.n_total, dtype=np.float64)
        abs_err_sum = np.zeros(self.n_total, dtype=np.float64)

        for t in range(batch.max_steps):
            if not np.any(alive):
                break
            if not self.stateful:
                self._reset_state()

            xref_t = batch.x_ref[ep_idx, t]
            e_x = state[:, 0] - xref_t
            sensors = encode_control_sensors(
                e_x, state[:, 1], state[:, 2], state[:, 3], blind_vel=self.blind_vel
            )
            i_flat = sensors.ravel()
            for _ in range(self.ticks_per_step):
                self.stack.step(i_down_bottom=i_flat)

            force_ctrl = decode_motor_force(self.stack.o[0, self._motor_idx])
            force_ctrl = np.where(alive, force_ctrl, 0.0)

            next_state = step_cartpole_physics(
                state,
                force_ctrl,
                batch.wind[ep_idx, t],
                gravity=batch.gravity,
                mass_cart=batch.mass_cart,
                mass_pole=batch.mass_pole,
                half_length=batch.half_length,
            )
            failed = (np.abs(next_state[:, 0]) > X_LIMIT) | (
                np.abs(next_state[:, 2]) > THETA_LIMIT
            )
            step_alive = alive & (~failed)
            reward_sum += compute_step_reward(next_state, xref_t, force_ctrl, step_alive)
            surv_steps += step_alive.astype(np.float64)
            abs_err_sum += np.where(step_alive, np.abs(next_state[:, 0] - xref_t), 0.0)
            alive = step_alive
            state = next_state

        mean_score = (reward_sum / float(batch.max_steps)).reshape(
            self.pop_size, self.batch_size
        )
        survival = (surv_steps / float(batch.max_steps)).reshape(
            self.pop_size, self.batch_size
        )
        track_mae = (
            abs_err_sum / np.maximum(surv_steps, 1.0)
        ).reshape(self.pop_size, self.batch_size)
        return mean_score, {"survival": survival, "track_mae": track_mae}


class ControlControllerProtocol(Protocol):
    """Einheitliche Schnittstelle fuer ProveNet-, NN- und LQR-Regler."""

    name: str
    total_bytes: int

    def reset(self) -> None: ...
    def act(self, x: float, x_dot: float, theta: float, theta_dot: float, x_ref: float) -> float: ...


class ProveNetController:
    """Einzel-Instanz-Ausfuehrung eines evolvierten ProveNet-Regler-ROMs."""

    def __init__(
        self,
        genome: np.ndarray,
        num_layers: int = 1,
        ticks_per_step: int = 6,
        stateful: bool = False,
        blind_vel: bool = False,
        name: str = "ProveNet",
    ) -> None:
        self.genome = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
        self.num_layers = int(num_layers)
        self.ticks_per_step = int(ticks_per_step)
        self.stateful = bool(stateful)
        self.blind_vel = bool(blind_vel)
        self.name = name

        num_mods = int(self.genome.shape[-2])
        mod_len = int(self.genome.shape[-1])
        self.active_words = int(np.count_nonzero(self.genome))
        # Total belegter ROM-Speicher in Bytes (12-Bit pro Wort -> 1.5 Bytes) und aktive Befehle
        self.total_bytes = int(np.ceil(self.genome.size * 1.5))
        self.active_bytes = float(self.active_words * 1.5)

        self.stack = LayerStack(
            topology=CONTROL_TOPO,
            num_layers=self.num_layers,
            autonomous_top=True,
            num_mods=num_mods,
            mod_len=mod_len,
            init_mode="zero",
            rng=np.random.default_rng(0),
        )
        if self.genome.ndim == 2:
            self.mem = np.broadcast_to(self.genome[None, :, :], (8, num_mods, mod_len)).copy()
        else:
            self.mem = self.genome.copy()
        self.last_l0_o = np.zeros(8, dtype=np.uint16)
        self.reset()

    def reset(self) -> None:
        assert self.stack.pc is not None and self.stack.mod is not None
        self.stack.memory = self.mem.copy()
        self.stack.o.fill(0)
        self.stack.cond.fill(False)
        self.stack.pc.fill(0)
        self.stack.mod.fill(0)
        self.last_l0_o.fill(0)

    def act(
        self, x: float, x_dot: float, theta: float, theta_dot: float, x_ref: float
    ) -> float:
        if not self.stateful:
            assert self.stack.pc is not None and self.stack.mod is not None
            self.stack.o.fill(0)
            self.stack.cond.fill(False)
            self.stack.pc.fill(0)
            self.stack.mod.fill(0)

        sens = encode_control_sensors(
            np.array([x - x_ref]),
            np.array([x_dot]),
            np.array([theta]),
            np.array([theta_dot]),
            blind_vel=self.blind_vel,
        )[0]
        for _ in range(self.ticks_per_step):
            self.stack.step(i_down_bottom=sens)
        self.last_l0_o = self.stack.o[0].copy()
        return float(decode_motor_force(np.array([self.stack.o[0, MOTOR_CELL]]))[0])


class LQRController:
    """Klassischer linearer Zustandsregler als mathematische Ober-Baseline (4 Sensoren)."""

    def __init__(self, name: str = "LQR (linear)") -> None:
        self.name = name
        self.num_params = 4
        self.total_bytes = 16  # 4 float32 Koeffizienten

    def reset(self) -> None:
        pass

    def act(
        self, x: float, x_dot: float, theta: float, theta_dot: float, x_ref: float
    ) -> float:
        f = 1.5 * (x - x_ref) + 2.4 * x_dot + 32.0 * theta + 7.2 * theta_dot
        return float(np.clip(f, -MAX_FORCE, MAX_FORCE))


class MLPController:
    """Mehrschichtiges Perzeptron (tanh + 15*tanh Output) fuer direkten NN-Vergleich."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...],
        weights: np.ndarray | None = None,
        blind_vel: bool = False,
        name: str = "MLP",
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.blind_vel = bool(blind_vel)
        self.name = name
        self.shapes: list[tuple[int, int]] = []
        dims = [self.in_dim, *self.hidden_dims, 1]
        n_params = 0
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            n_params += d_in * d_out + d_out
        self.num_params = n_params
        self.total_bytes = 4 * n_params  # float32
        self.int8_bytes = n_params
        self.macs_per_step = sum(d_in * d_out for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.theta_vec = (
            np.zeros(n_params, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64).copy()
        )
        if self.theta_vec.shape != (n_params,):
            raise ValueError(f"Expected {n_params} weights, got {self.theta_vec.shape}")
        self._layers = self._unpack(self.theta_vec)

    def _unpack(self, vec: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        dims = [self.in_dim, *self.hidden_dims, 1]
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        pos = 0
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            w_sz = d_in * d_out
            w = vec[pos : pos + w_sz].reshape(d_in, d_out)
            pos += w_sz
            b = vec[pos : pos + d_out]
            pos += d_out
            layers.append((w, b))
        return layers

    def reset(self) -> None:
        pass

    def forward_batch(self, x_mat: np.ndarray, pop_vecs: np.ndarray | None = None) -> np.ndarray:
        """Berechnet fuer Batch (N, in_dim) oder Population (P, B, in_dim) die Kraft."""
        if pop_vecs is None:
            h = x_mat
            for idx, (w, b) in enumerate(self._layers):
                h = h @ w + b
                h = np.tanh(h)
            return MAX_FORCE * h[:, 0]

        p = pop_vecs.shape[0]
        dims = [self.in_dim, *self.hidden_dims, 1]
        h = x_mat  # (P, B, in_dim)
        pos = 0
        for l_idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
            w_sz = d_in * d_out
            w = pop_vecs[:, pos : pos + w_sz].reshape(p, d_in, d_out)
            pos += w_sz
            b = pop_vecs[:, pos : pos + d_out][:, None, :]
            pos += d_out
            h = np.tanh(np.einsum("pbi,pio->pbo", h, w) + b)
        return MAX_FORCE * h[:, :, 0]

    def act(
        self, x: float, x_dot: float, theta: float, theta_dot: float, x_ref: float
    ) -> float:
        if self.blind_vel:
            obs = np.array([[(x - x_ref) / X_LIMIT, theta / THETA_LIMIT]], dtype=np.float64)
        else:
            obs = np.array(
                [[(x - x_ref) / X_LIMIT, x_dot / 3.0, theta / THETA_LIMIT, theta_dot / 3.0]],
                dtype=np.float64,
            )
        return float(self.forward_batch(obs)[0])


class ElmanRNNController:
    """Rekurrentes Elman-RNN (h_t = tanh(W_ih x + W_hh h + b)) als Stateful-NN-Baseline."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        weights: np.ndarray | None = None,
        blind_vel: bool = True,
        name: str = "Elman-RNN",
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.blind_vel = bool(blind_vel)
        self.name = name
        n_params = (
            self.in_dim * self.hidden_dim
            + self.hidden_dim * self.hidden_dim
            + self.hidden_dim
            + self.hidden_dim * 1
            + 1
        )
        self.num_params = n_params
        self.total_bytes = 4 * n_params
        self.int8_bytes = n_params
        self.macs_per_step = (
            self.in_dim * self.hidden_dim + self.hidden_dim * self.hidden_dim + self.hidden_dim
        )
        self.theta_vec = (
            np.zeros(n_params, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64).copy()
        )
        if self.theta_vec.shape != (n_params,):
            raise ValueError(f"Expected {n_params} weights, got {self.theta_vec.shape}")
        self.h = np.zeros(self.hidden_dim, dtype=np.float64)

    def reset(self) -> None:
        self.h.fill(0.0)

    def _unpack_pop(
        self, pop_vecs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p, hd, idim = pop_vecs.shape[0], self.hidden_dim, self.in_dim
        pos = 0
        s1 = idim * hd
        w_ih = pop_vecs[:, pos : pos + s1].reshape(p, idim, hd)
        pos += s1
        s2 = hd * hd
        w_hh = pop_vecs[:, pos : pos + s2].reshape(p, hd, hd)
        pos += s2
        b_h = pop_vecs[:, pos : pos + hd][:, None, :]
        pos += hd
        w_ho = pop_vecs[:, pos : pos + hd].reshape(p, hd, 1)
        pos += hd
        b_o = pop_vecs[:, pos : pos + 1][:, None, :]
        return w_ih, w_hh, b_h, w_ho, b_o

    def act(
        self, x: float, x_dot: float, theta: float, theta_dot: float, x_ref: float
    ) -> float:
        if self.blind_vel:
            obs = np.array([[((x - x_ref) / X_LIMIT), theta / THETA_LIMIT]], dtype=np.float64)
        else:
            obs = np.array(
                [[(x - x_ref) / X_LIMIT, x_dot / 3.0, theta / THETA_LIMIT, theta_dot / 3.0]],
                dtype=np.float64,
            )
        w_ih, w_hh, b_h, w_ho, b_o = self._unpack_pop(self.theta_vec[None, :])
        pre = obs @ w_ih[0] + self.h[None, :] @ w_hh[0] + b_h[0]
        self.h = np.tanh(pre[0])
        out = np.tanh(self.h[None, :] @ w_ho[0] + b_o[0])[0, 0]
        return float(MAX_FORCE * out)


def _evaluate_nn_pop(
    model_proto: MLPController | ElmanRNNController,
    pop_vecs: np.ndarray,
    batch: CartPoleBatch,
) -> np.ndarray:
    p = pop_vecs.shape[0]
    b = batch.batch_size
    n_tot = p * b
    ep_idx = np.tile(np.arange(b, dtype=np.intp), p)
    state = batch.init_state[ep_idx].copy()
    alive = np.ones(n_tot, dtype=np.bool_)
    reward_sum = np.zeros(n_tot, dtype=np.float64)

    is_rnn = isinstance(model_proto, ElmanRNNController)
    if is_rnn:
        w_ih, w_hh, b_h, w_ho, b_o = model_proto._unpack_pop(pop_vecs)
        h_rnn = np.zeros((p, b, model_proto.hidden_dim), dtype=np.float64)

    for t in range(batch.max_steps):
        if not np.any(alive):
            break
        xref_t = batch.x_ref[ep_idx, t]
        e_x = (state[:, 0] - xref_t) / X_LIMIT
        th = state[:, 2] / THETA_LIMIT
        if model_proto.blind_vel:
            obs = np.stack((e_x, th), axis=1).reshape(p, b, 2)
        else:
            obs = np.stack((e_x, state[:, 1] / 3.0, th, state[:, 3] / 3.0), axis=1).reshape(p, b, 4)

        if is_rnn:
            pre = np.einsum("pbi,pio->pbo", obs, w_ih) + np.einsum("pbh,phj->pbj", h_rnn, w_hh) + b_h
            h_rnn = np.tanh(pre)
            force_ctrl = MAX_FORCE * np.tanh(np.einsum("pbh,pho->pbo", h_rnn, w_ho) + b_o)[:, :, 0]
        else:
            assert isinstance(model_proto, MLPController)
            force_ctrl = model_proto.forward_batch(obs, pop_vecs)

        force_flat = np.where(alive, force_ctrl.ravel(), 0.0)
        next_state = step_cartpole_physics(
            state,
            force_flat,
            batch.wind[ep_idx, t],
            gravity=batch.gravity,
            mass_cart=batch.mass_cart,
            mass_pole=batch.mass_pole,
            half_length=batch.half_length,
        )
        failed = (np.abs(next_state[:, 0]) > X_LIMIT) | (np.abs(next_state[:, 2]) > THETA_LIMIT)
        step_alive = alive & (~failed)
        reward_sum += compute_step_reward(next_state, xref_t, force_flat, step_alive)
        alive = step_alive
        state = next_state

    return (reward_sum / float(batch.max_steps)).reshape(p, b).mean(axis=1)


def train_nn_policy_es(
    model: MLPController | ElmanRNNController,
    seed: int = 42,
    pop_size: int = 64,
    generations: int = 140,
    batch_size: int = 16,
    max_steps: int = 250,
    sigma: float = 0.25,
    lr: float = 0.08,
) -> MLPController | ElmanRNNController:
    """Trainiert MLP oder Elman-RNN via antithetischem Rank-ES + Adam auf CartPoleBatch."""
    if pop_size % 2 != 0:
        raise ValueError("pop_size must be even for antithetic ES")
    rng = np.random.default_rng(seed)
    n_p = model.num_params
    theta = rng.normal(0.0, 0.25, size=n_p)
    m_adam = np.zeros(n_p, dtype=np.float64)
    v_adam = np.zeros(n_p, dtype=np.float64)
    half = pop_size // 2

    best_theta = theta.copy()
    best_score = -1.0
    train_batch = sample_cartpole_batch(batch_size, rng, max_steps=max_steps, ood=False)
    val_batch = sample_cartpole_batch(batch_size, np.random.default_rng(seed + 999), max_steps=max_steps, ood=False)

    for gen in range(1, generations + 1):
        if gen > 1 and gen % 10 == 1:
            train_batch = sample_cartpole_batch(batch_size, rng, max_steps=max_steps, ood=False)

        eps_half = rng.normal(0.0, 1.0, size=(half, n_p))
        eps = np.concatenate((eps_half, -eps_half), axis=0)
        pop_vecs = theta[None, :] + sigma * eps
        scores = _evaluate_nn_pop(model, pop_vecs, train_batch)

        # Zentrierte Raenge in [-0.5, +0.5]
        ranks = np.empty(pop_size, dtype=np.float64)
        ranks[np.argsort(scores)] = np.linspace(-0.5, 0.5, pop_size)
        grad = (eps.T @ ranks) / (pop_size * sigma)

        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
        m_hat = m_adam / (1.0 - 0.9**gen)
        v_hat = v_adam / (1.0 - 0.999**gen)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        if gen % 20 == 0 or gen == generations:
            val_sc = float(_evaluate_nn_pop(model, theta[None, :], val_batch)[0])
            if val_sc >= best_score:
                best_score = val_sc
                best_theta = theta.copy()

    if isinstance(model, MLPController):
        return MLPController(
            model.in_dim, model.hidden_dims, best_theta, blind_vel=model.blind_vel, name=model.name
        )
    return ElmanRNNController(
        model.in_dim, model.hidden_dim, best_theta, blind_vel=model.blind_vel, name=model.name
    )


def evolve_control_genome(
    is_het: bool,
    num_layers: int = 1,
    ticks_per_step: int = 6,
    stateful: bool = False,
    blind_vel: bool = False,
    pop_size: int = 48,
    generations: int = 120,
    batch_size: int = 16,
    max_steps: int = 250,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, object]]:
    """Evolviert ein ProveNet-ROM fuer nichtlineare CartPole-Regelung."""
    rng = np.random.default_rng(seed)
    num_mods, mod_len = 2, 8
    g_shape = (8, num_mods, mod_len) if is_het else (num_mods, mod_len)
    population = rng.integers(0, 4096, size=(pop_size, *g_shape), dtype=np.uint16)

    ev = BatchedControlEvaluator(
        pop_size=pop_size,
        batch_size=batch_size,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
        ticks_per_step=ticks_per_step,
        stateful=stateful,
        blind_vel=blind_vel,
    )
    val_batch = sample_cartpole_batch(
        batch_size, np.random.default_rng(seed + 888), max_steps=max_steps, ood=False
    )
    train_batch = sample_cartpole_batch(batch_size, rng, max_steps=max_steps, ood=False)

    best_genome = population[0].copy()
    best_val = -1.0
    history: list[dict[str, float]] = []

    for gen in range(1, generations + 1):
        if gen > 1 and gen % 10 == 1:
            train_batch = sample_cartpole_batch(batch_size, rng, max_steps=max_steps, ood=False)

        scores_mat, info = ev.evaluate(population, train_batch)
        fit = scores_mat.mean(axis=1)
        order = np.argsort(fit)[::-1]

        if gen == 1 or gen % 20 == 0 or gen == generations:
            # Validierungs-Check auf festem Val-Batch fuer die Top-4 Eliten
            top_elites = population[order[:4]]
            val_pad = np.repeat(top_elites, (pop_size + 3) // 4, axis=0)[:pop_size]
            val_scores, val_info = ev.evaluate(val_pad, val_batch)
            val_means = val_scores[:4].mean(axis=1)
            vi = int(np.argmax(val_means))
            v_sc = float(val_means[vi])
            v_surv = float(val_info["survival"][vi].mean())
            if v_sc >= best_val:
                best_val = v_sc
                best_genome = top_elites[vi].copy()
            history.append(
                {
                    "gen": float(gen),
                    "train_score": round(float(fit[order[0]]), 4),
                    "val_score": round(v_sc, 4),
                    "val_surv": round(v_surv, 4),
                }
            )
            print(
                f"  Gen {gen:3d}: Train={float(fit[order[0]]):.4f} | "
                f"ValScore={v_sc:.4f} (Surv={v_surv:.2%})",
                flush=True,
            )

        if gen == generations:
            break

        next_pop: list[np.ndarray] = [population[int(order[k])].copy() for k in range(min(6, pop_size))]
        while len(next_pop) < pop_size:
            ta = rng.choice(pop_size, size=min(5, pop_size), replace=False)
            pa = population[int(ta[int(np.argmax(fit[ta]))])]
            if rng.random() < 0.45:
                tb = rng.choice(pop_size, size=min(5, pop_size), replace=False)
                pb = population[int(tb[int(np.argmax(fit[tb]))])]
                child = mutate_genome(crossover_genomes(pa, pb, rng), rng)
            else:
                child = mutate_genome(pa, rng)
            next_pop.append(child)
        population = np.stack(next_pop, axis=0)

    return best_genome, {"history": history, "best_val_score": round(best_val, 4)}


def prune_control_genome_exact(
    genome: np.ndarray,
    eval_batch: CartPoleBatch,
    num_layers: int = 1,
    ticks_per_step: int = 6,
    stateful: bool = False,
    blind_vel: bool = False,
) -> tuple[np.ndarray, int]:
    """Entfernt Befehle (NOP=0) exakt verlustfrei bzgl. aller ausgegebenen Stellkraefte."""
    pruned = np.array(genome, dtype=np.uint16, copy=True) & np.uint16(0x0FFF)
    if not stateful:
        # Sammle Zustaende aus einer konkreten Ausrollung, pruefe bitgenaue L0.o[MOTOR_CELL] Gleichheit
        ctrl = ProveNetController(
            pruned, num_layers=num_layers, ticks_per_step=ticks_per_step,
            stateful=False, blind_vel=blind_vel,
        )
        sampled_sensors: list[np.ndarray] = []
        for ep_i in range(min(8, eval_batch.batch_size)):
            tel = rollout_detailed_episode(ctrl, eval_batch, ep_i)
            sampled_sensors.append(tel["sensors"])
        s_mat = np.concatenate(sampled_sensors, axis=0)
        if s_mat.shape[0] > 320:
            step = max(1, s_mat.shape[0] // 320)
            s_mat = s_mat[::step]
        m_s = s_mat.shape[0]
        btopo = BatchedTopology(CONTROL_TOPO, m_s)
        st = LayerStack(
            topology=btopo, num_layers=num_layers, autonomous_top=True,
            num_mods=int(pruned.shape[-2]), mod_len=int(pruned.shape[-1]), init_mode="zero",
        )
        motor_idx = np.arange(m_s, dtype=np.intp) * 8 + MOTOR_CELL
        i_flat = s_mat.ravel()

        def _motor_sig(g_arr: np.ndarray) -> np.ndarray:
            if g_arr.ndim == 2:
                mem = np.ascontiguousarray(
                    np.broadcast_to(g_arr[None, :, :], (m_s, 8, g_arr.shape[0], g_arr.shape[1]))
                ).reshape(m_s * 8, g_arr.shape[0], g_arr.shape[1])
            else:
                mem = np.ascontiguousarray(
                    np.broadcast_to(g_arr[None, :, :, :], (m_s, 8, g_arr.shape[1], g_arr.shape[2]))
                ).reshape(m_s * 8, g_arr.shape[1], g_arr.shape[2])
            assert st.pc is not None and st.mod is not None
            st.memory = mem
            st.o.fill(0)
            st.cond.fill(False)
            st.pc.fill(0)
            st.mod.fill(0)
            for _ in range(ticks_per_step):
                st.step(i_down_bottom=i_flat)
            return st.o[0, motor_idx].copy()

        base_sig = _motor_sig(pruned)
        for idx in np.ndindex(pruned.shape):
            old_w = int(pruned[idx])
            if old_w == 0:
                continue
            pruned[idx] = np.uint16(0)
            if not np.array_equal(_motor_sig(pruned), base_sig):
                pruned[idx] = np.uint16(old_w)
        return pruned, int(np.count_nonzero(pruned))

    # Stateful-Modus: pruefe identische Trajektorie (Kraftvektoren) ueber erste 8 Episoden
    sub = CartPoleBatch(
        init_state=eval_batch.init_state[: min(8, eval_batch.batch_size)],
        x_ref=eval_batch.x_ref[: min(8, eval_batch.batch_size)],
        wind=eval_batch.wind[: min(8, eval_batch.batch_size)],
        gravity=eval_batch.gravity,
        mass_cart=eval_batch.mass_cart,
        mass_pole=eval_batch.mass_pole,
        half_length=eval_batch.half_length,
        max_steps=eval_batch.max_steps,
    )
    ev = BatchedControlEvaluator(
        pop_size=1, batch_size=sub.batch_size, num_layers=num_layers,
        num_mods=int(pruned.shape[-2]), mod_len=int(pruned.shape[-1]),
        ticks_per_step=ticks_per_step, stateful=True, blind_vel=blind_vel,
    )

    def _forces_sig(g_arr: np.ndarray) -> np.ndarray:
        ctrl = ProveNetController(
            g_arr, num_layers=num_layers, ticks_per_step=ticks_per_step,
            stateful=True, blind_vel=blind_vel,
        )
        return np.concatenate(
            [rollout_detailed_episode(ctrl, sub, ei)["force"] for ei in range(sub.batch_size)]
        )

    base_forces = _forces_sig(pruned)
    _ = ev
    for idx in np.ndindex(pruned.shape):
        old_w = int(pruned[idx])
        if old_w == 0:
            continue
        pruned[idx] = np.uint16(0)
        if not np.allclose(_forces_sig(pruned), base_forces, atol=1e-6):
            pruned[idx] = np.uint16(old_w)
    return pruned, int(np.count_nonzero(pruned))


def evaluate_controller(
    controller: ControlControllerProtocol, batch: CartPoleBatch
) -> dict[str, float]:
    """Misst mittlere Punktzahl, Ueberlebensrate, Full-Survival-Quote und Tracking-MAE."""
    b = batch.batch_size
    scores = np.empty(b, dtype=np.float64)
    surv_fracs = np.empty(b, dtype=np.float64)
    maes = np.empty(b, dtype=np.float64)
    peak_angles = np.empty(b, dtype=np.float64)

    for i in range(b):
        tel = rollout_detailed_episode(controller, batch, ep_idx=i)
        scores[i] = float(tel["score"])
        surv_fracs[i] = float(tel["survival_steps"]) / float(batch.max_steps)
        maes[i] = float(tel["track_mae"])
        peak_angles[i] = float(np.max(np.abs(tel["theta"])))

    return {
        "score": round(float(np.mean(scores)), 4),
        "survival": round(float(np.mean(surv_fracs)), 4),
        "full_surv_rate": round(float(np.mean(surv_fracs >= 1.0 - 1e-9)), 4),
        "track_mae": round(float(np.mean(maes)), 4),
        "peak_deg": round(float(np.degrees(np.mean(peak_angles))), 2),
    }


def rollout_detailed_episode(
    controller: ControlControllerProtocol,
    batch: CartPoleBatch,
    ep_idx: int = 0,
) -> dict[str, np.ndarray | float | int]:
    """Protokolliert jeden Physik- und Zell-Zustand einer CartPole-Episode."""
    controller.reset()
    t_max = batch.max_steps
    xs = np.empty(t_max, dtype=np.float64)
    xds = np.empty(t_max, dtype=np.float64)
    thetas = np.empty(t_max, dtype=np.float64)
    thds = np.empty(t_max, dtype=np.float64)
    forces = np.empty(t_max, dtype=np.float64)
    xrefs = batch.x_ref[ep_idx]
    winds = batch.wind[ep_idx]
    cell_o_hist = np.zeros((t_max, 8), dtype=np.uint16)
    sensors_hist = np.zeros((t_max, 8), dtype=np.uint16)

    state = batch.init_state[ep_idx : ep_idx + 1].copy()
    reward_sum = 0.0
    surv_steps = 0
    err_sum = 0.0
    alive = True

    for t in range(t_max):
        xs[t] = state[0, 0]
        xds[t] = state[0, 1]
        thetas[t] = state[0, 2]
        thds[t] = state[0, 3]
        sensors_hist[t] = encode_control_sensors(
            state[:, 0] - xrefs[t], state[:, 1], state[:, 2], state[:, 3],
            blind_vel=getattr(controller, "blind_vel", False),
        )[0]

        if not alive:
            forces[t] = 0.0
            continue

        f = float(
            controller.act(
                float(state[0, 0]),
                float(state[0, 1]),
                float(state[0, 2]),
                float(state[0, 3]),
                float(xrefs[t]),
            )
        )
        forces[t] = f
        if isinstance(controller, ProveNetController):
            cell_o_hist[t] = controller.last_l0_o

        nxt = step_cartpole_physics(
            state,
            np.array([f], dtype=np.float64),
            np.array([winds[t]], dtype=np.float64),
            gravity=batch.gravity,
            mass_cart=batch.mass_cart,
            mass_pole=batch.mass_pole,
            half_length=batch.half_length,
        )
        failed = bool(abs(nxt[0, 0]) > X_LIMIT or abs(nxt[0, 2]) > THETA_LIMIT)
        if not failed:
            r_t = float(
                compute_step_reward(
                    nxt, np.array([xrefs[t]]), np.array([f]), np.array([True])
                )[0]
            )
            reward_sum += r_t
            surv_steps += 1
            err_sum += float(abs(nxt[0, 0] - xrefs[t]))
        else:
            alive = False
        state = nxt

    return {
        "x": xs,
        "x_dot": xds,
        "theta": thetas,
        "theta_dot": thds,
        "force": forces,
        "x_ref": xrefs.copy(),
        "wind": winds.copy(),
        "cell_o": cell_o_hist,
        "sensors": sensors_hist,
        "score": reward_sum / float(t_max),
        "survival_steps": surv_steps,
        "track_mae": err_sum / max(1, surv_steps),
    }


def format_control_rom(genome: np.ndarray) -> str:
    """Formatiert homogenes (2, 8) oder heterogenes (8, 2, 8) Regel-ROM lesbar."""
    g = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
    lines: list[str] = []
    if g.ndim == 2:
        for m in range(g.shape[0]):
            parts = [
                f"pc{p}={disassemble_instruction(int(g[m, p]))}"
                for p in range(g.shape[1])
                if g[m, p] != 0
            ]
            lines.append(f"mod{m}: " + (", ".join(parts) if parts else "(all NOP)"))
    else:
        for c in range(g.shape[0]):
            c_parts: list[str] = []
            for m in range(g.shape[1]):
                parts = [
                    f"m{m}.pc{p}={disassemble_instruction(int(g[c, m, p]))}"
                    for p in range(g.shape[2])
                    if g[c, m, p] != 0
                ]
                c_parts.extend(parts)
            if c_parts:
                lines.append(f"cell{c}: " + ", ".join(c_parts))
    return "\n".join(lines)
