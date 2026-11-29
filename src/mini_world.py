"""Experiment 9: Agentenzentrierte 2D-Mini-Welt (forage, obstacles, tmaze_mem)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.ladder_tasks import DEFAULT_BASE_TOPO
from src.stack import LayerStack
from src.topology import BatchedTopology, Topology

WORLD_TASKS: tuple[str, ...] = ("forage", "obstacles", "tmaze_mem")

# 0=Nord (-1,0), 1=Ost (0,+1), 2=Süd (+1,0), 3=West (0,-1)
HEADING_DR = np.array([-1, 0, 1, 0], dtype=np.int32)
HEADING_DC = np.array([0, 1, 0, -1], dtype=np.int32)


@dataclass(frozen=True)
class WorldBatch:
    """Batch identischer Episoden-Topologien und Ziele für vektorisierte Rollouts."""

    task_name: str
    height: int
    width: int
    max_steps: int
    walls: np.ndarray        # (B, H, W) bool
    start_pos: np.ndarray    # (B, 2) int32
    start_heading: np.ndarray  # (B,) int32
    goals: np.ndarray        # (B, K, 2) int32
    wrong_goals: np.ndarray  # (B, 2) int32
    cue_values: np.ndarray   # (B,) uint16

    @property
    def batch_size(self) -> int:
        return int(self.walls.shape[0])


def sample_world_batch(
    task_name: str, batch_size: int, rng: np.random.Generator
) -> WorldBatch:
    """Erzeugt einen Episoden-Batch für forage, obstacles oder tmaze_mem."""
    if task_name not in WORLD_TASKS:
        raise ValueError(f"Unknown world task: {task_name!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    b = int(batch_size)
    if task_name == "forage":
        h, w, max_steps, k_goals = 11, 11, 28, 8
        walls = np.zeros((b, h, w), dtype=np.bool_)
        walls[:, 0, :] = True
        walls[:, h - 1, :] = True
        walls[:, :, 0] = True
        walls[:, :, w - 1] = True

        start_pos = np.full((b, 2), 5, dtype=np.int32)
        start_heading = rng.integers(0, 4, size=b, dtype=np.int32)
        goals = np.empty((b, k_goals, 2), dtype=np.int32)

        for i in range(b):
            prev_r, prev_c = 5, 5
            for k in range(k_goals):
                while True:
                    gr = int(rng.integers(1, h - 1))
                    gc = int(rng.integers(1, w - 1))
                    if abs(gr - prev_r) + abs(gc - prev_c) >= 4:
                        goals[i, k, 0] = gr
                        goals[i, k, 1] = gc
                        prev_r, prev_c = gr, gc
                        break

        wrong_goals = np.full((b, 2), -1, dtype=np.int32)
        cue_values = np.zeros(b, dtype=np.uint16)
        return WorldBatch(
            task_name=task_name,
            height=h,
            width=w,
            max_steps=max_steps,
            walls=walls,
            start_pos=start_pos,
            start_heading=start_heading,
            goals=goals,
            wrong_goals=wrong_goals,
            cue_values=cue_values,
        )

    if task_name == "obstacles":
        h, w, max_steps = 11, 11, 32
        walls = np.zeros((b, h, w), dtype=np.bool_)
        walls[:, 0, :] = True
        walls[:, h - 1, :] = True
        walls[:, :, 0] = True
        walls[:, :, w - 1] = True

        half = b // 2
        start_pos = np.empty((b, 2), dtype=np.int32)
        goals = np.empty((b, 1, 2), dtype=np.int32)
        start_heading = rng.integers(0, 4, size=b, dtype=np.int32)

        for i in range(b):
            start_pos[i, 0] = 8
            start_pos[i, 1] = int(rng.integers(4, 7))
            goals[i, 0, 0] = 2
            goals[i, 0, 1] = int(rng.integers(4, 7))
            if i < half:
                walls[i, 5, 3:10] = True  # linke Lücke c=1,2 offen
            else:
                walls[i, 5, 1:8] = True   # rechte Lücke c=8,9 offen

        perm = rng.permutation(b)
        return WorldBatch(
            task_name=task_name,
            height=h,
            width=w,
            max_steps=max_steps,
            walls=walls[perm],
            start_pos=start_pos[perm],
            start_heading=start_heading[perm],
            goals=goals[perm],
            wrong_goals=np.full((b, 2), -1, dtype=np.int32),
            cue_values=np.zeros(b, dtype=np.uint16),
        )

    # tmaze_mem (9 x 9, max_steps = 18)
    h, w, max_steps = 9, 9, 18
    walls = np.ones((b, h, w), dtype=np.bool_)
    half = b // 2
    start_pos = np.empty((b, 2), dtype=np.int32)
    start_heading = np.zeros(b, dtype=np.int32)  # immer Nord
    goals = np.empty((b, 1, 2), dtype=np.int32)
    wrong_goals = np.empty((b, 2), dtype=np.int32)
    cue_values = np.empty(b, dtype=np.uint16)

    for i in range(b):
        sr = 5 + (i % 3)
        start_pos[i, 0] = sr
        start_pos[i, 1] = 4
        walls[i, 1 : sr + 1, 4] = False
        walls[i, 1, 1:8] = False
        if i < half:
            goals[i, 0] = (1, 1)
            wrong_goals[i] = (1, 7)
            cue_values[i] = np.uint16(1)
        else:
            goals[i, 0] = (1, 7)
            wrong_goals[i] = (1, 1)
            cue_values[i] = np.uint16(255)

    perm = rng.permutation(b)
    return WorldBatch(
        task_name=task_name,
        height=h,
        width=w,
        max_steps=max_steps,
        walls=walls[perm],
        start_pos=start_pos[perm],
        start_heading=start_heading[perm],
        goals=goals[perm],
        wrong_goals=wrong_goals[perm],
        cue_values=cue_values[perm],
    )


def _compute_sensors(
    batch: WorldBatch,
    r: np.ndarray,
    c: np.ndarray,
    heading: np.ndarray,
    goal_r: np.ndarray,
    goal_c: np.ndarray,
    step_t: int,
    ep_idx: np.ndarray,
) -> np.ndarray:
    """Berechnet die 7 egozentrischen Sensoren (N, 7) als uint16 in [0..255]."""
    n = r.shape[0]
    sensors = np.zeros((n, 7), dtype=np.uint16)
    use_scent = batch.task_name != "tmaze_mem"

    left_h = (heading - 1) & 3
    right_h = (heading + 1) & 3

    for slot, h_vec in enumerate((heading, left_h, right_h)):
        nr = r + HEADING_DR[h_vec]
        nc = c + HEADING_DC[h_vec]
        is_wall = batch.walls[ep_idx, nr, nc]
        sensors[:, 3 + slot] = np.where(is_wall, np.uint16(255), np.uint16(0))
        if use_scent:
            dist = np.abs(nr - goal_r) + np.abs(nc - goal_c)
            scent = np.maximum(0, 220 - 20 * dist).astype(np.uint16)
            sensors[:, slot] = scent

    if batch.task_name == "tmaze_mem" and step_t in (0, 1):
        sensors[:, 6] = batch.cue_values[ep_idx]

    return sensors


def _step_physics(
    batch: WorldBatch,
    actions: np.ndarray,
    r: np.ndarray,
    c: np.ndarray,
    heading: np.ndarray,
    done: np.ndarray,
    stage: np.ndarray,
    foods: np.ndarray,
    min_dist: np.ndarray,
    min_row: np.ndarray,
    hit_right: np.ndarray,
    hit_wrong: np.ndarray,
    steps_left: np.ndarray,
    step_t: int,
    ep_idx: np.ndarray,
) -> None:
    """Aktualisiert Agenten-Zustände vektorisiert in-place für einen Weltschritt."""
    active = ~done
    if not np.any(active):
        return

    turn_l = active & (actions == 1)
    turn_r = active & (actions == 2)
    fwd = active & (actions == 0)

    heading[turn_l] = (heading[turn_l] - 1) & 3
    heading[turn_r] = (heading[turn_r] + 1) & 3

    if np.any(fwd):
        cand_r = r + HEADING_DR[heading]
        cand_c = c + HEADING_DC[heading]
        blocked = batch.walls[ep_idx, cand_r, cand_c]
        move_mask = fwd & (~blocked)
        r[move_mask] = cand_r[move_mask]
        c[move_mask] = cand_c[move_mask]

    active_goals = batch.goals[ep_idx, stage]
    gr = active_goals[:, 0]
    gc = active_goals[:, 1]
    dist = np.abs(r - gr) + np.abs(c - gc)
    min_dist[active] = np.minimum(min_dist[active], dist[active])
    min_row[active] = np.minimum(min_row[active], r[active])

    rem = batch.max_steps - (step_t + 1)
    if batch.task_name == "forage":
        got = active & (dist == 0)
        if np.any(got):
            foods[got] += 1
            k_max = batch.goals.shape[1]
            all_done = got & (foods >= k_max)
            done[all_done] = True
            steps_left[all_done] = rem
            adv = got & (foods < k_max)
            stage[adv] = np.minimum(stage[adv] + 1, k_max - 1)
    elif batch.task_name == "obstacles":
        got = active & (dist == 0)
        if np.any(got):
            hit_right[got] = True
            done[got] = True
            steps_left[got] = rem
    else:
        got_right = active & (r == gr) & (c == gc)
        got_wrong = (
            active
            & (~got_right)
            & (r == batch.wrong_goals[ep_idx, 0])
            & (c == batch.wrong_goals[ep_idx, 1])
        )
        if np.any(got_right):
            hit_right[got_right] = True
            done[got_right] = True
            steps_left[got_right] = rem
        if np.any(got_wrong):
            hit_wrong[got_wrong] = True
            done[got_wrong] = True
            steps_left[got_wrong] = rem


def _finalize_scores(
    batch: WorldBatch,
    r: np.ndarray,
    c: np.ndarray,
    stage: np.ndarray,
    foods: np.ndarray,
    min_dist: np.ndarray,
    min_row: np.ndarray,
    hit_right: np.ndarray,
    hit_wrong: np.ndarray,
    steps_left: np.ndarray,
    init_dist: np.ndarray,
    ep_idx: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    denom = np.maximum(init_dist.astype(np.float64), 1.0)
    if batch.task_name == "forage":
        active_goals = batch.goals[ep_idx, stage]
        last_dist = np.abs(r - active_goals[:, 0]) + np.abs(c - active_goals[:, 1])
        all_done = foods >= batch.goals.shape[1]
        last_dist = np.where(all_done, 0, last_dist)
        scores = foods.astype(np.float64) + 0.4 * np.clip(
            1.0 - last_dist.astype(np.float64) / denom, 0.0, 1.0
        )
        return scores, {"success": foods >= 1, "foods": foods.astype(np.float64)}

    if batch.task_name == "obstacles":
        scores = np.where(
            hit_right,
            1.0 + 0.3 * (steps_left.astype(np.float64) / float(batch.max_steps)),
            0.45 * np.clip(1.0 - min_dist.astype(np.float64) / denom, 0.0, 1.0),
        )
        return scores, {"success": hit_right}

    # tmaze_mem
    start_r = batch.start_pos[ep_idx, 0].astype(np.float64)
    north_prog = np.clip(
        (start_r - min_row.astype(np.float64)) / np.maximum(start_r - 1.0, 1.0),
        0.0,
        1.0,
    )
    scores = np.where(
        hit_right,
        1.0 + 0.2 * (steps_left.astype(np.float64) / float(batch.max_steps)),
        np.where(hit_wrong, 0.25, 0.20 * north_prog),
    )
    return scores, {"success": hit_right}


def evaluate_scripted_baseline(
    policy: str, batch: WorldBatch, rng: np.random.Generator
) -> dict[str, float]:
    """Wertet geskriptete Baselines ('random', 'greedy_scent') auf einem WorldBatch aus."""
    if policy not in ("random", "greedy_scent"):
        raise ValueError(f"Unknown baseline policy: {policy!r}")

    b = batch.batch_size
    ep_idx = np.arange(b, dtype=np.intp)
    r = batch.start_pos[:, 0].copy()
    c = batch.start_pos[:, 1].copy()
    heading = batch.start_heading.copy()
    done = np.zeros(b, dtype=np.bool_)
    stage = np.zeros(b, dtype=np.intp)
    foods = np.zeros(b, dtype=np.int32)

    init_dist = np.abs(r - batch.goals[:, 0, 0]) + np.abs(c - batch.goals[:, 0, 1])
    min_dist = init_dist.copy()
    min_row = r.copy()
    hit_right = np.zeros(b, dtype=np.bool_)
    hit_wrong = np.zeros(b, dtype=np.bool_)
    steps_left = np.zeros(b, dtype=np.int32)

    for step_t in range(batch.max_steps):
        if np.all(done):
            break
        if policy == "random":
            actions = rng.integers(0, 4, size=b, dtype=np.int32)
        else:
            active_goals = batch.goals[ep_idx, stage]
            sens = _compute_sensors(
                batch, r, c, heading, active_goals[:, 0], active_goals[:, 1], step_t, ep_idx
            )
            sf, sl, sr = sens[:, 0], sens[:, 1], sens[:, 2]
            wf, wl = sens[:, 3], sens[:, 4]
            has_scent = np.maximum(sf, np.maximum(sl, sr)) > 0

            actions = np.full(b, 2, dtype=np.int32)  # default TURN_RIGHT
            # Ohne Duft (tmaze_mem): geradeaus bis Wand, sonst links
            no_scent_fwd = (~has_scent) & (wf == 0)
            no_scent_left = (~has_scent) & (wf != 0)
            actions[no_scent_fwd] = 0
            actions[no_scent_left] = 1

            # Mit Duft: gierig lokal maximieren
            s_fwd = has_scent & (wf == 0) & (sf >= sl) & (sf >= sr)
            s_left = has_scent & (~s_fwd) & (sl >= sr) & (wl == 0)
            actions[s_fwd] = 0
            actions[s_left] = 1

        _step_physics(
            batch,
            actions,
            r,
            c,
            heading,
            done,
            stage,
            foods,
            min_dist,
            min_row,
            hit_right,
            hit_wrong,
            steps_left,
            step_t,
            ep_idx,
        )

    scores, info = _finalize_scores(
        batch, r, c, stage, foods, min_dist, min_row, hit_right, hit_wrong, steps_left, init_dist, ep_idx
    )
    out = {
        "score": float(np.mean(scores)),
        "success": float(np.mean(info["success"])),
    }
    if "foods" in info:
        out["foods"] = float(np.mean(info["foods"]))
    return out


class WorldEvaluator:
    """Vektorisierter Rollout-Evaluator für Population × Episoden-Batch."""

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
        genomes: np.ndarray,
        batch: WorldBatch,
        ticks_per_step: int = 3,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Rollt die gesamte Population über alle Episoden mit persistentem Gehirnzustand aus."""
        p, b, c = self.pop_size, self.batch_size, self.base_cells
        if batch.batch_size != b:
            raise ValueError(f"Expected batch_size={b}, got {batch.batch_size}")

        self._load_and_reset(genomes)

        n_total = p * b
        ep_idx = np.tile(np.arange(b, dtype=np.intp), p)
        r = batch.start_pos[ep_idx, 0].copy()
        c_pos = batch.start_pos[ep_idx, 1].copy()
        heading = batch.start_heading[ep_idx].copy()
        done = np.zeros(n_total, dtype=np.bool_)
        stage = np.zeros(n_total, dtype=np.intp)
        foods = np.zeros(n_total, dtype=np.int32)

        init_dist = np.abs(r - batch.goals[ep_idx, 0, 0]) + np.abs(
            c_pos - batch.goals[ep_idx, 0, 1]
        )
        min_dist = init_dist.copy()
        min_row = r.copy()
        hit_right = np.zeros(n_total, dtype=np.bool_)
        hit_wrong = np.zeros(n_total, dtype=np.bool_)
        steps_left = np.zeros(n_total, dtype=np.int32)

        i_buf = np.zeros((n_total, c), dtype=np.uint16)

        for step_t in range(batch.max_steps):
            if np.all(done):
                break
            active_goals = batch.goals[ep_idx, stage]
            i_buf[:, :7] = _compute_sensors(
                batch,
                r,
                c_pos,
                heading,
                active_goals[:, 0],
                active_goals[:, 1],
                step_t,
                ep_idx,
            )
            i_flat = i_buf.ravel()
            for _ in range(ticks_per_step):
                self.stack.step(i_down_bottom=i_flat)

            actions = (self.stack.o[0, self._out_idx] & np.uint16(3)).astype(np.int32)
            _step_physics(
                batch,
                actions,
                r,
                c_pos,
                heading,
                done,
                stage,
                foods,
                min_dist,
                min_row,
                hit_right,
                hit_wrong,
                steps_left,
                step_t,
                ep_idx,
            )

        scores_flat, info_flat = _finalize_scores(
            batch,
            r,
            c_pos,
            stage,
            foods,
            min_dist,
            min_row,
            hit_right,
            hit_wrong,
            steps_left,
            init_dist,
            ep_idx,
        )
        scores = scores_flat.reshape(p, b)
        info = {k: v.reshape(p, b) for k, v in info_flat.items()}
        return scores, info


def render_episode_ascii(
    genome: np.ndarray,
    batch: WorldBatch,
    ep_idx: int = 0,
    base_topo: Topology = DEFAULT_BASE_TOPO,
    num_layers: int = 1,
    ticks_per_step: int = 3,
) -> str:
    """Führt genau Episode `ep_idx` aus und rendert die Trajektorie als ASCII-Karte."""
    sub_batch = WorldBatch(
        task_name=batch.task_name,
        height=batch.height,
        width=batch.width,
        max_steps=batch.max_steps,
        walls=batch.walls[ep_idx : ep_idx + 1],
        start_pos=batch.start_pos[ep_idx : ep_idx + 1],
        start_heading=batch.start_heading[ep_idx : ep_idx + 1],
        goals=batch.goals[ep_idx : ep_idx + 1],
        wrong_goals=batch.wrong_goals[ep_idx : ep_idx + 1],
        cue_values=batch.cue_values[ep_idx : ep_idx + 1],
    )
    ev = WorldEvaluator(
        base_topo=base_topo,
        pop_size=1,
        batch_size=1,
        num_layers=num_layers,
        num_mods=genome.shape[-2],
        mod_len=genome.shape[-1],
    )
    ev._load_and_reset(genome[None, ...])

    r = sub_batch.start_pos[:, 0].copy()
    c_pos = sub_batch.start_pos[:, 1].copy()
    heading = sub_batch.start_heading.copy()
    done = np.zeros(1, dtype=np.bool_)
    stage = np.zeros(1, dtype=np.intp)
    foods = np.zeros(1, dtype=np.int32)
    init_dist = np.abs(r - sub_batch.goals[0, 0, 0]) + np.abs(c_pos - sub_batch.goals[0, 0, 1])
    min_dist = init_dist.copy()
    min_row = r.copy()
    hit_right = np.zeros(1, dtype=np.bool_)
    hit_wrong = np.zeros(1, dtype=np.bool_)
    steps_left = np.zeros(1, dtype=np.int32)
    idx0 = np.zeros(1, dtype=np.intp)

    trail: list[tuple[int, int]] = [(int(r[0]), int(c_pos[0]))]
    i_buf = np.zeros((1, base_topo.num_cells), dtype=np.uint16)

    for step_t in range(sub_batch.max_steps):
        if done[0]:
            break
        ag = sub_batch.goals[idx0, stage]
        i_buf[:, :7] = _compute_sensors(
            sub_batch, r, c_pos, heading, ag[:, 0], ag[:, 1], step_t, idx0
        )
        i_flat = i_buf.ravel()
        for _ in range(ticks_per_step):
            ev.stack.step(i_down_bottom=i_flat)
        act = (ev.stack.o[0, ev._out_idx] & np.uint16(3)).astype(np.int32)
        _step_physics(
            sub_batch,
            act,
            r,
            c_pos,
            heading,
            done,
            stage,
            foods,
            min_dist,
            min_row,
            hit_right,
            hit_wrong,
            steps_left,
            step_t,
            idx0,
        )
        trail.append((int(r[0]), int(c_pos[0])))

    scores, info = _finalize_scores(
        sub_batch, r, c_pos, stage, foods, min_dist, min_row, hit_right, hit_wrong, steps_left, init_dist, idx0
    )

    grid = np.full((sub_batch.height, sub_batch.width), ".", dtype="<U1")
    grid[sub_batch.walls[0]] = "#"
    for tr, tc in trail:
        if grid[tr, tc] == ".":
            grid[tr, tc] = "*"

    sr, sc = int(sub_batch.start_pos[0, 0]), int(sub_batch.start_pos[0, 1])
    grid[sr, sc] = "S"

    if sub_batch.task_name == "forage":
        for k in range(int(min(int(foods[0]) + 1, sub_batch.goals.shape[1]))):
            gr, gc = int(sub_batch.goals[0, k, 0]), int(sub_batch.goals[0, k, 1])
            grid[gr, gc] = "g" if k < int(foods[0]) else "G"
    else:
        gr, gc = int(sub_batch.goals[0, 0, 0]), int(sub_batch.goals[0, 0, 1])
        grid[gr, gc] = "G"
        wr, wc = int(sub_batch.wrong_goals[0, 0]), int(sub_batch.wrong_goals[0, 1])
        if wr >= 0 and wc >= 0:
            grid[wr, wc] = "X"

    grid[int(r[0]), int(c_pos[0])] = "@"
    cue_note = f", cue={int(sub_batch.cue_values[0])}" if sub_batch.task_name == "tmaze_mem" else ""
    extra_note = f", foods={int(foods[0])}" if sub_batch.task_name == "forage" else ""
    header = (
        f"Episode {ep_idx} [{sub_batch.task_name}{cue_note}] "
        f"score={float(scores[0]):.3f}, success={bool(info['success'][0])}{extra_note}, steps={len(trail) - 1}"
    )
    rows_str = "\n".join("  " + "".join(grid[rr]) for rr in range(sub_batch.height))
    return header + "\n" + rows_str
