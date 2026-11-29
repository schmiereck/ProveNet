"""Tests für die agentenzentrierte 2D-Mini-Welt, Rollout-Vektorisierung und Baselines."""

import numpy as np

from src.ladder_tasks import DEFAULT_BASE_TOPO
from src.mini_world import (
    WORLD_TASKS,
    WorldBatch,
    WorldEvaluator,
    evaluate_scripted_baseline,
    render_episode_ascii,
    sample_world_batch,
)


def test_world_batches_and_sensors() -> None:
    rng = np.random.default_rng(111)
    for task_name in WORLD_TASKS:
        batch = sample_world_batch(task_name, 20, rng)
        assert batch.batch_size == 20
        assert batch.walls.shape == (20, batch.height, batch.width)
        assert batch.start_pos.shape == (20, 2)
        assert np.all(batch.walls[:, 0, :])
        assert np.all(batch.walls[:, -1, :])
        assert np.all(batch.walls[:, :, 0])
        assert np.all(batch.walls[:, :, -1])

        for i in range(20):
            sr, sc = int(batch.start_pos[i, 0]), int(batch.start_pos[i, 1])
            assert not batch.walls[i, sr, sc]
            for k in range(batch.goals.shape[1]):
                gr, gc = int(batch.goals[i, k, 0]), int(batch.goals[i, k, 1])
                assert not batch.walls[i, gr, gc]

        if task_name == "obstacles":
            left_open = np.sum(~batch.walls[:, 5, 1:3], axis=1) == 2
            right_open = np.sum(~batch.walls[:, 5, 8:10], axis=1) == 2
            assert int(np.sum(left_open)) == 10
            assert int(np.sum(right_open)) == 10
        elif task_name == "tmaze_mem":
            assert int(np.sum(batch.cue_values == 1)) == 10
            assert int(np.sum(batch.cue_values == 255)) == 10
            assert set(batch.start_pos[:, 0].tolist()) == {5, 6, 7}
            assert np.all(batch.start_heading == 0)


def test_world_evaluator_matches_single_agent_rollout() -> None:
    rng = np.random.default_rng(222)
    pop_size = 3
    batch_size = 4

    for num_layers in (1, 2):
        ev_full = WorldEvaluator(
            DEFAULT_BASE_TOPO,
            pop_size=pop_size,
            batch_size=batch_size,
            num_layers=num_layers,
            num_mods=2,
            mod_len=8,
        )
        ev_single = WorldEvaluator(
            DEFAULT_BASE_TOPO,
            pop_size=1,
            batch_size=1,
            num_layers=num_layers,
            num_mods=2,
            mod_len=8,
        )

        for is_het in (False, True):
            shape = (
                (pop_size, DEFAULT_BASE_TOPO.num_cells, 2, 8)
                if is_het
                else (pop_size, 2, 8)
            )
            genomes = rng.integers(0, 4096, size=shape, dtype=np.uint16)

            for task_name in WORLD_TASKS:
                batch = sample_world_batch(task_name, batch_size, rng)
                scores_full, info_full = ev_full.evaluate(
                    genomes, batch, ticks_per_step=2
                )
                assert scores_full.shape == (pop_size, batch_size)

                for p_idx in range(pop_size):
                    for b_idx in range(batch_size):
                        sub_batch = WorldBatch(
                            task_name=batch.task_name,
                            height=batch.height,
                            width=batch.width,
                            max_steps=batch.max_steps,
                            walls=batch.walls[b_idx : b_idx + 1],
                            start_pos=batch.start_pos[b_idx : b_idx + 1],
                            start_heading=batch.start_heading[b_idx : b_idx + 1],
                            goals=batch.goals[b_idx : b_idx + 1],
                            wrong_goals=batch.wrong_goals[b_idx : b_idx + 1],
                            cue_values=batch.cue_values[b_idx : b_idx + 1],
                        )
                        s1, i1 = ev_single.evaluate(
                            genomes[p_idx : p_idx + 1], sub_batch, ticks_per_step=2
                        )
                        assert np.isclose(scores_full[p_idx, b_idx], s1[0, 0])
                        assert bool(info_full["success"][p_idx, b_idx]) == bool(
                            i1["success"][0, 0]
                        )

    # Rauchtest ASCII-Rendering
    b_tm = sample_world_batch("tmaze_mem", 2, rng)
    g_het = rng.integers(0, 4096, size=(16, 2, 8), dtype=np.uint16)
    txt = render_episode_ascii(g_het, b_tm, ep_idx=0, num_layers=1, ticks_per_step=2)
    assert "tmaze_mem" in txt and "#" in txt


def test_scripted_baselines_sanity() -> None:
    rng = np.random.default_rng(333)
    b_forage = sample_world_batch("forage", 100, rng)
    b_obs = sample_world_batch("obstacles", 100, rng)
    b_tmaze = sample_world_batch("tmaze_mem", 100, rng)

    gs_forage = evaluate_scripted_baseline("greedy_scent", b_forage, rng)
    gs_obs = evaluate_scripted_baseline("greedy_scent", b_obs, rng)
    gs_tmaze = evaluate_scripted_baseline("greedy_scent", b_tmaze, rng)

    assert gs_forage["success"] >= 0.85
    assert gs_obs["success"] < 0.25
    assert gs_tmaze["success"] == 0.50
