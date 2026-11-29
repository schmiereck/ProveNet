"""Experiment 11: Vektorisierte Co-Evolution-Arena mit Hall-of-Fame und Elo-Kalibrierung."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from src.board_games import (
    ReferenceBot,
    apply_move,
    compute_elo_ratings,
    encode_canonical_grid,
    get_game_spec,
    legal_moves,
    playable_cell_indices,
    select_genome_move,
)
from src.ladder_tasks import crossover_genomes, mutate_genome
from src.stack import LayerStack
from src.topology import BatchedTopology


class BatchedArenaEvaluator:
    """Führt ganze Bündel von Brettspielen gleichzeitig vektorisiert über LayerStack aus."""

    def __init__(
        self,
        game_name: str,
        num_layers: int = 1,
        num_mods: int = 2,
        mod_len: int = 8,
        o_init_mode: str = "seeded",
        signed_score: bool = False,
    ) -> None:
        if o_init_mode not in ("seeded", "zero"):
            raise ValueError(f"o_init_mode must be 'seeded' or 'zero', got {o_init_mode!r}")
        self.game_name = game_name
        self.spec = get_game_spec(game_name)
        self.num_layers = int(num_layers)
        self.num_mods = int(num_mods)
        self.mod_len = int(mod_len)
        self.o_init_mode = o_init_mode
        self.signed_score = bool(signed_score)
        self.n_cells = self.spec.topo.num_cells
        self.playable_idx = np.asarray(playable_cell_indices(game_name), dtype=np.intp)

        if o_init_mode == "zero":
            self._o_base = np.zeros((self.num_layers, self.n_cells), dtype=np.uint16)
        else:
            self._o_base = np.random.default_rng(777).integers(
                1, 65536, size=(self.num_layers, self.n_cells), dtype=np.uint16
            )
        self._stack_cache: dict[int, tuple[LayerStack, np.ndarray]] = {}

    def _get_runner(self, batch_games: int) -> tuple[LayerStack, np.ndarray]:
        cached = self._stack_cache.get(batch_games)
        if cached is not None:
            return cached
        if len(self._stack_cache) >= 24:
            self._stack_cache.pop(next(iter(self._stack_cache)))
        btopo = BatchedTopology(self.spec.topo, batch_games)
        stack = LayerStack(
            topology=btopo,
            num_layers=self.num_layers,
            autonomous_top=True,
            num_mods=self.num_mods,
            mod_len=self.mod_len,
            init_mode="zero",
            rng=np.random.default_rng(0),
        )
        o_init = np.tile(self._o_base, (1, batch_games))
        self._stack_cache[batch_games] = (stack, o_init)
        return stack, o_init

    def _board_scores(self, o_mat: np.ndarray) -> np.ndarray:
        sub = o_mat[:, self.playable_idx]
        if self.signed_score:
            return sub.astype(np.int16).astype(np.int64).sum(axis=1)
        return sub.astype(np.int64).sum(axis=1)

    def _run_grids(
        self, genomes: Sequence[np.ndarray], grids_flat: np.ndarray, ticks: int
    ) -> np.ndarray:
        """Wertet `m` (Genom, Brett)-Paare parallel aus und liefert L0.o (m, n_cells)."""
        m = len(genomes)
        c, mods, mlen = self.n_cells, self.num_mods, self.mod_len
        if m == 0:
            return np.zeros((0, c), dtype=np.uint16)

        m_pad = 1 if m == 1 else (1 << (m - 1).bit_length())
        g0 = genomes[0]
        if m_pad > m:
            genomes_use = list(genomes) + [g0] * (m_pad - m)
            pad_grids = np.zeros((m_pad - m, c), dtype=np.uint16)
            grids_use = np.concatenate([grids_flat, pad_grids], axis=0)
        else:
            genomes_use = genomes
            grids_use = grids_flat

        stack, o_init = self._get_runner(m_pad)

        if g0.ndim == 2:
            g_arr = np.stack(genomes_use, axis=0) & np.uint16(0x0FFF)
            mem = np.ascontiguousarray(
                np.broadcast_to(g_arr[:, None, :, :], (m_pad, c, mods, mlen))
            ).reshape(m_pad * c, mods, mlen)
        elif g0.ndim == 3:
            g_arr = np.stack(genomes_use, axis=0) & np.uint16(0x0FFF)
            mem = np.ascontiguousarray(g_arr).reshape(m_pad * c, mods, mlen)
        else:
            raise ValueError(f"Expected 2D or 3D genomes, got {g0.shape}")

        assert stack.pc is not None and stack.mod is not None
        stack.memory = mem
        stack.o = o_init.copy()
        stack.cond.fill(False)
        stack.pc.fill(0)
        stack.mod.fill(0)

        i_flat = grids_use.ravel()
        for _ in range(ticks):
            stack.step(i_down_bottom=i_flat)

        return stack.o[0][: m * c].reshape(m, c)

    def _pick_by_scores(
        self,
        moves: list[tuple[int, ...]],
        scores: np.ndarray,
        tie_mode: str,
        rng: np.random.Generator | None,
    ) -> tuple[int, ...]:
        max_score = int(np.max(scores))
        best_indices = np.flatnonzero(scores == max_score)
        if len(best_indices) == 1 or tie_mode == "first":
            return moves[int(best_indices[0])]
        if tie_mode == "back_first":
            return moves[int(best_indices[-1])]
        if tie_mode == "random":
            if rng is None:
                return moves[int(best_indices[0])]
            return moves[int(best_indices[int(rng.integers(0, len(best_indices)))])]
        raise ValueError(
            f"tie_mode must be 'first', 'back_first', or 'random', got {tie_mode!r}"
        )

    def _select_minimax_d2_batch(
        self,
        boards_sub: Sequence[np.ndarray],
        players_sub: Sequence[int],
        plies_sub: Sequence[int],
        genomes_sub: Sequence[np.ndarray],
        ticks_per_move: int,
        tie_mode: str,
        rng: np.random.Generator | None,
    ) -> list[tuple[int, ...] | None]:
        """2-Ply Minimax mit evolviertem Genom als vektorisierter Blatt-Evaluator."""
        results: list[tuple[int, ...] | None] = [None] * len(boards_sub)
        leaf_genomes: list[np.ndarray] = []
        leaf_grids: list[np.ndarray] = []
        # Pro Spiel mit >1 Zug: (pos_in_sub, mvs1, root_specs)
        # root_specs: Liste pro mv1 -> (const_score_or_None, list_of_(const_or_None, leaf_idx_or_-1))
        game_jobs: list[
            tuple[
                int,
                list[tuple[int, ...]],
                list[tuple[int | None, list[tuple[int | None, int]]]],
            ]
        ] = []

        win_score = 1_000_000_000
        for pos, (board, player, ply, gen) in enumerate(
            zip(boards_sub, players_sub, plies_sub, genomes_sub)
        ):
            mvs1 = legal_moves(self.game_name, board, player)
            if not mvs1:
                results[pos] = None
                continue
            if len(mvs1) == 1:
                results[pos] = mvs1[0]
                continue

            root_specs: list[tuple[int | None, list[tuple[int | None, int]]]] = []
            for mv1 in mvs1:
                nxt1, opp, done1, w1 = apply_move(
                    self.game_name, board, player, mv1, ply, self.spec.max_plies
                )
                if done1:
                    c_sc = win_score if w1 == player else (-win_score if w1 == -player else 0)
                    root_specs.append((c_sc, []))
                    continue
                mvs2 = legal_moves(self.game_name, nxt1, opp)
                if not mvs2:
                    root_specs.append((win_score, []))
                    continue
                rep_specs: list[tuple[int | None, int]] = []
                for mv2 in mvs2:
                    nxt2, _, done2, w2 = apply_move(
                        self.game_name, nxt1, opp, mv2, ply + 1, self.spec.max_plies
                    )
                    if done2:
                        lc = (
                            (win_score - 1)
                            if w2 == player
                            else (-(win_score - 1) if w2 == -player else 0)
                        )
                        rep_specs.append((lc, -1))
                    else:
                        leaf_idx = len(leaf_grids)
                        leaf_genomes.append(gen)
                        leaf_grids.append(
                            encode_canonical_grid(self.game_name, nxt2, player)
                        )
                        rep_specs.append((None, leaf_idx))
                root_specs.append((None, rep_specs))
            game_jobs.append((pos, mvs1, root_specs))

        leaf_scores = (
            self._board_scores(
                self._run_grids(leaf_genomes, np.stack(leaf_grids, axis=0), ticks_per_move)
            )
            if leaf_grids
            else np.zeros(0, dtype=np.int64)
        )

        for pos, mvs1, root_specs in game_jobs:
            root_scores = np.empty(len(mvs1), dtype=np.int64)
            for idx_m, (c_sc, rep_specs) in enumerate(root_specs):
                if c_sc is not None:
                    root_scores[idx_m] = c_sc
                else:
                    min_val = win_score + 10
                    for rc, lidx in rep_specs:
                        v = rc if rc is not None else int(leaf_scores[lidx])
                        if v < min_val:
                            min_val = v
                    root_scores[idx_m] = min_val
            results[pos] = self._pick_by_scores(mvs1, root_scores, tie_mode, rng)
        return results

    def select_single_move(
        self,
        genome: np.ndarray,
        board: np.ndarray,
        player: int,
        ticks_per_move: int = 6,
        tie_mode: str = "first",
        rng: np.random.Generator | None = None,
        eval_mode: str = "policy",
    ) -> tuple[int, ...] | None:
        if eval_mode == "policy":
            grid = encode_canonical_grid(self.game_name, board, player)[None, :]
            o_out = self._run_grids([genome], grid, ticks_per_move)[0]
            return select_genome_move(
                self.game_name, board, player, o_out, tie_mode=tie_mode, rng=rng
            )
        if eval_mode == "afterstate":
            moves = legal_moves(self.game_name, board, player)
            if not moves:
                return None
            if len(moves) == 1:
                return moves[0]
            grids = np.stack(
                [
                    encode_canonical_grid(
                        self.game_name,
                        apply_move(self.game_name, board, player, mv, 0, self.spec.max_plies)[0],
                        player,
                    )
                    for mv in moves
                ],
                axis=0,
            )
            o_mat = self._run_grids([genome] * len(moves), grids, ticks_per_move)
            scores = self._board_scores(o_mat)
            return self._pick_by_scores(moves, scores, tie_mode, rng)
        if eval_mode == "minimax_d2":
            return self._select_minimax_d2_batch(
                [board], [player], [0], [genome], ticks_per_move, tie_mode, rng
            )[0]
        raise ValueError(f"Unknown eval_mode {eval_mode!r}")

    def play_batch(
        self,
        p1_genomes: Sequence[np.ndarray],
        p2_genomes: Sequence[np.ndarray],
        openings: Sequence[tuple[np.ndarray, int]],
        ticks_per_move: int = 6,
        tie_mode: str = "first",
        rng: np.random.Generator | None = None,
        eval_mode: str = "policy",
    ) -> tuple[list[int], list[int]]:
        """Spielt `len(openings)` Partien parallel Zug für Zug bis zum Spielende."""
        if eval_mode not in ("policy", "afterstate", "minimax_d2"):
            raise ValueError(f"Unknown eval_mode {eval_mode!r}")
        m = len(openings)
        if len(p1_genomes) != m or len(p2_genomes) != m:
            raise ValueError("p1_genomes, p2_genomes, and openings must have same length")
        if m == 0:
            return [], []

        boards = [op[0].copy() for op in openings]
        players = [int(op[1]) for op in openings]
        done = [False] * m
        winners = [0] * m
        plies = [0] * m

        for _ in range(self.spec.max_plies):
            active_idx = [i for i in range(m) if not done[i]]
            if not active_idx:
                break

            if eval_mode == "policy":
                mover_genomes = [
                    p1_genomes[i] if players[i] == 1 else p2_genomes[i]
                    for i in active_idx
                ]
                grids = np.stack(
                    [
                        encode_canonical_grid(self.game_name, boards[i], players[i])
                        for i in active_idx
                    ],
                    axis=0,
                )
                o_mat = self._run_grids(mover_genomes, grids, ticks_per_move)

                for k, g_idx in enumerate(active_idx):
                    mv = select_genome_move(
                        self.game_name,
                        boards[g_idx],
                        players[g_idx],
                        o_mat[k],
                        tie_mode=tie_mode,
                        rng=rng,
                    )
                    if mv is None:
                        done[g_idx] = True
                        winners[g_idx] = -players[g_idx]
                        continue
                    nxt, nxt_p, is_done, w = apply_move(
                        self.game_name,
                        boards[g_idx],
                        players[g_idx],
                        mv,
                        plies[g_idx],
                        self.spec.max_plies,
                    )
                    boards[g_idx] = nxt
                    players[g_idx] = nxt_p
                    plies[g_idx] += 1
                    done[g_idx] = is_done
                    winners[g_idx] = w
            elif eval_mode == "afterstate":
                batch_genomes: list[np.ndarray] = []
                batch_grids: list[np.ndarray] = []
                # (g_idx, moves, start, count)
                eval_entries: list[tuple[int, list[tuple[int, ...]], int, int]] = []

                for g_idx in active_idx:
                    moves = legal_moves(self.game_name, boards[g_idx], players[g_idx])
                    if not moves:
                        done[g_idx] = True
                        winners[g_idx] = -players[g_idx]
                        continue
                    if len(moves) == 1:
                        nxt, nxt_p, is_done, w = apply_move(
                            self.game_name,
                            boards[g_idx],
                            players[g_idx],
                            moves[0],
                            plies[g_idx],
                            self.spec.max_plies,
                        )
                        boards[g_idx] = nxt
                        players[g_idx] = nxt_p
                        plies[g_idx] += 1
                        done[g_idx] = is_done
                        winners[g_idx] = w
                        continue
                    gen = p1_genomes[g_idx] if players[g_idx] == 1 else p2_genomes[g_idx]
                    start = len(batch_grids)
                    for mv in moves:
                        nxt_b, _, _, _ = apply_move(
                            self.game_name,
                            boards[g_idx],
                            players[g_idx],
                            mv,
                            plies[g_idx],
                            self.spec.max_plies,
                        )
                        batch_genomes.append(gen)
                        batch_grids.append(
                            encode_canonical_grid(self.game_name, nxt_b, players[g_idx])
                        )
                    eval_entries.append((g_idx, moves, start, len(moves)))

                if eval_entries:
                    o_mat = self._run_grids(
                        batch_genomes, np.stack(batch_grids, axis=0), ticks_per_move
                    )
                    all_scores = self._board_scores(o_mat)
                    for g_idx, moves, start, count in eval_entries:
                        mv = self._pick_by_scores(
                            moves, all_scores[start : start + count], tie_mode, rng
                        )
                        nxt, nxt_p, is_done, w = apply_move(
                            self.game_name,
                            boards[g_idx],
                            players[g_idx],
                            mv,
                            plies[g_idx],
                            self.spec.max_plies,
                        )
                        boards[g_idx] = nxt
                        players[g_idx] = nxt_p
                        plies[g_idx] += 1
                        done[g_idx] = is_done
                        winners[g_idx] = w
            else:
                mover_genomes = [
                    p1_genomes[i] if players[i] == 1 else p2_genomes[i]
                    for i in active_idx
                ]
                chosen_moves = self._select_minimax_d2_batch(
                    [boards[i] for i in active_idx],
                    [players[i] for i in active_idx],
                    [plies[i] for i in active_idx],
                    mover_genomes,
                    ticks_per_move,
                    tie_mode,
                    rng,
                )
                for g_idx, mv in zip(active_idx, chosen_moves):
                    if mv is None:
                        done[g_idx] = True
                        winners[g_idx] = -players[g_idx]
                        continue
                    nxt, nxt_p, is_done, w = apply_move(
                        self.game_name,
                        boards[g_idx],
                        players[g_idx],
                        mv,
                        plies[g_idx],
                        self.spec.max_plies,
                    )
                    boards[g_idx] = nxt
                    players[g_idx] = nxt_p
                    plies[g_idx] += 1
                    done[g_idx] = is_done
                    winners[g_idx] = w

        return winners, plies


class GenomeAlphaBetaBot:
    """Alpha-Beta-Suchbot beliebiger Tiefe mit einem evolvierten Genom als Blatt-Evaluator."""

    def __init__(
        self,
        genome: np.ndarray,
        game_name: str,
        depth: int = 2,
        num_layers: int = 1,
        ticks_per_move: int = 6,
        o_init_mode: str = "zero",
        signed_score: bool = True,
    ) -> None:
        self.genome = np.asarray(genome, dtype=np.uint16) & np.uint16(0x0FFF)
        self.game_name = game_name
        self.depth = int(depth)
        self.ticks_per_move = int(ticks_per_move)
        self.ev = BatchedArenaEvaluator(
            game_name,
            num_layers=num_layers,
            num_mods=int(self.genome.shape[-2]),
            mod_len=int(self.genome.shape[-1]),
            o_init_mode=o_init_mode,
            signed_score=signed_score,
        )

    def _ordered_moves(
        self, game_name: str, board: np.ndarray, player: int, ply_cap: int = 12
    ) -> list[tuple[tuple[int, ...], np.ndarray, bool, int, float]]:
        moves = legal_moves(game_name, board, player)
        if not moves:
            return []
        steps: list[tuple[tuple[int, ...], np.ndarray, bool, int]] = []
        eval_grids: list[np.ndarray] = []
        eval_slots: list[int] = []
        for idx, mv in enumerate(moves):
            nxt, _, done, w = apply_move(game_name, board, player, mv, 0)
            steps.append((mv, nxt, done, w))
            if not done:
                eval_slots.append(idx)
                eval_grids.append(encode_canonical_grid(game_name, nxt, player))
                eval_grids.append(encode_canonical_grid(game_name, nxt, -player))

        static_vals = [0.0] * len(moves)
        if eval_grids:
            o_mat = self.ev._run_grids(
                [self.genome] * len(eval_grids),
                np.stack(eval_grids, axis=0),
                self.ticks_per_move,
            )
            scores = self.ev._board_scores(o_mat)
            for pos, s_idx in enumerate(eval_slots):
                static_vals[s_idx] = float(scores[2 * pos] - scores[2 * pos + 1])

        scored: list[tuple[float, tuple[int, ...], np.ndarray, bool, int]] = []
        for idx, (mv, nxt, done, w) in enumerate(steps):
            if done:
                val = 1e9 if w == player else (-1e9 if w == -player else 0.0)
            else:
                val = static_vals[idx]
            scored.append((val, mv, nxt, done, w))

        scored.sort(key=lambda item: item[0], reverse=True)
        if game_name != "tictactoe" and len(scored) > ply_cap:
            scored = scored[:ply_cap]
        return [(mv, nxt, done, w, val) for val, mv, nxt, done, w in scored]

    def _negamax(
        self,
        game_name: str,
        board: np.ndarray,
        player: int,
        depth: int,
        alpha: float,
        beta: float,
    ) -> float:
        ordered = self._ordered_moves(game_name, board, player, ply_cap=10)
        if not ordered:
            return -1e9
        best = -1e18
        for _, nxt, done, w, static_val in ordered:
            if done:
                score = (
                    1e9 + depth
                    if w == player
                    else (-1e9 - depth if w == -player else 0.0)
                )
            elif depth <= 1:
                score = static_val
            else:
                score = -self._negamax(
                    game_name, nxt, -player, depth - 1, -beta, -alpha
                )
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return best

    def select_move(
        self,
        game_name: str,
        board: np.ndarray,
        player: int,
        rng: np.random.Generator,
    ) -> tuple[int, ...]:
        ordered = self._ordered_moves(game_name, board, player, ply_cap=14)
        best_val = -1e18
        best_moves: list[tuple[int, ...]] = []
        alpha = -1e18
        beta = 1e18
        for mv, nxt, done, w, static_val in ordered:
            if done:
                val = (
                    1e9 + self.depth
                    if w == player
                    else (-1e9 - self.depth if w == -player else 0.0)
                )
            elif self.depth <= 1:
                val = static_val
            else:
                val = -self._negamax(
                    game_name, nxt, -player, self.depth - 1, -beta, -alpha
                )
            if val > best_val + 1e-9:
                best_val = val
                best_moves = [mv]
            elif abs(val - best_val) <= 1e-9:
                best_moves.append(mv)
            if val > alpha:
                alpha = val
        return best_moves[int(rng.integers(0, len(best_moves)))]


def play_bot_vs_bot_game(
    game_name: str,
    bot_p1: ReferenceBot,
    bot_p2: ReferenceBot,
    opening: tuple[np.ndarray, int],
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Spielt eine Partie zwischen zwei Referenz-Bots."""
    spec = get_game_spec(game_name)
    board, player = opening[0].copy(), int(opening[1])
    for ply in range(spec.max_plies):
        if not legal_moves(game_name, board, player):
            return -player, ply
        bot = bot_p1 if player == 1 else bot_p2
        mv = bot.select_move(game_name, board, player, rng)
        board, player, done, w = apply_move(
            game_name, board, player, mv, ply, spec.max_plies
        )
        if done:
            return w, ply + 1
    s = int(np.sum(board))
    return (1 if s > 0 else (-1 if s < 0 else 0)), spec.max_plies


def calibrate_reference_bots(
    game_name: str,
    bots: dict[str, ReferenceBot],
    openings: Sequence[tuple[np.ndarray, int]],
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Kalibriert alle Referenz-Bots per Rundenturnier und gibt Basis-Matrizen + Elos zurück."""
    rng = np.random.default_rng(seed)
    names = list(bots.keys())
    n = len(names)
    pts = np.zeros((n, n), dtype=np.float64)
    gms = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            bi, bj = bots[names[i]], bots[names[j]]
            for op in openings:
                for p1_is_i in (True, False):
                    if p1_is_i:
                        w, _ = play_bot_vs_bot_game(game_name, bi, bj, op, rng)
                        si = 1.0 if w == 1 else (0.5 if w == 0 else 0.0)
                    else:
                        w, _ = play_bot_vs_bot_game(game_name, bj, bi, op, rng)
                        si = 1.0 if w == -1 else (0.5 if w == 0 else 0.0)
                    pts[i, j] += si
                    pts[j, i] += 1.0 - si
                    gms[i, j] += 1.0
                    gms[j, i] += 1.0

    anchor_idx = names.index("random") if "random" in names else 0
    elos = compute_elo_ratings(pts, gms, anchor_idx=anchor_idx, anchor_elo=1000.0)
    return pts, gms, names, elos


def evaluate_against_bots(
    genome: np.ndarray,
    game_name: str,
    bots: dict[str, ReferenceBot],
    openings: Sequence[tuple[np.ndarray, int]],
    evaluator: BatchedArenaEvaluator | None = None,
    num_layers: int = 1,
    ticks_per_move: int = 6,
    seed: int = 0,
    tie_mode: str = "first",
    eval_mode: str = "policy",
    o_init_mode: str = "seeded",
    signed_score: bool = False,
) -> dict[str, dict[str, float]]:
    """Misst ein Genom gegen alle Referenz-Bots über alle Eröffnungen in beiden Farben."""
    ev = (
        BatchedArenaEvaluator(
            game_name,
            num_layers=num_layers,
            o_init_mode=o_init_mode,
            signed_score=signed_score,
        )
        if evaluator is None
        else evaluator
    )
    spec = get_game_spec(game_name)
    rng = np.random.default_rng(seed)
    results: dict[str, dict[str, float]] = {}

    for bot_name, bot in bots.items():
        wins = 0
        draws = 0
        losses = 0
        for op in openings:
            for genome_color in (1, -1):
                board, player = op[0].copy(), int(op[1])
                done = False
                w = 0
                for ply in range(spec.max_plies):
                    if not legal_moves(game_name, board, player):
                        done = True
                        w = -player
                        break
                    if player == genome_color:
                        mv = ev.select_single_move(
                            genome,
                            board,
                            player,
                            ticks_per_move=ticks_per_move,
                            tie_mode=tie_mode,
                            rng=rng,
                            eval_mode=eval_mode,
                        )
                        assert mv is not None
                    else:
                        mv = bot.select_move(game_name, board, player, rng)
                    board, player, done, w = apply_move(
                        game_name, board, player, mv, ply, spec.max_plies
                    )
                    if done:
                        break
                if not done:
                    s = int(np.sum(board))
                    w = 1 if s > 0 else (-1 if s < 0 else 0)
                if w == genome_color:
                    wins += 1
                elif w == 0:
                    draws += 1
                else:
                    losses += 1
        total = wins + draws + losses
        results[bot_name] = {
            "wins": float(wins),
            "draws": float(draws),
            "losses": float(losses),
            "games": float(total),
            "score_rate": float((wins + 0.5 * draws) / max(total, 1)),
        }
    return results


def elo_on_calibrated_ruler(
    bot_results: dict[str, dict[str, float]],
    base_pts: np.ndarray,
    base_gms: np.ndarray,
    bot_names: list[str],
) -> float:
    """Berechnet die Elo-Zahl eines Genoms auf der festen Referenz-Bot-Leiter."""
    n = len(bot_names)
    pts = np.zeros((n + 1, n + 1), dtype=np.float64)
    gms = np.zeros((n + 1, n + 1), dtype=np.float64)
    pts[:n, :n] = base_pts
    gms[:n, :n] = base_gms

    for idx, name in enumerate(bot_names):
        res = bot_results[name]
        s = res["wins"] + 0.5 * res["draws"]
        g = res["games"]
        pts[n, idx] = s
        pts[idx, n] = g - s
        gms[n, idx] = g
        gms[idx, n] = g

    anchor_idx = bot_names.index("random") if "random" in bot_names else 0
    elos = compute_elo_ratings(pts, gms, anchor_idx=anchor_idx, anchor_elo=1000.0)
    return float(elos[n])


def render_board_game_ascii(
    genome: np.ndarray,
    bot: ReferenceBot,
    bot_name: str,
    game_name: str,
    opening: tuple[np.ndarray, int],
    genome_color: int = 1,
    num_layers: int = 1,
    ticks_per_move: int = 6,
    seed: int = 99,
    tie_mode: str = "first",
    eval_mode: str = "policy",
    o_init_mode: str = "seeded",
    signed_score: bool = False,
) -> str:
    """Spielt eine Demonstrations-Partie und rendert Anfangs- und Endbrett als ASCII."""
    ev = BatchedArenaEvaluator(
        game_name,
        num_layers=num_layers,
        o_init_mode=o_init_mode,
        signed_score=signed_score,
    )
    spec = get_game_spec(game_name)
    rng = np.random.default_rng(seed)
    board, player = opening[0].copy(), int(opening[1])
    w = 0
    done = False
    plies = 0

    for ply in range(spec.max_plies):
        if not legal_moves(game_name, board, player):
            w = -player
            done = True
            break
        if player == genome_color:
            mv = ev.select_single_move(
                genome,
                board,
                player,
                ticks_per_move,
                tie_mode=tie_mode,
                rng=rng,
                eval_mode=eval_mode,
            )
            assert mv is not None
        else:
            mv = bot.select_move(game_name, board, player, rng)
        board, player, done, w = apply_move(
            game_name, board, player, mv, ply, spec.max_plies
        )
        plies = ply + 1
        if done:
            break
    if not done:
        s = int(np.sum(board))
        w = 1 if s > 0 else (-1 if s < 0 else 0)

    sym = {1: "X", 2: "K", -1: "O", -2: "k", 0: "."}
    outcome = (
        "WIN(ProveNet)"
        if w == genome_color
        else ("DRAW" if w == 0 else f"LOSS({bot_name})")
    )
    role_str = "P1(X)" if genome_color == 1 else "P2(O)"
    lines = [
        f"Showcase [{game_name}] ProveNet({role_str}) vs {bot_name} -> {outcome} in {plies} plies:"
    ]
    for r in range(spec.board_size):
        lines.append("  " + " ".join(sym[int(board[r, c])] for c in range(spec.board_size)))
    return "\n".join(lines)


def co_evolve_game(
    game_name: str,
    is_het: bool,
    pop_size: int,
    generations: int,
    ticks_per_move: int,
    seed: int,
    bots: dict[str, ReferenceBot],
    base_pts: np.ndarray,
    base_gms: np.ndarray,
    bot_names: list[str],
    openings: Sequence[tuple[np.ndarray, int]],
    num_layers: int = 1,
    tie_mode: str = "first",
    eval_mode: str = "policy",
    o_init_mode: str = "seeded",
    signed_score: bool = False,
) -> dict[str, object]:
    """Reine kompetitive Self-Play-Co-Evolution mit Hall-of-Fame & externer Elo-Messung."""
    t0 = time.perf_counter()
    spec = get_game_spec(game_name)
    n_cells = spec.topo.num_cells
    num_mods, mod_len = 2, 8
    genome_shape = (n_cells, num_mods, mod_len) if is_het else (num_mods, mod_len)

    rng = np.random.default_rng(seed)
    evaluator = BatchedArenaEvaluator(
        game_name,
        num_layers=num_layers,
        num_mods=num_mods,
        mod_len=mod_len,
        o_init_mode=o_init_mode,
        signed_score=signed_score,
    )
    population = [
        rng.integers(0, 4096, size=genome_shape, dtype=np.uint16)
        for _ in range(pop_size)
    ]

    hof: list[np.ndarray] = [population[0].copy()]
    checkpoints: list[dict[str, object]] = []
    max_plies = float(spec.max_plies)

    checkpoint_gens = {1, max(1, generations // 2), generations}

    for gen in range(1, generations + 1):
        # 1) Peer-Paare: jedes Individuum spielt je 3 zufällige Gegner in beiden Farben (symmetrisch)
        p1_list: list[np.ndarray] = []
        p2_list: list[np.ndarray] = []
        op_list: list[tuple[np.ndarray, int]] = []
        # meta: (is_peer, idx_a, idx_b)
        meta: list[tuple[bool, int, int]] = []

        # 3 zufällige Derangements / Shift-Paare über Population -> exakt 6 Peer-Spiele je Individuum
        for _round in range(3):
            perm = rng.permutation(pop_size)
            for k in range(0, pop_size - 1, 2):
                ia, ib = int(perm[k]), int(perm[k + 1])
                op = openings[int(rng.integers(0, len(openings)))]
                p1_list.append(population[ia])
                p2_list.append(population[ib])
                op_list.append(op)
                meta.append((True, ia, ib))

                p1_list.append(population[ib])
                p2_list.append(population[ia])
                op_list.append(op)
                meta.append((True, ib, ia))

        # 2) Hall-of-Fame-Spiele: jedes Individuum spielt gegen bis zu 3 HoF-Champions in beiden Farben
        n_hof_sample = min(3, len(hof))
        if len(hof) <= 3:
            hof_indices = list(range(len(hof)))
        else:
            hof_indices = rng.choice(len(hof), size=3, replace=False).tolist()

        for i in range(pop_size):
            for h_idx in hof_indices:
                op = openings[int(rng.integers(0, len(openings)))]
                p1_list.append(population[i])
                p2_list.append(hof[h_idx])
                op_list.append(op)
                meta.append((False, i, 1))  # Genome i is P1

                p1_list.append(hof[h_idx])
                p2_list.append(population[i])
                op_list.append(op)
                meta.append((False, i, -1))  # Genome i is P2

        winners, plies = evaluator.play_batch(
            p1_list,
            p2_list,
            op_list,
            ticks_per_move=ticks_per_move,
            tie_mode=tie_mode,
            rng=rng,
            eval_mode=eval_mode,
        )

        score_sum = np.zeros(pop_size, dtype=np.float64)
        game_cnt = np.zeros(pop_size, dtype=np.float64)

        for idx_g, (is_peer, a_idx, b_or_color) in enumerate(meta):
            w = winners[idx_g]
            p_ratio = float(plies[idx_g]) / max_plies
            if is_peer:
                ia, ib = a_idx, b_or_color
                if w == 1:
                    sa = 1.0 + 0.02 * (1.0 - p_ratio)
                    sb = 0.0 + 0.02 * p_ratio
                elif w == 0:
                    sa = 0.5
                    sb = 0.5
                else:
                    sa = 0.0 + 0.02 * p_ratio
                    sb = 1.0 + 0.02 * (1.0 - p_ratio)
                score_sum[ia] += sa
                score_sum[ib] += sb
                game_cnt[ia] += 1.0
                game_cnt[ib] += 1.0
            else:
                i_pop, col = a_idx, b_or_color
                if w == col:
                    si = 1.0 + 0.02 * (1.0 - p_ratio)
                elif w == 0:
                    si = 0.5
                else:
                    si = 0.0 + 0.02 * p_ratio
                score_sum[i_pop] += si
                game_cnt[i_pop] += 1.0

        fitness = score_sum / np.maximum(game_cnt, 1.0)
        order = np.argsort(fitness)[::-1]
        top_idx = int(order[0])

        # Hall-of-Fame Update alle 10 Generationen (+ Gen 1 Ersetzung des Dummy-Starts)
        if gen == 1:
            hof[0] = population[top_idx].copy()
        elif gen % 10 == 0:
            hof.append(population[top_idx].copy())
            if len(hof) > 10:
                hof.pop(0)

        # Externe Elo-Kontrollmessung (rein beobachtend!)
        if gen in checkpoint_gens:
            leader = population[top_idx]
            if gen == generations and len(hof) >= 2:
                # Finale Champion-Auswahl über alle Top-6 gegen gesamtes HoF
                cand_idx = [int(order[k]) for k in range(min(6, pop_size))]
                c_p1, c_p2, c_op, c_owner, c_col = [], [], [], [], []
                for ci_pos, ci in enumerate(cand_idx):
                    for hg in hof:
                        for op in openings[:5]:
                            c_p1.append(population[ci])
                            c_p2.append(hg)
                            c_op.append(op)
                            c_owner.append(ci_pos)
                            c_col.append(1)

                            c_p1.append(hg)
                            c_p2.append(population[ci])
                            c_op.append(op)
                            c_owner.append(ci_pos)
                            c_col.append(-1)
                cw, _ = evaluator.play_batch(
                    c_p1,
                    c_p2,
                    c_op,
                    ticks_per_move,
                    tie_mode=tie_mode,
                    rng=rng,
                    eval_mode=eval_mode,
                )
                c_scores = np.zeros(len(cand_idx), dtype=np.float64)
                for gi, ow in enumerate(c_owner):
                    if cw[gi] == c_col[gi]:
                        c_scores[ow] += 1.0
                    elif cw[gi] == 0:
                        c_scores[ow] += 0.5
                leader = population[cand_idx[int(np.argmax(c_scores))]]

            bot_res = evaluate_against_bots(
                leader,
                game_name,
                bots,
                openings,
                evaluator=evaluator,
                num_layers=num_layers,
                ticks_per_move=ticks_per_move,
                seed=seed + gen,
                tie_mode=tie_mode,
                eval_mode=eval_mode,
                o_init_mode=o_init_mode,
                signed_score=signed_score,
            )
            elo = elo_on_calibrated_ruler(bot_res, base_pts, base_gms, bot_names)
            checkpoints.append(
                {
                    "gen": gen,
                    "elo": round(elo, 1),
                    "bot_results": bot_res,
                    "self_fit": round(float(fitness[top_idx]), 4),
                    "time_sec": round(time.perf_counter() - t0, 2),
                }
            )
            scores_str = ", ".join(
                f"{b}={bot_res[b]['score_rate']:.2f}" for b in bot_names
            )
            print(
                f"  Gen {gen:3d}: SelfFit={float(fitness[top_idx]):.3f} | "
                f"ExtElo={elo:6.1f} | {scores_str} | t={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            if gen == generations:
                champion = leader.copy()

        if gen == generations:
            break

        # Nächste Generation: Top-4 Eliten + k=4 Turnierselektion + Crossover/Mutation
        n_elites = min(4, pop_size)
        next_pop = [population[int(order[i])].copy() for i in range(n_elites)]
        while len(next_pop) < pop_size:
            ta = rng.choice(pop_size, size=min(4, pop_size), replace=False)
            pa = population[int(ta[int(np.argmax(fitness[ta]))])]
            if rng.random() < 0.40:
                tb = rng.choice(pop_size, size=min(4, pop_size), replace=False)
                pb = population[int(tb[int(np.argmax(fitness[tb]))])]
                child = mutate_genome(crossover_genomes(pa, pb, rng), rng)
            else:
                child = mutate_genome(pa, rng)
            next_pop.append(child)
        population = next_pop

    return {
        "champion": champion,
        "checkpoints": checkpoints,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "hof_size": len(hof),
    }
