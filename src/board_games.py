"""Experiment 11: Gitter-isomorphe Brettspiele (Tic-Tac-Toe, 5x5 Breakthrough, 5x5 Capture-Go), Bots & Elo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.topology import HexGrid2D, Topology

ARENA_GAMES: tuple[str, ...] = (
    "tictactoe",
    "breakthrough5",
    "capture_go5",
    "checkers6",
)

CELL_EMPTY = np.uint16(0)
CELL_OWN = np.uint16(1)
CELL_OWN_KING = np.uint16(3)
CELL_OPP = np.uint16(16)
CELL_OPP_KING = np.uint16(48)
CELL_GOAL_EDGE = np.uint16(128)
CELL_EDGE = np.uint16(255)

CHECKERS_DARK_SQUARES: tuple[tuple[int, int], ...] = tuple(
    (r, c) for r in range(6) for c in range(6) if (r + c) % 2 == 0
)
CHECKERS_DARK_CELL_INDICES: tuple[int, ...] = tuple(
    r * 4 + (c // 2) for r, c in CHECKERS_DARK_SQUARES
)


@dataclass(frozen=True)
class GameSpec:
    """Geometrie und Spielparameter eines gitter-isomorphen Brettspiels."""

    name: str
    board_size: int
    grid_size: int
    max_plies: int
    topo: Topology


_SPECS: dict[str, GameSpec] = {
    "tictactoe": GameSpec("tictactoe", 3, 4, 9, HexGrid2D(4, 4)),
    "breakthrough5": GameSpec("breakthrough5", 5, 6, 40, HexGrid2D(6, 6)),
    "capture_go5": GameSpec("capture_go5", 5, 6, 25, HexGrid2D(6, 6)),
    "checkers6": GameSpec("checkers6", 6, 4, 80, HexGrid2D(4, 8)),
}


def playable_cell_indices(game_name: str) -> tuple[int, ...]:
    """Liefert die Zellindizes der bespielbaren Brettfelder in HexGrid2D-Reihenfolge."""
    if game_name == "checkers6":
        return CHECKERS_DARK_CELL_INDICES
    spec = get_game_spec(game_name)
    w = spec.topo.width
    n_b = spec.board_size
    return tuple(r * w + c for r in range(n_b) for c in range(n_b))


def get_game_spec(game_name: str) -> GameSpec:
    if game_name not in _SPECS:
        raise ValueError(f"Unknown game {game_name!r}; expected {ARENA_GAMES}")
    return _SPECS[game_name]


def initial_board(game_name: str) -> np.ndarray:
    """Erzeugt das Anfangsbrett (+1 = P1, -1 = P2, 0 = leer)."""
    spec = get_game_spec(game_name)
    board = np.zeros((spec.board_size, spec.board_size), dtype=np.int8)
    if game_name == "breakthrough5":
        board[3:5, :] = np.int8(1)
        board[0:2, :] = np.int8(-1)
    elif game_name == "checkers6":
        for r, c in CHECKERS_DARK_SQUARES:
            if r <= 1:
                board[r, c] = np.int8(-1)
            elif r >= 4:
                board[r, c] = np.int8(1)
    return board


def canonical_view(game_name: str, board: np.ndarray, player: int) -> np.ndarray:
    """Liefert die spielerzentrierte Brettansicht (+1 = am Zug, -1 = Gegner)."""
    if game_name == "breakthrough5":
        return board.copy() if player == 1 else (-board[::-1, :]).copy()
    if game_name == "checkers6":
        return board.copy() if player == 1 else (-board[::-1, ::-1]).copy()
    return (board * np.int8(player)).copy()


def encode_canonical_grid(
    game_name: str, board: np.ndarray, player: int
) -> np.ndarray:
    """Kodiert das Brett auf das Gitter (leer=0, eigen=1/3, gegner=16/48, Rand=255/128)."""
    spec = get_game_spec(game_name)
    h, w = spec.topo.height, spec.topo.width
    n_b = spec.board_size
    canon = canonical_view(game_name, board, player)

    if game_name == "checkers6":
        grid = np.full((h, w), CELL_EDGE, dtype=np.uint16)
        # Zeile 7 liegt zyklisch (r=0 - 1 mod 8) direkt vor der gegnerischen Grundreihe
        grid[7, :] = CELL_GOAL_EDGE
        for r, c in CHECKERS_DARK_SQUARES:
            v = int(canon[r, c])
            if v == 1:
                val = CELL_OWN
            elif v == 2:
                val = CELL_OWN_KING
            elif v == -1:
                val = CELL_OPP
            elif v == -2:
                val = CELL_OPP_KING
            else:
                val = CELL_EMPTY
            grid[r, c // 2] = val
        return grid.ravel()

    grid = np.full((h, w), CELL_EDGE, dtype=np.uint16)
    sub = np.zeros((n_b, n_b), dtype=np.uint16)
    sub[canon == 1] = CELL_OWN
    sub[canon == -1] = CELL_OPP
    grid[:n_b, :n_b] = sub
    return grid.ravel()


def _checkers_jumps_from(
    board: np.ndarray,
    r: int,
    c: int,
    player: int,
    piece_val: int,
    prefix: tuple[tuple[int, int], ...],
) -> list[tuple[tuple[int, int], ...]]:
    """Findet alle maximalen Schlagketten ab (r, c) für `checkers6`."""
    dirs = (
        ((-1, -1), (-1, 1), (1, -1), (1, 1))
        if abs(piece_val) == 2
        else ((-player, -1), (-player, 1))
    )
    chains: list[tuple[tuple[int, int], ...]] = []
    for dr, dc in dirs:
        mr, mc = r + dr, c + dc
        lr, lc = r + 2 * dr, c + 2 * dc
        if not (0 <= lr < 6 and 0 <= lc < 6):
            continue
        if int(board[mr, mc]) * player >= 0 or board[lr, lc] != 0:
            continue
        nxt = board.copy()
        nxt[r, c] = np.int8(0)
        nxt[mr, mc] = np.int8(0)
        promotes = abs(piece_val) == 1 and (
            (player == 1 and lr == 0) or (player == -1 and lr == 5)
        )
        new_piece = (2 * player) if promotes else piece_val
        nxt[lr, lc] = np.int8(new_piece)
        new_prefix = prefix + ((lr, lc),)
        if promotes:
            chains.append(new_prefix)
        else:
            sub = _checkers_jumps_from(nxt, lr, lc, player, new_piece, new_prefix)
            if sub:
                chains.extend(sub)
            else:
                chains.append(new_prefix)
    return chains


def _ttt_winner(board: np.ndarray) -> int:
    for i in range(3):
        rs = int(board[i, 0]) + int(board[i, 1]) + int(board[i, 2])
        if rs == 3:
            return 1
        if rs == -3:
            return -1
        cs = int(board[0, i]) + int(board[1, i]) + int(board[2, i])
        if cs == 3:
            return 1
        if cs == -3:
            return -1
    d1 = int(board[0, 0]) + int(board[1, 1]) + int(board[2, 2])
    if d1 == 3:
        return 1
    if d1 == -3:
        return -1
    d2 = int(board[0, 2]) + int(board[1, 1]) + int(board[2, 0])
    if d2 == 3:
        return 1
    if d2 == -3:
        return -1
    return 0


def _group_info_mask(board: np.ndarray, r: int, c: int) -> tuple[int, int]:
    """Liefert (stones_mask, liberties_mask) der orthogonalen Stein-Kette bei (r, c)."""
    color = int(board[r, c])
    visited = 1 << (r * 5 + c)
    queue = [r * 5 + c]
    libs = 0
    while queue:
        cur = queue.pop()
        cr, cc = divmod(cur, 5)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < 5 and 0 <= nc < 5:
                idx = nr * 5 + nc
                bit = 1 << idx
                val = int(board[nr, nc])
                if val == 0:
                    libs |= bit
                elif val == color and not (visited & bit):
                    visited |= bit
                    queue.append(idx)
    return visited, libs


def _capture_go_move_status(
    board: np.ndarray, r: int, c: int, player: int
) -> tuple[bool, bool]:
    """Prüft für (r, c) auf 5x5 Capture-Go: (is_legal, captures_opponent)."""
    if board[r, c] != 0:
        return False, False
    board[r, c] = np.int8(player)
    opp = -player
    captures = False
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 5 and 0 <= nc < 5 and int(board[nr, nc]) == opp:
            _, opp_libs = _group_info_mask(board, nr, nc)
            if opp_libs == 0:
                captures = True
                break
    if captures:
        board[r, c] = np.int8(0)
        return True, True
    _, own_libs = _group_info_mask(board, r, c)
    board[r, c] = np.int8(0)
    return own_libs != 0, False


def legal_moves(
    game_name: str, board: np.ndarray, player: int
) -> list[tuple[int, ...]]:
    """Liefert alle legalen Züge in realen Brettkoordinaten."""
    if game_name == "tictactoe":
        moves: list[tuple[int, ...]] = []
        for r in range(3):
            for c in range(3):
                if board[r, c] == 0:
                    moves.append((r, c))
        return moves

    if game_name == "breakthrough5":
        canon = canonical_view(game_name, board, player)
        moves = []
        for rf in range(1, 5):
            for cf in range(5):
                if canon[rf, cf] != 1:
                    continue
                rt = rf - 1
                # diagonal & gerade in deterministischer Reihenfolge
                for dc in (-1, 0, 1):
                    ct = cf + dc
                    if not (0 <= ct < 5):
                        continue
                    target = int(canon[rt, ct])
                    if (dc == 0 and target == 0) or (dc != 0 and target <= 0):
                        if player == 1:
                            moves.append((rf, cf, rt, ct))
                        else:
                            moves.append((4 - rf, cf, 4 - rt, ct))
        return moves

    if game_name == "capture_go5":
        moves = []
        for r in range(5):
            for c in range(5):
                if board[r, c] == 0:
                    ok, _ = _capture_go_move_status(board, r, c, player)
                    if ok:
                        moves.append((r, c))
        return moves

    if game_name == "checkers6":
        jumps: list[tuple[int, ...]] = []
        for r, c in CHECKERS_DARK_SQUARES:
            v = int(board[r, c])
            if v * player > 0:
                jumps.extend(_checkers_jumps_from(board, r, c, player, v, ((r, c),)))
        if jumps:
            return jumps
        quiet: list[tuple[int, ...]] = []
        for r, c in CHECKERS_DARK_SQUARES:
            v = int(board[r, c])
            if v * player <= 0:
                continue
            dirs = (
                ((-1, -1), (-1, 1), (1, -1), (1, 1))
                if abs(v) == 2
                else ((-player, -1), (-player, 1))
            )
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 6 and 0 <= nc < 6 and board[nr, nc] == 0:
                    quiet.append(((r, c), (nr, nc)))
        return quiet

    raise ValueError(f"Unknown game {game_name!r}")


def select_genome_move(
    game_name: str,
    board: np.ndarray,
    player: int,
    o_row: np.ndarray,
    tie_mode: str = "first",
    rng: np.random.Generator | None = None,
) -> tuple[int, ...] | None:
    """Wählt anhand von L0.o den höchstbewerteten legalen Zug."""
    if tie_mode not in ("first", "back_first", "random"):
        raise ValueError(
            f"tie_mode must be 'first', 'back_first', or 'random', got {tie_mode!r}"
        )
    moves = legal_moves(game_name, board, player)
    if not moves:
        return None
    spec = get_game_spec(game_name)
    w = spec.topo.width

    def _score_move(mv: tuple[int, ...]) -> int:
        if game_name == "breakthrough5":
            rf, cf, rt, ct = mv
            rf_c, rt_c = (4 - rf, 4 - rt) if player == -1 else (rf, rt)
            return int(o_row[rt_c * w + ct]) + (int(o_row[rf_c * w + cf]) >> 2)
        if game_name == "checkers6":
            rf, cf = mv[0]
            rt, ct = mv[-1]
            if player == -1:
                rf, cf = 5 - rf, 5 - cf
                rt, ct = 5 - rt, 5 - ct
            idx_to = rt * 4 + (ct // 2)
            idx_from = rf * 4 + (cf // 2)
            return int(o_row[idx_to]) + (int(o_row[idx_from]) >> 2)
        r, c = mv
        return int(o_row[r * w + c])

    if tie_mode == "random":
        scored = [(_score_move(mv), mv) for mv in moves]
        max_score = max(sc for sc, _ in scored)
        tied = [mv for sc, mv in scored if sc == max_score]
        active_rng = np.random.default_rng(0) if rng is None else rng
        return tied[int(active_rng.integers(0, len(tied)))]

    ordered_moves = moves if tie_mode == "first" else list(reversed(moves))
    best_move = ordered_moves[0]
    best_score = -1
    for mv in ordered_moves:
        score = _score_move(mv)
        if score > best_score:
            best_score = score
            best_move = mv
    return best_move


def apply_move(
    game_name: str,
    board: np.ndarray,
    player: int,
    move: tuple[int, ...],
    ply: int,
    max_plies: int | None = None,
) -> tuple[np.ndarray, int, bool, int]:
    """Führt einen legalen Zug aus und liefert (next_board, next_player, done, winner)."""
    spec = get_game_spec(game_name)
    limit = spec.max_plies if max_plies is None else int(max_plies)
    nxt = board.copy()
    next_ply = ply + 1

    if game_name == "tictactoe":
        r, c = move
        nxt[r, c] = np.int8(player)
        w = _ttt_winner(nxt)
        if w != 0:
            return nxt, -player, True, w
        if next_ply >= limit or not np.any(nxt == 0):
            return nxt, -player, True, 0
        return nxt, -player, False, 0

    if game_name == "breakthrough5":
        rf, cf, rt, ct = move
        nxt[rf, cf] = np.int8(0)
        nxt[rt, ct] = np.int8(player)
        opp = -player
        if (player == 1 and rt == 0) or (player == -1 and rt == 4):
            return nxt, opp, True, player
        if not np.any(nxt == opp):
            return nxt, opp, True, player
        if not legal_moves("breakthrough5", nxt, opp):
            return nxt, opp, True, player
        if next_ply >= limit:
            s = int(np.sum(nxt))
            return nxt, opp, True, (1 if s > 0 else (-1 if s < 0 else 0))
        return nxt, opp, False, 0

    if game_name == "capture_go5":
        r, c = move
        _, captures = _capture_go_move_status(nxt, r, c, player)
        nxt[r, c] = np.int8(player)
        opp = -player
        if captures:
            return nxt, opp, True, player
        if next_ply >= limit or not legal_moves("capture_go5", nxt, opp):
            s = int(np.sum(nxt))
            return nxt, opp, True, (1 if s > 0 else (-1 if s < 0 else 0))
        return nxt, opp, False, 0

    if game_name == "checkers6":
        rf, cf = move[0]
        piece = int(nxt[rf, cf])
        nxt[rf, cf] = np.int8(0)
        for i in range(len(move) - 1):
            r0, c0 = move[i]
            r1, c1 = move[i + 1]
            if abs(r1 - r0) == 2:
                nxt[(r0 + r1) // 2, (c0 + c1) // 2] = np.int8(0)
        rt, ct = move[-1]
        if abs(piece) == 1 and ((player == 1 and rt == 0) or (player == -1 and rt == 5)):
            piece = 2 * player
        nxt[rt, ct] = np.int8(piece)
        opp = -player
        if not legal_moves("checkers6", nxt, opp):
            return nxt, opp, True, player
        if next_ply >= limit:
            # Gewichtetes Material als Tiebreak bei Rundenlimit (Dame = 3, Stein = 1)
            mat = 0
            for r, c in CHECKERS_DARK_SQUARES:
                v = int(nxt[r, c])
                if v == 1:
                    mat += 1
                elif v == 2:
                    mat += 3
                elif v == -1:
                    mat -= 1
                elif v == -2:
                    mat -= 3
            return nxt, opp, True, (1 if mat > 0 else (-1 if mat < 0 else 0))
        return nxt, opp, False, 0

    raise ValueError(f"Unknown game {game_name!r}")


def build_opening_suite(game_name: str) -> list[tuple[np.ndarray, int]]:
    """Erzeugt 10 deterministische Eröffnungen pro Spiel (für symmetrische Farbspiele)."""
    if game_name == "tictactoe":
        openings: list[tuple[np.ndarray, int]] = [(initial_board(game_name), 1)]
        for r in range(3):
            for c in range(3):
                b = initial_board(game_name)
                b[r, c] = np.int8(1)
                openings.append((b, -1))
        return openings

    rng = np.random.default_rng(2026)
    seen: set[bytes] = set()
    b0 = initial_board(game_name)
    seen.add(b0.tobytes())
    openings = [(b0, 1)]

    if game_name in ("breakthrough5", "checkers6"):
        while len(openings) < 10:
            b = initial_board(game_name)
            m1 = legal_moves(game_name, b, 1)
            b, p, _, _ = apply_move(game_name, b, 1, m1[int(rng.integers(0, len(m1)))], 0)
            m2 = legal_moves(game_name, b, p)
            b, p, _, _ = apply_move(game_name, b, p, m2[int(rng.integers(0, len(m2)))], 1)
            key = b.tobytes()
            if key not in seen:
                seen.add(key)
                openings.append((b, p))
        return openings

    if game_name == "capture_go5":
        # Vermeide triviale Rand-/1-Freiheit-Eröffnungen: nutze innere 3x3-Felder für 2-Ply-Starts
        while len(openings) < 10:
            r1, c1 = int(rng.integers(1, 4)), int(rng.integers(1, 4))
            r2, c2 = int(rng.integers(1, 4)), int(rng.integers(1, 4))
            if (r1, c1) == (r2, c2):
                continue
            b = initial_board(game_name)
            b[r1, c1] = np.int8(1)
            b[r2, c2] = np.int8(-1)
            _, l1 = _group_info_mask(b, r1, c1)
            _, l2 = _group_info_mask(b, r2, c2)
            if l1.bit_count() >= 2 and l2.bit_count() >= 2:
                key = b.tobytes()
                if key not in seen:
                    seen.add(key)
                    openings.append((b, 1))
        return openings

    raise ValueError(f"Unknown game {game_name!r}")


def _static_eval(game_name: str, board: np.ndarray, player: int) -> float:
    """Statische Stellungsbewertung aus Sicht von `player`."""
    if game_name == "tictactoe":
        w = _ttt_winner(board)
        if w != 0:
            return 10000.0 if w == player else -10000.0
        score = 0.0
        if board[1, 1] == player:
            score += 3.0
        elif board[1, 1] == -player:
            score -= 3.0
        lines = [
            ((0, 0), (0, 1), (0, 2)),
            ((1, 0), (1, 1), (1, 2)),
            ((2, 0), (2, 1), (2, 2)),
            ((0, 0), (1, 0), (2, 0)),
            ((0, 1), (1, 1), (2, 1)),
            ((0, 2), (1, 2), (2, 2)),
            ((0, 0), (1, 1), (2, 2)),
            ((0, 2), (1, 1), (2, 0)),
        ]
        for line in lines:
            vals = [int(board[r, c]) * player for r, c in line]
            own_c = vals.count(1)
            opp_c = vals.count(-1)
            if opp_c == 0 and own_c > 0:
                score += 10.0 if own_c == 2 else 1.0
            elif own_c == 0 and opp_c > 0:
                score -= 12.0 if opp_c == 2 else 1.0
        return score

    if game_name == "breakthrough5":
        canon = canonical_view("breakthrough5", board, player)
        own_r, _ = np.where(canon == 1)
        opp_r, _ = np.where(canon == -1)
        if opp_r.size == 0 or (own_r.size > 0 and int(np.min(own_r)) == 0):
            return 10000.0
        if own_r.size == 0 or (opp_r.size > 0 and int(np.max(opp_r)) == 4):
            return -10000.0
        adv_own = 4 - own_r
        adv_opp = opp_r
        return float(
            12 * (own_r.size - opp_r.size)
            + 4 * (int(np.max(adv_own)) - int(np.max(adv_opp)))
            + (int(np.sum(adv_own)) - int(np.sum(adv_opp)))
        )

    if game_name == "capture_go5":
        seen = 0
        own_libs_sum = 0
        opp_libs_sum = 0
        own_atari = 0
        opp_atari = 0
        center_bonus = 0.0
        for r in range(5):
            for c in range(5):
                val = int(board[r, c])
                if val == 0:
                    continue
                idx = r * 5 + c
                if seen & (1 << idx):
                    continue
                stones, libs = _group_info_mask(board, r, c)
                seen |= stones
                n_libs = libs.bit_count()
                if val == player:
                    own_libs_sum += n_libs
                    if n_libs == 1:
                        own_atari += 1
                    center_bonus += 2.0 - 0.5 * (abs(r - 2) + abs(c - 2))
                else:
                    opp_libs_sum += n_libs
                    if n_libs == 1:
                        opp_atari += 1
                    center_bonus -= 2.0 - 0.5 * (abs(r - 2) + abs(c - 2))
        return float(
            40 * (opp_atari - own_atari)
            + 3 * (own_libs_sum - opp_libs_sum)
            + center_bonus
        )

    if game_name == "checkers6":
        canon = canonical_view("checkers6", board, player)
        own_cnt = 0
        opp_cnt = 0
        score = 0.0
        for r, c in CHECKERS_DARK_SQUARES:
            v = int(canon[r, c])
            if v == 0:
                continue
            in_center = 1 <= r <= 4 and 1 <= c <= 4
            if v > 0:
                own_cnt += 1
                score += 300.0 if v == 2 else (100.0 + 6.0 * (5 - r))
                if r == 5:
                    score += 12.0
                if in_center:
                    score += 6.0
            else:
                opp_cnt += 1
                score -= 300.0 if v == -2 else (100.0 + 6.0 * r)
                if r == 0:
                    score -= 12.0
                if in_center:
                    score -= 6.0
        if own_cnt == 0:
            return -10000.0
        if opp_cnt == 0:
            return 10000.0
        return score

    raise ValueError(f"Unknown game {game_name!r}")


class ReferenceBot(Protocol):
    """Protokoll für kalibrierte Referenz-Gegner."""

    def select_move(
        self,
        game_name: str,
        board: np.ndarray,
        player: int,
        rng: np.random.Generator,
    ) -> tuple[int, ...]: ...


class RandomBot:
    """Wählt gleichverteilt einen legalen Zug."""

    def select_move(
        self,
        game_name: str,
        board: np.ndarray,
        player: int,
        rng: np.random.Generator,
    ) -> tuple[int, ...]:
        moves = legal_moves(game_name, board, player)
        return moves[int(rng.integers(0, len(moves)))]


class HeuristicBot:
    """1-Ply-Lookahead über die statische Spiel-Heuristik (+ unmittelbare Taktik)."""

    def select_move(
        self,
        game_name: str,
        board: np.ndarray,
        player: int,
        rng: np.random.Generator,
    ) -> tuple[int, ...]:
        moves = legal_moves(game_name, board, player)
        if game_name == "tictactoe":
            for mv in moves:
                nxt, _, done, w = apply_move(game_name, board, player, mv, 0)
                if done and w == player:
                    return mv
            for mv in moves:
                tmp = board.copy()
                tmp[mv[0], mv[1]] = np.int8(-player)
                if _ttt_winner(tmp) == -player:
                    return mv
            if (1, 1) in moves:
                return (1, 1)
            for corner in ((0, 0), (0, 2), (2, 0), (2, 2)):
                if corner in moves:
                    return corner
            return moves[0]

        best_val = -1e18
        best_moves: list[tuple[int, ...]] = []
        for mv in moves:
            nxt, _, done, w = apply_move(game_name, board, player, mv, 0)
            if done:
                val = 10000.0 if w == player else (-10000.0 if w == -player else 0.0)
            else:
                val = _static_eval(game_name, nxt, player)
                if game_name == "capture_go5":
                    _, own_libs = _group_info_mask(nxt, mv[0], mv[1])
                    if own_libs.bit_count() == 1:
                        val -= 5000.0
            if val > best_val + 1e-9:
                best_val = val
                best_moves = [mv]
            elif abs(val - best_val) <= 1e-9:
                best_moves.append(mv)
        return best_moves[int(rng.integers(0, len(best_moves)))]


class AlphaBetaBot:
    """Negamax mit Alpha-Beta-Pruning und Move-Ordering bis Suchtiefe `depth`."""

    def __init__(self, depth: int = 2) -> None:
        self.depth = int(depth)

    def _ordered_moves(
        self, game_name: str, board: np.ndarray, player: int, ply_cap: int = 12
    ) -> list[tuple[tuple[int, ...], np.ndarray, bool, int, float]]:
        moves = legal_moves(game_name, board, player)
        scored: list[tuple[float, tuple[int, ...], np.ndarray, bool, int]] = []
        for mv in moves:
            nxt, _, done, w = apply_move(game_name, board, player, mv, 0)
            if done:
                val = 10000.0 if w == player else (-10000.0 if w == -player else 0.0)
            else:
                val = _static_eval(game_name, nxt, player)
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
            return -10000.0

        best = -1e18
        for _, nxt, done, w, static_val in ordered:
            if done:
                score = (
                    10000.0 + depth
                    if w == player
                    else (-10000.0 - depth if w == -player else 0.0)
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
                    10000.0 + self.depth
                    if w == player
                    else (-10000.0 - self.depth if w == -player else 0.0)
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


class PerfectTicTacToeBot:
    """Exakter memoisierten Negamax-Löser für 3x3 Tic-Tac-Toe (unbesiegbar)."""

    def __init__(self) -> None:
        self._cache: dict[tuple[bytes, int], tuple[int, tuple[int, ...]]] = {}

    def _solve(
        self, board: np.ndarray, player: int, depth: int = 0
    ) -> tuple[int, tuple[int, ...]]:
        key = (board.tobytes(), int(player))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        moves = legal_moves("tictactoe", board, player)
        best_score = -1000
        best_mv = moves[0]
        for mv in moves:
            nxt, _, done, w = apply_move("tictactoe", board, player, mv, 0)
            if done:
                if w == player:
                    sc = 100 - depth
                elif w == 0:
                    sc = 0
                else:
                    sc = -100 + depth
            else:
                opp_sc, _ = self._solve(nxt, -player, depth + 1)
                sc = -opp_sc
            if sc > best_score:
                best_score = sc
                best_mv = mv
        self._cache[key] = (best_score, best_mv)
        return best_score, best_mv

    def select_move(
        self,
        game_name: str,
        board: np.ndarray,
        player: int,
        rng: np.random.Generator,
    ) -> tuple[int, ...]:
        if game_name != "tictactoe":
            raise ValueError("PerfectTicTacToeBot only supports tictactoe")
        _, mv = self._solve(board, player, 0)
        return mv


def get_reference_bots(game_name: str) -> dict[str, ReferenceBot]:
    """Liefert die kalibrierten Referenz-Gegner je Spielstufe."""
    if game_name == "tictactoe":
        return {
            "random": RandomBot(),
            "heuristic": HeuristicBot(),
            "alphabeta_d2": AlphaBetaBot(depth=2),
            "perfect": PerfectTicTacToeBot(),
        }
    if game_name in ("breakthrough5", "capture_go5"):
        return {
            "random": RandomBot(),
            "heuristic": HeuristicBot(),
            "alphabeta_d2": AlphaBetaBot(depth=2),
            "alphabeta_d3": AlphaBetaBot(depth=3),
        }
    if game_name == "checkers6":
        return {
            "random": RandomBot(),
            "heuristic": HeuristicBot(),
            "alphabeta_d2": AlphaBetaBot(depth=2),
            "alphabeta_d4": AlphaBetaBot(depth=4),
        }
    raise ValueError(f"Unknown game {game_name!r}")


def compute_elo_ratings(
    points: np.ndarray,
    games: np.ndarray,
    anchor_idx: int = 0,
    anchor_elo: float = 1000.0,
    iters: int = 300,
) -> np.ndarray:
    """Berechnet Bradley-Terry-Elo-Werte via Minorization-Maximization mit Bayes-Prior."""
    pts = np.asarray(points, dtype=np.float64)
    gms = np.asarray(games, dtype=np.float64)
    n = pts.shape[0]
    if pts.shape != (n, n) or gms.shape != (n, n):
        raise ValueError(f"Expected square matrices, got {pts.shape} and {gms.shape}")

    has_played = gms > 0.0
    np.fill_diagonal(has_played, False)
    p_eff = np.where(has_played, pts + 0.25, 0.0)
    g_eff = np.where(has_played, gms + 0.50, 0.0)

    gamma = np.ones(n, dtype=np.float64)
    for _ in range(iters):
        new_gamma = np.empty(n, dtype=np.float64)
        for i in range(n):
            w_i = float(np.sum(p_eff[i]))
            if w_i <= 0.0:
                new_gamma[i] = gamma[i]
                continue
            mask_j = g_eff[i] > 0.0
            denom = float(np.sum(g_eff[i, mask_j] / (gamma[i] + gamma[mask_j])))
            new_gamma[i] = w_i / max(denom, 1e-12)
        log_mean = float(np.mean(np.log(np.maximum(new_gamma, 1e-12))))
        gamma = new_gamma / np.exp(log_mean)

    elo = 400.0 * np.log10(np.maximum(gamma, 1e-12))
    elo = elo + (float(anchor_elo) - float(elo[anchor_idx]))
    return elo
