"""Experiment 39 (K2.1): Groessenbeschraenkte Bit-Entscheidungsbaum- & ROBDD-Synthese auf freien K2-Codes.

Synthetisiert kompakte binaere Bit-Entscheidungsbaeume (<= 16 bzw. <= 32 innere Knoten) aus den
NetResearch-K2.0-Tupeln (`k2_k20_b16_tuples.csv` und `k2_k20_b8_tuples.csv`), kompiliert sie
bit-exakt in 12-Bit `Ring1D(4)` ProveNet-Genome sowie freestanding Bare-Metal C99, beweist formal
4 Theoreme ueber alle 65.536 Codes (inkl. exakter Bit-Traeger-Invarianz) und exportiert die
65.536-Zeilen Wahrheitstabellen (`k2_T_tiny_b16.csv`, `k2_T_small_b16.csv`, `k2_T_tiny_b8.csv`,
`k2_T_small_b8.csv`).
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.isa import Op, Src, encode_instruction
from src.netresearch_ka import (
    _Ring4Builder,
    evaluate_ka_provenet_all_65536,
    export_ka_c99_and_verify,
    export_ka_truth_table_csv,
)
from src.prove import AIGManager, BV16, ProofResult, prove_always_true, unroll_stack_symbolic
from src.topology import Ring1D


K2_NUM_ACTIONS = 9


@dataclass(frozen=True)
class K2TreeLeaf:
    """Blatt eines binaeren Bit-Entscheidungsbaums mit Zielaktion `0..8`."""

    action: int


@dataclass(frozen=True)
class K2TreeBranch:
    """Innerer Bit-Test-Knoten: verzweigt auf Bit `bit` (`0` -> `lo`, `1` -> `hi`)."""

    bit: int
    lo: K2TreeNode
    hi: K2TreeNode


K2TreeNode = K2TreeLeaf | K2TreeBranch


@dataclass
class K2CodeHistogram:
    """Gewichtetes Aktionshistogramm ueber eindeutige Codes `u_codes`."""

    n_bits: int
    u_codes: np.ndarray
    u_counts: np.ndarray
    u_totals: np.ndarray
    u_best_act: np.ndarray
    u_counts_s0: np.ndarray
    u_counts_s1: np.ndarray
    u_counts_cv0: np.ndarray
    u_counts_cv1: np.ndarray
    lut_ceiling_overall: float
    lut_ceiling_side0: float
    lut_ceiling_side1: float
    source_masks: dict[str, np.ndarray]


@dataclass
class K2TuplesDataset:
    """Eingelesener NetResearch-K2.0-Tupeldatensatz mit Code-Histogramm."""

    name: str
    n_bits: int
    total_rows: int
    unique_codes: int
    codes: np.ndarray
    d_actions: np.ndarray
    sides: np.ndarray
    seeds: np.ndarray
    sources: list[str]
    hist: K2CodeHistogram


def load_k2_tuples_csv(path: Path, n_bits: int | None = None) -> K2TuplesDataset:
    """Laedt eine NetResearch `k2_k20_b*_tuples.csv`-Datei und baut das Code-Histogramm."""
    p = Path(path)
    codes_l: list[int] = []
    acts_l: list[int] = []
    sides_l: list[int] = []
    seeds_l: list[int] = []
    sources_l: list[str] = []

    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            codes_l.append(int(row["code"]))
            acts_l.append(int(row["d_action"]))
            sides_l.append(int(row["side"]))
            seeds_l.append(int(row["seed"]))
            sources_l.append(str(row["source"]))

    codes = np.asarray(codes_l, dtype=np.int32)
    d_actions = np.asarray(acts_l, dtype=np.int32)
    sides = np.asarray(sides_l, dtype=np.int32)
    seeds = np.asarray(seeds_l, dtype=np.int32)

    if n_bits is None:
        max_code = int(codes.max()) if codes.size else 0
        inferred_bits = 8 if max_code < 256 and ("b8" in p.name or max_code <= 255) else 16
        # Bei echten b16-Daten liegen viele Codes >= 256 vor; bei b8 bleiben Bits 8..15 Null.
        n_bits = 8 if (codes >> 8).max() == 0 else inferred_bits

    hist = build_k2_code_histogram(
        codes=codes,
        d_actions=d_actions,
        sides=sides,
        seeds=seeds,
        n_bits=n_bits,
        sources=sources_l,
    )
    return K2TuplesDataset(
        name=p.stem,
        n_bits=n_bits,
        total_rows=int(codes.size),
        unique_codes=int(hist.u_codes.size),
        codes=codes,
        d_actions=d_actions,
        sides=sides,
        seeds=seeds,
        sources=sources_l,
        hist=hist,
    )


def build_k2_code_histogram(
    codes: np.ndarray,
    d_actions: np.ndarray,
    sides: np.ndarray,
    seeds: np.ndarray,
    n_bits: int,
    sources: list[str] | None = None,
) -> K2CodeHistogram:
    """Aggregiert `(code, d_action)`-Tupel nach eindeutigen Codes, Seiten (`0/1`) und Seeds."""
    codes_i = np.asarray(codes, dtype=np.int32)
    acts_i = np.asarray(d_actions, dtype=np.int32)
    sides_i = np.asarray(sides, dtype=np.int32)
    seeds_i = np.asarray(seeds, dtype=np.int32)

    if codes_i.size == 0:
        raise ValueError("Dataset must not be empty")
    if np.any(acts_i < 0) or np.any(acts_i >= K2_NUM_ACTIONS):
        raise ValueError("d_action values must be in 0..8")
    if n_bits not in (8, 16):
        raise ValueError(f"n_bits must be 8 or 16, got {n_bits}")

    u_codes, inv = np.unique(codes_i, return_inverse=True)
    num_u = int(u_codes.size)

    u_counts = np.zeros((num_u, K2_NUM_ACTIONS), dtype=np.int64)
    u_counts_s0 = np.zeros((num_u, K2_NUM_ACTIONS), dtype=np.int64)
    u_counts_s1 = np.zeros((num_u, K2_NUM_ACTIONS), dtype=np.int64)
    u_counts_cv0 = np.zeros((num_u, K2_NUM_ACTIONS), dtype=np.int64)
    u_counts_cv1 = np.zeros((num_u, K2_NUM_ACTIONS), dtype=np.int64)

    np.add.at(u_counts, (inv, acts_i), 1)
    m_s0 = sides_i == 0
    m_s1 = sides_i == 1
    if np.any(m_s0):
        np.add.at(u_counts_s0, (inv[m_s0], acts_i[m_s0]), 1)
    if np.any(m_s1):
        np.add.at(u_counts_s1, (inv[m_s1], acts_i[m_s1]), 1)

    m_cv0 = (seeds_i % 2) == 0
    m_cv1 = ~m_cv0
    if np.any(m_cv0):
        np.add.at(u_counts_cv0, (inv[m_cv0], acts_i[m_cv0]), 1)
    if np.any(m_cv1):
        np.add.at(u_counts_cv1, (inv[m_cv1], acts_i[m_cv1]), 1)

    u_totals = u_counts.sum(axis=1)
    u_best_act = np.argmax(u_counts, axis=1).astype(np.uint8)

    tot_all = int(u_counts.sum())
    tot_s0 = int(u_counts_s0.sum())
    tot_s1 = int(u_counts_s1.sum())
    lut_overall = float(u_counts.max(axis=1).sum() / tot_all) if tot_all else 0.0
    lut_s0 = float(u_counts_s0.max(axis=1).sum() / tot_s0) if tot_s0 else 0.0
    lut_s1 = float(u_counts_s1.max(axis=1).sum() / tot_s1) if tot_s1 else 0.0

    source_masks: dict[str, np.ndarray] = {}
    if sources is not None:
        src_arr = np.asarray(sources)
        for src_name in sorted(set(sources)):
            source_masks[src_name] = src_arr == src_name

    return K2CodeHistogram(
        n_bits=n_bits,
        u_codes=u_codes.astype(np.int32),
        u_counts=u_counts,
        u_totals=u_totals,
        u_best_act=u_best_act,
        u_counts_s0=u_counts_s0,
        u_counts_s1=u_counts_s1,
        u_counts_cv0=u_counts_cv0,
        u_counts_cv1=u_counts_cv1,
        lut_ceiling_overall=lut_overall,
        lut_ceiling_side0=lut_s0,
        lut_ceiling_side1=lut_s1,
        source_masks=source_masks,
    )


def eval_k2_tree(node: K2TreeNode, code: int) -> int:
    """Wertet einen Bit-Entscheidungsbaum fuer einen einzelnen Integer-Code aus."""
    cur = node
    c = int(code)
    while isinstance(cur, K2TreeBranch):
        cur = cur.hi if ((c >> cur.bit) & 1) else cur.lo
    return int(cur.action)


def eval_k2_tree_array(node: K2TreeNode, codes: np.ndarray) -> np.ndarray:
    """Wertet einen Bit-Entscheidungsbaum vektorisiert ueber ein Code-Array aus."""
    arr = np.asarray(codes, dtype=np.int32)
    if isinstance(node, K2TreeLeaf):
        return np.full(arr.shape, node.action, dtype=np.uint8)
    bit_vals = (arr >> node.bit) & 1
    out = np.empty(arr.shape, dtype=np.uint8)
    m_hi = bit_vals == 1
    m_lo = ~m_hi
    if np.any(m_lo):
        out[m_lo] = eval_k2_tree_array(node.lo, arr[m_lo])
    if np.any(m_hi):
        out[m_hi] = eval_k2_tree_array(node.hi, arr[m_hi])
    return out


def count_k2_tree_nodes(node: K2TreeNode) -> int:
    """Zaehlt die inneren Bit-Test-Knoten eines Entscheidungsbaums."""
    if isinstance(node, K2TreeLeaf):
        return 0
    return 1 + count_k2_tree_nodes(node.lo) + count_k2_tree_nodes(node.hi)


def count_k2_tree_leaves(node: K2TreeNode) -> int:
    """Zaehlt die Blaetter eines Entscheidungsbaums."""
    if isinstance(node, K2TreeLeaf):
        return 1
    return count_k2_tree_leaves(node.lo) + count_k2_tree_leaves(node.hi)


def k2_tree_depth(node: K2TreeNode) -> int:
    """Maximale Bit-Test-Tiefe eines Entscheidungsbaums."""
    if isinstance(node, K2TreeLeaf):
        return 0
    return 1 + max(k2_tree_depth(node.lo), k2_tree_depth(node.hi))


def k2_tree_support_bits(node: K2TreeNode) -> tuple[int, ...]:
    """Gibt die sortierte Menge aller in `node` getesteten Bit-Indizes zurueck."""
    bits: set[int] = set()

    def _walk(cur: K2TreeNode) -> None:
        if isinstance(cur, K2TreeBranch):
            bits.add(int(cur.bit))
            _walk(cur.lo)
            _walk(cur.hi)

    _walk(node)
    return tuple(sorted(bits))


def prune_redundant_k2_tree(node: K2TreeNode) -> K2TreeNode:
    """Kollabiert redundante Verzweigungen, deren beide Teilbaeume identisch sind."""
    if isinstance(node, K2TreeLeaf):
        return node
    lo = prune_redundant_k2_tree(node.lo)
    hi = prune_redundant_k2_tree(node.hi)
    if lo == hi:
        return lo
    return K2TreeBranch(node.bit, lo, hi)


def count_k2_robdd_nodes(node: K2TreeNode, n_bits: int = 16) -> int:
    """Zaehlt die reduzierten geordneten BDD-Knoten (ROBDD) der Baumfunktion ueber `2^n_bits`."""
    support = k2_tree_support_bits(node)
    if not support:
        return 0
    table = eval_k2_tree_array(node, np.arange(1 << n_bits, dtype=np.int32))
    order = list(support)

    unique: dict[tuple[int, int, int], int] = {}
    terminals: dict[int, int] = {}

    def _term(act: int) -> int:
        tid = terminals.get(act)
        if tid is None:
            tid = -(act + 1)
            terminals[act] = tid
        return tid

    def _build(level: int, mask: int, pat: int) -> int:
        if level == len(order):
            return _term(int(table[pat]))
        bit = order[level]
        lo_id = _build(level + 1, mask | (1 << bit), pat)
        hi_id = _build(level + 1, mask | (1 << bit), pat | (1 << bit))
        if lo_id == hi_id:
            return lo_id
        key = (bit, lo_id, hi_id)
        existing = unique.get(key)
        if existing is None:
            existing = len(unique) + 1
            unique[key] = existing
        return existing

    _build(0, 0, 0)
    return len(unique)


def extract_k2_leaf_rules(node: K2TreeNode) -> list[tuple[int, int, int]]:
    """Extrahiert disjunkte `(mask, pat, action)`-Blattregeln ueber ganz `0..65535`."""
    rules: list[tuple[int, int, int]] = []

    def _walk(cur: K2TreeNode, mask: int, pat: int) -> None:
        if isinstance(cur, K2TreeLeaf):
            rules.append((mask & 0xFFFF, pat & 0xFFFF, int(cur.action)))
            return
        bbit = 1 << cur.bit
        _walk(cur.lo, mask | bbit, pat)
        _walk(cur.hi, mask | bbit, pat | bbit)

    _walk(node, 0, 0)
    return rules


def tree_packed_rom_bytes(internal_nodes: int) -> int:
    """Kompakte Tree-ROM-Groesse (2 B je innerem Bit/Child-Knoten + 1 B je Blatt)."""
    n_int = int(internal_nodes)
    n_leaf = n_int + 1
    return 2 * n_int + n_leaf


def _score_counts(counts_1d: np.ndarray, criterion: str) -> float:
    tot = float(counts_1d.sum())
    if tot <= 0.0:
        return 0.0
    if criterion == "gini":
        p = counts_1d / tot
        return float(tot * (1.0 - float(np.sum(p * p))))
    if criterion == "entropy":
        p = counts_1d / tot
        nz = p[p > 0.0]
        return float(tot * (-float(np.sum(nz * np.log2(nz)))))
    # misclass / l1
    return float(tot - float(counts_1d.max()))


def _best_split_on_subset(
    u_codes: np.ndarray,
    u_counts: np.ndarray,
    subset_idx: np.ndarray,
    available_bits: tuple[int, ...],
    criterion: str,
    lookahead_depth: int = 0,
) -> tuple[int, float, np.ndarray, np.ndarray] | None:
    """Findet das beste Split-Bit auf `subset_idx`; optional mit 1-Schritt-Lookahead."""
    if subset_idx.size <= 1 or not available_bits:
        return None
    sub_counts = u_counts[subset_idx]
    tot_counts = sub_counts.sum(axis=0)
    if int(np.count_nonzero(tot_counts)) <= 1:
        return None

    sub_codes = u_codes[subset_idx]
    parent_imp = _score_counts(tot_counts, criterion)
    parent_err = float(tot_counts.sum() - tot_counts.max())

    # Schnelle Bewertung ueber alle verfuegbaren Bits
    candidates: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    for bit in available_bits:
        is_hi = ((sub_codes >> bit) & 1) == 1
        n_hi = int(np.count_nonzero(is_hi))
        if n_hi == 0 or n_hi == int(sub_codes.size):
            continue
        hi_c = sub_counts[is_hi].sum(axis=0)
        lo_c = tot_counts - hi_c
        if criterion == "lookahead1":
            gain = parent_err - float((lo_c.sum() - lo_c.max()) + (hi_c.sum() - hi_c.max()))
            imp_tie = parent_imp - (_score_counts(lo_c, "gini") + _score_counts(hi_c, "gini"))
            score = gain * 1e6 + imp_tie
        else:
            score = parent_imp - (_score_counts(lo_c, criterion) + _score_counts(hi_c, criterion))
        candidates.append((score, bit, subset_idx[~is_hi], subset_idx[is_hi]))

    if not candidates:
        return None

    if lookahead_depth <= 0:
        candidates.sort(key=lambda x: (-x[0], x[1]))
        best_score, best_bit, lo_idx, hi_idx = candidates[0]
        if best_score <= 0.0:
            # Fallback: zumindest Fehlerrate oder Gini-Tiebreak pruefen
            pass
        return best_bit, float(best_score), lo_idx, hi_idx

    # Lookahead Tiefe 1: prueft fuer die Top-8 Gini-Bits das erreichbare 2-Ebenen-Correct-Gain
    gini_ranked: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    p_gini = _score_counts(tot_counts, "gini")
    for _, bit, lo_idx, hi_idx in candidates:
        lo_c = u_counts[lo_idx].sum(axis=0)
        hi_c = tot_counts - lo_c
        g = p_gini - (_score_counts(lo_c, "gini") + _score_counts(hi_c, "gini"))
        gini_ranked.append((g, bit, lo_idx, hi_idx))
    gini_ranked.sort(key=lambda x: (-x[0], x[1]))
    top_cands = gini_ranked[: min(8, len(gini_ranked))]

    best_la_score = -1e18
    best_tuple: tuple[int, float, np.ndarray, np.ndarray] | None = None
    for gini_g, bit, lo_idx, hi_idx in top_cands:
        rem_bits = tuple(b for b in available_bits if b != bit)
        lo_best = _best_1split_correct(u_codes, u_counts, lo_idx, rem_bits)
        hi_best = _best_1split_correct(u_codes, u_counts, hi_idx, rem_bits)
        base_correct = float(tot_counts.max())
        gain_corr = (lo_best + hi_best) - base_correct
        score = gain_corr * 1e6 + gini_g
        if score > best_la_score:
            best_la_score = score
            best_tuple = (bit, float(score), lo_idx, hi_idx)

    return best_tuple


def _best_1split_correct(
    u_codes: np.ndarray,
    u_counts: np.ndarray,
    subset_idx: np.ndarray,
    available_bits: tuple[int, ...],
) -> float:
    """Maximale Trefferzahl eines Teilsets nach hoechstens 1 weiteren Bit-Split."""
    sub_c = u_counts[subset_idx]
    tot_c = sub_c.sum(axis=0)
    best = float(tot_c.max())
    if subset_idx.size <= 1 or not available_bits or int(np.count_nonzero(tot_c)) <= 1:
        return best
    sub_codes = u_codes[subset_idx]
    for bit in available_bits:
        is_hi = ((sub_codes >> bit) & 1) == 1
        if not np.any(is_hi) or np.all(is_hi):
            continue
        hi_c = sub_c[is_hi].sum(axis=0)
        lo_c = tot_c - hi_c
        corr = float(lo_c.max() + hi_c.max())
        if corr > best:
            best = corr
    return best


@dataclass
class _ExpandNode:
    """Hilfsknoten beim Best-First Aufbau des Suchbaums."""

    node_id: int
    subset_idx: np.ndarray
    available_bits: tuple[int, ...]
    counts_sum: np.ndarray
    correct_leaf: int
    best_act: int
    split_bit: int | None = None
    lo_child: _ExpandNode | None = None
    hi_child: _ExpandNode | None = None


def _dp_prune_expand_tree(
    root: _ExpandNode,
    max_nodes: int,
) -> tuple[int, K2TreeNode]:
    """Exakte Tree-Knapsack DP: waehlt den optimalen Teilbaum mit <= `max_nodes` Knoten."""
    memo: dict[int, list[tuple[int, K2TreeNode]]] = {}

    def _solve(cur: _ExpandNode) -> list[tuple[int, K2TreeNode]]:
        cached = memo.get(cur.node_id)
        if cached is not None:
            return cached
        leaf_entry = (cur.correct_leaf, K2TreeLeaf(cur.best_act))
        if cur.lo_child is None or cur.hi_child is None:
            res = [leaf_entry] * (max_nodes + 1)
            memo[cur.node_id] = res
            return res

        dp_lo = _solve(cur.lo_child)
        dp_hi = _solve(cur.hi_child)
        res_l: list[tuple[int, K2TreeNode]] = [leaf_entry]
        assert cur.split_bit is not None
        for k in range(1, max_nodes + 1):
            best_corr, best_tree = res_l[k - 1]
            rem = k - 1
            for k_lo in range(rem + 1):
                c_lo, t_lo = dp_lo[k_lo]
                c_hi, t_hi = dp_hi[rem - k_lo]
                tot = c_lo + c_hi
                if tot > best_corr:
                    best_corr = tot
                    if t_lo == t_hi:
                        best_tree = t_lo
                    else:
                        best_tree = K2TreeBranch(cur.split_bit, t_lo, t_hi)
            res_l.append((best_corr, best_tree))
        memo[cur.node_id] = res_l
        return res_l

    dp_root = _solve(root)
    return dp_root[max_nodes]


def _build_best_first_and_prune(
    u_codes: np.ndarray,
    u_counts: np.ndarray,
    subset_idx: np.ndarray,
    available_bits: tuple[int, ...],
    max_nodes: int,
    criterion: str,
    lookahead_depth: int,
    pool_multiplier: int = 3,
) -> tuple[int, K2TreeNode]:
    """Baut Best-First-Suchbaum bis zu `max_nodes * pool_multiplier` Knoten und prunt via DP."""
    if max_nodes <= 0 or subset_idx.size == 0:
        tot_c = u_counts[subset_idx].sum(axis=0)
        return int(tot_c.max()), K2TreeLeaf(int(np.argmax(tot_c)))

    tot_c = u_counts[subset_idx].sum(axis=0)
    next_id = 0
    root = _ExpandNode(
        node_id=next_id,
        subset_idx=subset_idx,
        available_bits=available_bits,
        counts_sum=tot_c,
        correct_leaf=int(tot_c.max()),
        best_act=int(np.argmax(tot_c)),
    )
    next_id += 1

    # Kandidaten-Blaetter: (neg_gain, node_id, node, split_bit, lo_idx, hi_idx)
    frontier: list[tuple[float, int, _ExpandNode, int, np.ndarray, np.ndarray]] = []
    sp = _best_split_on_subset(u_codes, u_counts, subset_idx, available_bits, criterion, lookahead_depth)
    if sp is not None:
        frontier.append((-sp[1], root.node_id, root, sp[0], sp[2], sp[3]))

    pool_limit = max(max_nodes * pool_multiplier, max_nodes + 16)
    internal_expanded = 0
    while frontier and internal_expanded < pool_limit:
        frontier.sort(key=lambda x: (x[0], x[1]))
        _, _, node, sbit, lo_idx, hi_idx = frontier.pop(0)
        rem_bits = tuple(b for b in node.available_bits if b != sbit)

        lo_c = u_counts[lo_idx].sum(axis=0)
        hi_c = u_counts[hi_idx].sum(axis=0)
        lo_node = _ExpandNode(
            node_id=next_id,
            subset_idx=lo_idx,
            available_bits=rem_bits,
            counts_sum=lo_c,
            correct_leaf=int(lo_c.max()),
            best_act=int(np.argmax(lo_c)),
        )
        next_id += 1
        hi_node = _ExpandNode(
            node_id=next_id,
            subset_idx=hi_idx,
            available_bits=rem_bits,
            counts_sum=hi_c,
            correct_leaf=int(hi_c.max()),
            best_act=int(np.argmax(hi_c)),
        )
        next_id += 1
        node.split_bit = sbit
        node.lo_child = lo_node
        node.hi_child = hi_node
        internal_expanded += 1

        for ch in (lo_node, hi_node):
            ch_sp = _best_split_on_subset(
                u_codes, u_counts, ch.subset_idx, ch.available_bits, criterion, lookahead_depth
            )
            if ch_sp is not None:
                frontier.append((-ch_sp[1], ch.node_id, ch, ch_sp[0], ch_sp[2], ch_sp[3]))

    best_corr, pruned = _dp_prune_expand_tree(root, max_nodes)
    pruned = prune_redundant_k2_tree(pruned)
    return int(best_corr), pruned


def _eval_tree_correct_on_counts(
    node: K2TreeNode,
    u_codes: np.ndarray,
    u_counts: np.ndarray,
    subset_idx: np.ndarray,
) -> int:
    if subset_idx.size == 0:
        return 0
    preds = eval_k2_tree_array(node, u_codes[subset_idx])
    return int(u_counts[subset_idx, preds].sum())


def _refine_subtrees_cegis(
    node: K2TreeNode,
    u_codes: np.ndarray,
    u_counts: np.ndarray,
    subset_idx: np.ndarray,
    available_bits: tuple[int, ...],
) -> K2TreeNode:
    """1-Pass Bottom-Up Subtree-CEGIS: ersetzt Teilbaeume durch strikt bessere Varianten."""
    if isinstance(node, K2TreeLeaf) or subset_idx.size == 0:
        if subset_idx.size > 0:
            tot_c = u_counts[subset_idx].sum(axis=0)
            return K2TreeLeaf(int(np.argmax(tot_c)))
        return node

    sub_codes = u_codes[subset_idx]
    is_hi = ((sub_codes >> node.bit) & 1) == 1
    rem_bits = tuple(b for b in available_bits if b != node.bit)
    lo_ref = _refine_subtrees_cegis(node.lo, u_codes, u_counts, subset_idx[~is_hi], rem_bits)
    hi_ref = _refine_subtrees_cegis(node.hi, u_codes, u_counts, subset_idx[is_hi], rem_bits)
    cur = prune_redundant_k2_tree(K2TreeBranch(node.bit, lo_ref, hi_ref))

    sub_budget = count_k2_tree_nodes(cur)
    if 1 <= sub_budget <= 8:
        cur_corr = _eval_tree_correct_on_counts(cur, u_codes, u_counts, subset_idx)
        best_corr = cur_corr
        best_tree = cur
        for crit, la in (("gini", 1), ("entropy", 1), ("lookahead1", 0), ("misclass", 0)):
            cand_corr, cand_tree = _build_best_first_and_prune(
                u_codes=u_codes,
                u_counts=u_counts,
                subset_idx=subset_idx,
                available_bits=available_bits,
                max_nodes=sub_budget,
                criterion=crit,
                lookahead_depth=la,
                pool_multiplier=4,
            )
            if cand_corr > best_corr:
                best_corr = cand_corr
                best_tree = cand_tree
        return prune_redundant_k2_tree(best_tree)
    return cur


def synthesize_k2_bit_tree(
    u_codes: np.ndarray,
    u_counts: np.ndarray,
    max_nodes: int,
    n_bits: int,
) -> tuple[K2TreeNode, dict[str, Any]]:
    """Synthetisiert einen größenbeschränkten Bit-Entscheidungsbaum (`<= max_nodes` innere Knoten)."""
    t0 = time.perf_counter()
    avail_bits = tuple(range(n_bits))
    all_idx = np.arange(u_codes.size, dtype=np.int32)

    candidates: list[tuple[int, int, K2TreeNode, str]] = []
    specs = [
        ("gini_la1", "gini", 1, 3),
        ("entropy_la1", "entropy", 1, 3),
        ("gini_greedy", "gini", 0, 4),
        ("entropy_greedy", "entropy", 0, 4),
        ("misclass_greedy", "misclass", 0, 4),
        ("lookahead1", "lookahead1", 0, 3),
    ]
    for label, crit, la, mult in specs:
        corr, tree = _build_best_first_and_prune(
            u_codes=u_codes,
            u_counts=u_counts,
            subset_idx=all_idx,
            available_bits=avail_bits,
            max_nodes=max_nodes,
            criterion=crit,
            lookahead_depth=la,
            pool_multiplier=mult,
        )
        candidates.append((corr, -count_k2_tree_nodes(tree), tree, label))

    candidates.sort(key=lambda x: (-x[0], -x[1]))
    best_corr, _, best_tree, best_label = candidates[0]

    # Bottom-up Subtree-CEGIS Verfeinerung
    refined = _refine_subtrees_cegis(best_tree, u_codes, u_counts, all_idx, avail_bits)
    if count_k2_tree_nodes(refined) <= max_nodes:
        ref_corr = _eval_tree_correct_on_counts(refined, u_codes, u_counts, all_idx)
        if ref_corr >= best_corr:
            best_tree = refined
            best_corr = ref_corr

    total_weight = int(u_counts.sum())
    info = {
        "criterion": best_label,
        "correct_train": int(best_corr),
        "total_train": total_weight,
        "train_acc": float(best_corr / total_weight) if total_weight else 0.0,
        "internal_nodes": int(count_k2_tree_nodes(best_tree)),
        "leaves": int(count_k2_tree_leaves(best_tree)),
        "depth": int(k2_tree_depth(best_tree)),
        "support_bits": list(k2_tree_support_bits(best_tree)),
        "robdd_nodes": int(count_k2_robdd_nodes(best_tree, n_bits=16)),
        "tree_rom_bytes": int(tree_packed_rom_bytes(count_k2_tree_nodes(best_tree))),
        "synthesis_time_sec": float(time.perf_counter() - t0),
    }
    return best_tree, info


def compile_k2_tree_to_provenet_genome(
    tree: K2TreeNode,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Kompiliert jeden Bit-Entscheidungsbaum bit-exakt in ein 12-Bit `Ring1D(4)` ProveNet-Genom.

    Registerbelegung im Ring (`_Ring4Builder`):
    - `c0`: laufende Aktion (initialisiert auf `default_act`)
    - `c1`: Scratch fuer Maske, Pattern und Zielaktion
    - `c2`: Konstante `1` (fuer schnelle Binaerkonstanten + Vergleiche)
    - `c3`: Maskierter Code `code & mask` sowie Match-Flag `{0, 1}`
    """
    rules = extract_k2_leaf_rules(tree)
    # Waehle Standard-Aktion so, dass moeglichst teure/haeufige Blaetter uebersprungen werden.
    act_scores: Counter[int] = Counter()
    for mask, pat, act in rules:
        # Grobe Tick-Schaetzung: Popcount/Bitlength von mask, pat, act + Blattgewicht
        cost_est = max(1, mask.bit_length()) + max(1, pat.bit_length()) + max(1, act.bit_length())
        act_scores[act] += cost_est
    default_act = int(act_scores.most_common(1)[0][0]) if act_scores else 0

    b = _Ring4Builder()
    # Tick 0: c2 = 1
    b.tick(w2=encode_instruction(Op.SET_ONE))
    if default_act != 0:
        b.emit_build_const_c1_using_c2_one(default_act)
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))

    emitted_rules = 0
    for mask, pat, act in rules:
        if act == default_act:
            continue
        emitted_rules += 1
        # 1) c1 = mask (c2 == 1)
        b.emit_build_const_c1_using_c2_one(mask)
        # 2) c2 = code & mask
        b.tick(w2=encode_instruction(Op.AND, Src.DOWN, 0, Src.N1, 0))
        # 3) c3 = code & mask, c2 = 1
        b.tick(
            w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        # 4) c1 = pat (c2 == 1)
        b.emit_build_const_c1_using_c2_one(pat)
        # 5) c2 = code & mask (von c3 ueber N0)
        b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))
        # 6) c1.cond = (pat == (code & mask)), c2 = 1
        b.tick(
            w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N0, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        # 7) c1 = act (c2 == 1; c1.cond bleibt unberuehrt)
        b.emit_build_const_c1_using_c2_one(act)
        # 8) c1 = act if match else c0 (c0 über N1)
        b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))
        # 9) c0 = c1 (neues cur_act)
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))

    ticks = len(b.rows)
    genome = np.asarray(b.rows, dtype=np.uint16).T[:, None, :].copy()
    expected = eval_k2_tree_array(tree, np.arange(65536, dtype=np.int32))
    actual = evaluate_ka_provenet_all_65536(genome, ticks)
    mismatches = int(np.count_nonzero(actual != expected))
    if mismatches != 0:
        raise AssertionError(f"ProveNet K2 compiler mismatch on {mismatches}/65536 codes")

    active_words = int(np.count_nonzero(genome[:, :, :ticks]))
    info = {
        "ticks": int(ticks),
        "default_act": default_act,
        "total_leaf_rules": len(rules),
        "emitted_leaf_rules": emitted_rules,
        "active_words": active_words,
        "provenet_rom_bytes": float(1.5 * active_words),
        "compile_mismatches_65536": mismatches,
    }
    return genome, ticks, info


def _bv_tree_spec(mgr: AIGManager, code_bv: BV16, node: K2TreeNode) -> BV16:
    if isinstance(node, K2TreeLeaf):
        return mgr.bv_const(int(node.action))
    lo_bv = _bv_tree_spec(mgr, code_bv, node.lo)
    hi_bv = _bv_tree_spec(mgr, code_bv, node.hi)
    return mgr.bv_mux(code_bv[node.bit], hi_bv, lo_bv)


def select_canonical_prototypes(
    tree: K2TreeNode,
    hist: K2CodeHistogram,
) -> dict[int, int]:
    """Waehlt pro vom Baum realisierter Aktion `0..8` den haeufigsten Datensatz-Code."""
    tree_preds = eval_k2_tree_array(tree, hist.u_codes)
    prototypes: dict[int, int] = {}
    for act in range(K2_NUM_ACTIONS):
        mask = tree_preds == act
        if not np.any(mask):
            continue
        idxs = np.where(mask)[0]
        # Bevorzuge Codes mit echter Mehrheitsaktion `act` und hoechstem empirischem Gewicht
        pure_mask = mask & (hist.u_best_act == act)
        pool = np.where(pure_mask)[0] if np.any(pure_mask) else idxs
        best_u = int(pool[np.argmax(hist.u_counts[pool, act])])
        prototypes[int(act)] = int(hist.u_codes[best_u])
    return prototypes


def compute_hamming1_stability(table: np.ndarray, n_bits: int) -> float:
    """Anteil der `(code, bit)`-Paare (`65.536 * n_bits`), bei denen 1 Bitflip die Aktion erhaelt."""
    arr = np.asarray(table, dtype=np.uint8)
    codes = np.arange(65536, dtype=np.int32)
    same = 0
    for b in range(n_bits):
        same += int(np.count_nonzero(arr[codes] == arr[codes ^ (1 << b)]))
    return float(same / (65536 * n_bits))


def verify_k2_tree_provenet_formal(
    genome: np.ndarray,
    ticks: int,
    tree: K2TreeNode,
    n_bits: int,
    prototypes: dict[int, int],
) -> dict[str, Any]:
    """Beweist formal 4 Theoreme fuer das kompilierte K2 `Ring1D(4)`-Gehirn ueber alle 65.536 Codes."""
    topo = Ring1D(4)
    mgr = AIGManager()
    code_bv = mgr.new_bv16("code")
    tr = unroll_stack_symbolic(
        mgr,
        topo,
        genome,
        num_layers=1,
        ticks=ticks,
        i_down_per_tick=[[code_bv] * 4 for _ in range(ticks)],
        o_init_mode="zero",
        coupling_mode="opcode",
        isa_bits=12,
    )
    o0 = tr.o_layers[0][0]

    # Thm 1: Ausgang immer gueltige Aktion 0..8
    r_range = prove_always_true(mgr, mgr.bv_ult(o0, mgr.bv_const(K2_NUM_ACTIONS)))

    # Thm 2: Exakte Baum-Spezifikation ueber alle 65.536 16-Bit-Codes
    exp_bv = _bv_tree_spec(mgr, code_bv, tree)
    r_exact = prove_always_true(mgr, mgr.bv_eq(o0, exp_bv))

    # Thm 3: Exakte Bit-Traeger-Invarianz (alle ungenutzten Bits in 0..15 haben 0% Einfluss,
    # insbesondere sind alle Bits 8..15 bei b8 formal invariant)
    support_bits = set(k2_tree_support_bits(tree))
    unused_bits = [b for b in range(16) if b not in support_bits]
    if n_bits == 8 and any(b >= 8 for b in support_bits):
        raise AssertionError(f"b8 tree unlawfully used upper bits: {sorted(support_bits)}")

    code2_bv = mgr.new_bv16("code2")
    tr2 = unroll_stack_symbolic(
        mgr,
        topo,
        genome,
        num_layers=1,
        ticks=ticks,
        i_down_per_tick=[[code2_bv] * 4 for _ in range(ticks)],
        o_init_mode="zero",
        coupling_mode="opcode",
        isa_bits=12,
    )
    o0_2 = tr2.o_layers[0][0]
    same_support = 1
    for b in sorted(support_bits):
        same_support = mgr.and_(same_support, mgr.xor_(code_bv[b], code2_bv[b]) ^ 1)
    r_invariance = prove_always_true(mgr, mgr.or_(same_support ^ 1, mgr.bv_eq(o0, o0_2)))

    # Thm 4: Kanonische Aktions-Prototypen aus dem Datensatz liefern exakt die Zielaktion
    proto_ok = 1
    for act, p_code in sorted(prototypes.items()):
        is_p = mgr.bv_eq_const(code_bv, int(p_code) & 0xFFFF)
        eq_act = mgr.bv_eq_const(o0, int(act))
        proto_ok = mgr.and_(proto_ok, mgr.or_(is_p ^ 1, eq_act))
    r_proto = prove_always_true(mgr, proto_ok)

    def _pack(pr: ProofResult) -> dict[str, Any]:
        return {
            "status": pr.status,
            "tier": pr.tier,
            "vars": pr.cone_vars,
            "gates": pr.cone_gates,
            "time_sec": pr.time_sec,
        }

    theorems = {
        "valid_action_range": _pack(r_range),
        "exact_tree_spec_65536": _pack(r_exact),
        "bit_support_invariance": _pack(r_invariance),
        "prototype_consistency": _pack(r_proto),
    }
    return {
        "all_proved": all(t["status"] == "PROVED" for t in theorems.values()),
        "support_bits": sorted(support_bits),
        "unused_bits_proved_zero_effect": unused_bits,
        "b8_upper_byte_invariant": all(b >= 8 for b in unused_bits if b >= 8) and all(
            b < 8 for b in support_bits
        )
        if n_bits == 8
        else None,
        "prototypes_checked": prototypes,
        "theorems": theorems,
    }


def _evaluate_agreement(
    table: np.ndarray,
    hist: K2CodeHistogram,
    dataset: K2TuplesDataset | None = None,
) -> dict[str, Any]:
    """Berechnet Exakt-Uebereinstimmung mit `d_action` (gesamt, side=0, side=1, pro Source)."""
    preds_u = table[hist.u_codes]
    u_idx = np.arange(hist.u_codes.size)

    corr_all = int(hist.u_counts[u_idx, preds_u].sum())
    tot_all = int(hist.u_counts.sum())
    corr_s0 = int(hist.u_counts_s0[u_idx, preds_u].sum())
    tot_s0 = int(hist.u_counts_s0.sum())
    corr_s1 = int(hist.u_counts_s1[u_idx, preds_u].sum())
    tot_s1 = int(hist.u_counts_s1.sum())

    res: dict[str, Any] = {
        "overall_acc": float(corr_all / tot_all) if tot_all else 0.0,
        "side0_acc": float(corr_s0 / tot_s0) if tot_s0 else 0.0,
        "side1_acc": float(corr_s1 / tot_s1) if tot_s1 else 0.0,
        "overall_gap_to_lut": float(hist.lut_ceiling_overall - (corr_all / tot_all)) if tot_all else 0.0,
        "side0_gap_to_lut": float(hist.lut_ceiling_side0 - (corr_s0 / tot_s0)) if tot_s0 else 0.0,
        "side1_gap_to_lut": float(hist.lut_ceiling_side1 - (corr_s1 / tot_s1)) if tot_s1 else 0.0,
        "lut_ceiling_overall": hist.lut_ceiling_overall,
        "lut_ceiling_side0": hist.lut_ceiling_side0,
        "lut_ceiling_side1": hist.lut_ceiling_side1,
    }
    if dataset is not None and hist.source_masks:
        per_src: dict[str, float] = {}
        full_preds = table[dataset.codes]
        for src_name, smask in hist.source_masks.items():
            per_src[src_name] = float(np.mean(full_preds[smask] == dataset.d_actions[smask]))
        res["per_source_acc"] = per_src
    return res


def synthesize_and_verify_k2_model(
    dataset: K2TuplesDataset,
    max_nodes: int,
    label: str,
    csv_out_path: Path | None = None,
    c_out_path: Path | None = None,
) -> dict[str, Any]:
    """Fuehrt Synthese, 2-Fold Seed-CV, Compile, Formal Proof, CSV & C99 Export aus."""
    hist = dataset.hist
    tree, synth_info = synthesize_k2_bit_tree(
        u_codes=hist.u_codes,
        u_counts=hist.u_counts,
        max_nodes=max_nodes,
        n_bits=dataset.n_bits,
    )
    genome, ticks, compile_info = compile_k2_tree_to_provenet_genome(tree)
    table = evaluate_ka_provenet_all_65536(genome, ticks)

    prototypes = select_canonical_prototypes(tree, hist)
    formal = verify_k2_tree_provenet_formal(
        genome=genome,
        ticks=ticks,
        tree=tree,
        n_bits=dataset.n_bits,
        prototypes=prototypes,
    )
    agreement = _evaluate_agreement(table, hist, dataset=dataset)
    hamming1 = compute_hamming1_stability(table, n_bits=dataset.n_bits)

    # 2-Fold Seed-Kreuzvalidierung (seed%2 == 0 <-> seed%2 == 1)
    cv_tree_0, _ = synthesize_k2_bit_tree(
        u_codes=hist.u_codes,
        u_counts=hist.u_counts_cv0,
        max_nodes=max_nodes,
        n_bits=dataset.n_bits,
    )
    cv_preds_0 = eval_k2_tree_array(cv_tree_0, hist.u_codes)
    u_idx = np.arange(hist.u_codes.size)
    cv_0_to_1 = (
        float(hist.u_counts_cv1[u_idx, cv_preds_0].sum() / hist.u_counts_cv1.sum())
        if int(hist.u_counts_cv1.sum()) > 0
        else 0.0
    )

    cv_tree_1, _ = synthesize_k2_bit_tree(
        u_codes=hist.u_codes,
        u_counts=hist.u_counts_cv1,
        max_nodes=max_nodes,
        n_bits=dataset.n_bits,
    )
    cv_preds_1 = eval_k2_tree_array(cv_tree_1, hist.u_codes)
    cv_1_to_0 = (
        float(hist.u_counts_cv0[u_idx, cv_preds_1].sum() / hist.u_counts_cv0.sum())
        if int(hist.u_counts_cv0.sum()) > 0
        else 0.0
    )
    cv_mean = float(0.5 * (cv_0_to_1 + cv_1_to_0))

    if csv_out_path is not None:
        export_ka_truth_table_csv(table, csv_out_path)

    c99_info: dict[str, Any] | None = None
    if c_out_path is not None:
        c99_info = export_ka_c99_and_verify(genome, ticks, table, c_out_path)

    return {
        "label": label,
        "dataset": dataset.name,
        "n_bits": int(dataset.n_bits),
        "max_nodes": int(max_nodes),
        "tree": tree,
        "genome": genome,
        "table": table,
        "synthesis": synth_info,
        "compile": compile_info,
        "formal_verification": formal,
        "agreement": agreement,
        "cv_2fold": {
            "seed0_to_seed1_acc": cv_0_to_1,
            "seed1_to_seed0_acc": cv_1_to_0,
            "mean_cv_acc": cv_mean,
        },
        "hamming1_stability_pct": float(100.0 * hamming1),
        "c99": c99_info,
        "csv_path": str(csv_out_path) if csv_out_path is not None else None,
        "c_path": str(c_out_path) if c_out_path is not None else None,
    }
