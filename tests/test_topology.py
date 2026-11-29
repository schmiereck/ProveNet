"""Symmetrie-, Periodizitäts- und Modulo-Tests für Ring1D und HexGrid2D (Dreiecksgitter)."""

import numpy as np
import pytest

from src.topology import BatchedTopology, HexGrid2D, Ring1D, TriangularGrid2D


def test_ring1d_symmetry_and_periodicity() -> None:
    size = 16
    topo = Ring1D(size)
    assert topo.num_cells == size
    assert topo.num_neighbors == 2
    assert topo.neighbors.shape == (size, 2)

    for i in range(size):
        left = topo.neighbors[i, 0]
        right = topo.neighbors[i, 1]
        assert left == (i - 1) % size
        assert right == (i + 1) % size
        # Reziproke Symmetrie: rechts vom linken Nachbarn ist man selbst
        assert topo.neighbors[left, 1] == i
        assert topo.neighbors[right, 0] == i
        # Verschiedene Nachbarn bei size >= 3
        assert left != i and right != i and left != right


def test_hexgrid2d_symmetry_and_periodicity() -> None:
    width, height = 8, 6
    topo = HexGrid2D(width, height)
    assert TriangularGrid2D is HexGrid2D
    assert topo.num_cells == width * height
    assert topo.num_neighbors == 6
    assert topo.neighbors.shape == (width * height, 6)

    for i in range(topo.num_cells):
        nbrs = topo.neighbors[i]
        # Alle 6 Nachbarn verschieden und nicht die Zelle selbst (width, height >= 4)
        assert len(set(nbrs.tolist())) == 6
        assert i not in nbrs
        # Gegenüberliegende Paare (k, (k + 3) % 6) sind streng reziprok
        for k in range(6):
            j = nbrs[k]
            opp = (k + 3) % 6
            assert topo.neighbors[j, opp] == i

    # Explizite Odd-r Zickzack-Torus-Prüfung:
    # Zelle 0 (col=0, row=0, gerade):
    # N0=1, N1=(0,5)=40, N2=(7,5)=47, N3=(7,0)=7, N4=(7,1)=15, N5=(0,1)=8
    assert tuple(topo.neighbors[0].tolist()) == (1, 40, 47, 7, 15, 8)
    # Zelle 8 (col=0, row=1, ungerade, um +0.5 eingerückt):
    # N0=9, N1=(1,0)=1, N2=(0,0)=0, N3=(7,1)=15, N4=(0,2)=16, N5=(1,2)=17
    assert tuple(topo.neighbors[8].tolist()) == (9, 1, 0, 15, 16, 17)

    # Vertikale Zickzack-Periodizität: alternierend N5 (SO) und N4 (SW) kehrt nach height Schritten zurück
    cur = 0
    for step in range(height):
        cur = int(topo.neighbors[cur, 5 if step % 2 == 0 else 4])
    assert cur == 0


def test_neighbor_table_6_modulo_mapping() -> None:
    ring = Ring1D(10)
    assert ring.neighbor_table_6.shape == (10, 6)
    for slot in range(6):
        np.testing.assert_array_equal(
            ring.neighbor_table_6[:, slot],
            ring.neighbors[:, slot % ring.num_neighbors],
        )

    tri_grid = HexGrid2D(6, 6)
    assert tri_grid.neighbor_table_6.shape == (36, 6)
    np.testing.assert_array_equal(tri_grid.neighbor_table_6, tri_grid.neighbors)


def test_invalid_topology_dimensions_raise() -> None:
    with pytest.raises(ValueError):
        Ring1D(0)
    with pytest.raises(ValueError):
        Ring1D(-5)
    with pytest.raises(ValueError):
        HexGrid2D(0, 4)
    with pytest.raises(ValueError):
        HexGrid2D(4, 0)
    with pytest.raises(ValueError):
        HexGrid2D(4, 1)
    with pytest.raises(ValueError):
        HexGrid2D(4, 5)
    with pytest.raises(ValueError):
        BatchedTopology(Ring1D(4), 0)


def test_batched_topology_disjoint_and_reciprocal() -> None:
    base = HexGrid2D(4, 4)
    batched = BatchedTopology(base, batch_size=3)
    assert batched.num_cells == 48
    assert batched.num_neighbors == 6
    assert batched.neighbors.shape == (48, 6)

    for b in range(3):
        lo = b * 16
        hi = (b + 1) * 16
        block = batched.neighbors[lo:hi]
        assert np.all((block >= lo) & (block < hi))
        np.testing.assert_array_equal(block - lo, base.neighbors)
