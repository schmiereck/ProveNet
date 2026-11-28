"""Symmetrie-, Periodizitäts- und Modulo-Tests für Ring1D und HexGrid2D."""

import numpy as np
import pytest

from src.topology import HexGrid2D, Ring1D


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
    assert topo.num_cells == width * height
    assert topo.num_neighbors == 6
    assert topo.neighbors.shape == (width * height, 6)

    for i in range(topo.num_cells):
        nbrs = topo.neighbors[i]
        # Alle 6 Nachbarn verschieden und nicht die Zelle selbst (width, height >= 3)
        assert len(set(nbrs.tolist())) == 6
        assert i not in nbrs
        # Gegenüberliegende Paare (k, (k + 3) % 6) sind streng reziprok
        for k in range(6):
            j = nbrs[k]
            opp = (k + 3) % 6
            assert topo.neighbors[j, opp] == i

    # Explizite Torus-Randprüfung an Ecke (q=0, r=0) -> Zell-ID 0
    # N0: (+1, 0) -> q=1, r=0 -> id=1
    # N3: (-1, 0) -> q=width-1, r=0 -> id=width-1
    # N2: (0, -1) -> q=0, r=height-1 -> id=(height-1)*width
    assert topo.neighbors[0, 0] == 1
    assert topo.neighbors[0, 3] == width - 1
    assert topo.neighbors[0, 2] == (height - 1) * width


def test_neighbor_table_6_modulo_mapping() -> None:
    ring = Ring1D(10)
    assert ring.neighbor_table_6.shape == (10, 6)
    for slot in range(6):
        np.testing.assert_array_equal(
            ring.neighbor_table_6[:, slot],
            ring.neighbors[:, slot % ring.num_neighbors],
        )

    hex_grid = HexGrid2D(5, 5)
    assert hex_grid.neighbor_table_6.shape == (25, 6)
    np.testing.assert_array_equal(hex_grid.neighbor_table_6, hex_grid.neighbors)


def test_invalid_topology_dimensions_raise() -> None:
    with pytest.raises(ValueError):
        Ring1D(0)
    with pytest.raises(ValueError):
        Ring1D(-5)
    with pytest.raises(ValueError):
        HexGrid2D(0, 4)
    with pytest.raises(ValueError):
        HexGrid2D(4, 0)
