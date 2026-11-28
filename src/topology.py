"""Gitter-Geometrien (Ring1D, HexGrid2D) mit periodischen Randbedingungen."""

from abc import ABC
import numpy as np


class Topology(ABC):
    """Abstrakte Basisklasse für diskrete Zell-Topologien.

    Attribute:
        num_cells: Gesamtanzahl der Zellen im Gitter.
        num_neighbors: Anzahl direkter Nachbarn pro Zelle.
        neighbors: Integer-Array der Form (num_cells, num_neighbors) mit
            den Zell-Indizes der Nachbarn.
        neighbor_table_6: Vorberechnete Modulo-Mapping-Tabelle der Form
            (num_cells, 6) für die ISA-Quellen SRC 2..7 (N0..N5).
    """

    num_cells: int
    num_neighbors: int
    neighbors: np.ndarray
    neighbor_table_6: np.ndarray

    def _build_neighbor_table_6(self) -> np.ndarray:
        """Erzeugt die 6-Spalten-Nachbartabelle via (src - 2) % num_neighbors."""
        slots = np.arange(6, dtype=np.int32) % self.num_neighbors
        return np.ascontiguousarray(self.neighbors[:, slots], dtype=np.int32)


class Ring1D(Topology):
    """Periodischer 1D-Ring mit 2 Nachbarn (N0 = links, N1 = rechts)."""

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError(f"Ring1D size must be >= 1, got {size}")
        self.size = int(size)
        self.num_cells = self.size
        self.num_neighbors = 2

        idx = np.arange(self.num_cells, dtype=np.int32)
        left = (idx - 1) % self.size
        right = (idx + 1) % self.size
        self.neighbors = np.stack((left, right), axis=1)
        self.neighbor_table_6 = self._build_neighbor_table_6()


class HexGrid2D(Topology):
    """2D-Hexagonalgitter in Axial-Koordinaten (q, r) auf einem Torus.

    Zell-ID: ``r * width + q`` mit ``q in [0, width)``, ``r in [0, height)``.
    Die 6 Nachbarn sind so geordnet, dass ``(k, (k + 3) % 6)`` stets
    gegenüberliegende Richtungen bilden.
    """

    _AXIAL_OFFSETS: tuple[tuple[int, int], ...] = (
        (+1, 0),   # N0: Ost
        (+1, -1),  # N1: Nordost
        (0, -1),   # N2: Nordwest
        (-1, 0),   # N3: West
        (-1, +1),  # N4: Südwest
        (0, +1),   # N5: Südost
    )

    def __init__(self, width: int, height: int) -> None:
        if width < 1 or height < 1:
            raise ValueError(
                f"HexGrid2D dimensions must be >= 1, got ({width}, {height})"
            )
        self.width = int(width)
        self.height = int(height)
        self.num_cells = self.width * self.height
        self.num_neighbors = 6

        q = np.arange(self.width, dtype=np.int32)
        r = np.arange(self.height, dtype=np.int32)
        qq, rr = np.meshgrid(q, r, indexing="xy")  # Form (height, width)

        cols = []
        for dq, dr in self._AXIAL_OFFSETS:
            nq = (qq + dq) % self.width
            nr = (rr + dr) % self.height
            cols.append((nr * self.width + nq).ravel())

        self.neighbors = np.stack(cols, axis=1).astype(np.int32)
        self.neighbor_table_6 = self._build_neighbor_table_6()
