"""Gitter-Geometrien (Ring1D, HexGrid2D / TriangularGrid2D) mit periodischen Randbedingungen."""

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
    """2D-Gleichseitiges-Dreiecksgitter (6 Nachbarn, Odd-r Zickzack-Torus).

    Entspricht einer (111)-Schicht eines 3D-FCC-Gitters.
    Zell-ID: ``row * width + col`` mit ``col in [0, width)``, ``row in [0, height)``.
    Ungerade Zeilen (``row & 1 == 1``) sind um +0.5 nach rechts versetzt;
    ``height`` muss gerade und >= 2 sein, damit der obere und untere Torus-Rand
    streng reziprok anschließen.

    Die 6 Nachbarn sind so geordnet, dass ``(k, (k + 3) % 6)`` stets
    gegenüberliegende Richtungen bilden:
    N0=Ost (0°), N1=Nordost (60°), N2=Nordwest (120°),
    N3=West (180°), N4=Südwest (240°), N5=Südost (300°).
    """

    def __init__(self, width: int, height: int) -> None:
        if width < 1 or height < 2 or height % 2 != 0:
            raise ValueError(
                "HexGrid2D requires width >= 1 and even height >= 2 "
                f"for zigzag torus symmetry, got ({width}, {height})"
            )
        self.width = int(width)
        self.height = int(height)
        self.num_cells = self.width * self.height
        self.num_neighbors = 6

        cols_1d = np.arange(self.width, dtype=np.int32)
        rows_1d = np.arange(self.height, dtype=np.int32)
        cc, rr = np.meshgrid(cols_1d, rows_1d, indexing="xy")  # Form (height, width)
        parity = rr & 1  # 0 für gerade Zeilen, 1 für ungerade Zeilen

        # (dcol_even, dcol_odd, drow)
        offsets = (
            (+1, +1, 0),   # N0: Ost
            (0, +1, -1),   # N1: Nordost
            (-1, 0, -1),   # N2: Nordwest
            (-1, -1, 0),   # N3: West
            (-1, 0, +1),   # N4: Südwest
            (0, +1, +1),   # N5: Südost
        )

        neighbor_cols = []
        for dc_even, dc_odd, dr in offsets:
            dc = np.where(parity == 0, dc_even, dc_odd)
            nc = (cc + dc) % self.width
            nr = (rr + dr) % self.height
            neighbor_cols.append((nr * self.width + nc).ravel())

        self.neighbors = np.stack(neighbor_cols, axis=1).astype(np.int32)
        self.neighbor_table_6 = self._build_neighbor_table_6()


TriangularGrid2D = HexGrid2D


class BatchedTopology(Topology):
    """Fasst `batch_size` disjunkte Kopien einer Basis-Topologie zu einem Batch zusammen.

    Ermöglicht die vollständig vektorisierte Parallelauswertung ganzer Aufgaben-Batches
    in einem einzigen ``LayerStack`` / ``Environment`` ohne Querkopplung zwischen
    verschiedenen Batch-Instanzen.
    """

    def __init__(self, base: Topology, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.base = base
        self.batch_size = int(batch_size)
        self.num_cells = base.num_cells * self.batch_size
        self.num_neighbors = base.num_neighbors

        offsets = (
            np.arange(self.batch_size, dtype=np.int32) * base.num_cells
        )[:, None, None]
        self.neighbors = np.ascontiguousarray(
            (base.neighbors[None, :, :] + offsets).reshape(
                self.num_cells, self.num_neighbors
            ),
            dtype=np.int32,
        )
        self.neighbor_table_6 = self._build_neighbor_table_6()
