"""Gitter-Geometrien (Ring1D, HexGrid2D / TriangularGrid2D, OrthGrid2D, FCCGrid3D) mit Rand- und periodischen Bedingungen."""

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
    neighbor_table_12: np.ndarray

    def _build_neighbor_table_6(self) -> np.ndarray:
        """Erzeugt die 6-Spalten-Nachbartabelle via (src - 2) % num_neighbors."""
        slots = np.arange(6, dtype=np.int32) % self.num_neighbors
        return np.ascontiguousarray(self.neighbors[:, slots], dtype=np.int32)

    def _build_neighbor_table_12(self) -> np.ndarray:
        """Erzeugt die 12-Spalten-Nachbartabelle für 14-Bit-ISA via (src - 2) % num_neighbors."""
        slots = np.arange(12, dtype=np.int32) % self.num_neighbors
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
        self.neighbor_table_12 = self._build_neighbor_table_12()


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
        self.neighbor_table_12 = self._build_neighbor_table_12()


TriangularGrid2D = HexGrid2D


class OrthGrid2D(Topology):
    """2D-Orthogonalgitter mit 4 Nachbarn (N0=Nord, N1=Süd, N2=West, N3=Ost).

    Zell-ID: ``row * width + col`` für ``col in [0, width)``, ``row in [0, height)``.
    Bei ``periodic=False`` (Standard für Brettspiele wie Capture-Go 5×5) wird eine
    zusätzliche Rand-Wandzelle ``sentinel_cell = width * height`` angelegt; alle
    Nachbarn außerhalb des Gitters sowie alle Nachbarn des Sentinels zeigen auf
    ``sentinel_cell``, sodass Randwellen ohne Wrap-Around sauber abblocken.
    """

    def __init__(self, width: int, height: int, periodic: bool = False) -> None:
        if width < 1 or height < 1:
            raise ValueError(
                f"OrthGrid2D requires width >= 1 and height >= 1, got ({width}, {height})"
            )
        self.width = int(width)
        self.height = int(height)
        self.periodic = bool(periodic)
        self.board_cells = self.width * self.height
        self.num_neighbors = 4

        offsets = ((-1, 0), (+1, 0), (0, -1), (0, +1))
        if self.periodic:
            self.sentinel_cell: int | None = None
            self.num_cells = self.board_cells
            nbrs = np.empty((self.num_cells, 4), dtype=np.int32)
            for r in range(self.height):
                for c in range(self.width):
                    idx = r * self.width + c
                    for k, (dr, dc) in enumerate(offsets):
                        nr = (r + dr) % self.height
                        nc = (c + dc) % self.width
                        nbrs[idx, k] = nr * self.width + nc
        else:
            self.sentinel_cell = self.board_cells
            self.num_cells = self.board_cells + 1
            nbrs = np.full((self.num_cells, 4), self.sentinel_cell, dtype=np.int32)
            for r in range(self.height):
                for c in range(self.width):
                    idx = r * self.width + c
                    for k, (dr, dc) in enumerate(offsets):
                        nr = r + dr
                        nc = c + dc
                        if 0 <= nr < self.height and 0 <= nc < self.width:
                            nbrs[idx, k] = nr * self.width + nc

        self.neighbors = np.ascontiguousarray(nbrs, dtype=np.int32)
        self.neighbor_table_6 = self._build_neighbor_table_6()
        self.neighbor_table_12 = self._build_neighbor_table_12()


class FCCGrid3D(Topology):
    """3D-Kubisch-Flächenzentriertes Gitter (FCC, 12 direkte Nachbarn, periodischer 3D-Torus).

    Enthält alle Gitterpunkte ``(x, y, z) in [0, nx) x [0, ny) x [0, nz)`` mit
    ``(x + y + z) % 2 == 0``, sodass ``num_cells = (nx * ny * nz) // 2`` gilt.
    Alle Dimensionen ``nx, ny, nz`` müssen gerade und ``>= 4`` sein, damit die
    12 Nachbarn streng reziprok und kollisionsfrei sind.

    Die 12 Nachbarn sind so geordnet, dass ``(k, (k + 6) % 12)`` stets exakt
    entgegengesetzte 3D-Raumrichtungen bilden.
    """

    OFFSETS_12: tuple[tuple[int, int, int], ...] = (
        (+1, +1, 0),   # N0  <-> N6
        (+1, -1, 0),   # N1  <-> N7
        (+1, 0, +1),   # N2  <-> N8
        (+1, 0, -1),   # N3  <-> N9
        (0, +1, +1),   # N4  <-> N10
        (0, +1, -1),   # N5  <-> N11
        (-1, -1, 0),   # N6  <-> N0
        (-1, +1, 0),   # N7  <-> N1
        (-1, 0, -1),   # N8  <-> N2
        (-1, 0, +1),   # N9  <-> N3
        (0, -1, -1),   # N10 <-> N4
        (0, -1, +1),   # N11 <-> N5
    )

    def __init__(self, nx: int = 6, ny: int = 6, nz: int = 6) -> None:
        if nx < 4 or ny < 4 or nz < 4 or (nx % 2 != 0) or (ny % 2 != 0) or (nz % 2 != 0):
            raise ValueError(
                "FCCGrid3D requires even dimensions >= 4 for periodic 12-neighbor symmetry, "
                f"got ({nx}, {ny}, {nz})"
            )
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        coords_list: list[tuple[int, int, int]] = []
        coord_to_idx: dict[tuple[int, int, int], int] = {}
        for x in range(self.nx):
            for y in range(self.ny):
                for z in range(self.nz):
                    if (x + y + z) % 2 == 0:
                        idx = len(coords_list)
                        coords_list.append((x, y, z))
                        coord_to_idx[(x, y, z)] = idx

        self.coords = np.asarray(coords_list, dtype=np.int32)
        self.coord_to_idx = coord_to_idx
        self.num_cells = len(coords_list)
        self.num_neighbors = 12

        nbrs = np.empty((self.num_cells, 12), dtype=np.int32)
        for idx, (x, y, z) in enumerate(coords_list):
            for k, (dx, dy, dz) in enumerate(self.OFFSETS_12):
                nx_c = (x + dx) % self.nx
                ny_c = (y + dy) % self.ny
                nz_c = (z + dz) % self.nz
                nbrs[idx, k] = coord_to_idx[(nx_c, ny_c, nz_c)]

        self.neighbors = np.ascontiguousarray(nbrs, dtype=np.int32)
        self.neighbor_table_6 = self._build_neighbor_table_6()
        self.neighbor_table_12 = self._build_neighbor_table_12()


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
        self.neighbor_table_12 = self._build_neighbor_table_12()
