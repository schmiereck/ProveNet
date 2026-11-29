"""Tests für die Hilfsfunktionen und den Smoke-Test der Tkinter-Observer-GUI."""

from pathlib import Path
import tkinter as tk

import numpy as np
import pytest

from src.env import Environment
from src.gui import (
    VIEW_L0,
    VIEW_L1,
    VIEW_LINEAGE,
    VIEW_MODES,
    VIEW_R,
    VIEW_TICKS,
    ProveNetApp,
    build_raster_ppm,
    compute_hex_layout,
    compute_ring_layout,
    decode_pump_info,
    lineage_to_hex_color,
    opcode_to_hex_color,
    render_grid_rgb,
    value_to_hex_color,
)
from src.physics_eval import evaluate_universe, save_universe_genome
from src.stack import LayerStack
from src.topology import HexGrid2D, Ring1D


def test_color_and_pump_helpers() -> None:
    assert value_to_hex_color(0.0, 10.0) == "#0b1026"
    assert value_to_hex_color(10.0, 10.0) == "#fff36b"
    assert value_to_hex_color(5.0, 0.0) == "#0b1026"

    colors = {opcode_to_hex_color(op) for op in range(16)}
    assert len(colors) == 16
    assert opcode_to_hex_color(0x1234) == opcode_to_hex_color(0x0004)

    mode, slot, strength = decode_pump_info(0x00F7, num_neighbors=6, p_max=0.25)
    assert mode == "PULL"
    assert slot == 1
    assert abs(strength - 0.25) < 1e-12

    mode2, slot2, strength2 = decode_pump_info(0x0008, num_neighbors=2, p_max=0.25)
    assert mode2 == "PUSH"
    assert slot2 == 0
    assert strength2 == 0.0

    assert lineage_to_hex_color(0, (0, 32)) == "#facc15"
    assert lineage_to_hex_color(32, (0, 32)) == "#f43f5e"
    c_other = lineage_to_hex_color(5, (0, 32))
    assert c_other.startswith("#") and len(c_other) == 7


def test_layout_helpers() -> None:
    hex_r, centers_h = compute_hex_layout(8, 8, 660, 620)
    assert hex_r >= 3.0
    assert centers_h.shape == (64, 2)
    assert np.all(centers_h[:, 0] > 0) and np.all(centers_h[:, 0] < 660)
    assert np.all(centers_h[:, 1] > 0) and np.all(centers_h[:, 1] < 620)

    # Zickzack am linken Rand: gerade Zeilen spaltenbündig, ungerade um +0.5*spacing versetzt
    assert abs(centers_h[0, 0] - centers_h[16, 0]) < 1e-9
    assert abs(centers_h[8, 0] - centers_h[24, 0]) < 1e-9
    assert centers_h[8, 0] > centers_h[0, 0]

    # Gleichseitige Dreiecks-Abstände zu allen 6 inneren Nachbarn & nahtloser Pointy-Top-Radius
    topo = HexGrid2D(8, 8)
    center_xy = centers_h[18]
    dists = [
        float(np.hypot(*(centers_h[nbr] - center_xy)))
        for nbr in topo.neighbors[18]
    ]
    assert max(dists) - min(dists) < 1e-9
    assert abs(hex_r * np.sqrt(3.0) - dists[0]) < 1e-9

    rad_r, centers_r = compute_ring_layout(32, 660, 620)
    assert rad_r >= 3.0
    assert centers_r.shape == (32, 2)
    assert np.all(centers_r[:, 1] < 320)


def test_raster_ppm_builder() -> None:
    rng = np.random.default_rng(7)
    topo = HexGrid2D(64, 64)
    stack = LayerStack(topo, num_layers=2, init_mode="seeded", rng=rng)
    env = Environment(topo, stack, rng=rng)
    env.step()

    for mode in VIEW_MODES:
        rgb = render_grid_rgb(env, stack, mode)
        assert rgb.shape == (64, 64, 3)
        assert rgb.dtype == np.uint8

    ppm, w, h = build_raster_ppm(rgb, scale=8, selected_cell=130)
    assert w == 64 * 8 + 4
    assert h == 64 * 8
    assert ppm.startswith(f"P6\n{w} {h}\n255\n".encode("ascii"))


def test_gui_smoke_hex_and_ring(tmp_path: Path) -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter display unavailable: {exc}")
        return

    try:
        root.withdraw()
        app = ProveNetApp(root)

        # Tri 8x8 prüfen (Sechseck-Zellen + seeded + Lineage-Ansicht)
        app.init_var.set("seeded")
        app.reset_sim()
        assert not app.raster_mode
        app.step_n(5)
        assert app.step_count == 5
        app.select_cell(10)
        for mode in (VIEW_L0, VIEW_L1, VIEW_TICKS, VIEW_LINEAGE, VIEW_R):
            app.set_view_mode(mode)

        # Großes Gitter Tri 64x64 prüfen (Raster-Modus)
        app.topo_var.set("Tri 64x64")
        app.reset_sim()
        assert app.raster_mode
        app.step_n(2)
        app.set_view_mode(VIEW_LINEAGE)
        app.select_cell(100)

        # Ring 32 inkl. Kymograph prüfen
        app.topo_var.set("Ring 32")
        app.reset_sim()
        app.step_n(5)
        assert app.step_count == 5
        assert len(app.kymo_history) == 5
        app.select_cell(3)

        # Universums-Genom aus JSON laden (Richtung B)
        rng = np.random.default_rng(1)
        g = rng.integers(0, 4096, size=(4, 16), dtype=np.uint16)
        m = evaluate_universe(g, Ring1D(16), warmup=10, window=20, seed=1)
        g_path = tmp_path / "test_uni.json"
        save_universe_genome(g_path, g, "Smoke Uni", "Ring 32", m)
        app.load_genome_file(g_path)
        assert app.init_var.get() == "homogeneous"
        assert app.env.r_starve == 0.0
        assert app.stack.memory is not None
        np.testing.assert_array_equal(app.stack.memory[0], g)
        app.step_n(3)

        root.update_idletasks()
    finally:
        root.destroy()
