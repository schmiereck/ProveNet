"""Tests für die Hilfsfunktionen und den Smoke-Test der Tkinter-Observer-GUI."""

import tkinter as tk

import numpy as np
import pytest

from src.gui import (
    VIEW_L0,
    VIEW_L1,
    VIEW_LINEAGE,
    VIEW_R,
    VIEW_TICKS,
    ProveNetApp,
    compute_hex_layout,
    compute_ring_layout,
    decode_pump_info,
    lineage_to_hex_color,
    opcode_to_hex_color,
    value_to_hex_color,
)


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
    rad_h, centers_h = compute_hex_layout(8, 8, 660, 620)
    assert rad_h >= 4.0
    assert centers_h.shape == (64, 2)
    assert np.all(centers_h[:, 0] > 0) and np.all(centers_h[:, 0] < 660)
    assert np.all(centers_h[:, 1] > 0) and np.all(centers_h[:, 1] < 620)

    rad_r, centers_r = compute_ring_layout(32, 660, 620)
    assert rad_r >= 3.0
    assert centers_r.shape == (32, 2)
    assert np.all(centers_r[:, 1] < 320)


def test_gui_smoke_hex_and_ring() -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter display unavailable: {exc}")
        return

    try:
        root.withdraw()
        app = ProveNetApp(root)

        # Hex 8x8 prüfen (inkl. seeded + Lineage-Ansicht)
        app.init_var.set("seeded")
        app.reset_sim()
        app.step_n(5)
        assert app.step_count == 5
        app.select_cell(10)
        for mode in (VIEW_L0, VIEW_L1, VIEW_TICKS, VIEW_LINEAGE, VIEW_R):
            app.set_view_mode(mode)

        # Ring 32 inkl. Kymograph prüfen
        app.topo_var.set("Ring 32")
        app.reset_sim()
        app.step_n(5)
        assert app.step_count == 5
        assert len(app.kymo_history) == 5
        app.select_cell(3)
        root.update_idletasks()
    finally:
        root.destroy()
