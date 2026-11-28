"""RAM- und CPU-Skalierungs-Benchmark für ProveNet auf wachsenden Dreiecksgittern."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import gc
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.env import Environment
from src.gui import VIEW_R, build_raster_ppm, render_grid_rgb
from src.stack import LayerStack
from src.topology import HexGrid2D


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> float:
    """Liest den aktuellen Working-Set-Speicher (RSS) in MiB unter Windows."""
    try:
        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def array_footprint_mb(topo: HexGrid2D, stack: LayerStack, env: Environment) -> float:
    """Summiert den exakten Speicherbedarf aller persistenten NumPy-Arrays in MiB."""
    total_bytes = (
        topo.neighbors.nbytes
        + topo.neighbor_table_6.nbytes
        + stack.o.nbytes
        + stack.cond.nbytes
        + (stack.pc.nbytes if stack.pc is not None else 0)
        + (stack.mod.nbytes if stack.mod is not None else 0)
        + (stack.memory.nbytes if stack.memory is not None else 0)
        + env.R.nbytes
        + env.clock_acc.nbytes
        + env.total_ticks.nbytes
        + env.lineage.nbytes
        + env.cell_takeovers.nbytes
        + env.last_takeover_mask.nbytes
    )
    return total_bytes / (1024.0 * 1024.0)


def benchmark_grid(width: int, height: int, steps: int, seed: int = 42) -> None:
    gc.collect()
    rss_before = get_rss_mb()
    rng = np.random.default_rng(seed)

    topo = HexGrid2D(width, height)
    stack = LayerStack(
        topo, num_layers=2, autonomous_top=True, num_mods=4, mod_len=16, init_mode="seeded", rng=rng
    )
    env = Environment(topo, stack, rng=rng)
    initial_sum = float(env.R.sum())

    arr_mb = array_footprint_mb(topo, stack, env)
    rss_after_alloc = get_rss_mb()
    delta_rss = max(0.0, rss_after_alloc - rss_before)

    # Warmup
    for _ in range(5):
        env.step()

    t0 = time.perf_counter()
    for _ in range(steps):
        env.step()
    dt = time.perf_counter() - t0

    ms_per_step = (dt / steps) * 1000.0
    steps_per_sec = steps / dt
    mcells_per_sec = (topo.num_cells * steps) / (dt * 1e6)
    drift = abs(float(env.R.sum()) - initial_sum)

    # Raster-Rendering-Zeit messen (für GUI-Vorschau)
    raster_ms_str = "   n/a"
    if topo.num_cells >= 4096:
        scale = max(1, min(636 // width, 596 // height))
        tr0 = time.perf_counter()
        rgb = render_grid_rgb(env, stack, VIEW_R)
        _ppm, _w, _h = build_raster_ppm(rgb, scale=scale, selected_cell=0)
        raster_ms = (time.perf_counter() - tr0) * 1000.0
        raster_ms_str = f"{raster_ms:6.2f}"

    grid_lbl = f"{width}x{height}"
    print(
        f"{grid_lbl:>9} | {topo.num_cells:7d} | {arr_mb:8.2f} | {delta_rss:11.2f} | "
        f"{ms_per_step:7.2f} | {steps_per_sec:8.1f} | {mcells_per_sec:10.2f} | "
        f"{raster_ms_str} | {drift:.1e}"
    )

    del env, stack, topo
    gc.collect()


def main() -> None:
    configs = (
        (16, 16, 200),
        (32, 32, 200),
        (64, 64, 200),
        (128, 128, 50),
        (256, 256, 20),
        (512, 512, 10),
    )
    print(
        f"{'Gitter':>9} | {'Zellen':>7} | {'Array MB':>8} | {'DeltaRSS MB':>11} | "
        f"{'ms/Takt':>7} | {'Takte/s':>8} | {'MZellen/s':>10} | {'Rast ms':>7} | {'Drift':>7}"
    )
    print("-" * 92)
    for w, h, n_steps in configs:
        benchmark_grid(w, h, n_steps)


if __name__ == "__main__":
    main()
