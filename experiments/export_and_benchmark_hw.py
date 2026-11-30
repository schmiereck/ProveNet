"""Experiment 23: Bare-Metal C99 & Verilog-2001 Export zertifizierter Gehirne + NN-Benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cegis import _STAR4_TOPO
from src.export import (
    _compute_python_reference_l0,
    benchmark_mlp_c99,
    compile_and_verify_c99,
    estimate_hardware_resources,
    export_mlp_baseline_c99,
    export_to_c99,
    export_to_verilog,
    export_verilog_testbench,
)
from src.isa import Op, Src, encode_instruction
from src.robot_control import CONTROL_TOPO, MOTOR_CELL
from src.topology import HexGrid2D
from src.vision_tasks import build_topo_wave_cert_genome


def main() -> None:
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    exports_dir = _PROJECT_ROOT / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    exp18 = json.loads((brains_dir / "exp18_control_cartpole_full.json").read_text(encoding="utf-8"))
    exp22 = json.loads((brains_dir / "exp22_cegis_and_dissect.json").read_text(encoding="utf-8"))

    # -----------------------------------------------------------------------
    # 1) Die 4 formal bewiesenen (PROVED) ProveNet-Kernels definieren
    # -----------------------------------------------------------------------
    rng = np.random.default_rng(2026)

    # A) CartPole L1_hom_cert (9.0 B)
    g_cp_l1 = np.array(exp18["l1_hom_cert"]["pruned_genome"], dtype=np.uint16)
    in_cp = np.zeros((1000, CONTROL_TOPO.num_cells), dtype=np.uint16)
    in_cp[:, :4] = rng.integers(-512, 513, size=(1000, 4), dtype=np.int16).astype(np.uint16)
    in_cp[0] = 0

    # B) CartPole CEGIS L2_mod Pruned (4.5 B)
    g_cp_l2 = np.array(exp22["cartpole_cegis"]["cegis"]["pruned_genome"], dtype=np.uint16)

    # C) MIS 16-Way CEGIS (3.0 B Node-ROM) verpackt in Star4-Testtopologie
    g_mis_core = np.array(exp22["mis_cegis"]["cegis"]["genome"], dtype=np.uint16)
    mem_mis = np.zeros((4, 1, 8), dtype=np.uint16)
    load_down = encode_instruction(Op.OR, Src.DOWN, 0, Src.DOWN, 0)
    mem_mis[1, 0, 0] = load_down
    mem_mis[2, 0, 0] = load_down
    mem_mis[3, 0, 0] = load_down
    mem_mis[0, 0, 1:5] = g_mis_core[0]
    in_mis = np.zeros((1000, 4), dtype=np.uint16)
    in_mis[:, 1:4] = rng.integers(0, 65536, size=(1000, 3), dtype=np.uint16)

    # D) Topo-Reach Wave L1_hom_cert (21.0 B) auf HexGrid2D(6, 6)
    topo_wave = HexGrid2D(6, 6)
    g_wave = build_topo_wave_cert_genome(1, 16)
    in_wave = np.zeros((1000, topo_wave.num_cells), dtype=np.uint16)
    for vi in range(1000):
        # Mix aus binaeren Pfad-/Quellmasken & zufaelligen Pfad-Bitmustern
        path_mask = rng.random(topo_wave.num_cells) < 0.6
        vals = np.where(path_mask, np.uint16(1), np.uint16(0))
        vals[int(rng.integers(0, topo_wave.num_cells))] = np.uint16(0xFFFF)
        in_wave[vi] = vals

    targets = [
        {
            "name": "cartpole_l1_cert",
            "label": "CartPole L1_cert (9.0 B)",
            "genome": g_cp_l1,
            "resource_genome": g_cp_l1,
            "topology": CONTROL_TOPO,
            "num_layers": 1,
            "coupling_mode": "opcode",
            "ticks": 6,
            "out_cell": MOTOR_CELL,
            "inputs": in_cp,
            "cert": "Exp.18 PROVED (Thm1..3, tier2_5_robdd, 2^40 states)",
        },
        {
            "name": "cartpole_l2_mod_cegis",
            "label": "CartPole L2_mod CEGIS (4.5 B)",
            "genome": g_cp_l2,
            "resource_genome": g_cp_l2,
            "topology": CONTROL_TOPO,
            "num_layers": 2,
            "coupling_mode": "modulative",
            "ticks": 5,
            "out_cell": MOTOR_CELL,
            "inputs": in_cp,
            "cert": "Exp.22 PROVED (Thm1, Thm2, Origin0, tier2_5_robdd)",
        },
        {
            "name": "mis_16way_cegis",
            "label": "MIS 16-Way CEGIS (3.0 B)",
            "genome": mem_mis,
            "resource_genome": g_mis_core,
            "topology": _STAR4_TOPO,
            "num_layers": 1,
            "coupling_mode": "opcode",
            "ticks": 5,
            "out_cell": 0,
            "inputs": in_mis,
            "cert": "Exp.22 PROVED (MIS-1 & MIS-2, 2^48 states @ Gen 44)",
        },
        {
            "name": "topo_wave_cert",
            "label": "Topo-Wave L1_cert (21.0 B)",
            "genome": g_wave,
            "resource_genome": g_wave,
            "topology": topo_wave,
            "num_layers": 1,
            "coupling_mode": "opcode",
            "ticks": 16,
            "out_cell": 35,
            "inputs": in_wave,
            "cert": "Exp.19 PROVED (Barrier/Completeness/Quietness, tier1_aig_const)",
        },
    ]

    provenet_rows: list[dict[str, Any]] = []
    print("=== Experiment 23: Hardware-Export & Bare-Metal Benchmarks ===", flush=True)

    for item in targets:
        nm = str(item["name"])
        g_exp = item["genome"]
        g_res = item["resource_genome"]
        topo = item["topology"]
        k_l = int(item["num_layers"])
        cmode = str(item["coupling_mode"])
        tks = int(item["ticks"])
        oc = int(item["out_cell"])
        inps = item["inputs"]
        cert_s = str(item["cert"])

        c_src = export_to_c99(
            nm, g_exp, topo, num_layers=k_l, coupling_mode=cmode,
            ticks=tks, out_cell=oc, certificate_summary=cert_s,
        )
        v_src = export_to_verilog(
            nm, g_exp, topo, num_layers=k_l, coupling_mode=cmode,
            out_cell=oc, certificate_summary=cert_s,
        )
        py_ref = _compute_python_reference_l0(
            g_exp, topo, inps[:16], k_l, cmode, tks, stateful=False, o_init=None
        )
        tb_src = export_verilog_testbench(nm, topo, inps[:16], py_ref[:, oc], ticks=tks)

        (exports_dir / f"{nm}.c").write_text(c_src, encoding="utf-8")
        (exports_dir / f"{nm}.v").write_text(v_src, encoding="utf-8")
        (exports_dir / f"{nm}_tb.v").write_text(tb_src, encoding="utf-8")

        c_res = compile_and_verify_c99(
            c_src, nm, g_exp, topo, inps,
            num_layers=k_l, coupling_mode=cmode, ticks=tks,
            stateful=False, bench_iters=200_000, out_dir=None,
        )
        hw_res = estimate_hardware_resources(
            g_res, topo, num_layers=k_l if g_res is g_exp else 1, coupling_mode=cmode
        )
        row = {
            "name": nm,
            "label": item["label"],
            "category": "ProveNet",
            "cert": cert_s,
            "c_verify": c_res,
            "hw_resources": hw_res,
        }
        provenet_rows.append(row)
        print(
            f"  [{nm:22s}] mismatch={c_res['mismatches']}/{c_res['vectors_checked']} | "
            f"Flash={c_res['flash_total_bytes']:4d} B (.text={c_res['text_bytes']}, .rdata={c_res['rodata_bytes']}) | "
            f"ROM={hw_res['rom_bytes_active']:4.1f} B | FFs={hw_res['flip_flops']:3d} | LUT4~{hw_res['est_lut4_total']:4d} | "
            f"Ops={hw_res['active_opcodes']} | Latency={c_res['ns_per_step']:6.1f} ns/step",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 2) Bare-Metal C99 Neural-Network Baselines (Std-MLP & Deep-MLP)
    # -----------------------------------------------------------------------
    w_std = np.array(exp18["mlp_baseline"]["weights"], dtype=np.float32)
    h_std = tuple(int(x) for x in exp18["mlp_baseline"]["hidden_dims"])
    w_deep = np.random.default_rng(42).normal(0.0, 0.3, size=1249).astype(np.float32)
    h_deep = (32, 32)

    nn_rows: list[dict[str, Any]] = []
    for nm, lbl, h_dims, w_arr in (
        ("cartpole_std_mlp", "Std-MLP 4-16-1 (FP32)", h_std, w_std),
        ("cartpole_deep_mlp", "Deep-MLP 4-32-32-1 (FP32)", h_deep, w_deep),
    ):
        nn_c = export_mlp_baseline_c99(nm, 4, h_dims, w_arr)
        (exports_dir / f"{nm}.c").write_text(nn_c, encoding="utf-8")
        bm = benchmark_mlp_c99(nm, 4, h_dims, w_arr, out_dir=None, bench_iters=200_000)
        nn_rows.append(
            {
                "name": nm,
                "label": lbl,
                "category": "NN_FP32",
                "num_params": int(w_arr.size),
                "weight_bytes": int(w_arr.size * 4),
                "benchmark": bm,
            }
        )
        print(
            f"  [{nm:22s}] params={w_arr.size:4d} ({w_arr.size * 4:4d} B fp32) | "
            f"Flash={bm['flash_total_bytes']:4d} B (.text={bm['text_bytes']}, .rdata={bm['rodata_bytes']}) | "
            f"Latency={bm['ns_per_step']:6.1f} ns/step (gcc -O2 + tanhf)",
            flush=True,
        )

    out = {
        "provenet": provenet_rows,
        "nn_baselines": nn_rows,
        "total_sec": round(time.perf_counter() - t_all, 2),
    }
    (brains_dir / "exp23_hw_export_benchmark.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"\nEXPERIMENT 23 COMPLETE in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
