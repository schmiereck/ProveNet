"""Benchmark-Runner für Experiment 28: Modulares & Hierarchisches CEGIS (Motor, 2D/3D Filter & Gate)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cegis_modular import (
    assemble_cegis_latent_genome,
    evolve_attention_gate_cegis,
    evolve_axis_filter_cegis,
    evolve_motor_servo_cegis,
    run_monolithic_latent_cegis_control,
    validate_and_export_cegis_robotics,
    verify_cegis_assembled_latent_formal,
)
from src.export import export_to_c99, measure_c_object_size
from src.topology import BatchedTopology, Ring1D
from src.visual_servo import build_motor_servo_cert_genome


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 28: Modulares & Hierarchisches CEGIS ===")

    # Task 1: Motor-Servo (Ring1D(2), 12-Bit, mod_len=4)
    t1_evo = evolve_motor_servo_cegis(use_cegis=False, pop_size=192, generations=160, mod_len=4, seed=42)
    t1_cegis = evolve_motor_servo_cegis(use_cegis=True, pop_size=192, generations=160, mod_len=4, seed=42)
    print(
        f"[Task 1 Motor] Evo-only: acc={t1_evo['eval_acc_1030']:.4f} proved={t1_evo['proved']} | "
        f"CEGIS: acc={t1_cegis['eval_acc_1030']:.4f} proved={t1_cegis['proved']} "
        f"@gen={t1_cegis['proved_gen']} ({t1_cegis['active_bytes']:.1f} B)"
    )

    # Task 2: 2D-Hex Achs-Filter (12-Bit, mod_len=4)
    t2_evo = evolve_axis_filter_cegis(use_cegis=False, isa_bits=12, pop_size=160, generations=140, mod_len=4, seed=42)
    t2_cegis = evolve_axis_filter_cegis(use_cegis=True, isa_bits=12, pop_size=160, generations=140, mod_len=4, seed=42)
    print(
        f"[Task 2 Hex2D] Evo-only: {t2_evo['exhaustive_acc']*100:.2f}% proved={t2_evo['proved']} | "
        f"CEGIS: {t2_cegis['exhaustive_acc']*100:.2f}% proved={t2_cegis['proved']} "
        f"@gen={t2_cegis['proved_gen']} ({t2_cegis['active_bytes']:.1f} B)"
    )

    # Task 3: 3D-FCC Achs-Filter (14-Bit, mod_len=4)
    t3_evo = evolve_axis_filter_cegis(use_cegis=False, isa_bits=14, pop_size=384, generations=280, mod_len=4, seed=42)
    t3_cegis = evolve_axis_filter_cegis(use_cegis=True, isa_bits=14, pop_size=384, generations=280, mod_len=4, seed=42)
    print(
        f"[Task 3 FCC3D] Evo-only: {t3_evo['exhaustive_acc']*100:.2f}% proved={t3_evo['proved']} | "
        f"CEGIS: {t3_cegis['exhaustive_acc']*100:.2f}% proved={t3_cegis['proved']} "
        f"@gen={t3_cegis['proved_gen']} ({t3_cegis['active_bytes']:.1f} B)"
    )

    # Task 4: Hierarchisches Gate-CEGIS + Assembly & Formal-Beweise (2D 5/5 & 3D 8/8)
    t4_gate = evolve_attention_gate_cegis(t2_cegis["genome"], pop_size=384, generations=240, seed=42)
    vis2d_g = assemble_cegis_latent_genome(t2_cegis["genome"], t4_gate["gate_words"], isa_bits=12)
    vis3d_g = assemble_cegis_latent_genome(t3_cegis["genome"], t4_gate["gate_words"], isa_bits=14)
    p2d = verify_cegis_assembled_latent_formal(vis2d_g, isa_bits=12, ax_len=4)
    p3d = verify_cegis_assembled_latent_formal(vis3d_g, isa_bits=14, ax_len=4)
    mono = run_monolithic_latent_cegis_control(pop_size=64, generations=40, seed=42)
    print(
        f"[Task 4 Gate ] proved={t4_gate['proved']} (L1@gen={t4_gate['l1_gen']}, total@gen={t4_gate['proved_gen']}) | "
        f"2D Formal={p2d['all_proved']} (5/5) | 3D Formal={p3d['all_proved']} (8/8) | "
        f"Monolithic Acc={mono['best_joint_exact_acc']*100:.2f}% proved={mono['proved']}"
    )

    # Robotik Closed-Loop (2D & 3D) + C99/Verilog Export + Objektgrößen-Vergleich (ohne .o auf Disk)
    export_dir = ROOT / "exports"
    rob = validate_and_export_cegis_robotics(t1_cegis["genome"], vis2d_g, vis3d_g, export_dir)

    exp25_ref_g = build_motor_servo_cert_genome()
    topo_m = BatchedTopology(Ring1D(2), 3)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)
        cegis_c = tmp_p / "cegis_motor_servo.c"
        cegis_c.write_text((export_dir / "cegis_motor_servo.c").read_text(encoding="utf-8"), encoding="utf-8")
        sz_cegis = measure_c_object_size(cegis_c)

        ref_c_src = export_to_c99(
            "ref_motor_servo", exp25_ref_g, topo_m, num_layers=1, coupling_mode="opcode",
            ticks=int(exp25_ref_g.shape[1]), out_cell=0, certificate_summary="Exp 25 Reference", isa_bits=12,
        )
        ref_c = tmp_p / "ref_motor_servo.c"
        ref_c.write_text(ref_c_src, encoding="utf-8")
        sz_ref = measure_c_object_size(ref_c)

    print(
        f"[Robotics 2D ] id={rob['closed_loop_2d']['id_clean']['capture_rate']*100:.1f}% "
        f"ood={rob['closed_loop_2d']['ood_quad']['capture_rate']*100:.1f}% "
        f"zs12={rob['closed_loop_2d']['zs_12x12']['capture_rate']*100:.1f}%"
    )
    print(
        f"[Robotics 3D ] id={rob['closed_loop_3d']['id_clean_6']['capture_rate']*100:.1f}% "
        f"ood={rob['closed_loop_3d']['ood_octants_6']['capture_rate']*100:.1f}% "
        f"zs8={rob['closed_loop_3d']['zs_8x8x8']['capture_rate']*100:.1f}%"
    )
    print(
        f"[Hardware C99] mismatches={rob['motor_c99']['mismatches']} | "
        f"CEGIS Flash: {t1_cegis['active_bytes']:.1f} B ({sz_cegis['text_bytes']} B .text) vs "
        f"Exp.25 Ref: 9.0 B ({sz_ref['text_bytes']} B .text)"
    )

    out_data = {
        "experiment": 28,
        "title": "Modulares & Hierarchisches CEGIS",
        "elapsed_sec": time.perf_counter() - t0,
        "task1_motor": {"evo_only": t1_evo, "cegis": t1_cegis},
        "task2_hex2d_filter": {"evo_only": t2_evo, "cegis": t2_cegis},
        "task3_fcc3d_filter": {"evo_only": t3_evo, "cegis": t3_cegis},
        "task4_gate": t4_gate,
        "formal_2d_latent": p2d,
        "formal_3d_latent": p3d,
        "monolithic_control": mono,
        "robotics_and_export": rob,
        "motor_rom_comparison": {
            "cegis_genome_bytes": float(t1_cegis["active_bytes"]),
            "cegis_genome_words": int(t1_cegis["active_words"]),
            "exp25_ref_genome_bytes": 9.0,
            "exp25_ref_genome_words": 6,
            "cegis_obj_size": sz_cegis,
            "exp25_ref_obj_size": sz_ref,
        },
        "assembled_shapes": {
            "vis2d": list(vis2d_g.shape),
            "vis3d": list(vis3d_g.shape),
        },
    }

    out_path = ROOT / "experiments" / "brains" / "exp28_cegis_modular.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_to_jsonable(out_data), indent=2), encoding="utf-8")
    print(f"Saved results to {out_path} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
