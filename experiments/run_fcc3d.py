"""Experiment 26 Runner: 3D-FCC Topologie (12 Nachbarn), 14-Bit ISA, 3D Welle & 3D Semantic Latent."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.fcc_tasks import (
    VisionPose3DMLP,
    build_fcc_wave_cert_genome,
    build_l2_mod_fcc_latent_cert_genome,
    evaluate_fcc_latent_provenet,
    evaluate_fcc_wave_scaling,
    evaluate_vision_pose_3d_mlp,
    export_fcc_latent_hw,
    sample_fcc_pose_batch,
    train_vision_pose_3d_mlp,
    verify_fcc_latent_formal,
    verify_fcc_wave_formal,
)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 26: 3D-FCC Topologie (12 Nachbarn) & 14-Bit ISA ===", flush=True)

    # Teil 1: 3D-FCC Hindernis-Wellenausbreitung
    print("\n[Teil 1] 3D-FCC Hindernis-Wellenausbreitung (4x4x4 -> 6x6x6 -> 8x8x8)...", flush=True)
    g_wave = build_fcc_wave_cert_genome(32)
    wave_words = int(np.count_nonzero(g_wave))
    wave_proof = verify_fcc_wave_formal(g_wave)
    wave_scaling: dict[str, dict[str, float]] = {}
    for nx in (4, 6, 8):
        ev = evaluate_fcc_wave_scaling(nx=nx, n_samples=100, wall_prob=0.82, sweeps=16, seed=100 + nx)
        wave_scaling[f"{nx}x{nx}x{nx}"] = ev
        print(
            f"  FCC {nx}x{nx}x{nx} ({int(ev['num_cells'])} cells): acc={ev['acc']:.4f} "
            f"(pos_rate={ev['pos_rate']:.3f}, ticks={int(ev['ticks'])})",
            flush=True,
        )
    print(f"  Wave Formal Proof: all_proved={wave_proof['all_proved']}", flush=True)

    # Teil 2: 3D-FCC Semantischer Latent Encoder vs. 3D-MLP
    print("\n[Teil 2] 3D-FCC Semantik-Latent-Encoder (Train 6x6x6 Octants (0,3,5,6) -> OOD & 8x8x8)...", flush=True)
    g_lat = build_l2_mod_fcc_latent_cert_genome()
    lat_words = int(np.count_nonzero(g_lat))
    lat_proof = verify_fcc_latent_formal(g_lat)

    tr_batch = sample_fcc_pose_batch(480, nx=6, octants=(0, 3, 5, 6), n_noise=0, rng=np.random.default_rng(11))
    reg_batches = {
        "id_clean": sample_fcc_pose_batch(160, nx=6, octants=(0, 3, 5, 6), n_noise=0, rng=np.random.default_rng(21)),
        "id_noisy3": sample_fcc_pose_batch(160, nx=6, octants=(0, 3, 5, 6), n_noise=3, isolated_noise=True, rng=np.random.default_rng(22)),
        "ood_octants": sample_fcc_pose_batch(160, nx=6, octants=(1, 2, 4, 7), n_noise=3, isolated_noise=True, rng=np.random.default_rng(23)),
        "zs_8x8x8": sample_fcc_pose_batch(160, nx=8, octants=(0, 1, 2, 3, 4, 5, 6, 7), n_noise=3, isolated_noise=True, rng=np.random.default_rng(24)),
    }

    pn_lat_res: dict[str, dict[str, float]] = {}
    for r_name, r_batch in reg_batches.items():
        pn_lat_res[r_name] = evaluate_fcc_latent_provenet(g_lat, r_batch, ticks=119)

    mlp = VisionPose3DMLP(in_cells=tr_batch.voxels.shape[1], hidden=96, rng=np.random.default_rng(31))
    mlp_losses = train_vision_pose_3d_mlp(mlp, tr_batch, epochs=140, lr=5e-3)
    mlp_res: dict[str, dict[str, float]] = {}
    for r_name in ("id_clean", "id_noisy3", "ood_octants"):
        mlp_res[r_name] = evaluate_vision_pose_3d_mlp(mlp, reg_batches[r_name])

    for r_name in ("id_clean", "id_noisy3", "ood_octants", "zs_8x8x8"):
        pn_r = pn_lat_res[r_name]
        mlp_s = f" | MLP Joint={mlp_res[r_name]['joint_exact_acc']:.4f}" if r_name in mlp_res else " | MLP N/A (fixed 108)"
        print(
            f"  [{r_name:<11}] ProveNet Joint={pn_r['joint_exact_acc']:.4f} (Cls={pn_r['class_acc']:.4f}, L1={pn_r['pos_l1_err']:.3f}){mlp_s}",
            flush=True,
        )
    print(f"  3D Latent Formal Proof: 8/8 all_proved={lat_proof['all_proved']}", flush=True)

    # Bare-Metal 14-Bit C99 & Verilog-2001 Export
    print("\nExporting 14-Bit 3D-FCC C99 + Verilog-2001 (exports/fcc3d_latent_cert.*)...", flush=True)
    hw = export_fcc_latent_hw(_PROJECT_ROOT / "exports", n_test=60, seed=505)
    print(
        f"  14-Bit C99 Mismatches={hw['c99']['mismatches']}/{hw['c99']['vectors_checked']} "
        f"| Flash={hw['c99']['flash_total_bytes']} B | Latency={hw['c99']['ns_per_step']:.0f} ns",
        flush=True,
    )

    payload = {
        "wave_scaling": {
            "active_words": wave_words,
            "active_bytes_14bit": round(wave_words * 14.0 / 8.0, 2),
            "proof": wave_proof,
            "regimes": wave_scaling,
        },
        "latent_3d": {
            "active_words": lat_words,
            "active_bytes_14bit": round(lat_words * 14.0 / 8.0, 2),
            "proof": lat_proof,
            "provenet_regimes": pn_lat_res,
            "mlp_3d": {
                "num_params": mlp.num_params,
                "size_bytes": mlp.size_bytes,
                "final_train_loss": float(mlp_losses[-1]),
                "regimes": mlp_res,
            },
            "genome": g_lat.tolist(),
        },
        "hardware_export": hw,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    out_path = brains_dir / "exp26_fcc3d.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
