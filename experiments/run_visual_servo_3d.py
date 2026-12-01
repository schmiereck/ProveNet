"""Experiment 27 Runner: 3D-FCC End-to-End Visual-Servoing (3D Voxel -> 3D Latent -> 4-Achsen Motor)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.fcc_tasks import build_l2_mod_fcc_latent_cert_genome
from src.visual_servo import build_motor_servo_cert_genome
from src.visual_servo_3d import (
    VisualServo3DConfig,
    VisionServo3DMLP,
    export_and_verify_visual_servo_3d_hw,
    run_closed_loop_3d_nn,
    run_closed_loop_3d_provenet,
    train_vision_servo_3d_nn,
    verify_visual_servo_3d_formal,
)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 27: 3D-FCC End-to-End Visual-Servoing (3D Voxel -> Latent -> 4-Achsen Motor) ===", flush=True)

    vg = build_l2_mod_fcc_latent_cert_genome()
    mg = build_motor_servo_cert_genome()
    v_words = int(np.count_nonzero(vg))
    m_words = int(np.count_nonzero(mg))
    total_rom_bytes = round(v_words * 1.75 + m_words * 1.5, 2)  # 428.75 + 9.0 = 437.75 B

    regimes = [
        VisualServo3DConfig("id_clean_6", nx=6, octants=(0, 3, 5, 6), n_noise=0, steps=24, move_every=4, n_episodes=50, vision_ticks=119),
        VisualServo3DConfig("id_noisy4_6", nx=6, octants=(0, 3, 5, 6), n_noise=4, steps=24, move_every=4, n_episodes=50, vision_ticks=119),
        VisualServo3DConfig("ood_octants_6", nx=6, octants=(1, 2, 4, 7), n_noise=4, steps=24, move_every=4, n_episodes=50, vision_ticks=119),
        VisualServo3DConfig("zs_8x8x8", nx=8, octants=(0, 1, 2, 3, 4, 5, 6, 7), n_noise=4, steps=32, move_every=4, n_episodes=50, vision_ticks=119),
    ]

    mlp = VisionServo3DMLP(in_cells=108, hidden=96, rng=np.random.default_rng(17))
    print(f"Training VisionServo3DMLP ({mlp.num_params} params / {mlp.size_bytes} B) on clean 6x6x6 octants (0,3,5,6)...", flush=True)
    mlp_losses = train_vision_servo_3d_nn(mlp, n_samples=480, octants=(0, 3, 5, 6), epochs=140, lr=5e-3, seed=61)

    pn_res: dict[str, dict[str, float]] = {}
    mlp_res: dict[str, dict[str, float]] = {}
    for cfg in regimes:
        pn_res[cfg.name] = run_closed_loop_3d_provenet(cfg, vision_genome=vg, motor_genome=mg, seed=808)
        mlp_res[cfg.name] = run_closed_loop_3d_nn(mlp, cfg, seed=808)
        print(
            f"  [{cfg.name:<13}] ProveNet Cap={pn_res[cfg.name]['capture_rate']:.3f} L1={pn_res[cfg.name]['mean_final_l1']:.2f} "
            f"| 3D-MLP Cap={mlp_res[cfg.name]['capture_rate']:.3f} L1={mlp_res[cfg.name]['mean_final_l1']:.2f}",
            flush=True,
        )

    print("\nRunning formal End-to-End 3D verification (8/8 3D-FCC + 4/4 Motor)...", flush=True)
    proof = verify_visual_servo_3d_formal()
    print(f"  Proved={proof['proved_count']}/12 | all_proved={proof['all_proved']}", flush=True)

    print("\nExporting & verifying combined 14-Bit + 12-Bit C99 (exports/fcc3d_latent_cert.c + visual_servo_3d_motor.c)...", flush=True)
    hw = export_and_verify_visual_servo_3d_hw(_PROJECT_ROOT / "exports", n_test_frames=60, seed=707)
    print(
        f"  E2E 3D C99 Mismatches={hw['e2e_c99']['mismatches']}/{hw['e2e_c99']['frames_checked']} "
        f"| Flash={hw['e2e_c99']['flash_total_bytes']} B | Latency={hw['e2e_c99']['us_per_frame']:.1f} us/frame",
        flush=True,
    )

    payload = {
        "provenet_3d": {
            "vision_words_14bit": v_words,
            "vision_bytes_14bit": round(v_words * 1.75, 2),
            "motor_words_12bit": m_words,
            "motor_bytes_12bit": round(m_words * 1.5, 2),
            "total_rom_bytes": total_rom_bytes,
            "regimes": pn_res,
        },
        "mlp_3d": {
            "num_params": mlp.num_params,
            "size_bytes": mlp.size_bytes,
            "final_train_loss": float(mlp_losses[-1]),
            "regimes": mlp_res,
        },
        "formal_proof": proof,
        "hardware_export": hw,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    out_path = brains_dir / "exp27_visual_servo_3d.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
