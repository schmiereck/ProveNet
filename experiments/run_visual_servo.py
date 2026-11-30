"""Experiment 25 Runner: End-to-End 2D Visual-Servoing (Kamera -> Latent -> Motor) & Bare-Metal C99."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.compression_tasks import build_l2_mod_latent_cert_genome
from src.visual_servo import (
    VisualServoConfig,
    VisionServoCNN,
    VisionServoMLP,
    build_motor_servo_cert_genome,
    export_and_verify_visual_servo_hw,
    run_closed_loop_nn,
    run_closed_loop_provenet,
    train_vision_servo_nn,
    verify_visual_servo_formal,
)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 25: End-to-End 2D Visual-Servoing (Kamera -> Latent -> Motor) ===", flush=True)

    vg = build_l2_mod_latent_cert_genome()
    mg = build_motor_servo_cert_genome()
    v_words = int(np.count_nonzero(vg))
    m_words = int(np.count_nonzero(mg))

    regimes = [
        VisualServoConfig("id_clean", height=8, width=8, quadrants=(0, 3), n_noise=0, steps=24, move_every=4, n_episodes=60, vision_ticks=44),
        VisualServoConfig("id_noisy3", height=8, width=8, quadrants=(0, 3), n_noise=3, steps=24, move_every=4, n_episodes=60, vision_ticks=44),
        VisualServoConfig("ood_quad", height=8, width=8, quadrants=(1, 2), n_noise=3, steps=24, move_every=4, n_episodes=60, vision_ticks=44),
        VisualServoConfig("zs_12x12", height=12, width=12, quadrants=(0, 1, 2, 3), n_noise=3, steps=32, move_every=4, n_episodes=60, vision_ticks=44),
    ]

    # 1. NN Baselines (nur auf sauberen Q0/Q3 8x8 Kamera-Frames trainiert)
    mlp = VisionServoMLP(8, 8, hidden=64, rng=np.random.default_rng(11))
    cnn = VisionServoCNN(8, 8, channels=8, rng=np.random.default_rng(12))
    print(f"Training VisionServoMLP ({mlp.num_params} params / {mlp.size_bytes} B)...", flush=True)
    mlp_losses = train_vision_servo_nn(mlp, n_samples=480, quadrants=(0, 3), epochs=140, lr=5e-3, seed=19)
    print(f"Training VisionServoCNN ({cnn.num_params} params / {cnn.size_bytes} B)...", flush=True)
    cnn_losses = train_vision_servo_nn(cnn, n_samples=480, quadrants=(0, 3), epochs=140, lr=5e-3, seed=23)

    # 2. Closed-Loop Benchmarks über alle 4 Regimes
    pn_res: dict[str, dict[str, float]] = {}
    mlp_res: dict[str, dict[str, float]] = {}
    cnn_res: dict[str, dict[str, float]] = {}
    for cfg in regimes:
        pn_res[cfg.name] = run_closed_loop_provenet(cfg, vision_genome=vg, motor_genome=mg, seed=404)
        mlp_res[cfg.name] = run_closed_loop_nn(mlp, cfg, seed=404)
        cnn_res[cfg.name] = run_closed_loop_nn(cnn, cfg, seed=404)
        print(
            f"  [{cfg.name:<9}] ProveNet Cap={pn_res[cfg.name]['capture_rate']:.3f} L1={pn_res[cfg.name]['mean_final_l1']:.2f} "
            f"| CNN Cap={cnn_res[cfg.name]['capture_rate']:.3f} L1={cnn_res[cfg.name]['mean_final_l1']:.2f} "
            f"| MLP Cap={mlp_res[cfg.name]['capture_rate']:.3f} L1={mlp_res[cfg.name]['mean_final_l1']:.2f}",
            flush=True,
        )

    # 3. Formale Verifikation (Vision 5/5 + Motor & Lyapunov 4/4)
    print("\nRunning formal End-to-End verification (src/prove.py)...", flush=True)
    proof = verify_visual_servo_formal(vg, mg)
    print(f"  All 9 Theorems PROVED={proof['all_proved']}", flush=True)
    for k, v in proof["motor"].items():
        print(f"    {k}: {v['status']} via {v['tier']} ({v['time_sec']:.4f}s)", flush=True)

    # 4. Bare-Metal C99 & Verilog Export + E2E GCC-Verifikation
    print("\nExporting & compiling C99 + Verilog-2001 (exports/visual_servo_*)...", flush=True)
    hw = export_and_verify_visual_servo_hw(_PROJECT_ROOT / "exports", n_test_frames=100, seed=303)
    print(
        f"  E2E C99 Mismatches={hw['e2e_c99']['mismatches']}/{hw['e2e_c99']['frames_checked']} "
        f"| Flash={hw['e2e_c99']['flash_total_bytes']} B | Latency={hw['e2e_c99']['us_per_frame']:.2f} us/frame",
        flush=True,
    )

    out_payload = {
        "provenet": {
            "vision_active_words": v_words,
            "motor_active_words": m_words,
            "total_active_words": v_words + m_words,
            "total_rom_bytes": round((v_words + m_words) * 1.5, 1),
            "regimes": pn_res,
            "vision_genome": vg.tolist(),
            "motor_genome": mg.tolist(),
        },
        "baselines": {
            "mlp": {
                "num_params": mlp.num_params,
                "size_bytes": mlp.size_bytes,
                "final_train_loss": float(mlp_losses[-1]),
                "regimes": mlp_res,
            },
            "cnn": {
                "num_params": cnn.num_params,
                "size_bytes": cnn.size_bytes,
                "final_train_loss": float(cnn_losses[-1]),
                "regimes": cnn_res,
            },
        },
        "formal_proof": proof,
        "hardware_export": hw,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    out_path = brains_dir / "exp25_visual_servo.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({out_payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
