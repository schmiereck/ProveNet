"""Experiment 24 (Track D): Algorithmische MDL-Kompression & Visueller Latent-Space-Encoder."""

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

from src.compression_tasks import (
    VisionPoseCNN,
    VisionPoseMLP,
    _stream_predict_provenet_pop,
    build_l2_mod_latent_cert_genome,
    build_xorshift_cert_genome,
    evaluate_latent_provenet,
    evaluate_orient_l1,
    evaluate_vision_pose_nn,
    evolve_orient_l1_baseline,
    evolve_stream_predictor,
    generate_pendulum_stream,
    generate_xorshift_stream,
    measure_mdl_bytes,
    sample_camera_pose_batch,
    train_mlp_stream_predictor,
    train_vision_pose_nn,
    verify_latent_encoder_formal,
    verify_xorshift_predictor_formal,
)


def _strip_preds(d: dict[str, Any]) -> dict[str, float]:
    return {
        "class_acc": float(d["class_acc"]),
        "pos_exact_acc": float(d["pos_exact_acc"]),
        "pos_l1_err": float(d["pos_l1_err"]),
        "joint_exact_acc": float(d["joint_exact_acc"]),
    }


def main() -> None:
    brains_dir = _PROJECT_ROOT / "experiments" / "brains"
    brains_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # -----------------------------------------------------------------------
    # Teil 1: Prädiktive MDL-Kompression (Kolmogorov vs. Statistische Packer)
    # -----------------------------------------------------------------------
    print("=== Teil 1: Track D Algorithmische MDL-Kompression (Train 1024 -> Unseen Test 1024) ===", flush=True)
    mdl_results: dict[str, Any] = {}

    for stream_name, gen_fn, res_mode, n_gen in (
        ("arx_chaotic", generate_xorshift_stream, "xor", 160),
        ("pendulum_traj", generate_pendulum_stream, "sub", 100),
    ):
        s_tr = gen_fn(1024, seed=42)
        s_te = gen_fn(1024, seed=99)

        mlp_res = train_mlp_stream_predictor(
            s_tr, s_te, residual_mode=res_mode, hidden=16, epochs=140, seed=42
        )
        evo_res = evolve_stream_predictor(
            s_tr, residual_mode=res_mode, pop_size=128 if res_mode == "xor" else 96,
            generations=n_gen, mod_len=4, seed=42,
        )
        evo_preds_te = _stream_predict_provenet_pop(evo_res["genome"][None, ...], s_te)[0]
        evo_mdl = measure_mdl_bytes(
            s_te, evo_preds_te, model_bytes=float(evo_res["active_bytes"]), residual_mode=res_mode
        )

        entry: dict[str, Any] = {
            "raw_bytes": evo_mdl["raw_bytes"],
            "zlib_raw_bytes": evo_mdl["zlib_raw_bytes"],
            "lzma_raw_bytes": evo_mdl["lzma_raw_bytes"],
            "delta_zlib_bytes": evo_mdl["delta_zlib_bytes"],
            "mlp": mlp_res,
            "provenet_evo": {
                "active_words": evo_res["active_words"],
                "active_bytes": evo_res["active_bytes"],
                "disasm": evo_res["disasm"],
                "genome": evo_res["genome"].tolist(),
                **evo_mdl,
            },
        }
        if stream_name == "arx_chaotic":
            g_cert = build_xorshift_cert_genome(4)
            v_arx = verify_xorshift_predictor_formal(g_cert)
            cert_preds_te = _stream_predict_provenet_pop(g_cert[None, ...], s_te)[0]
            cert_mdl = measure_mdl_bytes(s_te, cert_preds_te, model_bytes=7.5, residual_mode="xor")
            entry["provenet_cert"] = {
                "active_words": 5,
                "active_bytes": 7.5,
                "proof": v_arx,
                **cert_mdl,
            }
            print(
                f"  [{stream_name}] Raw={cert_mdl['raw_bytes']:.0f} B | zlib={cert_mdl['zlib_raw_bytes']:.0f} B | "
                f"LZMA={cert_mdl['lzma_raw_bytes']:.0f} B | MLP={mlp_res['mdl_bytes']:.1f} B | "
                f"Evo={evo_mdl['mdl_bytes']:.1f} B ({evo_res['active_bytes']} B) | "
                f"Cert={cert_mdl['mdl_bytes']:.1f} B ({cert_mdl['compression_ratio']:.1f}x, exact={cert_mdl['exact_match']:.3f}, {v_arx['status']})",
                flush=True,
            )
        else:
            print(
                f"  [{stream_name}] Raw={evo_mdl['raw_bytes']:.0f} B | zlib={evo_mdl['zlib_raw_bytes']:.0f} B | "
                f"LZMA={evo_mdl['lzma_raw_bytes']:.0f} B | Delta+z={evo_mdl['delta_zlib_bytes']:.0f} B | "
                f"MLP={mlp_res['mdl_bytes']:.1f} B | ProveNet-Evo={evo_mdl['mdl_bytes']:.1f} B ({evo_res['active_bytes']} B, {evo_mdl['compression_ratio']:.1f}x, MAE={evo_mdl['signed_mae']:.1f})",
                flush=True,
            )
        mdl_results[stream_name] = entry

    # -----------------------------------------------------------------------
    # Teil 2: Visuelle Semantik-Kompression (Kamera -> 16-Bit Latent Pose & Klasse)
    # -----------------------------------------------------------------------
    print("\n=== Teil 2: Robotik-Kamera Semantic Latent Compression (8x8 Train Q0/Q3 -> OOD & 12x12) ===", flush=True)
    tr_scene = sample_camera_pose_batch(400, 8, 8, quadrants=(0, 3), n_noise=0, rng=np.random.default_rng(101))
    te_regimes = {
        "id_clean": sample_camera_pose_batch(200, 8, 8, quadrants=(0, 3), n_noise=0, rng=np.random.default_rng(201)),
        "id_noise_iso": sample_camera_pose_batch(200, 8, 8, quadrants=(0, 3), n_noise=3, isolated_noise=True, rng=np.random.default_rng(202)),
        "id_noise_raw": sample_camera_pose_batch(200, 8, 8, quadrants=(0, 3), n_noise=3, isolated_noise=False, rng=np.random.default_rng(203)),
        "ood_quads": sample_camera_pose_batch(200, 8, 8, quadrants=(1, 2), n_noise=2, isolated_noise=True, rng=np.random.default_rng(204)),
        "scale_12x12": sample_camera_pose_batch(200, 12, 12, quadrants=(0, 1, 2, 3), n_noise=3, isolated_noise=True, rng=np.random.default_rng(205)),
    }

    # A) ProveNet L2_mod_latent_cert (Modulative Attention + Flood)
    g_lat = build_l2_mod_latent_cert_genome()
    lat_active = int(np.count_nonzero(g_lat))
    lat_proofs = verify_latent_encoder_formal(g_lat)
    pn_lat_res: dict[str, Any] = {
        "active_words": lat_active,
        "active_bytes": round(lat_active * 1.5, 1),
        "proofs": lat_proofs,
        "regimes": {},
    }
    for r_name, r_batch in te_regimes.items():
        ev = evaluate_latent_provenet(g_lat, r_batch, num_layers=2, coupling_mode="modulative", ticks=44)
        pn_lat_res["regimes"][r_name] = _strip_preds(ev)
    print(
        f"  [L2_mod_latent_cert] {lat_active}W ({lat_active*1.5:.1f} B) | all_proved={lat_proofs['all_proved']} | "
        f"ID={pn_lat_res['regimes']['id_clean']['joint_exact_acc']:.4f} | "
        f"Noise3={pn_lat_res['regimes']['id_noise_iso']['joint_exact_acc']:.4f} | "
        f"RawNoise3={pn_lat_res['regimes']['id_noise_raw']['joint_exact_acc']:.4f} | "
        f"OOD_Q1Q2={pn_lat_res['regimes']['ood_quads']['joint_exact_acc']:.4f} | "
        f"12x12={pn_lat_res['regimes']['scale_12x12']['joint_exact_acc']:.4f}",
        flush=True,
    )

    # B) Freies L1_hom Orientierungs-Baseline (ohne Handcraft)
    l1_evo = evolve_orient_l1_baseline(tr_scene, pop_size=48, generations=40, mod_len=16, seed=77)
    l1_regimes: dict[str, float] = {}
    for r_name, r_batch in te_regimes.items():
        l1_regimes[r_name] = evaluate_orient_l1(l1_evo["genome"], r_batch)
    print(f"  [L1_hom_evo orient ] ID={l1_regimes['id_clean']:.4f} | OOD={l1_regimes['ood_quads']:.4f} | 12x12={l1_regimes['scale_12x12']:.4f}", flush=True)

    # C) VisionPoseMLP & VisionPoseCNN (NumPy Backprop + Adam)
    mlp_pose = VisionPoseMLP(8, 8, hidden=64, rng=np.random.default_rng(11))
    train_vision_pose_nn(mlp_pose, tr_scene, epochs=180, lr=6e-3)
    mlp_regimes: dict[str, Any] = {}
    for r_name, r_batch in te_regimes.items():
        mlp_regimes[r_name] = (
            evaluate_vision_pose_nn(mlp_pose, r_batch) if r_name != "scale_12x12" else None
        )
    print(
        f"  [VisionPoseMLP {mlp_pose.size_bytes:4d} B] ID={mlp_regimes['id_clean']['joint_exact_acc']:.4f} | "
        f"Noise3={mlp_regimes['id_noise_iso']['joint_exact_acc']:.4f} | "
        f"OOD_Q1Q2={mlp_regimes['ood_quads']['joint_exact_acc']:.4f} | 12x12=N/A",
        flush=True,
    )

    cnn_pose = VisionPoseCNN(8, 8, channels=8, rng=np.random.default_rng(22))
    train_vision_pose_nn(cnn_pose, tr_scene, epochs=180, lr=6e-3)
    cnn_regimes: dict[str, Any] = {}
    for r_name, r_batch in te_regimes.items():
        cnn_regimes[r_name] = (
            evaluate_vision_pose_nn(cnn_pose, r_batch) if r_name != "scale_12x12" else None
        )
    print(
        f"  [VisionPoseCNN {cnn_pose.size_bytes:4d} B] ID={cnn_regimes['id_clean']['joint_exact_acc']:.4f} | "
        f"Noise3={cnn_regimes['id_noise_iso']['joint_exact_acc']:.4f} | "
        f"OOD_Q1Q2={cnn_regimes['ood_quads']['joint_exact_acc']:.4f} | 12x12=N/A",
        flush=True,
    )

    out = {
        "mdl_compression": mdl_results,
        "visual_latent": {
            "provenet_l2_mod_cert": pn_lat_res,
            "provenet_l1_hom_evo_orient": {
                "active_words": int(np.count_nonzero(l1_evo["genome"])),
                "class_acc": l1_regimes,
            },
            "vision_pose_mlp": {
                "num_params": mlp_pose.num_params,
                "size_bytes": mlp_pose.size_bytes,
                "regimes": mlp_regimes,
            },
            "vision_pose_cnn": {
                "num_params": cnn_pose.num_params,
                "size_bytes": cnn_pose.size_bytes,
                "regimes": cnn_regimes,
            },
        },
        "total_sec": round(time.perf_counter() - t_all, 2),
    }
    (brains_dir / "exp24_compression_and_latent.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"\nEXPERIMENT 24 COMPLETE in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
