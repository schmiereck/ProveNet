"""Tests für Experiment 26: 3D-FCC Topologie (12 Nachbarn), 14-Bit ISA & 3D Latent Encoder."""

from pathlib import Path
import tempfile

import numpy as np
import pytest

from src.export import compile_and_verify_c99, export_to_c99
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
from src.isa import (
    Op,
    Src14,
    decode_instructions_14,
    disassemble_instruction_14,
    encode_instruction_14,
    step_layer,
)
from src.stack import LayerStack
from src.topology import FCCGrid3D


def test_fcc3d_symmetry_and_12_neighbors() -> None:
    for nx, ny, nz in ((4, 4, 4), (6, 6, 6), (4, 6, 8)):
        g = FCCGrid3D(nx, ny, nz)
        assert g.num_cells == (nx * ny * nz) // 2
        assert g.num_neighbors == 12
        assert g.neighbors.shape == (g.num_cells, 12)
        assert g.neighbor_table_12.shape == (g.num_cells, 12)
        for u in range(g.num_cells):
            nbs = g.neighbors[u]
            assert len(set(int(v) for v in nbs)) == 12
            assert u not in nbs
            for k in range(12):
                v = int(nbs[k])
                assert int(g.neighbors[v, (k + 6) % 12]) == u

    with pytest.raises(ValueError):
        FCCGrid3D(4, 5, 4)
    with pytest.raises(ValueError):
        FCCGrid3D(2, 4, 4)


def test_isa14_roundtrip_all_opcodes_and_totality() -> None:
    w = encode_instruction_14(Op.ADD, Src14.N11, 1, Src14.N7, 0)
    assert disassemble_instruction_14(int(w)) == "ADD(~N11, N7)"
    op, sa, na, sb, nb = decode_instructions_14(np.array([w], dtype=np.uint16))
    assert int(op[0]) == Op.ADD and int(sa[0]) == Src14.N11 and bool(na[0]) is True
    assert int(sb[0]) == Src14.N7 and bool(nb[0]) is False

    topo = FCCGrid3D(4, 4, 4)
    rng = np.random.default_rng(123)
    o = rng.integers(0, 65536, size=topo.num_cells, dtype=np.uint16)
    cond = rng.integers(0, 2, size=topo.num_cells, dtype=bool)
    i_down = rng.integers(0, 65536, size=topo.num_cells, dtype=np.uint16)
    # Test N11 read & reserved channels 14/15
    i_up = np.full(topo.num_cells, encode_instruction_14(Op.XOR, Src14.N11, 0, 15, 0), dtype=np.uint16)
    new_o, _, _, _ = step_layer(o, cond, i_down, i_up, topo, isa_bits=14)
    expected = o[topo.neighbors[:, 11]] ^ i_down
    assert np.array_equal(new_o, expected)

    # C99 14-Bit All-16-Opcode-Test auf FCCGrid3D(4, 4, 4)
    g14 = np.zeros((1, 16), dtype=np.uint16)
    for k in range(16):
        g14[0, k] = encode_instruction_14(Op(k), (k * 3) % 16, k & 1, (k * 5 + 2) % 16, (k >> 1) & 1)
    c14 = export_to_c99("fcc_ops14", g14, topo, num_layers=1, coupling_mode="opcode", ticks=16, isa_bits=14)
    inputs = rng.integers(0, 65536, size=(12, topo.num_cells), dtype=np.uint16)
    res_c = compile_and_verify_c99(c14, "fcc_ops14", g14, topo, inputs, num_layers=1, ticks=16, bench_iters=500, isa_bits=14)
    assert res_c["mismatches"] == 0


def test_fcc3d_wave_scaling_and_formal_proof() -> None:
    proof_w = verify_fcc_wave_formal()
    assert proof_w["all_proved"] is True
    assert proof_w["12dir_propagation"]["dirs_proved"] == 12

    for nx in (4, 6, 8):
        ev = evaluate_fcc_wave_scaling(nx=nx, n_samples=24, wall_prob=0.82, sweeps=16, seed=10 + nx)
        assert ev["acc"] == 1.0, f"FCC wave nx={nx} failed: {ev}"


def test_fcc3d_latent_formal_ood_and_c99_export() -> None:
    g = build_l2_mod_fcc_latent_cert_genome()
    proof = verify_fcc_latent_formal(g)
    assert proof["all_proved"] is True, f"Formal 3D FCC latent proof failed: {proof}"

    b_id = sample_fcc_pose_batch(32, nx=6, octants=(0, 3, 5, 6), n_noise=0, rng=np.random.default_rng(1))
    b_noise = sample_fcc_pose_batch(32, nx=6, octants=(0, 3, 5, 6), n_noise=3, rng=np.random.default_rng(2))
    b_ood = sample_fcc_pose_batch(32, nx=6, octants=(1, 2, 4, 7), n_noise=3, rng=np.random.default_rng(3))
    b_zs = sample_fcc_pose_batch(32, nx=8, octants=(0, 1, 2, 3, 4, 5, 6, 7), n_noise=3, rng=np.random.default_rng(4))

    for name, batch in (("id", b_id), ("noise", b_noise), ("ood", b_ood), ("zs8", b_zs)):
        ev = evaluate_fcc_latent_provenet(g, batch, ticks=119)
        assert ev["joint_exact_acc"] >= 0.99, f"{name}: {ev}"

    mlp = VisionPose3DMLP(in_cells=b_id.voxels.shape[1], hidden=32, rng=np.random.default_rng(5))
    losses = train_vision_pose_3d_mlp(mlp, b_id, epochs=40, lr=5e-3)
    assert losses[-1] < losses[0]
    _ = evaluate_vision_pose_3d_mlp(mlp, b_ood)

    with tempfile.TemporaryDirectory() as tmp_d:
        hw = export_fcc_latent_hw(Path(tmp_d), n_test=16, seed=77)
    assert hw["c99"]["mismatches"] == 0
