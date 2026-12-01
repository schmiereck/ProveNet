"""Echtzeit Bare-Metal C99 DLL & Referenz-Engine für die CEGIS-synthetisierten Robotik-Gehirne."""

from __future__ import annotations

import atexit
import ctypes
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from src.cegis_modular import assemble_cegis_latent_genome
from src.compression_tasks import decode_latent_words
from src.export import export_to_c99
from src.isa import Op, Src, encode_instruction
from src.stack import LayerStack
from src.topology import BatchedTopology, HexGrid2D, Ring1D


_EXP28_JSON = Path(__file__).resolve().parent.parent / "experiments" / "brains" / "exp28_cegis_modular.json"


def _fallback_cegis_genomes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministischer Fallback der exakt in Exp. 28 CEGIS-entdeckten & bewiesenen Genome."""
    # Task 1 Motor-Servo (4 Worte = 6.0 B): OR(~N2,N3) | SHL(~down,~N2) | ADD(N3,~o) | AND(~N0,~N5)
    motor = np.array(
        [[
            encode_instruction(Op.OR, Src.N2, 1, Src.N3, 0),
            encode_instruction(Op.SHL, Src.DOWN, 1, Src.N2, 1),
            encode_instruction(Op.ADD, Src.N3, 0, Src.O, 1),
            encode_instruction(Op.AND, Src.N0, 1, Src.N5, 1),
        ]],
        dtype=np.uint16,
    )
    # Task 2 2D-Hex Filter (4 Worte): NOP | ROR(~down,N2) | AND(down,~N3) | AND(o,N0)
    f2d = np.array(
        [[
            encode_instruction(Op.NOP),
            encode_instruction(Op.ROR, Src.DOWN, 1, Src.N2, 0),
            encode_instruction(Op.AND, Src.DOWN, 0, Src.N3, 1),
            encode_instruction(Op.AND, Src.O, 0, Src.N0, 0),
        ]],
        dtype=np.uint16,
    )
    # Task 4 Attention Gate (6 Worte): ROR(o,~N2) | COND_EQ(down,o) | SELECT(o,~o) | SELECT(down,~o) | COND_EQ(o,~o) | SHL(down,N0)
    gate = np.array(
        [
            encode_instruction(Op.ROR, Src.O, 0, Src.N2, 1),
            encode_instruction(Op.COND_EQ, Src.DOWN, 0, Src.O, 0),
            encode_instruction(Op.SELECT, Src.O, 0, Src.O, 1),
            encode_instruction(Op.SELECT, Src.DOWN, 0, Src.O, 1),
            encode_instruction(Op.COND_EQ, Src.O, 0, Src.O, 1),
            encode_instruction(Op.SHL, Src.DOWN, 0, Src.N0, 0),
        ],
        dtype=np.uint16,
    )
    return motor, f2d, gate


def get_certified_cegis_2d_genomes() -> tuple[np.ndarray, np.ndarray, int, int]:
    """Lädt das in Exp. 28 CEGIS-synthetisierte & bewiesene 2D-Vision- + Motor-Gehirn."""
    if _EXP28_JSON.exists():
        data = json.loads(_EXP28_JSON.read_text(encoding="utf-8"))
        motor = np.asarray(data["task1_motor"]["cegis"]["genome"], dtype=np.uint16)
        f2d = np.asarray(data["task2_hex2d_filter"]["cegis"]["genome"], dtype=np.uint16)
        gate = np.asarray(data["task4_gate"]["gate_words"], dtype=np.uint16)
    else:
        motor, f2d, gate = _fallback_cegis_genomes()

    vis2d_g = assemble_cegis_latent_genome(f2d, gate.tolist(), isa_bits=12)
    vis_ticks = 67
    mot_ticks = int(motor.shape[1])
    return vis2d_g, motor, vis_ticks, mot_ticks


def export_realtime_servo_c99(
    height: int = 12,
    width: int = 12,
    out_path: Path | None = None,
) -> str:
    """Erzeugt den kombinierten Bare-Metal C99-Kernel (`cegis_vis2d` + `cegis_motor`) mit DLL-API."""
    vis2d_g, motor_g, vis_ticks, mot_ticks = get_certified_cegis_2d_genomes()
    hex_topo = HexGrid2D(width, height)
    mot_topo = BatchedTopology(Ring1D(2), 3)

    vis_src = export_to_c99(
        "cegis_vis2d",
        vis2d_g,
        hex_topo,
        num_layers=2,
        coupling_mode="modulative",
        ticks=vis_ticks,
        out_cell=0,
        certificate_summary="Exp. 28 CEGIS 2D Latent (5/5 PROVED)",
        isa_bits=12,
    )
    mot_src = export_to_c99(
        "cegis_motor",
        motor_g,
        mot_topo,
        num_layers=1,
        coupling_mode="opcode",
        ticks=mot_ticks,
        out_cell=0,
        certificate_summary="Exp. 28 CEGIS Motor Servo (6.0 B, 2^30 PROVED)",
        isa_bits=12,
    )
    # Entferne doppeltes #include <stdint.h> in zweiter Hälfte
    mot_src_clean = mot_src.replace("#include <stdint.h>\n", "", 1)

    wrapper = f"""
/* --------------------------------------------------------------------------
 * Echtzeit-DLL/ROS2 Wrapper: Kamera-Hex-Retina -> CEGIS Latent -> Motor
 * -------------------------------------------------------------------------- */
#include <string.h>

#ifdef _WIN32
#define PROVENET_API __declspec(dllexport)
#else
#define PROVENET_API __attribute__((visibility("default")))
#endif

static int16_t decode_orient_code(uint16_t l1_word) {{
    uint16_t ob = (uint16_t)((l1_word >> 1u) & 0x7u);
    switch (ob) {{
        case 4u: return 0;
        case 2u: return 1;
        case 1u: return 2;
        case 7u: return 3;
        default: return -1;
    }}
}}

static int16_t sign_i16(int16_t x) {{
    if (x > 0) return 1;
    if (x < 0) return -1;
    return 0;
}}

PROVENET_API void provenet_servo_step(
    const uint16_t *sensor_words,
    uint16_t robot_r,
    uint16_t robot_c,
    uint16_t robot_ori,
    uint16_t *out_l0,
    uint16_t *out_l1,
    uint16_t *out_valid,
    uint16_t *out_r,
    uint16_t *out_c,
    int16_t *out_ori,
    int16_t *cmd_r,
    int16_t *cmd_c,
    int16_t *cmd_ori
) {{
    cegis_vis2d_state_t vst;
    memset(&vst, 0, sizeof(vst));
    (void)cegis_vis2d_run_ticks(&vst, sensor_words, {vis_ticks}u);

    uint16_t l0w = vst.o[0][0];
    uint16_t l1w = vst.o[1][0];
    uint16_t valid = (uint16_t)((l0w >> 15u) & 1u);
    uint16_t tr = (uint16_t)((l0w >> 8u) & 0xFu);
    uint16_t tc = (uint16_t)((l0w >> 4u) & 0xFu);
    int16_t to = decode_orient_code(l1w);

    *out_l0 = l0w;
    *out_l1 = l1w;
    *out_valid = valid;
    *out_r = tr;
    *out_c = tc;
    *out_ori = to;

    uint16_t safe_ok = (valid != 0u && to >= 0) ? 1u : 0u;
    uint16_t m_in[6];
    m_in[0] = safe_ok ? tr : robot_r;
    m_in[1] = robot_r;
    m_in[2] = safe_ok ? tc : robot_c;
    m_in[3] = robot_c;
    m_in[4] = safe_ok ? (uint16_t)to : robot_ori;
    m_in[5] = robot_ori;

    cegis_motor_state_t mst;
    memset(&mst, 0, sizeof(mst));
    (void)cegis_motor_run_ticks(&mst, m_in, {mot_ticks}u);

    *cmd_r = sign_i16((int16_t)mst.o[0][0]);
    *cmd_c = sign_i16((int16_t)mst.o[0][2]);
    *cmd_ori = sign_i16((int16_t)mst.o[0][4]);
}}
"""
    full_c = vis_src + "\n" + mot_src_clean + "\n" + wrapper
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(full_c, encoding="utf-8")
    return full_c


class RealtimeProveNetEngine:
    """Echtzeit-Inferenz-Engine über kompilierte C99-Shared-Library (`gcc -O2 -shared`) mit NumPy-Fallback."""

    def __init__(self, height: int = 12, width: int = 12, prefer_c99: bool = True) -> None:
        self.height = int(height)
        self.width = int(width)
        self.n_cells = self.height * self.width
        self.vis2d_g, self.motor_g, self.vis_ticks, self.mot_ticks = get_certified_cegis_2d_genomes()

        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._dll: ctypes.CDLL | None = None
        self._fn: Any = None
        self.backend = "numpy_fallback"
        self.c_source = export_realtime_servo_c99(self.height, self.width)

        if prefer_c99:
            self._try_compile_dll()

        # NumPy-Referenzstacks (für Fallback und Bit-Exaktheits-Prüfung)
        self._v_stack = LayerStack(
            topology=HexGrid2D(self.width, self.height),
            num_layers=2,
            autonomous_top=True,
            num_mods=int(self.vis2d_g.shape[1]),
            mod_len=int(self.vis2d_g.shape[2]),
            init_mode="zero",
            coupling_mode="modulative",
            layer_genomes=self.vis2d_g,
            isa_bits=12,
        )
        self._m_stack = LayerStack(
            topology=BatchedTopology(Ring1D(2), 3),
            num_layers=1,
            autonomous_top=True,
            num_mods=1,
            mod_len=self.mot_ticks,
            init_mode="zero",
            shared_genome=self.motor_g,
            isa_bits=12,
        )
        atexit.register(self.close)

    def _try_compile_dll(self) -> None:
        ext = ".dll" if platform.system() == "Windows" else ".so"
        tmp_dir = tempfile.TemporaryDirectory(prefix="provenet_rt_", ignore_cleanup_errors=True)
        tmp_p = Path(tmp_dir.name)
        c_file = tmp_p / "provenet_rt.c"
        lib_file = tmp_p / f"provenet_rt{ext}"
        c_file.write_text(self.c_source, encoding="utf-8")

        cmd = ["gcc", "-O2", "-shared", "-std=c99", "-Wall", "-Wextra", "-Werror"]
        if platform.system() != "Windows":
            cmd.append("-fPIC")
        cmd.extend([str(c_file), "-o", str(lib_file)])
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            dll = ctypes.CDLL(str(lib_file))
            fn = dll.provenet_servo_step
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_uint16,
                ctypes.c_uint16,
                ctypes.c_uint16,
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_int16),
                ctypes.POINTER(ctypes.c_int16),
                ctypes.POINTER(ctypes.c_int16),
                ctypes.POINTER(ctypes.c_int16),
            ]
            fn.restype = None
            self._tmp_dir = tmp_dir
            self._dll = dll
            self._fn = fn
            self.backend = "c99_dll"
        except Exception:
            tmp_dir.cleanup()

    def step_numpy(
        self,
        sensor_words: np.ndarray,
        robot_r: int,
        robot_c: int,
        robot_ori: int,
    ) -> dict[str, Any]:
        """Referenz-Ausführung auf dem Python/NumPy `LayerStack`."""
        sw = np.ascontiguousarray(sensor_words, dtype=np.uint16).ravel()
        if sw.size != self.n_cells:
            raise ValueError(f"Expected {self.n_cells} sensor words, got {sw.size}")

        t0 = time.perf_counter()
        self._v_stack.o.fill(0)
        self._v_stack.cond.fill(False)
        assert self._v_stack.layer_pc is not None and self._v_stack.layer_mod is not None
        self._v_stack.layer_pc.fill(0)
        self._v_stack.layer_mod.fill(0)
        for _ in range(self.vis_ticks):
            self._v_stack.step(i_down_bottom=sw)

        l0w = int(self._v_stack.o[0, 0])
        l1w = int(self._v_stack.o[1, 0])
        valid = bool((l0w >> 15) & 1)
        pr, pc, pcls = decode_latent_words(np.array([l0w], dtype=np.uint16), np.array([l1w], dtype=np.uint16))
        tr, tc, to = int(pr[0]), int(pc[0]), int(pcls[0])
        safe_ok = valid and (to >= 0)

        m_in = np.array(
            [
                tr if safe_ok else robot_r,
                robot_r,
                tc if safe_ok else robot_c,
                robot_c,
                to if safe_ok else robot_ori,
                robot_ori,
            ],
            dtype=np.uint16,
        )
        self._m_stack.o.fill(0)
        self._m_stack.cond.fill(False)
        assert self._m_stack.pc is not None and self._m_stack.mod is not None
        self._m_stack.pc.fill(0)
        self._m_stack.mod.fill(0)
        for _ in range(self.mot_ticks):
            self._m_stack.step(i_down_bottom=m_in)

        c0 = self._m_stack.o[0, [0, 2, 4]].astype(np.int16).astype(np.int32)
        cmds = np.sign(c0)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        return {
            "valid": valid,
            "target_r": tr,
            "target_c": tc,
            "target_ori": to,
            "cmd_r": int(cmds[0]),
            "cmd_c": int(cmds[1]),
            "cmd_ori": int(cmds[2]),
            "l0_word": l0w,
            "l1_word": l1w,
            "infer_us": elapsed_us,
            "backend": "numpy_fallback",
        }

    def step(
        self,
        sensor_words: np.ndarray,
        robot_r: int,
        robot_c: int,
        robot_ori: int,
    ) -> dict[str, Any]:
        """Führt einen Echtzeit-Inferenzschritt aus (C99-DLL falls verfügbar, sonst NumPy)."""
        if self._fn is None:
            return self.step_numpy(sensor_words, robot_r, robot_c, robot_ori)

        sw = np.ascontiguousarray(sensor_words, dtype=np.uint16).ravel()
        if sw.size != self.n_cells:
            raise ValueError(f"Expected {self.n_cells} sensor words, got {sw.size}")

        out_l0 = ctypes.c_uint16()
        out_l1 = ctypes.c_uint16()
        out_valid = ctypes.c_uint16()
        out_r = ctypes.c_uint16()
        out_c = ctypes.c_uint16()
        out_ori = ctypes.c_int16()
        cmd_r = ctypes.c_int16()
        cmd_c = ctypes.c_int16()
        cmd_ori = ctypes.c_int16()

        t0 = time.perf_counter()
        self._fn(
            sw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_uint16(int(robot_r)),
            ctypes.c_uint16(int(robot_c)),
            ctypes.c_uint16(int(robot_ori)),
            ctypes.byref(out_l0),
            ctypes.byref(out_l1),
            ctypes.byref(out_valid),
            ctypes.byref(out_r),
            ctypes.byref(out_c),
            ctypes.byref(out_ori),
            ctypes.byref(cmd_r),
            ctypes.byref(cmd_c),
            ctypes.byref(cmd_ori),
        )
        elapsed_us = (time.perf_counter() - t0) * 1e6

        return {
            "valid": bool(out_valid.value),
            "target_r": int(out_r.value),
            "target_c": int(out_c.value),
            "target_ori": int(out_ori.value),
            "cmd_r": int(cmd_r.value),
            "cmd_c": int(cmd_c.value),
            "cmd_ori": int(cmd_ori.value),
            "l0_word": int(out_l0.value),
            "l1_word": int(out_l1.value),
            "infer_us": elapsed_us,
            "backend": "c99_dll",
        }

    def verify_bit_exact(self, n_samples: int = 32, seed: int = 123) -> dict[str, Any]:
        """Prüft Bit-für-Bit-Übereinstimmung zwischen C99-DLL und NumPy LayerStack."""
        from src.visual_servo import render_hex_camera_frame

        rng = np.random.default_rng(seed)
        topo = HexGrid2D(self.width, self.height)
        mismatches = 0
        c_times: list[float] = []
        py_times: list[float] = []

        for si in range(n_samples):
            rr_rb = int(rng.integers(1, self.height - 1))
            rc_rb = int(rng.integers(1, self.width - 1))
            ro_rb = int(rng.integers(0, 4))
            if si < 4:
                # Reines Rauschen ohne gültiges Objekt
                sw = np.zeros(self.n_cells, dtype=np.uint16)
                for _ in range(3):
                    rr = int(rng.integers(1, self.height - 1))
                    cc = int(rng.integers(1, self.width - 1))
                    sw[rr * self.width + cc] = np.uint16((1 << 15) | (rr << 8) | (cc << 4) | 1)
            else:
                tr = int(rng.integers(1, self.height - 1))
                tc = int(rng.integers(1, self.width - 1))
                to = int(rng.integers(0, 4))
                _, sw = render_hex_camera_frame(
                    self.height, self.width, tr, tc, to, n_noise=3, isolated_noise=True, rng=rng, topo=topo
                )

            res_c = self.step(sw, rr_rb, rc_rb, ro_rb)
            res_py = self.step_numpy(sw, rr_rb, rc_rb, ro_rb)
            c_times.append(float(res_c["infer_us"]))
            py_times.append(float(res_py["infer_us"]))

            keys = ("valid", "target_r", "target_c", "target_ori", "cmd_r", "cmd_c", "cmd_ori", "l0_word", "l1_word")
            if any(res_c[k] != res_py[k] for k in keys):
                mismatches += 1

        mean_c_us = float(np.mean(c_times)) if c_times else 0.0
        mean_py_us = float(np.mean(py_times)) if py_times else 0.0
        return {
            "backend": self.backend,
            "samples": int(n_samples),
            "mismatches": int(mismatches),
            "mean_c_us": mean_c_us,
            "mean_py_us": mean_py_us,
            "speedup": (mean_py_us / mean_c_us) if mean_c_us > 0.0 else 0.0,
            "fps_cap": (1e6 / mean_c_us) if mean_c_us > 0.0 else 0.0,
        }

    def close(self) -> None:
        self._fn = None
        self._dll = None
        if self._tmp_dir is not None:
            try:
                self._tmp_dir.cleanup()
            except Exception:
                pass
            self._tmp_dir = None

    def __enter__(self) -> RealtimeProveNetEngine:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
