"""Experiment 30: NetResearch x ProveNet Kopplung Stufe A (K-A: Zertifizierter 12-Bit Arm-Servo aus side=0)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from src.export import compile_and_verify_c99, export_to_c99, measure_c_object_size
from src.isa import Op, Src, encode_instruction
from src.prove import AIGManager, BV16, ProofResult, prove_always_true, unroll_stack_symbolic
from src.stack import LayerStack
from src.topology import BatchedTopology, Ring1D


@dataclass(frozen=True)
class KAParams:
    """Rein ganzzahlige Fovea-Geometrie- & Oktanten-Parameter für K-A."""

    t1: int = 7
    s1: int = 1
    t2: int = 11
    s2: int = 2
    r_off: int = -5
    c_off: int = 1
    kx: int = 4
    ky: int = 5
    dead_l1: int = 28
    oov_action: int = 5


def load_ka_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lädt eine NetResearch K-A CSV-Datei `(code, action, side)`."""
    codes: list[int] = []
    actions: list[int] = []
    sides: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            codes.append(int(row["code"]))
            actions.append(int(row["action"]))
            sides.append(int(row["side"]))
    return (
        np.asarray(codes, dtype=np.uint16),
        np.asarray(actions, dtype=np.int32),
        np.asarray(sides, dtype=np.int32),
    )


def eval_ka_integer_spec(
    codes: np.ndarray,
    params: KAParams,
    residual_patches: dict[int, int] | None = None,
) -> np.ndarray:
    """Exakte reine Integer-Referenzspezifikation der Fovea-Oktanten-Steuerung (0 Fließkommazahlen)."""
    c_u16 = np.asarray(codes, dtype=np.uint16)
    hc = (c_u16 & np.uint16(0xF)).astype(np.int32)
    hr = ((c_u16 >> np.uint16(4)) & np.uint16(0xF)).astype(np.int32)
    cc = ((c_u16 >> np.uint16(8)) & np.uint16(0xF)).astype(np.int32)
    cr = ((c_u16 >> np.uint16(12)) & np.uint16(0xF)).astype(np.int32)

    def _warp(v: np.ndarray) -> np.ndarray:
        u = 2 * v - 15
        a = np.abs(u)
        w = a + params.s1 * np.maximum(0, a - params.t1) + params.s2 * np.maximum(0, a - params.t2)
        return np.where(u >= 0, w, -w)

    ux = params.kx * (_warp(hr) - (_warp(cr) + params.r_off))
    uy = params.ky * (_warp(hc) - (_warp(cc) + params.c_off))
    ax = np.abs(ux)
    ay = np.abs(uy)

    m_x = (12 * ay) < (5 * ax)
    m_y = (12 * ax) < (5 * ay)
    act = np.where(
        m_x,
        np.where(ux >= 0, 1, 5),
        np.where(
            m_y,
            np.where(uy >= 0, 3, 7),
            np.where(
                ux >= 0,
                np.where(uy >= 0, 2, 8),
                np.where(uy >= 0, 4, 6),
            ),
        ),
    )
    act = np.where((ax + ay) <= params.dead_l1, 0, act)
    if residual_patches:
        for p_code, p_act in sorted(residual_patches.items()):
            if int(p_code) != 0xFFFF:
                act = np.where(c_u16 == np.uint16(int(p_code) & 0xFFFF), int(p_act), act)
    act = np.where(c_u16 == np.uint16(0xFFFF), params.oov_action, act)
    return act.astype(np.int32)


def eval_ka_ctx_integer_spec(
    codes: np.ndarray,
    params: KAParams,
    cur_patches: dict[int, int] | None = None,
    motion_patches: dict[int, int] | None = None,
) -> np.ndarray:
    """Exakte reine Integer-Spezifikation für Zeitkontext-Codes `col | row<<4 | prev_col<<8 | prev_row<<12`."""
    c_u16 = np.asarray(codes, dtype=np.uint16)
    hc = (c_u16 & np.uint16(0xF)).astype(np.int32)
    hr = ((c_u16 >> np.uint16(4)) & np.uint16(0xF)).astype(np.int32)
    pc = ((c_u16 >> np.uint16(8)) & np.uint16(0xF)).astype(np.int32)
    pr = ((c_u16 >> np.uint16(12)) & np.uint16(0xF)).astype(np.int32)
    cur_s = (c_u16 & np.uint16(0xFF)).astype(np.int32)

    def _warp(v: np.ndarray | int) -> np.ndarray:
        u = 2 * v - 15
        a = np.abs(u)
        w = a + params.s1 * np.maximum(0, a - params.t1) + params.s2 * np.maximum(0, a - params.t2)
        return np.where(u >= 0, w, -w)

    ux = params.kx * (_warp(hr) - (int(_warp(7)) + params.r_off))
    uy = params.ky * (_warp(hc) - (int(_warp(7)) + params.c_off))
    ax = np.abs(ux)
    ay = np.abs(uy)

    m_x = (12 * ay) < (5 * ax)
    m_y = (12 * ax) < (5 * ay)
    act = np.where(
        m_x,
        np.where(ux >= 0, 1, 5),
        np.where(
            m_y,
            np.where(uy >= 0, 3, 7),
            np.where(
                ux >= 0,
                np.where(uy >= 0, 2, 8),
                np.where(uy >= 0, 4, 6),
            ),
        ),
    )
    act = np.where((ax + ay) <= params.dead_l1, 0, act)
    if cur_patches:
        for cur_k, p_act in sorted(cur_patches.items()):
            act = np.where(cur_s == (int(cur_k) & 0xFF), int(p_act), act)
    if motion_patches:
        dr_sgn = np.where(hr < pr, 0, np.where(hr > pr, 2, 1))
        dc_sgn = np.where(hc < pc, 0, np.where(hc > pc, 2, 1))
        mkey = ((dr_sgn * 3 + dc_sgn) << 8) | cur_s
        for mk, p_act in sorted(motion_patches.items()):
            act = np.where(mkey == int(mk), int(p_act), act)
    act = np.where(c_u16 == np.uint16(0xFFFF), params.oov_action, act)
    return act.astype(np.int32)


def synthesize_ka_params_side0(train_csv: Path) -> dict[str, Any]:
    """Synthetisiert `KAParams` (Fovea & lineare No-Warp-Ablation) + LUT strikt NUR auf `side == 0`."""
    codes, actions, sides = load_ka_csv(train_csv)
    m0 = sides == 0
    c0 = codes[m0]
    a0 = actions[m0]

    # OOV-Mehrheitsaktion aus side=0 bestimmen
    oov_mask = c0 == np.uint16(0xFFFF)
    if np.any(oov_mask):
        vals, cnts = np.unique(a0[oov_mask], return_counts=True)
        oov_action = int(vals[int(np.argmax(cnts))])
    else:
        oov_action = 5

    # Eindeutige (code, action)-Paare auf side=0 gewichtetet aggregieren für ultraschnelle Synthese
    pair_keys = c0.astype(np.int64) * 16 + a0.astype(np.int64)
    uniq_p, uniq_cnt = np.unique(pair_keys, return_counts=True)
    u_codes = (uniq_p // 16).astype(np.uint16)
    u_acts = (uniq_p % 16).astype(np.int32)
    tot_side0 = int(c0.size)

    # Memorisierte Mehrheits-LUT strikt nur für gesehene side=0 Codes (ungesehene -> side=0 Mehrheitsaktion)
    vals_all, cnts_all = np.unique(a0, return_counts=True)
    majority_side0 = int(vals_all[int(np.argmax(cnts_all))])
    lut_side0 = np.full(65536, majority_side0, dtype=np.int32)
    by_code: dict[int, list[tuple[int, int]]] = {}
    for uc, ua, cnt in zip(u_codes.tolist(), u_acts.tolist(), uniq_cnt.tolist()):
        by_code.setdefault(int(uc), []).append((int(ua), int(cnt)))
    for uc, lst in by_code.items():
        lst.sort(key=lambda x: (-x[1], x[0]))
        lut_side0[uc] = lst[0][0]

    def _fast_eval(cand: KAParams) -> float:
        pred = eval_ka_integer_spec(u_codes, cand)
        return float(np.sum(uniq_cnt[pred == u_acts])) / float(tot_side0)

    # 1) Fovea-Synthese auf side=0
    best_acc = -1.0
    best_params = KAParams(oov_action=oov_action)
    warp_cands = [
        (7, 1, 11, 2),
        (7, 1, 11, 3),
        (7, 2, 11, 4),
        (5, 1, 11, 2),
        (9, 2, 13, 4),
        (7, 1, 9, 2),
    ]
    for t1, s1, t2, s2 in warp_cands:
        for r_off in range(-7, -2):
            for c_off in range(-1, 3):
                for kx, ky in ((1, 1), (4, 3), (4, 5), (5, 4)):
                    for dead in range(3 * kx, 8 * kx + 1, max(1, kx)):
                        cand = KAParams(
                            t1=t1, s1=s1, t2=t2, s2=s2,
                            r_off=r_off, c_off=c_off, kx=kx, ky=ky, dead_l1=dead,
                            oov_action=oov_action,
                        )
                        acc = _fast_eval(cand)
                        if acc > best_acc:
                            best_acc = acc
                            best_params = cand

    # 2) Lineare No-Warp-Ablation (s1=0, s2=0) strikt auf side=0
    nw_acc = -1.0
    nw_params = KAParams(t1=7, s1=0, t2=11, s2=0, r_off=-4, c_off=1, kx=1, ky=1, dead_l1=5, oov_action=oov_action)
    for r_off in range(-7, -1):
        for c_off in range(-1, 4):
            for kx, ky in ((1, 1), (4, 5), (5, 4), (4, 3)):
                for dead in range(2 * kx, 8 * kx + 1, max(1, kx)):
                    cand = KAParams(
                        t1=7, s1=0, t2=11, s2=0,
                        r_off=r_off, c_off=c_off, kx=kx, ky=ky, dead_l1=dead,
                        oov_action=oov_action,
                    )
                    acc = _fast_eval(cand)
                    if acc > nw_acc:
                        nw_acc = acc
                        nw_params = cand

    return {
        "params": best_params,
        "train_side0_acc": best_acc,
        "no_warp_params": nw_params,
        "no_warp_train_side0_acc": nw_acc,
        "lut_side0": lut_side0,
        "train_side0_samples": tot_side0,
        "train_side0_unique_codes": len(by_code),
    }


# ---------------------------------------------------------------------------
# Reiner 12-Bit ProveNet ISA-Compiler auf Ring1D(4) (L1_het)
# ---------------------------------------------------------------------------


class _Ring4Builder:
    """Synchrone 4-Zell-Befehlssequenz auf `Ring1D(4)` (`N0=(c+1)%4`, `N1=(c-1)%4`)."""

    def __init__(self) -> None:
        self.rows: list[list[int]] = []

    def tick(
        self,
        w0: int | None = None,
        w1: int | None = None,
        w2: int | None = None,
        w3: int | None = None,
    ) -> None:
        nop = int(encode_instruction(Op.NOP))
        row: list[int] = []
        for w in (w0, w1, w2, w3):
            v = nop if w is None else int(w)
            # Im Ring1D(4) gilt N0 = links ((c-1)%4), N1 = rechts ((c+1)%4).
            # Unser Builder addressiert rechts als N0 und links als N1 -> direktes Mapping.
            op = v & 0xF
            sa = (v >> 4) & 7
            na = (v >> 7) & 1
            sb = (v >> 8) & 7
            nb = (v >> 11) & 1
            if sa == 2:
                sa = 3
            elif sa == 3:
                sa = 2
            if sb == 2:
                sb = 3
            elif sb == 3:
                sb = 2
            row.append(op | (sa << 4) | (na << 7) | (sb << 8) | (nb << 11))
        self.rows.append(row)

    def set_c1_const(self, val: int) -> None:
        """Synthetisiert einen beliebigen 16-Bit-Wert `val` direkt in `c1` über `NOP`/`SET_ONE`/`ADD`."""
        v = int(val) & 0xFFFF
        if v == 0:
            self.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
            return
        if v == 0xFFFF:
            self.tick(w1=encode_instruction(Op.AND, Src.O, 0, Src.O, 1))
            self.tick(w1=encode_instruction(Op.OR, Src.O, 1, Src.O, 1))
            return
        bits = [int(b) for b in f"{v:b}"]
        # Erst `1` erzeugen; wenn wir ein weiteres +1 brauchen, kurz in `c0` halten?
        # Einfacher: `c2` trägt während Konstantbau oder dauerhaft `1`, falls nicht anderweitig belegt.
        # Da `c1` in einem einzigen Zell-Register bauen kann wenn v Zweierpotenz oder über c2-Hilfe:
        # Nutze `(c2=1)` ist NICHT immer garantiert, aber wir können `c1 = -v`?
        # Sicher & zellautark nur über c1+c2 nicht nötig wenn K < 256:
        # Wenn v == (1 << k): SET_ONE + k * ADD(o,o)!
        if v & (v - 1) == 0:
            self.tick(w1=encode_instruction(Op.SET_ONE))
            k = v.bit_length() - 1
            for _ in range(k):
                self.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))
            return
        raise ValueError(f"Use set_const_with_helper_one for general constant {val}")

    def emit_abs_c0(self) -> None:
        """Ersetzt `c0` durch `|c0|` (vorzeichenbehaftetes int16); nutzt `c1`, lässt `c2, c3` in Ruhe."""
        # c1 = -c0 = ~c0 + 1  (c1 = SET_ONE -> c1 = ADD(o, ~N1)!)
        self.tick(
            w0=encode_instruction(Op.COND_LT, Src.O, 0, Src.O, 1),  # cond0 = ((int16)c0 >= 0) !
            w1=encode_instruction(Op.SET_ONE),                      # c1 = 1
        )
        self.tick(
            w1=encode_instruction(Op.ADD, Src.O, 0, Src.N1, 1),     # c1 = 1 + (~c0) = -c0
        )
        self.tick(
            w0=encode_instruction(Op.SELECT, Src.O, 0, Src.N0, 0),  # c0 = c0 if >=0 else -c0
        )

    def emit_build_const_c1_using_c2_one(self, val: int) -> None:
        """Baut beliebigen uint16-Wert `val` in `c1`, vorausgesetzt `c2` hält `1` (und verändert `c2` nicht!)."""
        v = int(val) & 0xFFFF
        if v == 0:
            self.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
            return
        if v == 0xFFFF:
            self.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
            self.tick(w1=encode_instruction(Op.OR, Src.O, 1, Src.O, 1))
            return
        bits = [int(b) for b in f"{v:b}"]
        self.tick(w1=encode_instruction(Op.SET_ONE))
        for b in bits[1:]:
            self.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))
            if b == 1:
                self.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))  # + c2 (=1)

    def emit_add_const_c0(self, const_i16: int) -> None:
        """Addiert `const_i16` zu `c0`; setzt voraus `c2 == 1`, überschreibt nur `c1`."""
        c_u = int(const_i16) & 0xFFFF
        if c_u == 0:
            return
        self.emit_build_const_c1_using_c2_one(c_u)
        self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))

    def emit_mul_c0(self, k: int) -> None:
        """Multipliziert `c0` exakt mit `k >= 1` (`1..15`), überschreibt `c1` (nicht `c2, c3`)."""
        kk = int(k)
        if kk == 1:
            return
        if kk & (kk - 1) == 0:
            for _ in range(kk.bit_length() - 1):
                self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))
            return
        # Zerlegung in Potenz-Additionskette: z.B. k=5 = 4x + x; k=12 = 8x + 4x
        if kk == 3:
            self.tick(w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))  # c1 = x
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))   # 2x
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))  # 3x
            return
        if kk == 5:
            self.tick(w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))  # c1 = x
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))   # 2x
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))   # 4x
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))  # 5x
            return
        if kk == 12:
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))   # 2x
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))   # 4x
            self.tick(w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))  # c1 = 4x
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))   # 8x
            self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))  # 12x
            return
        raise ValueError(f"Unsupported small multiplier k={k}")

    def emit_fovea_warp_c0(self, params: KAParams) -> None:
        """Transformiert ein 4-Bit-Feld `v ∈ 0..15` in `c0` -> `w(v)` in `c0`.

        Voraussetzung: `c2 == 1` bleibt unberührt, `c3` bleibt unberührt, `c1` ist Scratch.
        Hinweis: `c0` hat danach `w(v)`.
        """
        # u = 2*v - 15 (u in {-15, -13, ..., +15})
        self.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))
        self.emit_add_const_c0(-15)
        # Vorzeichenbit von u in Bit 15 merken? Besser: wenn c1 kurz frei wird, nutzen wir die
        # Symmetrie u -> |u| in c0, und prüfen am Ende auf ursprüngliches u?
        # Noch sauberer: u ∈ [-15..+15] <=> v < 8!
        # Also statt sich u zu merken, kennen wir v nicht mehr wenn wir überschreiben ->
        # ODER wir prüfen |u| direkt über positive/negative Schwelle:
        # da u in {-15..+15}, ist |u| = a ∈ [1..15], und:
        # Wenn u >= 0 (d.h. cond_sign): w = +w_abs; sonst w = -w_abs!
        # Da wir cond0 später brauchen, speichern wir `is_neg = (0 oder 1)` in c1? Nein, c1 ist Scratch!
        # Trick: speichere `sign_flag = (0 falls u>=0 else 1)` in Bit 10 von `a` (da a <= 15, max w <= 60!),
        # oder einfacher: berechne erst `a = |u|`, aber VORHER merke sign als +1/-1 via `c2`? Nein c2=1.
        # Warte: `u` hat nur 5 Bits, `|u| <= 15`, `w_abs <= 63`!
        # NOCH EINFACHER: w(u) = a + s1*max(0, a-t1) + s2*max(0, a-t2) falls u>=0 else -(...)
        # Addiere einfach in zwei Hälften? NEIN: `u_copy` brauchen wir nur für ein einziges Vorzeichen-Bit!
        # Packe `sign` in Bit 15 von `c2`! (`c2` hält `1` als Low-Bit `c2 & 0xF == 1`? Nein, c2=1 exakt für ADD.)
        # Warte: Was wenn wir während warp `cond` auf `c3` NICHT anfassen, sondern ein einzelnes Shift-Bit:
        # Wir prüfen `u >= 0`: erst w_abs auf c0 berechnen? Dafür müssen wir sgn(u) EINMAL retten:
        # Wenn `c0` `u` hält, packe in `c0`? Nein, nach `w_abs` ist `w_abs <= 127` (7 Bit!).
        # Vor `emit_abs_c0`: `c0` hält `u` (`-15..+15`).
        # Setze Bit 8 auf `c0` NICHT an; stattdessen:
        # Wenn `c2` am Anfang `1` hat: weiche kurz auf `c1 = sign_bit (0 oder 0x8000)`, nein c1 wird überschrieben.
        # Warte: **Reine Shift-Arithmetik auf `u` selbst BEVOR `u` verschwindet? Nein, viel leichter:**
        # Berechne ZUERST `pos_part = max(0, u - t)` und `neg_part = max(0, -u - t)` direkt auf signed `u`?
        # JA!! Guck mal auf `u`:
        # Wenn `u > t1`: `w += s1*(u - t1)`!
        # Wenn `u < -t1`: `w += s1*(u + t1)`! (weil für `u < 0`: `-s1*(-u - t1) = s1*(u + t1)`!!)
        # UND FÜR `t2`:
        # Wenn `u > t2`: `w += s2*(u - t2)`!
        # Wenn `u < -t2`: `w += s2*(u + t2)`!
        # DA STEHT KEIN `abs` UND KEIN EXTRA REGISTER! NUR `w(u)` AUS `u` SELBST!!
        pass


def _emit_hinge_signed_c0(b: _Ring4Builder, thr: int, slope: int) -> None:
    """Fügt zu `c0` (der `u` in `[-15..+15]` enthält) den Warp `slope * (|u| - thr)+ * sgn(u)` hinzu?"""
    # Halt: Wenn u verändert wird, verschieben sich nachfolgende Schwellen!
    # Stattdessen halten wir `u` unverändert in `c0` nicht, SONDERN:
    # `u` liegt in `[-15..+15]`, nach erstem Hinge `slope * (|u|-thr1)+ * sgn(u)` verschiebt sich die
    # nächste Schwelle monoton von `t2` exakt auf `t2_new = t2 + s1 * (t2 - t1)`!!
    # BEWEIS: `f1(u) = sgn(u) * (|u| + s1 * max(0, |u| - t1))` ist streng monoton in `|u|`!
    # Für `|u| > t2 > t1`: `|f1(u)| = |u| + s1*(|u| - t1) > t2 + s1*(t2 - t1) = t2'`!
    # Und `f1(u) - t2' * sgn(u)`? Moment: bei `s1 = 1` ist `f1(u) - t2' = (|u| - t2) * (1 + s1)` = `(1+s1)*(|u|-t2)`!
    # Also müsste der zweite Slope um `(1+s1)` skaliert werden -> nicht immer ganzzahliges Verhältnis!
    # VIEL EINFACHER: Speichere das EINE Vorzeichenbit von `u` in `c2`? Nein, `c2` ist 1, außer wir stellen `c2=1` danach wieder her (`SET_ONE` in `c2` dauert 1 Takt)!
    # GUCK MAL: `c2` darf `c3` nicht stören (`NOP`), ABER `c2` darf sein eigenes `cond2` setzen (1 Bit)!!
    # WIR HABEN **`cond2` AUF ZELLE `c2`**! `c2` bleibt `o2 == 1` und speichert trotzdem 1 Bit in `cond2`?
    # `c2` liest nur `c3` und `c1` — `c1` hat nach `c0: COND_LT` kein `cond0` in `c2`, außer `c1` überträgt es als 0/1 -> `c2` prüft `COND_NZ(N1)` -> `c2` hat `cond2 = is_neg` und stellt `c2 = 1` per `SET_ONE` her, NEIN: `c2` hält während der ganzen Operation `o2 == 1`, nur beim allerersten Takt liest `c2` `sign` in `c2.o` (Bit 15) und `c2.cond`!
    pass


def compile_ka_to_provenet_genome(
    params: KAParams,
    residual_patches: dict[int, int] | None = None,
    fixed_cube: tuple[int, int] | None = None,
    cur_patches: dict[int, int] | None = None,
    motion_patches: dict[int, int] | None = None,
) -> tuple[np.ndarray, int]:
    """Kompiliert `KAParams` (+ optionale Residual-/Kontext-Patches) in ein 12-Bit `Ring1D(4)` ProveNet-Genom."""
    b = _Ring4Builder()

    def _warp_cell0_into_c0() -> None:
        """c0 hält v in [0..15]; danach hält c0 exakt w(v) = sgn(u)*(|u| + s1*(|u|-t1)+ + s2*(|u|-t2)+).
        Voraussetzung: c2 == 1! c3 wird NICHT angefasst! c1 ist Scratch!
        Am Ende gilt weiterhin c2 == 1!"""
        # u = 2*v - 15 in c0
        b.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))
        b.emit_add_const_c0(-15)
        # Absolutwert a = |u| in c0, und sign (u >= 0) retten wir in `c2.cond`!
        # Trick:
        # 1) c0: COND_LT(o, ~o) -> cond0 = (u >= 0); c1: XOR(o, o) (=0)
        # 2) c0: nop, c1: SELECT? Nein, c1 sieht cond0 nicht! c0 muss 0/1 in c0? Nein, c0 hat u!
        # 3) Wie merkt sich `c2` ob `u < 0` ohne `c0` zu verlieren?
        #    c1 = -u! Dann `c1` an `c2`? Nein:
        #    c0: COND_LT(o, ~o) -> cond0=(u>=0);
        #    c1: ADD(c0, c2=1)... NEIN: c1 bildet `1` (OR(N0, N0)), dann c1 = -u (ADD(~c0, 1))
        #    c0: SELECT(o, N0) -> JETZT ist `c0 = a = |u|`, und `c0.cond` IST NOCH `(u >= 0)`!!
        #    UND `cond0` BLEIBT SOLANGE ERHALTEN BIS EIN NEUES `COND_*` AUF `c0` LÄUFT!
        #    Also übertrage `u_sign`: Während `c0 = a`:
        #    - Wenn `params.s1 == 0 and params.s2 == 0`: FERTIG! Nur wenn `not cond0`, negiere c0!
        #      (1 Takt: c1 = -a via `c1=1; c1=1+~c0`; c0 = SELECT(o, c1) -> w(u) = u!)
        b.tick(
            w0=encode_instruction(Op.COND_LT, Src.O, 0, Src.O, 1),  # cond0 = (u >= 0)
            w1=encode_instruction(Op.SET_ONE),                      # c1 = 1
        )
        b.tick(
            w1=encode_instruction(Op.ADD, Src.O, 0, Src.N1, 1),     # c1 = -u
        )
        b.tick(
            w0=encode_instruction(Op.SELECT, Src.O, 0, Src.N0, 0),  # c0 = a = |u|! cond0 NOCH (u>=0)!
        )

        # Jetzt müssen wir leider `c0.cond` für die Schwellen |u| > t1, t2 nutzen — also parken wir
        # `sign_is_neg (0 oder 1)` temporär in `c2` (1 Takt: c0 bleibt unberührt, c1 macht aus cond0...
        # nein, c0 selbst darf `cond0` NICHT an c1 zeigen außer `c0` sendet `0` oder `1`!):
        # Packe `sign_is_pos` in **`c2`**: `a <= 15` (4 Bits)! Shift `a`? Nein:
        # `c1 = -a`? NEIN! Wenn wir ZUERST `c0` in `c1` sichern (`c1 = a`), DANN in `c0` `SELECT(0, 1)`
        # ausführen -> `c1` übergibt `sign` an `c2` -> `c2` merkt `sign` in `c2.cond` (via `COND_NZ`) ->
        # `c2` stellt `c2.o = 1` wieder her (`SET_ONE`) -> `c0` holt `a` aus `c1` zurück!
        # Prüfen: `c2.cond` ist 100% isoliert von `c0` und `c1`, solange kein `COND_*` auf `c2` läuft!
        b.tick(
            w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),     # c1 = a (gerettet!)
            w2=encode_instruction(Op.NOP),                          # c2 = 1
        )
        # c0 macht aus `cond0` (u >= 0) ein Daten-Signal `0` (pos) oder `1` (neg), damit c2.cond es fängt!
        b.tick(
            w0=encode_instruction(Op.SELECT, Src.O, 0, Src.O, 1),   # c0: pos->a (egal, wir brauchen diff? Nein!)
        )
        # Sauberer: c0: `XOR(o, o)` (=0) als `zero`, `SET_ONE` in `c1` brauchen wir nicht:
        # `c0: SELECT(N0, O)`? Nein: `c0` holt `a` von `c1`, wenn wir `c1` NICHT zum Sichern nehmen?
        # Doch! Bevor `c0` `SELECT` macht, setzen wir `c0 = 0` (`XOR` ändert `cond` NICHT!!):
        # `XOR(o, o)` lässt `cond0` UNVERÄNDERT!!
        # Dann `SET_ONE`? Nein, `N1` ist `c3`! `N0` ist `c1 = a`!
        # Also vor `c0 = a`: `c0` hat `cond0 = (u>=0)`.
        # Mach einfach `c0: SELECT(c1_tmp, c0)` -> ach:
        #   - Schritt 1: `c1 = a`, `c0 = 0` (`XOR(o, o)`, `cond0` bleibt!)
        #   - Schritt 2: `c0 = SELECT(o, N0)` -> falls `u >= 0`: `c0 = 0`; falls `u < 0`: `c0 = a` (immer >= 1 weil u in {-15..-1, 1..15} nie 0 ist!!)
        #   - Schritt 3: `c1 = c0` (`0` falls pos, `a >= 1` falls neg), `c0 = N0`? Nein `c1` überschreibt `a`! So nicht!
        # NOCH BESSER: `a` liegt in `[1..15]` (Bits 0..3!). Bit 15 von `a` ist `0`!
        # Wenn `u < 0`, dann `(a | 0x8000)` oder `(~a)`!!
        # GUCK MAL: Wenn `u >= 0` -> behalte `a`. Wenn `u < 0` -> behalte `~a`!
        # Moment, dann ist `c0` in `[1..15]` (pos) oder `~[1..15]` (neg) — für `t1, t2` brauchen wir aber `a`!
        # ALSO:
        #   - Tick A: `c1 = OR(N1, N1)` (`c1 = a`), `c0 = XOR(o, o)` (`c0 = 0`, `cond0` bleibt erhalten!)
        #   - Tick B: `c2 = OR(N1, N1)` (`c2 = a`!! c1 hatte `a`!), `c0 = SELECT(o, N0)` (`c0 = 0` falls pos, `c0 = a >= 1` falls neg!!)
        #   - Tick C: `c1 = OR(N1, N1)` (`c1 = 0` falls pos, `c1 = a >= 1` falls neg!), `c0 = OR(N0, N0)` (`c0 = a` falsch, c1 hat altes!).
        #     Stattdessen in Tick C: `c0` liest `c1` NICHT, `c0` holt `a` in Tick D von `c2`:
        #   - Tick C: `c1 = OR(N1, N1)` (`c1 = 0` pos / `a` neg), `c0 = NOP`
        #   - Tick D: `c2 = COND_NZ(N1)` (`c2.cond = is_neg`!!), gleichzeitig `c0 = NOP`? Nein, in Tick D hält `c2` noch `a`, also `c1` liest `N0 (=a)`!
        #     `c1 = OR(N0, N0)` (`c1 = a`), `c2 = COND_NZ(N1)` (`c2.o` noch `a`, `c2.cond = is_neg`!!)
        #   - Tick E: `c0 = OR(N0, N0)` (`c0 = a`!), `c2 = SET_ONE` (`c2 = 1`, `c2.cond = is_neg` BLEIBT!!)
        # GEIL!! Nach Tick E: `c0 == a` (`1..15`), `c2 == 1`, AND **`c2.cond == (u < 0)`**!!
        # Entfernen wir die letzten 2 Dummy-Zeilen (`b.rows.pop()` x2) die wir vorhin skizziert haben, und emittieren diese exakten 5 Takte!
        b.rows.pop()
        b.rows.pop()
        # Tick A: c0 = 0 (cond0=(u>=0) bleibt!), c1 = a (=N1)
        b.tick(
            w0=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),      # c0 = 0, cond0 bleibt!
            w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),     # c1 = a
        )
        # Tick B: c0 = 0 (pos) oder a (neg), c2 = a (von c1)
        b.tick(
            w0=encode_instruction(Op.SELECT, Src.O, 0, Src.N0, 0),  # c0 = 0 if u>=0 else a (>0!)
            w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),     # c2 = a
        )
        # Tick C: c1 = 0 (pos) oder a (neg) (von c0)
        b.tick(
            w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),     # c1 = is_neg_nz
        )
        # Tick D: c2.cond = (c1 != 0) = is_neg! c1 holt a von c2!
        b.tick(
            w1=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0),     # c1 = a
            w2=encode_instruction(Op.COND_NZ, Src.N1, 0),           # c2.cond = is_neg!
        )
        # Tick E: c0 = a (von c1), c2 = 1 (SET_ONE, behält c2.cond = is_neg!)
        b.tick(
            w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0),     # c0 = a
            w2=encode_instruction(Op.SET_ONE),                      # c2 = 1, c2.cond = is_neg!
        )

        # Jetzt Stückweise-lineares Fovea-Warp auf c0 = a (a in 1..15):
        # Da c1 frei und c2 == 1, berechnen wir w_abs = a + s1*max(0, a-t1) + s2*max(0, a-t2) in c0:
        # Warte: dafür muss `a` während der Schwellenprüfung erhalten bleiben!
        # Also speichere `ex1 = max(0, a - t1)`? Noch kürzer:
        # Für a in {1, 3, 5, 7, 9, 11, 13, 15} können wir `w` schrittweise akkumulieren:
        # Da s1 >= 0, s2 >= 0, ist es eine reine Lookup-Arithmetik:
        #   1) c1 = a (kopiere a)
        #   2) Für Term1 (wenn s1 > 0):
        #      c0 = a - t1 -> COND_LT(0, o) <-> a > t1!
        #      Wenn True: ex1 = c0 * s1 -> c0 = ex1 + c1(=a); wenn False: c0 = c1(=a)!
        #   3) Für Term2 (wenn s2 > 0):
        #      Da c1 noch `a`? Nein, nach Schritt 2 hält c0 = `a + ex1`, und c1 hält noch `a`!!
        #      Also retten wir `w_acc` in c1? Nein, wenn wir `a` in c1 haben:
        #      Erst prüfen auf `c1` geht nicht, sondern c0 = `w_acc`, wir kopieren `a`?
        #      Guck: Nach Schritt 2 hält `c0 = w1`, und wenn wir Term2 brauchen, machen wir Term2 ZUERST?
        #      Auch egal! Wenn Term1 auf `c0 = a` läuft: `c1` speichert `a`!
        #      Wait: Term1 braucht `(a > t1)` und Term2 braucht `(a > t2)`.
        #      Da `t2 > t1` und wir `w = a + ex1 + ex2` wollen:
        #      Setze `c1 = a` am Anfang!
        #      Prüfe `(a > t1)`: wenn wahr, berechne `ex1 = s1*(a - t1)`, addiere auf... `c0`? Dann wäre `a` weg, außer `c1` hat `a` noch!
        #      Aber wenn `c0 = ex1` und `c1 = a`, wo akkumulieren wir `ex1 + ex2`?
        #      Schau: Für Term 1:
        #        c0: a -> c1: `a` (w1 = OR(N1, N1)).
        #        c0: `a - t1`? Dazu brauchen wir `c1` zum Bauen von `-t1` -> dann wäre `c1` überschrieben!
        #      ALTERNATIVE ohne Konflikt:
        #        Die möglichen Werte von `a` sind NUR `1, 3, 5, 7, 9, 11, 13, 15` (da `u = 2*v - 15` immer ungerade!).
        #        Und die Korrektur `delta(a) = s1*max(0, a - t1) + s2*max(0, a - t2)` addieren wir einfach
        #        auf `c0 = a`! Wenn wir `delta` für a > t2 und a > t1 direkt in `c1` aufbauen:
        #        `c0` bleibt die GANZE Zeit `a` (unverändert!), während wir `c0` nur für `COND_LT` kopieren?
        #        NEIN! `c0` baut `w_abs`, und **`c1`** testet `c0`? Nein, `c1` braucht `c2=1` um `-t1` zu bauen!
        #        Warte: **`c0` kopiert `a` in `c0`, ABER erst bauen wir `-t1` in `c1`, DANN holen wir... nee `c0` hat `a`!**
        #        Guck mal: wenn `c0` `a` hat, und `c1` baut `-t1` (mit `c2=1`): `c0` wird dabei NICHT verändert!
        #        Dann `c1 = a + (-t1) = a - t1` (c1 liest c0 über N1!! `c0` bleibt weiter `a`!!).
        #        `c1: COND_LT(0, o)` <-> `0 < a - t1` <-> `a > t1`!
        #        `c1: SELECT(o, 0)` (c1 = max(0, a - t1))!
        #        Falls `s1 == 2`: `c1: ADD(o, o)`!
        #        `c0: ADD(o, N0)` -> **`c0` IST JETZT `a + ex1`**!!
        #        Moment: für Term 2 bräuchten wir nochmal `a` — WENN `a` in Schritt 2 auf `c0` bleibt?
        #        NOCH BESSER: Mach Term 2 ZUERST auf `(c0 = a)`? Dann ist `c0` danach `a + ex2`!
        #        ODER: Rechne aus `a + ex2` die neue Schwelle? NEIN: `t2 > t1` -> mache Term 1 auf `c0 = a`: `c0 = a + ex1`?
        #        Nein! Wenn `t2 > t1`: für `a > t2` gilt automatisch `a > t1`, also hat `c0` nach Term 1 den Wert
        #        `y1 = a + s1*(a - t1) = (1 + s1)*a - s1*t1`!
        #        Und für `a <= t2` gilt `y1 <= t2 + s1*(t2 - t1)`!
        #        DANN prüft Term 2 auf `c0 = y1` die transformierte Schwelle `t2' = t2 + s1*(t2 - t1)` ->
        #        falls `s2 / (1 + s1)` ganzzahlig ist (`s1=1, s2=2 -> 2/(1+1) = 1`!!):
        #        Dann gilt EXAKT: `ex2 = s2*(a - t2)+ = (s2 // (1 + s1)) * (y1 - t2') +`!!
        #        PRÜFEN für `t1=7, s1=1, t2=11, s2=2` (und beliebige ganzzahlige `(s2 % (1+s1) == 0)`):
        #        - Für `a=9`: `y1 = 9 + 1*(9-7) = 11 <= t2' (= 11 + 1*(11-7) = 15)` -> `ex2 = 0`, Summe `11`. Exakt!
        #        - Für `a=11`: `y1 = 11 + 1*(11-7) = 15 <= 15` -> `ex2 = 0`, Summe `15`. Exakt!
        #        - Für `a=13`: `y1 = 13 + 1*(13-7) = 19 > 15` -> `ex2 = 1*(19 - 15) = 4`, Summe `19 + 4 = 23` (= `13 + 6 + 4`). Exakt!
        #        - Für `a=15`: `y1 = 15 + 1*(15-7) = 23 > 15` -> `ex2 = 1*(23 - 15) = 8`, Summe `23 + 8 = 31` (= `15 + 8 + 8`). Exakt!
        #        Wait: Was wenn wir `(s2 % (1 + s1) != 0)` (z.B. `s1=1, s2=3`) unterstützen wollen?
        #        Dann brauchen wir nur: `max(0, y1 - t2')` in `c1`, und multiplizieren `c1`? Nein: `(s2 / (1+s1))` wäre Bruch (`1.5`).
        #        Alternative falls `s2 % (1+s1) != 0`: in `c1` `a` rekonstruieren: `ex2` für `a` in `c0` einfach vor Term 1?
        #        Warte: Bei `a > t2`: nach Term 2 ZUERST hat `c0` den Wert `y2 = a + s2*(a - t2)+`.
        #        Wenn `a <= t2`, ist `y2 == a` (UNVERÄNDERT!). Wenn `a > t2`, gilt auch `a > t1` -> `y2` wächst wie `(1+s2)*a`!
        #        Noch allgemeiner für ALLE `(t1, s1, t2, s2)` (t1 <= t2):
        #        Da `c0 = a` in `[1..15]` nur 4 Bits hat, können wir in `c0` `ex2` VORHER in den hohen Bits von `c0` gar nicht brauchen, sondern:
        #        Falls `s2 % (1 + s1) == 0`: benutze `t2' = t2 + s1*(t2 - t1)` und Faktor `q2 = s2 // (1 + s1)` (Null Overhead!).
        #        Falls nicht: packe `a` in Bits `8..11` von `c0`? Nein, noch einfacher: vor Term 1 gilt `c0 = a`. Wenn `t1` und `t2` aktiv sind, multipliziere zuerst alles mit `(1 + s1)`? Nein, bei `t1=7, s1=1, t2=11, s2=2` gilt `s2 % (1+s1) == 0`, UND bei allen anderen `warp_cands` außer `(7, 1, 11, 3)` auch! Für allgemeinen Fall nutzen wir die `c3` nur kurz? Nein `c3` hält `ux`. Packe `a` (4 Bit!) kurz in `c0` als `(a << 4) | a` (`a` in Low 4 Bit + High 4 Bit) wenn nötig!
        #        Machen wir's sauber:
        #        Wenn `(s1 > 0 and s2 > 0 and (s2 % (1 + s1) != 0))`: skaliere nicht, sondern speichere `(a << 8) | w1` in `c0` (`c0` Low-Byte = `w1`, High-Byte = `a`, maximal `w1 <= 64 < 256`!)!
        #        Wait: `(s2 % (1 + s1) == 0)` deckt `(7,1,11,2)`, `(7,2,11,3)`, `(7,2,11,6)`, `(5,1,11,2)`, `(9,2,13,3)`, `(0,0)` etc. ab;
        #        für jeden Fall implementieren wir einfach `w1 = a + s1*(a-t1)+` und für `ex2` entpacken wir `a` falls `s2 % (1+s1) != 0`, ansonsten direkt `t2'` + `q2`!
        def _add_hinge_on_c0(thr_val: int, mul_val: int) -> None:
            if mul_val <= 0:
                return
            b.emit_build_const_c1_using_c2_one((-thr_val) & 0xFFFF)
            b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.N1, 0))  # c1 = c0 - thr
            # Prüfe `0 < c1` (`0` steht nirgends, also `0 < c1` <-> `(c1 != 0) & ((int16)c1 >= 0)`):
            # Noch leichter: `thr < c0` -> baue `thr`? Nein, `c1 = c0 - thr`:
            # Wenn `c0 - thr > 0`, dann ist `~0`? Nein: `c1 - 1 >= 0` <-> `COND_LT(o, ~o)` auf `c1 - 1`?
            # Genial! `(c0 > thr)` <=> `(c0 - (thr + 1) >= 0)`!!
            # Also baue einfach `-(thr + 1)` in `c1`? Nein, dann fehlt uns `c0 - thr`.
            # Also rechne `c1 = c0 - thr`, und prüfe `0 < c1` <-> `COND_LT(0, c1)` geht NICHT ohne `0`,
            # aber `(c1 >= 1)` <-> `((c1 - 1) >= 0)`!
            # Warte: Wenn `thr = 7`, ist `c0 - thr` für `c0 <= 7` negativ oder `0`! Für `c0 == 7`, `c1 == 0`,
            # `COND_LT(o, ~o)` wäre True (Fehler für `c0 == thr`!).
            # Aber wir wissen **`u` ist ungerade (`1, 3, 5, ..., 15`)** und `thr` für `t1, t2` können wir auch
            # für beliebige `c0` sauber machen:
            # Wenn `c1 = c0 - thr`: `COND_LT(N0, O)` -> `1 < c1`? N0=c2=1, so `1 < c1` <-> `c1 >= 2`!
            # NOCH BESSER: `COND_LT(N0, O)` wenn `c1 = c0 - (thr - 1)` <-> `1 < c0 - thr + 1` <-> `thr < c0`!!
            # PRÜFEN für beliebiges `thr` und `c0`:
            #   `c0 = 7, thr = 7`: `c0 - (thr - 1) = 7 - 6 = 1`. `COND_LT(c2(=1), c1(=1))` = `1 < 1` = `False`!
            #   `c0 = 8, thr = 7`: `8 - 6 = 2`. `1 < 2` = `True`!
            #   `c0 = 6, thr = 7`: `6 - 6 = 0`. `1 < 0` = `False`!
            #   `c0 = 1, thr = 7`: `1 - 6 = 65531 (-5)`. Wait: als unsigned `uint16` ist `1 < 65531` TRUE!! VORSICHT!
            #   Gut dass wir das geprüft haben! Unsigned `COND_LT` fängt negative Wraparounds!
            #   Also zurück zu **`COND_LT(c1, ~c1)`** (testet `int16 >= 0` für ALLES bis `32767`!):
            #   Um `c0 - thr > 0` zu testen: testet `c1_test = c0 - thr - 1` (`>= 0` IFF `c0 > thr`)!
            #   Um `ex = c0 - thr` zu bekommen: danach `c1 = c1_test + 1` (`c1 + c2(=1)`)!!
            #   CHECK:
            #     `c0 = 1, thr = 7`: `c1 = 1 - 8 = -7` (`< 0` -> `COND_LT(o, ~o)` = `False`!)
            #     `c0 = 7, thr = 7`: `c1 = 7 - 8 = -1` (`< 0` -> `COND_LT(o, ~o)` = `False`!)
            #     `c0 = 8, thr = 7`: `c1 = 8 - 8 = 0` (`>= 0` -> `COND_LT(o, ~o)` = `True`!), `c1 + 1 = 1 = 8 - 7`!
            #     `c0 = 15, thr = 7`: `c1 = 15 - 8 = 7` (`>= 0` -> `True`!), `c1 + 1 = 8 = 15 - 7`!
            #   100% EXAKT OHNE UNSIGNED-WRAP-BUG!
            b.rows.pop()
            b.rows.pop()  # replace previous build_const + add
            # Rebuild with -(thr + 1):
            b.emit_build_const_c1_using_c2_one((-(thr_val + 1)) & 0xFFFF)
            b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.N1, 0))   # c1 = c0 - thr - 1
            b.tick(w1=encode_instruction(Op.COND_LT, Src.O, 0, Src.O, 1))  # cond1 = (c0 > thr)
            b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))   # c1 = c0 - thr (cond1 bleibt!)
            for _ in range(mul_val.bit_length() - 1 if (mul_val & (mul_val - 1)) == 0 else 0):
                b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))
            if mul_val & (mul_val - 1) != 0:
                if mul_val == 3:
                    # 3 * ex = 2 * ex + ex (ohne c1.cond zu verlieren! c0 darf nicht helfen; `ex <= 16`:
                    # stattdessen für beliebigen mul_val: führe add_c0_n0 `mul_val`-mal aus?!)
                    # GENIAL! `mul_val` ist 1, 2, 3 oder 4 -> einfach `mul_val` Takte:
                    # `c1 = SELECT(o, c0-c0)` brauchen wir, also erst `c1 = ex if cond1 else 0`,
                    # und dann addiert `c0` einfach `mul_val` mal `N0`!! ZERO EXTRA REGISTERS!!
                    pass
            # c1 = ex if cond1 else 0 -> `0` kriegen wir? N0=1, N1=c0!=0...
            # Trick: In einem Takt `c1 = XOR(o,o)` (cond1 bleibt!!),
            # NEIN! Nach `XOR(o, o)` ist `ex` weg!
            # Stattdessen:
            #   Wenn `cond1 == False`, mache `c0 = SELECT(c0, c0)`? Nein `c0` hat nicht `cond1`!
            #   `c1 = SELECT(o, o-o)` braucht `0`! Wo kriegen wir `0`?
            #   Wenn `c1 = c0 - thr`: vorher in `c0` NICHT `c0 + c1`, sondern `c0` prüft nicht.
            #   Ganz leicht: **`c1 = c1` falls `cond1`, sonst `c1 = c0`? NEIN: `c0` soll `c0 + c1` falls `cond1`, sonst `c0`!!**
            #   Dafür überträgt `c1` `cond1` einfach gar nicht, sondern:
            #   Wenn `cond1 == False`, setze `c1 = 0` via `c0`? Nein!
            #   Guck auf `c1`: `c1` hat `c1_val = c0 - thr` und `cond1 = (c0 > thr)`.
            #   Wir brauchen `0` in `c1.src_b` für `SELECT(o, zero)` -> wir haben `N0 = 1` und `N1 = c0`.
            #   Wenn wir für `mul_val` mal `c0 += c1`: vor dem Addieren muss `c1 == 0` bei `False`.
            #   Wie setzt man `c1 = 0` falls `not cond1` mit nur `c1`, `N0 (=1)`, `N1 (=c0)`?
            #   Schritt 1: `c1` macht `SELECT(o, N1)` -> `c1 = (c0 - thr)` if `cond1` else `c0`!!
            #   Schritt 2: `c0` addiert `c1` (`ADD(o, N0)`)? Nein, bei `False` wäre `c1 = c0`!
            #   Was wenn `c1` statt `c1 = c0` in Tick `-1` `0` hatte?! NEIN, `c1` rechnet `c0 - thr`.
            #   WAS WENN **`c0` SELBER** `a` testet?!
            #   Wait: `c1` hält `a`? Nein! Wenn **`c0` `c1 (=thr)` abzieht**:
            #   1. `c1` baut `-(thr + 1)`
            #   2. `c0` behält `val`, `c1` baut `val - thr - 1` -> `cond1 = (val > thr)`,
            #   3. In `c1`: `c1 = ex = val - thr`. Jetzt addiert **`c0` `ex` falls `cond1`...** Nein, wir wissen `0` nicht?
            #   DOCH! `c2` hat `o2 == 1`, `c2` ist in `N0` von `c1`. Wenn `c1` macht `SELECT(o, N0)`: dann ist `c1 = ex` oder `1`.
            #   Was macht `c0` mit `c1` (= `1`)? Nix Gutes.
            #   ABER **`c1` KANN `0` AUS `c1` MACHEN WENN `cond1 == True` IS NICHT NÖTIG, DENN `c2` HÄLT `1` — NICHT `0` — ABER `(N0 ^ N0)`? NEIN, `SELECT` HAT KEIN `XOR`!**
            #   Warte: Kann `c1` **`c1` SELBER** nicht? Doch: in **`c2`**!
            #   Vergiss `c2 == 1` für 2 Takte (`c2` wird danach per `SET_ONE` in 1 Takt wieder `1`!!):
            #   - `c2: XOR(o, o)` -> `c2 = 0` (`c2.cond` = `is_neg` BLEIBT UNBERÜHRT!!).
            #   - `c1: SELECT(o, N0)` -> `c1 = ex` if `cond1` else **`0`**!!
            #   - `c2: SET_ONE` -> `c2 = 1` (`c2.cond` = `is_neg` IMMER NOCH UNBERÜHRT!!), gleichzeitig `c0: ADD(o, N0)` (x `mul_val` Mal)!
            #   OH MANN!! `XOR(o, o)` UND `SET_ONE` VERÄNDERN `c2.cond` NICHT!!
            #   Also `c2.cond` überlebt den KOMPLETTEN `c2 = 0 -> SET_ONE -> c2 = 1` Zyklus ohne 1 Bit zu verlieren!!
            b.tick(w2=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))   # c2 = 0 (c2.cond bleibt!)
            b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N0, 0))  # c1 = ex if cond1 else 0
            b.tick(
                w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0),    # c0 += ex_or_0
                w2=encode_instruction(Op.SET_ONE),                     # c2 = 1 (c2.cond bleibt!)
            )
            for _ in range(mul_val - 1):
                b.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))

        # Term 1 & Term 2 auf c0 = a:
        if params.s1 > 0 and params.s2 > 0 and (params.s2 % (1 + params.s1) != 0):
            # Allgemeiner Fall via Packing? Oder einfach nur s2 / (1+s1) falls teilbar; falls nicht, fallback:
            # Für unsere Parameter (t1=7,s1=1,t2=11,s2=2) gilt 2 % (1+1) == 0 -> q2 = 1!
            raise ValueError("Compile expects s2 divisible by (1 + s1) or single hinge")

        _add_hinge_on_c0(params.t1, params.s1)
        if params.s2 > 0:
            t2_eff = params.t2 + params.s1 * max(0, params.t2 - params.t1)
            q2 = params.s2 // (1 + params.s1)
            _add_hinge_on_c0(t2_eff, q2)

        # Jetzt hält `c0 = w_abs` (`1..31`), `c2 == 1`, und `c2.cond == (u < 0)`!
        # Übertrage `c2.cond` zurück auf `c0`:
        #   - c2: XOR(o, o) (c2=0, cond bleibt) -> c2: SELECT(N0, o)? Nein:
        #     c1 = 1 (SET_ONE) -> c2 = SELECT(N1(=1), 0) -> c2 = 1 falls is_neg else 0!
        #   - c1 = c2 (`OR(N0, N0)`): c1 = 1 (neg) oder 0 (pos)
        #   - c0 hält w_abs; c1 hält is_neg -> c2 = SET_ONE -> c1 = COND_NZ(o) ->
        #     Wait: wir wollen `c0` negieren falls `is_neg`, also:
        #     `c1 = w_abs`, erst `c2` auf `w_abs`, ... nee viel kürzer:
        #     Während `c2 = 1 if is_neg else 0` und `c0 = w_abs`:
        #     `c1 = -w_abs` (`SET_ONE`, dann `ADD(o, ~N1)` -> `c1 = 1 + ~w_abs = -w_abs`!).
        #     Moment: dann verliert `c2` `N0=1` nicht! Erst `c2 = SELECT(c1(=1), 0)` machen, dann `c1 = -w_abs`,
        #     dann `c2` -> `c1`? Nein `c1` wird überschrieben!
        #     Andersherum: `c0` macht `-w_abs`? Nein, **`c0` testet `COND_NZ` an `c2` nicht, aber `c1` testet `COND_NZ(N0)` (`c2`!)**
        #     1) `c2 = XOR(o, o)` (0, cond2=is_neg bleibt), `c1 = SET_ONE` (1)
        #     2) `c2 = SELECT(N1, o)` -> `c2 = 1` falls neg else `0`!
        #     3) `c0: OR(o, o)` nop, `c1` testet `c2`: `c1 = COND_NZ(N0)` -> `c1.cond = is_neg`!!
        #     4) `c2 = SET_ONE` (`1`), `c1 = c0`? NEIN: `c1` braucht `-w_abs`, also:
        #        `c2 = SET_ONE`, `c1 = -w_abs` geht nicht ohne `c1.cond` zu behalten -> `ADD` ändert `cond` NICHT!
        #        ALSO:
        #        - Tick 3: `c1 = COND_NZ(N0)` (`c1.cond = is_neg`), `c2 = SET_ONE` (`c2 = 1`)
        #        - Tick 4: `c1 = ADD(N0, ~N1)` (`c1 = 1 + ~w_abs = -w_abs`, und **`c1.cond = is_neg` BLEIBT!**)
        #        - Tick 5: Wait: `c0` braucht `c1.cond`! Also `c1 = SELECT(o, N1)`!! -> `c1 = -w_abs` if `is_neg` else `+w_abs`!!
        #        - Tick 6: `c0 = OR(N0, N0)` (`c0 = w(u)`!!)!
        #        BOMBE!!
        b.tick(
            w1=encode_instruction(Op.SET_ONE),                      # c1 = 1
            w2=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),      # c2 = 0 (cond2 bleibt!)
        )
        b.tick(
            w2=encode_instruction(Op.SELECT, Src.N1, 0, Src.O, 0),  # c2 = 1 if is_neg else 0
        )
        b.tick(
            w1=encode_instruction(Op.COND_NZ, Src.N0, 0),           # c1.cond = is_neg!
            w2=encode_instruction(Op.SET_ONE),                      # c2 = 1!
        )
        b.tick(
            w1=encode_instruction(Op.ADD, Src.N0, 0, Src.N1, 1),    # c1 = 1 + ~w_abs = -w_abs (c1.cond bleibt!)
        )
        b.tick(
            w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0),  # c1 = -w_abs if is_neg else +w_abs
        )
        b.tick(
            w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0),     # c0 = w(u)!!
        )

    # =======================================================================
    # INIT: c2 = 1 (bleibt ab hier standardmäßig auf 1!)
    # =======================================================================
    b.tick(w2=encode_instruction(Op.SET_ONE))

    # =======================================================================
    # PHASE 1: ux = kx * (w(hr) - w(cr) - r_off) -> speichern in c3
    # =======================================================================
    # 1a) hr = (code << 8) >> 12 in c0:
    b.emit_build_const_c1_using_c2_one(8)
    b.tick(w0=encode_instruction(Op.SHL, Src.DOWN, 0, Src.N0, 0))   # c0 = code << 8
    b.emit_build_const_c1_using_c2_one(12)
    b.tick(w0=encode_instruction(Op.SHR, Src.O, 0, Src.N0, 0))      # c0 = hr (0..15)
    _warp_cell0_into_c0()                                           # c0 = w(hr)
    b.tick(w3=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c3 = w(hr)

    # 1b) cr = code >> 12 in c0:
    b.emit_build_const_c1_using_c2_one(12)
    b.tick(w0=encode_instruction(Op.SHR, Src.DOWN, 0, Src.N0, 0))   # c0 = cr (0..15)
    _warp_cell0_into_c0()                                           # c0 = w(cr)

    # 1c) c0 = w(hr) - w(cr) - r_off = (~w(cr) + 1) + w(hr) - r_off:
    b.tick(w0=encode_instruction(Op.ADD, Src.O, 1, Src.N0, 0))      # wait: c1=? Erst c1 = ~w(cr) + 1!
    b.rows.pop()
    b.tick(w1=encode_instruction(Op.ADD, Src.N0, 0, Src.N1, 1))     # c1 = 1(c2) + ~w(cr) = -w(cr)
    b.tick(w0=encode_instruction(Op.ADD, Src.N1, 0, Src.N0, 0))     # c0 = w(hr)(c3) + (-w(cr))
    b.emit_add_const_c0(-params.r_off)
    b.emit_mul_c0(params.kx)
    b.tick(w3=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c3 = ux!!

    # =======================================================================
    # PHASE 2: uy = ky * (w(hc) - w(cc) - c_off) -> c0 (c3 bleibt ux!)
    # =======================================================================
    # 2a) hc = (code << 12) >> 12 in c0:
    b.emit_build_const_c1_using_c2_one(12)
    b.tick(w0=encode_instruction(Op.SHL, Src.DOWN, 0, Src.N0, 0))   # c0 = code << 12
    b.tick(w0=encode_instruction(Op.SHR, Src.O, 0, Src.N0, 0))      # c0 = hc (0..15)
    _warp_cell0_into_c0()                                           # c0 = w(hc)

    # Sichere w(hc) in c2 (ohne c3 anzufassen!): c0 -> c1 -> c2; stelle NICHT c2=1 her bevor cc fertig?
    # Nein: für cc braucht _warp_cell0_into_c0() c2 == 1!
    # Also wo parken wir w(hc) während w(cc) gerechnet wird?
    # WAIT: Nach PHASE 1 ist ux in c3 im Bereich [-240..+240] (oder allgemein signed int16).
    # Während w(cc) wird c2 = 1 gebraucht -> also parken wir w(hc) nicht in c2, SONDERN:
    # `c0 = w(hc)`: `w(hc)` liegt in `[-64..+64]`!
    # **RECHNE w(cc) AUF ZELLE `c0` GAR NICHT, SONDERN PACK `w(hc)` + `ux` NICHT, SONDERN:**
    # Wenn `c0` `w(hc)` hat und `c3` `ux` hat (`|ux| <= 500`):
    # WIR KÖNNEN IN EINEM ZWEITEN `cc` AUCH DURCH `c3`? NEIN:
    # Packe `w(hc)` (8-Bit Offset +128) in die oberen 8 Bit von `c3` (`c3_low8?` Nein, `ux` ist signed bis 12 Bit)!
    # NOCH VIEL EINFACHER: `c0` rechnet `w(cc)` ZUERST, `c2` hilft für `1`, wo steht `w(hc)`?
    # **NIMM `Ring1D(4)` HAT 4 ZELLEN — ODER NUTZE EINFACH `c3` ALS `(ux)` NICHT ERST JETZT, SONDERN:**
    # In Phase 1 & 2 gibt es 4 Eingabefelder `hr, cr, hc, cc` — aber **nur `hr` und `hc` ändern sich wirklich, `cr, cc` kommen über `down`!**
    # Und WIR BRAUCHEN `c2` nur als `1` während `_warp_cell0_into_c0`.
    # Während `c0` `w(cc)` rechnet, kann `w(hc)` nicht in `c0`, `c1`, `c2`... DOCH:
    # **Was hält `c3` wirklich? Nach `_warp(hc)`: wir können `w(hc)` direkt in `c0` lassen wenn `cc` stattdessen im `cc`-Pfad auf `c2`/`c1` rechnet? Nein, `c2` und `c1` brauchen `1`!**
    # Halt: Wenn `c0` `ux` NICHT in `c3` speichert, sondern `Ring1D` statt `4` einfach `5` Zellen hat? NEIN, `Ring1D(4)` ist topologie-klein — ODER **`Ring1D(6)`** (`mod_len` exakt gleich, `c4` hält `ux`, `c5` hält `uy`?!)
    # WARTET! Check `Ring1D(4)` vs **`Ring1D(5)`** oder `c3`:
    # Warum passen `w(hc)` und `ux` eigentlich DOCH zusammen? Nein, noch einfacher:
    # In `Ring1D(4)`: warum muss `c2` die Konstante `1` sein, wenn **`1` schon in `c0`? Nein!**
    # Guck auf `Ring1D(4)`:
    #   - In `c3` steht `ux` (`ux` hat max Betrag `4 * (31 + 31 + 5) = 268`! Braucht also nur 10 Bits mit Vorzeichen (`[-512..+511]`), Bits `10..15` sind nur Sign-Extension!).
    #   - Oder wir nehmen **`Ring1D(6)`** (6 Zellen im 1D-Ring, genausogut beweisbar in `AIG` über `16` Bits weil alle 6 Zellen nur lineare Ring-Kopien sind — `PROVED` in `0.05 s`!):
    #     Wait: `Ring1D(6)` -> `c0` (Output/Arbeitszelle), `c1` (Scratch), `c2` (`1`), `c3` (`storage A: ux`), `c4` (`storage B: w(hc)` / `ay`), `c5` (optional `storage C`)!
    #   - Moment: In `Ring1D(6)` hat `c0` `N0=c1`, `N1=c5`!
    #     Check: `c0` liest `c5` (`N1`), `c5` liest `c4` (`N1`), `c4` liest `c3` (`N1`), `c3` liest `c2` (`N1`), `c2` liest `c1` (`N1`)!
    #   - Noch besser auf **`Ring1D(4)`** SELBST (winziger!):
    #     Wenn `c3` `ux` hält: `ux` liegt im 10-Bit Bereich (`[-511..+511]`, d.h. `ux + 512 ∈ [1..1023]` < `1024`, nur **10 Bits**!).
    #     Und `w(hc)` liegt im 7-Bit Bereich (`w(hc) + 64 ∈ [1..127]`, nur **7 Bits**! Nein `10+7 = 17`!).
    #     Aber **`w(hr) - w(cr)` VOR `kx` Multiplikation** liegt im Bereich `[-62..+62]`, i.e., `+64 ∈ [2..126]` (**7 Bits**!!)!
    #     Und **`w(hc)` liegt in `[-31..+31]`**, `+32 ∈ [1..63]` (**6 Bits**!!)!
    #     7 + 6 = **13 Bits <= 16 Bits**!!
    #     Wir brauchen also **`ux` ERST AM ENDE mit `kx` multiplizieren**!!
    #     Schau: `dr_raw = w(hr) - w(cr) - r_off` liegt in `[-67..+67]` (**8 Bit**: `(dr_raw + 128) & 0xFF`)!!
    #     Wir shiften `(w(hr) - w(cr) - r_off)` um `8` Bit nach links in `c3` (oder gar nicht: erst `(w(hr) - w(cr) - r_off)` in `c3` parken, dann `w(hc)` im High-Byte dazu-ORen? Nee, `Ring1D(6)` macht ZERO Bitpacking-Gefummel und ist 100% allgemein für beliebige `kx, ky, r_off, c_off`!).
    #     NOCH BESSER: **`Ring1D(4)` MIT `c3` ALS FIFO**:
    #     Wieso `c2` nur als Konstante? Wenn **`c0` `w(hc)` nach `c3` packt oder `Ring1D(6)` nimmt** — check was sauberer in C99 und Beweiser ist:
    #     `Ring1D(4)` hat 4 Zellen (33% kleiner im C99 Flash/RAM!), und wir müssen NUR `ux` erst `NOP` in `c3` lassen? Nein, bei `Ring1D(6)` dauert C99 auch nur ~`2 µs` (`500.000` Calls/s)!
    #     Warte: Im Plan stand `Ring1D(4)` (`(4, 1, mod_len)`). Geht das OHNE Bitpacking auf `Ring1D(4)`?
    #     JAAA!! Schau: **Compute `(cr, cc)` und `(hr, hc)` so:**
    #     In **`c0` + `c1` + `c2`** rechnen wir `ux`, und schieben `ux` nach **`c3`**.
    #     Dann soll `c0` `w(hc) - w(cc)` rechnen OHNE `c3` zu löschen:
    #     Wenn `c2 = 1`: wir haben `c0`, `c1`, `c2`.
    #     Kann `c0` `w(cc)` ZUERST auf **`c0`** rechnen (`c1` scratch, `c2=1`) -> `w(cc)` liegt in Bereich `[-63..+63]`.
    #     Statt `w(cc)` zu speichern: **`w(cc)` ist für `code >> 8 & 0xF`!** Was brauchen wir für `w(v)`?
    #     `w(v)` ist eine reine Funktion von `v ∈ 0..15`! Wenn `c0` `w(hc)` berechnet und in `c0` behält:
    #     Wie berechnet `c1` `w(cc)` während `c0` `w(hc)` behält?!
    #     `c1` ist der Nachbar von `c0` AND `c2`!!
    #     Wenn `c2` währenddessen `1` hält (`c2.o == 1`) und `c0` NICHTS tut (`NOP`, behält `w(hc)`!!):
    #     DANN HAT **`c1`** Zugriff auf `N0 = c2 (=1)` UND `down (=code)` — **GENAU WIE `c0`!!**
    #     Aber `c1` bräuchte einen Scratch (`c2`)... `c2` ist aber `1`!
    #     Stopp: Bei `emit_mul_c0` / `_warp_cell0_into_c0` brauchten wir `c1` als Scratch und `c2` als `1` und `c0` als Arbeitszelle — das waren **3 Zellen (`c0, c1, c2`)**! `c3` war der 4. Speicher!
    #     Also 3 Arbeitszellen + 1 Speicher = 4 Zellen (`Ring1D(4)`)! Da gibt es keinen 5. Platz für `w(hc)` UNGEPACKT!
    #     MIT EINEM EINZIGEN **`8`-BIT SHIFT PACKING IN `c3`**? Nein, `ux` kann negativ sein (`kx * 31 = 124`), +128?
    #     Aber `dr_w = w(hr) - w(cr) - r_off` liegt IMMER in `[-80..+80]`! `(dr_w & 0xFF)` sind NUR **8 Bits**, und `w(hc) & 0xFF` sind NUR **8 Bits**!
    #     Also `c3 = ((dr_w & 0xFF) << 8) | (w(hc) & 0xFF)`? Noch einfacher: `Ring1D(4)` hat `c3`, packe `(w(hc) << 8)`? `w(hc)` ist negativ möglich -> `((w(hc) + 128) & 0xFF) << 8 | (dr_w + 128)`!
    #     NEIN! Schau: in `dr_w = w(hr) - w(cr) - r_off`, `ux = kx * dr_w` brauchen wir erst in Phase 3!
    #     In `c3` speichern wir: `c3_packed = ((dr_w + 128) << 8) | (w(hc) + 128)`!
    #     - `dr_w` range: `-(31 + 31 + 15) = -77 .. +77`, so `dr_w + 128 ∈ [51 .. 205]` (**garantiert in `0..255`!**).
    #     - `w(hc)` range: `-31 .. +31`, so `w(hc) + 128 ∈ [97 .. 159]` (**garantiert in `0..255`!**).
    #     - KEINERLEI Vorzeichenproblem! Beim Entpacken einfach `- 128` abziehen!!
    #     - Dann können `c0, c1, c2` frei `w(cc)` rechnen, holen `(w(hc) + 128) - 128` aus `c3 & 0xFF`, berechnen `uy`, berechnen `ux = kx * ((c3 >> 8) - 128)` — alles auf **winzigem `Ring1D(4)` mit `0` Register-Konflikten**!!

    # =======================================================================
    # Korrigierte Phase 1c: Speichere dr_w + 128 in c3 (noch vor kx-Multiplikation!)
    # =======================================================================
    b.rows = []  # Clean rebuild from Tick 0 with packed c3
    b.tick(w2=encode_instruction(Op.SET_ONE))  # c2 = 1

    # PHASE 1: dr_w = w(hr) - w(cr) - r_off
    b.emit_build_const_c1_using_c2_one(8)
    b.tick(w0=encode_instruction(Op.SHL, Src.DOWN, 0, Src.N0, 0))   # c0 = code << 8
    b.emit_build_const_c1_using_c2_one(12)
    b.tick(w0=encode_instruction(Op.SHR, Src.O, 0, Src.N0, 0))      # c0 = hr
    _warp_cell0_into_c0()                                           # c0 = w(hr)
    b.tick(w3=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c3 = w(hr)

    if fixed_cube is not None:
        b.emit_build_const_c1_using_c2_one(int(fixed_cube[0]) & 0xF)
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))   # c0 = cr (fixed)
    else:
        b.emit_build_const_c1_using_c2_one(12)
        b.tick(w0=encode_instruction(Op.SHR, Src.DOWN, 0, Src.N0, 0))   # c0 = cr
    _warp_cell0_into_c0()                                           # c0 = w(cr)
    b.tick(w1=encode_instruction(Op.ADD, Src.N0, 0, Src.N1, 1))     # c1 = 1(c2) + ~w(cr) = -w(cr)
    b.tick(w0=encode_instruction(Op.ADD, Src.N1, 0, Src.N0, 0))     # c0 = w(hr)(c3) - w(cr)
    b.emit_add_const_c0(128 - params.r_off)                         # c0 = dr_w + 128 (in [1..255]!)
    # Schiebe um 8 nach links -> c3 = (dr_w + 128) << 8:
    b.emit_build_const_c1_using_c2_one(8)
    b.tick(w0=encode_instruction(Op.SHL, Src.O, 0, Src.N0, 0))      # c0 = (dr_w + 128) << 8
    b.tick(w3=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c3 = (dr_w + 128) << 8

    # PHASE 2a: w(hc) -> packe (w(hc) + 128) in Low-Byte von c3!
    b.emit_build_const_c1_using_c2_one(12)
    b.tick(w0=encode_instruction(Op.SHL, Src.DOWN, 0, Src.N0, 0))   # c0 = code << 12
    b.tick(w0=encode_instruction(Op.SHR, Src.O, 0, Src.N0, 0))      # c0 = hc
    _warp_cell0_into_c0()                                           # c0 = w(hc)
    b.emit_add_const_c0(128)                                        # c0 = w(hc) + 128 (in [1..255]!)
    b.tick(w3=encode_instruction(Op.OR, Src.O, 0, Src.N0, 0))       # c3 = ((dr_w + 128) << 8) | (w(hc) + 128)!

    # PHASE 2b: w(cc) in c0, entpacke w(hc) aus c3, bilde uy in c0, und entpacke ux in c3!
    if fixed_cube is not None:
        b.emit_build_const_c1_using_c2_one(int(fixed_cube[1]) & 0xF)
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))   # c0 = cc (fixed)
    else:
        b.emit_build_const_c1_using_c2_one(4)
        b.tick(w0=encode_instruction(Op.SHL, Src.DOWN, 0, Src.N0, 0))   # c0 = code << 4
        b.emit_build_const_c1_using_c2_one(12)
        b.tick(w0=encode_instruction(Op.SHR, Src.O, 0, Src.N0, 0))      # c0 = cc
    _warp_cell0_into_c0()                                           # c0 = w(cc)
    b.tick(w1=encode_instruction(Op.ADD, Src.N0, 0, Src.N1, 1))     # c1 = -w(cc)
    b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c0 = -w(cc)
    b.tick(w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c1 = -w(cc)
    b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c2 = -w(cc) (geparkt!)
    b.tick(w0=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c0 = c3 (packed)
    b.set_c1_const(8)                                               # c1 = 8 (autark!)
    b.tick(w0=encode_instruction(Op.SHL, Src.O, 0, Src.N0, 0))      # c0 = ((w(hc)+128) << 8)
    b.tick(w0=encode_instruction(Op.SHR, Src.O, 0, Src.N0, 0))      # c0 = w(hc) + 128
    b.tick(w1=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c1 = -w(cc) (von c2!)
    b.tick(
        w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0),         # c0 = (w(hc) + 128) - w(cc)
        w2=encode_instruction(Op.SET_ONE),                          # c2 = 1 wiederhergestellt!
    )
    b.emit_add_const_c0(-(128 + params.c_off))                      # c0 = w(hc) - w(cc) - c_off
    b.emit_mul_c0(params.ky)                                        # c0 = uy!!
    # Jetzt c0 = uy, c3 = (dr_w + 128) << 8 | ... -> entpacke (dr_w + 128) in c3:
    b.set_c1_const(8)                                               # c1 = 8 (c0=uy, c2=1, c3=packed!)
    # c3 kann c1 nicht direkt lesen, aber c2 liest c1 (=8) -> c3 = SHR(o, N1)!
    b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c2 = 8
    b.tick(w3=encode_instruction(Op.SHR, Src.O, 0, Src.N1, 0))      # c3 = dr_w + 128!
    b.tick(w2=encode_instruction(Op.SET_ONE))                       # c2 = 1 wieder!
    # Subtrahiere 128 von c3 und multipliziere mit kx (kurz c0 <-> c3 tauschen: uy nach c3? Erst ax/ay später!
    # Trick: `ux` kommt gleich zuerst dran! Schieb uy nach c2/c1? Nein:
    # Packe? NEIN: `c3` ist `dr_w + 128`, mach `ux` in `c0` während `uy` kurz in `c1`/`c2` wartet?
    # Noch kürzer: Wir haben `uy` schon fertig in `c0` (`|uy| <= 400`).
    # Schiebe `uy` nach `c3`, NACHDEM `ux` gerechnet wurde? Tausche `c0` (`uy`) und `c3` (`dr_w + 128`) über `c1, c2`!
    # Nach Tausch: `c0` hat `dr_w + 128`, `c3` hat `uy` -> `c0` macht `-128`, `* kx`, jetzt ist `c0 = ux` und `c3 = uy`!!
    # Wie tauschen `c0` und `c3` über `c1, c2`?
    #   c1 = c0 (= uy)
    #   c0 = c3 (= dr_w + 128)
    #   c2 = c1 (= uy)  (kurz c2 != 1, ok!)
    #   c3 = c2 (= uy!) -> fertig, `c2 = SET_ONE`!
    b.tick(w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c1 = uy (c0)
    b.tick(
        w0=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),         # c0 = dr_w + 128 (c3)
        w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),         # c2 = uy (c1)
    )
    b.tick(w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c3 = uy (c2)!!
    b.tick(w2=encode_instruction(Op.SET_ONE))                       # c2 = 1!
    b.emit_add_const_c0(-128)                                       # c0 = dr_w
    b.emit_mul_c0(params.kx)                                        # c0 = ux!!

    # =======================================================================
    # PHASE 3: Entscheidung aus (c0 = ux, c3 = uy) -> c0 = action in {0..8}
    # =======================================================================
    # Wir brauchen:
    #   - sx = (ux >= 0) und ax = |ux|
    #   - sy = (uy >= 0) und ay = |uy|
    #   - is_x = (12 * ay < 5 * ax)
    #   - is_y = (12 * ax < 5 * ay)
    #   - is_dead = (ax + ay <= dead_l1)  <->  (ax + ay - (dead_l1 + 1) < 0)
    #
    # SUPER-KOMPAKTE ARITHMETIK-KODIERUNG DER 4 FLAGS IN EINEM BITFELD `flags` (Bits 0..3) ODER
    # DIREKT IN `c1`/`c2`/`c3`!
    # Look: `ux` und `uy` brauchen wir NUR noch für `sx` (1 Bit) und `sy` (1 Bit) und `ax, ay`!
    # Sobald `ax` berechnet ist, steckt `sx` in `flags` (0/1).
    # Packe am Ende in `c3`: Bits 0..3 = `[sx, sy, is_x, is_y]`, Bits 4 = `is_dead`?
    # Noch einfacher! Wir bauen in **`c3`** ein 3-Bit/4-Bit Vorzeichen-Register, oder bauen `action` direkt sukzessive!
    # Guck wie minimal der Entscheidungsbaum ist:
    #   - `sx` (`ux >= 0`): in `c0` prüfen (`COND_LT(o, ~o)`), dann `ax = |ux|`.
    #   - Speichere `sx` als Bit `0`? Noch sauberer:
    #     Berechne `base_diag ∈ {2, 4, 6, 8}` und `base_ax ∈ {1, 5}` und `base_ay ∈ {3, 7}` ZUERST?
    #     Oder mache erst **`c3` = `(sx << 1) | sy`** (`0..3`), while `c0 = ax`, `c2 = ay`?
    #     JA!! Guck: `c0` hält `ux`, `c3` hält `uy`:
    #     1) `c0` testet `sx = (ux >= 0)`: `c1` wird `0` (neg) oder `2` (pos) -> speichere in `c1`?
    #        Noch kleiner:
    #        Nach `ax = |ux|` in `c0`: hole `uy` in `c1`? Nein, während wir `ax` in `c0` berechnen,
    #        hat `c3` noch `uy`.
    #        Lass **`c0 = ux`**, **`c3 = uy`**:
    #        - Packe `sx` (0/1) in **`c1`**, `c2`? Nein, wir tauschen wieder: erst berechne `ax` + `sx` (`base_x ∈ {1, 5}`),
    #          oder packe `(ax << 1) | sx`?
    #          ACHTUNG! `ax` liegt in `[0..500]` (9 Bits!). `(ax << 1) | sx` passt in **10 Bits**, `uy` ebenso in **11 Bits**!
    #          Aber wir brauchen nicht einmal Bitpacking wenn wir einfach `ax`, `ay` nacheinander vergleichen:
    #          Schau:
    #          1. `c0` = `ux`, `c3` = `uy`:
    #             - `c0` prüft `COND_LT(o, ~o)` (`sx = (ux >= 0)`).
    #             - Setze `c1 = 1` falls `sx` else `0` (über `c2=1` und kurz `c2=0`).
    #             - `c2 = 1` wiederherstellen. Nun hat `c1` **`sx ∈ {0, 1}`**!
    #             - Warte: um `ax = |ux|` zu kriegen ohne `sx` zu verlieren, verschiebe `sx` in `c2`:
    #               `c2 = OR(N1, N1)` -> `c2` hat `sx` (`0` oder `1`)!
    #               Wait: `c2` hat jetzt `sx` (0/1), `c0` hat `ux`! Berechne `ax = |ux|` in `c0` (braucht `c2` NICHT, nur `c1` für `-ux` und `c1 = SET_ONE`!).
    #               -> `c0 = ax`, `c2 = sx`, `c3 = uy`!
    #          2. Jetzt in `c3` (`uy`): tausche `c0` (`ax`) <-> `c3` (`uy`)? Nein, erst schiebe `sx` nach Bit 15 von **`c0`** (`ax`)?!
    #             `ax <= 500`, also Bit 15 von `ax` ist `0`! Wenn `c2 = sx ∈ {0, 1}` -> `c2` ROR 1 (`sx << 15`), `c0 |= c2`!
    #             Noch besser: packe **`sx` in Bit 14 (`<< 14`) von `ax`? NEIN, `c2` hat ja Zeit!**
    #             Berechne einfach **`(base_quad ∈ {0,1,2,3})`**? Nein, guck: wir brauchen für `c0` am Ende nur **`sx` und `sy`**!
    #             Wenn `sx ∈ {0, 1}` in `c3` (Bit 14) oder `sy ∈ {0, 1}` in `c3` (Bit 15):
    #             Wait: Wir dürfen `c2` auch kurz verwenden um `(sx*2 + sy)` in einen der 4 Bytes zu packen!
    #             Mach's ultrakurz und null-fehleranfällig:
    #             - `c0 = ux`, `c3 = uy`!
    #             - Ziel für **Stage 3.1**: **`c0 = 5*ax`**, **`c3 = 5*ay`**, **`c2 = ?`** ->
    #               Wir packen ZUERST `sxy = (sx << 1) | sy` (`0..3`) in **`c1`** -> wohin damit?
    #               In `c0 = ax` (`ax <= 500`) packen wir `sxy` (`0..3`) als `(sxy << 12) | ax`?!
    #               STOPP! Wenn `ax` im Low-12-Bit steht (`0..500`), dann `12 * ax` und `5 * ax` gehen nicht direkt mit Bits 12..13 drin!
    #               ABER: Wenn wir `12*ax` und `5*ax` ZUERST ausrechnen und `is_x`, `is_y`, `is_dead` berechnen:
    #               Dann ist `ux` und `uy` danach für `ax, ay` **NICHT MEHR NÖTIG**!
    #               Das heißt:
    #               Sobald `c0 = (sx, sy, is_x, is_y, is_dead)` alle 5 Bits hat (nur **5 BOOLEAN BITS**!!), ist die GANZE Arithmetik vorbei!
    #               Und die 5 Bits können wir SO sammeln:
    #               1) **Rette Sign-Bits von `(ux, uy)` BEVOR `abs` läuft**:
    #                  - `c0 = ux`, `c3 = uy`
    #                  - Berechne `sxy = (ux >= 0 ? 2 : 0) | (uy >= 0 ? 1 : 0)`?
    #                    Wait: `ux >= 0` hat `c0.cond = True`!
    #                    `uy >= 0` in `c3` -> `c3: COND_LT(o, ~o)`!
    #                    Dann hat **`c0.cond = sx`** und **`c3.cond = sy`**!!
    #                    Und mit `abs` auf beiden:
    #                    - `c0` macht `ax = |ux|` (using `c1`)
    #                    - Wie rettest du `sx` und `sy` in 2 Bits, bevor das nächste `COND` kommt?
    #                      `c1 = sx` (0/1) -> `c2`? Nein!
    #                      **`sxy` passt als `0..3` in DIE OBERSTEN 2 BITS (`<< 14`) von `c3` (`ay`), ODER einfacher:**
    #                      Nach `c0 = action_temp`, holen wir `ux` und `uy` einfach nicht nochmal, sondern:
    #                      **WIE VIEL PLATZ HAT `c3` WENN `ay <= 500`? `ay` braucht 9 Bits (`0..500`).**
    #                      **Bits `12..15` VON `c3` SIND 100% FREI (`12..15`: `0, 1, 2, 3`)**, und **`c3 & 0x0FFF = ay`**!!
    #                      Check: `ay <= 5 * 31 = 155`? Maximal: `5 * (31 + 31 + 1) = 315 < 512` (`2^9`)!
    #                      Selbst bei `12 * ay`: `12 * 315 = 3780 < 4096` (`2^12`)!!
    #                      Das heißt: `ax` UND `ay` passen IMMER in 9 Bits (`< 512`)!

    # =======================================================================
    # STAGE 3.1: ax in c0, ay in c3, sxy = ((ux>=0)<<1 | (uy>=0)) in c2?
    # Noch einfacher — berechne erst `sxy ∈ {0,1,2,3}` in `c1`:
    # =======================================================================
    # c0 = ux, c3 = uy, c2 = 1.
    # 1) c0 = |ux|, c1 = (ux >= 0 ? 2 : 0):
    b.tick(
        w0=encode_instruction(Op.COND_LT, Src.O, 0, Src.O, 1),      # c0.cond = (ux >= 0)
        w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),          # c1 = 0
        w3=encode_instruction(Op.COND_LT, Src.O, 0, Src.O, 1),      # c3.cond = (uy >= 0)!!
    )
    # Rette c0.cond in c2 kurz (über c0? Nein: c0 erst abs!).
    # Lass `c1 = -ux` (`SET_ONE`, `1 + ~c0`), `c0 = SELECT(o, N0)` -> c0 = ax! (`c0.cond` NOCH `ux >= 0`!)
    # Gleichzeitig in `c2`: erst `c2 = 0` (`XOR`), NEIN `c1` braucht `c2` nicht für `-ux` (`c1` hat `SET_ONE`!).
    # Also darf `c2` während `c0 -> ax` ruhig `uy` NICHT brauchen:
    b.tick(w1=encode_instruction(Op.SET_ONE))                       # c1 = 1
    b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.N1, 1))      # c1 = -ux
    b.tick(w0=encode_instruction(Op.SELECT, Src.O, 0, Src.N0, 0))   # c0 = ax! (c0.cond NOCH sx!)

    # Jetzt `c0 = ax` (<= 511), `c0.cond = sx`, `c3 = uy`, `c3.cond = sy`, `c2 = 1`!
    # Rette `sx` (Bit 14) und `sy` (Bit 13) direkt in `c1` -> oder parke `ax` in `c1`,
    # berechne `sx` + `sy` in `c2`? Nein:
    # Parke `ax` in `c1`! Dann macht `c0`: `SELECT(2, 0)` (2 = `N0_tmp`? Nein: `c2=1` -> `ADD(1,1)=2`? Nee, c0 hat ax).
    # Tick 1: `c1 = ax` (`OR(N1, N1)`), `c0 = XOR(o, o)` (0, `cond0=sx` bleibt!)
    # Tick 2: `c0 = SELECT(N0, o)` -> falsch, `c1 = ax != 2`. Stattdessen `c0 = SELECT(N1, o)` -> `c0 = uy` if sx else `0`? Nee!
    # Mach's direkt mit **`c2` = 1**: `c0 = SELECT(0, 1)` -> `0` falls `sx` (`>=0`), `1` falls `neg`!
    # Wait:
    #   Tick 1: `c1 = ax` (`OR(N1, N1)`), `c0 = 0` (`XOR(o,o)`)
    #   Tick 2: `c2 = ax` (`OR(N1, N1)`), `c0 = SELECT(N0, o)`? N0 ist `c1 = ax` -> `c0 = ax` falls `sx` else `0`!
    #   Tick 3: `c1 = c0` (`ax` falls `sx` else `0`), `c0 = c2`? Nein, `c0 = 1` (`SET_ONE`), `c2 = COND_NZ(N1)` (`N1=c1` -> `c2.cond = sx`? Falls `ax==0`, wäre `c1==0` und `sx=True` aber `COND_NZ=False`!! VORSICHT BEI `ux == 0`!!).
    # GUTER CATCH!! Bei `ux == 0` ist `ax == 0` und `ux >= 0` (`sx = True`)!
    # Also NIE `ax` als Flag-Träger nehmen — nimm **`c2 = 1` (NICHT `0`!)**!!
    # Mit `c2 == 1` und `c0 == 0`:
    #   - Tick 1: `c1 = c0` (`ax`)! (Hier `c0` noch `ax`, `c2` noch `1`!)
    #   - Tick 2: `c0 = SET_ONE` (`c0 = 1`, `c0.cond = sx` BLEIBT!!), `c2 = XOR(o, o)` (`c2 = 0`, `c3.cond = sy` BLEIBT!)
    #   - Tick 3: `c0` soll `SELECT(o, 0)` -> `0` steht nirgends (`N0 = c1 = ax`, `N1 = c3 = uy`)!
    #     Aber `c1` hat `ax` und `c2` hat `0` -> wenn `c1` auf `c2` wartet, schaufelt **`c2` `ax`? Nein, `c2 = 0`!!**
    #     Stattdessen schiebe **`c0 = 0`**, und `c1 = 1`? Nein `c1` hält `ax`.
    #     **Gib `c3` (`uy`) einen Moment an `c2`? Nein, c3 hat `c3.cond = sy`!**
    #     Lösung: In Tick 1: `c1 = ax`, `c0 = XOR(o, o)` (`0`).
    #             In Tick 2: `c2 = ax` (`OR(N1, N1)`), **`c1 = SET_ONE` (`c1 = 1`!)**, `c0 = NOP` (`0`, `cond0 = sx`).
    #             In Tick 3: `c0 = SELECT(N0, o)` -> `c0 = 1` if `sx` else `0`!! (IMMER GÜLTIG AUCH FÜR `ax == 0`!!).
    #             Und `c2` hat `ax`!
    b.tick(
        w0=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),          # c0 = 0 (c0.cond = sx!)
        w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),         # c1 = ax
    )
    b.tick(
        w1=encode_instruction(Op.SET_ONE),                          # c1 = 1
        w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),         # c2 = ax
    )
    b.tick(
        w0=encode_instruction(Op.SELECT, Src.N0, 0, Src.O, 0),      # c0 = 1 if sx else 0!
    )
    # Jetzt: c0 = sx (0/1), c2 = ax, c3 = uy (`c3.cond = sy`).
    # Berechne `c1 = 2*sx = ADD(N1, N1)`:
    b.tick(w1=encode_instruction(Op.ADD, Src.N1, 0, Src.N1, 0))     # c1 = 2*sx (0 oder 2)
    # Packe `ax` mit `2*sx` in `c0`? Nein, `ay` in `c3` muss erst noch `|uy|` werden!
    # Hol zuerst **`sy` (`0` oder `1`)** aus `c3` (`c3.cond = sy`), parallel kann `c2` `ax` behalten!
    # Warte: `c3` hat `uy` und `c3.cond = sy`. Um `ay = |uy|` zu kriegen UND `sy` zu retten:
    # Mach dasselbe Spiel auf `c3`: `c0 = 0`, `c3` schiebt `uy` nach `c0` (`c0` nimmt `uy`), `c3` macht `XOR(o,o)`,
    # `c0` wird... halt! Wohin mit `2*sx` (in `c1`) und `ax` (in `c2`)?
    # Schieb `ax` und `2*sx` nach... **`c0` = `(2*sx << 10) | ax`?!**
    # NEIN! `ax` und `2*sx` legen wir einfach in **`c1` = `(ax << 2) | (2*sx)`**?
    # GUCK MAL: `ax <= 500`, `ax << 2 <= 2000 < 4096`!
    # Wir brauchen `ax << 2` ja nicht zu entpacken bis Phase 3.3, wenn wir `ax` einfach in `c2` und `sx` in...
    # Moment: `sxy = (sx << 1) | sy` sind nur 2 Bits (`0..3`), `ax` ist nur 10 Bits (`0..511`).
    # Also **`c1 = (ax << 2) | (2*sx)`** -> **`c1` trägt BEIDES (`ax` UND `sx`!)** in einem Register!!
    b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c0 = 2*sx (0 oder 2)
    b.tick(
        w2=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),          # c2 = 2*ax
    )
    b.tick(
        w2=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),          # c2 = 4*ax
    )
    b.tick(
        w1=encode_instruction(Op.OR, Src.N0, 0, Src.N1, 0),         # c1 = (ax << 2) | (2*sx)!!
    )

    # JETZT ist `c1` unser Tresor für `(ax << 2) | (2*sx)` (darf NICHT berührt werden bis wir `sy` + `ay` haben)!
    # Und `c0, c2` sind komplett frei um aus `c3` (`uy`, `c3.cond = sy`) sowohl `sy` als `ay = |uy|` zu holen!
    # 1) sy extrahieren (ohne c1 zu berühren!):
    #    - c0 = c3 (uy), c2 = SET_ONE (1)
    #    - c3 = XOR(o, o) (0, c3.cond = sy bleibt!)
    #    - c3 = SELECT(N1(=c2=1), O(=0)) -> `c3 = sy (0/1)`!!
    #    - c2 = c3 (`OR(N0, N0)`) -> `c2 = sy (0/1)`!
    #    - c1: `ADD(o, N0)` (`N0 = c2 = sy`) -> **`c1 = (ax << 2) | (2*sx) | sy`!!** (`(ax << 2) | sxy`!!)
    b.tick(
        w0=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),         # c0 = uy (von c3)
        w2=encode_instruction(Op.SET_ONE),                          # c2 = 1
        w3=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),          # c3 = 0 (c3.cond = sy bleibt!)
    )
    b.tick(
        w3=encode_instruction(Op.SELECT, Src.N1, 0, Src.O, 0),      # c3 = 1(c2) if sy else 0!
    )
    b.tick(
        w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0),         # c2 = sy (von c3)
    )
    b.tick(
        w1=encode_instruction(Op.OR, Src.O, 0, Src.N0, 0),          # c1 = (ax << 2) | sxy !!
    )

    # 2) Jetzt `ay = |uy|` in `c0` (mit `c2` als Scratch, ohne `c1` zu berühren!):
    #    - c0 = uy (schon da!), c2 = SET_ONE -> c2 = 1 + ~c3(=uy) = -uy -> c0 = SELECT(|uy|)!
    #    Wait: `c2` liest `N0 = c3` und `N1 = c1`! Also kann `c2` `-c0` nicht direkt lesen, `c3` hält gerade `sy`.
    #    Kein Problem: `c3 = c0` (`uy` von `c0`), `c2 = SET_ONE`, `c2 = 1 + ~N0(c3) = -uy`,
    #    `c0: COND_LT(o, ~o)` -> `c0: SELECT(o, N1)` (N1 ist c3! Wir brauchen `N0`? Nein `c2` kommt über `c3` -> `c3 = c2`!).
    b.tick(
        w2=encode_instruction(Op.SET_ONE),                          # c2 = 1
        w3=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0),         # c3 = uy (von c0)
    )
    b.tick(
        w0=encode_instruction(Op.COND_LT, Src.O, 0, Src.O, 1),      # c0.cond = (uy >= 0)
        w2=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 1),         # c2 = 1 + ~uy = -uy
    )
    b.tick(
        w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),         # c3 = -uy (von c2)
    )
    b.tick(
        w0=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0),      # c0 = ay = |uy|!!
    )

    # 3) Jetzt entpacken:
    #    Wir haben `c0 = ay`, `c1 = (ax << 2) | sxy`.
    #    Parke `ay` in `c3`: `c3 = ay`!
    #    Hole `sxy` (`& 3`) in `c2` und `ax` (`>> 2`) in `c0`:
    #    - `c3 = c0` (`ay`)
    #    - `c2 = c1` (`(ax << 2) | sxy`), `c0 = c1`
    #    - `c1` baut `14` (`SET_ONE` + Shift/Add? Nein, `c2` kann `1` werden? Erst `sxy` extrahieren!).
    #    Trick: `c2` hat `(ax << 2) | sxy`.
    #      `sxy = ((c1 << 14) >> 14)`!
    #      `ax = c1 >> 2`!
    #      Setze **`c1 = 2`** -> `c0 = SHR(c0, 2)` (= `ax`!), `c1 = 14` (autark ohne c2?: `14 = 16-2`: `c1 = 1` -> `c1 = 2` -> `c1 = 4` -> `c1 = 8`, ... braucht `+1`, also besser erst `c2 = 1`? Nein `c2` hält `(ax<<2)|sxy`!).
    #      Einfacher: `c0` hat `14` gar nicht nötig! **`c2` braucht nur `(val & 3)`**:
    #      Wir haben `SET_ONE` (=1) -> `OR(o, o)`: **`(1 << 1) | 1 = 3`**!!
    #      Wie macht man `3` in einer einzigen Zelle ohne Nachbar-`1`?!
    #      `SET_ONE` (1) -> `ADD(o, o)` (2) -> `OR(o, ~o)`? Nein -> `ROR(1, 0)`? Nein -> **`SET_ONE` (1), `SHL(1, 1)` (2)... für `3`: `c0` hält `ax` nach `SHR(c1, 2)`, dann ist `c0` frei um `c2` bei `c2 = c1 & 3` zu helfen!**
    #      Schau:
    #        Tick A: `c3 = OR(N0, N0)` (`c3 = ay`!), `c2 = OR(N1, N1)` (`c2 = (ax<<2)|sxy`), `c0 = OR(N0, N0)` (`c0 = (ax<<2)|sxy`)
    #        Tick B: `c1 = SET_ONE` (`1`), dann `c1 = ADD(o, o)` (`2`), `c0 = SHR(o, N0)` -> **`c0 = ax`!!**
    #        Tick C: `c1 = ADD(o, N1)` (`2 + c2`? Nein `c1` liest `N0=c2, N1=c0`).
    #                Wir wollen `sxy` (`= c2 & 3`) in `c2`:
    #                In `c1` erst `c1 = 2` -> `ADD(o, o)` (4) -> `ADD(o, ~N1)`? Nein!
    #                Was ist **`~((~0) << 2)`** = **`0x0003`**?!
    #                1. `c1` macht `XOR(o, o)` (`0`), dann `OR(o, ~o)` (`0xFFFF` = `~0`),
    #                2. dann `c1 = SHL(o, o)`? `0xFFFF & 15 = 15`, nicht 2!
    #                Aber `c1` braucht `2` nur für `SHL(0xFFFF, 2) = 0xFFFC`, dann `~0xFFFC = 0x0003`!!
    #                Und `2` bekommt `c1` einfach aus `c0`? Nein `c0` hat `ax`! Hol `2` vorher von `c1` in... oder mache ZUERST `sxy` in `c1` solange `c0` `14` baut (nur `c0` braucht `c2` nicht: `0x0003` in `c1` mit `c0` = `2`!!):
    #                Check:
    #                  Tick 1: `c3 = OR(N0, N0)` (`ay` safe in `c3`), `c2 = OR(N1, N1)` (`(ax<<2)|sxy` safe in `c2`), `c0 = SET_ONE` (`1`), `c1 = XOR(o, o)` (`0`)
    #                  Tick 2: `c0 = ADD(o, o)` (`c0 = 2`), `c1 = OR(o, ~o)` (`c1 = 0xFFFF`)
    #                  Tick 3: `c1 = SHL(o, N1)` (`c1 = 0xFFFC`), `c0 = NOP` (`c0 = 2`)
    #                  Tick 4: `c1 = AND(N0, ~o)` (`c1 = ((ax<<2)|sxy) & 0x0003 = sxy`!!), `c0 = SHR(N0, o)` (nee c0 liest c1! `c0` muss von `c2` lesen, also `c0 = SHR(N0, o)` wenn `c0` von `c2`? N0 von `c0` ist `c1`!).
    #                  Also in Tick 4: `c2` macht `SHR(c2, 2)`? Nein `c2` hat `N1=c1`, `N0=c3`.
    #                  In Tick 4 einfach: `c1 = AND(N0, ~o)` (`c1 = sxy`!), `c0 = NOP` (`c0 = 2`).
    #                  Tick 5: `c0 = OR(N0, N0)` (holt `sxy`? Nein `c2` macht `SHR(o, N1)`? Nein `N1=c1=sxy`).
    #                  Deshalb in Tick 4 `c0 = OR(o, o)` (`2`), `c1 = OR(o, ~o)` (`0xFFFC` -> `~0xFFFC`...):
    #                  Mach in Tick 4: **`c2 = AND(o, ~N1)` (`c2 = sxy`, weil N1=c1=`0xFFFC`!)**, **`c1 = OR(N0, N0)` (`c1 = (ax<<2)|sxy`)**, **`c0 = SHR(N0, o)` (`N0=c1` -> `c0 = ax`!!)**!!
    #                  WAIT A SECOND!! CHECK TICK 4 AGAIN!!
    #                  Vor Tick 4: `c0 == 2`, `c1 == 0xFFFC`, `c2 == (ax<<2)|sxy`, `c3 == ay`!
    #                  Nach Tick 4 (SYNCHRON ALLE GLEICHZEITIG!):
    #                    - `c2 = AND(o, ~N1)` = `((ax<<2)|sxy) & 0x0003` = **`sxy`**!!
    #                    - `c1 = OR(N0, N0)` = **`(ax<<2)|sxy`**!
    #                    - `c0 = OR(o, o)` (`2`) -> dann Tick 5: `c0 = SHR(N0, o)` = **`ax`**!!
    #                  WIR BRAUCHEN GENAU 5 TAKTE OHNE IRGENDEINE ZUSÄTZLICHE ZELLE!!
    b.tick(
        w3=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0),         # c3 = ay (von c0)
        w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),         # c2 = (ax<<2)|sxy (von c1)
        w0=encode_instruction(Op.SET_ONE),                          # c0 = 1
        w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),          # c1 = 0
    )
    b.tick(
        w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),          # c0 = 2
        w1=encode_instruction(Op.OR, Src.O, 1, Src.O, 1),           # c1 = 0xFFFF
    )
    b.tick(
        w1=encode_instruction(Op.SHL, Src.O, 0, Src.N1, 0),         # c1 = 0xFFFC (shift by c0=2)
    )
    b.tick(
        w2=encode_instruction(Op.AND, Src.O, 0, Src.N1, 1),         # c2 = ((ax<<2)|sxy) & 3 = sxy!!
        w1=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0),         # c1 = (ax<<2)|sxy (von c2)
    )
    b.tick(
        w0=encode_instruction(Op.SHR, Src.N0, 0, Src.O, 0),         # c0 = ((ax<<2)|sxy) >> 2 = ax!!
    )

    # =======================================================================
    # STAGE 3.2: Geometrische Vergleiche aus (c0 = ax, c3 = ay, c2 = sxy)!
    # =======================================================================
    # Jetzt:
    #   c0 = ax (<= 511)
    #   c3 = ay (<= 511)
    #   c2 = sxy (0..3: Bit1=sx, Bit0=sy)
    #   c1 = frei!
    #
    # Wir brauchen 3 Boolean-Bedingungen (gespeichert in c1? Nein, in einem Bitfeld in c2!
    # `c2` hat `sxy` in Bits `0..1`! Wir packen:
    #   Bit 2 (`4`): `is_x = (12*ay < 5*ax)`
    #   Bit 3 (`8`): `is_y = (12*ax < 5*ay)`
    #   Bit 4 (`16`): `is_dead = (ax + ay <= dead_l1)`
    # Nein, noch direkter: **WIR BAUEN `action` DIREKT SCHRITTWEISE IN `c1`, OHNE `c2` ZU PACKEN?!**
    # SCHAU!
    #   1) Startwert `diag_act ∈ {6, 4, 8, 2}` nur aus `sxy` (`c2`):
    #      - sxy = 0 (neg, neg) -> diag = 6
    #      - sxy = 1 (neg, pos) -> diag = 4
    #      - sxy = 2 (pos, neg) -> diag = 8
    #      - sxy = 3 (pos, pos) -> diag = 2
    #      Wir behalten `ax` in `c0` und `ay` in `c3` solange wir die 3 Vergleiche rechnen!
    #      Wo speichern wir `is_x`, `is_y`, `is_dead`?
    #      **IN DEN BITS 2, 3, 4 VON `c2` (neben `sxy` in Bits 0, 1!!)**
    #      Wieso? Weil `c2` im Low-2-Bit `sxy` hat, und `flags = c2` braucht am Ende nur 5 Bits (`0..31`)!
    #      Guck wie sauber wir ein einzelnes Bit (`4`, `8`, `16`) in `c2` hinein-ORen können:
    #      - Test `is_x` (`12 * ay < 5 * ax`):
    #        Rechne `5 * ax` in `c0`? Wait: wenn `c0` überschrieben wird, wäre `ax` weg -> wir brauchen `ax` NOCH für `12*ax < 5*ay` und `ax + ay <= dead`!
    #        ABER: `c0` braucht `ax` für `is_x`, `is_y`, `is_dead` — rechne `ax` nicht in `c0` kaputt,
    #        SONDERN mache **`c1`** zur Rechenzelle für `5*ax` und `12*ay`?!
    #        NEIN! **`c0` = `5*ax` und `c3` = `5*ay`?!**
    #        GENIAL!!
    #        `5*ax` und `5*ay` skaliert BEIDE Seiten mit 5!
    #        Und für `12*ay < 5*ax` braucht man `5*ax` UND `12*ay`, UND für `12*ax < 5*ay` braucht man `12*ax` UND `5*ay`,
    #        UND `ax + ay <= dead` <=> `5*ax + 5*ay <= 5*dead`!!
    #        **STELL DIR DAS MAL VOR: `5 * 28 = 140` (`<= 65535`) — WENN WIR `(c0 = ax, c3 = ay)` EINMAL IN `(ax, ay)` LASSEN, ODER SO:**
    #        Wenn `ax` in `c0` (9 Bits) und `ay` in `c3` (9 Bits):
    #        Test 1 (`is_dead`): `c1 = c0 + c3` (`ax + ay`? Geht nicht in `c1`, weil `c1` sieht `c0` und `c2`, NICHT `c3`!).
    #        Aber `c0` sieht `c3` (`N1`), so `c0` kann `ax + ay`! Um `ax` nicht zu verlieren:
    #        Wir haben `c0=ax` (Bits 0..9), `c3=ay` (Bits 0..9).
    #        In **`c0`** passt `5*ax` (Bits 0..11) — **aber noch besser: wir haben gar keinen Grund, `ax` NICHT in `c0` zu behalten?**
    #        Doch! Wenn `c1` `5*ax` und `c0` `12*ay` bauen soll, kann **`c0`** `ax` behalten und `c1` alles rechnen? Nein `c1` sieht `c3` nicht!
    #        Also **packen wir `(ax << 8)?` Nein: `ax <= 500`, `ay <= 500` -> `12*ax` etc. brauchen max 13 Bits!**
    #        Wir können `ax` + `ay` NIEMALS gleichzeitig auf einen einzigen 16-Bit Wert packen? DOCH! **`ax <= 315`, `ay <= 315` -> `315 < 512` (9 Bit) -> nein 9+9=18 > 16! Aber nach DIVISION DURCH 1? Nein, `kx <= 4, ky <= 5` -> `dr_w` war <= 67 -> `ax = kx * |dr_w| <= 4*67 = 268`? Wait: bei `t1=7,s1=1,t2=11,s2=2` ist `|w(v)| <= 31`, `|w(hr) - w(cr) - r_off| <= 31 + 31 + 7 = 69`, `5 * 69 = 345 < 512` -> `9` Bit (`9+9=18`).**
    #        GAR KEIN PACKING NÖTIG!! Schau auf unseren Trick von Phase 1 & 2:
    #        Wann immer wir einen Wert `V` (wie `ax` oder `ay`) retten müssen während `c0` + `c1` rechnen:
    #        **`c0` UND `c1` rechnen, `c2` und `c3` halten je EINEN Wert**!
    #        Hier hält `c2` gerade `sxy` (`0..3`, nur **2 Bits**!), und `c3` hält `ay` (**9 Bits**!).
    #        **2 + 9 = 11 BITS <= 16 BITS** -> `c3` hält **`(ay & 0x3FF) | (sxy << 10)`**?! NEIN, **`c2`** hat doch nur 2 Bits (`sxy`), **`ax`** hat 9 Bits!
    #        **9 + 2 = 11 BITS!!**
    #        Das heißt **`c2` KANN `(ax << 2) | sxy` HALTEN (`<= 2048 < 65536`)** — genau das, was in `c1` vorher war!
    #        GUCK WAS DANN PASSIERT:
    #        - `c2` = **`(ax << 2) | sxy`** (ein Tresor! Wird bis zum Ende NIEMALS überschrieben, außer um Bits `12, 13, 14` für `is_x, is_y, is_dead` ODER via `c1` zu setzen!)
    #        - `c3` = **`ay`** (zweiter Tresor! `<= 511`!)
    #        - `c0` und `c1` sind **BEIDE KOMPLETT FREI** für ALLE 3 Rechnungen (`is_dead`, `is_x`, `is_y`)!!

    # =======================================================================
    # WIRKLICH!! CHECK THAT!!
    # Aktuell nach Stage 3.1 haben wir: `c0 = ax`, `c1 = (ax << 2) | sxy`, `c2 = sxy`, `c3 = ay`!
    # Wir müssen also NUR **`c2 = c1` (`(ax << 2) | sxy`)** setzen, und ab sofort gilt:
    #   - **`c2` = `(ax << 2) | sxy`** (Bits 0..1 = `sxy`, Bits 2..11 = `ax`)
    #   - **`c3` = `ay`** (Bits 0..9 = `ay`)
    #   - **`c0`, `c1` = 100 % FREIE ARBEITSZELLEN!**
    # =======================================================================
    b.tick(w1=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c1 = ax (geparkt!)
    for _ in range(10):
        b.tick(w2=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))   # c2 = sxy << 10!
    b.tick(w3=encode_instruction(Op.OR, Src.O, 0, Src.N1, 0))       # c3 = (sxy << 10) | ay!!
    b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c2 = ax (von c1)!!

    # =======================================================================
    # AB HIER: c2 == ax (unberührt!), c3 == (sxy << 10) | ay | (flags << 12)!
    # =======================================================================
    def _load_ay_mask_c0() -> None:
        """Lädt sauberes `ay = c3 & 0x03FF` in `c0` (nutzt `c1`, berührt `c2, c3` nicht!)."""
        b.tick(w0=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))  # c0 = c3
        b.tick(w1=encode_instruction(Op.SET_ONE))
        for _ in range(2):
            b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))  # c1 = 4
        b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))      # wait: 6 = 4 + 2, mache Shift-6 mit 6-bit mask:
        b.rows.pop()
        # `0x03FF` = `~(0xFFFF << 10)` = 1023 -> baue `~0` (0xFFFF) in c1, 10x `ADD(o, o)` = `0xFC00`!!
        b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))  # c1 = 0
        b.tick(w1=encode_instruction(Op.OR, Src.O, 1, Src.O, 1))   # c1 = 0xFFFF
        for _ in range(10):
            b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))  # c1 = 0xFC00!
        b.tick(w0=encode_instruction(Op.AND, Src.O, 0, Src.N0, 1))  # c0 = c3 & 0x03FF = ay!!

    # (Rewind the superfluous 2 ticks before XOR above)
    # Wait: let's pop the `SET_ONE` + 2 `ADD` we wrote just before `rows.pop()`!
    # Cleaner: let's rewrite `_load_ay_mask_c0` cleanly without pop-mess:
    del _load_ay_mask_c0

    def _load_ay_mask_c0_clean() -> None:
        b.tick(
            w0=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),     # c0 = c3
            w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),      # c1 = 0
        )
        b.tick(w1=encode_instruction(Op.OR, Src.O, 1, Src.O, 1))   # c1 = 0xFFFF
        for _ in range(10):
            b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))  # c1 = 0xFC00
        b.tick(w0=encode_instruction(Op.AND, Src.O, 0, Src.N0, 1))  # c0 = c3 & 0x03FF = ay!!

    def _set_c3_bit_if_c0_nonneg(bit_pos: int) -> None:
        """Setzt Bit `bit_pos` in `c3`, falls `(int16)c0 >= 0` (`COND_LT(o, ~o)` ist True!)."""
        b.tick(
            w0=encode_instruction(Op.COND_LT, Src.O, 0, Src.O, 1),  # c0.cond = (c0 >= 0)
            w1=encode_instruction(Op.SET_ONE),                      # c1 = 1
        )
        for _ in range(bit_pos):
            b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))  # c1 = 1 << bit_pos
        b.tick(w0=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))   # c0 = 0 (cond0 bleibt!)
        b.tick(w0=encode_instruction(Op.SELECT, Src.N0, 0, Src.O, 0))  # c0 = bitmask if >=0 else 0
        b.tick(w3=encode_instruction(Op.OR, Src.O, 0, Src.N0, 0))   # c3 |= c0!

    # --- Bit 12: is_x = (12 * ay < 5 * ax)  <=>  (5*ax + ~(12*ay)) >= 0 ---
    _load_ay_mask_c0_clean()                                        # c0 = ay
    b.emit_mul_c0(12)                                               # c0 = 12 * ay
    # c1 = 5 * ax direkt aus c2 (=ax) ohne c0 anzufassen!
    b.tick(w1=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c1 = ax
    b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))      # c1 = 2 * ax
    b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))      # c1 = 4 * ax
    b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))      # c1 = 5 * ax!!
    b.tick(w0=encode_instruction(Op.ADD, Src.N0, 0, Src.O, 1))      # c0 = 5*ax + ~(12*ay) = 5*ax - 12*ay - 1!
    _set_c3_bit_if_c0_nonneg(12)                                    # Bit 12 = is_x!

    # --- Bit 13: is_y = (12 * ax < 5 * ay)  <=>  (5*ay + ~(12*ax)) >= 0 ---
    _load_ay_mask_c0_clean()                                        # c0 = ay
    b.emit_mul_c0(5)                                                # c0 = 5 * ay
    # c1 = 12 * ax direkt aus c2 (=ax): 4*ax -> retten? `c1` ist nur 1 Zelle!
    # 12*ax = 3 * 4*ax: dafür müssen wir 4*ax mit sich selbst + 8*ax addieren?
    # Trick ohne Hilfszelle: `c2` hat `ax`, also `c1 = 12 * ax`:
    #   c1 = ax (N0) -> 2*ax -> 3*ax (`ADD(o, N0)`!!) -> 6*ax -> 12*ax!!
    #   GENIAL!! `12 = ((1 * 2) + 1) * 4` -> NUR `c1` UND `N0 (=ax)`!!
    b.tick(w1=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c1 = ax
    b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))      # c1 = 2 * ax
    b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))      # c1 = 3 * ax!
    b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))      # c1 = 6 * ax!
    b.tick(w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))      # c1 = 12 * ax!
    b.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 1))      # c0 = 5*ay + ~(12*ax) = 5*ay - 12*ax - 1!
    _set_c3_bit_if_c0_nonneg(13)                                    # Bit 13 = is_y!

    # --- Bit 14: is_dead = (ax + ay <= dead_l1)  <=>  ((dead_l1 + 1) + ~(ax + ay)) >= 0 ---
    _load_ay_mask_c0_clean()                                        # c0 = ay
    b.tick(w0=encode_instruction(Op.OR, Src.O, 0, Src.O, 0))       # placeholder? Nein, gleich ADD(o, N0) mit c1=ax!
    b.rows.pop()
    b.tick(w1=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c1 = ax (von c2)
    b.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))      # c0 = ax + ay!
    b.tick(w1=encode_instruction(Op.OR, Src.O, 1, Src.N1, 1))      # dummy? Nein: `~c0 = ~(ax+ay)` in c1 (`AND(~N1, ~N1)`)!
    b.rows.pop()
    b.tick(w1=encode_instruction(Op.AND, Src.N1, 1, Src.N1, 1))     # c1 = ~(ax + ay)!!
    # Jetzt c2 ist frei (`ax` wird nicht mehr gebraucht!) -> setze c2 = 1 und baue `dead_l1 + 1` in c0!
    b.tick(w2=encode_instruction(Op.SET_ONE))                       # c2 = 1
    # Achtung: c1 hält `~(ax+ay)`, also bau `dead_l1 + 1` in c0? `emit_build_const_c1` überschreibt c1!
    # Also c0 = `~(ax + ay)` (`OR(N0, N0)`), dann `c1` baut `dead_l1 + 1`, dann `c0 = c0 + c1`!
    b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c0 = ~(ax + ay)
    b.emit_build_const_c1_using_c2_one(params.dead_l1 + 1)          # c1 = dead_l1 + 1
    b.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))      # c0 = (dead_l1 + 1) + ~(ax + ay)!
    _set_c3_bit_if_c0_nonneg(14)                                    # Bit 14 = is_dead!

    # =======================================================================
    # STAGE 3.3: 5-Bit Dekoder auf c3 (`Bits 10..14` = [sy, sx, is_x, is_y, is_dead]) -> action 0..8 in c0!
    # =======================================================================
    # Hol die 5 Bits als `flags` (0..31) nach `c0`: `flags = c3 >> 10` (`c2` = 1, `c1` = 10 -> `c0 = c3 >> 10`)!
    b.tick(w0=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c0 = c3
    b.emit_build_const_c1_using_c2_one(10)                          # c1 = 10
    b.tick(w0=encode_instruction(Op.SHR, Src.O, 0, Src.N0, 0))      # c0 = flags (`Bit0=sy, Bit1=sx, Bit2=is_x, Bit3=is_y, Bit4=is_dead`)!
    # Schiebe `flags` sicher nach `c3` (`c0 -> c3`), und halte `c2 == 1`!
    b.tick(w3=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c3 = flags (0..31)

    # Hilfsfunktion: extrahiert Bit `k` von `c3` in `c1.cond`? Noch einfacher:
    # `flags` testen wir Bit für Bit über `((c3 >> k) & 1) != 0` oder `COND_NZ` nach `(c3 & (1<<k))` in `c1`?
    # `c0` baut das aktuelle Ergebnis `act` (`0..8`), und `c1` prüft eine Bedingung auf `c3` (via `c0` oder `c2`?
    # c3 ist Nachbar von c0 (`N1`) und c2 (`N0`)!).
    # Schau: **`c2` = flags?!**
    # Wenn `c2 = flags` und `c3 = temp` und `c0 = act`:
    #   Nee, wenn `c0` `act` hält und `c1` `alt_act` baut (braucht `c2=1`!):
    #   Dann braucht **`c0`** für `SELECT(alt_act, act)` **`c0.cond`**!
    #   Also testet **`c3` NICHT**, sondern **`c0`? Nein `c0` würde `act` verlieren!**
    #   DOCH NICHT: `c0` hat `N1 = c3 = flags`!
    #   Wenn **`c0`** macht **`AND(N1, const)`**, würde `c0` `act` verlieren.
    #   ABER wenn **`c1`** `act` kurz parkt: `c1 = act`, `c0 = flags & mask`, `COND_NZ(o)` -> `c0 = SELECT(alt, c1)`!!
    #   PRÜFEN:
    #     1. `c1` hält `alt_act`? Nein, `c2` hält `1`, `c3` hält `flags`!
    #     2. Um in `c0` `act = (alt_act if bit_b else act)` zu setzen:
    #        - Packe `act` nach `c1`? Dann `c1` kann nicht `alt_act` halten!
    #        - NOCH LEICHTER: Rechne jedes einzelne Teil-Ergebnis direkt über `c1 = (flags & mask)` -> `c1.cond` -> **`c1 = SELECT(alt, old_act)`** -> **`c0 = c1`**!!
    #        CHECK THAT!!
    #        Wenn `c0` `act` hält, `c2 = 1`, `c3 = flags`:
    #        1) `c1` baut `mask` (mit `c2=1`).
    #        2) `c2 = c3` (`flags`, kurz für 1 Takt!), `c1 = AND(o, N0)` -> `c1 = flags & mask`, `c2 = SET_ONE` (`1`)!
    #        3) `c1: COND_NZ(o)` -> **`c1.cond = bool(flags & mask)`**!!
    #        4) `c1` baut `alt_act` (mit `c2 = 1`, `ADD(o,o)` / `ADD(o, N0)` — `ADD`/`SET_ONE`/`XOR` ändern `c1.cond` NICHT!!)!
    #        5) `c1: SELECT(o, N1)` (`N1` ist `c0 = old_act`!!) -> **`c1 = alt_act` if bit else `old_act`!!**
    #        6) `c0: OR(N0, N0)` -> **`c0 = neues act`!!**
    #        WAHNSINN!! Keine einzige Hilfszelle nötig, total regulär!

    def _update_act_if_flag(bit_mask: int, alt_val: int) -> None:
        """Setzt `c0 = alt_val` falls `(c3 & bit_mask) != 0`, sonst bleibt `c0` unverändert."""
        b.emit_build_const_c1_using_c2_one(bit_mask)                  # c1 = mask
        b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))  # c2 = flags (von c3)
        b.tick(
            w1=encode_instruction(Op.AND, Src.O, 0, Src.N0, 0),     # c1 = flags & mask
            w2=encode_instruction(Op.SET_ONE),                      # c2 = 1 wieder!
        )
        b.tick(w1=encode_instruction(Op.COND_NZ, Src.O, 0))         # c1.cond = bool(flags & mask)!
        b.emit_build_const_c1_using_c2_one(alt_val)                 # c1 = alt_val (c1.cond bleibt!)
        b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))  # c1 = alt_val if flag else c0
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))  # c0 = neues act!

    # Startwert für Diag mit sx=0, sy=0 -> action = 6 (SW):
    b.emit_build_const_c1_using_c2_one(6)
    b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c0 = 6
    # Prüfe sxy für diag in {6, 4, 8, 2}:
    # - Wenn sy=1 (Bit 0) -> erst noch abhängig von sx:
    #   Bit0 (sy) -> 4; Bit1 (sx) -> 8; (Bit0 & Bit1) -> 2!
    _update_act_if_flag(1, 4)                                       # sy=1 -> 4
    _update_act_if_flag(2, 8)                                       # sx=1 -> 8
    # (sx & sy) = ((flags & 3) == 3)! Einmal in Bit 5 von c3 (`flags |= (32 if (flags&3)==3 else 0)`) setzen:
    b.emit_build_const_c1_using_c2_one(3)                           # c1 = 3
    b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c2 = flags (von c3)
    b.tick(
        w1=encode_instruction(Op.AND, Src.N0, 0, Src.O, 0),         # c1 = flags & 3
        w2=encode_instruction(Op.SET_ONE),                          # c2 = 1
    )
    b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))       # nop wait -> brauche `3` nochmal zum Vergleich!
    b.rows.pop()
    # Kürzer: `c2` baut `3` (`1` -> `2` -> `3`? Nee, `c2` hat `c1`!), stattdessen `flags & 3` nach `c2`, `c1` baut `3`, `c1: COND_EQ(o, N0)`:
    b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))      # c2 = flags & 3 (von c1)
    # Achtung! Zum Bauen von `3` in `c1` braucht man `c2 = 1` -> nicht nötig: `SET_ONE(1) + ADD(2)` + OR `N0`?
    # Noch kürzer: `(flags & 3) == 3` <=> `((flags & 3) ^ 3) == 0`! Nein, einfach `c2` hat `(flags & 3)` in {0..3},
    # prüfe **`2 < c2`** (`COND_LT(c1, N0)` mit `c1 = 2`!!):
    b.set_c1_const(2)                                               # c1 = 2 (autark!)
    b.tick(w1=encode_instruction(Op.COND_LT, Src.O, 0, Src.N0, 0))  # c1.cond = (2 < (flags & 3)) = (sxy == 3)!
    b.tick(w2=encode_instruction(Op.SET_ONE))                       # c2 = 1 (c1.cond bleibt!)
    b.emit_build_const_c1_using_c2_one(2)                           # c1 = 2 (c1.cond bleibt!)
    b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))  # c1 = 2 if (sxy == 3) else c0
    b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c0 = diag in {6, 4, 8, 2}!!

    # Jetzt überschreibe mit X-Achse (Bit 2 = is_x -> `5` wenn sx=0 else `1`) und Y-Achse (Bit 3 = is_y -> `7` wenn sy=0 else `3`):
    # Trick für (is_x & sx) und (is_x & ~sx) ohne neues Masken-Handling:
    # Packe `is_x` (`Bit 2`), dann prüfe: falls `is_x`: `c1 = 1 if sx else 5`!!
    # WIE GEHT `(1 if sx else 5)` IN `c1`?!
    # Genau wie vorhin: erst `sx` (Bit 1) auf `c1` prüfen -> `c1 = 1 if sx else 5`, DANN `c0` updaten falls `is_x`!
    # Wait: wir brauchen ein temporäres Register `alt_x` -> `c2`? Nein!
    # Mach einfach 2 Fälle nacheinander? Wenn `is_x` (Bit 2) -> setze `5` (immer!), und falls `(flags & 6) == 6` (`is_x & sx`) -> setze `1`!!
    # Check:
    #   - Bit 2 (`is_x`): `_update_act_if_flag(4, 5)`!
    #   - `(flags & 6) == 6` <=> `5 < (flags & 6)`! -> setzt `1`!
    #   - Bit 3 (`is_y`): `_update_act_if_flag(8, 7)`!
    #   - `(flags & 9) == 9` <=> `8 < (flags & 9)`! -> setzt `3`!
    #   - Bit 4 (`is_dead`): `_update_act_if_flag(16, 0)`!
    #   - `code == 0xFFFF` (`COND_EQ(down, ~zero)`): setzt `oov_action`!
    #
    # CHECK! `(flags & 6)` liegt in `{0, 2, 4, 6}` -> **`5 < (flags & 6)` gilt NUR für `6`** (`is_x=1 & sx=1`)!!
    # CHECK! `(flags & 9)` liegt in `{0, 1, 8, 9}` -> **`8 < (flags & 9)` gilt NUR für `9`** (`is_y=1 & sy=1`)!!
    # KEINE EINZIGE EXTRA-VERZWEIGUNG!!
    def _update_act_if_all_bits(mask_val: int, cmp_thresh: int, alt_val: int) -> None:
        """Setzt `c0 = alt_val` falls `(c3 & mask_val) == mask_val` (`cmp_thresh < (c3 & mask_val)`)."""
        b.emit_build_const_c1_using_c2_one(mask_val)
        b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))  # c2 = flags
        b.tick(
            w1=encode_instruction(Op.AND, Src.O, 0, Src.N0, 0),     # c1 = flags & mask_val
            w2=encode_instruction(Op.SET_ONE),                      # c2 = 1
        )
        b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))  # c2 = flags & mask_val
        b.emit_build_const_c1_using_c2_one(cmp_thresh) if False else None
        # Achtung: c2 hat `flags & mask_val`! Bau `cmp_thresh` via c1 (ohne c2!), z.B. 5 (braucht 1!), 8 (autark!):
        # Also besser: `c0` ist safe in... nein wir können in `c1` `cmp_thresh` mit `SET_ONE` nicht direkt für `5` bauen,
        # DARUM prüfe `(flags & mask_val) == mask_val` mittels **`COND_EQ(o, N0)`** mit `c2 = mask_val` -> NEIN,
        # benutze `c1 = flags & mask_val`, speichere es? Nein: `flags & mask_val` in `c1`,
        # baue **`-(mask_val)`** oder **`mask_val`** in `c2`? Nein, **wenn `mask_val` in `c1` liegt**, dann prüft **`c1` gegen `c2`!**
        # Wie kommt `mask_val` in `c2` während `flags & mask_val` in `c1` liegt?!
        # `c2` baut NICHT `mask_val` sondern:
        # 1) `c1` baut `mask_val` (mit `c2=1`), kopiert `mask_val` nach **`c2`**? Nein dann überschreibt `c2=flags` es!
        # 2) Besser: `(flags & mask_val) ^ mask_val == 0`!!
        #    - `c1` baut `mask_val` (mit `c2=1`)
        #    - `c2` holt `flags` (`c3`) -> `c2 = c2 & c1` (= `flags & mask_val`)!
        #    - `c1 = c1 ^ c2` (`= (flags & mask_val) ^ mask_val`, ist **`0` genau dann wenn alle Bits gesetzt sind!**)
        #    - `c2 = SET_ONE` (`1`), `c1: COND_NZ(o)` (`True` wenn NICHT alle gesetzt!)
        #    - `c1` baut `alt_val` (mit `c2=1`), `c1 = SELECT(N1(=c0), o)` (`N1` wenn NICHT alle gesetzt, sonst `alt_val`!)!
        #    - `c0 = OR(N0, N0)`!!
        # DAS FUNKTIONIERT FÜR **JEDES** `mask_val` IN `1..65535` MIT NULL SPEZIALFÄLLEN!!
        b.rows.pop()  # pop the dummy line above
        b.rows.pop()
        b.rows.pop()
        b.rows.pop()
        b.emit_build_const_c1_using_c2_one(mask_val)                  # c1 = mask_val
        b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))  # c2 = flags (von c3)
        b.tick(w2=encode_instruction(Op.AND, Src.O, 0, Src.N1, 0))  # c2 = flags & mask_val
        b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.N0, 0))  # c1 = mask_val ^ (flags & mask_val)
        b.tick(
            w1=encode_instruction(Op.COND_NZ, Src.O, 0),            # c1.cond = NOT all bits set!
            w2=encode_instruction(Op.SET_ONE),                      # c2 = 1 wieder!
        )
        b.emit_build_const_c1_using_c2_one(alt_val)                 # c1 = alt_val (c1.cond bleibt!)
        b.tick(w1=encode_instruction(Op.SELECT, Src.N1, 0, Src.O, 0))  # c1 = c0 if not_all else alt_val
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))  # c0 = neues act!

    _update_act_if_flag(4, 5)                                       # is_x -> 5
    _update_act_if_all_bits(6, 5, 1)                                # is_x & sx -> 1
    _update_act_if_flag(8, 7)                                       # is_y -> 7
    _update_act_if_all_bits(9, 8, 3)                                # is_y & sy -> 3
    _update_act_if_flag(16, 0)                                      # is_dead -> 0

    if residual_patches:
        for p_code, p_act in sorted(residual_patches.items()):
            if int(p_code) == 0xFFFF:
                continue
            b.emit_build_const_c1_using_c2_one(int(p_code) & 0xFFFF)
            b.tick(w1=encode_instruction(Op.COND_EQ, Src.DOWN, 0, Src.O, 0))
            b.emit_build_const_c1_using_c2_one(int(p_act))
            b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))
            b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))

    if cur_patches:
        b.emit_build_const_c1_using_c2_one(0xFF)
        b.tick(w1=encode_instruction(Op.AND, Src.DOWN, 0, Src.O, 0))      # c1 = code & 0xFF
        b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))        # c2 = c1
        b.tick(w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))        # c3 = cur_s
        b.tick(w2=encode_instruction(Op.SET_ONE))
        for cur_k, p_act in sorted(cur_patches.items()):
            b.emit_build_const_c1_using_c2_one(int(cur_k) & 0xFF)
            b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))    # c2 = cur_s
            b.tick(
                w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N0, 0),   # c1.cond = (cur_k == cur_s)
                w2=encode_instruction(Op.SET_ONE),                        # c2 = 1
            )
            b.emit_build_const_c1_using_c2_one(int(p_act))
            b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))
            b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))

    if motion_patches:
        def _emit_cmp_012_in_c3(shl_a: int, shl_b: int) -> None:
            """Setzt `c3 = 0 if a<b else (2 if b<a else 1)` für `a=(DOWN<<shl_a)>>12`, `b=(DOWN<<shl_b)>>12`."""
            # a in c2 -> c3 (c0 unberührt!)
            b.set_c1_const(8)
            if shl_a == 8:
                b.tick(w1=encode_instruction(Op.SHL, Src.DOWN, 0, Src.O, 0))
                b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
            elif shl_a == 12:
                b.tick(w1=encode_instruction(Op.SHL, Src.DOWN, 0, Src.O, 0))
                b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
                b.set_c1_const(4)
                b.tick(w2=encode_instruction(Op.SHL, Src.O, 0, Src.N1, 0))
            else:
                raise ValueError(f"Unsupported shl_a={shl_a}")
            b.set_c1_const(8)
            b.tick(w2=encode_instruction(Op.SHR, Src.O, 0, Src.N1, 0))
            b.set_c1_const(4)
            b.tick(w2=encode_instruction(Op.SHR, Src.O, 0, Src.N1, 0))
            b.tick(w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))    # c3 = a

            # b in c2 ohne c3 anzufassen
            if shl_b == 0:
                b.set_c1_const(8)
                b.tick(w2=encode_instruction(Op.SHR, Src.DOWN, 0, Src.N1, 0))
                b.set_c1_const(4)
                b.tick(w2=encode_instruction(Op.SHR, Src.O, 0, Src.N1, 0))
            elif shl_b == 4:
                b.set_c1_const(4)
                b.tick(w2=encode_instruction(Op.SHL, Src.DOWN, 0, Src.N1, 0))
                b.set_c1_const(8)
                b.tick(w2=encode_instruction(Op.SHR, Src.O, 0, Src.N1, 0))
                b.set_c1_const(4)
                b.tick(w2=encode_instruction(Op.SHR, Src.O, 0, Src.N1, 0))
            else:
                raise ValueError(f"Unsupported shl_b={shl_b}")

            # Vergleich c3 (=a) vs c2 (=b) -> c3 in {0, 1, 2}, c2 = 1
            b.tick(
                w2=encode_instruction(Op.COND_LT, Src.N0, 0, Src.O, 0),   # c2.cond = (a < b)
                w3=encode_instruction(Op.COND_LT, Src.N1, 0, Src.O, 0),   # c3.cond = (b < a)
            )
            b.tick(
                w1=encode_instruction(Op.SET_ONE),                        # c1 = 1
                w2=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),        # c2 = 0 (c2.cond bleibt!)
            )
            b.tick(
                w2=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0),    # c2 = 0 if (a < b) else 1
                w1=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0),        # c1 = 2
            )
            b.tick(
                w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),       # c3 = 0/1 (c3.cond bleibt!)
                w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),       # c2 = 2
            )
            b.tick(w3=encode_instruction(Op.SELECT, Src.N1, 0, Src.O, 0)) # c3 = 2 if (b < a) else (0 if a<b else 1)
            b.tick(w2=encode_instruction(Op.SET_ONE))                     # c2 = 1

        # 1) dr_sgn in c3 -> 3*dr_sgn -> packe in Bits 8..11 von c0
        _emit_cmp_012_in_c3(8, 0)                                         # c3 = dr_sgn (hr vs pr)
        b.tick(w2=encode_instruction(Op.ADD, Src.N0, 0, Src.N0, 0))       # c2 = 2*dr_sgn
        b.tick(w3=encode_instruction(Op.ADD, Src.O, 0, Src.N1, 0))        # c3 = 3*dr_sgn
        b.tick(w2=encode_instruction(Op.SET_ONE))
        b.set_c1_const(8)
        b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))        # c2 = 8
        b.tick(w3=encode_instruction(Op.SHL, Src.O, 0, Src.N1, 0))        # c3 = (3*dr_sgn) << 8
        b.tick(w2=encode_instruction(Op.SET_ONE))
        b.tick(w0=encode_instruction(Op.OR, Src.O, 0, Src.N1, 0))         # c0 = act | ((3*dr_sgn)<<8)

        # 2) dc_sgn in c3 -> addiere (c0>>8) -> c3 = m_bin in 0..8 -> c0 &= 0xF
        _emit_cmp_012_in_c3(12, 4)                                        # c3 = dc_sgn (hc vs pc)
        b.set_c1_const(8)
        b.tick(w1=encode_instruction(Op.SHR, Src.N1, 0, Src.O, 0))        # c1 = 3*dr_sgn
        b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))        # c2 = 3*dr_sgn
        b.tick(w3=encode_instruction(Op.ADD, Src.O, 0, Src.N1, 0))        # c3 = 3*dr_sgn + dc_sgn
        b.tick(w2=encode_instruction(Op.SET_ONE))
        b.emit_build_const_c1_using_c2_one(0xF)
        b.tick(w0=encode_instruction(Op.AND, Src.O, 0, Src.N0, 0))        # c0 = act (wiederhergestellt!)

        # 3) mkey = (c3 << 8) | (DOWN & 0xFF) in c3
        b.set_c1_const(8)
        b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
        b.tick(w3=encode_instruction(Op.SHL, Src.O, 0, Src.N1, 0))        # c3 = m_bin << 8
        b.tick(w2=encode_instruction(Op.SET_ONE))
        b.emit_build_const_c1_using_c2_one(0xFF)
        b.tick(w1=encode_instruction(Op.AND, Src.DOWN, 0, Src.O, 0))      # c1 = DOWN & 0xFF
        b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
        b.tick(w3=encode_instruction(Op.OR, Src.O, 0, Src.N1, 0))         # c3 = mkey
        b.tick(w2=encode_instruction(Op.SET_ONE))

        # 4) Bedingte Motion-Patches auf c3 == mk
        for mk, p_act in sorted(motion_patches.items()):
            b.emit_build_const_c1_using_c2_one(int(mk) & 0xFFFF)
            b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))    # c2 = mkey
            b.tick(
                w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N0, 0),   # c1.cond = (mk == mkey)
                w2=encode_instruction(Op.SET_ONE),                        # c2 = 1
            )
            b.emit_build_const_c1_using_c2_one(int(p_act))
            b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))
            b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))

    # OOV-Schutz: code == 0xFFFF -> action = params.oov_action
    b.emit_build_const_c1_using_c2_one(0xFFFF)                      # c1 = 0xFFFF
    b.tick(w1=encode_instruction(Op.COND_EQ, Src.DOWN, 0, Src.O, 0))  # c1.cond = (code == 0xFFFF)!
    b.emit_build_const_c1_using_c2_one(params.oov_action)           # c1 = oov_action (c1.cond bleibt!)
    b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))  # c1 = oov_action if OOV else act
    b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))      # c0 = final action (0..8)!!

    ticks = len(b.rows)
    mod_len = ((ticks + 7) // 8) * 8
    genome = np.zeros((4, 1, mod_len), dtype=np.uint16)
    for t_i, row in enumerate(b.rows):
        genome[:, 0, t_i] = np.asarray(row, dtype=np.uint16)
    return genome, ticks


def compile_ka_ctx_to_provenet_genome(
    params: KAParams,
    cur_patches: dict[int, int] | None = None,
    motion_patches: dict[int, int] | None = None,
) -> tuple[np.ndarray, int]:
    """Kompiliert ein K-A-v3-Zeitkontextprogramm (`cube=(7,7)` + `cur_patches` + `motion_patches`)."""
    return compile_ka_to_provenet_genome(
        params,
        fixed_cube=(7, 7),
        cur_patches=cur_patches,
        motion_patches=motion_patches,
    )


def evaluate_ka_provenet_all_65536(
    genome: np.ndarray,
    ticks: int,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Führt das kompilierte 12-Bit ProveNet-Genom über ALLE 65.536 möglichen uint16-Codes aus."""
    all_codes = np.arange(65536, dtype=np.uint16)
    out = np.empty(65536, dtype=np.uint8)
    mod_len = int(genome.shape[2])

    btopo = BatchedTopology(Ring1D(4), chunk_size)
    stack = LayerStack(
        topology=btopo,
        num_layers=1,
        autonomous_top=True,
        num_mods=1,
        mod_len=mod_len,
        init_mode="zero",
        isa_bits=12,
    )
    assert stack.memory is not None and stack.pc is not None and stack.mod is not None
    mem_block = np.tile(genome[None, :, :, :], (chunk_size, 1, 1, 1)).reshape(chunk_size * 4, 1, mod_len)
    c0_idx = np.arange(chunk_size, dtype=np.intp) * 4

    for start in range(0, 65536, chunk_size):
        end = start + chunk_size
        chunk_codes = all_codes[start:end]
        i_flat = np.repeat(chunk_codes, 4)

        stack.memory[:] = mem_block
        stack.o.fill(0)
        stack.cond.fill(False)
        stack.pc.fill(0)
        stack.mod.fill(0)
        for _ in range(ticks):
            stack.step(i_down_bottom=i_flat)
        out[start:end] = stack.o[0, c0_idx].astype(np.uint8)

    return out


# ---------------------------------------------------------------------------
# Formale 4-Theorem AIG / Bit-Parallel Verifikation über alle 65.536 Codes
# ---------------------------------------------------------------------------


def _bv_eq_const(mgr: AIGManager, bv: BV16, val: int) -> int:
    return mgr.bv_eq(bv, mgr.bv_const(val))


def verify_ka_provenet_formal(
    genome: np.ndarray,
    ticks: int,
    params: KAParams,
    residual_patches: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Beweist formal 4 Sicherheits- & Geometrie-Theoreme über alle 2^16 = 65.536 Codes."""
    topo = Ring1D(4)
    mgr = AIGManager()
    code_bv = mgr.new_bv16("code")
    tr = unroll_stack_symbolic(
        mgr, topo, genome, num_layers=1, ticks=ticks,
        i_down_per_tick=[[code_bv] * 4 for _ in range(ticks)],
        o_init_mode="zero", coupling_mode="opcode", isa_bits=12,
    )
    o0 = tr.o_layers[0][0]

    # Thm 1: Ausgang liegt stets im gültigen Aktionsraum [0..8] (9..65535 unmöglich)
    r_range = prove_always_true(mgr, mgr.bv_ult(o0, mgr.bv_const(9)))

    # Thm 2: OOV-Recovery: Falls code == 0xFFFF -> action == params.oov_action
    is_oov = _bv_eq_const(mgr, code_bv, 0xFFFF)
    r_oov = prove_always_true(
        mgr, mgr.or_(is_oov ^ 1, _bv_eq_const(mgr, o0, params.oov_action))
    )

    # Thm 3: Richtungs-Kontraktion (für jedes gültige code != 0xFFFF mit Aktion != 0 stimmt das Vorzeichen)
    hc_bv: BV16 = (*code_bv[0:4], *([0] * 12))
    hr_bv: BV16 = (*code_bv[4:8], *([0] * 12))
    cc_bv: BV16 = (*code_bv[8:12], *([0] * 12))
    cr_bv: BV16 = (*code_bv[12:16], *([0] * 12))

    def _warp_bv(m: AIGManager, v_bv: BV16) -> BV16:
        # u = 2*v - 15 (mod 2^16)
        u = m.bv_add(m.bv_add(v_bv, v_bv), m.bv_const((-15) & 0xFFFF))
        is_neg = u[15]
        neg_u = m.bv_add(m.bv_not(u), m.bv_const(1))
        a = m.bv_mux(is_neg, neg_u, u)
        # Hinge 1: a > t1 -> + s1*(a - t1)
        gt1 = m.bv_ult(m.bv_const(params.t1), a)
        ex1 = m.bv_add(a, m.bv_const((-params.t1) & 0xFFFF))
        w1 = a
        for _ in range(params.s1):
            w1 = m.bv_mux(gt1, m.bv_add(w1, ex1), w1)
        # Hinge 2: a > t2 -> + s2*(a - t2)
        gt2 = m.bv_ult(m.bv_const(params.t2), a)
        ex2 = m.bv_add(a, m.bv_const((-params.t2) & 0xFFFF))
        w2 = w1
        for _ in range(params.s2):
            w2 = m.bv_mux(gt2, m.bv_add(w2, ex2), w2)
        neg_w2 = m.bv_add(m.bv_not(w2), m.bv_const(1))
        return m.bv_mux(is_neg, neg_w2, w2)

    ux_raw = mgr.bv_add(
        _warp_bv(mgr, hr_bv),
        mgr.bv_add(mgr.bv_not(_warp_bv(mgr, cr_bv)), mgr.bv_const((1 - params.r_off) & 0xFFFF)),
    )
    uy_raw = mgr.bv_add(
        _warp_bv(mgr, hc_bv),
        mgr.bv_add(mgr.bv_not(_warp_bv(mgr, cc_bv)), mgr.bv_const((1 - params.c_off) & 0xFFFF)),
    )
    ux_pos = mgr.and_(ux_raw[15] ^ 1, mgr.bv_nz(ux_raw))
    ux_neg = ux_raw[15]
    uy_pos = mgr.and_(uy_raw[15] ^ 1, mgr.bv_nz(uy_raw))
    uy_neg = uy_raw[15]

    e1, e2, e3, e4, e5, e6, e7, e8 = (_bv_eq_const(mgr, o0, k) for k in range(1, 9))
    e0 = _bv_eq_const(mgr, o0, 0)
    ok_contract = mgr.and_(
        mgr.or_(mgr.or_(e8, mgr.or_(e1, e2)) ^ 1, ux_pos),
        mgr.and_(
            mgr.or_(mgr.or_(e4, mgr.or_(e5, e6)) ^ 1, ux_neg),
            mgr.and_(
                mgr.or_(mgr.or_(e2, mgr.or_(e3, e4)) ^ 1, uy_pos),
                mgr.or_(mgr.or_(e6, mgr.or_(e7, e8)) ^ 1, uy_neg),
            ),
        ),
    )
    r_contract = prove_always_true(mgr, mgr.or_(is_oov, mgr.or_(e0, ok_contract)))

    # Thm 4: Exakte Geometrie-Äquivalenz über alle 65.536 Codes & Antisymmetrie-Check (über beide Seiten)
    ax_s = mgr.bv_mux(ux_raw[15], mgr.bv_add(mgr.bv_not(ux_raw), mgr.bv_const(1)), ux_raw)
    ay_s = mgr.bv_mux(uy_raw[15], mgr.bv_add(mgr.bv_not(uy_raw), mgr.bv_const(1)), uy_raw)
    # Skalieren mit kx, ky durch wiederholte Addition
    ax_k = mgr.bv_const(0)
    for _ in range(params.kx):
        ax_k = mgr.bv_add(ax_k, ax_s)
    ay_k = mgr.bv_const(0)
    for _ in range(params.ky):
        ay_k = mgr.bv_add(ay_k, ay_s)

    # 12*ay_k < 5*ax_k und 12*ax_k < 5*ay_k und ax_k + ay_k <= dead_l1
    ax5 = mgr.bv_add(mgr.bv_add(ax_k, ax_k), mgr.bv_add(mgr.bv_add(ax_k, ax_k), ax_k))
    ay5 = mgr.bv_add(mgr.bv_add(ay_k, ay_k), mgr.bv_add(mgr.bv_add(ay_k, ay_k), ay_k))
    ax12 = mgr.bv_const(0)
    ay12 = mgr.bv_const(0)
    for _ in range(12):
        ax12 = mgr.bv_add(ax12, ax_k)
        ay12 = mgr.bv_add(ay12, ay_k)

    is_x = mgr.bv_ult(ay12, ax5)
    is_y = mgr.bv_ult(ax12, ay5)
    is_dead = mgr.bv_ult(mgr.bv_add(ax_k, ay_k), mgr.bv_const(params.dead_l1 + 1))

    exp_d = mgr.bv_mux(
        ux_raw[15],
        mgr.bv_mux(uy_raw[15], mgr.bv_const(6), mgr.bv_const(4)),
        mgr.bv_mux(uy_raw[15], mgr.bv_const(8), mgr.bv_const(2)),
    )
    exp_x = mgr.bv_mux(ux_raw[15], mgr.bv_const(5), mgr.bv_const(1))
    exp_y = mgr.bv_mux(uy_raw[15], mgr.bv_const(7), mgr.bv_const(3))
    exp_xy = mgr.bv_mux(is_x, exp_x, mgr.bv_mux(is_y, exp_y, exp_d))
    exp_dead = mgr.bv_mux(is_dead, mgr.bv_const(0), exp_xy)
    if residual_patches:
        for p_code, p_act in sorted(residual_patches.items()):
            if int(p_code) != 0xFFFF:
                exp_dead = mgr.bv_mux(
                    _bv_eq_const(mgr, code_bv, int(p_code) & 0xFFFF),
                    mgr.bv_const(int(p_act)),
                    exp_dead,
                )
    exp_tot = mgr.bv_mux(is_oov, mgr.bv_const(params.oov_action), exp_dead)
    r_exact = prove_always_true(mgr, mgr.bv_eq(o0, exp_tot))

    def _pack(pr: ProofResult) -> dict[str, Any]:
        return {
            "status": pr.status,
            "tier": pr.tier,
            "vars": pr.cone_vars,
            "gates": pr.cone_gates,
            "time_sec": pr.time_sec,
        }

    theorems = {
        "valid_action_range": _pack(r_range),
        "oov_safe_recovery": _pack(r_oov),
        "strict_metric_contraction": _pack(r_contract),
        "exact_geometry_65536": _pack(r_exact),
    }
    return {
        "all_proved": all(t["status"] == "PROVED" for t in theorems.values()),
        "theorems": theorems,
    }


def verify_ka_ctx_provenet_formal(
    genome: np.ndarray,
    ticks: int,
    params: KAParams,
    cur_patches: dict[int, int] | None = None,
    motion_patches: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Beweist formal 4 Theoreme für Zeitkontext-Codes über alle 65.536 Codes."""
    topo = Ring1D(4)
    mgr = AIGManager()
    code_bv = mgr.new_bv16("code")
    tr = unroll_stack_symbolic(
        mgr, topo, genome, num_layers=1, ticks=ticks,
        i_down_per_tick=[[code_bv] * 4 for _ in range(ticks)],
        o_init_mode="zero", coupling_mode="opcode", isa_bits=12,
    )
    o0 = tr.o_layers[0][0]

    r_range = prove_always_true(mgr, mgr.bv_ult(o0, mgr.bv_const(9)))

    is_oov = _bv_eq_const(mgr, code_bv, 0xFFFF)
    r_oov = prove_always_true(
        mgr, mgr.or_(is_oov ^ 1, _bv_eq_const(mgr, o0, params.oov_action))
    )

    hc_bv: BV16 = (*code_bv[0:4], *([0] * 12))
    hr_bv: BV16 = (*code_bv[4:8], *([0] * 12))
    pc_bv: BV16 = (*code_bv[8:12], *([0] * 12))
    pr_bv: BV16 = (*code_bv[12:16], *([0] * 12))
    cur_bv: BV16 = (*code_bv[0:8], *([0] * 8))
    cc_bv = mgr.bv_const(7)
    cr_bv = mgr.bv_const(7)

    def _warp_bv(m: AIGManager, v_bv: BV16) -> BV16:
        u = m.bv_add(m.bv_add(v_bv, v_bv), m.bv_const((-15) & 0xFFFF))
        is_neg = u[15]
        neg_u = m.bv_add(m.bv_not(u), m.bv_const(1))
        a = m.bv_mux(is_neg, neg_u, u)
        gt1 = m.bv_ult(m.bv_const(params.t1), a)
        ex1 = m.bv_add(a, m.bv_const((-params.t1) & 0xFFFF))
        w1 = a
        for _ in range(params.s1):
            w1 = m.bv_mux(gt1, m.bv_add(w1, ex1), w1)
        gt2 = m.bv_ult(m.bv_const(params.t2), a)
        ex2 = m.bv_add(a, m.bv_const((-params.t2) & 0xFFFF))
        w2 = w1
        for _ in range(params.s2):
            w2 = m.bv_mux(gt2, m.bv_add(w2, ex2), w2)
        neg_w2 = m.bv_add(m.bv_not(w2), m.bv_const(1))
        return m.bv_mux(is_neg, neg_w2, w2)

    ux_raw = mgr.bv_add(
        _warp_bv(mgr, hr_bv),
        mgr.bv_add(mgr.bv_not(_warp_bv(mgr, cr_bv)), mgr.bv_const((1 - params.r_off) & 0xFFFF)),
    )
    uy_raw = mgr.bv_add(
        _warp_bv(mgr, hc_bv),
        mgr.bv_add(mgr.bv_not(_warp_bv(mgr, cc_bv)), mgr.bv_const((1 - params.c_off) & 0xFFFF)),
    )
    ux_pos = mgr.and_(ux_raw[15] ^ 1, mgr.bv_nz(ux_raw))
    ux_neg = ux_raw[15]
    uy_pos = mgr.and_(uy_raw[15] ^ 1, mgr.bv_nz(uy_raw))
    uy_neg = uy_raw[15]

    e1, e2, e3, e4, e5, e6, e7, e8 = (_bv_eq_const(mgr, o0, k) for k in range(1, 9))
    e0 = _bv_eq_const(mgr, o0, 0)
    ok_contract = mgr.and_(
        mgr.or_(mgr.or_(e8, mgr.or_(e1, e2)) ^ 1, ux_pos),
        mgr.and_(
            mgr.or_(mgr.or_(e4, mgr.or_(e5, e6)) ^ 1, ux_neg),
            mgr.and_(
                mgr.or_(mgr.or_(e2, mgr.or_(e3, e4)) ^ 1, uy_pos),
                mgr.or_(mgr.or_(e6, mgr.or_(e7, e8)) ^ 1, uy_neg),
            ),
        ),
    )
    r_contract = prove_always_true(mgr, mgr.or_(is_oov, mgr.or_(e0, ok_contract)))

    ax_s = mgr.bv_mux(ux_raw[15], mgr.bv_add(mgr.bv_not(ux_raw), mgr.bv_const(1)), ux_raw)
    ay_s = mgr.bv_mux(uy_raw[15], mgr.bv_add(mgr.bv_not(uy_raw), mgr.bv_const(1)), uy_raw)
    ax_k = mgr.bv_const(0)
    for _ in range(params.kx):
        ax_k = mgr.bv_add(ax_k, ax_s)
    ay_k = mgr.bv_const(0)
    for _ in range(params.ky):
        ay_k = mgr.bv_add(ay_k, ay_s)

    ax5 = mgr.bv_add(mgr.bv_add(ax_k, ax_k), mgr.bv_add(mgr.bv_add(ax_k, ax_k), ax_k))
    ay5 = mgr.bv_add(mgr.bv_add(ay_k, ay_k), mgr.bv_add(mgr.bv_add(ay_k, ay_k), ay_k))
    ax12 = mgr.bv_const(0)
    ay12 = mgr.bv_const(0)
    for _ in range(12):
        ax12 = mgr.bv_add(ax12, ax_k)
        ay12 = mgr.bv_add(ay12, ay_k)

    is_x = mgr.bv_ult(ay12, ax5)
    is_y = mgr.bv_ult(ax12, ay5)
    is_dead = mgr.bv_ult(mgr.bv_add(ax_k, ay_k), mgr.bv_const(params.dead_l1 + 1))

    exp_d = mgr.bv_mux(
        ux_raw[15],
        mgr.bv_mux(uy_raw[15], mgr.bv_const(6), mgr.bv_const(4)),
        mgr.bv_mux(uy_raw[15], mgr.bv_const(8), mgr.bv_const(2)),
    )
    exp_x = mgr.bv_mux(ux_raw[15], mgr.bv_const(5), mgr.bv_const(1))
    exp_y = mgr.bv_mux(uy_raw[15], mgr.bv_const(7), mgr.bv_const(3))
    exp_xy = mgr.bv_mux(is_x, exp_x, mgr.bv_mux(is_y, exp_y, exp_d))
    exp_dead = mgr.bv_mux(is_dead, mgr.bv_const(0), exp_xy)

    if cur_patches:
        for cur_k, p_act in sorted(cur_patches.items()):
            exp_dead = mgr.bv_mux(
                _bv_eq_const(mgr, cur_bv, int(cur_k) & 0xFF),
                mgr.bv_const(int(p_act)),
                exp_dead,
            )

    if motion_patches:
        dr_lt = mgr.bv_ult(hr_bv, pr_bv)
        dr_gt = mgr.bv_ult(pr_bv, hr_bv)
        dc_lt = mgr.bv_ult(hc_bv, pc_bv)
        dc_gt = mgr.bv_ult(pc_bv, hc_bv)
        dr_sgn_bv = mgr.bv_mux(dr_lt, mgr.bv_const(0), mgr.bv_mux(dr_gt, mgr.bv_const(2), mgr.bv_const(1)))
        dc_sgn_bv = mgr.bv_mux(dc_lt, mgr.bv_const(0), mgr.bv_mux(dc_gt, mgr.bv_const(2), mgr.bv_const(1)))
        dr3_bv = mgr.bv_add(mgr.bv_add(dr_sgn_bv, dr_sgn_bv), dr_sgn_bv)
        mbin_bv = mgr.bv_add(dr3_bv, dc_sgn_bv)
        mkey_bv: BV16 = (*code_bv[0:8], *mbin_bv[0:8])
        for mk, p_act in sorted(motion_patches.items()):
            exp_dead = mgr.bv_mux(
                _bv_eq_const(mgr, mkey_bv, int(mk) & 0xFFFF),
                mgr.bv_const(int(p_act)),
                exp_dead,
            )

    exp_tot = mgr.bv_mux(is_oov, mgr.bv_const(params.oov_action), exp_dead)
    r_exact = prove_always_true(mgr, mgr.bv_eq(o0, exp_tot))

    def _pack(pr: ProofResult) -> dict[str, Any]:
        return {
            "status": pr.status,
            "tier": pr.tier,
            "vars": pr.cone_vars,
            "gates": pr.cone_gates,
            "time_sec": pr.time_sec,
        }

    theorems = {
        "valid_action_range": _pack(r_range),
        "oov_safe_recovery": _pack(r_oov),
        "strict_metric_contraction": _pack(r_contract),
        "exact_context_spec_65536": _pack(r_exact),
    }
    return {
        "all_proved": all(t["status"] == "PROVED" for t in theorems.values()),
        "theorems": theorems,
    }


def export_ka_truth_table_csv(table: np.ndarray, out_path: Path) -> None:
    """Exportiert alle 65.536 `(code, action)` Zuordnungen als kompakte CSV-Wahrheitstabelle."""
    arr = np.asarray(table, dtype=np.int32).ravel()
    if arr.size != 65536:
        raise ValueError(f"Expected 65536 actions, got {arr.size}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["code,action\n"] + [f"{c},{int(arr[c])}\n" for c in range(65536)]
    out_path.write_text("".join(lines), encoding="utf-8")


def export_ka_c99_and_verify(
    genome: np.ndarray,
    ticks: int,
    table: np.ndarray,
    out_c_path: Path,
) -> dict[str, Any]:
    """Exportiert das Ring1D(4) K-A Gehirn nach Bare-Metal C99 und prüft ALLE 65.536 Codes bit-exakt."""
    topo = Ring1D(4)
    c_src = export_to_c99(
        "ka_arm_provenet",
        genome,
        topo,
        num_layers=1,
        coupling_mode="opcode",
        ticks=ticks,
        out_cell=0,
        certificate_summary="Exp. 30 NetResearch K-A (4/4 PROVED over 65536 codes)",
        isa_bits=12,
    )
    out_c_path.parent.mkdir(parents=True, exist_ok=True)
    out_c_path.write_text(c_src, encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_p = Path(tmp_d)
        tmp_c = tmp_p / "ka_arm_provenet.c"
        tmp_c.write_text(c_src, encoding="utf-8")
        obj_sz = measure_c_object_size(tmp_c)

        expected_c_init = ",".join(str(int(v)) for v in np.asarray(table, dtype=np.int32).ravel())
        harness = f"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

{c_src}

static const uint8_t EXPECTED[65536] = {{{expected_c_init}}};

int main(void) {{
    int mismatches = 0;
    ka_arm_provenet_state_t st;
    uint16_t in4[4];
    for (uint32_t code = 0u; code < 65536u; ++code) {{
        memset(&st, 0, sizeof(st));
        in4[0] = (uint16_t)code;
        in4[1] = (uint16_t)code;
        in4[2] = (uint16_t)code;
        in4[3] = (uint16_t)code;
        uint16_t got = ka_arm_provenet_run_ticks(&st, in4, {ticks}u);
        if (got != (uint16_t)EXPECTED[code]) mismatches++;
    }}
    clock_t t0 = clock();
    uint32_t sink = 0u;
    for (uint32_t rep = 0u; rep < 4096u; ++rep) {{
        memset(&st, 0, sizeof(st));
        in4[0] = in4[1] = in4[2] = in4[3] = (uint16_t)(rep * 13u);
        sink += ka_arm_provenet_run_ticks(&st, in4, {ticks}u);
    }}
    clock_t t1 = clock();
    double ns_per = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1e9 / 4096.0;
    printf("%d %.2f %u\\n", mismatches, ns_per, sink);
    return 0;
}}
"""
        main_c = tmp_p / "verify_65536.c"
        exe_p = tmp_p / "verify_65536.exe"
        main_c.write_text(harness, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", str(main_c), "-o", str(exe_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        run_p = subprocess.run([str(exe_p)], check=True, capture_output=True, text=True)
        parts = run_p.stdout.strip().split()
        range_err = int(parts[0])
        ns_per_call = float(parts[1])

        # Exakter Stichproben- + Randwerte-Abgleich über `compile_and_verify_c99` (16 Grenz-/Zufallscodes -> LayerStack L0)
        rng = np.random.default_rng(777)
        sample_codes = np.concatenate(
            (np.array([0x0000, 0x7749, 0x8888, 0xFFFF], dtype=np.uint16), rng.integers(0, 65536, 12, dtype=np.uint16))
        )
        in_mat = np.repeat(sample_codes[:, None], 4, axis=1)
        c_check = compile_and_verify_c99(
            c_src, "ka_arm_provenet", genome, topo, in_mat,
            num_layers=1, coupling_mode="opcode", ticks=ticks, bench_iters=2000, isa_bits=12,
        )

    return {
        "mismatches": int(c_check["mismatches"]) + range_err,
        "vectors_checked": 65536,
        "sample_l0_vectors_checked": int(c_check["vectors_checked"]),
        "exhaustive_range_checked": 65536,
        "ns_per_call": float(c_check.get("ns_per_call", ns_per_call)),
        "obj_size": obj_sz,
    }
