# 14 — Rückkehr zu Option 1 im 3D-FCC Raum: 3D-Kamera $\to$ 3D-Latent $\to$ 4-Achsen Motor (Exp. 27)

**Schlüsselmodul:** [src/visual_servo_3d.py](file:///C:/Users/thomas/Projekte/ProveNet/src/visual_servo_3d.py) · **Tests:** [tests/test_visual_servo_3d.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_visual_servo_3d.py) · **Exporte:** [`exports/fcc3d_latent_cert.c`](file:///C:/Users/thomas/Projekte/ProveNet/exports/fcc3d_latent_cert.c) & [`exports/visual_servo_3d_motor.*`](file:///C:/Users/thomas/Projekte/ProveNet/exports/visual_servo_3d_motor.c)

Nach dem Erfolg von 3D-FCC und der `14-Bit` ISA (Exp. 26) kehrt Experiment 27 zu **Option 1 (End-to-End Closed-Loop Robotik)** zurück: Eine 3D-Drohne bzw. ein 3D-Manipulator sieht ein bewegtes, verrauschtes 3D-Objekt (7 Klassen) ausschließlich über das `FCCGrid3D`-Voxelgitter und regelt sich in 4 Achsen `(x, y, z, Orientierung)` ein.

---

## 1. Hybride `14-Bit + 12-Bit` Zwei-Chip-Pipeline (`437.75 B` ROM)

- **Chip 1 — `14-Bit` 3D-FCC Latent Encoder (`245W = 428.75 B`, `119` Takte):** Extrahiert aus `6×6×6` (`108` Voxel) bzw. Zero-Shot `8×8×8` (`256` Voxel) exakt `(tx, ty, tz, Klasse)` an Zelle `0` unter Auslöschung isolierter 3D-Rauschvoxel.
- **Chip 2 — Wiederverwendeter `12-Bit` Motor Servo aus Exp. 25 (`6W = 9.00 B`, `6` Takte):** Exakt dasselbe zertifizierte `6`-Wort-Signum-ROM wird einfach 4-fach gekachelt (`BatchedTopology(Ring1D(2), 4)`) und steuert alle 4 Freiheitsgrade `(u_x, u_y, u_z, u_ori) in {-1, 0, +1}^4` — **kein einziger neuer Kontrollbefehl nötig**.

---

## 2. 3D Closed-Loop Benchmark (`50` Episoden pro Regime)

| Modell | Speicher | ID Clean (`6^3`) Cap / L1 | ID Noise-4 (`6^3`) Cap / L1 | OOD Oktanten (`6^3`) Cap / L1 | Zero-Shot (`8^3`) Cap / L1 |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **`ProveNet 3D E2E (14+12 Bit)`** | **`437.75 B` (`251W`)** | **`100.0 %` / `0.00`** | **`100.0 %` / `0.00`** | **`100.0 %` / `0.00`** | **`100.0 %` / `0.00`** |
| `VisionServo3DMLP` (`112->96->12`) | `48.048 B` (`12.012 fp32`) | `8.0 %` / `1.04` | `0.0 %` / `1.57` | `0.0 %` / `2.44` | `0.0 %` / `2.55` |

---

## 3. Formale Gesamtgarantie (`12/12 PROVED`) & Kombinierter C99-Build

- **12/12 Theoreme `PROVED`:** `8/8` 3D-FCC Latent-Theoreme (`tier1_aig_const` über `512` 3D-Koordinaten) + `4/4` Motor-Servo- & Lyapunov-Kontraktionstheoreme (`tier2_5_robdd` `0.0032–0.0052 s` + `tier2_bitparallel` `0.0023 s`).
- **Kombinierter `14-Bit + 12-Bit` Bare-Metal C99-Export (`gcc -Os / -O2 -Wall -Wextra -Werror`):**
  - Motor-Servo (4 Achsen): **`720 B` Flash**, `687.1 ns/Step`, **`0/48` Abweichungen**
  - **Kombinierte End-to-End 3D-Pipeline:** **`5328 B` Flash** (`1408 B .text + 3920 B .rodata`), **`419.0 µs/3D-Frame`**, **`0/60` Bit-Abweichungen**, plus Verilog-2001 (`0` DSPs / `0` FPU).

![Experiment 27 Benchmark](images/exp27_visual_servo_3d_benchmark.png)

![Experiment 27 3D Visual Servoing Duell](images/exp27_visual_servo_3d_duel.gif)
