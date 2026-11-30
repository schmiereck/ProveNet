# 12 — End-to-End Visual Servoing: Kamera $\to$ 16-Bit Latent $\to$ Zertifizierter Motor-Servo (Exp. 25)

**Schlüsselmodul:** [src/visual_servo.py](file:///C:/Users/thomas/Projekte/ProveNet/src/visual_servo.py) · **Tests:** [tests/test_visual_servo.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_visual_servo.py) · **Exporte:** [`exports/visual_servo_*`](file:///C:/Users/thomas/Projekte/ProveNet/exports)

Experiment 25 schließt die Lücke von der reinen Wahrnehmung (Exp. 24) zur **geschlossenen Robotik-Regelschleife (Closed-Loop Visual Servoing)**. Der Roboter sieht in jedem Takt ausschließlich das verrauschte `8×8`- (bzw. Zero-Shot `12×12`-) Hex-Kamerabild eines driftenden Zielobjekts, komprimiert es zellulär in einen 16-Bit-Latent-Code `(r, c, Orientierung)` und speist diesen in einen formal bewiesenen `9.0 B` (`6W`) Motor-Servo-Chip.

---

## 1. End-to-End Zwei-Chip-Architektur (`142.5 B` Gesamt-ROM)

```mermaid
flowchart LR
    CAM["Verrauschte Hex-Kamera (8x8 / 12x12)"] -->|"sensor_words (uint16)"| VIS["Chip 1: L2_mod Latent Encoder (89W = 133.5 B, 44 Takte)"]
    VIS -->|"Zelle 0: (z_pose, z_ori)"| GATE["Fail-Safe Valid-Bit (MSB == 1)"]
    GATE -->|"target_r, target_c, target_ori + Roboter-Pose"| MOT["Chip 2: L1_hom Motor Servo (6W = 9.0 B, 6 Takte, Ring1D(2) x 3)"]
    MOT -->|"u_r, u_c, u_ori in {-1, 0, +1}"| ROB["3-Achs-Roboter / Greifer in Closed Loop"]
```

### Aufbau des `9.0 B` Motor-Servo-Chips (`build_motor_servo_cert_genome()`)
Auf `BatchedTopology(Ring1D(2), 3)` (je 2 benachbarte Zellen pro Achse: `[target, robot]`):
- `pc 0`: `OR(down, down)` $\to$ lädt `o = [target, robot]`
- `pc 1`: `COND_LT(o, N0)` $\to$ `cond0 = (target < robot)`, `cond1 = (robot < target)`
- `pc 2`: `XOR(o, o)` $\to$ `o = [0, 0]` (`cond` bleibt erhalten)
- `pc 3`: `SELECT(~o, o)` $\to$ `0xFFFF` für den jeweils kleineren Partner, sonst `0`
- `pc 4`: `SHR(N0, N0)` $\to$ `0xFFFF >> 15 = 1` bei Zelle 0 falls `target > robot`, sonst `0`
- `pc 5`: `SELECT(~o, o)` $\to$ exakt `0x0001 (+1)` wenn `target > robot`, `0x0000 (0)` wenn `target == robot`, `0xFFFF (-1)` wenn `target < robot`!

---

## 2. Closed-Loop Ergebnisse (`60` Episoden pro Regime)

| Modell | ROM / Gewicht | ID Clean (`8×8 Q0/Q3`) Cap / L1 | ID Noise-3 (`8×8 Q0/Q3`) Cap / L1 | OOD Unseen (`8×8 Q1/Q2 + 3px`) Cap / L1 | Zero-Shot (`12×12 + 3px`) Cap / L1 |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **`ProveNet E2E (L2_mod + L1_hom)`** | **`142.5 B` (`95W`)** | **`100.0 %` / `0.00`** | **`100.0 %` / `0.00`** | **`100.0 %` / `0.00`** | **`100.0 %` / `0.01`** |
| `VisionServoCNN` (`3×3 Conv + Head`) | `18.896 B` (`4724 fp32`) | `3.3 %` / `1.63` | `0.0 %` / `1.89` | `0.0 %` / `2.63` | `0.0 %` / `3.71` |
| `VisionServoMLP` (`67->64->9`) | `19.748 B` (`4937 fp32`) | `50.0 %` / `0.66` | `5.0 %` / `1.37` | `1.7 %` / `2.66` | `0.0 %` / `3.59` |

*Hinweis:* Auf `12×12` liegt `latent_exact_acc` bei `99.38 %` (bei vereinzelt extrem weit entfernten `6`-Hop-Koordinaten); durch die sichere MSB-Valid-Prüfung (`Fail-Safe -> u=(0,0,0)`) verliert der Roboter in `0/60` Episoden sein Ziel (`Capture = 100.0 %`, `Ori-Lock = 100.0 %`).

---

## 3. Formale Verifikation (`9/9 PROVED`) & Bare-Metal C99-Export

- **Vision (`5/5 PROVED`, `tier1_aig_const`):** Isoliertes Rauschen gelöscht + alle 4 Klassen (`Hor_0`, `Diag_60`, `Diag_120`, `Hex_Hub`) über alle `256` `(r, c)` exakt in `0.0000 s`.
- **Motor-Servo (`4/4 PROVED`):**
  - `Thm-VS-2` (`target > robot => +1`, alle $2^{32}$ `uint16`-Paare): `PROVED` via `tier2_5_robdd` (`0.0028 s`)
  - `Thm-VS-3` (`target < robot => -1`, alle $2^{32}$ `uint16`-Paare): `PROVED` via `tier2_5_robdd` (`0.0025 s`)
  - `Thm-VS-4` (`target == robot => 0`, alle $2^{16}$ Koordinaten): `PROVED` via `tier1_aig_const` (`0.0000 s`)
  - `Thm-VS-5` (Lyapunov-Abstandskontraktion $|t - (r+u)| = |t-r|-1$ auf 4-Bit): `PROVED` via `tier2_bitparallel` (`0.0011 s`)
- **Bare-Metal C99 (`gcc -Os` / `-O2 -Wall -Wextra -Werror`):**
  - Vision-Chip allein: **`2304 B` Flash** (`44.26 µs/Frame`, `0/24` Mismatches)
  - Motor-Chip allein: **`752 B` Flash** (`216.9 ns/Step`, `0/48` Mismatches)
  - **Kombinierte End-to-End C99-Pipeline:** **`2960 B` Flash** (`1376 B .text + 1584 B .rodata`), **`40.98 µs/Frame`**, **`0/100` Bit-Abweichungen**, plus synthetisierbares Verilog-2001 (`0` Multiplier / `0` FPU).

![Experiment 25 Benchmark](images/exp25_visual_servo_benchmark.png)

![Closed-Loop Visual Servoing Duell](images/exp25_visual_servo_duel.gif)
