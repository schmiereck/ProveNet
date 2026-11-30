# 13 — Natives 3D-FCC Gitter (`12` Nachbarn) & `14-Bit` ISA-Erweiterung (Exp. 26)

**Kernmodule:** [src/topology.py](file:///C:/Users/thomas/Projekte/ProveNet/src/topology.py) (`FCCGrid3D`) · [src/isa.py](file:///C:/Users/thomas/Projekte/ProveNet/src/isa.py) (`Src14`, `isa_bits=14`) · [src/fcc_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/src/fcc_tasks.py) · **Tests:** [tests/test_fcc3d.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_fcc3d.py)

Wie in [RESEARCH_ROADMAP.md § 2](RESEARCH_ROADMAP.md) vorgesehen, verallgemeinert Experiment 26 das ebene `(111)`-Dreiecksgitter (`HexGrid2D`, 6 Nachbarn) auf ein natives **kubisch-flächenzentriertes 3D-Gitter (`FCCGrid3D`, `12` direkte Nachbarn `N0..N11`)** mit rückwärtskompatibler **`14-Bit` Befehlswort-Erweiterung** (`isa_bits=14`; `12-Bit` bleibt überall Standard).

---

## 1. 3D-FCC Geometrie & `14-Bit` Befehlswort

- **Gitterpunkte (`FCCGrid3D(nx, ny, nz)`):** Alle `(x, y, z)` mit `(x + y + z) % 2 == 0` bei geraden Dimensionen `>= 4` (`num_cells = nx * ny * nz // 2`, z. B. `4^3 = 32`, `6^3 = 108`, `8^3 = 256`).
- **12 reziproke Nachbarn:** Geordnet in 6 exakte Gegenachsen `(N_k, N_{k+6})`:
  `(±1, ±1, 0)`, `(±1, 0, ±1)`, `(0, ±1, ±1)`.
- **`14-Bit` Befehlslayout:** `op[3:0]` | `src_a[7:4]` (16 Kanäle) | `neg_a[8]` | `src_b[12:9]` | `neg_b[13]`. Kanäle `0=o, 1=down, 2..13=N0..N11`, `14=o`, `15=down` (100 % total ohne ungültige Opcodes; `1.75 B` pro Befehlswort).
- **Volle Toolchain-Integration:** `LayerStack`, symbolischer Compiler/Beweiser ([src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py)) und Bare-Metal C99/Verilog-Exporter ([src/export.py](file:///C:/Users/thomas/Projekte/ProveNet/src/export.py)) unterstützen `isa_bits=14` ohne Veränderung bestehender `12-Bit`-Tests.

---

## 2. Teil 1: Leckfreie 3D-FCC Hindernis-Welle (`26W = 45.5 B`)

Mit `COND_NZ(down) + OR(o, down)` plus 12× `(OR(o, N_k), SELECT(o, down))` flutet eine Welle durch beliebig zerklüftete 3D-Labyrinthe bei `wall_prob = 0.82` (perkolierende 3D-Strukturen):

| 3D-Gitter | Zellen | Positive Pfade (`pos_rate`) | ProveNet-Genauigkeit vs. 3D-BFS | Takte | Formaler Beweis (`src/prove.py`) |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `FCCGrid3D(4, 4, 4)` | `32` | `87.0 %` | **`100.0 %`** | `512` | `Wall-Isolation` + `12/12 Richtungen PROVED` |
| `FCCGrid3D(6, 6, 6)` | `108` | `59.0 %` | **`100.0 %`** | `512` | (`tier1_aig_const`, `0.0000 s`) |
| `FCCGrid3D(8, 8, 8)` | `256` | `45.0 %` | **`100.0 %`** | `512` | Zero-Shot ohne Nachtraining |

---

## 3. Teil 2: 3D-FCC Semantik-Latent-Encoder (`245W = 428.75 B`, `8/8 PROVED`)

Sensorwort pro aktivem Voxel: `(1 << 15) | (x << 9) | (y << 6) | (z << 3) | 1`. Über 6×7 Takte prüft `L0` alle 6 FCC-Gegenachsen rein 1-bittig (`XOR -> SELECT(~o,o) -> SHR -> 0x0001`), `L1` sammelt eine 6-Bit-Klassenmaske (`6` Achsen + `FCC_Cluster13` = `7` Klassen) und löst per Double-Flip-Gate (`pc 45..46`) die Attention-Löschung aller Rausch- und Hüllvoxel aus, bevor 6 12-Nachbar-Sweeps Pose `(x, y, z)` und Klasse nach Zelle `0` fluten.

| Modell | Größe | ID Clean (`6^3`) | ID Noise-3 (`6^3`) | OOD Unseen Oktanten (`6^3`) | Zero-Shot (`8^3`) | Formale Garantie |
| :--- | ---: | :---: | :---: | :---: | :---: | :--- |
| **`ProveNet 14-Bit L2_mod`** | **`428.75 B` (`245W`)** | **`100.0 %`** | **`100.0 %`** | **`100.0 %`** | **`100.0 %`** | **`8/8 PROVED` (`tier1_aig_const`, `512` Posen)** |
| `VisionPose3DMLP` (`108->96->10`) | `45.736 B` (`11.434 fp32`) | `100.0 %` | `4.4 %` | `1.9 %` | N/A | Black-Box |

**Bare-Metal `14-Bit` C99 & Verilog-2001 ([`exports/fcc3d_latent_cert.*`](file:///C:/Users/thomas/Projekte/ProveNet/exports/fcc3d_latent_cert.c)):**
- **`0/60` Bit-Abweichungen** gegenüber `LayerStack` unter `gcc -O2 -Wall -Wextra -Werror`.
- **`4688 B` Flash (`-Os`)** (`928 B .text + 3760 B .rodata`), **`415.1 µs/Frame`**, Verilog mit `0` DSPs / `0` FPU.

![Experiment 26 Benchmark](images/exp26_fcc3d_benchmark.png)

![Experiment 26 3D-FCC Welle](images/exp26_fcc3d_wave_demo.gif)
