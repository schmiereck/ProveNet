# 08 — Architektur-Hebel: Layer-Tiefe (`L1..L3`), Bootstrap & Modulative Multi-ROMs (Exp. 21)

> **Kernfragen aus dem Projekt-Dialog:**
> 1. *„Was passiert eigentlich, wenn wir die Anzahl der Layer $L$ hochsetzen? Und sind das die ‚Lanes‘ in der GUI?“*
> 2. *„Und was passiert mit eigenen ROMs in den Layern statt reiner Opcode-Ausgabe?“*

**Experiment 21** untersucht beide Stellschrauben systematisch über 7 Architekturen hinweg — sowohl im **Task-Benchmark** (`sum2_eq`, `tmaze_mem`, `cartpole_full`, `cartpole_blind_vel`) als auch im **formalen AIG/ROBDD-Beweiser** (`src/prove.py`).

![Exp 21 Architektur-Vergleich](images/exp21_architecture_levers.png)

---

## 1. Begriffsklärung: *Lanes* vs. *Layer* (`L0 .. L_{K-1}`)

In ProveNet beschreiben **Lanes** und **Layer** zwei orthogonale Dimensionen der Architektur:

| Dimension | Bedeutung | Wo sichtbar? | Typische Größe |
| :--- | :--- | :--- | :--- |
| **Lanes (horizontales SIMD)** | **Bit-Scheiben innerhalb desselben `uint16`-Wortes `o`** (alle Lanes führen in derselben Zelle denselben Befehl bit-parallel aus) | Track-C-GUI (`Max-Cut`: `7 Lanes`, `MIS`: `16 Lanes`) | `1 .. 16` Bit-Lanes pro Register `o` |
| **Layer $L$ (vertikaler Stack)** | **Übereinander gestapelte Zell-Gitter $L_0 \dots L_{K-1}$** mit identischer Topologie; $L_0$ spricht mit den Sensoren/Aktoren, $L_1..L_{K-1}$ bilden höhere Ebenen | [src/stack.py](file:///C:/Users/thomas/Projekte/ProveNet/src/stack.py) (`LayerStack`, `num_layers=K`) | `K = 1, 2, 3, ...` |

---

## 2. Zwei Kopplungs-Modi für den vertikalen Stack (`src/stack.py`)

### A) `coupling_mode="opcode"` (*Single-Top-ROM*)
Nur der oberste Layer $L_{K-1}$ besitzt ein Programm-ROM (`24 B` bei `2×8` Befehlen); darunterliegende Layer $L_0 \dots L_{K-2}$ führen den von oben über `o` empfangenen 12-Bit-Opcode (`0x000..0xFFF`) direkt als Mikro-Befehl aus.
- **Bootstrap-Problem (`raw` vs. `boot`):** Beim Reset startet `o = 0` (`NOP`). Ohne initiales Aufweck-Programm im Top-ROM bleibt $L_0$ blind (`L2_op_raw`, `L3_op_raw`). `build_l2_bootstrap_prefix` / `build_l3_bootstrap_prefix` impfen `SET_ONE` / `SHR(~o,~o)` / `SHL(o,o)` $\to$ `0x0018`, damit der Top-Layer beim Start gezielt in Modul 1 und nach unten springt.

### B) `coupling_mode="modulative"` (*Multi-ROM pro Layer*)
Jeder Layer $L_m$ erhält **ein eigenes Programm-ROM** (`layer_genomes`, hier je `2×8` Befehle = `24 B/Layer`, also `48 B` bei `L2_mod` und `72 B` bei `L3_mod`). Der Zustand `o` des darüberliegenden Layers $L_{m+1}$ schaltet per `L_{m+1}.o % num_mods` zwischen den lokalen Verhaltensmodulen von $L_m$ um, während `L_{m+1}.o` zusätzlich als Top-Down-Signal `i_down` nach $L_m$ gespeist wird ([src/stack.py](file:///C:/Users/thomas/Projekte/ProveNet/src/stack.py), [tests/test_stack_modulative.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_stack_modulative.py)).

---

## 3. Gesamtergebnisse über alle 4 Aufgaben (Exp. 21)

Feste Evaluation auf ungesehenen Test-Splits (`POP_SIZE = 36`, Epsilon-Lexicase, `ticks_per_step = 5` bei CartPole):

| Architektur | $L$ | Kopplung | ROM | `sum2_eq` (Test400) | `tmaze_mem` (Test200) | `cartpole` ID / OOD | `blind_vel` ID / OOD | Mean |
| :--- | ---: | :--- | ---: | ---: | ---: | :---: | :---: | ---: |
| **`L1_op`** | 1 | `opcode` | `24 B` | **`0.6450`** | `0.5000` | **`0.7783` / `0.6140`** | `0.2620` / `0.1772` | `0.5053` |
| `L2_op_raw` | 2 | `opcode` | `24 B` | `0.5000` | `0.5000` | `0.0707` / `0.0792` | `0.1027` / `0.0969` | `0.2955` |
| `L2_op_boot` | 2 | `opcode` + Boot | `24 B` | `0.4875` | `0.5000` | `0.1863` / `0.1582` | `0.2220` / `0.1693` | `0.3419` |
| `L3_op_raw` | 3 | `opcode` | `24 B` | `0.4900` | `0.5000` | `0.0707` / `0.0792` | `0.0707` / `0.0792` | `0.2850` |
| `L3_op_boot` | 3 | `opcode` + Boot | `24 B` | `0.5075` | `0.5000` | `0.0707` / `0.0792` | `0.0707` / `0.0792` | `0.2893` |
| `L2_mod` | 2 | `modulative` | `48 B` | `0.5375` | `0.5000` | `0.5886` / `0.2692` | `0.5050` / **`0.1858`** | `0.4529` |
| **`L3_mod`** | 3 | `modulative` | `72 B` | `0.4800` | **`1.0000`** | `0.5886` / `0.2692` | **`0.5106`** / `0.1831` | **`0.5649`** |

---

## 4. Formale Beweisbarkeits-Analyse (`src/prove.py`, AIG & ROBDD)

Der symbolische Unroller `unroll_stack_symbolic` unterstützt ab sofort auch `coupling_mode="modulative"` inklusive `L_{m+1}.o % num_mods`-Multiplexing im And-Inverter-Graph ([src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py)).

| Modell | Thm 1 (`ex,xd` / `th,thd` $\implies F>0$) | Solver-Tier | AIG-Gatter (`vars / gates`) | Beweiszeit | Ursprungsgleichgewicht ($0 \to 0$) |
| :--- | :---: | :--- | :---: | ---: | :---: |
| **`L1_op`** (`24 B`) | **`PROVED`** | `tier2_5_robdd` | `64 / 216` | `0.0186 s` | **`PROVED`** |
| **`L2_op_boot`** (`24 B`) | **`PROVED`** | `tier2_5_robdd` | `64 / 107` | `0.0067 s` | **`PROVED`** |
| `L3_op_boot` (`24 B`) | `REFUTED` | `tier2_5_robdd` | `64 / 93` | `0.0045 s` | `PROVED` |
| **`L2_mod`** (`48 B`) | **`PROVED`** | `tier2_5_robdd` | `64 / 107` | `0.0043 s` | `REFUTED` |
| **`L3_mod`** (`72 B`) | **`PROVED`** | `tier2_5_robdd` | `64 / 109` | `0.0057 s` | `REFUTED` |

---

## 5. Was die Architektur-Hebel konkret bedeuten

1. **Reine Tiefe $L > 1$ im Opcode-Modus ohne Bootstrapping ist kontraproduktiv:** `L2_op_raw` (`0.2955`) und `L3_op_raw` (`0.2850`) stagnieren auf CartPole im Reset-Deadlock (`0.0707`). Ein Bootstrap-Präfix rettet `L2_op_boot` zumindest teilweise (`cp_ID = 0.1863`, `blind_ID = 0.2220`, `Thm1 = PROVED`), bricht bei `L3_op_boot` aber wieder am 2-Hop-Opcode-Transport ein.
2. **Flaches `L1_op` bleibt König für reaktive & arithmetische Aufgaben:** Bei `sum2_eq` (`0.6450`) und `cartpole_full` (`0.7783` ID, `0.6140` OOD, beides `PROVED`) schlägt ein direkter `24 B`-Einzellayer alle gestapelten Varianten, weil jeder Tick ohne vertikale Latenz wirkt.
3. **Modulative Multi-ROMs (`L2_mod` & `L3_mod`) schalten Gedächtnis & blinde Zustandsschätzung frei:**
   - Bei `cartpole_blind_vel` (ohne Geschwindigkeitssensoren) verdoppeln `L2_mod` (`0.5050` ID) und `L3_mod` (`0.5106` ID) die Leistung gegenüber `L1_op` (`0.2620`).
   - Bei `tmaze_mem` erreicht **`L3_mod` (`72 B`) als einzige Architektur `100 %` (`1.0000`) auf allen 200 Test-Labyrinthen** und den höchsten Gesamt-Score (`0.5649`).
4. **Formale Verifikation bleibt auch mit Multi-ROMs blitzschnell:** Selbst ein 3-Layer-Multi-ROM (`L3_mod`, `72 B`) bleibt über 5 Ticks auf **`109` AIG-Gatter** begrenzt und wird per ROBDD in **`0.0057 s`** formal bewiesen (`Thm1 = PROVED`). Gleichzeitig deckt der Beweiser auf, dass bei `L2_mod` / `L3_mod` die Ursprungs-Ruhelage verletzt wurde (`Origin0 = REFUTED`), was den Drop bei `cp_OOD` (`0.2692` statt `0.6140`) erklärt — ein idealer Ansatzpunkt für explizite `Origin0`-Schutzterme in künftigen Multi-ROM-Läufen.

---
*Reproduktion:* `.\.venv\Scripts\python.exe -u experiments/study_architecture_levers.py` & `.\.venv\Scripts\python.exe experiments/plot_architecture_levers.py` · *Tests:* [tests/test_stack_modulative.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_stack_modulative.py)
