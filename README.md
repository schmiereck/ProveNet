# ProveNet

**ProveNet** ist eine minimale, Turing-vollständige und **100 % totale** (absturzfreie) hierarchische Zellular-Architektur in Python/NumPy mit einer `12-Bit` Zero-Immediate-ISA, konservativer thermodynamischer Realitäts-Ebene (`R`), evolutionärer Programmsynthese / Co-Evolution sowie einem **eingebauten symbolischen Formal-Beweiser** (`AIG + Bit-Parallel + ROBDD + DPLL` ohne externe Solver-Abhängigkeiten).

Durch die **Single-Top-ROM-Invariante** (nur die oberste Ebene $L_{K-1}$ trägt Programmspeicher; $L_0 \dots L_{K-2}$ sind rein dynamisch gesteuert) lassen sich winzige `1.5–24 Byte`-Programme evolutionär entdecken oder konstruieren, kausal sezieren und mathematisch über bis zu $10^{12+}$ Zustände beweisen (`PROVED` / `REFUTED`).

---

## Visuelle Highlights (Track B, Track A & Track C vs. Neuronale Netze)

| Track B — Roboter-Steuerung (`9.0 B`, `PROVED`) | Track A — Topologie-Welle (`21.0 B`, `PROVED`) | Track C — NP `Max-Cut` (`6.0 B`, `PROVED`) |
| :---: | :---: | :---: |
| ![CartPole OOD-Duell: ProveNet 9.0 B vs. Std-MLP 388 B](wiki/images/exp18_cartpole_duel.gif) | ![14x14 Zero-Shot Wellen-Duell: ProveNet 21 B vs. Deep-CNN 15.9 KB](wiki/images/exp19_topo_wave_duel.gif) | ![N=40 Max-Cut Duell: ProveNet 6.0 B vs. PI-GNN 2.76 KB](wiki/images/exp20_maxcut_duel.gif) |
| **96 % OOD-Überleben** vs. `41 %` Deep-MLP (`4996 B`) | **100 % Zero-Shot (`6×6 -> 14×14`)** vs. `53 %` Deep-CNN | **`0.8661` @ `N=160` (`7`-Way SIMD)** vs. `0.7928` `PI-GNN` |

---

## Forschungsrichtungen & Kernergebnisse (Wiki-Portal)

> Vollständige Übersicht im **[Wiki-Portal (`wiki/Home.md`)](wiki/Home.md)** sowie im reproduzierbaren **[Forschungs-Logbuch (`wiki/RESEARCH_LOG.md`)](wiki/RESEARCH_LOG.md)**.

| Forschungsrichtung | Wiki-Seite | Experimente | Wichtigste Messwerte & Befunde |
| :--- | :--- | :--- | :--- |
| **1. Architektur, Ökosystem & Emergente Physik** | [01 — Architektur & Physik](wiki/01_Architektur_und_Oekosystem.md) | Baseline, Exp. 1–3 | `~2.5 Mio. Zellen/s` NumPy (`223 B/Zelle`); Massenerhaltung (`<= 2.3e-13`); Edge-of-Chaos (`0.9167`); Wander-Wellen (`ShCorr = 0.937`) |
| **2. Berechnung, Gedächtnis & Sezierung** | [02 — Berechnung & Sezierung](wiki/02_Berechnung_Gedaechtnis_Sezierung.md) | Exp. 4–10 | `sum2_eq` (`90.0 %`, `JUMP % 8`-Beweis); `T-Maze Embodied Memory` in **7 Wörtern = `10.5 B`** (`83.5 %` Success, Zelle-6-Transplantation) |
| **3. Kompetitive Co-Evolution & Brettspiele** | [03 — Co-Evolution & Spiele](wiki/03_CoEvolution_und_Brettspiele.md) | Exp. 11–16 | **1.5-B** `1`-Opcode-*Blondie24* (`1465.9 Elo` > `AB(d=2)`); **9-B** `L2->L0` *Breakthrough* (`1749.1 Elo`); **3-B** `Capture-First` (`1670.9 Elo`) |
| **4. Symbolischer Bitvektor-Compiler & Beweiser** | [04 — Formale Verifikation](wiki/04_Formale_Verifikation.md) | Exp. 17–19 | **4-Tier-Solver** (`tier1_aig_const`, `tier2_bitparallel`, `tier2_5_robdd`, `tier3_dpll`): *Blondie24* ($3.81\cdot 10^{12}$ Bretter), CartPole ($2^{40}$ Zustände in `0.16 s`) |
| **5. Track B: Zertifizierte Roboter-Steuerung** | [05 — Track B: Roboter-Steuerung](wiki/05_Track_B_Roboter_Steuerung.md) | Exp. 18 | `L1_hom_cert` (**`9.0 B`** aktiv): **`96 %` OOD-Survival** (`0.9005`) vs. Deep-MLP (`41 %`); `int16`-Bug in `0.0014 s` widerlegt, Fix formal **`PROVED`** |
| **6. Track A: Bilderkennung & Pfad-Topologie** | [06 — Track A: Bilderkennung](wiki/06_Track_A_Bilderkennung.md) | Exp. 19 | `digits_8x8`: MLPs gewinnen (`85.0 %` OOD vs. `34.5 %` ProveNet); `topo_reach`: **`21.0 B`** Wellen-ROM skaliert **`100.0 %` (`6×6 -> 14×14`)** & ist **`PROVED`** |
| **7. Track C: Bit-Parallele NP-Graphen** | [07 — Track C: NP-Graphen](wiki/07_Track_C_NP_Graphen.md) | Exp. 20 | `Max-Cut` **`6.0 B`** (`7-Way` SIMD): **`0.8661`** @ `N=160` > `PI-GNN 2756 B` (`0.7928`); `MIS` **`3.0 B`** (`16-Way`), **5 Theoreme `PROVED`** |
| **8. Architektur-Hebel & Multi-ROMs** | [08 — Architektur-Hebel](wiki/08_Architektur_Hebel_und_MultiROM.md) | Exp. 21 | **Lanes vs. Layer**; `L1_op` beste Reaktivität (`0.6140` OOD); **`L3_mod` (`72 B` Multi-ROM) `100 %` `tmaze_mem` & `~2×` `blind_vel` (`PROVED` in `5.7 ms`)** |
| **9. CEGIS & Multi-ROM-Sezierung** | [09 — CEGIS & Sezierung](wiki/09_CEGIS_und_MultiROM_Sezierung.md) | Exp. 22 | **CEGIS** heilt `MIS`-Skalenfalle (**`3.0 B` `PROVED @ Gen 44`**, `N=160: 0.3941`); `L2_mod` auf **`4.5 B`** geprunt; **`L3_mod`-Hierarchie** kausal bewiesen |
| **10. Hardware-Export (C99 & Verilog)** | [10 — C99 & Verilog Export](wiki/10_Hardware_Export_C_und_Verilog.md) | Exp. 23 | **`0/1000` Abweichungen** unter `gcc -Werror`; **`cartpole_l1_cert` `592 B` Flash** (`9.1×` < Deep-MLP, **`260.8 ns`**) & Verilog (`0 DSPs`) |
| **11. Track D: MDL-Kompression & Latent Space** | [11 — Kompression & Latent](wiki/11_Track_D_Kompression_und_Latent_Space.md) | Exp. 24 | **`7.5 B` ARX = `67.0×` MDL** (`> LZMA`); **`133.5 B` `L2_mod` Kamera-Latent `100 %` OOD / `99 %` `12×12`** vs. CNN (`0 %`), **`PROVED`** |
| **12. End-to-End Visual Servoing (2D)** | [12 — Visual Servoing](wiki/12_End_to_End_Visual_Servoing.md) | Exp. 25 | **`142.5 B` ROM (`9/9 PROVED`, inkl. Lyapunov)**; **`100 %` Capture (ID, Noise, OOD, `12×12`)** vs. CNN/MLP (`0–2 %`); **`2960 B` C99** (`0/100` Fehler) |
| **13. 3D-FCC Topologie & `14-Bit` ISA** | [13 — 3D-FCC & 14-Bit](wiki/13_3D_FCC_Topologie_und_14Bit_ISA.md) | Exp. 26 | **`FCCGrid3D` (`12` Nachbarn) + `14-Bit` ISA**; **`45.5 B` 3D-Welle `100 %` (`4^3..8^3`)**; **`428.75 B` 3D Latent `100 %` OOD/`8^3` (`8/8 PROVED`)**; **`0/60` C99-Fehler** |
| **14. End-to-End 3D Visual Servoing** | [14 — 3D Visual Servoing](wiki/14_3D_FCC_Visual_Servoing.md) | Exp. 27 | **`437.75 B` (`14+12 Bit`, `12/12 PROVED`)**; **`100 %` 3D-Capture (ID, Noise, OOD, `8^3`)** vs. 3D-MLP (`0 %`); **`5328 B` C99** (`0/60` Fehler) |
| **15. Modulares & Hierarchisches CEGIS** | [15 — Modulares CEGIS](wiki/15_Modulares_CEGIS_Synthese.md) | Exp. 28 | **Unrestringierte Synthese aus Zufall**: **`6.0 B` Motor-Servo (`@g5`, $2^{30}$ `PROVED`, `464 B .text`)**, **`4.5 B`/`7.0 B` 2D/3D-Filter**, **`9.0 B` Gate (`@g74`)** $\to$ **`100 %` 2D/3D Capture** |
| **16. Real-Pixel Kamera, C99-DLL & ROS2** | [16 — Kamera, C99 & ROS2](wiki/16_Kamera_Frontend_C99_und_ROS2_Bridge.md) | Exp. 29 | **Laptop-Webcam + Real-Pixel**: **`100 %` Capture** (`Blur/Noise/Grad/Clutter/OOD`) vs. CNN (`0–3.3 %`); **`172.8 µs` C99-DLL (`5788 FPS`, `106.2×`, `4384 B` Flash)**; **ROS2 `20/20` + `10/10` Dead-Man** |
| **17. NetResearch × ProveNet (`K-A`)** | [17 — NetResearch Kopplung K-A](wiki/17_NetResearch_Kopplung_KA_Arm.md) | Exp. 30 | **Blind `side=0 -> side=1`**: **`80.41 %` geübt** (`99.5 %` Ceiling), **`66.35 %` (`92.76 % ±45°`) blind `side=1`** vs. LUT (`20.90 %`); **`4/4 PROVED`** (`65.536` Codes); **`544 B .text` C99 (`0/65.536` Fehler)** |
| **18. NetResearch × ProveNet (`K-B`)** | — | Exp. 31/33–36 | **Capture-Go 5×5 (`OrthGrid2D`, `10.5 B` ROM = `7` Befehle)**: **`100.00 %` bit-exakt** auf `1.747` Train, `554` Test, `4.688` v0, `11.486` v1, `3.980` `uncertain`, `1.370` Ref, **`3.556` `kb_pess_v2` (`|U|≤6`)**, **`14.192` `kb_queries_v2`**, **`10.848` `kb_queries_v3`**, **`11.453` `kb_queries_v4`**, **`4.068` `kb_uncertain_v4`** & **`4.352` `kb_queries_k1`** (`0` Fehler, K1-Schreibkopf `1.000` -> `0.91/0.85` & `-0.26/-0.46` exakt wie wahres Brett); **`4.126` `kb_prob_v3`** (`49.263` Knoten = `313.86×`) & **`4.177` `kb_prob_v4`** (`44.203` Knoten = `265.94×`) via **ROTDD-WMC** (**`0` Fehler @ `1e-8`**, `max_abs_err = 5.000e-10`); **`6/6 PROVED`**; C99 **`496 B .text`** |
| **19. NetResearch × ProveNet (`K-A v1–v3`)** | — | Exp. 32/37/38 | **Selbstlernende Arm-Synthese (`0` Expertenetiketten, `128.000` `R6`-Übergänge)**: `v1a/v1b` **`96.35/98.27 %`** & **`98.22/99.33 %`** ($\hat{M}$ `H=10`; Live **`0.97/0.96`** wahr, **`0.98/0.91`** Netz); **`K-A v2`** auf geschriebenen Codes: `enc` (`26` Patches, Live **`0.98/0.91`**) & `long` (`24` Patches, Live **`0.99/0.91`**); **`K-A v3`** Zeitkontext (`6.105` Codes, `26 cur` + **`16` Konsens-Motion-Patches**, `M_motion` `H=8`: **`93.66/96.48 %`** vs. `cur_only` `93.42/96.36 %`); jeweils **`4/4 PROVED`** & **`544 B .text`** (`0/65.536` C99-Fehler) |
| **20. NetResearch × ProveNet (`K2.1`)** | — | Exp. 39 | **Größenbeschränkte Bit-Entscheidungsbaum-Synthese (`288.000` `K2.0`-Tupel, `b16` & `b8`)**: **`T_tiny_b16`** (`16` innere Knoten, `49 B` Tree-ROM, `94` ROBDD-Knoten): **`92.49 %`** (CV `92.52 %`, LUT `94.02 %`); **`T_small_b16`** (`32` Knoten, `97 B`, `255` ROBDD): **`93.18 %`** (CV `93.18 %`); **`T_tiny_b8`** (`16` Knoten, `49 B`, `49` ROBDD): **`91.71 %`** (`0.10 %-Pkt` unter LUT `91.82 %`); **`T_small_b8`** (`32` Knoten, `97 B`, `60` ROBDD): **`91.79 %`** (`0.03 %-Pkt` unter LUT); jeweils **`4/4 PROVED`** über alle `65.536` Codes (inkl. `0 %` Bit-Träger-Invarianz für ungenutzte Bits / `b8`-Oberbyte `8..15`) & **`480 B .text`** (`0/65.536` C99-Fehler) |

Weitere Basis-Dokumente: [SPEC.md](wiki/SPEC.md) · [DECISIONS.md](wiki/DECISIONS.md) · [LAB_LOG.md](wiki/LAB_LOG.md) · [RESEARCH_ROADMAP.md](wiki/RESEARCH_ROADMAP.md)

---

## Projektstruktur

```text
ProveNet/
├── README.md                  # Projekt-Übersicht & Schnellstart
├── pyproject.toml             # Paket- & Testkonfiguration
├── wiki/
│   ├── Home.md                # Thematisches Wiki-Portal
│   ├── 01_Architektur_und_Oekosystem.md
│   ├── 02_Berechnung_Gedaechtnis_Sezierung.md
│   ├── 03_CoEvolution_und_Brettspiele.md
│   ├── 04_Formale_Verifikation.md
│   ├── 05_Track_B_Roboter_Steuerung.md
│   ├── 06_Track_A_Bilderkennung.md
│   ├── 07_Track_C_NP_Graphen.md
│   ├── 08_Architektur_Hebel_und_MultiROM.md
│   ├── 09_CEGIS_und_MultiROM_Sezierung.md
│   ├── 10_Hardware_Export_C_und_Verilog.md
│   ├── 11_Track_D_Kompression_und_Latent_Space.md
│   ├── 12_End_to_End_Visual_Servoing.md
│   ├── 13_3D_FCC_Topologie_und_14Bit_ISA.md
│   ├── 14_3D_FCC_Visual_Servoing.md
│   ├── 15_Modulares_CEGIS_Synthese.md
│   ├── 16_Kamera_Frontend_C99_und_ROS2_Bridge.md
│   ├── 17_NetResearch_Kopplung_KA_Arm.md
│   ├── images/                # Publikations-Plots, Kymographen & Duell-GIFs
│   ├── SPEC.md / DECISIONS.md / LAB_LOG.md / RESEARCH_ROADMAP.md / RESEARCH_LOG.md
├── src/
│   ├── topology.py            # Ring1D, HexGrid2D (Odd-r Torus), OrthGrid2D (4-Nachbarn), FCCGrid3D, BatchedTopology
│   ├── isa.py                 # 12-Bit Zero-Immediate-ISA (16 totale Opcodes, ALU)
│   ├── stack.py               # Vertikale Kopplung L0..L_{K-1}, PC/MOD, Harvester
│   ├── env.py                 # Konservative Realitäts-Ebene R(x) & Energy-Clocking
│   ├── physics_eval.py        # Edge-of-Chaos & Solitonen-Evaluator (Richtung B)
│   ├── ladder_tasks.py        # Generalisierungs-Leiter & Lexicase Selection
│   ├── continuous_tasks.py    # Kontinuierliche 8-Bit-Signale & Epsilon-Lexicase
│   ├── mini_world.py          # Agentenzentrierte Mini-Welt (forage, obstacles, tmaze_mem)
│   ├── board_games.py         # Brettspiele (tictactoe, breakthrough5, capture_go5, checkers6)
│   ├── coevolution.py         # Symmetrische Self-Play-Arena, HoF, Elo & Blondie24-Suche
│   ├── dissect.py             # Ablation, exaktes Befehls-Pruning & Tick-Trace
│   ├── prove.py               # Symbolischer AIG-Compiler & 4-Tier-Beweiser (inkl. ROBDD)
│   ├── cegis.py               # Counterexample-Guided Evolutionary Synthesis (MIS & Multi-ROM)
│   ├── cegis_modular.py       # Modulares & Hierarchisches CEGIS (Motor, 2D/3D Filter & Gate)
│   ├── camera_frontend.py     # Real-Pixel Hex-Retina Frontend (Motion/Bright/Color + Benchmark)
│   ├── realtime_c99.py        # Bare-Metal C99 Live-DLL Engine & Bit-Exaktheits-Prüfung
│   ├── ros2_bridge.py         # ROS2 Camera -> Twist Bridge mit Dead-Man-Safety
│   ├── raspclaws_client.py    # Direkter RaspClaws TCP-10223/ZMQ-5555 Client & Eye-in-Hand Servo
│   ├── room_map.py            # Ziele 3 & 4: Latent-Space Raumkarte, Persistenz, Relokalisation & Wellenpfad
│   ├── object_discovery.py    # 24B ProveNet-CC-Segmentierer & unüberwachte Objekt-Klassenbildung (ART + Schlaf)
│   ├── netresearch_ka.py      # Exp. 30: NetResearch K-A Synthesizer, 12-Bit Ring1D(4)-Compiler & Beweiser
│   ├── netresearch_ka_v1.py   # Exp. 32: NetResearch K-A v1 Modellbasierte Erfahrungssynthese (0 Expertenlabels)
│   ├── netresearch_kb.py      # Exp. 31: NetResearch K-B Capture-Go 5x5 Kernel (10.5 B ROM, 6/6 PROVED, C99)
│   ├── export.py              # Bare-Metal C99 & Verilog-2001 Exporter + GCC Benchmarks
│   ├── robot_control.py       # Track B: CartPole-Physik, LQR/MLP/RNN & Evolution
│   ├── vision_tasks.py        # Track A: digits_8x8, topo_reach & NumPy-CNN/MLP-Backprop
│   ├── graph_np.py            # Track C: 3-reg. Graphen, Max-Cut/MIS SIMD & PI-GNN
│   ├── compression_tasks.py   # Track D: MDL-Kompression & Visueller Kamera-Latent-Encoder
│   ├── visual_servo.py        # End-to-End 2D Visual Servoing (Kamera -> Latent -> Motor)
│   ├── fcc_tasks.py           # 3D-FCC Topologie (12 Nachbarn), 14-Bit ISA & 3D Latent Encoder
│   ├── visual_servo_3d.py     # End-to-End 3D Visual Servoing (3D Voxel -> Latent -> 4-Achs Motor)
│   ├── gui.py                 # Observer-GUI für Ökosystem & Physik-Genome
│   ├── control_gui.py         # Interaktive Track-B CartPole-Duell-GUI
│   ├── vision_gui.py          # Interaktive Track-A Vision- & Topologie-Wellen-GUI
│   ├── graph_gui.py           # Interaktive Track-C NP-Graphen-Relaxations-GUI
│   └── webcam_servo_gui.py    # Interaktive Laptop-Webcam Hexapod-Servo Live-GUI
├── exports/                   # Generierte C99-, Verilog-2001- & Testbench-Kernels (Exp. 23–32)
├── tests/                     # Automatisierte Pytest-Suite (32 Testmodule, 144 Tests)
└── experiments/               # Reproduzierbare Evolutions-, Sezier-, Beweis- & Plot-Skripte
    ├── brains/                # Gespeicherte & geprunte JSON-Gehirne + Wahrheitstabellen (Exp. 4–39)
    └── genomes/               # Physik-Genome (Exp. 1–3)
```

---

## Setup, Tests & Interaktive GUIs

```powershell
# 1. Virtuelle Umgebung (mit System-NumPy) einrichten & Paket installieren
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Vollständige Testsuite ausführen
.\.venv\Scripts\python.exe -m pytest -v

# 3. Interaktive Live-GUIs starten:
.\.venv\Scripts\python.exe -m src.gui          # Zell-Ökosystem & Physik-Genome
.\.venv\Scripts\python.exe src/control_gui.py  # Track B: CartPole (ProveNet 9 B vs. MLP)
.\.venv\Scripts\python.exe src/vision_gui.py   # Track A: Hex-Pfad-Welle & 8x8 Ziffern
.\.venv\Scripts\python.exe src/graph_gui.py    # Track C: Max-Cut & MIS SIMD-Relaxation
.\.venv\Scripts\python.exe src/webcam_servo_gui.py # Exp. 29: Laptop-Webcam + Virtueller Hexapod
.\.venv\Scripts\python.exe src/webcam_servo_gui.py --raspclaws 192.168.2.126 # Direkt am RaspClaws (TCP/ZMQ)

# 4. Zentrale Experiment-Suites reproduzieren:
.\.venv\Scripts\python.exe experiments/prove_champions.py          # Exp. 17: Alle Champion-Beweise
.\.venv\Scripts\python.exe experiments/certify_and_plot_control.py # Exp. 18: Track B ROBDD-Zertifizierung & Plots
.\.venv\Scripts\python.exe experiments/certify_and_plot_vision.py  # Exp. 19: Track A Zertifizierung & Plots
.\.venv\Scripts\python.exe experiments/certify_and_plot_graph_np.py# Exp. 20: Track C Zertifizierung & Plots
.\.venv\Scripts\python.exe experiments/study_architecture_levers.py # Exp. 21: L1..L3, Bootstrap & Multi-ROM
.\.venv\Scripts\python.exe experiments/plot_architecture_levers.py  # Exp. 21: Architektur-Vergleichsgrafik
.\.venv\Scripts\python.exe experiments/run_cegis_and_dissect.py     # Exp. 22: CEGIS & Multi-ROM-Sezierung
.\.venv\Scripts\python.exe experiments/plot_cegis_and_dissect.py    # Exp. 22: CEGIS-/Sezier-Grafik
.\.venv\Scripts\python.exe experiments/export_and_benchmark_hw.py  # Exp. 23: C99/Verilog Export & GCC-Bench
.\.venv\Scripts\python.exe experiments/plot_hw_export.py           # Exp. 23: Hardware-Export-Grafik
.\.venv\Scripts\python.exe experiments/run_compression_and_latent.py  # Exp. 24: Track D MDL & Latent
.\.venv\Scripts\python.exe experiments/plot_compression_and_latent.py # Exp. 24: Track D Plot & GIF
.\.venv\Scripts\python.exe experiments/run_visual_servo.py          # Exp. 25: End-to-End Visual Servoing
.\.venv\Scripts\python.exe experiments/plot_visual_servo.py         # Exp. 25: Visual-Servo Plot & Duell-GIF
.\.venv\Scripts\python.exe experiments/run_fcc3d.py                 # Exp. 26: 3D-FCC Topologie & 14-Bit ISA
.\.venv\Scripts\python.exe experiments/plot_fcc3d.py                # Exp. 26: 3D-FCC Plot & 3D-Wellen-GIF
.\.venv\Scripts\python.exe experiments/run_visual_servo_3d.py       # Exp. 27: 3D-FCC End-to-End Visual Servoing
.\.venv\Scripts\python.exe experiments/plot_visual_servo_3d.py      # Exp. 27: 3D-Servo Plot & 3D-Duell-GIF
.\.venv\Scripts\python.exe experiments/run_cegis_modular.py         # Exp. 28: Modulares & Hierarchisches CEGIS
.\.venv\Scripts\python.exe experiments/plot_cegis_modular.py        # Exp. 28: CEGIS Auswertungsgrafik
.\.venv\Scripts\python.exe experiments/run_camera_servo.py          # Exp. 29: Real-Pixel, C99-DLL & ROS2-Bridge
.\.venv\Scripts\python.exe experiments/plot_camera_servo.py         # Exp. 29: Real-Pixel Plot & Hexapod-GIF
.\.venv\Scripts\python.exe experiments/run_netresearch_ka.py        # Exp. 30: NetResearch K-A (Blind side=0->1)
.\.venv\Scripts\python.exe experiments/plot_netresearch_ka.py       # Exp. 30: K-A Auswertungs- & Beweisgrafik
.\.venv\Scripts\python.exe experiments/run_netresearch_kb.py        # Exp. 31: NetResearch K-B (Capture-Go 5x5)
.\.venv\Scripts\python.exe experiments/plot_netresearch_kb.py       # Exp. 31: K-B Auswertungs- & Beweisgrafik
.\.venv\Scripts\python.exe experiments/run_netresearch_ka_v1.py     # Exp. 32: NetResearch K-A v1 (0 Expertenlabels)
.\.venv\Scripts\python.exe experiments/run_netresearch_kb_v1.py     # Exp. 32b: NetResearch K-B v1 (11.486 Queries + uncertain)
.\.venv\Scripts\python.exe experiments/run_netresearch_kb_v2.py     # Exp. 33: NetResearch K-B v2 (3.556 pess + 14.192 Queries)
.\.venv\Scripts\python.exe experiments/plot_netresearch_ka_v1.py    # Exp. 32: K-A v1 Auswertungs- & Beweisgrafik
.\.venv\Scripts\python.exe experiments/generate_wiki_visuals.py     # Wiki-Übersichtsgrafiken
```
