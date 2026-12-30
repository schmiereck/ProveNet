# ProveNet Wiki — Forschungsportal

Willkommen im thematisch gegliederten Wiki von **ProveNet**, einer minimalen, Turing-vollständigen und **100 % totalen** hierarchischen Zellular-Architektur (`12-Bit` Zero-Immediate-ISA, `uint16`-Register, thermodynamische Realitäts-Ebene und eingebauter symbolischer Formal-Beweiser).

---

## System-Übersicht (Single-Top-ROM-Invariante)

```mermaid
flowchart LR
    R["Realität / Umwelt R(x) & Sensoren"] -->|"i_down (uint16)"| L0["Ebene L0 (ALU-Zellen ohne verstecktes ROM)"]
    L0 -->|"o -> i_down"| L1["Oberste ROM-Ebene L_{K-1} (PC/MOD + ROM)"]
    L1 -->|"o -> i_up (12-Bit Opcode)"| L0
    L0 -->|"Aktorik o (Motor / Zug / Klassifikation)"| R
    L1 -.->|"Symbolisches Unrolling"| PROVE["src/prove.py (AIG + Bit-Parallel + ROBDD + DPLL)"]
    PROVE -.->|"PROVED / REFUTED + Gegenbeispiel"| VERDICT["Mathematischer Sicherheits- & Logikbeweis"]
```

---

## Themen-Navigation

| Nr. | Wiki-Seite | Experimente | Kernergebnis & Grafik |
| :---: | :--- | :--- | :--- |
| **01** | [Architektur, Thermodynamik & Emergente Physik](01_Architektur_und_Oekosystem.md) | Baseline, Exp. 1–3 | `~2.5 Mio. Zellen/s`, `223 B/Zelle`, Massenerhaltung (`<= 2.3e-13`), Edge-of-Chaos (`0.9167`) & Wander-Wellen (`ShCorr=0.937`) |
| **02** | [Zelluläre Berechnung, Gedächtnis & Sezierung](02_Berechnung_Gedaechtnis_Sezierung.md) | Exp. 4–10 | `sum2_eq` (`90.0 %`, `JUMP % 8`-Beweis), `T-Maze Embodied Memory` in **7 Wörtern = `10.5 B`** (`83.5 %`), Zelle-6-Transplantation |
| **03** | [Kompetitive Co-Evolution, Brettspiele & *Blondie24*](03_CoEvolution_und_Brettspiele.md) | Exp. 11–16 | **1.5-B** `1`-Opcode-*Blondie24* (`1465.9 Elo` > `AB(d=2)`), **9-B** `L2->L0` *Breakthrough* (`1749.1 Elo`), **3-B** `Capture-First` |
| **04** | [Symbolischer Bitvektor-Compiler & Formaler Beweiser](04_Formale_Verifikation.md) | Exp. 17–19 | **4-Tier-Solver** ohne Drittanbieter-Abhängigkeiten: *Blondie24* ($3.81\times 10^{12}$ Bretter), CartPole ($2^{40}$ Zustände, `0.16 s`) |
| **05** | [Track B: Zertifizierte Roboter-Steuerung (CartPole vs. NN)](05_Track_B_Roboter_Steuerung.md) | Exp. 18 | **`9.0 B` `L1_hom_cert`**: **`96 %` OOD-Survival** (`0.9005`) vs. Deep-MLP `4996 B` (`41 %`), formal **`PROVED` (`tier2_5_robdd`)** |
| **06** | [Track A: Kompakte Bilderkennung & Skalierende Topologie](06_Track_A_Bilderkennung.md) | Exp. 19 | **`21.0 B` Wellen-ROM**: **`100 %` Zero-Shot `6×6 -> 10×10 -> 14×14`** vs. Deep-CNN (`53.0 %`), **`PROVED` (`tier1_aig_const`)** |
| **07** | [Track C: Bit-Parallele NP-Graphen (`Max-Cut` & `MIS`)](07_Track_C_NP_Graphen.md) | Exp. 20 | **`6.0 B` `7-Way` Max-Cut (`0.8661` @ `N=160`)** > `PI-GNN 2.8 KB` (`0.7928`); **`3.0 B` `16-Way` MIS**, alle **`PROVED`** ($2^{21}$/$2^{48}$) |
| **08** | [Architektur-Hebel: Layer-Tiefe `L1..L3`, Bootstrap & Multi-ROMs](08_Architektur_Hebel_und_MultiROM.md) | Exp. 21 | **Lanes vs. Layer**; `L1_op` beste Reaktivität (`0.6140` OOD); **`L3_mod` (`72 B` Multi-ROM) `100 %` `tmaze_mem` & `~2×` `blind_vel` (`PROVED` in `5.7 ms`)** |
| **09** | [CEGIS & Multi-ROM-Sezierung: Beweisgeführte Synthese](09_CEGIS_und_MultiROM_Sezierung.md) | Exp. 22 | **CEGIS** durchbricht `MIS`-Skalenfalle (**`3.0 B` `PROVED @ Gen 44`**, `N=160: 0.3941`); `L2_mod` auf **`4.5 B`** geprunt; **`L3_mod`-Hierarchie** kausal bewiesen |
| **10** | [Bare-Metal Hardware-Export: C99 & Verilog-2001](10_Hardware_Export_C_und_Verilog.md) | Exp. 23 | **`0/1000` Bit-Abweichungen** (`gcc -Werror`); **`cartpole_l1_cert` `592 B` Flash** (`9.1×` < Deep-MLP, **`260.8 ns`**) & Verilog mit `0 DSPs` |
| **11** | [Track D: MDL-Kompression & Visueller Latent Space](11_Track_D_Kompression_und_Latent_Space.md) | Exp. 24 | **`7.5 B` ARX = `30.5 B` MDL (`67.0×` > `LZMA`)**; **`133.5 B` `L2_mod` Latent Encoder `100 %` OOD/`99 %` `12×12`** vs. CNN (`0 %` OOD), **`PROVED`** |
| **12** | [End-to-End Visual Servoing (Kamera $\to$ Latent $\to$ Motor)](12_End_to_End_Visual_Servoing.md) | Exp. 25 | **`142.5 B` ROM (`9/9 PROVED`, inkl. Lyapunov)**; **`100 %` Capture in ID, Noise, OOD & `12×12`** vs. CNN/MLP (`0–2 %` OOD); **`2960 B` E2E C99** (`0/100` Fehler) |
| **13** | [3D-FCC Topologie (`12` Nachbarn) & `14-Bit` ISA](13_3D_FCC_Topologie_und_14Bit_ISA.md) | Exp. 26 | **`FCCGrid3D` + `14-Bit` ISA**; **`45.5 B` 3D-Welle (`100 %` `4^3..8^3`)**; **`428.75 B` 3D Latent `100 %` OOD/`8^3` (`8/8 PROVED`)** vs. 3D-MLP (`1.9 %`); **`0/60` C99-Fehler** |
| **14** | [3D-FCC Visual Servoing (3D-Kamera $\to$ 4-Achs Motor)](14_3D_FCC_Visual_Servoing.md) | Exp. 27 | **`437.75 B` Hybrid (`14+12 Bit`, `12/12 PROVED`)**; **`100 %` 3D-Capture (`ID, Noise-4, OOD-Oktanten, 8^3`)** vs. 3D-MLP (`0 %`); **`5328 B` C99** (`0/60` Fehler) |
| **15** | [Modulares & Hierarchisches CEGIS (Motor, Filter & Gate)](15_Modulares_CEGIS_Synthese.md) | Exp. 28 | **Unrestringierte Synthese aus Zufall**: **`6.0 B` Motor-Servo (`@g5`, $2^{30}$ `PROVED`, `464 B .text`)**, **`4.5 B`/`7.0 B` 2D/3D-Filter**, **`9.0 B` Gate (`@g74`)** $\to$ **`100 %` 2D & 3D Capture** (`5/5` + `8/8` `PROVED`) |
| **16** | [Real-Pixel Kamera-Frontend, C99 Live-DLL & ROS2-Bridge](16_Kamera_Frontend_C99_und_ROS2_Bridge.md) | Exp. 29 | **Laptop-Webcam + Real-Pixel**: **`100 %` Capture** über alle `5` Stör-Regimes (`Blur, Noise, Gradient, Clutter, OOD Dark`) vs. CNN (`0–3.3 %`); **`172.8 µs` C99-DLL (`5788 FPS`, `106.2×`, `4384 B` Flash, `0/64` Fehler)**; **`20/20` ROS2 + `10/10` Dead-Man** |
| **17** | [NetResearch × ProveNet Kopplung Stufe A (`K-A`: 12-Bit Arm-Servo)](17_NetResearch_Kopplung_KA_Arm.md) | Exp. 30 | **Blind `side=0 -> side=1`**: **`80.41 %` geübt** (`99.5 %` Ceiling), **`66.35 %` (`92.76 % ±45°`) blind `side=1`** vs. LUT (`20.90 %`); **`4/4 PROVED`** über `65.536` Codes (`55.5 ms`); **`544 B .text` C99 (`0/65.536` Fehler)** + `65.536`-CSV |
| **18** | [Architektur-Notiz: Kompass-minus-Veto („Nicht!“-Steuerung)](18_Kompass_und_Veto_Architektur.md) | HexaPush L1/L2 | **Zweipfad-Steuerung (`Go - NoGo`)**: Breiter Fern-Kompass + aufgabenunabhängiger Freiraum-/Knöchel-Inhibitor $V_{\text{Nicht}}(a)$, gerichtete Veto-Bits (`code_v1`) & beweisbare Verbotsmasken |
| **19** | [Architektur-Notiz: Hierarchische Zeitskalen & Experten](19_Hierarchische_Zeitskalen_und_Experten.md) | System `E3→E0` (`SPEC v0.3.0`) | **Entkoppelte Planungs-Zeitskalen** (H-JEPA-Kritik): Aufgabenunabhängige Raumkarte (`E3a`, `3×3`/`2×2`-Kovarianz), **austauschbare Auftrags-Experten (`E3b`, `subgoal_v1`)**, Kompass (`E2`), Veto (`E1`) & Schild (`E0`) |
| **20** | [Architektur-Notiz: Roboter-Sprache & Auftragsebene](20_Roboter_Sprache_und_Auftragsebene.md) | Stufe 1–4 (`robot_v5`), Schritt 5 Plan | **Befehle statt fester Aufgaben**: Parser → Auflöser → `order_v1` → Skills (`ppo_e6_s0 + t2_r2`, `evC@0`, `TurnVO`) → Prüfer über `E3a`/`E0`; Grundlage: [Sprachkonzept](roboter_sprache_konzept.md) |
| **21** | [Forschungsrichtung: Doppelspur, 16-Objekt-Karte & Aktions-JEPA](21_Offene_Objektkarte_JEPA_und_Doppelspur.md) | Ausblick Etappe 6 (`[I]`) | **Dual-Track (Stabil + Schlau parallel)**, generische **`16`-Objekt-Slots** `(obj, dx, dy, radius, z)` für unbekannte Hindernisse & **Aktions-JEPA im Wach-/Schlaf-Zyklus** |

---

## Basis-Dokumentation & Roh-Logs

- [SPEC.md](SPEC.md) — Formale Architektur-Spezifikation (Topologien, 12-/14-Bit-ISA, Stacking, Realitäts-Ebene)
- [DECISIONS.md](DECISIONS.md) — Verbindliche Implementierungsentscheidungen & Randfälle
- [LAB_LOG.md](LAB_LOG.md) — Frühe Labor-Messreihen, horizontale Übernahme & CPU/RAM-Skalierungsbenchmark
- [RESEARCH_ROADMAP.md](RESEARCH_ROADMAP.md) — Entflechtung der Forschungsrichtungen (Zell-Gehirn, Universen-Suche, Ökosystem)
- [RESEARCH_LOG.md](RESEARCH_LOG.md) — Vollständiges, reproduzierbares Forschungs-Logbuch (**Experimente 1–30**)
