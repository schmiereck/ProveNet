# 04 — Symbolischer Bitvektor-Compiler & Formaler Beweiser (`src/prove.py`)

[<- Zurück zur Wiki-Startseite](Home.md) | [RESEARCH_LOG.md (Exp. 17–19)](RESEARCH_LOG.md#20-experiment-17-2026-11-29--symbolischer-bitvektor-compiler--formaler-beweiser-srcprovepy)

---

## 1. Architektur des 4-Tier-Beweisers (`0` externe Abhängigkeiten)

Weil ProveNet streng der **Single-Top-ROM-Invariante** folgt, lässt sich jedes ein- oder mehrschichtige Zellnetz über beliebige Zeitschritte hinweg **bitgenau in einen And-Inverter-Graphen (AIG)** ausrollen (`unroll_stack_symbolic`) — inklusive symbolischer `16`-Bit-Barrel-Shifter, dynamischer `(mod, pc)`-Multiplexer, Multiset-Summenvergleich (`bv_sums_slt`) und vollständigem `L1 -> L0`-Befehlsdecoder.

```mermaid
flowchart TD
    PROP["Sicherheits-/Logik-Theorem (~prop -> bad_lit)"] --> AIG["Strukturell gehashter AIG + 2-Ebenen-Kürzung"]
    AIG --> T1{"Tier 1: Konstante (CONST_FALSE/TRUE)?"}
    T1 -->|"Ja (0 Vars)"| RES1["PROVED / REFUTED (0.0000 s)"]
    T1 -->|"Nein"| COI["Cone of Influence (vars k, gates g)"]
    COI -->|"k <= 20"| T2["Tier 2: Bit-paralleler uint64 Sweep (alle 2^k Belegungen)"]
    COI -->|"k > 20"| T25["Tier 2.5: Exakter ROBDD (verschränktes Bit-Slice-Ordering)"]
    T25 -->|"<= 200k Knoten"| RES25["PROVED / REFUTED + verifizierter Zeuge"]
    T25 -->|"> 200k Knoten"| T3["Tier 3: Tseitin-CNF + 2-Watched-Literal-DPLL"]
    T2 --> RES25
    T3 --> RES3["PROVED / REFUTED / UNKNOWN"]
```

- **Tier 2.5 (`_solve_robdd`, ergänzt in Exp. 18):** Sortiert Eingabevariablen im verschränkten LSB-zuerst Bit-Slice-Ordering (`_parse_bit_index`: `ex[0], xd[0], th[0], thd[0], ex[1], ...`). Dadurch bleiben Ripple-Carry-Addierer-Breiten $O(1)$, und `40`-Bit-Arithmetikbeweise über **$2^{40} \approx 1.1 \times 10^{12}$ Zustände** laufen in **`0.16 s`** statt im DPLL-Conflict-Budget zu scheitern.
- **Null Blindvertrauen (`_verify_witness`):** Jede Widerlegung (`REFUTED`) durchläuft eine direkte Gatter-für-Gatter-Verifikation des Gegenbeispiels und lässt sich im `LayerStack` sofort nachsimulieren.

---

## 2. Gesamt-Matrix aller formal bewiesenen & widerlegten Theoreme (Exp. 17–19)

| Suite / Experiment | Theorem / Invariante | Status | Solver-Tier | Kegel (`Vars / Gates`) | Laufzeit | Befund / Gegenbeispiel |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **Exp. 17 (1a/1b)** | `Harvester L2->L0 == 0xFFF0` ($t=16, 17$, $2^{128}$ Zust.) | **`PROVED`** | `tier1_aig_const` | `0 / 0` | `0.0000 s` | Vollständig algebraisch bewiesen |
| **Exp. 17 (2)** | `Breakthrough5 L1` Capture-First ($\ge 2^{576}$ Zust.) | **`PROVED`** | `tier3_dpll` | `50 / 64` | `0.0003 s` | Jeder Schlagzug dominiert jeden ruhigen Zug |
| **Exp. 17 (3a/3b)** | `T-Maze` Cue-Bifurkation & Closed-Loop (`sr=6`) | **`PROVED`** | `tier1_aig_const` | `0 / 0` | `0.0000 s` | `cue=1 -> (1,1)`, `cue=255 -> (1,7)` exakt |
| **Exp. 17 (3c)** | `T-Maze` Korridor-Transfer `sr=4, 8, 10` | **`REFUTED`** | `tier1 / tier2` | `0–1 / 0` | `0.0001 s` | Fail bei `sr=4, 8, 10` exakt identifiziert |
| **Exp. 17 (4a/4b)** | `sum2_eq` Exaktheit & Kommutativität | **`REFUTED`** | `tier2_bitparallel` | `13 / 338–567` | `0.0010 s` | Gegenbeispiel `(8, 8, T=8) -> pred=1` |
| **Exp. 17 (5a)** | `Exp 14 Dame L1_hom_zero_signed` Monotonie | **`REFUTED`** | `tier2_bitparallel` | `8 / 1914–1931` | `0.0035 s` | Belegt Fehlen reiner Materialmonotonie |
| **Exp. 17 (5c)** | **`Exp 15 Blondie24` Universal ($5^{18} = 3.81\cdot 10^{12}$ Bretter)** | **`PROVED`** | **`tier1_aig_const`** | **`0 / 0`** | **`0.0000 s`** | **`V(Dame@2,2) > V(Stein@2,2)` universell!** |
| **Exp. 17 (5d)** | `Exp 16 Breakthrough5 L2->L0` (`3^22` Restbretter) | **`PROVED`** | `tier2_bitparallel` | `5 / 15` | `0.0002 s` | Wild evolvierter `L2->L0`-Stapel schlag-dominant |
| **Exp. 18 (Bug)** | `CartPole L1_hom` (evo, `7.5 B`) Thm 1 & 2 | **`REFUTED`** | `tier2_bitparallel` | `—` | **`0.0014 s`** | **`int16`-Wraparound `@ (511, 511, 1279, 1279) -> -15.0 N`** |
| **Exp. 18 (Fix 1)** | **`CartPole L1_hom_cert` (`9.0 B`) Rechts-Kipp-Schub ($2^{40}$)** | **`PROVED`** | **`tier2_5_robdd`** | **`40 / 710`** | **`0.1603 s`** | **Garantiert $F > 0$ für alle $\theta,\dot{\theta}\in[256..1720]$** |
| **Exp. 18 (Fix 2)** | **`CartPole L1_hom_cert` (`9.0 B`) Links-Kipp-Schub ($2^{40}$)** | **`PROVED`** | **`tier2_5_robdd`** | **`40 / 896`** | **`0.1643 s`** | **Garantiert $F < 0$ für alle $\theta,\dot{\theta}\in[-1720..-256]$** |
| **Exp. 18 (Fix 3)** | `CartPole L1_hom_cert` Ursprungs-Gleichgewicht | **`PROVED`** | `tier1_aig_const` | `0 / 0` | `0.0000 s` | `(0,0,0,0) -> +0.000 N (raw=0)` |
| **Exp. 19 (Thm 1)** | **`topo_reach L1_hom_cert` (`21.0 B`) Barrier Cut ($2^{10}$ Netze)** | **`PROVED`** | **`tier1_aig_const`** | **`0 / 0`** | **`0.0000 s`** | **Sperrwand `r=2` verhindert falschen Ziel-Treffer** |
| **Exp. 19 (Thm 2)** | **`topo_reach L1_hom_cert` (`21.0 B`) Path Completeness ($2^{11}$)** | **`PROVED`** | **`tier1_aig_const`** | **`0 / 0`** | **`0.0000 s`** | **Ziel feuert unter allen `2048` Störmustern** |
| **Exp. 19 (Thm 3)** | `topo_reach L1_hom_cert` (`21.0 B`) Source-Free Quietness ($2^{16}$) | **`PROVED`** | `tier1_aig_const` | `0 / 0` | `0.0000 s` | **Ohne Quelle bleibt Ausgang stets `0`** |
| **Exp. 20 (MC-1..3)** | **`Max-Cut L1_hom_cert` (`6.0 B`, 7-Way Anti-Majority & $\mathbb{Z}_2$)** | **`PROVED`** | **`tier2_5_robdd` / `tier1`** | **`21 / —`** | **`0.0004 s`** | **Über alle $2^{21}$ Nachbarzustände universell für $N \ge 4$ (`L1_hom` evo `REFUTED`)** |
| **Exp. 20 (MIS-1..2)** | **`MIS L1_hom_cert` (`3.0 B`, 16-Way Konfliktfrei & Maximal)** | **`PROVED`** | **`tier2_5_robdd` / `tier1`** | **`48 / —`** | **`0.0002 s`** | **Über alle $2^{48}$ Lane-Zustände universell (`L1_hom` 1W-Abkürzung `REFUTED`)** |
| **Exp. 21 (`L2_op_boot`)** | **`L2_op_boot` (`24 B` Single-Top-ROM + Bootstrap, CartPole)** | **`PROVED` (`Origin0=PROVED`)** | **`tier2_5_robdd`** | **`64 / 107`** | **`0.0067 s`** | **Bootstrap hält `L=2` beweisbar (`L3_op_boot`: Thm 1 `REFUTED`, `93` Gatter)** |
| **Exp. 21 (`L2_mod`, `L3_mod`)** | **Modulative Multi-ROMs (`48 B` / `72 B`, CartPole, `ticks=5`)** | **`PROVED` (`Origin0=REFUTED`)** | **`tier2_5_robdd`** | **`64 / 107–109`** | **`0.0043–0.0057 s`** | **Kein ROBDD-Blowup trotz 3 eigener Layer-ROMs + `o % 2`-Modulation** |
| **Exp. 22 (MIS CEGIS)** | **`MIS CEGIS-Evo` (`3.0 B`, `2W`, Gen 44, $2^{48}$)** | **`PROVED` (MIS-1 & MIS-2)** | **`tier2_5_robdd` / `tier1`** | **`48 / —`** | **`<= 0.001 s`** | **Beweis-Feedback (`11` ROBDD-Gegenbeispiele) beseitigt Skalenfalle (`0.000 -> 0.3941` @ `N=160`)** |
| **Exp. 22 (`L2_mod` CEGIS)** | **`CEGIS L2_mod` Pruned (`4.5 B`, `3W [2, 1]`, `ticks=5`)** | **`PROVED` (`Thm1/2` + `Origin0`)** | **`tier2_5_robdd` + `tier1`** | **`22 / 37`** | **`0.0003 s`** | **Vollständiges 3-Theorem-Zertifikat trotz `L1->L0` Modul-Umschaltung erhalten** |
| **Exp. 24 (Track D ARX)** | **`ARX-Prädiktor` (`7.5 B`, `Ring1D(2)`, $2^{32}$ Paare)** | **`PROVED`** | **`tier1_aig_const`** | **`0 / 0`** | **`0.0000 s`** | **Bit-exakt $(\text{rol}_1(x_t)+x_t)\oplus x_{t-1}$ $\to$ `67.0×` MDL** |
| **Exp. 24 (Track D Latent)** | **`L2_mod_latent_cert` (`133.5 B`, Noise-Reject & 4 Klassen)** | **`PROVED` (`5/5` Thms)** | **`tier1_aig_const`** | **`0 / 0`** | **`0.0000 s`** | **Beweist Rausch-Auslöschung & exakte `(r,c)`-Pose über alle `256` Koordinaten** |
| **Exp. 25 (Visual Servo)** | **`L2_mod + L1_hom` (`142.5 B`, Signum + Lyapunov)** | **`PROVED` (`9/9` Thms)** | **`robdd / bitpar / aig`** | **`32 / 97`** | **`0.0028 s`** | **Beweist $2^{32}$ 3-Wege-Signum & strikte 1-Schritt-Lyapunov-Kontraktion** |
| **Exp. 26 (3D-FCC 14-Bit)** | **`fcc_wave` (`45.5 B`) & `L2_mod_fcc` (`428.75 B`)** | **`PROVED` (`13/13` + `8/8`)** | **`tier1_aig_const`** | **`0 / 0`** | **`0.0000 s`** | **Beweist 12-Richtungs-3D-Welle & 7-Klassen-Pose über alle `512` `(x,y,z)`** |
| **Exp. 27 (3D Visual Servo)** | **`L2_mod_fcc` + `L1_hom x4` (`437.75 B`, `14+12 Bit`)** | **`PROVED` (`12/12` Thms)** | **`aig / robdd / bitpar`** | **`32 / 97`** | **`0.0052 s`** | **Beweist 3D-Latent (`8/8`) + 4-Achsen-Signum & Lyapunov (`4/4`) End-to-End** |
| **Exp. 28 (Modular CEGIS)** | **`Motor 6B` + `2D/3D Filter` + `L1/L0 Gate` (aus Zufall)** | **`PROVED` (`2^{30}` + `5/5` + `8/8`)** | **`robdd / bitpar / aig`** | **`32 / 60`** | **`<= 0.003 s`** | **Synthetisiert `6.0 B` Servo (`@g5`), `2D/3D` Filter (`@g7/@g16`) & Gate (`@g74`) ohne Hand-Design** |
| **Exp. 30 (`NetResearch K-A`)** | **`Ring1D(4)` `12-Bit` Arm-Servo (`1104 W`, `1102 Ticks`)** | **`PROVED` (`4/4` Thms)** | **`tier2_bitparallel`** | **`16 / 956–5290`** | **`0.0555 s`** | **Beweist Range (`0..8`), OOV (`0xFFFF->5`), Richtungs-Kontraktion & exakte Geometrie über alle `65.536` `uint16`-Codes** |
