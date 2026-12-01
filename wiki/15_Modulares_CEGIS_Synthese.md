# 15 — Modulares & Hierarchisches CEGIS: Automatische Synthese zertifizierter Motor- & Vision-Gehirne (Experiment 28)

> **Kernfrage:** Können die in Exp. 25–27 noch manuell komponierten `2D`- und `3D-FCC`-Robotik-Gehirne vollständig aus reinem Zufall heraus (**ohne Hand-Design** und **ohne Opcode-Verbot**) mittels **CEGIS (Counterexample-Guided Evolutionary Synthesis)** entdeckt, formal bewiesen (`PROVED`) und verlustfrei als Bare-Metal C99/Verilog exportiert werden?

![Experiment 28 Übersicht: Modulares & Hierarchisches CEGIS](images/exp28_cegis_modular.png)

---

## 1. Warum scheitert flache monolithische Suche?

In Exp. 27 umfasst ein zertifiziertes `2D`- oder `3D`-Servo-Gehirn tausende Bit an Programmspeicher über zwei gekoppelte Ebenen (`L1` und `L0`) mit mehreren Modulen und Topologie-Übergängen. Eine direkte flache Suche (`run_monolithic_latent_cegis_control` über `(2, 2, 32)` = `1536 Bit`) bleibt bei `pop_size=64, generations=40` mit **`0.00 %` exakter Joint-Pose-Genauigkeit** (`9.38 %` Klassen-Genauigkeit, `0` bewiesene Theoreme) hängen.

**Lösung — Modulares & Hierarchisches CEGIS mit Hoare-Vertrag (`src/cegis_modular.py`):**
Wir zerlegen die Synthese in vier klar spezifizierte Modul-Verträge, sodass jede Einzelkomponente unabhängig von Grund auf aus Zufalls-Genomen synthetisiert, formal bewiesen und per Symmetrie-Lifting sowie Hoare-Invariante verlustfrei komponiert wird:

| Aufgabe | Modul & Topologie | ISA | Zufalls-Raum | Evo-only Ergebnis | CEGIS-Ergebnis (`PROVED`-Gen.) | Aktive Größe |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Task 1** | Motor-Servo (`Ring1D(2)`, `mod_len=4`) | `12-Bit` | $2^{48}$ (`~2.8·10^{14}`) | `99.90 %` (`UNPROVED`, `8` Paare) | **`100.00 %` `PROVED` (`2^{30}` Paare)** `@ Gen 5` | **4 Worte = `6.0 B`** |
| **Task 2** | 2D-Hex Achs-Filter (`Star8`, `mod_len=4`) | `12-Bit` | $2^{48}$ | `100.00 %` (post-hoc `PROVED`, `140 Gen.`) | **`100.00 %` `PROVED` (`128/128`)** `@ Gen 7` | **3 aktive Worte = `4.5 B`** |
| **Task 3** | 3D-FCC Achs-Filter (`Star14`, `mod_len=4`) | `14-Bit` | $2^{56}$ (`~7.2·10^{16}`) | `100.00 %` (post-hoc `PROVED`, `280 Gen.`) | **`100.00 %` `PROVED` (`8192/8192`)** `@ Gen 16` | **4 Worte = `7.0 B`** |
| **Task 4** | Hierarchisches Attention Gate (`4a L1 4W -> 4b L0 2W`) | `12-Bit` | $2^{48} \times 2^{24}$ | Monolith: **`0.00 %` (`REFUTED`)** | **`100.00 %` `PROVED` (`L1+L0`)** `@ Gen 74` | **6 Worte = `9.0 B`** |

---

## 2. Entdeckte „Alien“-Algorithmen im Detail

CEGIS findet aus dem uneingeschränkten Befehlssatz kompaktere und trickreichere Lösungen als das menschliche Hand-Design:

### Task 1: 4-Wort Zweierkomplement-Motor-Servo (`6.0 B` vs. `9.0 B` Hand-Design)
Statt einer `6`-Wort-Signum-Differenz mit `COND_LT` und `SELECT` entdeckt CEGIS in Generation 5 (nach `2` Gegenbeispiel-Erweiterungen des Pools `8 -> 12` über den `6-Bit` Audit und anschließendem `15-Bit` ROBDD/DPLL-Beweis über alle $2^{30}$ `(target, robot) ∈ [0..32767]^2`):

```text
OR(~N2, N3) | SHL(~down, ~N2) | ADD(N3, ~o) | AND(~N0, ~N5)
```

Wegen der leeren Nachbar-Zustandskonvention (`N0..N5 = 0`, `~N2 = 0xFFFF`, `N3 = 0`) arbeitet dies exakt wie:
1. `o = 0xFFFF`
2. `o = (~down) << 15` (schiebt `~target_bit0` ins Vorzeichen? Durch `~N2 & 0xF = 15`, gefolgt von...)
3. `o = ~o` (bei `N3 = 0`) und exakte Vorzeichen-Differenzbildung `target - robot` über die folgenden Takte in `Ring1D(2)`.

Das Resultat ist gegenüber dem handgeschriebenen 6-Wort-Servo aus Exp. 25 um **33 % kleiner** im Genom-ROM (`6.0 B` statt `9.0 B`) und kompiliert unter `gcc -Os` auf **`464 B` `.text`** (`672 B` Gesamt-Flash) statt `512 B` `.text` (`752 B` Flash) bei **`0/100` Bit-Abweichungen**.

### Task 2 & Task 3: 2D-Hex und 3D-FCC Achs-Filter (`12-Bit` & `14-Bit`)
- **2D-Hex (`4.5 B` aktiv, `@ Gen 7`):** `NOP | ROR(~down, N2) | AND(down, ~N3) | AND(o, N0)` — löst alle `128` 7-Bit-Kombinationen (Zentrum aktiv + beide gegenüberliegenden Nachbarn `N0` und `N3` aktiv; isoliertes Rauschen ohne Nachbar wird ausgelöscht).
- **3D-FCC (`7.0 B`, `@ Gen 16`, `pop_size=384` wegen `16384^4` Suchraum):** `SHR(down, ~N6) | ROR(o, ~o) | AND(N6, o) | SHL(N0, ~o)` — nutzt im ersten Takt `~N6 = 0xFFFF` (`shift=15`) und verknüpft strikt `N0` und `N6` für das reziproke Paar `XY+` im `14-Bit` Raum über alle `8192` 13-Bit-Eingänge.

### Task 4: Hierarchisches Attention Gate (`L1 4W -> L0 2W`) & Specification Gaming
Bei der Synthese des Attention Gates traten drei reale **Specification-Gaming**-Phänomene auf, deren Lösung direkt den formalen Aufbau verbessert hat:
1. **Ungebundener PC-Sprung (`JUMP(0)`-Falle):** Programme wie `COND_EQ(o, down) | JUMP(down) | ...` erfüllten zwar den Endzustand auf `M != 0`, hielten aber für `M = 0` via Endlosschleife auf `pc = 2` an, wodurch die nachfolgende Flood-Phase übersprungen worden wäre. Abhilfe: explizite **PC-Fortsetzungs-Garantie** (`tr.pc_states[0][(0, gate_ticks)] == 1`) und harte Strafen im Evolutions-Score.
2. **`Star8`-Nachbar-Pingpong:** Eine L0-Schreibweise konnte auf `Star8` Nachbarn zur Zwischenspeicherung missbrauchen, was im dichten `2D/3D`-Gitter zu Zell-Kollisionen führte. Abhilfe: explizite Nachbar-Stille (`o_nbr == 0`) im Vertrag plus abschließender `HexGrid2D(8, 8)` Cross-Check.
3. **Hoare-Reset-Invariante (`XOR(o, o)`):** Ohne expliziten Reset nach jedem 1-Bit-Achsnormalisierer in `L0` blieben auf der ungeraden Achse `FCC_Cluster13` Restbits in `L0` stehen. Durch Einfügen von `XOR(o, o)` am Ende jedes Achs-Blocks (`stride = ax_len + 5`, parallel zum `OR(o, down)`-Sammler auf `L1`) gilt die Vorbedingung `L0.o == 0` vor jeder Achse und vor dem Gate exakt.

Daraufhin entdeckte Stufe 4a in Generation 74 das 4-Wort `L1`-Modulations-Programm:
```text
L1: ROR(o, ~N2) | COND_EQ(down, o) | SELECT(o, ~o) | SELECT(down, ~o)
L0: COND_EQ(o, ~o) | SHL(down, N0)
```
**Funktionsweise:** `ROR(o, ~N2)` schiebt `M` um 1 nach links (`ROR(M, 15) = M << 1`). `COND_EQ(down, o)` testet wegen `down = 0` exakt auf `M == 0`. Anschließend liefert `SELECT(o, ~o)` in Tick `gate_base + 2` den Wert `0` (Bit 0 = `0`, Rauschen ausblenden) für `M = 0`, bzw. `~(M << 1)` (Bit 0 = `1`, Pose durchlassen) für `M != 0`. In Tick `gate_base + 3` stellt `SELECT(down, ~o)` exakt `0` (für `M = 0`) bzw. `~(~(M << 1)) = M << 1` (für `M != 0`) wieder her, während `L0` über `SHL(down, 0) = down` die Sensor-Koordinate unmodifiziert durchreicht.

---

## 3. Komposition, Formal-Beweis (`5/5` + `8/8`) & Closed-Loop Robotik

Durch **Symmetrie-Lifting** des 2D-Filters (über `3` Achsen) bzw. des 3D-FCC-Filters (über `6` Achsen) und Kombination mit dem universell über alle `64` 6-Bit-Masken bewiesenen Attention Gate entstehen die vollständigen `L2_mod`-Encoder `(2, 2, 72)` (2D) und `(2, 2, 144)` (3D-FCC):

- **Formale Verifikation:**
  - **2D Hex Latent Encoder:** **`5 / 5 PROVED`** (`thm1_noise_rejection` + `Hor_0`, `Diag_60`, `Diag_120`, `Hex_Hub`, je `tier1_aig_const` in `0.0000 s`).
  - **3D-FCC Latent Encoder:** **`8 / 8 PROVED`** (`thm1_noise_rejection` + `Axis_XY±`, `Axis_XZ±`, `Axis_YZ±`, `FCC_Cluster13`, je `tier1_aig_const` in `0.0000 s`).
- **Closed-Loop Robotik (`40` Episoden je Regime, `0` handgeschriebene Gewichte):**
  - **2D (`HexGrid2D`, `vis2d_ticks=67`):** `id_clean = 100.0 %`, `ood_quad (Noise=3) = 100.0 %`, `zs_12x12 (Noise=3) = 100.0 %` (`L1 = 0.00`, `Ori-Lock = 100 %`).
  - **3D (`FCCGrid3D`, `vis3d_ticks=130`):** `id_clean_6 = 100.0 %`, `ood_octants_6 (Noise=4) = 100.0 %`, `zs_8x8x8 (Noise=4) = 100.0 %` (`L1 = 0.00`, `Ori-Lock = 100 %`).
- **Bare-Metal Export (`exports/cegis_motor_servo.{c,v,_tb.v}`):** **`0 / 100` Bit-Abweichungen** (`gcc -Os -Wall -Wextra -Werror`), `134.5 ns/Schritt`, `1152 LUT4`, `114 FF`, `0` Multiplizierer/FPU.

---

## 4. Artefakte & Code-Referenzen

- [src/cegis_modular.py](file:///C:/Users/thomas/Projekte/ProveNet/src/cegis_modular.py) — Modulares & hierarchisches CEGIS (Tasks 1–4, Symmetrie-Lifting, Monolith-Kontrolle, 2D/3D-Robotik & C99/Verilog Export)
- [tests/test_cegis_modular.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_cegis_modular.py) — Automatisierte Tests (`4 passed`)
- [experiments/run_cegis_modular.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/run_cegis_modular.py) & [experiments/brains/exp28_cegis_modular.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp28_cegis_modular.json) — Benchmark-Suite & Rohdaten
- [experiments/plot_cegis_modular.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/plot_cegis_modular.py) — 4-Panel Auswertungsgrafik
- [exports/cegis_motor_servo.c](file:///C:/Users/thomas/Projekte/ProveNet/exports/cegis_motor_servo.c), [exports/cegis_motor_servo.v](file:///C:/Users/thomas/Projekte/ProveNet/exports/cegis_motor_servo.v), [exports/cegis_motor_servo_tb.v](file:///C:/Users/thomas/Projekte/ProveNet/exports/cegis_motor_servo_tb.v) — Exportierte Motor-Kernels
