# 09 — CEGIS (Beweisgeführte Evolution) & Multi-ROM-Sezierung (Exp. 22)

> **Kernidee:** Bisher war der formale Beweiser ([src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py)) ein *Nachher-Audit*. Mit **Experiment 22** rückt er **direkt in die Evolutionsschleife** (**CEGIS**: *Counterexample-Guided Evolutionary Synthesis* in [src/cegis.py](file:///C:/Users/thomas/Projekte/ProveNet/src/cegis.py)) — und gleichzeitig seziert die erweiterte Analyse ([src/dissect.py](file:///C:/Users/thomas/Projekte/ProveNet/src/dissect.py)) die kausale Rollenverteilung mehrschichtiger Multi-ROMs (`L3_mod`).

![Exp 22 CEGIS und Multi-ROM Sezierung](images/exp22_cegis_and_dissect.png)

---

## 1. Diskretes CEGIS auf Track C (`16-Way MIS`): Autonomer Ausbruch aus der Skalenfalle

In **Experiment 20** erlag die Standard-Evolution bei `MIS` (`N=10` Training) einer gefährlichen Abkürzung: Ein einzelner Befehl ignorierte Nachbar `N0`, erzielte auf `N=10` noch perfekte `0.4000`, kollabierte bei `N=160` aber auf `0.0000`.

In **Experiment 22** liefert jedes `REFUTED` von `verify_mis_genome_cegis` (ROBDD über alle $2^{48}$ Nachbarzustände) konkrete bit-exakte Gegenbeispiel-Tripel `(n0, n1, n2)` zurück in den Trainings-Pool (`POP_SIZE = 128`, `mod_len = 4`, identisches Budget für beide Läufe):

| Methode | Formal-Status ($2^{48}$) | Aktive Größe | Konfliktfreie Lanes | `N=10` | `N=20` | `N=40` | `N=80` | `N=160` |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `Standard-Evo` | **`REFUTED`** (`MIS-1`) | `1W (1.5 B)` | `56.6 % -> 0.0 %` | `0.4000` | `0.3925` | `0.2813` | `0.0788` | `0.0000` |
| **`CEGIS-Evo`** | **`PROVED @ Gen 44`** (`MIS-1 & MIS-2`) | **`2W (3.0 B)`** | **`100.0 %` überall** | **`0.4000`** | **`0.4125`** | **`0.4088`** | **`0.4019`** | **`0.3941`** |

Nach nur **`44` Generationen** und `11` gesammelten ROBDD-Gegenbeispielen synthetisiert `CEGIS-Evo` ohne menschliches Eingreifen das universell bewiesene **`3.0 B`-ROM**:
```text
mod0: pc2 = OR(N2, N3), pc3 = AND(~N1, ~o)
```
Das entspricht exakt $\neg N_1 \land \neg(N_2 \lor N_3)$ — also genau der konfliktfreien, maximalen Greedy-Luby-Regel über alle 16 Bit-Lanes.

---

## 2. Kontinuierliches Multi-ROM CEGIS auf `L2_mod` CartPole

Für `L2_mod` (`num_layers=2`, `coupling_mode="modulative"`, `ticks=5`, `POP_SIZE=48, Gen=75`) prüft `verify_cartpole_cegis` in der Schleife gleichzeitig **alle drei Theoreme**: `Thm1` ($F>0$), `Thm2` ($F<0$) und `Origin0` ($(0,0,0,0) \to F=0$).

| Methode | `Thm1` | `Thm2` | `Origin0` | Gesamt-Zertifikat | Pruned ROM | `Test60 ID` | `Test60 OOD` |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `Standard-Evo L2_mod` | `PROVED` (`60 G`) | `PROVED` (`37 G`) | **`REFUTED`** | `2/3` (`False`) | — | `0.6382` | `0.2009` |
| **`CEGIS-Evo L2_mod`** | **`PROVED` (`37 G`, `0.3 ms`)** | **`PROVED` (`37 G`, `0.3 ms`)** | **`PROVED`** | **`3/3` (`PROVED @ Gen 1`)** | **`3W [2, 1] (4.5 B)`** | `0.6381` | `0.2009` |

Unter Beibehaltung aller drei formalen Beweise schrumpft das exakte Pruning (`prune_modulative_control_genome`) das komplette `48 B` Multi-ROM auf nur noch **`3` Befehle (`4.5 B`)**:
- **`L1 mod0` (`1W = 1.5 B`):** `pc1 = SHR(~down, ~N5)` — wertet einen ungeraden Ausgang (`o[1] % 2 == 1`) und schaltet dadurch **`L0` von `mod0` nach `mod1`**.
- **`L0 mod1` (`2W = 3.0 B`):** `pc3 = SET_ONE`, `pc4 = ROR(down, ~N4)` — führt die eigentliche korrigierende Stellgröße mit exakter Null-Ruhelage aus (`Origin0 = PROVED`, `22` AIG-Variablen, `37` Gatter).

---

## 3. Multi-ROM-Sezierung (`L3_mod` aus Exp. 21): Kausale 3-Layer-Hierarchie bewiesen

Warum schlug `L3_mod` im `tmaze_mem` (`100 %`) und bei `cartpole_blind_vel` (`0.5106`) alle flacheren `opcode`-Varianten? Um zwischen **Top-Down-Register-Inhalt** und **reiner Modul-Modulation (`L_{m+1}.o % num_mods`)** zu trennen, ergänzt [src/stack.py](file:///C:/Users/thomas/Projekte/ProveNet/src/stack.py) den gezielten Ablations-Parameter `freeze_mod_layers`.

| Bedingung | `L3_mod tmaze_mem` (`Test200`) | `L3_mod blind_vel` (`ID60`) | Kausale Bedeutung |
| :--- | :---: | :---: | :--- |
| **`Baseline` (alle 3 Schichten)** | **`1.0000`** (`Score 1.0556`) | **`0.5106`** | Aktives `72 B` Multi-ROM |
| `silence_L1` *(L1 komplett auf 0)* | `0.0000` (`Score 0.1235`) | `0.1585` | Mittelschicht `L1` ist **unverzichtbar** |
| **`freeze_mod_L0`** *(nur `L1->L0` Modul-Wechsel aus)* | **`0.0000`** (`Score 0.1235`) | **`0.1585`** | **Bit-identisch** zu `silence_L1`! |
| `silence_L2` *(L2 komplett auf 0)* | `0.3350` (`Score 0.5035`) | `0.1873` | Oberschicht `L2` trägt **+66.5 % / +0.323** |
| **`freeze_mod_L1`** *(nur `L2->L1` Modul-Wechsel aus)* | **`0.3350`** (`Score 0.5035`) | **`0.1873`** | **Bit-identisch** zu `silence_L2`! |

### Drei Erkenntnisse aus Ablation & Exakt-Pruning
1. **Exakte Mechanismus-Identität (`silence_L(m+1) == freeze_mod_L(m)`):** Im `modulative`-Modus fließt Information nach unten **ausschließlich** über den diskreten Modul-Schalter `L_{m+1}.o % num_mods` (während `i_down` den Sensor- und Zwischenzustand nach oben speist). Jede obere Schicht ist kausal aktiv und unentbehrlich.
2. **Kompression ohne Leistungsverlust:** Exaktes Pruning ([src/dissect.py](file:///C:/Users/thomas/Projekte/ProveNet/src/dissect.py)) reduziert:
   - `L3_mod tmaze_mem` von `48` auf **`39/48` Wörter `[13, 15, 11] = 58.5 B`** bei **exakt `100.0 %` (`1.0000`)** auf `Test200`,
   - `L3_mod cartpole_blind_vel` von `48` auf **`18/48` Wörter `[9, 5, 4] = 27.0 B`** (`L2 mod1 = all NOP`) bei **exakt `0.5106`** auf `ID60`.
3. **Dynamische Cue-Abzweigung im T-Maze:** Im Trace ([exp22_cegis_and_dissect.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp22_cegis_and_dissect.json)) laufen `Left-Cue` und `Right-Cue` in den Schritten `0..2` identisch (`action = 0` bis zur Kreuzung `[2, 4]`); bei Schritt `3` schalten `L1/L2` im `Left-Cue` auf Abbiege-Aktion (`action = 3`), während `Right-Cue` einen Schritt später (`step 5`) in den rechten Arm abbiegt.

---
*Reproduktion:* `.\.venv\Scripts\python.exe -u experiments/run_cegis_and_dissect.py` & `.\.venv\Scripts\python.exe experiments/plot_cegis_and_dissect.py` · *Tests:* [tests/test_cegis_and_dissect_mod.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_cegis_and_dissect_mod.py)
