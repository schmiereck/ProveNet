# 02 — Zelluläre Berechnung, Arbeitsgedächtnis & Kausale Sezierung

[<- Zurück zur Wiki-Startseite](Home.md) | [RESEARCH_LOG.md (Exp. 4–10)](RESEARCH_LOG.md#6-experiment-4-2026-11-29--prio-2-stufe-1-zellul%C3%A4re-rechenaufgaben-nn-analogie--np-miniatur)

![Mechanistische Sezierung von sum2_eq und T-Maze Embodied Memory](images/wiki_dissection_and_tmaze.png)

---

## 1. Rechenleiter, Ablationsstudien & Generalisierung (Exp. 4–7)

Die Entwicklung von Aufgaben auf `HexGrid2D(4, 4)` (`16` Zellen) zeigte früh methodische Fallstricke — und löste sie mit **Rolling Batches**, **Lexicase Selection** und **Nicht-Null-Symmetriebruch (`init != zero`)**:

- **Null-Initialisierungs-Deadlock (Exp. 4):** Bei `o = 0` überall blieben `200 / 200` Zufallsgenome komplett input-blind; erst deterministisches Startrauschen (`o_base`) öffnete Sensitivität (parallel zum selben Befund in `NetResearch`).
- **Ehrliche Clocking-Ablation (Exp. 5, `Test200` × 5 Seeds = `1000` gepoolt):** Der vermeintliche Vorsprung von `het_clock` auf kleinem Testsplit (`N=24: 0.667`) brach auf frischen `200` Testfällen zusammen (`0.460`); im 5-Seed-Mittel lagen alle Varianten bei `0.501–0.534` (`subset_sum4`).
- **Generalisierungs-Leiter (Exp. 6, `src/ladder_tasks.py`):** Mit **Rolling Batches + Lexicase Selection** lernt `L1_het` in `250` Generationen eine echte generalisierende Regel für `sum2_eq` (`w0 + w1 == T`): **`Test400 = 0.900` (`360/400`, `z = +16.00`)** gegenüber `Val200 = 0.900` (kein Overfitting, klare Überlegenheit über `T <= sum = 0.767` und `LSB = 0.775`), während `L2_het` an der Indirektions-Barriere scheiterte (`0.512`).
- **Kontinuierliche Signale (Exp. 7, `src/continuous_tasks.py`):** Mit `epsilon_lexicase_select` folgt `L1_het` bei `extrapolate_lin` dem Signal (`TestMAE = 20.86`, `R² = +0.800` vs. `ConstMAE = 47.70`), bleibt bei diskreten Bit-Mutationen ohne Informationserhalt aber hinter kontinuierlicher Persistenz (`15.14`) bzw. kollabiert beim Autoencoder auf `z_uniq = 1/256`.

---

## 2. Kausale Sezierung von `sum2_eq` (`6.525` Tripel, Exp. 8)

Mit [src/dissect.py](file:///C:/Users/thomas/Projekte/ProveNet/src/dissect.py) wurde `ladder_L1_het_sum2_eq.json` erschöpfend auf **allen** `15 × 15 × 29 = 6.525` Eingabetripeln untersucht:

1. **Verlustfreies Pruning:** Reduktion von `256` auf **`51` aktive Befehle (`19.9 %`)** bei bitgenau identischen `6.525` Ausgaben (`Zelle 3` komplett `unused`).
2. **Erschöpfende Wahrheitskurve (siehe Grafik Panel a):**
   - `OverallAcc = 0.8095` (`5282/6525`), **`TPR = 0.9289` (`209/225`)**, **`TNR = 0.8052`**, `BalancedAcc = 0.8671`.
   - **Alle ungeraden Differenzen `diff = T - (w0 + w1)` haben exakt `P(pred=1) = 0.000`**!
   - **Kausale Entdeckung des `±8`-Aliasings:** Bei `diff = ±8` schnellt `P(pred=1)` auf **`0.931`** (`diff=-8`) und **`0.921`** (`diff=+8`) hoch — denn in `Zelle 8` springt `0:4 JUMP(~N0)` **modulo `mod_len = 8`**! Jedes `±8`-Vielfache landet exakt im selben `pc = 7`-Zweig (`sum2_eq` nur mod 8 exakt; später in Exp. 17 formal bestätigt).

---

## 3. Agentenzentrierte Mini-Welt & *Embodied Memory* (`83.5 %` in `7` Wörtern, Exp. 9–10)

In [src/mini_world.py](file:///C:/Users/thomas/Projekte/ProveNet/src/mini_world.py) steuern Zellgehirne (`HexGrid2D(4, 4)`) über egozentrische Duft- und Wandsensoren agentenbasierte Navigationsaufgaben:

| Aufgabe | Bester ProveNet-Modus | Test200 Success | Vergleichs-Baselines | Kernerkenntnis |
| :--- | :--- | :---: | :--- | :--- |
| `forage` (8 Futterziele) | `L1_het` | **`0.555`** (`0.61` Futter) | `Random 0.020`, `GreedyScent 1.000` | `L2_het` erreicht `0.390` |
| `obstacles` (Wandfalle) | `L1_het` (`L1_hom`: `0.270`) | **`0.310`** | **`GreedyScent 0.000`** (hängt fest) | Überwindet lokale Duft-Optima |
| **`tmaze_mem`** (`cue` nur bei `t=0,1`) | **`L1_hom` (`7W = 10.5 B`)** | **`0.835`** (`TestScore=0.927`) | Alle gedächtnislosen Strategien **`<= 0.500`** | **Verkörpertes Arbeitsgedächtnis!** |

### Mechanistische Aufklärung des `T-Maze`-Wunders (siehe Grafik Panel b)
- **Verlustfreies Pruning:** Das homogene `2×8`-ROM reduziert sich auf **7 aktive Instruktionen in `Mod 0`** (`0:XOR(N2,N4) | 1:OR(N2,N4) | 2:SHL(down,N3) | 3:ROL(N0,~N3) | 4:SHR(~o,~N5) | 5:SHR(N1,~down) | 6:NOP | 7:ROR(N2,~N0)`).
- **Einzelzellen-Gehirntransplantation (`run_tmaze_memory_transplant`):** Nach `t = 1` existiert im gesamten Gehirn genau **1 Bit Unterschied in `Zelle 6.o`** (`cue`-Sensor). Wird ausschließlich **`Zelle 6.o`** aus einer `Right`-Episode in eine `Left`-Episode verpflanzt (`o_only`, nur diese `1` Zelle!), biegt der Agent zu **`100 %`** nach rechts statt links ab!
- **Physischer Verzögerungspuffer (*Embodied Memory*):** Bei `cue=1` läuft der Agent `10` Schritte direkt durch den Mittelgang in die `TURN_LEFT`-Phase bei `t=6` -> `Ziel L (1,1)`. Bei `cue=255` feuert `Zelle 6.o` bei **`t=2`** einmal `TURN_RIGHT`, drückt den Agenten `3` Schritte gegen die rechte Korridorwand (**Umwelt als physisches Schieberegister!**), dreht bei `t=6` zurück nach Norden und kommt exakt **`4` Schritte später** an der Kreuzung an — genau dann, wenn die interne Uhr bei `t=10` auf `TURN_RIGHT` schaltet -> `Ziel R (1,7)`.
