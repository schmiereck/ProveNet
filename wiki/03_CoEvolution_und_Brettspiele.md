# 03 — Kompetitive Co-Evolution, Brettspiele & *Blondie24*

[<- Zurück zur Wiki-Startseite](Home.md) | [RESEARCH_LOG.md (Exp. 11–16)](RESEARCH_LOG.md#14-experiment-11-2026-11-29--kompetitive-co-evolution-arena-tictactoe-breakthrough5-capture_go5)

![Co-Evolution Elo-Leiter für Breakthrough 5x5 und 6x6 Mini-Dame](images/wiki_coevolution_elo_ladder.png)

---

## 1. Reines Self-Play ohne Bot-Supervision (`src/board_games.py`, `src/coevolution.py`)

Über **Gitter-Isomorphie** (`1 Brettfeld = 1 Gitterzelle` auf `HexGrid2D`, spielerzentriert gespiegelt) treten Zellgehirne im symmetrischen **1-gegen-1 Self-Play mit Hall-of-Fame-Archiv** gegeneinander an — ohne jemals gegen einen Such-Bot zu trainieren. Anschließend kalibriert eine externe Leiter (`Random = 1000.0 Elo`) ihre Spielstärke:

### Ergebnisse der Arena (Exp. 11, 12 & 16)

| Spiel | ProveNet-Champion | Aktive Größe | Kalibrierte Elo | `vs Random` | `vs Heuristic` | `vs AlphaBeta` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `tictactoe` (`3×3`) | `L1_het` | `256 W` | `1141.5` | `0.75` (`14W-2D-4L`) | `0.05` | `0.15` vs `AB(d=2)` (`6` Remis) |
| `capture_go5` (`5×5`) | `L1_hom` | `16 W` | `1212.8` | `0.80` (`16W-4L`) | `0.00` | `0.00` vs `AB(d=2)` |
| `breakthrough5` (`5×5`) | `L1_hom` (`pruned`, Exp. 12) | **`2 W = 3.0 B`** | **`1670.9`** | **`1.00`** (`20W-0L`) | **`0.65`** (`13W-7L`) | `0.05` vs `AB(d=2)` (`back_first`: **`0.30`**!) |
| `breakthrough5` (`5×5`) | `L1_hom` (`tie="random"`) | `16 W` (`24 B`) | `1561.1` | `0.95` (`19W-1L`) | **`0.70`** (`14W-6L`) | `0.05` vs `AB(d=3)` (`2005.8 Elo`, **`1W`!**) |
| **`breakthrough5` (`5×5`)** | **`L2_hom` (`L1->L0` Selbstkomp.)** | **`6 W = 9.0 B`** | **`1749.1`** | **`1.00`** (`20W-0L`) | **`0.70`** (`14W-6L`) | **`0.30` (`6W-14L`) vs `AB(d=2)`**, `0.05` vs `AB(d=3)` |

- **Mechanismus des 3-Byte-Champions (Exp. 12):** Verlustfreies Pruning auf `583` Turnierzuständen reduziert `arena_L1_hom_breakthrough5.json` auf exakt **`2` Instruktionen (`3:SET_ONE | 5:OR(o, down)`)**: leeres/eigenes Feld `-> 1`, Gegnerfeld (`16`) `-> 17` (**`Capture-First`**).

---

## 2. `6×6` Mini-Dame auf isomorphem Hex-Gitter & *Blondie24* in **1 Befehl (`1.5 Bytes`)** (Exp. 13–15)

Auf `HexGrid2D(4, 8)` bilden genau die 4 Diagonalen eines `6×6`-Dame-Feldes exakt `{N1, N2, N4, N5}` (im Unit-Test über alle `18` dunklen Felder bewiesen). Schlagzwang, Mehrfachsprünge und Damen-Umwandlung sind exakt implementiert:

1. **Ohne Vor-Initialisierung (`o_init="zero"`, `signed int16`, Exp. 14):** `L1_hom_zero_signed` erreicht durch Pruning von `16 -> 4` Befehle (`6.0 B`) **`1296.8 Elo`** (`95 %` vs. `Random`, `90 %` vs. `Heuristic`, `17 %` vs. `AB(d=2)`) und bestraft auf der symmetrischen Drohungs-Sonde einen Zug in die Schlagfalle exakt um `-32`.
2. **Das *Blondie24*-Experiment (`eval_mode="minimax_d2"`, Exp. 15):** Statt die Suche zu ersetzen, evolviert ein `16`-Wort-ROM als **Blatt-Evaluator einer 2-Ply-Suche**.
   - Verlustfreies Pruning über `1.334` Zustände hinterlässt **EXAKT 1 EINZIGEN BEFEHL (`1.5 Bytes`)**:
     ```text
     mod0: pc5 = SHR(~N2, ~down)
     ```
   - **Kalibrierte Elo: `1465.9`** — schlägt sowohl `Random` (`1.00`), `Heuristic` (`1.00`) als auch **`AlphaBeta(d=2)` (`1407.2 Elo`, `Score = 0.42`)** und erreicht `0.20` gegen `AlphaBeta(d=4)` (`1547.6 Elo`)!
   - **Mathematische Magie einer einzigen Maschineninstruktion:** Bei `o = 0` ist `~N2 = 0xFFFF`. `~down & 0x0F` ergibt für Leer (`0`) und Gegner (`16`/`48`) Shift `15` (`= 1`), für eigenen Stein (`1`) Shift `14` (`= 3`, `+2`) und für eigene Dame (`3`) Shift `12` (`= 15`, `+14`).
   - **Zero-Shot Transfer auf 4-Ply-Suche (`V(b, p) - V(b, -p)`):** Ohne Neutraining erreicht derselbe `1.5`-Byte-Befehl in Tiefe 4 **`9.5/20` (`47 %`)** gegen `AlphaBeta(d=2)` und **`7.5/20` (`5W-5D-10L`, `38 %`)** gegen `AlphaBeta(d=4)`.

---

## 3. Hierarchische `L2_hom` Selbst-Kompilierung (Exp. 16)

In [experiments/evolve_hierarchy.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_hierarchy.py) läuft **nur** `L1` auf ROM (`L0` hat null eigenes ROM!). Trotzdem entdeckt die Co-Evolution auf `breakthrough5` ein **`6`-Wort-Compiler-Programm (`9.0 B`)**, das zur Laufzeit **dynamisch `L0`-Mikrobefehle synthetisiert** — und mit **`1749.1 Elo`** den Allzeit-Spitzenwert aufstellt:
- Takt 4: `ROL(N2, o)` generiert `0x0018 = ROR(down, o)` (lädt `down` in `L0.o`);
- Takt 7–8: `ROL(~N5, N3)` erzeugt `0xFFFD = SELECT(~N5, ~N5)` (bitweises `~N5` -> `Gegner 16` wird zu `-17`, `Eigen 1` zu `-2`, `+15` Vorteil für Schläge in Richtung `N5`).
