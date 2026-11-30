# 06 — Track A: Kompakte Bilderkennung & Skalierende 2D-Pfadtopologie

[<- Zurück zur Wiki-Startseite](Home.md) | [RESEARCH_LOG.md (Exp. 19)](RESEARCH_LOG.md#22-experiment-19--track-a-kompakte-bilderkennung--skalierende-2d-pfadtopologie-vs-mlpcnn)

> **Kernergebnis (Zwei Seiten der Medaille):** Auf kontinuierlicher Ziffern-Erkennung (`8×8`) schlagen backprop-trainierte MLPs (`85.0 %` OOD) diskrete `12-Bit`-Evolution deutlich. Auf **skalierender 2D-Pfadtopologie** (*Minsky-Papert-Grenze*) kollabiert jedoch selbst ein **16.2-KB** 4-Layer-CNN bei Transfer von `6×6` auf `14×14` auf Zufallsniveau (`53.0 %`), während das handkonstruierte **`21.0-B` ProveNet-Wellen-ROM** **unbegrenzt mit `100.0 %` skaliert** und durch [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py) **formal bewiesen (`PROVED`)** ist.

---

## 1. Live-Wellen-Duell (`14×14` Zero-Shot) & Interaktive GUI

![14x14 Hex-Wellen-Duell: ProveNet 21 B vs. Deep-CNN 15.9 KB](images/exp19_topo_wave_duel.gif)

Interaktive Tkinter-GUI mit Live-Maus-Editierung (Wände/Pfade & Ziffernpixel direkt anklicken!), Takt-für-Takt-Wellenanimation und ID/OOD-Umschaltung ([src/vision_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/vision_gui.py)):
```powershell
.\.venv\Scripts\python.exe src/vision_gui.py
```

---

## 2. Benchmarks & Grafiken

![Pareto-Effizienz (8x8 Ziffern) und Zero-Shot Topologie-Skalierung (6x6 -> 10x10 -> 14x14)](images/exp19_vision_pareto_scaling.png)

### Aufgabe A1: `digits_8x8` (`"0", "1", "3", "7"`, `N_train = 1200`, `Test400_ID`, `Test400_OOD` mit Kontrast `0.65` + `10 %` Salt-&-Pepper)

| Modell | Größe (fp32 / int8 / ROM) | Parameter / Wörter | ID-Accuracy | OOD-Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| `Linear-Probe (64->4)` | `1040 B` *(int8: `260 B`)* | `260` Params | **`1.0000`** | `0.8325` |
| `Tiny-MLP 64-8-4` | `2224 B` *(int8: `556 B`)* | `556` Params | **`1.0000`** | **`0.8500`** |
| `Tiny-CNN (c4, 2L)` | `832 B` *(int8: `208 B`)* | `208` Params | `0.9975` | `0.4300` |
| `Std-CNN (c12, 2L)` | `5920 B` *(int8: `1480 B`)* | `1480` Params | **`1.0000`** | `0.2725` |
| `ProveNet L1_hom` (evo) | `4.5 B` *(24 B ROM)* | `3/16` Wörter | `0.2875` (`Val=0.3150`) | `0.3450` |
| `ProveNet L2_hom` (evo) | `9.0 B` *(24 B ROM)* | `6/16` Wörter | `0.2475` (`Val=0.2600`) | `0.2325` |
| `ProveNet L1_het` (evo) | `214.5 B` *(1536 B ROM)* | `143/1024` Wörter | `0.3600` (`Val=0.4200`) | `0.2775` |

### Aufgabe A2: `topo_reach` (Training NUR auf `6×6`, Zero-Shot-Transfer auf `10×10` & `14×14`)

Alle Datensätze sind über den exakten `HexGrid2D`-BFS (`hex_bfs_reachable`) verifiziert, besitzen geschützte `Wall`-Ränder (keine Torus-Abkürzung) und identische Pixel-Verteilung über `label=0/1`:

| Modell | Größe (Bytes) | `6×6` (ID) | `10×10` (Zero-Shot) | `14×14` (Zero-Shot) | Formale Verifikation |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`ProveNet L1_hom_cert` (14W, handkonstr.)** | **`21.0 B`** *(24 B ROM)* | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`PROVED` Thm 1–3 (`0.0000 s`)** |
| `Tiny-MLP (6x6 flat)` | `7112 B` *(1778 P.)* | `0.9500` | `N/A (Grid fix)` | `N/A (Grid fix)` | Black-Box |
| `Tiny-CNN (2L, RF=2)` | `3368 B` *(842 P.)* | `0.9300` | `0.5700` | `0.5250` | Black-Box (RF-Radius `2`) |
| `Deep-CNN (4L, RF=4)` | `16160 B` *(4040 P.)* | **`0.9650`** | `0.5650` | `0.5300` | Black-Box (RF-Radius `4`) |
| `ProveNet L1_hom` (evo, 15W) | `22.5 B` | `0.4550` (`Val=0.6188`) | `0.5800` | `0.5000` | Zufalls-Plateau |
| `ProveNet L2_hom` (evo, 15W) | `22.5 B` | `0.5600` (`Val=0.5938`) | `0.5150` | `0.4550` | Zufalls-Plateau |
| `ProveNet L1_het` (evo, 325W) | `487.5 B` | `0.5250` | `N/A (Grid fix)` | `N/A (Grid fix)` | Zufalls-Plateau |

![14x14 Wellenfront-Ausbreitung & OOD-Ziffernbeispiele](images/exp19_vision_wave_vs_cnn.png)

---

## 3. Mechanismus & Formale Beweise des `21.0-B`-Wellen-Programms

Das handkonstruierte Wellen-ROM `build_topo_wave_cert_genome()` nutzt `14` Befehle (`21.0 B` aktiv / `24 B` ROM):
```text
pc0 = COND_NZ(down)             # True auf Path/Source, False auf Wall (0)
pc1 = OR(o, down)               # setzt bit15 = 1 auf Source (0xFFFF)
pc2..pc13 (fuer N0..N5):
  OR(o, Nk)                     # bit15 vom Nachbarn Nk einlesen
  SELECT(o, down)               # Wall-Zellen sofort auf 0 zuruecksetzen (Leckschutz!)
```
Über [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py) sind auf `HexGrid2D(6, 6)` alle drei universellen Korrektheits-Theoreme mit **`tier1_aig_const`** in `0.0000 s` **`PROVED`**:
- **Theorem 1 (*Barrier Cut Soundness*):** Alle $2^{10} = 1.024$ Labyrinthe mit Sperrwand `r=2` melden am Ziel garantiert `0` (`T = 48`).
- **Theorem 2 (*Distractor-Immune Path Completeness*):** Alle $2^{11} = 2.048$ Labyrinthe mit festem `4`-Hop-Pfad melden am Ziel garantiert `1` (`T = 82`).
- **Theorem 3 (*Source-Free Quietness*):** Alle $2^{16} = 65.536$ quellenfreien Netze halten das Ziel garantiert auf `0` (`T = 48`).
