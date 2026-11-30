# 07 — Track C: Bit-Parallele NP-Graphenoptimierung (`Max-Cut` & `MIS` vs. Spektral & PI-GNN)

[<- Zurück zur Wiki-Startseite](Home.md) | [RESEARCH_LOG.md (Exp. 20)](RESEARCH_LOG.md#23-experiment-20--track-c-bit-parallele-np-graphenoptimierung-max-cut--mis-vs-greedy-spektral--pi-gnn)

> **Kernbefund (`P != NP` & SIMD-Power):** Ein homogenes **`6.0-B` (`4` Befehle) ProveNet-ROM** berechnet im selben `uint16`-Register **7 unabhängige Max-Cut-Spuren gleichzeitig**, trifft auf $N = 10$ exakt das globale Optimum (`0.8644 == 0.8644`) und hält bei `16×` größeren Graphen ($N = 160$, Zero-Shot) **`0.8661`** — deutlich vor dem **`459×` größeren `PI-GNN` (`2756 B`, `0.7928`)**. Auf `MIS` entlarvt [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py) zudem exakt einen evolutionären Skalen-Betrug (`1.5 B` kollabiert bei $N=160$) und beweist die **`3.0-B`-Reparatur** über alle $2^{48}$ Lane-Zustände.

---

## 1. Live-Duell (`N = 40`) & Interaktive Graphen-GUI

![Max-Cut Relaxation auf N=40: ProveNet 6.0 B vs. PI-GNN 2.76 KB](images/exp20_maxcut_duel.gif)

Interaktive Live-GUI mit `N = 10..80`, Lane-Umschaltung (`Best` / `Lane 0..15`), Einzelschritt & `Exact-OPT`-Anzeige ([src/graph_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/graph_gui.py)):
```powershell
.\.venv\Scripts\python.exe src/graph_gui.py
```

---

## 2. Skalierungs-Benchmarks (`N = 10 -> 20 -> 40 -> 80 -> 160`, je `30` Testgraphen)

![Zero-Shot Skalierung N=10 -> N=160 für Max-Cut und MIS](images/exp20_np_scaling_pareto.png)

### Aufgabe C1: `maxcut_3reg` (7-Way SIMD in `MASK7 = 0x5551`, lokale Luby-Takte)

| Modell | Größe | `N=10` (Train) | `N=20` (ZS) | `N=40` (ZS) | `N=80` (ZS) | `N=160` (ZS) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Exact-OPT` | Exakt | `0.8644` | `0.8833` | `—` | `—` | `—` | Referenz |
| `Spectral-Cut (Eig min A)` | Global | `0.8444` | `0.8667` | `0.8839` | `0.8844` | **`0.8881`** | Global $O(N^3)$ |
| **`ProveNet L1_hom_cert` (4W)** | **`6.0 B`** | **`0.8644`** | **`0.8756`** | **`0.8861`** | **`0.8736`** | `0.8661` | **`PROVED` MC 1–3** |
| `ProveNet L1_hom` (evo, 2W) | `3.0 B` | `0.8578` | `0.8589` | `0.8528` | `0.8417` | `0.8289` | `MC-1, MC-3 REFUTED` |
| `PI-GNN (2L MP)` | `2756 B` *(689 B int8)* | `0.8444` | `0.8444` | `0.8250` | `0.7983` | `0.7928` | Black-Box |
| `ProveNet L2_hom` (evo, 2W) | `3.0 B` | `0.8200` | `0.8067` | `0.8050` | `0.7825` | `0.7624` | — |
| `Greedy (1-Pass)` | lokal | `0.7178` | `0.7244` | `0.7444` | `0.7403` | `0.7443` | — |
| `Random (Best-of-7)` | Zufall | `0.6689` | `0.6056` | `0.5961` | `0.5508` | `0.5433` | — |

### Aufgabe C2: `mis_3reg` (16-Way SIMD in `uint16`, konfliktfreie Knoten `/ N`)

| Modell | Größe | `N=10` (Train) | `N=20` (ZS) | `N=40` (ZS) | `N=80` (ZS) | `N=160` (ZS) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Exact-OPT` | Exakt | `0.4000` | `0.4167` | `—` | `—` | `—` | Referenz |
| `Greedy (MinDeg)` | Global | `0.3933` | `0.4017` | **`0.4225`** | **`0.4262`** | **`0.4279`** | Grad-Heuristik |
| `Random (Best-of-16)` | Zufall | `0.4000` | `0.4133` | `0.4075` | `0.4000` | `0.3973` | — |
| `PI-GNN (2L MP)` | `2756 B` *(689 B int8)* | `0.4000` | `0.4067` | `0.4125` | `0.4000` | `0.3958` | Black-Box + Greedy-Dec. |
| **`ProveNet L1_hom_cert` (2W)** | **`3.0 B`** | **`0.4000`** | **`0.4083`** | `0.4033` | `0.3979` | `0.3927` | **`PROVED` MIS 1–2** |
| `ProveNet L1_hom` (evo, 1W) | `1.5 B` | `0.3967` | `0.4100` | `0.3442` | `0.1808` | `0.0131` | **`MIS-1 REFUTED` (`N1` fehlt!)** |
| `ProveNet L2_hom` (evo, 3W) | `4.5 B` | `0.3900` | `0.3333` | `0.1692` | `0.0442` | `0.0000` | Kollaps ab $N=40$ |

---

## 3. Live-Relaxation & Skalen-Trap-Diagnose durch den Formal-Beweiser

![Bit-parallele Zell-Relaxation auf N=40: 7-Wege Max-Cut und 16-Wege MIS](images/exp20_np_relaxation_curves.png)

1. **Warum `L1_hom` (`1.5 B`) auf `MIS` bei $N=160$ abstürzt (`0.3967 -> 0.0131`):** Die Evolution fand die 1-Wort-Abkürzung `AND(~N2, ~N3)` (`N3 == N0` bei Grad 3), die **Nachbar `N1` komplett ignoriert**. Auf winzigen `N=10`-Graphen überlebt zufällig fast immer eine konfliktfreie Spur unter den 16 Lanes — auf `N=160` (`240` Kanten) bricht `Thm MIS-1` in **`0.0006 s`** (`REFUTED`) das Versteck auf.
2. **Zertifizierte Minimal-Programme (`PROVED` universell für beliebige $N \ge 4$):**
   - **Max-Cut (`6.0 B`):** `pc0=ADD(N0, N1), pc1=ADD(o, N2), pc2=SHR(~o, down), pc3=AND(o, down)` -> **`Thm MC-1`** (exakte 7-Lane Anti-Majority über $2^{21}$ Zustände, `0.0004 s`), **`Thm MC-2`** (Zero Cross-Talk, `0.0000 s`), **`Thm MC-3`** ($\mathbb{Z}_2$ Symmetrie, `0.0004 s`) alle **`PROVED`**.
   - **MIS (`3.0 B`):** `pc0=AND(~N0, ~N1), pc1=AND(o, ~N2)` -> **`Thm MIS-1`** (Konfliktfreiheit über $2^{48}$ Zustände, `0.0002 s`) und **`Thm MIS-2`** (Maximalität, `0.0000 s`) beide **`PROVED`**.
3. **Ehrliche Einordnung zu `P vs. NP`:** ProveNet beweist nicht `P = NP` — weder unsere `6.0-B`-Regel noch das `PI-GNN` lösen beliebige worst-case `Max-Cut`-/`MIS`-Instanzen in Polyzeit exakt (hier gewinnt bei $N=160$ globale spektrale Lineare Algebra auf `Max-Cut` mit `0.8881` bzw. Grad-Heuristik `MinDeg` auf `MIS` mit `0.4279`). Als **lokale SIMD-Relaxations-Hardware** erreicht ProveNet mit **`6.0 Bytes`** und **`0` Floats** jedoch die volle Skaleninvarianz und schlägt das **`459×` größere `PI-GNN`** auf `Max-Cut` um **`+7.3` Prozentpunkte**.
