# LAB_LOG.md – Labor-Logbuch & Beobachtungen

## 2026-11-28 – Beobachtungslauf 1: Kleine Netze (`Ring1D(32)` & `HexGrid2D(8, 8)`)

### Setup & Umgebung
- **Skript:** `experiments/observe_small.py` (Seed `42`, `2000` Realitäts-Takte pro Szenario, 2 Ebenen `L0/L1`, `num_mods=4`, `mod_len=16`).
- **Physik-Parameter:** `alpha=0.10`, `p_max=0.25`, `clock_threshold=1.0`, `beta=0.02`, `sensor_scale=1000.0`.
- **Beobachtungs-GUI:** `src/gui.py` (reines `tkinter`, ohne `matplotlib`/`PIL`).

### Gemessene Ergebnisse (`2000` Takte)

#### 1. `Ring1D(32)` ($H_{\max} = 5.0$ Bit, $\sum R = 32.0$)

| Szenario | $H(R)/H_{\max}$ | $\min(R)$ | $\max(R)$ | $\text{Gini}(R)$ | Takte (min / avg / max) | $\text{Gini}(\text{Takte})$ | $H(L_0)$ | $H(L_1)$ | $\lvert \sum R - N \rvert$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A. Random Soup (`mut=1e-4`) | `0.9414` | `0.108` | `2.474` | `0.356` | `1040 / 1659.7 / 2000` | `0.101` | `1.23` | `2.29` | `6.4e-14` |
| B. Random Soup (`mut=0.0`) | `0.9414` | `0.108` | `2.474` | `0.356` | `1040 / 1659.7 / 2000` | `0.101` | `1.23` | `2.29` | `6.4e-14` |
| C. Homogenes Genom (`mut=0.0`) | `0.9394` | `0.302` | `2.519` | `0.362` | `941 / 1589.6 / 1999` | `0.127` | `1.26` | `1.98` | `5.7e-14` |
| D. Seeded Harvester vs. Soup (`mut=0.0`) | `0.8376` | `0.191` | `6.662` | `0.504` | `608 / 1438.3 / 2000` | `0.166` | `1.62` | `2.53` | `1.6e-13` |

- **Szenario D Details (`Ring1D(32)`):** Zelle `0` erreichte `R[0] = 6.2165` (Rang `2/32`) und `1999` Rechentakte gegenüber einem Rest-Mittelwert von `1420.2` Takten (`+40.8 %`).

#### 2. `HexGrid2D(8, 8)` ($H_{\max} = 6.0$ Bit, $\sum R = 64.0$)

| Szenario | $H(R)/H_{\max}$ | $\min(R)$ | $\max(R)$ | $\text{Gini}(R)$ | Takte (min / avg / max) | $\text{Gini}(\text{Takte})$ | $H(L_0)$ | $H(L_1)$ | $\lvert \sum R - N \rvert$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A. Random Soup (`mut=1e-4`) | `0.9690` | `0.203` | `2.263` | `0.287` | `1001 / 1791.4 / 2000` | `0.059` | `2.69` | `3.53` | `2.0e-13` |
| B. Random Soup (`mut=0.0`) | `0.9546` | `0.158` | `3.053` | `0.344` | `1004 / 1791.2 / 2000` | `0.062` | `2.61` | `3.36` | `1.7e-13` |
| C. Homogenes Genom (`mut=0.0`) | `0.9514` | `0.160` | `2.797` | `0.355` | `1401 / 1824.7 / 2000` | `0.040` | `2.48` | `2.99` | `1.6e-13` |
| D. Seeded Harvester vs. Soup (`mut=0.0`) | `0.9605` | `0.317` | `3.907` | `0.314` | `940 / 1692.6 / 2000` | `0.101` | `1.88` | `2.92` | `1.6e-13` |

- **Szenario D Details (`HexGrid2D(8, 8)`):** Zelle `0` erreichte `R[0] = 2.2398` (Rang `3/64`) und alle `2000` möglichen Rechentakte gegenüber einem Rest-Mittelwert von `1687.7` Takten (`+18.5 %`).

### Erkenntnisse & Befunde zur Architektur
1. **Strikte Massenerhaltung:** In allen 8 Läufen blieb der Erhaltungsfehler $\lvert \sum R - N \rvert \le 2.0 \times 10^{-13}$.
2. **Thermodynamische Selektion greift:** Energie-Akkumulation führt direkt zu mehr Rechenzeit (`1999` vs. `1420.2` in 1D; `2000` vs. `1687.7` in 2D). In 2D ist der Einzeleffekt eines einzelnen Harvester-Nachbarn erwartungsgemäß kleiner als in 1D, da 6 Nachbarn (statt 2) diffundieren und eine einzelne Pull-Richtung nur 1 von 6 Kanten anzapft.
3. **Fehlende Genetische Selektion / Replikation von `Memory`:**
   - Laut `SPEC.md` und `DECISIONS.md` existieren aktuell **keine** Kopier-/Selektionsmechanismen für die Programmspeicher `Memory[x]` (abgesehen von zufälliger Bit-Flip-Mutation `mutation_rate`).
   - Ein erfolgreicher `Memory`-Zustand in Zelle `0` (Szenario D) kann zwar lokal Energie bündeln und mehr Takte erwerben, sein Programm aber nicht an Nachbarn vererben, und ausgehungerte Zellen behalten ihr unproduktives `Memory`.
   - Auch für **Initialisierung** und **Genetische Selektion** (z. B. lokales `Memory`-Überschreiben/Crossover bei Energiedifferenz, oder äußere GA-Evaluierungsschleife über `Homogeneous`/`Population`-Runs) gibt es in `SPEC.md` noch keine Festlegung.
