# RESEARCH_LOG.md – Wissenschaftliches Forschungs-Logbuch

Dieses Logbuch dokumentiert reproduzierbar den Weg, die Hypothesen, exakten Parameter, Messergebnisse und mechanistischen Befunde für spätere Veröffentlichungen.

---

## 1. System-Basis & Invarianten
- **Architektur:** Homogene 2-Ebenen-Zellulararchitektur ($L_0, L_1$) mit 12-Bit Zero-Immediate totaler ISA (`16` Opcodes, `16`-Bit `uint16`-Zustände `o`, `cond`, sowie `pc`/`mod` auf $L_1$ mit `4 × 16 = 64` Befehlen = `128 Bytes` Genom).
- **Topologien:** Periodischer 1D-Ring (`Ring1D`) sowie rechteckiges Odd-r-Zickzack-Dreiecksgitter (`HexGrid2D` / `TriangularGrid2D`, 6 Nachbarn, kompatibel zu einer (111)-Schicht eines 3D-FCC-Gitters).
- **Physikalische Realität:** Konservatives Skalarfeld $R(x) \in \mathbb{R}_{\ge 0}$ in `float64` mit $\sum_x R(x) = N = \text{const.}$, Diffusion $\alpha = 0.10$, gerichtetes aktives Pumpen ($p_{\max} = 0.25$, nur bei `active_mask == True`), Energy-Clocking (`clock_threshold = 1.0`, max. `1` Takt/Realitätstakt) und Stoffwechsel-Dissipation ($\beta = 0.02$).
- **Forschungs-Setup Richtung B (Universen-Suche):** Alle Zellen teilen sich **dasselbe `128-Byte`-ROM** (`shared_genome`), starten aus `o = 0` (`init_mode="zero"`), ohne Übernahme (`r_starve = 0.0`) und ohne Laufzeit-Mutation (`mutation_rate = 0.0`).
- **Hardware-Basis:** Single-threaded NumPy erreicht ab `64×64` konstant ~`2,5 Mio. Zellen/s` bei ~`223 Bytes/Zelle`.

---

## 2. Experiment 1 (2026-11-29) – Edge-of-Chaos-Suche mit stationärer Persistenz

### Fragestellung & Setup
Findet evolutionäre Suche über ein geteiltes `128-Byte`-ROM ohne äußere Zielvorgabe nicht-triviale, kritische Raum-Zeit-Muster (weder Wärmetod noch weißes Rauschen)?
- **Skript:** `experiments/evolve_physics.py --mode edge_of_chaos --pop 24 --gens 25 --warmup 60 --window 140 --seed 42`
- **Fitness:** $\left(\text{Struct} \cdot \text{Act} \cdot \text{Comp}_{\text{zlib}} \cdot \text{Crit}_{\text{damage}} \cdot (0.2 + 0.8 \cdot \text{Pers}_{\text{lag8}})\right)^{1/4}$ über 2 Big-Bang-Seeds (`42`, `143`).

### Quantitative Ergebnisse

| Lauf / Check | Gitter (Zellen) | Fit | Struct | Act | Comp (`ratio`) | Crit (`damage`) | Pers | $\max(R)$ | Drift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Evolution Gen 25 | `Ring1D(32)` | `0.8894` | `0.695` | `0.967` | `0.963` (`0.202`) | `0.969` (`0.241`) | `0.967` | `3.440` | `1.4e-14` |
| Skalierung | `Ring1D(64)` | `0.9167` | `0.785` | `0.954` | `0.991` (`0.221`) | `0.983` (`0.213`) | `0.959` | `5.752` | `2.1e-14` |
| Evolution Gen 25 | `Tri2D(8x8)` (`64`) | `0.9091` | `0.717` | `0.985` | `0.998` (`0.248`) | `0.977` (`0.225`) | `0.985` | `3.089` | `2.8e-14` |
| Skalierung | `Tri2D(32x32)` (`1024`) | `0.9002` | `0.729` | `0.979` | `0.936` (`0.291`) | `1.000` (`0.148`) | `0.979` | `4.918` | `2.3e-13` |

- **Artefakte:** `experiments/genomes/best_ring1d.json`, `experiments/genomes/best_tri2d.json`.

### Mechanistische Analyse (`Takte 100..300`)
- **`best_tri2d.json` auf `Tri 32x32`:**
  - `108` lokale Peaks (`R > alle Nachbarn & > 1.5`, Top `5.81`; Hotspot-Zelle `696` oszilliert zwischen `4.69` und `8.49`).
  - **Spontane Phasentrennung:** Energiearme Zellen (`R <= 0.8`) schalten zu `100.0 %` auf `PUSH` (überwiegend `78.341`× nach `N1` Nordost); energiereiche Zellen (`R >= 1.2`) kippen auf `64.7 % PULL / 35.3 % PUSH`.
  - **ISA-Trick:** Nur `Mod 0` läuft (`100 %`). `L1` sendet zu `93 %` auf `L0` wirkungslose Opcodes (`NOP 50.9 %`, `MOD 42.1 %`, `JUMP 1.3 %`), sodass `L0.o` als persistentes Aktor-Register dient und nur gelegentlich via `AND`/`OR` umgeschaltet wird.
- **`best_ring1d.json` auf `Ring 64`:**
  - `6` lokale Peaks (`max = 3.31`; Hotspot `59` atmet zwischen `1.02` und `4.22`).
  - Noch schärfere Kippschaltung: `R >= 1.2 -> 96.5 % PULL`, `R <= 0.8 -> 87.4 % PUSH`.
- **Identifizierter Bias:** Die räumliche Kreuzkorrelation über 10 Takte erreicht ihr Maximum exakt bei Verschiebung `(0, 0)` (`corr = 0.971` in 2D bzw. `0.994` in 1D). Es entstehen **ortsfeste, pulsierende Sterne**, weil `Pers_lag8` ortsfeste Muster belohnte.

---

## 3. Experiment 2 (2026-11-29) – Suche nach beweglichen Solitonen (`--mode soliton`)

### Hypothese & Änderung
Lassen sich mit derselben 12-Bit-ISA über einem einzelnen konservativen Skalarfeld $R(x)$ **bewegliche, lokalisierte Energiepakete (Solitonen / Gleiter)** finden, wenn die stationäre Lag-Korrelation durch geodätisch verschobene Raum-Zeit-Korrelation ersetzt wird?
- **Änderung (`src/physics_eval.py`):** `_shifted_lag_correlation(lag=6, max_steps=6)` prüft alle Gitter-Richtungen $k$ und Schrittweiten $d \in \{1..6\}$.
  $$\text{motion} = \max(0, \text{corr}_{\text{shift}}) \cdot \left(0.15 + 0.85 \left(1 - e^{-\max(0, \text{corr}_{\text{shift}} - \max(0, \text{corr}_0)) / 0.20}\right)\right)$$
- **Skript:** `experiments/evolve_physics.py --mode soliton --topology both --pop 24 --gens 25 --warmup 50 --window 120 --seed 77`

### Quantitative Ergebnisse

| Lauf / Check | Gitter (Zellen) | Fit | Struct | Act | Comp (`ratio`) | Crit (`damage`) | Motion | ShCorr (`Shift`) | Drift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Evolution Gen 25 | `Ring1D(32)` | `0.5495` | `0.825` | `0.901` | `0.907` (`—`) | `0.902` (`—`) | `0.070` | `0.465` (`N1*1`) | `—` |
| Skalierung | `Ring1D(64)` | `0.0000` | `0.824` | `0.874` | `0.969` (`0.205`) | `0.000` (`0.0000`) | `0.032` | `0.216` (`N1*1`) | `1.4e-14` |
| Evolution Gen 25 | `Tri2D(8x8)` (`64`) | `0.5685` | `0.689` | `0.983` | `0.987` (`—`) | `0.968` (`—`) | `0.085` | `0.564` (`N3*1`) | `—` |
| Skalierung | `Tri2D(32x32)` (`1024`) | `0.4298` | `0.706` | `0.974` | `0.996` (`0.253`) | `0.323` (`0.0095`) | `0.066` | `0.442` (`N0*1`) | `2.3e-13` |

- **Artefakte:** `experiments/genomes/soliton_ring1d.json`, `experiments/genomes/soliton_tri2d.json`.

### Mechanistische Analyse (`analyze_universe.py`, `Takte 100..300`)
- **`soliton_ring1d.json` auf `Ring 64`:**
  - **Alle 4 Module aktiv** (`[27.0, 1.0, 31.9, 40.1] %`) durch echtes `MOD`/`JUMP`-Control-Flow.
  - **Reines Push-Regime:** `0.0 % PULL / 100.0 % PUSH` (`695`× links `N0`, `1987`× rechts `N1`). Trotzdem extreme Energie-Schwankungen (Hotspot `24`: `min=0.54`, `mean=3.25`, `max=7.68`, `std=2.74`; `6` Peaks bis `7.58`).
  - **Transport-Befund:** `corr_0 = 0.984` vs. `max_shifted_corr = 0.331` bei `N1*1` (`0.17 Zellen/Takt`).
- **`soliton_tri2d.json` auf `Tri 32x32`:**
  - **Alle 4 Module aktiv** (`[39.0, 11.2, 25.6, 24.2] %`).
  - `R >= 1.2 -> 26.9 % PULL / 73.1 % PUSH`, `R <= 0.8 -> 0.0 % PULL / 100.0 % PUSH` (stark dominiert durch `N1`-Push `63.846`×).
  - **Transport-Befund:** `corr_0 = 0.988` vs. `max_shifted_corr = 0.412` bei `N0*1` (`0.17 Zellen/Takt`).

### Wissenschaftliche Bewertung von Experiment 2 (ehrliches Ergebnis)
1. **Teil-Erfolg bei Komplexität & Kontrollfluss:** Der Wechsel der Fitness zwang die Evolution aus dem statischen `Mod 0`-Muster heraus – erstmals nutzen die Genome alle 4 Module dynamisch (`MOD`/`JUMP`) und erzeugen starke Pump-Wellen ohne dominantes `PULL`.
2. **Noch keine freien, ballistischen Solitonen (`corr_shift < corr_0`):** Zwei konkrete Ursachen wurden sichtbar:
   - **Fitness-Sockel (`0.15`):** Weil `motion` für `net_gain = 0` noch `0.15 * ShCorr` vergab, reichten breite, langsam atmende Cluster mit 1-Zellen-Schulterüberlappung für `Fit ≈ 0.56`. Ohne diesen Sockel (strenges Belohnen von `shifted_corr > corr_0`) ist der Selektionsdruck sauberer.
   - **Physik-Dämpfung (`alpha = 0.10, beta = 0.02`) + fehlendes Vektor-Momentum:** Ein freies 1-Zellen-Energiepaket diffundiert bei `alpha = 0.10` schnell auseinander, und ein einzelner skalarer Energiewert $R(x)$ speichert am Ort $x$ **keine Bewegungsrichtung** (Impuls), sobald $L_0.o$ für etwas anderes gebraucht wird oder `o` überschrieben wird.

---

## 4. Theoretische Einordnung: Ein-Feld- vs. Mehr-Feld-/Austausch-Physik

Die Ergebnisse legen eine klare Grenze zwischen **Ein-Feld-** und **Mehr-Feld-Modellen** nahe:

1. **Was 1 konservatives Skalarfeld $R(x)$ + interne `16-Bit`-Zustände (`L0.o`, `L1.o`) *prinzipiell* leisten können:**
   - Die internen `16-Bit`-Register jeder Zelle können als **implizite Phase bzw. lokaler Impuls** dienen (z. B. ein Wanderwellen-Zustand, der von Zelle zu Zelle über `N0..N5` weitergereicht wird, während $R$ mitgezogen wird).
   - Grenze: Da nur $R$ konstruktiv erhalten ist (nicht aber `L0.o`), ist Impuls **nicht** streng erhalten – kollidierende Pakete müssen ihn über gezielte ISA-Regeln nachahmen oder gehen in stehende/gedämpfte Strukturen über. Zudem erschwert starke isotrope Diffusion (`alpha = 0.10`) das Überleben kleiner Teilchen.
2. **Wann mehrere Felder & explizite Austausch-Regeln nötig werden („echte“ Teilchen-/Feld-Physik):**
   - Für **gegenläufige, elastisch kollidierende Teilchen mit Impulserhaltung** wären zwei getrennte Mechanismen sauber:
     - Entweder **mehrere erhaltene bzw. gekoppelte Felder** (z. B. Materiedichte $R_0(x)$ + gerichtete Fluss-/Eichfelder $A_k(x)$ auf Kanten oder Impuls-Komponenten $P_x, P_y$ mit eigenem Erhaltungssatz), oder
     - eine **erweiterte Daten-/Opcode-Struktur** (z. B. `32-Bit`-Wort mit getrennten Teilfeldern für lokale „Ladung/Masse“ und „Spin/Impuls“ sowie niedrigere Hintergrund-Diffusion $\alpha \approx 0.01\text{–}0.02$), ohne die Totalität und lokale Erhaltung zu verletzen.
3. **Nächster naheliegender Test (vor einer großen Architektur-Änderung):**
   - Prüfen, ob mit niedrigerer Diffusion ($\alpha = 0.02, \beta = 0.005$) und strengerem Transport-Kriterium (`motion` nur positiv bei `shifted_corr > corr_0`) bereits **echte Wander-Solitonen** in der aktuellen 12-Bit-ISA entstehen, oder ob genau dort die Ausdrucksgrenze des Ein-Feld-Modells liegt.
