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

---

## 5. Experiment 3 (2026-11-29) – Strenger Ballistik-Check bei niedriger Diffusion (`soliton_strict`)

### Setup
- **Hypothese:** Bei niedriger Diffusion ($\alpha = 0.02, \beta = 0.005$) und strengem Transport-Kriterium (`soliton_strict`: `motion = 0`, sobald `shifted_corr <= corr_0`, `lag = 8`) findet die Suche kohärent wandernde Pakete; parallel wird `build_harvester_genome` (`PULL N0`) als Existenzbeweis geprüft.
- **Skript:** `experiments/evolve_physics.py --mode soliton_strict --topology both --pop 48 --gens 30 --warmup 50 --window 120 --alpha 0.02 --beta 0.005 --seed 101`

### Quantitative Ergebnisse

| Lauf / Check | Gitter (Zellen) | Fit | Struct | Act | Comp | Crit | Motion | `corr_0` | `ShCorr` (`Shift`) | $\max(R)$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Evolution (30 Gen.) | `Ring1D(32)` | `0.0000` | `0.809` | `0.903` | `0.974` | `0.000` | `0.000` | `—` | `0.038` (`N1*4`) | `—` |
| Skalierung | `Ring1D(64)` | `0.0000` | `0.775` | `0.854` | `0.948` | `0.000` | `0.000` | `0.950` | `0.079` (`N1*2`) | `3.764` |
| Evolution (30 Gen.) | `Tri2D(8x8)` (`64`) | `0.0000` | `0.855` | `0.963` | `0.859` | `0.000` | `0.000` | `—` | `0.145` (`N0*4`) | `—` |
| Skalierung | `Tri2D(32x32)` (`1024`) | `0.0000` | `0.847` | `0.911` | `0.912` | `0.000` | `0.000` | `0.883` | `0.165` (`N0*1`) | `7.981` |
| **Referenz: Harvester (`PULL N0`)** | `Ring1D(64)` | **`0.7584`** | `0.510` | `0.820` | `0.710` | `0.917` | **`0.921`** | `0.330` | **`0.937` (`N1*2`)** | `5.010` |
| **Referenz: Harvester (`PULL N0`)** | `Tri2D(32x32)` | **`0.4282`** | `0.203` | `0.403` | `0.630` | `0.302` | **`0.927`** | `0.223` | **`0.935` (`N3*2`)** | `2.766` |

- **Artefakte:** `experiments/genomes/strict_soliton_ring1d.json`, `experiments/genomes/strict_soliton_tri2d.json`.

### Zentrale Erkenntnisse aus Experiment 3
1. **Das Modell *kann* echte Wanderwellen in 1D und 2D (`ShCorr = 0.937` / `0.935`):** Bei $\alpha = 0.02, \beta = 0.005$ erzeugt bereits das 16-Befehle-Programm `build_harvester_genome` (`PULL N0` überall) kohärente Dichtewellen, die mit `0,25 Zellen/Takt` über den Torus laufen (`ShCorr = 0.937` in 1D, `0.935` in 2D vs. `corr_0 = 0.330` bzw. `0.223`). Ursache ist das Energy-Clocking: Die leergesaugte Rückseite der Welle verliert Rechenzeit, während die Vorderseite weiter taktet und anzieht.
2. **Warum die evolutionäre Suche scheiterte (`Fit = 0.0000` über 30 Generationen):** Die harte `0.0`-Klippe in `soliton_strict` (sobald `shifted_corr <= corr_0`) erzeugt eine flache **Fitness-Wüste ohne Gradienten** – alle 1.440 getesteten Zufalls-/Mutations-Genome blieben im stationären Regime (`corr_0 = 0.88–0.95`), sodass die Turnierselektion blind driftete.
3. **Konsequenz für Physik-Suche & Mehr-Feld-Erweiterung:**
   - Um ein einzelnes gerichtetes Soliton evolutionär zu finden, braucht es entweder eine glatte Zielfunktion ohne `0`-Klippe (oder Curriculum-Lernen).
   - Zugleich zeigt der Harvester-Befund die physikalische Grenze des Ein-Feld-Modells: Eine fest verdrahtete `PULL N0`-Welle bewegt sich nur **unidirektional** entlang einer Gitterachse. **Kollidierende Teilchen mit entgegengesetzten Impulsen und Impulserhaltung** erfordern entweder komplexe lokale Richtungs-Zustände (im `12-Bit`-Raum extrem schmales Nadelöhr) oder **explizite Mehr-Feld- / Austausch-Variablen mit eigenem Erhaltungssatz**.

---

## 6. Experiment 4 (2026-11-29) – Prio 2 (Stufe 1): Zelluläre Rechenaufgaben (NN-Analogie & NP-Miniatur)

### Setup
- **Gehirn-Netz:** `Tri2D(4x4)` (`16` Zellen) mit `BatchedTopology` (`src/topology.py`) und `(num_mods=2, mod_len=8)`-ROMs (`r_starve = 0.0`, `mutation_rate = 0.0`).
- **Wichtige Vorbeobachtung (Null-Stillstand):** Mit `init_mode="zero"` (`o = 0` überall) blieben `200 / 200` Zufallsgenome auf `parity4`, `compress_4to1` und `subset_sum4` komplett insensitiv gegenüber externen `i_down`-Eingaben (`0/200`). Erst ein deterministisches Nicht-Null-Startrauschen (`o_base` aus `Seed=777`, identisch über den Batch gekachelt) brach diese Symmetrie auf (`4/200`, `8/200`, `10/200` sensitive Startgenome in Gen 1).
- **Skript:** `experiments/evolve_compute.py --pop 40 --gens 60 --seed 42`.
- **Vergleichsmodi:** `hom` (1 geteiltes `2×8`-ROM), `het` (`16` zellspezifische `2×8`-ROMs) sowie `het_clock` (mit `Environment`-Energy-Clocking auf inneren Neuronen).

### Quantitative Ergebnisse

| Aufgabe | Modus | Train | Test (ungesehen) | Baseline | Zeit | Details |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `parity4` (4-Bit XOR) | `hom` | `0.500` | `0.500` | `0.500` | `5.8 s` | `uniq_pred=2` |
| `parity4` (4-Bit XOR) | `het` | `0.500` | `0.500` | `0.500` | `6.7 s` | `uniq_pred=2` |
| `parity4` (4-Bit XOR) | `het_clock` | `0.500` | `0.500` | `0.500` | `8.7 s` | `uniq_pred=2` |
| `compress_4to1` (16->4->16 Bit) | `hom` | `0.609` | `0.000` (exact) | `0.500` | `8.4 s` | `bit_acc=0.609`, `z_uniq=8/16` |
| `compress_4to1` (16->4->16 Bit) | `het` | `0.609` | `0.000` (exact) | `0.500` | `9.6 s` | `bit_acc=0.609`, `z_uniq=1/16` |
| `predict_fib` (mod 16 Rekurrenz) | `hom` | `0.821` | `0.679` | `0.654` | `26.8 s` | `train_ex=0.38`, `test_ex=0.06` |
| `predict_fib` (mod 16 Rekurrenz) | `het` | **`0.863`** | **`0.704`** | `0.654` | `30.9 s` | `train_ex=0.12`, `test_ex=0.12` |
| `subset_sum4` (40 Train / 24 Test) | `hom` | `0.775` | `0.458` | `0.500` | `8.9 s` | `pred1=17/40` vs `7/24` (Overfit) |
| `subset_sum4` (40 Train / 24 Test) | `het` | `0.750` | `0.375` | `0.500` | `10.0 s` | `pred1=20/40` vs `9/24` (Overfit) |
| `subset_sum4` (40 Train / 24 Test) | `het_clock` | `0.775` | **`0.667`** | `0.500` | `13.5 s` | `pred1=21/40` vs `16/24` |

- **Artefakte:** `experiments/brains/<task>_<mode>.json`.

### Erkenntnisse (NN-Analogie & Grenzen)
1. **Starke Parallele zu flachen NNs bei `parity4` (4-Bit XOR):** Da jedes einzelne Eingangsbit `0` Korrelation zur Gesamtparität hat, fehlt der evolutionären Suche über harte Bit-Ausgaben ein glatter Zwischen-Gradient (`0.500` Plateau trotz nicht-konstanter Ausgaben).
2. **Kompression (`compress_4to1`):** Das kompakte homogene Paar (`32` Befehle) entwickelte immerhin `8 / 16` verschiedene 4-Bit-Latentcodes (`z_uniq=8/16`), scheiterte in 60 Generationen aber an der gemeinsamen Encoder-Decoder-Kalibrierung (`0/16` exakte Rekonstruktionen; `0.609` entspricht der Bit-Schiefe des Datensatzes).
3. **Echte Generalisierung bei rekurrenter Vorhersage (`predict_fib`):** Ohne Zurücksetzen des Zellzustands zwischen Zeitschritten schlugen sowohl `hom` (`0.679`) als auch `het` (`0.704`, `12 %` exakte Treffer auf dem völlig disjunkten Test-Zyklus `(1, 3)` vs. `0 %` naiv) die Persistenz-Baseline (`0.654`).
4. **Overfitting vs. Energy-Clocking bei `subset_sum4`:** Mit `40` Trainingsbeispielen überfitteten `hom` (`0.775 -> 0.458`) und `het` (`0.750 -> 0.375`) klassisch. Auffällig: `het_clock` erreichte `0.775` Train und `0.667` Test (`16/24` korrekt, ausgeglichene Klassen) – ein erster Hinweis darauf, dass Energy-Clocking auf kleinem Datensatz regulierend bzw. schwellen-heuristisch wirken kann (statistische Überprüfung auf größerem Test-Split als nächster Schritt sinnvoll).

---

## 7. Experiment 5 (2026-11-29) – Statistische Ablationsstudie: Wirkt Energy-Clocking als Regularisierer?

### Ausgangshypothese & Versuchsaufbau
In Experiment 4 erreichte `het_clock` auf dem kleinen Test-Split (`N = 24`) `0.667` (`16/24`), während `hom` (`0.458`) und `het` (`0.375`) unter Zufallsniveau lagen. Um zu prüfen, ob Energy-Clocking tatsächlich als Regularisierer (ähnlich Dropout/Stochastic-Depth) Generalisierung auf `subset_sum4` verbessert oder ob `16/24` Kleinstichproben-Rauschen war, wurde [experiments/study_clocking_reg.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/study_clocking_reg.py) mit zwei Kontrollen erstellt (Implementierungs-Unterstützung in [src/compute_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/src/compute_tasks.py) durch Parametrisierung von `alpha`, `p_max`, `beta`):

1. **Re-Evaluation der gespeicherten Experiment-4-Gehirne** (`experiments/brains/subset_sum4_{hom,het,het_clock}.json`) auf einem frischen, balancierten Test-Split mit `N_test = 200` (`seed = 2026`, `pos = 0.500`).
2. **5-Seed × 5-Condition Ablationsstudie** (`seeds = (11, 22, 33, 44, 55)`, `Pop = 32`, `Gen = 40`, `Ticks = 10`, `Train = 60`, `Test = 200`, `N_pooled = 1000` je Bedingung):
   - `hom` (`(2, 8)`, ohne Clocking)
   - `hom_clock` (`(2, 8)`, `alpha = 0.05, p_max = 0.25, beta = 0.01`)
   - `het` (`(16, 2, 8)`, ohne Clocking)
   - `het_clock_static` (`(16, 2, 8)`, Clocking aktiviert, aber `alpha = 0.0, p_max = 0.0, beta = 0.0`)
   - `het_clock` (`(16, 2, 8)`, `alpha = 0.05, p_max = 0.25, beta = 0.01`)
   - Referenz-Heuristik auf `Test200`: `T <= sum(w)` (`Acc = 0.555`, `pred1 = 189/200`, `z = +1.56`).

### Ergebnisse 1: Re-Evaluation der Experiment-4-Gehirne auf `Test200`
| Modell | Exp4 Train (`N=40`) | Exp4 Test (`N=24`) | Frischer Test (`N=200`) | `pred1 / 200` | `z` vs. `0.50` |
|---|---|---|---|---|---|
| `subset_sum4_hom.json` | `0.775` | `0.458` | `0.550` (`110/200`) | `88/200` | `+1.41` |
| `subset_sum4_het.json` | `0.750` | `0.375` | `0.535` (`107/200`) | `99/200` | `+0.99` |
| `subset_sum4_het_clock.json` | `0.775` | `0.667` | **`0.460`** (`92/200`) | `100/200` | `-1.13` |

Der vermeintliche Vorsprung von `het_clock` auf `N = 24` (`0.667`) bricht auf `N = 200` vollständig auf `0.460` zusammen – ein klarer Nachweis für Kleinstichproben-Varianz bei `N = 24` (`SE ≈ 0.102`).

### Ergebnisse 2: 5-Seed × 5-Condition Ablation (`Train = 60`, `Test = 200`)
| Condition | Train (`mean ± std`) | Test200 (`mean ± std`) | Gap (`Train - Test`) | Best Test200 | Pooled `z` (`N=1000`) |
|---|---|---|---|---|---|
| `hom` | `0.653 ± 0.024` | `0.504 ± 0.037` | `+0.149` | `0.575` | `+0.25` |
| `hom_clock` | `0.660 ± 0.031` | `0.518 ± 0.034` | `+0.142` | `0.560` | `+1.14` |
| `het` | `0.687 ± 0.027` | `0.519 ± 0.031` | `+0.168` | `0.575` | `+1.20` |
| `het_clock_static` | `0.663 ± 0.024` | `0.501 ± 0.029` | `+0.162` | `0.545` | `+0.06` |
| `het_clock` | `0.667 ± 0.024` | `0.534 ± 0.047` | `+0.133` | `0.585` | `+2.15` |

Paarweise Seed-Differenzen auf `Test200`:
- `hom_clock - hom`: `mean = +0.0140 ± 0.0451` (pro Seed: `[+0.095, +0.030, -0.030, -0.015, -0.010]`)
- `het_clock - het`: `mean = +0.0150 ± 0.0459` (pro Seed: `[+0.100, +0.005, -0.040, +0.005, +0.005]`)

### Ehrliche wissenschaftliche Einordnung
1. **Kein belastbarer Regularisierungs-Nachweis:** Alle 5 Bedingungen überfitten die `60` Trainingsinstanzen massiv (Generalisierungs-Gap `+0.133` bis `+0.168`) und landen im Testmittel bei `0.501`–`0.534` – durchweg unterhalb der trivialen Heuristik `T <= sum(w)` (`0.555`).
2. **Marginaler Shift durch Clocking im Rauschen:** `het_clock` erreicht zwar das höchste Einzel-Testmittel (`0.534`, gepooltes `z = +2.15`) und den kleinsten Gap (`+0.133`), die paarweise Verbesserung über `het` (`+0.015 ± 0.046`) wird jedoch fast vollständig von einem einzigen Ausreißer (`seed = 11`: `+0.100`) getragen (3 von 5 Seeds zeigen nur `+0.005`, 1 Seed `-0.040`).
3. **Methodische Klarstellung (Population vs. Einzelnetz):**
   - In **Track A** ([experiments/evolve_compute.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_compute.py), [experiments/study_clocking_reg.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/study_clocking_reg.py)) und **Track B** ([experiments/evolve_physics.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_physics.py)) wird eine **ganze Population unabhängiger Netze** (`Pop = 32` bzw. `40`, Turnierselektion, Elitismus, Crossover, Mutation) gegeneinander evolviert – zusätzlich läuft jedes Netz mittels `BatchedTopology` parallel über alle Aufgabeninstanzen.
   - Im Unterschied dazu findet in **Track C** ([src/env.py](file:///C:/Users/thomas/Projekte/ProveNet/src/env.py) mit `r_starve > 0`) die Konkurrenz und Replikation **innerhalb eines einzelnen Netzes** zwischen benachbarten Zellen statt.

---

## 8. Experiment 6 (2026-11-29) – Generalisierungs-Leiter (Rolling Batches, Lexicase, Curriculum, L1 vs. L2)

### Ansatz & Architektur-Erweiterung
Um das Overfitting-Problem gezielt abzustellen und exakt einzugrenzen, bis zu welcher Komplexitätsstufe echte Generalisierung entsteht, wurde in [src/ladder_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/src/ladder_tasks.py) (getestet in [tests/test_ladder_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_ladder_tasks.py)) und [experiments/evolve_ladder.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_ladder.py) eine 4-stufige **Generalisierungs-Leiter** implementiert:

1. **Aufgaben-Leiter:** `sum2_eq` (`w0 + w1 == T`) $\rightarrow$ `subset_sum2` $\rightarrow$ `subset_sum3` $\rightarrow$ `subset_sum4` (jeweils exakt 50/50 balanciert, bei `sum2_eq` / `subset_sum2` zusätzlich mit harten Near-Miss-Negativbeispielen `±1, ±2`).
2. **Anti-Overfitting & Programmsynthese:**
   - **Rolling Batches:** Jede Generation (`1..250`) wird auf einem frisch gezogenen Trainingsbatch (`N = 128`) bewertet; `Val200` (`seed = 5555 + rung_idx`) dient nur zur Validierung alle 50 Generationen; `Test400` (`seed = 9999 + rung_idx`) wird einmalig ungesehen nach Laufende gemessen.
   - **Populations-Vektorisierung (`PopulationEvaluator`):** Komplette `Pop × Batch × Cells`-Matrix in einem `LayerStack`-Durchlauf (~10× schnellerer Durchsatz: ~50s für 250 Gen. auf `L1_het`, ~89s auf `L2_het`).
   - **Lexicase Selection + strukturierte Operatoren + Curriculum Warm-Start:** Elternwahl über zufällig permutierte Testfälle; gezielte ISA-Feldmutationen (`op`, `src_a/neg_a`, `src_b/neg_b`) und Modul-/Zell-Crossover; Übernahme der Top-Genome auf die nächste Stufe.
3. **Ebenen-Ablation:** Direkter Vergleich zwischen **1-Layer (`L1_het`)** (ROM steuert `L0` direkt) und **2-Layer (`L2_het`)** (`L1`-Output steuert `L0`-Befehlswort).

### Gemessene Ergebnisse (`Pop = 64`, `Gen = 250`, `Batch = 128`, `Ticks = 12`, `seed = 42`, Gesamtlaufzeit `559.69s`)

| Mode | Task | Val200 | Test400 | `z` vs. `0.50` | Base (`T <= sum`) | Base (`LSB`) | Dauer |
|---|---|---:|---:|---:|---:|---:|---:|
| `L1_het` | `sum2_eq` | `0.900` | **`0.900`** (`360/400`, `pred1=224`) | **`+16.00`** | `0.767` | `0.775` | `51.11s` |
| `L1_het` | `subset_sum2` | `0.690` | **`0.672`** (`269/400`, `pred1=227`) | **`+6.90`** | `0.690` | `0.547` | `50.81s` |
| `L1_het` | `subset_sum3` | `0.615` | `0.510` (`204/400`, `pred1=212`) | `+0.40` | `0.652` | `0.515` | `50.82s` |
| `L1_het` | `subset_sum4` | `0.590` | `0.522` (`209/400`, `pred1=205`) | `+0.90` | `0.575` | `0.490` | `50.19s` |
| `L2_het` | `sum2_eq` | `0.600` | `0.512` (`205/400`, `pred1=207`) | `+0.50` | `0.767` | `0.775` | `88.04s` |
| `L2_het` | `subset_sum2` | `0.580` | `0.525` (`210/400`, `pred1=252`) | `+1.00` | `0.690` | `0.547` | `90.30s` |
| `L2_het` | `subset_sum3` | `0.585` | `0.468` (`187/400`, `pred1=223`) | `-1.30` | `0.652` | `0.515` | `88.76s` |
| `L2_het` | `subset_sum4` | `0.580` | `0.540` (`216/400`, `pred1=110`) | `+1.60` | `0.575` | `0.490` | `89.56s` |

Lernkurve von `L1_het` auf `sum2_eq` (`ValTop`): `Gen 50: 0.650` $\rightarrow$ `Gen 100: 0.640` $\rightarrow$ `Gen 150: 0.680` $\rightarrow$ `Gen 200: 0.810` $\rightarrow$ `Gen 250: 0.900`. Gespeicherte Genome: `experiments/brains/ladder_{L1_het,L2_het}_{sum2_eq,subset_sum2,subset_sum3,subset_sum4}.json`.

### Erkenntnisse aus der Leiter
1. **Echte algorithmische Generalisierung bewiesen (`L1_het` auf `sum2_eq`):** Mit Rolling Batches + Lexicase Selection lernt `L1_het` innerhalb von 250 Generationen (`51s`) eine echte verallgemeinernde Lösung für `w0 + w1 == T` (`Test400 = 0.900`, `z = +16.00`) und schlägt beide trivialen Baselines (`0.767` / `0.775`) klar. Das Overfitting ist durch Rolling Batches vollständig ausgeschaltet (`Val200 = 0.900 == Test400 = 0.900`).
2. **Klare Überlegenheit von `L1` gegenüber `L2` im Bootstrapping:** Während `L1_het` direkt `L0`-Befehle evolviert und `0.900` erreicht, scheitert `L2_het` in 250 Generationen bereits an `sum2_eq` (`0.512`), weil `L1` zunächst einen dynamischen Befehlsstrom für `L0` lernen muss, bevor `L0` sinnvoll rechnen kann (Indirektions-Barriere).
3. **Wo die Generalisierungs-Grenze aktuell liegt:** Bei `subset_sum2` übertrifft `L1_het` zwar Zufall deutlich (`0.672`, `z = +6.90`), fällt aber auf das Niveau der Schwellen-Baseline (`0.690`) zurück – die 3-fach-Fallunterscheidung `(w0 == T) OR (w1 == T) OR (w0+w1 == T)` wird noch nicht stabil als exakte Verzweigung gefunden; ab `subset_sum3` / `subset_sum4` bleibt das diskrete binäre 0/1-Signal zu spärlich (`0.510` / `0.522`).

---

### Vorgemerkte nächste Forschungsrichtung: Kontinuierliche Aufgaben (Kompression & Vorhersage)
Auf ausdrücklichen Benutzerwunsch für den nächsten Schritt vorgemerkt:
- Kontinuierliche bzw. graduelle Fehlerfunktionen (z. B. MAE/MSE auf numerischer Kompression & Sequenz-Vorhersage wie `compress_4to1` / `predict_fib` und verallgemeinerten Zeitreihen) mit **Rolling Batches**, **`L1_het`**, **Populations-Batching** und **Lexicase / Epsilon-Lexicase Selection** untersuchen – da kontinuierliche Fehlerlandschaften deutlich glattere Fitnessgradienten bieten als binäre `0/1`-NP-Entscheidungsprobleme.

---

## 9. Experiment 7 (2026-11-29) – Kontinuierliche Aufgaben (Filter, Extrapolation, Online-Vorhersage, 4:1-Autoencoder mit Epsilon-Lexicase)

### Versuchsaufbau & Implementierung
Zur Untersuchung der Analogie zu Neuronalen Netzen auf graduellen 8-Bit-Aufgaben (`0..255`) wurden [src/continuous_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/src/continuous_tasks.py), [tests/test_continuous_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_continuous_tasks.py) und [experiments/evolve_continuous.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_continuous.py) aufgebaut:

1. **4 kontinuierliche 8-Bit-Aufgaben:**
   - `smooth_avg4`: Mittelwert-Tiefpass `floor((w0 + w1 + w2 + w3) / 4)`.
   - `extrapolate_lin`: Lineare Sequenz-Extrapolation `[x0, x0+d, x0+2d] -> x0+3d` (`x0 in [100, 155]`, `d in [-30, 30]`).
   - `predict_fib_online`: Rekurrente Online-Vorhersage `s_t = (s_{t-1} + s_{t-2}) mod 256` über `seq_len = 10` (`3` Ticks/Schritt).
   - `autoenc_4to1`: 4:1-Kompression einer 4-Wort-Rampe über einen `1×8`-Bit-Engpass (`z`) zwischen getrennt evolviertem Encoder und Decoder (`8` Ticks je Stufe).
2. **Methodik (`Pop = 64`, `Gen = 200`, `Rolling Batch = 64`, `Val200`, ungesehener `Test400`, `seed = 42`):**
   - Vollständig vektorisierter `ContinuousEvaluator` (`Population × Batch × Zellen`), MAD-basierte `epsilon_lexicase_select` auf dem MAE-Fehler, direkte Selektion nach minimalem `Val200-MAE` ohne Hilfs-Strafen oder Diversitäts-Boni, Vergleich `L1_het` vs. `L2_het`.

### Gemessene Ergebnisse (`Test400`, Gesamtlaufzeit `347.24s`)

| Mode | Task | ValMAE | TestMAE | Test `R²` | Close5 | Spezifische Baseline (MAE / `R²`) | `ConstMAE` | Dauer |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `L1_het` | `smooth_avg4` | `27.82` | `28.36` | `+0.070` | `0.140` | `copy_x0` (`53.73` / `-1.999`) | `29.27` | `23.80s` |
| `L1_het` | `extrapolate_lin` | `21.03` | **`20.86`** | **`+0.800`** | `0.145` | `persist_x2` (`15.14` / `+0.902`) | `47.70` | `23.42s` |
| `L1_het` | `predict_fib_online` | `63.83` | `64.75` | `-0.012` | `0.043` | `persist_st` (`86.52` / `-1.041`) | `64.41` | `54.42s` |
| `L1_het` | `autoenc_4to1` | `36.08` | `39.13` | `-0.005` | `0.069` | `mean_only` (`18.39` / `+0.738`) | `38.99` | `32.17s` |
| `L2_het` | `smooth_avg4` | `29.77` | `29.80` | `-0.031` | `0.113` | `copy_x0` (`53.73` / `-1.999`) | `29.27` | `40.69s` |
| `L2_het` | `extrapolate_lin` | `22.18` | `23.25` | `+0.693` | `0.165` | `persist_x2` (`15.14` / `+0.902`) | `47.70` | `39.38s` |
| `L2_het` | `predict_fib_online` | `63.95` | `64.54` | `-0.007` | `0.041` | `persist_st` (`86.52` / `-1.041`) | `64.41` | `80.80s` |
| `L2_het` | `autoenc_4to1` | `36.38` | `39.42` | `-0.033` | `0.076` | `mean_only` (`18.39` / `+0.738`) | `38.99` | `52.49s` |

Hinweis zu `autoenc_4to1`: Sowohl bei `L1_het` als auch bei `L2_het` kollabierte der Engpass auf **`z_uniq = 1/256`**. Gespeicherte Genome: `experiments/brains/cont_{L1_het,L2_het}_{smooth_avg4,extrapolate_lin,predict_fib_online,autoenc_4to1}.json`.

### Ehrliche wissenschaftliche Einordnung (Kontrast zu Neuronalen Netzen)
1. **Kein Overfitting durch Rolling Batches:** `ValMAE` und `TestMAE` liegen auf allen 8 Läufen eng beieinander (`z. B. extrapolate_lin: 21.03 -> 20.86`, `smooth_avg4: 27.82 -> 28.36`).
2. **Echte Signalverfolgung bei linearer Struktur (`extrapolate_lin`), aber hinter Persistenz:** Sowohl `L1_het` (`TestMAE = 20.86`, `R² = +0.800`) als auch `L2_het` (`TestMAE = 23.25`, `R² = +0.693`) schlagen die konstante Mittelwert-Baseline (`MAE = 47.70`) massiv und lernen, dem korrelierten Eingabesignal zu folgen – bleiben in 200 Generationen aber noch hinter der direkten Persistenz-Baseline (`persist_x2`: `MAE = 15.14`, `R² = +0.902`) zurück.
3. **Konstant-Attraktor- und Engpass-Kollaps ohne Struktur-Anreize:** Unter reiner MAE-Minimierung konvergieren `predict_fib_online` (stark oszillierend durch `mod 256`) und `autoenc_4to1` (`z_uniq = 1/256`) auf sichere Mittelwert-Attraktoren (`~128`, `R² ≈ 0`). Beim Autoencoder verhindert die fehlende Entropie-/Code-Nutzungs-Belohnung auf `z`, dass Encoder und Decoder einen gemeinsamen Code aufbauen.
4. **Kern-Unterschied zu klassischen NNs:** Eine kontinuierliche Fehlerfunktion im *Output* macht die **Genom-Landschaft eines diskreten 12-Bit-ISA-Rechners nicht glatt** – einzelne Opcode- oder Bit-Mutationen springen diskontinuierlich zwischen Operationen (`ADD`, `XOR`, `SHR`, `MOD`), sodass evolutionäre Suche hier fundamental anders arbeitet als Gradientenabstieg auf differenzierbaren Gewichten.

---

## 10. Experiment 8 (2026-11-29) – Mechanistische Sezierung von `ladder_L1_het_sum2_eq.json` & Vergleich `L1_hom` vs. `L1_het`

### Werkzeuge & Umfang
Für die kausale Analyse zellulärer Gehirne wurden [src/dissect.py](file:///C:/Users/thomas/Projekte/ProveNet/src/dissect.py), [tests/test_dissect.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_dissect.py) und [experiments/dissect_sum2_eq.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/dissect_sum2_eq.py) implementiert (inkl. erschöpfender Prüfung aller `15 × 15 × 29 = 6.525` Eingabetripel von `sum2_eq`). Zusätzlich wurde `L1_hom` (`16` geteilte 12-Bit-Wörter über alle 16 Zellen) über [experiments/evolve_ladder.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_ladder.py) (`--modes L1_hom --tasks sum2_eq --pop 64 --gens 250 --batch 128 --ticks 12 --seed 42`) gegen `L1_het` (`256` Wörter) verglichen.

### Befunde der Sezierung (`ladder_L1_het_sum2_eq.json`)
1. **Späte Kipp-Konvergenz über 12 Takte (`Test400`, `seed = 9999`):**
   - In den Takten `1..11` bleibt Ausgangszelle `15` auf konstant `0/400` (`t = 1..3, 9..11`) bzw. `400/400` (`t = 4..8`) = jeweils `0.5000` Accuracy.
   - Erst bei **Takt `12`** schlägt `Zelle 15` über `0:3 OR(down, N1)` (`N1(15) = Zelle 8`) auf **`0.9000`** (`360/400`, `pred1 = 224/400`) um.
2. **Erschöpfende Wahrheitstabelle (`6.525` Tripel):**
   - `OverallAcc = 0.8095` (`5282/6525`), **`TPR = 0.9289`** (`209/225` Treffer auf echten Summen `T == w0 + w1`), **`TNR = 0.8052`** (`5073/6300`), `BalancedAcc = 0.8671`.
   - **`P(pred=1)` als Funktion von `diff = T - (w0 + w1)`:**
     - **Perfekte Paritäts-Trennung:** Über **alle** ungeraden `diff` (`±1, ±3, ±5, ±7` sowie beide Ränder `odd: 0/781` bzw. `0/781`) beträgt `P(pred=1)` exakt **`0.000`**!
     - **`diff = 0`:** `0.929` (`209/225`).
     - **Aliasing bei `diff = ±8`:** **`diff = -8 -> 0.931` (`176/189`)** und **`diff = +8 -> 0.921` (`174/189`)**! Gerade Zwischenwerte (`±2, ±4, ±6`) liegen bei `0.176..0.405`; beide Außenbereiche (`|diff| > 8`, gerade) bei `0.411` (`< -8`) und `0.347` (`> +8`).
   - **Systematische `16` False Negatives (`T == w0 + w1, pred = 0`):** Alle gemeldeten Fälle erfüllen exakt `w0 ≡ 1 (mod 4)` und `w1 ≡ 1 (mod 4)` (z. B. `(1, 1, T=2)`, `(1, 5, T=6)`, …, `(13, 9, T=22)`).
3. **Kausale Mechanismus-Erklärung (`51 / 256` Befehle nach exaktem Pruning):**
   - **15 von 16 Zellen aktiv:** Nur `Zelle 3` ist `unused` (gleichzeitiges Stummschalten auf allen `6.525` Tripeln ergibt `Diff = 0.000000`); `0` `const_anchor`-Zellen. Exaktes Pruning ([ladder_L1_het_sum2_eq_pruned.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/ladder_L1_het_sum2_eq_pruned.json)) reduziert das Programm von `256` auf **`51` Nicht-NOP-Befehle (`19.9 %`)** bei bitgenau identischen `6.525` Ausgaben.
   - **Wie die Verzweigung entsteht:** In `Zelle 8` entscheidet `0:4 JUMP(~N0)` über den Nachbarwert `N0(8) = Zelle 9` (in Takt `6`/`7`). Weil `JUMP` mit `offset = int16(~Zelle 9)` modulo **`mod_len = 8`** rechnet, landet z. B. `(5, 8, T=13)` (`~Zelle 9 = 0xF743`, `-2237`) und `(1, 1, T=8)` (`~Zelle 9 = 0xF74B`, `-2229`) auf `pc = 7`, überspringt `0:6 ADD(N1, ~N5)` und hält `Zelle 8 = 0xFFFF` (`pred = 1`), während `(5, 8, T=15)` (`~Zelle 9 = 0xF741`, `-2239`) auf `pc = 5` landet, `0:6 ADD` ausführt und `0x0000` (`pred = 0`) liefert. **Die modulare `JUMP % 8`-Arithmetik erklärt das `±8`-Aliasing direkt kausal.**
4. **Geteiltes vs. individuelles ROM (`L1_hom` vs. `L1_het` auf `sum2_eq`):**
   - `L1_hom` (`16` Befehle = `24 Bytes` geteilt über alle 16 Zellen) erreicht `Val200 = 0.815`, **`Test400 = 0.810`** (`324/400`, `pred1 = 256/400`, **`z = +12.40`**, `42.07s`) – übertrifft beide Trivial-Baselines (`0.767` / `0.775`), liegt aber `9,0` Prozentpunkte hinter `L1_het` (`0.900`, `z = +16.00`). Artefakt: [ladder_L1_hom_sum2_eq.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/ladder_L1_hom_sum2_eq.json).

---

## 11. Architektur-Synthese & Verbindungspunkte zu `NetResearch` + Roadmap

Die parallele Einsicht in `C:\Users\thomas\Projekte\NetResearch\` (`README.md`, `STAND.md`, `PHASE_D.md`, `netresearch/spec.py`, `netresearch/models/grid.py`) zeigt sechs unmittelbare strukturelle Brücken zwischen den beiden Plattformen:

1. **Geteilte vs. individuelle Gittermodule (`layer_s` vs. `layer_i` $\leftrightarrow$ `L1_hom` vs. `L1_het`):**
   - In `NetResearch` erreicht ein geteiltes Modul (`layer_s`, `101k` Param.) dieselbe Leistung wie ein gleich breites individuelles Netz (`layer_iw`, `1879k` Param.), weil jede Zelle einen breiten Zustandsvektor (`52`/`26` Floats) besitzt und orthogonale Teilräume für verschiedene Gitterrollen nutzt (Gradienten-Cosinus ≈ `0`).
   - In `ProveNet` besitzt jede Zelle nur **ein einzelnes `uint16`-Register `o` (`16 Bit`)** als Ausgangsbreite. Deshalb gewinnt `L1_het` (`0.900`) gegenüber `L1_hom` (`0.810`): Ein geteiltes `16`-Wort-ROM mit nur einem Ausgangswort je Zelle hat weniger Spielraum für rollenspezifisches Multiplexing. Mehrere Zustandswörter bzw. ein lokales Scratchpad je Zelle in `ProveNet` wäre der direkte Test dieser Hypothese.
2. **Identischer Null-Start-Befund in beiden Systemen:**
   - Sowohl `NetResearch` (`hier_s`: Null-Initialisierung legte den rekurrenten Pfad still $\rightarrow$ gelöst durch Zufalls-Start) als auch `ProveNet` (Exp. 4: `init_mode="zero"` führte bei `200/200` Zufallsgenomen zur Input-Blindheit $\rightarrow$ gelöst durch deterministisches Nicht-Null-`o_base`) entdeckten unabhängig denselben Symmetrie-Deadlock.
3. **Plateaus durch fehlende Zwischenziele (`STAND.md` $\leftrightarrow$ Exp. 6):**
   - In `NetResearch` bricht `match_shift` allein (`0.00`) bei Gittern ab, springt mit Hilfszielen/Curriculum aber auf `0.97–1.00`. Analog bricht in `ProveNet` die Leiter ab `subset_sum2` / `subset_sum3` auf flachen Binärzielen ab $\rightarrow$ explizite Zwischenziele auf definierten Gitterzellen sind ein naheliegender nächster Hebel.
4. **Modulative Hierarchie statt Opcode-Synthese (`Bus` / `freeze:pcell` $\leftrightarrow$ `L2` in `ProveNet`):**
   - `NetResearch` nutzt zwischen Modulen/Schichten add, mul, gate, FiLM und lokale Port-Verbindungen (`freeze:pcell`) statt roher Funktionsersetzung. Für `ProveNet` folgt daraus direkt: `L1` sollte nicht `L0`-Opcodes überschreiben müssen, sondern `L0`'s **aktives Modul (`mod`)** oder einen lesbaren **`up`-Datenkanal** modulieren, während `L0` ein eigenes ROM behält.
5. **Backprop-freies Online-Lernen (`PHASE_D.md`) & gemeinsame Benchmark-Schnittstelle (`spec.py`):**
   - `NetResearch` Phase D entdeckt per ES eine lokale **Drei-Faktor-Lernregel** (`Eingang × Ausgang × globaler Verlustverlauf ΔS`) für schnelle Zusatzgewichte `F`. Umgekehrt könnte ein schnelles `ProveNet`-Gitter mittelfristig über einen Adapter auf dieselbe `NetResearch`-Schnittstelle (`3×16×16` rein $\rightarrow$ `64` Logits raus) getestet werden.
6. **Egozentrischer Bezugsrahmen für Welt-Aufgaben (`STAND.md`):**
   - `NetResearch` zeigt empirisch: Spieler-zentrierte Ausschnitte erreichen `98 %`, feste globale Bilder scheitern fast immer. Für **Embodied Brains** in `ProveNet` sollten Sensoren von Beginn an **agentenzentriert** aufgebaut werden.

### Vorgemerkte nächste Experimente (Prioritäten-Backlog)
1. **Modulative `L2`-Hierarchie** (`L0` behält eigenes ROM, `L1` steuert Modulwahl / `up`-Port statt roher Opcodes) $\rightarrow$ Test auf `sum2_eq`, `subset_sum2` und Gedächtnisaufgaben.
2. **Embodied Agenten in Mini-Welt** (agentenzentrierte Sensoren, Chemotaxis $\rightarrow$ T-Maze mit Gedächtnis $\rightarrow$ Co-Evolution in gemeinsamer Arena).
3. **Zellulärer InfoMax gegen Bottleneck-Kollaps** (`autoenc_4to1` mit Entropie-/Distanz-Term auf `z`).
4. **Morphogenese / Zellen mit kleinem lokalem Notizblock** (`L1_hom` mit geteiltem Genom + Entwicklungstakten).

---

## 12. Architektonische Leitlinie (Single-Top-ROM-Reduzierbarkeit) & Experiment 9 (2026-11-29) – Agentenzentrierte Mini-Welt (`forage`, `obstacles`, `tmaze_mem`)

### Architektonische Leitlinie: Beweisbarkeit durch Reduktion auf die oberste ROM-Ebene
Auf ausdrücklichen Design-Grundsatz des Nutzers festgehalten:
- Die Kern-Eigenschaft von **ProveNet**, dass ein Gesamtsystem streng auf ein einziges oberstes **ROM ($L_{K-1}$)** zurückgeführt werden kann (`L0` besitzt kein verstecktes eigenes ROM, sondern wird rein nach unten gereicht und verifiziert), bleibt die **Hauptlinie** für formale Analysierbarkeit und Beweisbarkeit.
- Alternative Mehr-ROM-Kopplungen (z. B. `L0` mit eigenem ROM unter modulativem `L1`-Port) werden bewusst als separater Engineering-Zweig abgegrenzt, damit die Single-Top-ROM-Invariante im Vergleich nie verwischt wird.

### Versuchsaufbau Mini-Welt (`src/mini_world.py`, `experiments/evolve_world.py`)
Umgesetzt in [src/mini_world.py](file:///C:/Users/thomas/Projekte/ProveNet/src/mini_world.py), getestet in [tests/test_mini_world.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_mini_world.py) und evaluiert über [experiments/evolve_world.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_world.py):
- **Egozentrische Schnittstelle (`Cells 0..6` rein, `Cell 15 & 3` raus):**
  - Sensoren relativ zur Blickrichtung (`0..3`): `scent_front`, `scent_left`, `scent_right` (radialer Manhattan-Duft), `wall_front`, `wall_left`, `wall_right` (`0` / `255`), sowie `cue` (in `tmaze_mem` **nur** in Weltschritten `t in {0, 1}`: `1` = linkes Ziel, `255` = rechtes Ziel; ab `t >= 2` exakt `0`).
  - Motor-Aktionen (`o[0, 15] & 3`): `0 = FORWARD`, `1 = TURN_LEFT`, `2 = TURN_RIGHT`, `3 = STAY`.
  - Persistenter Gehirnzustand (`o, cond, pc, mod`) über alle Weltschritte hinweg (`3` Gehirntakte pro Weltschritt).
- **3 Aufgaben (Rolling Training Batch `32`, Selektion auf `Val100`, einmalige Messung auf `Test200`, `Pop = 64`, `Gen = 150`, `seed = 42`):**
  1. `forage` (`11×11`, `28` Schritte, bis `8` wechselnde Futterziele).
  2. `obstacles` (`11×11`, `32` Schritte, Barriere in Zeile `5` mit Lücke links oder rechts – klassische lokale Duft-Falle für `GreedyScent`).
  3. `tmaze_mem` (`9×9`, `18` Schritte, Stiellänge `{5, 6, 7}`, Signal verschwindet ab `t >= 2`, beide Enden sind terminale Felder $\rightarrow$ gedächtnislose Strategien auf `0.500` gedeckelt).
- **Vergleich zweier/dreier Single-Top-ROM-Modi:** `L1_het` (`256` Wörter), `L1_hom` (`16` geteilte Wörter) und `L2_het` (reine oberste ROM-Ebene `L1` steuert `L0`).

### Gemessene Ergebnisse (`Test200`, Gesamtlaufzeit `494.58s`)

| Mode | Task | ValScore | TestScore | `Test200 Success` | `Foods/Ep` | `Random` | `GreedyScent` | Dauer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `L1_het` | `forage` | `0.649` | `0.703` | **`0.555`** | **`0.61`** | `0.020` | `1.000` (`2.90`) | `50.47s` |
| `L1_het` | `obstacles` | `0.447` | `0.454` | **`0.310`** | `—` | `0.000` | `0.000` | `57.44s` |
| `L1_het` | `tmaze_mem` | `0.676` | `0.663` | `0.495` | `—` | `0.000` | `0.500` | `33.49s` |
| `L1_hom` | `forage` | `0.481` | `0.392` | `0.315` | `0.34` | `0.020` | `1.000` (`2.90`) | `41.29s` |
| `L1_hom` | `obstacles` | `0.447` | `0.424` | `0.270` | `—` | `0.000` | `0.000` | `47.11s` |
| `L1_hom` | `tmaze_mem` | `0.923` | **`0.927`** | **`0.835`** | `—` | `0.000` | `0.500` | `28.23s` |
| `L2_het` | `forage` | `0.550` | `0.534` | `0.390` | `0.46` | `0.020` | `1.000` (`2.90`) | `84.19s` |
| `L2_het` | `obstacles` | `0.402` | `0.368` | `0.235` | `—` | `0.000` | `0.000` | `96.15s` |
| `L2_het` | `tmaze_mem` | `0.669` | `0.665` | `0.495` | `—` | `0.000` | `0.500` | `56.11s` |

Gespeicherte Genome: `experiments/brains/world_{L1_het,L1_hom,L2_het}_{forage,obstacles,tmaze_mem}.json`.

### Zentrale Erkenntnisse aus Experiment 9
1. **Überwindung lokaler Optima (`obstacles`):** Sowohl `Random` (`0.000`) als auch `GreedyScent` (`0.000`) bleiben frontal vor der Barriere hängen. Alle drei evolvierten Modi umrunden die Barriere durch die seitliche Lücke (`L1_het`: **`0.310`**, im ASCII-Trace auf Test-Episode `0` in `22` Schritten direkt ins Ziel dokumentiert; `L1_hom`: `0.270`; `L2_het`: `0.235`).
2. **Echtes Arbeitsgedächtnis mit nur `16` geteilten Befehlen (`L1_hom` auf `tmaze_mem` = `83.5 %`):** Auf `tmaze_mem` fällt der Hinweis `cue` nach Schritt `1` weg; jede gedächtnislose Strategie ist auf `0.500` begrenzt. **`L1_hom`** (`2 × 8 = 16` Wörter für alle 16 Zellen) durchbricht diese Mauer deutlich und erreicht auf `200` ungesehenen Test-Episoden **`0.835`** (`TestScore = 0.927`, in `28.23s`). `L1_het` und `L2_het` (`256` Wörter) fanden diese Speicher-Verriegelung im `16×`-größeren Suchraum in 150 Generationen noch nicht (`0.495`).
3. **Rollenverteilung in Embodied Brains (`L1_het` vs. `L1_hom` vs. `L2_het`):**
   - Bei räumlicher Sensor-Motor-Integration (`forage`) liegt heterogenes **`L1_het`** (`0.555`, `0.61` Futter/Epoche) klar vor `L2_het` (`0.390`) und `L1_hom` (`0.315`).
   - Im Gegensatz zu den statischen Arithmetik-Benchmarks (`Exp. 6`) lernt auch das reine Single-ROM-**`L2_het`** hier funktionierende Verhaltensweisen (`forage: 0.390`, `obstacles: 0.235`), bleibt hinter `L1_het` aber durch den schmaleren Optimierungspfad über `L1 -> L0` zurück.

---

## 13. Experiment 10 (2026-11-29) – Mechanistische Sezierung des `16`-Befehl-Arbeitsgedächtnisses (`world_L1_hom_tmaze_mem.json`) & Ausblick Co-Evolution (Brettspiele)

### Methodik & Werkzeuge
Um die konkrete Speicher-Mechanik des `83,5 %`-Erfolgs von `L1_hom` auf `tmaze_mem` aufzuklären, wurden [src/dissect.py](file:///C:/Users/thomas/Projekte/ProveNet/src/dissect.py) (mit `build_custom_tmaze_batch`, `rollout_world_trace`, `prune_world_genome_exact`, `run_tmaze_memory_transplant`) und [experiments/dissect_tmaze_mem.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/dissect_tmaze_mem.py) erstellt.

### Befunde der Sezierung (`2.11 s`)
1. **Exaktes Befehls-Pruning (`7 / 16` Befehle, `Mod 0` allein, `OOD identisch = True`):**
   Das geteilte `2×8`-ROM lässt sich verlustfrei (identische Aktionsfolgen über alle `6` kanonischen und alle `20` OOD-Episoden) auf **7 aktive Instruktionen** ausschließlich in `Mod 0` reduzieren ([world_L1_hom_tmaze_mem_pruned.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/world_L1_hom_tmaze_mem_pruned.json)):
   `0:XOR(N2, N4) | 1:OR(N2, N4) | 2:SHL(down, N3) | 3:ROL(N0, ~N3) | 4:SHR(~o, ~N5) | 5:SHR(N1, ~down) | 6:NOP | 7:ROR(N2, ~N0)` (`Mod 1` vollständig `NOP`).
2. **Kanonische 6-Episoden-Analyse (`5 / 6 = 83,3 %`):**
   - `start_r = 5`: `cue=1 -> Left (1,1)` (`10` Schritte, `[0,0,0,0,0,0,1,0,0,0]`), `cue=255 -> Right (1,7)` (`14` Schritte, `[0,0,2,0,0,0,1,0,0,0,2,0,0,0]`).
   - `start_r = 6`: `cue=1 -> Left (1,1)` (`10` Schritte), `cue=255 -> Right (1,7)` (`14` Schritte).
   - `start_r = 7`: `cue=1 -> Left (1,1)` (`10` Schritte), **`cue=255 -> Timeout@(1,4)` (`18` Schritte, einziger Fehler)**.
3. **Out-of-Distribution Korridor-Längen (`start_r = 3..12`, Stiellänge `2..11`):**
   - `start_r in {3, 5, 6}`: beide Cues gelöst (`YES`).
   - `start_r in {4, 7}`: `cue=1 -> Left (OK)`, `cue=255 -> Left` (`start_r=4`) bzw. `Timeout@(1,4)` (`start_r=7`).
   - `start_r in {8..12}` (`len = 7..11`): `cue=1` dreht bei `t=6` zu früh gegen die Westwand (`Timeout@(sr,4)`), `cue=255` löst bei `start_r in {8, 9, 11, 12}` sogar noch (`Right (1,7)`).
4. **Räumliche Lokalisation & Kausale Gehirn-Transplantation ("Embodied Memory"):**
   - **Schritte `t = 0, 1`:** Der einzige Unterschied im gesamten Gehirn liegt in **`d_o = [6]`** (`Zelle 6 = cue`-Sensor; `d_cond = []`, `d_pc = []`, `d_mod = []`).
   - **Transplantation nach `t = 1` (von `Right`-Donor in `Left`-Recipient, `start_r = 6`):**
     - `mode = all` und **`mode = o_only`** kippen den Agenten zu **`100 %`** auf **`Right (1,7)`** (`cond_only`, `pc_only`, `mod_only`, `pc_mod_only` bleiben bei `(1,1)`).
     - **Einzel-Zellen-Transplantation von ausschließlich Zelle `6` (`cells = (6,)`)** reicht exakt aus, um `Left -> Right` umzupolen!
   - **Warum Transplantation nach `t = 4` nichts mehr ändert (`0/16` Einzelzellen, `0/120` Paare) – die mechanistische Lösung:**
     Das Netz benutzt ein **echtes verkörpertes Gedächtnis (*Embodied Memory* / physische Verzögerungsleitung)**: Bei `cue = 1` läuft es durchgehend geradeaus bis zur T-Kreuzung und nutzt die feste `TURN_LEFT (1)`-Phase bei `t = 6` (`-> (1, 1)`). Bei `cue = 255` liest das `7`-Befehle-Programm in `t = 0, 1` das Bit in `Zelle 6.o`, feuert bei **`t = 2`** einmal `TURN_RIGHT (2)`, läuft `3` Schritte gegen die **rechte Gangwand** (physikalischer Puffer / Wartezustand), dreht bei **`t = 6`** (`TURN_LEFT (1)`) wieder nach Norden und erreicht damit die T-Kreuzung mit **4 Schritten Zeitversatz** genau dann, wenn die feste interne Uhr bei **`t = 10`** auf **`TURN_RIGHT (2)`** kippt (`-> (1, 7)`)!

---

### Vorgemerkte nächste Forschungsrichtung: Kompetitive Co-Evolution & Mini-Brettspiele
- **Mechanismus:** Echte 1-gegen-1-Spiele zweier Netz-Genome gegeneinander (mit Seitenwechsel Schwarz/Weiß pro Paarung) + **Hall-of-Fame-Archiv** historischer Champions (gegen zyklische „Stein-Schere-Papier“-Drift).
- **Einordnung über feste Benchmarks & Elo-Kalibrierung:** Jede Generation/Epoche wird gegen fest definierte Referenzen gemessen (`Random`, einfache Heuristik, exakter Negamax-Löser bzw. Alpha-Beta Suchtiefe `1..4`, analog OpenSpiel / Fogel *Blondie24* / Sipper-GP).
- **Kandidaten-Leiter (lokale Gitter-Isomorphie: `1 Brettfeld = 1 Gitterzelle`):**
  1. `3×3 Tic-Tac-Toe` (exakter perfekter Löser als Referenz).
  2. `5×5` / `6×6` *Breakthrough* oder *Mini-Dame* (Alpha-Beta Tiefe `1..4` als Elo-Skala).
  3. `5×5` *Atari-Go / Capture-Go* (Umzingeln & Fangen direkt über lokale Zellnachbarschaft).

---

## 14. Experiment 11 (2026-11-29) – Kompetitive Co-Evolution-Arena (`tictactoe`, `breakthrough5`, `capture_go5`)

### Aufbau & Methodik (`src/board_games.py`, `src/coevolution.py`, `experiments/evolve_arena.py`)
Umgesetzt in [src/board_games.py](file:///C:/Users/thomas/Projekte/ProveNet/src/board_games.py), [src/coevolution.py](file:///C:/Users/thomas/Projekte/ProveNet/src/coevolution.py), getestet in [tests/test_coevolution.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_coevolution.py) und ausgeführt über [experiments/evolve_arena.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_arena.py):

- **Gitter-Isomorphie (`1 Brettfeld = 1 Gitterzelle`):**
  - `tictactoe` (`3×3` in `HexGrid2D(4, 4)`, `max_plies = 9`).
  - `breakthrough5` (`5×5` in `HexGrid2D(6, 6)`, `max_plies = 40`, spielerzentriert gespiegelte kanonische Sicht `rf -> rf - 1`).
  - `capture_go5` (*Atari-Go / First-Capture* auf `5×5` in `HexGrid2D(6, 6)`, `max_plies = 25`).
  - Zell-Kodierung: `0 = leer`, `1 = eigener Stein`, `16 = Gegnerstein`, `255 = Brettrand`; Zugauswahl per `argmax` über legale Zielzellen in `L0.o` nach `Ticks = 6`.
- **Reines Self-Play ohne Bot-Supervision (`Pop = 32`, `Gen = 80`, `seed = 42`):**
  Jedes Genom spielt je Generation `6` symmetrische Partien gegen Populations-Peers plus bis zu `6` Partien gegen ein **Hall-of-Fame-Archiv** (max. `10` frühere Generationen-Champions, Update alle `10` Generationen).
- **Externe Kalibrierungs-Leiter (Bradley-Terry-Elo mit Bayes-Prior, verankert auf `Random = 1000.0`):**
  `10` deterministische Eröffnungen in beiden Farben (`20` Partien je Paar) gegen `random`, `heuristic`, `alphabeta_d2` sowie `perfect` (`tictactoe`) bzw. `alphabeta_d3` (`breakthrough5`, `capture_go5`).

### Kalibrierte Referenz-Bot-Elo-Leiter

| Spiel | `random` | `heuristic` | `alphabeta_d2` | `TopBot` (`perfect` / `alphabeta_d3`) |
|---|---:|---:|---:|---:|
| `tictactoe` | `1000.0` | `1423.3` | `1465.0` | `1470.3` (`perfect`) |
| `breakthrough5` | `1000.0` | `1621.2` | `1879.0` | `2005.8` (`alphabeta_d3`) |
| `capture_go5` | `1000.0` | `1646.8` | `1873.8` | `1873.8` (`alphabeta_d3`) |

### Co-Evolutions-Ergebnisse (`Gen 1 -> Gen 40 -> Gen 80`, Gesamtlaufzeit `323.42 s`)

| Spiel | Mode | Gen 1 Elo | Gen 40 Elo | Gen 80 Elo | `vs Random` | `vs Heuristic` | `vs AB(d=2)` | `vs TopBot` | Dauer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tictactoe` | `L1_hom` | `1131.8` | `1108.9` | `974.7` | `0.47` (`9W-1D-10L`) | `0.05` (`0W-2D-18L`) | `0.03` (`0W-1D-19L`) | `0.05` (`0W-2D-18L`) | `5.2s` |
| `tictactoe` | `L1_het` | `1027.0` | `1058.2` | **`1141.5`** | **`0.75`** (`14W-2D-4L`) | `0.05` (`0W-2D-18L`) | `0.15` (`0W-6D-14L`) | `0.05` (`0W-2D-18L`) | `5.9s` |
| `breakthrough5` | `L1_hom` | `1212.9` | `1670.9` | **`1670.9`** | **`1.00`** (`20W-0D-0L`) | **`0.65`** (`13W-0D-7L`) | **`0.05`** (`1W-0D-19L`) | `0.00` (`0W-0D-20L`) | `24.9s` |
| `breakthrough5` | `L1_het` | `1321.0` | `1529.4` | `1529.4` | **`1.00`** (`20W-0D-0L`) | `0.00` (`0W-0D-20L`) | `0.00` (`0W-0D-20L`) | `0.00` (`0W-0D-20L`) | `18.1s` |
| `capture_go5` | `L1_hom` | `1031.7` | `1031.7` | **`1212.8`** | **`0.80`** (`16W-0D-4L`) | `0.00` (`0W-0D-20L`) | `0.00` (`0W-0D-20L`) | `0.00` (`0W-0D-20L`) | `111.2s` |
| `capture_go5` | `L1_het` | `919.5` | `1045.7` | `1181.5` | `0.75` (`15W-0D-5L`) | `0.05` (`1W-0D-19L`) | `0.00` (`0W-0D-20L`) | `0.00` (`0W-0D-20L`) | `112.2s` |

Gespeicherte Champions: `experiments/brains/arena_{L1_hom,L1_het}_{tictactoe,breakthrough5,capture_go5}.json`.

### Erkenntnisse aus Experiment 11
1. **Durchbruch auf `breakthrough5` (`L1_hom` = `1670.9 Elo`, `+458 Elo` durch reines Self-Play):** Mit nur **16 geteilten 12-Bit-Befehlen** (`24 Bytes`!) schlägt `L1_hom` ohne jemals einen Bot im Training gesehen zu haben sowohl `Random` zu **`100 %` (`20–0`)** als auch den handgebauten 1-Ply-Lookahead `HeuristicBot` (`1621.2 Elo`) zu **`65 %` (`13W–7L`)** und nimmt `AlphaBeta(d=2)` bereits eine Partie ab (`1W–19L`).
2. **Warum Gewichtsteilung (`L1_hom`) bei Brettspielen dominiert:** Im Gegensatz zu asymmetrischen Schaltkreisen (`sum2_eq`, `forage`) gilt bei *Breakthrough* und *Capture-Go* auf jedem Brettfeld dasselbe lokale Muster-Gesetz – genau hier schlägt `L1_hom` im `16–36×` kleineren Suchraum das heterogene `L1_het` deutlich (`1670.9` vs. `1529.4` auf `breakthrough5`, `1212.8` vs. `1181.5` auf `capture_go5`).
3. **Wo die aktuellen Grenzen liegen:**
   - Auf `tictactoe` erfordert perfektes Spiel globale 3-in-a-Reihe-Projektion über 8 Linien (`L1_het` steigt auf `1141.5 Elo`, `75 %` vs. `Random`, `6` Remis gegen `AlphaBeta(d=2)`).
   - Auf `capture_go5` steigen beide Modi sauber über `Random` (`1000 -> 1212.8` bzw. `1181.5`), erreichen in `80` Generationen / `6` Ticks ohne gezieltes Takt- und Freiheits-Zählen aber noch nicht die taktische Lookahead-Stärke (`1647+`).

---

## 15. Experiment 12 (2026-11-29) – Mechanistische Sezierung von `arena_L1_hom_breakthrough5.json` (`1670.9 Elo`), Tie-Break-Ablation & De-Biased Co-Evolution

### Werkzeuge & Ziel
Um aufzuklären, wie ein geteiltes `16`-Wort-ROM `HeuristicBot` (`1621.2 Elo`) schlagen konnte und welchen Anteil die deterministische Zugreihenfolge (`rf = 1..4`) dabei hatte, wurden `tie_mode` (`"first"`, `"random"`, `"back_first"`) in [src/board_games.py](file:///C:/Users/thomas/Projekte/ProveNet/src/board_games.py) und [src/coevolution.py](file:///C:/Users/thomas/Projekte/ProveNet/src/coevolution.py) ergänzt sowie `trace_board_evaluation`, `prune_arena_genome_exact` ([src/dissect.py](file:///C:/Users/thomas/Projekte/ProveNet/src/dissect.py)) und [experiments/dissect_breakthrough.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/dissect_breakthrough.py) erstellt.

### Befunde der Sezierung (`88.22 s`)
1. **Exaktes Befehls-Pruning (`2 / 16` Befehle = `3 Bytes` aktive Logik):**
   Auf allen `583` einzigartigen Zuständen aus `80` Turnierpartien reduziert sich der Champion verlustfrei (bitgenau identische W/D/L `20W-0L`, `13W-7L`, `1W-19L`, `0W-20L`) auf genau **2 aktive Instruktionen** ([arena_L1_hom_breakthrough5_pruned.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/arena_L1_hom_breakthrough5_pruned.json)):
   - `Mod 0: 3:SET_ONE | 5:OR(o, down)` (alle übrigen `14` Slots `NOP`, `Mod 1` ungenutzt).
   - **Mechanismus (`Capture-First`):** Takt `4` (`SET_ONE`) setzt jedes Brettfeld auf `o = 1`; Takt `6` (`OR(o, down)`) verknüpft mit dem Feldinhalt: leeres Feld (`0`) $\rightarrow$ `1`, eigenes Feld (`1`) $\rightarrow$ `1`, **Gegnerfeld (`16`) $\rightarrow$ `17`**. Schlagzüge erhalten damit einheitlich Score `17`, alle ruhigen Züge einheitlich Score `1`.
2. **Taktische Analyse gegen `HeuristicBot` (`13W–7L`):**
   - `ProveNet` gewinnt **`4/10`** als `P1 (Nord)` und **`9/10`** als `P2 (Süd)` bei annähernd gleicher Partielänge (`21.1` vs. `21.6` Plies), schlägt aber spürbar aggressiver (**`6.15`** eigene Schläge vs. `4.90` beim `HeuristicBot` im Mittel).
3. **3-Wege Tie-Break-Ablation auf dem geprunten `2`-Befehle-Champion (`10` Eröffnungen × `2` Farben):**

| `tie_mode` | Kalibrierte Elo | `vs Random` | `vs Heuristic` | `vs AB(d=2)` | `vs AB(d=3)` |
|---|---:|---:|---:|---:|---:|
| `first` (Frontreihe `rf=1..4`) | **`1670.9`** | `1.00` (`20–0`) | **`0.65`** (`13–7`) | `0.05` (`1–19`) | `0.00` (`0–20`) |
| `random` (rein zufällig bei Gleichstand) | `1640.8` | `1.00` (`20–0`) | `0.45` (`9–11`) | `0.15` (`3–17`) | `0.00` (`0–20`) |
| `back_first` (Rückreihe `rf=4..1`) | `1665.8` | `1.00` (`20–0`) | `0.45` (`9–11`) | **`0.30`** (`6–14`) | `0.00` (`0–20`) |

   - **Ehrliche Einordnung des Tie-Break-Effekts:** Der Löwenanteil des Elo-Gewinns (`1000 -> 1640.8 Elo`) stammt **echt und allein aus dem evolvierten `Capture-First`-Schaltkreis** (`17` vs. `1`), nicht aus der Zugreihenfolge. Die `first`-Reihenfolge addiert speziell gegen `HeuristicBot` `+30 Elo` (`0.45 -> 0.65`), während umgekehrt `back_first` (kompakte Rückreihen-Verteidigung) gegen `AlphaBeta(d=2)` bis auf **`0.30` (`6W–14L`)** steigt!
4. **De-Biased Co-Evolution-Kontrolle (`tie_mode="random"` im Self-Play & Test, `Pop = 32`, `Gen = 80`):**
   - **`L1_hom` (`tie_mode="random"`, `36.0s`):** `Gen 1: 1529.4 -> Gen 40: 1556.8 -> Gen 80: 1561.1 Elo` — schlägt im Kopf-an-Kopf-Vergleich **`Random` (`0.95`, `19–1`)**, **`HeuristicBot` sogar zu `0.70` (`14W–6L`)**, `AB(d=2)` zu `0.05` (`1–19`) **und nimmt selbst `AlphaBeta(d=3)` (`2005.8 Elo`) einen Sieg ab (`0.05`, `1–19`)!** Das Ausgangsgitter (`0:ROR(~o,~N4) | 1:SET_ONE | 2:ADD(~N1,~N2) | 3:AND(N4,down)`) separiert erneut sauber **Gegnerfelder (`16`) vs. leer/eigen (`0`)** – reine Co-Evolution findet `Capture-First` also auch dann verlässlich, wenn kein `rf=1..4`-Tie-Break-Bias existiert. Artefakt: [arena_randtie_L1_hom_breakthrough5.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/arena_randtie_L1_hom_breakthrough5.json).
   - **`L1_het` (`tie_mode="random"`, `18.6s`):** `1529.4 Elo` (`1.00` vs. `Random`, `0.00` gegen Bots), [arena_randtie_L1_het_breakthrough5.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/arena_randtie_L1_het_breakthrough5.json).
   - **Offenes Potenzial:** Ein mehrstufiger Positions-Gradient (z. B. gegnerische Grundlinie `r = 0` höher bewerten als `r = 3`) entstand in `80` Generationen noch nicht; eine Kopplung mit gezielter Rand-Wellen-Ausbreitung (`CELL_EDGE = 255`) oder 1-Ply-Selbstbewertung wäre der nächste natürliche Schritt in Richtung `AlphaBeta(d=2, 3)`.

---

## 16. Experiment 13 (2026-11-29) – `6×6` Mini-Dame (`checkers6`): Isomorphe Hex-Einbettung, Afterstate-Bewertung & Sezierung

### Regeln, Isomorphie & Versuchsaufbau
- **Spielregeln (`checkers6` in [src/board_games.py](file:///C:/Users/thomas/Projekte/ProveNet/src/board_games.py)):** Klassisches `6×6` Mini-Dame auf den `18` dunklen Feldern `(r + c) % 2 == 0` (`6` Steine je Spieler, `max_plies = 80`) mit **Schlagzwang**, **Mehrfach-Sprungketten** und **Damen-Umwandlung** (`±1 -> ±2`, Sprungkette endet bei Umwandlung).
- **Exakte Diagonal-Isomorphie auf `HexGrid2D(4, 8)` (`32` Zellen):** Zeilen `r = 0..5`, dunkle Spalten `kc = c // 2` (`0..2`) bilden alle 4 Diagonalen eines Dame-Feldes exakt auf `{N1, N2, N4, N5}` ab (im Unit-Test über alle `18` Felder bewiesen). Zellkodierung: `0` leer, `1` eigener Stein, `3` eigene Dame, `16` Gegner-Stein, `48` Gegner-Dame, `128` Umwandlungs-Rand (`r_g = 7`), `255` Seiten-/Unterrand (`r_g = 6` oder `kc = 3`).
- **Dual-Evaluations-Modus in [src/coevolution.py](file:///C:/Users/thomas/Projekte/ProveNet/src/coevolution.py):** Direkter Vergleich zwischen **Policy-Bewertung** (`eval_mode="policy"`) und einem *Blondie24*-analogen **1-Ply-Afterstate-Brettevaluator** (`eval_mode="afterstate"`, Summe über die `18` bespielbaren Zellen `sum(L0.o[playable])`), durchweg strikt ohne Tie-Break-Verzerrung (`tie_mode="random"`, `Pop = 36`, `Gen = 100`, `Ticks = 6`, [experiments/evolve_checkers.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_checkers.py)).

### Kalibrierte Referenz-Leiter (`20` Partien/Paar, `2.62 s`) & Co-Evolutions-Ergebnisse

| Variante / Bot | Modus | Gen 1 Elo | Gen 50 Elo | Gen 100 Elo | `vs Random` | `vs Heuristic` | `vs AB(d=2)` | `vs AB(d=4)` | Laufzeit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `RandomBot` | Referenz | — | — | `1000.0` | — | — | — | — | — |
| `HeuristicBot` (1-Ply) | Referenz | — | — | `936.1` | — | — | — | — | — |
| `AlphaBetaBot(d=2)` | Referenz | — | — | `1407.2` | — | — | — | — | — |
| `AlphaBetaBot(d=4)` | Referenz | — | — | `1547.6` | — | — | — | — | — |
| **`L1_hom`** (`16` Wörter) | `policy` | `850.2` | `1134.8` | **`1194.6`** | `0.80` | `0.80` | **`0.20`** | **`0.05`** | `72.52 s` |
| `L1_het` (`512` Wörter) | `policy` | `1114.1` | `1005.0` | `1152.0` | **`0.85`** | `0.60` | `0.10` | `0.05` | `106.96 s` |
| **`L1_hom_val`** (`16` Wörter) | `afterstate` | `1040.7` | **`1223.6`** | `1174.1` | `0.80` | `0.80` (`0.88` @G50) | `0.10` (`0.20` @G50) | `0.03` (`0.10` @G50) | `249.59 s` |

Gespeicherte Champions: [checkers6_L1_hom.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/checkers6_L1_hom.json), [checkers6_L1_het.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/checkers6_L1_het.json), [checkers6_L1_hom_val.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/checkers6_L1_hom_val.json).

### Mechanistische Überraschungen aus Pruning & Probe-Suite
1. **Horizont-Effekt bereits in der Referenz-Leiter:** `HeuristicBot` (`936.1 Elo`) fällt auf `checkers6` unter `RandomBot` (`1000.0 Elo`), weil gieriges Vorrücken im 1-Ply-Lookahead ohne Prüfung gegnerischer Rückschläge direkt in 2-Ply-Doppelsprünge läuft. Erst Alpha-Beta-Suche (`AB(d=2) = 1407.2`, `AB(d=4) = 1547.6`) bricht diese Falle.
2. **Überraschung 1 (`L1_hom` Policy): Eine `4`-Befehle Piece-Square-Table aus `_o_base` + Schlagzwang (`1194.6 Elo`)!**
   - Verlustfreies Pruning auf `1001` Zuständen komprimiert `L1_hom` auf **`4 / 16` Befehle** (`mod0: pc0=AND(N1, N0), pc3=SHR(N5, ~N4), pc4=XOR(N3, ~N2), pc5=ROR(N4, N4)`) — **Pruned-Elo `1168.1`** mit **`0.17` gegen `AlphaBeta(d=4)`** (`0.72 vs Random`, `0.80 vs Heuristic`, `0.12 vs AB(d=2)`).
   - **Wie es funktioniert (Probe B & C belegen es exakt):** Keiner der `4` Befehle liest `down`; die Brettsumme (`1033394`) bleibt auf jedem Testbrett exakt konstant. Das ROM hasht den festen Zell-Startzustand `_o_base` in eine feste **Piece-Square-Prioritätstabelle**, die alle drei Umwandlungsfelder auf Reihe `0` (`65531, 65535, 65519`) sowie Zentrumszüge (`Startzug ((4,4), (3,3))`) hoch bewertet, während der **Schlagzwang** in `legal_moves` alle taktischen Schläge erzwingt. Unter `tie_mode="random"` entdeckt Co-Evolution diese extrem kompakte Hash-Tabelle, um Zufallszüge bei ruhigen Stellungen auszuschalten.
3. **Überraschung 2 (`L1_hom_val` Afterstate): Echte Stein-/Damen-Erkennung in `3` Befehlen (`1223.6` Peak-Elo)!**
   - Im Gegensatz zur Policy-Variante liest `L1_hom_val` tatsächlich `down` und den Rückwärts-Nachbarn `~N4` (`mod0: pc0=SET_ONE, pc3=OR(down, ~N4), pc4=OR(down, ~N4)`, verlustfrei geprunt auf **`3 / 16` Befehle** über `1262` Zustände -> **`1149.8 Elo`**) und erreicht bei Gen 50 **`1223.6 Elo`** (`0.88 vs Heuristic`, `0.20 vs AB(d=2)`, `0.10 vs AB(d=4)`).
   - **Probe B beweist echte semantische Bewertung:** `L1_hom_val` bewertet eigene Dame (`V(+2) = 29`) höher als eigenen Stein (`V(+1) = 27`) (`L0.o`-Startbrett: `[16, 17, 17, 17, 17, 17, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]`).
4. **Exakte Lokalisierung des `~200-Elo`-Gaps zu `AlphaBeta(d=2, 4)` (`Probe A`):**
   - Auf der Blunder-Sonde (sicheres Innenfeld `(4,2)->(3,3)` vs. direkt schlagbares Feld `(4,2)->(3,1)` mit Gegner auf `(2,0)`) wählt `L1_hom` falsch (`65519 < 65535`) und `L1_hom_val` bewertet beide exakt gleich (`43 == 43` als `TIE`). Eine koordinierte 2-Hop-Kreuzprüfung („Gegner schräg davor UND Rückraum leer“) über mehrere Nachbarschaftstakte entstand in `100` Generationen bei reinem 1-Ply noch nicht.

---

## 17. Experiment 14 (2026-11-29) – De-Biased `o_init="zero"` + Signed Afterstate (`int16`) & Symmetrische Drohungs-Sonden

### Umbauten & Setup
- **Null-Initialisierung (`o_init_mode="zero"`) & Power-of-2-Padding in [src/coevolution.py](file:///C:/Users/thomas/Projekte/ProveNet/src/coevolution.py):** Unterbindet den statischen `_o_base`-Koordinaten-Shortcut aus Experiment 13 – jede Information muss zwingend aus `down` und den Rändern (`128`/`255`) einwandern.
- **Vorzeichenbehaftete `int16`-Brettsumme (`signed_score=True`):** Erlaubt echte Strafwerte bei „hängenden Figuren“. Vergleich auf `checkers6` (`Pop = 36`, `Gen = 100`, `Ticks = 8`, `tie_mode = "random"`, [experiments/evolve_checkers_threat.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_checkers_threat.py)).

### Ergebnisse & Mechanistische Analyse

| Variante | Gen 1 Elo | Gen 50 Elo | Gen 100 Elo | Pruned-Elo (Wörter) | `vs Random` | `vs Heuristic` | `vs AB(d=2)` | `vs AB(d=4)` | Laufzeit |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `L1_hom_zero_policy` | `948.6` | `1031.4` | `1019.7` | `950.9` (`6/16` W.) | `0.47` (`0.40` pr.) | `0.72` (`0.53` pr.) | `0.03` (`0.07` pr.) | **`0.10`** (`0.05` pr.) | `99.33 s` |
| **`L1_hom_zero_signed`** | `1019.8` | `1222.0` | `1105.9` | **`1296.8` (`4/16` W.)** | `0.60` (**`0.95`** pr.) | **`0.93`** (`0.90` pr.) | `0.00` (**`0.17`** pr.) | `0.07` (`0.00` pr.) | `311.19 s` |

- **Symmetrische Blunder-Sonde (`Probe A-Left` vs. `Probe A-Right`):**
  - `L1_hom_zero_policy` (`mod0: pc0=ROR(~N5, ~N1), pc1=ROR(~N3, ~N5), pc2=SHR(down, N4), pc3=SHR(down, N4), pc4=XOR(N4, ~N2), pc6=ROL(N0, ~o)`) besteht **beide** symmetrischen Sonden gleichzeitig (**`Probe A-Left`: `65535 > 65534` `PASS`**, **`Probe A-Right`: `65534 > 65503` `PASS`**).
  - **`1296.8 Elo` mit 4 Befehlen durch verlustfreies Pruning (`L1_hom_zero_signed`):** Das Pruning auf `1.136` Zuständen (`16 -> 4` Befehle: `mod0: pc3=COND_LT(o, ~N5), pc4=OR(~o, ~N0), pc6=ADD(N3, down), pc7=XOR(down, ~N4)`) entfernt späte tie-bedingte Störbefehle und katapultiert die Elo von `1105.9` auf **`1296.8 Elo`** (`95 %` vs. `Random`, `90 %` vs. `Heuristic`, `17 %` vs. `AB(d=2)`). Auf `Probe A-Right` straft `XOR(down, ~N4)` den Zug in die nordöstliche Schlagfalle exakt um `-32` (`-1514` vs. `-1546`, `PASS`), bleibt auf `Probe A-Left` aber neutral (`-1514 == -1514` `TIE`). Artefakte: [exp14_checkers6_L1_hom_zero_policy.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp14_checkers6_L1_hom_zero_policy.json), [exp14_checkers6_L1_hom_zero_signed.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp14_checkers6_L1_hom_zero_signed.json).

---

## 18. Experiment 15 (2026-11-29) – *Blondie24* in ProveNet: 16-Wort-Blatt-Evaluator für 2-Ply-Suche

### Aufbau & Ko-Evolution (`eval_mode="minimax_d2"`)
- Statt die Baumsuche zu ersetzen, evolviert in [experiments/evolve_blondie.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_blondie.py) ein einziges geteiltes `16`-Wort-ROM (`L1_hom`, `o_init="zero"`, `signed_score=True`, `Ticks = 6`, `tie_mode = "random"`) als **Blatt-Bewertungsfunktion einer 2-Ply-Minimax-Suche** (`Pop = 24`, `Gen = 50`, Warmup `2.69 s` / Gen).

### Ergebnisse & Die 1-Befehl-Offenbarung (`SHR(~N2, ~down)`)
- **Elo-Sprung über `AlphaBeta(d=2)` (`1407.2`):** `Gen 1: 1075.7 -> Gen 25: 1416.3 -> Gen 50: 1455.9 Elo` (`470.8 s`).
- **Exaktes Pruning über `1.334` Zustände (`16 -> 1` Befehl = `1.5 Bytes`!):**
  - Verbleibendes ROM: **`mod0: pc5 = SHR(~N2, ~down)`** (alle anderen `15` Slots `NOP`) -> **`Pruned-Elo = 1465.9`** (`random = 1.00`, `heuristic = 1.00`, **`alphabeta_d2 = 0.42`**, **`alphabeta_d4 = 0.20`**)!
  - **Mathematik der 1-Befehl-Gewichtsfunktion:** Bei `o = 0` ist `~N2 = 0xFFFF`. `~down & 0x0F` ergibt für Leer (`0`), Gegner-Stein (`16`) und Gegner-Dame (`48`) stets Shift `15` (`0xFFFF >> 15 = 1`), für eigenen Stein (`1`) Shift `14` (`0xFFFF >> 14 = 3`, `+2`) und für eigene Dame (`3`) Shift `12` (`0xFFFF >> 12 = 15`, `+14`). **Eine einzige Maschineninstruktion erzeugt exakt die Material-Überlebensgewichtung `1 : 3 : 15`** (`Probe B`: `OwnKing=32, OwnMan=20, Empty=OppMan=OppKing=18`).

### Direkte Such-Duelle (`20` Partien/Paar): Asymmetrie vs. Zero-Sum-Korrektur

| Duell (`exp15_checkers6_blondie_d2.json`) | Unkorrigiert (Asymmetrisch) | Zero-Sum (`V_sym = V(b, p) - V(b, -p)`) |
|---|---:|---:|
| `GenomeAB(d=2)` vs. `AlphaBeta(d=2)` | `0W–0D–20L` (`0.00`) | **`7W–0D–13L` (`0.35`)** |
| **Zero-Shot Transfer:** `GenomeAB(d=4)` vs. `AlphaBeta(d=2)` | `2W–1D–17L` (`0.12`) | **`9W–1D–10L` (`0.47`)** |
| **Zero-Shot Transfer:** `GenomeAB(d=4)` vs. `AlphaBeta(d=4)` | `1W–3D–16L` (`0.12`) | **`5W–5D–10L` (`0.38`)** |

- **Mechanistische Einsicht:** Weil `SHR(~N2, ~down)` nur eigenes Überleben misst (nicht antisymmetrisch unter Vorzeichenwechsel ist), scheiterte naives Negamax (`0.00`) an ungeraden Tiefen. Sobald `GenomeAlphaBetaBot` die symmetrische Differenz `V(b, p) - V(b, -p)` (= exakt `2·ΔSteine + 14·ΔDamen`) bildet, hält ein **einziger 12-Bit-Befehl** im Zero-Shot-Tiefe-4-Transfer **`9.5/20`** gegen `AlphaBeta(d=2)` und **`7.5/20` (`5` Siege, `5` Remis)** gegen `AlphaBeta(d=4)`. Artefakt: [exp15_checkers6_blondie_d2.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp15_checkers6_blondie_d2.json).

---

## 19. Experiment 16 (2026-11-29) – Hierarchische `L2_hom` Selbst-Kompilierung (`Single-Top-ROM -> L0`)

### Aufbau & Ergebnisse (`o_init="zero"`, `signed_score=True`, `Ticks = 8`)
Test in [experiments/evolve_hierarchy.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_hierarchy.py), ob ein alleiniges `16`-Wort-ROM auf `L1` (`L0` hat null ROM!) selbständig `L0`-Mikrobefehle zur Laufzeit kompilieren kann:

| Spiel | Modus (`num_layers`) | Gen 1 Elo | Halbzeit Elo | Ende Elo | Pruned-Elo (Wörter) | `vs Random` | `vs Heuristic` | `vs AB(d=2)` | `vs AB(d=3/4)` |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `checkers6` | `L2_hom` (`2`, `Pop=28, Gen=70`) | `1030.8` | `1014.9` | `1010.2` | `850.8` (`0/16` NOP) | `0.47` | `0.75` | `0.05` | `0.00` |
| `breakthrough5` | `L1_hom` (`1`, `Pop=24, Gen=60`) | `1666.9` | `1662.2` | **`1740.5`** | `1557.7` (`3/16` W.) | `1.00` | **`0.70`** | **`0.25`** | **`0.05`** (`AB3`) |
| **`breakthrough5`** | **`L2_hom` (`2`, `Pop=24, Gen=60`)** | `867.4` | `968.3` | `1690.2` | **`1749.1` (`6/16` W.)** | **`1.00`** | **`0.70`** | **`0.30`** | **`0.05`** (`AB3`) |

### Der Zero-Immediate Bootstrap-Canyon & Spontane Zweiphasen-Kompilierung auf `L0`
1. **Warum `checkers6 L2_hom` hängen bleibt, `breakthrough5 L2_hom` aber bei Gen 30 $\rightarrow$ 60 explodiert:** Solange `L1` kein gültiges `L0`-Steuerwort erzeugt, das `down` liest, bleibt `L0.o = 0` (`1010.2 -> 0` aktive Wörter auf `checkers6`). Auf `breakthrough5` springt `L2_hom` zwischen Gen 30 (`968.3 Elo`) und Gen 60 (`1690.2 Elo`, geprunt **`1749.1 Elo`** — neuer Allzeit-Rekord!) über diese Klippe.
2. **Exakter `L1 -> L0`-Kompilierungs-Trace von [exp16_breakthrough5_L2_hom_signed.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp16_breakthrough5_L2_hom_signed.json) (`6` Wörter):**
   - `t=1`: `ADD(~N3, ~o)` erzeugt `0xFFFE`; `t=2`: `ADD(o, N0)` $\rightarrow$ `0xFFFC`; `t=3`: `SELECT(N2, ~N1)` $\rightarrow$ `0x0003`;
   - `t=4`: `ROL(N2, o)` dreht `3` um `3` Bits zu **`0x0018 = ROR(down, o)`** — bei `L0.o = 0` kopiert dies im nächsten Takt `down` (`Own=1, Empty=0, Opp=16, Edge=255`) in `L0.o`!
   - `t=5..6`: `SET_ONE` liefert `0x0001 = AND(o, o)` (hält `L0.o` stabil).
   - `t=7..8`: `ROL(~N5, N3)` synthetisiert **`0xFFFD = SELECT(~N5, ~N5)`** (`cond=False` $\rightarrow$ bitweises `~N5`): aus Gegner (`16`) wird `-17`, aus eigenem Stein (`1`) `-2` (`+15` Gewinn bei Schlägen in Südost-Richtung `N5`!). Artefakte: [exp16_checkers6_L2_hom_signed.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp16_checkers6_L2_hom_signed.json), [exp16_breakthrough5_L1_hom_signed.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp16_breakthrough5_L1_hom_signed.json), [exp16_breakthrough5_L2_hom_signed.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp16_breakthrough5_L2_hom_signed.json).

---

## 20. Experiment 17 (2026-11-29) – Symbolischer Bitvektor-Compiler & Formaler Beweiser (`src/prove.py`)

### Architektur (`0` externe Abhängigkeiten)
- **[src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py):** Strukturell gehashter 16-Bit And-Inverter-Graph (`AIGManager`) mit 2-Ebenen-Kürzung, exakten Bitvektor-Operatoren für alle `16` ISA-Opcodes inkl. 4-stufigem Barrel-Shifter und Multiset-Summenvergleich (`bv_sums_slt`), symbolischem Mehr-Ebenen-Unroller (`unroll_stack_symbolic`, inkl. symbolischer `(mod, pc)`-Zustandsmuxer und generischem `L1 -> L0`-Befehlsdecoder) sowie **3-Tier-Solver**: (1) Algebraische Konstantenreduktion, (2) bitparalleler `uint64`-Sweep ($\le 20$ Vars), (3) Tseitin-CNF + 2-Watched-Literal-DPLL mit Zeugen-Verifikation.
- **Unit-Tests ([tests/test_prove.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_prove.py)):** Bitgenaue Verifikation aller `16` Opcodes vs. `step_layer`, universeller `Harvester`-Beweis und `0xFFFF`-Wraparound-Gegenbeispiel (`3 passed` in `0.23 s`).

### Formale Theorem-Ergebnisse ([experiments/prove_champions.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/prove_champions.py), Gesamtlaufzeit `0.15 s`, `0` `UNKNOWN`)

| Suite / Theorem | Status | Solver-Tier | Kegel (`Vars` / `Gates`) | Zeit | Befund / Gegenbeispiel |
|---|---|---|---:|---:|---|
| **1a.** `Harvester L2->L0 == 0xFFF0` ($t=16$, $2^{128}$ Zust.) | **`PROVED`** | `tier1_aig_const` | `0 / 0` | `0.0000 s` | Vollständig algebraisch bewiesen |
| **1b.** `Harvester L2->L0 == 0xFFF0` Invarianz ($t=17$) | **`PROVED`** | `tier1_aig_const` | `0 / 0` | `0.0000 s` | Schwanzrekursion `MOD(~4)` stabil |
| **2.** `Breakthrough5 L1` Capture-First ($\ge 2^{576}$ Zust.) | **`PROVED`** | `tier3_dpll` | `50 / 64` | `0.0003 s` | Jeder Schlag schlägt jeden ruhigen Zug |
| **3a.** `T-Maze` Cue-Bifurkation @ Step 2 (`cue=1` vs `255`) | **`PROVED`** | `tier1_aig_const` | `0 / 0` | `0.0000 s` | `cue=1 -> FWD(0)`, `cue=255 -> RIGHT(2)` |
| **3b.** `T-Maze` Closed-Loop `sr=6` Zielerreichung | **`PROVED`** | `tier1_aig_const` | `0 / 0` | `0.0000 s` | Links `(1,1)`, Rechts `(1,7)` exakt |
| **3c.** `T-Maze` Korridor-Generalisierung `sr=4, 8, 10` | **`REFUTED`** | `tier1/tier2` | `0–1 / 0` | `0.0001 s` | Fail: `Right@sr=4`, `Left@sr=8`, `Beide@sr=10` |
| **4a.** `sum2_eq` Exaktheit auf `6.525` Tripeln | **`REFUTED`** | `tier2_bitparallel` | `13 / 338` | `0.0010 s` | Cex: `(w0=8, w1=8, T=8) -> pred=1` |
| **4b.** `sum2_eq` Kommutativität `pred(a,b,T)==pred(b,a,T)` | **`REFUTED`** | `tier2_bitparallel` | `13 / 567` | `0.0016 s` | Cex: `(8,10,6)=1 != (10,8,6)=0` |
| **5a.** `Exp14 L1_hom_zero_signed` (`81` Nachbarschaften) | **`REFUTED`** | `tier2_bitparallel` | `8 / 1914–1931` | `0.0035 s` | Belegt Fehlen reiner Materialmonotonie |
| **5b.** `Exp15 Blondie24` (`81` Nachb.: Dame $\ge$ Stein $\ge$ Gegner) | **`PROVED`** | `tier2_bitparallel` | `8 / 173–184` | `0.0005 s` | Monotonie strikt erfüllt |
| **5c.** **`Exp15 Blondie24` Universal (`5^18 = 3.81e12` Bretter)** | **`PROVED`** | **`tier1_aig_const`** | **`0 / 0`** | **`0.0000 s`** | **`V(B_king@2,2) > V(B_man@2,2)` auf ALLEN $3,81\cdot 10^{12}$ Brettern!** |
| **5d.** **`Exp16 Breakthrough5 L2->L0` (`3^22` Restbretter)** | **`PROVED`** | **`tier2_bitparallel`** | **`5 / 15`** | **`0.0002 s`** | **Wild evolvierter `L2->L0`-Stapel bewiesen schlag-dominant über alleiniges `L1`-Top-ROM!** |

---

## 21. Experiment 18 — Track B: Formal zertifizierte Mini-Roboter-Steuerung (CartPole vs. Neuronale Netze & Tier-2.5 ROBDD)

- **Implementierung & GUI:**
  - Physik & Evolutions-Engine: [src/robot_control.py](file:///C:/Users/thomas/Projekte/ProveNet/src/robot_control.py) (nichtlineares BSA-1983 CartPole auf `HexGrid2D(4, 2)` (`8` Zellen, Motor `MOTOR_CELL = 2`), kontinuierlicher Schub `[-15, +15] N`, `±12 N` Windböen, Sollwertsprünge, OOD `2.2×` Pendelmasse & `1.5×` Stablänge, `12-Bit`-Sensor-Skalierung, `LQRController`, ES-trainierte `MLPController` / `ElmanRNNController` Baselines).
  - Interaktive Live-GUI & PIL-Duell-Renderer: [src/control_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/control_gui.py) (`ControlSimGUI`, `render_duel_frame_pil`).
  - Tier-2.5 Exakter ROBDD-Solver in [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py): Verschränktes LSB-zuerst Bit-Slice-Ordering (`_parse_bit_index`), um `40`-Bit-Ripple-Carry-Beweise über $2^{40} \approx 1.1 \times 10^{12}$ Zustände in `~0.16 s` exakt zu lösen (`_solve_robdd`).
  - Tests: [tests/test_robot_control.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_robot_control.py) + Tier-2.5 ROBDD-Tests in [tests/test_prove.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_prove.py) (**Gesamtsuite: `58 passed in 13.79 s`**).
  - Skripte & Artefakte: [experiments/evolve_robot_control.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_robot_control.py), [experiments/certify_and_plot_control.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/certify_and_plot_control.py), gespeicherte Gehirne in [experiments/brains/exp18_control_cartpole_full.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp18_control_cartpole_full.json) & [experiments/brains/exp18_control_cartpole_blind.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp18_control_cartpole_blind.json).

### Benchmarks (`100` ID- + `100` OOD-Episoden à `400` Schritte)

**Aufgabe 1 (`cartpole_full`, 4 Sensoren):**

| Modell | Aktive Größe (Bytes) | ID-Score (Full Surv) | OOD-Score (Full Surv) | Verifikation (`src/prove.py`) |
| :--- | ---: | ---: | ---: | :--- |
| **`ProveNet L1_hom_cert` (6W)** | **9.0 B** *(24 B ROM)* | `0.9781` (`100%`) | **`0.9005` (`96%`)** | **`PROVED` Thm 1–3 (`tier2_5_robdd`, `0.16 s`)** |
| `ProveNet L1_hom` (5W, evo) | 7.5 B *(24 B ROM)* | `0.9872` (`100%`) | `0.8427` (`63%`) | `REFUTED` Thm 1–2 (`0.0014 s`, `int16`-Wraparound) |
| `ProveNet L1_het` (7W) | 10.5 B *(192 B ROM)* | `0.5905` (`33%`) | `0.1945` (`0%`) | — |
| `ProveNet L2_hom` (3W) | 4.5 B | `0.0581` (`0%`) | `0.0598` (`0%`) | — |
| `LQR (linear)` | 16 B | `0.9681` (`100%`) | `0.1501` (`0%`) | nicht im ISA |
| `Tiny-MLP 4-4-1` | 100 B | `0.9904` (`100%`) | `0.1704` (`0%`) | Black-Box |
| `Std-MLP 4-16-1` | 388 B | `0.9903` (`100%`) | `0.4191` (`13%`) | Black-Box |
| `Deep-MLP 4-32-32-1` | 4996 B | `0.9899` (`100%`) | `0.6755` (`41%`) | Black-Box |

**Aufgabe 2 (`cartpole_blind_vel`, nur 2 Sensoren $e_x, \theta$, Zustandsgedächtnis):**

| Modell | Aktive Größe (Bytes) | ID-Score (Full Surv) | OOD-Score (Full Surv) |
| :--- | ---: | ---: | ---: |
| `Elman-RNN 2-8-1` | 388 B | **`0.9500` (`92%`)** | **`0.4992` (`6%`)** |
| `FF-MLP 2-16-1 (blind)` | 260 B | `0.7300` (`68%`) | `0.2628` (`3%`) |
| `ProveNet L1_hom_state` (12W) | 18.0 B | `0.5715` (`31%`) | `0.1662` (`0%`) |
| `ProveNet L1_het_state` (46W) | 69.0 B | `0.5394` (`28%`) | `0.1459` (`1%`) |

### Prover-geführte Reparatur & Exakte Formale Beweise

1. Der evolviert geprunte Champion `L1_hom` (`5/16` Wörter = `7.5 B`: `pc1=SET_ONE, pc2=ROR(~N1, ~N3), pc3=ROL(down, ~N3), pc4=ADD(N3, N0), pc5=ADD(o, N0)`) erreichte bereits `OOD = 0.8427 (63%)`, wurde aber von [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py) in `0.0014 s` formal widerlegt (`REFUTED` auf Theorem 1 & 2, Gegenbeispiel `(511, 511, 1279, 1279) -> F = -15.00 N`): `ROL(down, ~N3)` erzeugt bei großen Kippwinkeln ein `int16`-Wraparound mit Vorzeichenumkehr (`t = 5.5 s` Crash in der OOD-Stressepisode).
2. Die überlaufsichere reine Adder-Reparatur `L1_hom_cert` (`6/16` Wörter = `9.0 B` aktiv / `24 B` ROM: `mod0: pc0=ADD(down, N0), pc1=ADD(o, N3), pc2=ADD(o, N0), pc3=ADD(o, down), pc4=ADD(o, o), pc5=ADD(o, N0)`, Motorausgang $o_2^{(6)} = 2 e_x + 2 \dot{x} + 8 \theta + 8 \dot{\theta}$, Worst Case `29,564 < 32,767`) verbessert nicht nur die Praxis-Performance massiv auf **`OOD = 0.9005 (96 % Voll-Überleben)`** (`MAE_OOD = 0.967`), sondern wird über den neuen `tier2_5_robdd`-Solver vollständig bewiesen:
   - **Theorem 1 (`PROVED`, `tier2_5_robdd`, `vars=40`, `gates=710`, `0.1603 s`):** Rechts-Kipp-Schub ($\theta, \dot{\theta} \in [256..1720] \implies F > 0$ für alle $e_x, \dot{x} \in [-511..511]$).
   - **Theorem 2 (`PROVED`, `tier2_5_robdd`, `vars=40`, `gates=896`, `0.1643 s`):** Links-Kipp-Schub ($\theta, \dot{\theta} \in [-1720..-256] \implies F < 0$ für alle $e_x, \dot{x} \in [-511..511]$).
   - **Theorem 3 (`PROVED`, `tier1_aig_const`):** Ursprungs-Gleichgewicht bei `(0,0,0,0) -> +0.000 N (raw=0)`.
- **Publikations-Visualisierungen:** [exp18_pareto_efficiency.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp18_pareto_efficiency.png), [exp18_trajectory_duel.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp18_trajectory_duel.png), [exp18_safety_phase_portrait.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp18_safety_phase_portrait.png) und animiertes Duell-GIF [exp18_cartpole_duel.gif](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp18_cartpole_duel.gif).

---

## 22. Experiment 19 — Track A: Kompakte Bilderkennung & Skalierende 2D-Pfadtopologie vs. MLP/CNN

- **Implementierung & GUI:**
  - Benchmarks, NumPy-Adam/Backprop-NN/CNN-Baselines & Evolution: [src/vision_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/src/vision_tasks.py) (`digits_8x8` über `0, 1, 3, 7` auf `HexGrid2D(8, 8)` mit globalem 4-Nibble-Pooling; `topo_reach` sehnenfreie 6-Nachbar-Hex-Pfade mit BFS-Verifikation auf `HexGrid2D(W, H)` ohne Torus-Kurzschluss und balancierter Pixeldichte; zertifiziertes 14-Befehl-Wellen-ROM `build_topo_wave_cert_genome()`).
  - Interaktive Live-GUI & Wellen-Duell-Renderer: [src/vision_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/vision_gui.py) (`VisionSimGUI`, `render_vision_duel_frame_pil`).
  - Tests: [tests/test_vision_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_vision_tasks.py) (`3 passed in 0.68 s`; Conv2D-Backprop per finiter Differenz bis `<= 1.5e-10` verifiziert).
  - Skripte & Artefakte: [experiments/evolve_vision.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_vision.py), [experiments/certify_and_plot_vision.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/certify_and_plot_vision.py), [experiments/brains/exp19_vision_digits8x8.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp19_vision_digits8x8.json), [experiments/brains/exp19_vision_topo_reach.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp19_vision_topo_reach.json).

### Benchmarks

**Aufgabe A1 (`digits_8x8`: Ziffern `0, 1, 3, 7`, `N_train = 1200`, `Test400_ID`, `Test400_OOD` mit Kontrast `0.65` + `10 %` Salt-&-Pepper):**

| Modell | Aktive Größe (Bytes `fp32` / ROM) | Parameter / Wörter | ID-Accuracy | OOD-Accuracy | Trainingszeit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Linear-Probe (64->4)` | `1040 B` *(int8: `260 B`)* | `260 Params` | **`1.0000`** | `0.8325` | `0.15 s` |
| `Tiny-MLP 64-8-4` | `2224 B` *(int8: `556 B`)* | `556 Params` | **`1.0000`** | **`0.8500`** | `0.20 s` |
| `Tiny-CNN (c4, 2L)` | `832 B` *(int8: `208 B`)* | `208 Params` | `0.9975` | `0.4300` | `4.88 s` |
| `Std-CNN (c12, 2L)` | `5920 B` *(int8: `1480 B`)* | `1480 Params` | **`1.0000`** | `0.2725` | `9.92 s` |
| `ProveNet L1_hom` (evo) | `4.5 B` *(24 B ROM)* | `3/16` Wörter | `0.2875` (`Val=0.3150`) | `0.3450` | `23.18 s` |
| `ProveNet L2_hom` (evo) | `9.0 B` *(24 B ROM)* | `6/16` Wörter | `0.2475` (`Val=0.2600`) | `0.2325` | `41.23 s` |
| `ProveNet L1_het` (evo) | `214.5 B` *(1536 B ROM)* | `143/1024` Wörter | `0.3600` (`Val=0.4200`) | `0.2775` | `39.61 s` |

**Aufgabe A2 (`topo_reach`: Training NUR auf `6×6` (`N_train = 1200`), Zero-Shot-Skalierung auf `Test200_{6x6, 10x10, 14x14}`):**

| Modell | Größe (Bytes) | `6×6` (ID) | `10×10` (Zero-Shot) | `14×14` (Zero-Shot) | Formale Zertifizierung (`src/prove.py`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`ProveNet L1_hom_cert` (14W, handkonstr.)** | **`21.0 B`** *(24 B ROM)* | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`PROVED` Thm 1–3 (`tier1_aig_const`, `0.0000 s`)** |
| `Tiny-MLP (6x6 flat)` | `7112 B` *(1778 P.)* | `0.9500` | `N/A (Grid fix)` | `N/A (Grid fix)` | Black-Box |
| `Tiny-CNN (2L, RF=2)` | `3368 B` *(842 P.)* | `0.9300` | `0.5700` | `0.5250` | Black-Box (RF-Radius 2) |
| `Deep-CNN (4L, RF=4)` | `16160 B` *(4040 P.)* | **`0.9650`** | `0.5650` | `0.5300` | Black-Box (RF-Radius 4) |
| `ProveNet L1_hom` (evo, 15W) | `22.5 B` *(24 B ROM)* | `0.4550` (`Val=0.6188`) | `0.5800` | `0.5000` | Zufalls-Plateau (de-novo) |
| `ProveNet L2_hom` (evo, 15W) | `22.5 B` *(24 B ROM)* | `0.5600` (`Val=0.5938`) | `0.5150` | `0.4550` | Zufalls-Plateau (de-novo) |
| `ProveNet L1_het` (evo, 325W) | `487.5 B` *(864 B ROM)* | `0.5250` (`Val=0.5438`) | `N/A (Grid fix)` | `N/A (Grid fix)` | Zufalls-Plateau (de-novo) |

### Ehrliche Einordnung & Formale Verifikation (`HexGrid2D(6, 6)`)

1. **Wo Gradienten-NNs klar gewinnen (Aufgabe A1 `digits_8x8`):** Auf rauschbehafteter kontinuierlicher Grauwert-Mustererkennung lernen `Linear-Probe` (`1040 B`, `100 %` ID / `83.25 %` OOD) und `Tiny-MLP` (`2224 B`, `100 %` ID / `85.0 %` OOD) per Adam in `0.2 s` nahezu perfekt; unregularisierte CNNs (`Std-CNN 5.9 KB`) überfitten saubere ID-Kontraste (`100 % -> 27.25 %` OOD). Die freie Evolution diskreter `12-Bit`-ROMs ohne differenzierbare Schwellenwerte findet über `8` Takte nur grobe Heuristiken (`28.8 %–36.0 %` ID; auch eine separate 4-Bit-Sensor-Vorstudie mit `NOP`-Initialisierung kam über `49 %` homogen / `65 %` heterogen nicht hinaus).
2. **Wo ProveNet fundamentale Grenzen der CNNs überwindet (Aufgabe A2 `topo_reach` — Minsky-Papert-Grenze):** Konvolutionsnetze konvergieren auf dem Trainingsgitter (`Deep-CNN 16.2 KB`: `96.5 %` auf `6×6`), brechen beim Zero-Shot-Transfer auf größere Labyrinthe wegen ihres festen Rezeptivfelds (`RF = 4`) jedoch auf Zufallsniveau ein (`56.5 %` auf `10×10`, `53.0 %` auf `14×14`). Ein in `ProveNet` de-novo evolviertes Wellen-ROM entsteht in `90` Generationen nicht automatisch (weil eine ungerichtete Flutung `bit15` erst nach sauberem `COND_NZ(down)` + geschütztem `SELECT(o, down)` über alle 6 Richtungen ohne Wand-Leck stabilisiert), doch das handkonstruierte **`21.0 B` (`14/16` Wörter) `L1_hom_cert`-Wellen-ROM** (`pc0=COND_NZ(down), pc1=OR(o, down), pc2..13 = {OR(o, Nk), SELECT(o, down)}`) löst **`100.0 %` auf `6×6`, `10×10` und `14×14` ohne jedes Neutraining** — und wird durch [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py) **algebraisch universell bewiesen**:
   - **Theorem 1 (`PROVED`, `tier1_aig_const`, `0.0000 s`):** *Barrier Cut Soundness* über alle $2^{10} = 1.024$ Labyrinthe mit Sperrwand `r=2` (`T = 48`).
   - **Theorem 2 (`PROVED`, `tier1_aig_const`, `0.0000 s`):** *Distractor-Immune Path Completeness* über alle $2^{11} = 2.048$ Labyrinthe mit festem 4-Hop-Pfad (`T = 82`).
   - **Theorem 3 (`PROVED`, `tier1_aig_const`, `0.0000 s`):** *Source-Free Quietness* über alle $2^{16} = 65.536$ quellenfreie Netze (`T = 48`).
- **Publikations-Visualisierungen & Live-GUI:** [exp19_vision_pareto_scaling.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp19_vision_pareto_scaling.png), [exp19_vision_wave_vs_cnn.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp19_vision_wave_vs_cnn.png), animiertes Wellen-Duell-GIF [exp19_topo_wave_duel.gif](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp19_topo_wave_duel.gif) sowie interaktive Live-GUI [src/vision_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/vision_gui.py).

---

## 23. Experiment 20 — Track C: Bit-Parallele NP-Graphenoptimierung (`Max-Cut` & `MIS` vs. Greedy, Spektral & PI-GNN)

- **Implementierung & GUI:**
  - Graphen-Engine, Luby-Clocking, Baselines, NumPy-Adam-PI-GNN & Evolution: [src/graph_np.py](file:///C:/Users/thomas/Projekte/ProveNet/src/graph_np.py) (`GraphTopology` über zufällige `3`-reguläre Graphen, konfliktfreie lokale Luby-Takte `sample_luby_masks`, `7`-Wege-SIMD `Max-Cut` in `MASK7 = 0x5551`, `16`-Wege-SIMD `MIS` über alle `16` Bits in `uint16`, exakte Löser `exact_maxcut_3reg` / `exact_mis_3reg`, `GraphPIGNN` `4 -> 16 -> 16 -> 1` mit `689` Parametern = `2756 B fp32` / `689 B int8`).
  - Interaktive Live-GUI & PIL-Duell-Renderer: [src/graph_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/graph_gui.py) (`GraphSimGUI`, `render_graph_duel_frame_pil`).
  - Tests: [tests/test_graph_np.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_graph_np.py) (`3 passed in 0.60 s`; `PI-GNN`-Gradienten per finiter Differenz `< 1e-6`, `exact_mis_3reg` vs. Brute-Force, monotone `Max-Cut`-Runden, `100 %` konfliktfreie `MIS`-Lanes).
  - Skripte & Artefakte: [experiments/evolve_graph_np.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_graph_np.py), [experiments/certify_and_plot_graph_np.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/certify_and_plot_graph_np.py), [experiments/brains/exp20_graph_maxcut.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp20_graph_maxcut.json), [experiments/brains/exp20_graph_mis.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp20_graph_mis.json).

### Benchmarks (Training NUR auf `N = 10` -> Zero-Shot-Skalierung auf je `30` Testgraphen pro Größe)

**Aufgabe C1 (`maxcut_3reg`, Anteil geschnittener Kanten `/ |E|`):**

| Modell | Größe (Bytes) | `N = 10` (Train) | `N = 20` (ZS) | `N = 40` (ZS) | `N = 80` (ZS) | `N = 160` (ZS) | Formale Prüfung |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Exact-OPT` | Exakt | `0.8644` | `0.8833` | `—` | `—` | `—` | Referenz |
| `Spectral-Cut (Eig min A)` | Global LA | `0.8444` | `0.8667` | `0.8839` | `0.8844` | **`0.8881`** | Global (`O(N³)`) |
| **`ProveNet L1_hom_cert` (4W)** | **`6.0 B`** | **`0.8644`** | **`0.8756`** | **`0.8861`** | **`0.8736`** | `0.8661` | **`PROVED` MC-1..3** |
| `ProveNet L1_hom` (evo, 2W) | `3.0 B` | `0.8578` | `0.8589` | `0.8528` | `0.8417` | `0.8289` | `MC-1, MC-3 REFUTED` |
| `PI-GNN (2L MP)` | `2756 B` *(689 B int8)* | `0.8444` | `0.8444` | `0.8250` | `0.7983` | `0.7928` | Black-Box |
| `ProveNet L2_hom` (evo, 2W) | `3.0 B` | `0.8200` | `0.8067` | `0.8050` | `0.7825` | `0.7624` | — |
| `Greedy (1-Pass)` | Heuristik | `0.7178` | `0.7244` | `0.7444` | `0.7403` | `0.7443` | — |
| `Random (Best-of-7)` | Zufall | `0.6689` | `0.6056` | `0.5961` | `0.5508` | `0.5433` | — |

**Aufgabe C2 (`mis_3reg`, konfliktfreie unabhängige Knoten `/ N`):**

| Modell | Größe (Bytes) | `N = 10` (Train) | `N = 20` (ZS) | `N = 40` (ZS) | `N = 80` (ZS) | `N = 160` (ZS) | Formale Prüfung |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Exact-OPT` | Exakt | `0.4000` | `0.4167` | `—` | `—` | `—` | Referenz |
| `Greedy (MinDeg)` | Global | `0.3933` | `0.4017` | **`0.4225`** | **`0.4262`** | **`0.4279`** | Grad-Heuristik |
| `Random (Best-of-16)` | Zufall | `0.4000` | `0.4133` | `0.4075` | `0.4000` | `0.3973` | — |
| `PI-GNN (2L MP)` | `2756 B` *(689 B int8)* | `0.4000` | `0.4067` | `0.4125` | `0.4000` | `0.3958` | Black-Box + Greedy-Dec. |
| **`ProveNet L1_hom_cert` (2W)** | **`3.0 B`** | **`0.4000`** | **`0.4083`** | `0.4033` | `0.3979` | `0.3927` | **`PROVED` MIS-1..2** |
| `ProveNet L1_hom` (evo, 1W) | `1.5 B` | `0.3967` | `0.4100` | `0.3442` | `0.1808` | `0.0131` | **`MIS-1 REFUTED` (`N1` fehlt)** |
| `ProveNet L2_hom` (evo, 3W) | `4.5 B` | `0.3900` | `0.3333` | `0.1692` | `0.0442` | `0.0000` | Kollabiert bei $N \ge 40$ |

### Zentrale Erkenntnisse & Formale Verifikation (`src/prove.py`)

1. **`P != NP`-Ehrlichkeit & Bit-Parallelismus:** ProveNet löst keine NP-vollständigen Probleme im polynomiellen Worst Case exakt. Als verteilte Relaxations-Maschine packt es jedoch `7` (`Max-Cut`) bzw. `16` (`MIS`) unabhängige Optimierungspfade in **ein einziges `uint16`-Register** und übertrifft mit `6.0 B` (`L1_hom_cert`) auf `Max-Cut` über alle Skalen (`N=10..160`) sowohl das **`459×` größere `PI-GNN` (`2756 B`)** (`0.8661` vs. `0.7928` bei `N=160`) als auch `Greedy` (`0.7443`) und `Random` (`0.5433`).
2. **Skalen-Trap-Entlarvung durch formale Verifikation:** Frei evolviertes `L1_hom` fand für `Max-Cut` (`3.0 B`, `AND(~N3,~N1) | ~N2`) bereits `0.8289` bei `N=160`, für `MIS` (`1.5 B`, `AND(~N2, ~N3)`) jedoch eine **trügerische Abkürzung** (ignoriert Nachbar `N1`): auf `N=10` noch unauffällig (`0.3967`), auf `N=160` kollabiert sie wegen Kantenkonflikten auf `0.0131`. `src/prove.py` widerlegt (`REFUTED`) beide evolvierten ROMs in **`<= 0.0006 s`** und beweist alle **5 universellen Theoreme** auf `L1_hom_cert` (`6.0 B` & `3.0 B`):
   - **Thm MC-1 (`PROVED`, `tier2_5_robdd`, `21 vars`, `0.0004 s`):** Exakte 7-Lane Anti-Majority & Zero-Masking über alle $2^{21} = 2.097.152$ Nachbar-Zustände.
   - **Thm MC-2 (`PROVED`, `tier1_aig_const`, `0.0000 s`):** Zero Cross-Talk auf Lane 0 unter beliebigen Flips in Lanes `1..6`.
   - **Thm MC-3 (`PROVED`, `tier2_5_robdd`, `21 vars`, `0.0004 s`):** Exakte $\mathbb{Z}_2$ Spin-Flip-Symmetrie über alle 7 Lanes.
   - **Thm MIS-1 (`PROVED`, `tier2_5_robdd`, `48 vars`, `0.0002 s`):** Universelle Konfliktfreiheit über alle `16` SIMD-Lanes ($2^{48}$ Zustände).
   - **Thm MIS-2 (`PROVED`, `tier1_aig_const`, `0.0000 s`):** Universelle Maximalität (`~N0 & ~N1 & ~N2 -> o=1`) über alle `16` Lanes ($2^{48}$ Zustände).
- **Publikations-Visualisierungen & Live-GUI:** [exp20_np_scaling_pareto.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp20_np_scaling_pareto.png), [exp20_np_relaxation_curves.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp20_np_relaxation_curves.png), animiertes Max-Cut-Duell-GIF [exp20_maxcut_duel.gif](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp20_maxcut_duel.gif) sowie [src/graph_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/graph_gui.py).

---

## 24. Experiment 21 — Architektur-Hebel: Layer-Tiefe (`L1..L3`), Bootstrap & Modulative Multi-ROMs (`study_architecture_levers.py`)

**Motivation:** Beantwortung zweier grundlegender Designfragen: (1) Was passiert bei Erhöhung der vertikalen Layer-Zahl $L = 1 \to 2 \to 3$ (im Unterschied zu horizontalen Bit-Lanes in einem `uint16`-Wort)? (2) Was bewirkt ein **Bootstrap-Präfix** unter dem bisherigen Single-Top-ROM-Invarianten (`coupling_mode="opcode"`), und was leisten eigenständige **Multi-ROMs je Layer** (`coupling_mode="modulative"`, Modulwahl `L_{m+1}.o % num_mods`) sowohl bei Aufgabenleistung als auch bei der formalen AIG/ROBDD-Beweisbarkeit?

**Implementierung:**
- [src/stack.py](file:///C:/Users/thomas/Projekte/ProveNet/src/stack.py): `build_l2_bootstrap_prefix`, `build_l3_bootstrap_prefix`, `LayerStack(..., coupling_mode="opcode"|"modulative", layer_genomes=...)`.
- [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py): `unroll_stack_symbolic(..., coupling_mode=...)` erweitert um symbolische `o_cur[m+1] % num_mods`-Multiplexer und PC/MOD-Propagation pro Layer; Bit-exakte Übereinstimmung mit `LayerStack` über 6 Ticks in [tests/test_stack_modulative.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_stack_modulative.py) verifiziert.
- Evaluierungs-Budget (`POP_SIZE = 36`, `NUM_MODS = 2`, `MOD_LEN = 8`, Epsilon-Lexicase-Selektion): `sum2_eq` (`Gen=80, Batch=64, Test=400`), `tmaze_mem` (`Gen=80, Batch=24, Test=200`), `cartpole_full` & `cartpole_blind_vel` (`Gen=45, Batch=12, max_steps=100, ticks_per_step=5`, `Test60 x 300 Steps`). Gesamtlaufzeit aller 7 Architekturen inkl. Beweis-Audits: `1113.9 s`.

| Architektur | $L$ | Kopplung | ROM | `sum2_eq` | `tmaze_mem` | `cartpole` ID / OOD | `blind_vel` ID / OOD | Mean | Thm 1 (`vars/gates`, Zeit) | `Origin0` |
| :--- | ---: | :--- | ---: | ---: | ---: | :---: | :---: | ---: | :--- | :---: |
| **`L1_op`** | 1 | `opcode` | `24 B` | **`0.6450`** | `0.5000` | **`0.7783` / `0.6140`** | `0.2620` / `0.1772` | `0.5053` | **`PROVED`** (`64/216`, `0.0186s`) | **`PROVED`** |
| `L2_op_raw` | 2 | `opcode` | `24 B` | `0.5000` | `0.5000` | `0.0707` / `0.0792` | `0.1027` / `0.0969` | `0.2955` | `—` | `—` |
| `L2_op_boot` | 2 | `opcode`+Boot | `24 B` | `0.4875` | `0.5000` | `0.1863` / `0.1582` | `0.2220` / `0.1693` | `0.3419` | **`PROVED`** (`64/107`, `0.0067s`) | **`PROVED`** |
| `L3_op_raw` | 3 | `opcode` | `24 B` | `0.4900` | `0.5000` | `0.0707` / `0.0792` | `0.0707` / `0.0792` | `0.2850` | `—` | `—` |
| `L3_op_boot` | 3 | `opcode`+Boot | `24 B` | `0.5075` | `0.5000` | `0.0707` / `0.0792` | `0.0707` / `0.0792` | `0.2893` | `REFUTED` (`64/93`, `0.0045s`) | `PROVED` |
| `L2_mod` | 2 | `modulative` | `48 B` | `0.5375` | `0.5000` | `0.5886` / `0.2692` | `0.5050` / **`0.1858`** | `0.4529` | **`PROVED`** (`64/107`, `0.0043s`) | `REFUTED` |
| **`L3_mod`** | 3 | `modulative` | `72 B` | `0.4800` | **`1.0000`** | `0.5886` / `0.2692` | **`0.5106`** / `0.1831` | **`0.5649`** | **`PROVED`** (`64/109`, `0.0057s`) | `REFUTED` |

**Zentrale Schlussfolgerungen:**
1. **Single-Top-ROM (`opcode`) verliert mit Tiefe $L>1$:** Ohne Bootstrap bleibt `L2_op_raw`/`L3_op_raw` im Reset-Deadlock (`0.0707` CartPole); selbst mit Bootstrap erreicht `L2_op_boot` nur `0.1863`, und `L3_op_boot` kollabiert am 2-Hop-Transport (`0.0707`, `Thm1=REFUTED`). Für rein reaktive Aufgaben bleibt flaches **`L1_op` (`24 B`)** überlegen (`0.6450` `sum2_eq`, `0.7783` / `0.6140` CartPole).
2. **Modulative Multi-ROMs erschließen Gedächtnis & blinde Regelung:** `L2_mod` und `L3_mod` verdoppeln `cartpole_blind_vel` (`0.5050` / `0.5106` vs. `0.2620`), und **`L3_mod` (`72 B`) erreicht `1.0000` auf `tmaze_mem`** sowie den höchsten Gesamtdurchschnitt (`0.5649`).
3. **Verifizierbarkeit bleibt intakt:** Beide Multi-ROMs bleiben für `Thm1` per `tier2_5_robdd` mit nur `107–109` AIG-Gattern in **`0.0043–0.0057 s`** beweisbar (`PROVED`). Visualisierung: [exp21_architecture_levers.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp21_architecture_levers.png) und Wiki-Seite [08_Architektur_Hebel_und_MultiROM.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/08_Architektur_Hebel_und_MultiROM.md).

---

## 25. Experiment 22 — CEGIS (Beweisgeführte Evolution) & Multi-ROM-Sezierung (`run_cegis_and_dissect.py`)

**Motivation:** (1) Integration von [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py) **direkt in die Evolutionsschleife** ([src/cegis.py](file:///C:/Users/thomas/Projekte/ProveNet/src/cegis.py)): ROBDD-Gegenbeispiele werden automatisch in das Trainingsziel zurückgespeist (*Counterexample-Guided Evolutionary Synthesis*), um Skalenfallen (Track C `MIS`) autonom aufzulösen und zertifizierte Multi-ROM-Regler (`L2_mod`) zu züchten. (2) Mechanistische Sezierung (`freeze_mod_layers` in [src/stack.py](file:///C:/Users/thomas/Projekte/ProveNet/src/stack.py) + Multi-ROM-Pruning & Ablation in [src/dissect.py](file:///C:/Users/thomas/Projekte/ProveNet/src/dissect.py)) der `L3_mod`-Champions aus Experiment 21.

### Teil 1 — Track C `16-Way MIS` (`POP_SIZE=128, Gen=120, mod_len=4, N=10` Training)
- `Standard-Evo`: verfängt sich in der Abkürzung -> `1W (1.5 B)`, **`MIS-1 = REFUTED`**, skaliert `N=10: 0.4000 -> N=20: 0.3925 -> N=40: 0.2813 -> N=80: 0.0788 -> N=160: 0.0000`.
- **`CEGIS-Evo`**: sammelt `11` ROBDD-Gegenbeispiele und synthetisiert in **Generation `44`** selbstständig **`2W (3.0 B)`** (`pc2=OR(N2, N3), pc3=AND(~N1, ~o)`), **`MIS-1 = PROVED` & `MIS-2 = PROVED`** ($2^{48}$ Zustände), skaliert mit **`100.0 %` konfliktfreien Lanes** stabil bis `N=160`: `0.4000 -> 0.4125 -> 0.4088 -> 0.4019 -> 0.3941`.

### Teil 2 — `L2_mod` CartPole (`POP_SIZE=48, Gen=75, ticks=5`)
- `Standard-Evo L2_mod`: `Thm1=PROVED (60G)`, `Thm2=PROVED (37G)`, **`Origin0=REFUTED`** (`all_proved=False`), `Test60 ID=0.6382, OOD=0.2009`.
- **`CEGIS-Evo L2_mod`**: **`all_proved=True @ Gen 1`** (`Thm1`, `Thm2` je `22 vars, 37 gates, 0.0003 s`; `Origin0=PROVED`), exakt unter Zertifikatserhalt geprunt auf **`3/32 Wörter [2, 1] = 4.5 B`** (`L1 mod0: pc1=SHR(~down, ~N5)` schaltet `L0 -> mod1`; `L0 mod1: pc3=SET_ONE, pc4=ROR(down, ~N4)`), `Test60 ID=0.6381, OOD=0.2009`.

### Teil 3 — Multi-ROM-Sezierung der `L3_mod`-Champions (Exp. 21)
- **`L3_mod tmaze_mem` (`Test200`):** `baseline = 1.0000`, `silence_L1 = 0.0000 == freeze_mod_L0`, `silence_L2 = 0.3350 == freeze_mod_L1`; exakt geprunt auf **`39/48 Wörter [13, 15, 11] = 58.5 B`** (`Test200 = 1.0000`).
- **`L3_mod cartpole_blind_vel` (`ID60`):** `baseline = 0.5106`, `silence_L1 = 0.1585 == freeze_mod_L0`, `silence_L2 = 0.1873 == freeze_mod_L1`; exakt geprunt auf **`18/48 Wörter [9, 5, 4] = 27.0 B`** (`L2 mod1` komplett ungenutzt, `ID60 = 0.5106`).
- Gesamtlaufzeit (`run_cegis_and_dissect.py`): **`140.0 s`**. Grafik: [exp22_cegis_and_dissect.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp22_cegis_and_dissect.png) · Wiki: [09_CEGIS_und_MultiROM_Sezierung.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/09_CEGIS_und_MultiROM_Sezierung.md).

---

## 26. Experiment 23 — Zertifizierter Hardware- & Code-Export: C99 & Verilog-2001 (`export_and_benchmark_hw.py`)

**Motivation:** Direkter Nachweis, dass sich formal bewiesene ProveNet-Gehirne (inkl. Multi-ROM `L2_mod`) ohne Verlust von Bit-Exaktheit in eigenständiges **C99** (integer-only, zero FPU/malloc/`libm`) und **synthetisierbares Verilog-2001** (inkl. selbstprüfender Testbench) übersetzen lassen und wie ihr real gemessener Flash-Footprint (`gcc -Os` `size -A`) sowie ihre `gcc -O2`-Inferenzlatenz im Vergleich zu `FP32 tanh`-MLPs ausfallen.

**Ergebnisse (`1.000` zufällige/Domain-Testvektoren, `200.000` Läufe pro Latenzmessung):**

| Target | Aktives ROM / Params | Objekt-Flash (`-Os`) | Aktive Opcodes | Latency (`-O2`) | FPGA `FFs` / `~LUT4` | Bit-Abweichung |
| :--- | ---: | ---: | :--- | ---: | :---: | :---: |
| `mis_16way_cegis` | `3.0 B` (`2W`) | **`608 B`** (`400 + 208`) | `AND, OR` | **`132.1 ns`** | `76 / ~384` | **`0/1000`** |
| `cartpole_l2_mod_cegis` | `4.5 B` (`3W`) | **`880 B`** (`640 + 240`) | `SHR, ROR, SET_ONE` | `456.9 ns` | `328 / ~3136` | **`0/1000`** |
| **`cartpole_l1_cert`** | **`9.0 B`** (`6W`) | **`592 B`** (`384 + 208`) | **`ADD`** | **`260.8 ns`** | `168 / ~768` | **`0/1000`** |
| `topo_wave_cert` (`6×6`) | `21.0 B` (`14W`) | **`1056 B`** (`496 + 560`) | `OR, COND_NZ, SELECT` | `3178.9 ns` | `756 / ~3672` | **`0/1000`** |
| `cartpole_std_mlp` (`4-16-1`) | `388 B` (`97 fp32`) | `672 B` (`176 + 496` *+ `libm`*) | `float` + `tanhf` | `120.0 ns` | — | Black-Box |
| `cartpole_deep_mlp` (`4-32-32-1`) | `4996 B` (`1249 fp32`) | **`5392 B`** (`288 + 5104` *+ `libm`*) | `float` + `tanhf` | `986.7 ns` | — | Black-Box |

**Kernaussagen:**
1. **100 % Bit-Identität auf Bare-Metal:** Alle 4 zertifizierten ProveNet-Exporte kompilieren unter `gcc -std=c99 -Wall -Wextra -Werror` warnungsfrei und liefern `0/1000` Abweichungen gegen Python `LayerStack` (inkl. aller 16 Opcodes und `L2/L3` Multi-ROM in [tests/test_export.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_export.py)).
2. **Minimaler MCU-/FPGA-Footprint:** `cartpole_l1_cert` belegt als Objektdatei nur **`592 B`** (`9.1×` kleiner als `Deep-MLP` mit `5392 B`, bei NNs zuzüglich `libm`/`tanhf`), läuft **`3.8×` schneller** als `Deep-MLP` (`260.8 ns` vs. `986.7 ns`) und synthetisiert in Verilog-2001 mit **1 einzigen aktiven Opcode-Einheit (`4'd4: ADD`)** und **0 DSPs/FPUs**.
- Exporte: [`exports/`](file:///C:/Users/thomas/Projekte/ProveNet/exports) · Visualisierung: [exp23_hw_export_benchmark.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp23_hw_export_benchmark.png) · Wiki: [10_Hardware_Export_C_und_Verilog.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/10_Hardware_Export_C_und_Verilog.md).

---

## 27. Experiment 24 — Track D: Algorithmische MDL-Kompression & Visueller Latent-Space-Encoder (`run_compression_and_latent.py`)

**Motivation:** Umsetzung von **Track D (Kompression & Prädiktion)** in zwei Richtungen: (1) Verlustfreie Minimum Description Length (`Model_Bytes + zlib(Residuen)`) auf deterministischen Bitströmen vs. statistische Packer & MLPs, (2) semantische Kompression ganzer `8×8`/`12×12` Robotik-Kamerabilder in einen **16-Bit Latent Pose- & Klassen-Code `(r, c, Orientierung)`** über ein modulative-gesteuertes `L2_mod`-Zellnetz vs. `VisionPoseCNN` / `VisionPoseMLP`.

### Teil 1 — MDL-Kompression (`Train 1024 -> Unseen Test 1024`, `Raw = 2044 B`)
- **`arx_chaotic`** ($x_{t+1} = (\text{rol}_{16}(x_t, 1) + x_t) \oplus x_{t-1}$): `zlib = 2055.0 B`, `LZMA = 2104.0 B`, `MLP (3200 B) = 5255.0 B`, `ProveNet-Evo (4.5 B) = 1710.5 B (exact=0.027)`, **`ProveNet-Cert (7.5 B = 5W, PROVED tier1_aig_const) = 30.5 B (67.0×, exact=1.000)`**.
- **`pendulum_traj`** (gedämpftes Pendel `int16`): `zlib = 1877.0 B`, `LZMA = 1852.0 B`, `Delta+zlib = 1416.0 B`, `MLP (260 B) = 1704.0 B`, **`ProveNet-Evo (6.0 B) = 1477.0 B (1.4×, MAE=109.7)`**.

### Teil 2 — Visueller Semantik-Latent-Encoder (`Train 400 x 8x8 Q0/Q3 -> Test 200`)
- **`ProveNet L2_mod_latent_cert` (`89W = 133.5 B`, `Thm-Lat-1` + `4× Thm-Lat-2 = PROVED` `tier1_aig_const`):** `ID Clean = 1.0000`, `3-px Iso-Noise = 1.0000`, `3-px Raw-Noise = 0.7950`, **`Unseen Quadrants Q1/Q2 (OOD) = 1.0000`**, **`Zero-Shot 12×12 = 0.9900`**.
- **`VisionPoseCNN` (`12.632 B`, `Conv 3×3 + Flatten`):** `ID Clean = 1.0000`, `3-px Iso-Noise = 0.0100`, `OOD Q1/Q2 = 0.0000`, `12×12 = N/A`.
- **`VisionPoseMLP` (`18.200 B`, `64->64->6`):** `ID Clean = 1.0000`, `3-px Iso-Noise = 0.1250`, `OOD Q1/Q2 = 0.0100`, `12×12 = N/A`.
- **`ProveNet L1_hom_evo` (Orientierungsklasse):** `ID Clean = 0.4150`, `OOD = 0.2350`, `12×12 = 0.2600`.
- Gesamtlaufzeit (`run_compression_and_latent.py`): **`128.1 s`**. Grafik & GIF: [exp24_compression_and_latent.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp24_compression_and_latent.png) · [exp24_latent_wave_demo.gif](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp24_latent_wave_demo.gif) · Wiki: [11_Track_D_Kompression_und_Latent_Space.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/11_Track_D_Kompression_und_Latent_Space.md).

---

## 28. Experiment 25 — End-to-End 2D Visual-Servoing: Kamera -> 16-Bit Latent -> Motor-Servo (`run_visual_servo.py`)

**Motivation:** Geschlossene Robotik-Regelschleife (Closed-Loop) direkt aus der verrauschten `8×8`-/`12×12`-Hex-Kamera von Exp. 24 bis zum 3-Achs-Aktor `(u_r, u_c, u_ori)` eines driftenden Ziels, inklusive End-to-End-Beweis und kombiniertem Bare-Metal-C99-Export.

- **Architektur (`95W = 142.5 B ROM`):** Vision-Chip (`L2_mod_latent_cert`, `89W = 133.5 B`, `44` Takte) speist Fail-Safe-geprüft den homogenen Motor-Servo-Chip (`L1_hom` auf `BatchedTopology(Ring1D(2), 3)`, **`6W = 9.0 B`**, `6` Takte).
- **Closed-Loop Benchmark (`60` Episoden je Regime, Train nur auf clean `8×8 Q0/Q3`):**
  - **`ProveNet E2E` (`142.5 B`):** `id_clean = 1.000 (L1=0.00)`, `id_noisy3 = 1.000 (L1=0.00)`, **`ood_quad = 1.000 (L1=0.00)`**, **`zs_12x12 = 1.000 (L1=0.01)`**.
  - **`VisionServoCNN` (`18.896 B`):** `id_clean = 0.033 (1.63)`, `id_noisy3 = 0.000 (1.89)`, `ood_quad = 0.000 (2.63)`, `zs_12x12 = 0.000 (3.71)`.
  - **`VisionServoMLP` (`19.748 B`):** `id_clean = 0.500 (0.66)`, `id_noisy3 = 0.050 (1.37)`, `ood_quad = 0.017 (2.66)`, `zs_12x12 = 0.000 (3.59)`.
- **Formale Verifikation (`9/9 PROVED`):** Vision `5/5` (`tier1_aig_const`) + Motor `thm2_gt_pos1` (`tier2_5_robdd`, `0.0028 s`), `thm3_lt_neg1` (`tier2_5_robdd`, `0.0025 s`), `thm4_eq_zero` (`tier1_aig_const`, `0.0000 s`), `thm5_lyapunov_contraction` (`tier2_bitparallel`, `0.0011 s`).
- **Bare-Metal C99 & Verilog-2001:** Vision `2304 B` (`44.26 µs`, `0/24`), Motor `752 B` (`216.9 ns`, `0/48`), **kombiniert `2960 B` Flash**, **`40.98 µs/Frame`**, **`0/100` Bit-Abweichungen** (`gcc -Werror`).
- Laufzeit: `18.06 s`. Grafik & GIF: [exp25_visual_servo_benchmark.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp25_visual_servo_benchmark.png) · [exp25_visual_servo_duel.gif](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp25_visual_servo_duel.gif) · Wiki: [12_End_to_End_Visual_Servoing.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/12_End_to_End_Visual_Servoing.md).

---

## 29. Experiment 26 — 3D-FCC Topologie (`12` Nachbarn) & `14-Bit` ISA-Erweiterung (`run_fcc3d.py`)

**Motivation:** Umsetzung von `RESEARCH_ROADMAP.md` § 2: natives 3D-FCC-Gitter (`FCCGrid3D`, 12 reziproke Nachbarn `N0..N11`) mit rückwärtskompatibler `14-Bit`-ISA (`isa_bits=14`) in Simulator, AIG-Beweiser (`src/prove.py`) und C99/Verilog-Exporter (`src/export.py`).

- **Teil 1 — 3D-FCC Hindernis-Welle (`26W = 45.5 B`, `wall_prob=0.82`, `ticks=512`):** `4×4×4` (`32` Zellen, `pos=0.87`) = `1.0000`, `6×6×6` (`108` Zellen, `pos=0.59`) = `1.0000`, `8×8×8` (`256` Zellen, `pos=0.45`) = `1.0000`. Formal: Wall-Isolation + 12/12 Richtungen `PROVED` (`tier1_aig_const`).
- **Teil 2 — 3D-FCC Semantik-Latent-Encoder (`245W = 428.75 B`, `8/8 PROVED` über alle `512` `(x,y,z)`):**
  - **`ProveNet 14-Bit L2_mod`:** `id_clean = 1.0000`, `id_noisy3 = 1.0000`, **`ood_octants = 1.0000`**, **`zs_8x8x8 = 1.0000`**.
  - **`VisionPose3DMLP` (`45.736 B`):** `id_clean = 1.0000`, `id_noisy3 = 0.0437`, `ood_octants = 0.0187`, `zs_8x8x8 = N/A`.
- **Bare-Metal `14-Bit` C99 (`exports/fcc3d_latent_cert.*`):** **`0/60` Bit-Abweichungen** (`gcc -Werror`), `4688 B` Flash (`-Os`), `415.1 µs/Frame`.
- Laufzeit: `22.11 s`. Grafik & GIF: [exp26_fcc3d_benchmark.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp26_fcc3d_benchmark.png) · [exp26_fcc3d_wave_demo.gif](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp26_fcc3d_wave_demo.gif) · Wiki: [13_3D_FCC_Topologie_und_14Bit_ISA.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/13_3D_FCC_Topologie_und_14Bit_ISA.md).

---

## 30. Experiment 27 — Rückkehr zu Option 1 in 3D-FCC: End-to-End 3D Visual-Servoing (`run_visual_servo_3d.py`)

**Motivation:** Kombination aus Option 1 (Closed-Loop Robotik-Servo) und 3D-FCC/`14-Bit` (Exp. 26): Eine 3D-Voxelkamera speist den zertifizierten `14-Bit` 3D-Latent-Encoder (`428.75 B`), der direkt den 4-fach gekachelten `12-Bit` `9.0 B` Motor-Servo (`u_x, u_y, u_z, u_ori`) aus Exp. 25 ansteuert.

- **Closed-Loop Benchmark (`50` Episoden/Regime, Train clean `6^3` Oktanten `(0,3,5,6)`):**
  - **`ProveNet 3D E2E` (`251W = 437.75 B`):** `id_clean_6 = 1.000 (L1=0.00)`, `id_noisy4_6 = 1.000 (L1=0.00)`, **`ood_octants_6 = 1.000 (L1=0.00)`**, **`zs_8x8x8 = 1.000 (L1=0.00)`**.
  - **`VisionServo3DMLP` (`48.048 B`):** `id_clean_6 = 0.080 (L1=1.04)`, `id_noisy4_6 = 0.000 (1.57)`, `ood_octants_6 = 0.000 (2.44)`, `zs_8x8x8 = 0.000 (2.55)`.
- **Formale Verifikation (`12/12 PROVED`):** `8/8` 3D-FCC Latent (`tier1_aig_const`) + `4/4` Motor-Servo & Lyapunov (`tier2_5_robdd` `0.0052 s` / `tier2_bitparallel` `0.0023 s`).
- **Kombiniertes `14+12 Bit` Bare-Metal C99 (`fcc3d_latent_cert.c + visual_servo_3d_motor.c`):** **`5328 B` Flash**, **`419.0 µs/3D-Frame`**, **`0/60` Bit-Abweichungen** (`gcc -Werror`).
- Laufzeit: `67.51 s`. Grafik & GIF: [exp27_visual_servo_3d_benchmark.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp27_visual_servo_3d_benchmark.png) · [exp27_visual_servo_3d_duel.gif](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp27_visual_servo_3d_duel.gif) · Wiki: [14_3D_FCC_Visual_Servoing.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/14_3D_FCC_Visual_Servoing.md).

---

## 31. Experiment 28 — Modulares & Hierarchisches CEGIS (`run_cegis_modular.py`)

**Motivation:** Beantwortung der Frage („2 zuerst“ vor Option `1 + 3`), ob sich die bisher manuell entworfenen `2D`- und `3D-FCC`-Robotik-Gehirne vollständig automatisch durch **CEGIS (Counterexample-Guided Evolutionary Synthesis)** aus Zufalls-Genomen ohne Opcode-Verbote entdecken und formal beweisen lassen.

- **Task 1 (`Ring1D(2)`, `12-Bit`, `mod_len=4` Motor-Servo):**
  - *Evo-only:* `acc = 0.9990`, `proved = False` (stagnierte auf statischem 8-Paar-Pool).
  - *CEGIS:* Gegenbeispiel-Pool `8 -> 12`, **`PROVED @ Gen 5`** über alle $2^{30}$ `(target, robot)`-Paare (`eval_acc_1030 = 1.0000`). Entdeckte 4-Wort Zweierkomplement-Subtraktion **`OR(~N2, N3) | SHL(~down, ~N2) | ADD(N3, ~o) | AND(~N0, ~N5)`** (**`6.0 B`** statt `9.0 B` Hand-Design in Exp. 25).
- **Task 2 (`Star8`, `12-Bit` 2D-Hex Achs-Filter) & Task 3 (`Star14`, `14-Bit` 3D-FCC Achs-Filter):**
  - *Task 2 CEGIS:* **`PROVED @ Gen 7`**, `128/128` exakte Auswertung (`4.5 B` aktiv: `NOP | ROR(~down, N2) | AND(down, ~N3) | AND(o, N0)`).
  - *Task 3 CEGIS (`pop_size=384`):* **`PROVED @ Gen 16`**, `8192/8192` exakte Auswertung (`7.0 B`: `SHR(down, ~N6) | ROR(o, ~o) | AND(N6, o) | SHL(N0, ~o)`).
- **Task 4 (Hierarchisches Attention Gate `4a L1 4W -> 4b L0 2W`) + Hoare-Reset (`XOR(o, o)`):**
  - *Monolithische Kontrolle (`(2, 2, 32)`, `1536 Bit`):* **`0.00 %`** Joint-Pose (`9.38 %` Klasse), `0` Theoreme bewiesen.
  - *Hierarchisches CEGIS:* **`PROVED @ Gen 74`** (`L1`: `ROR(o, ~N2) | COND_EQ(down, o) | SELECT(o, ~o) | SELECT(down, ~o)` über alle 64 6-Bit-Masken; `L0`: `COND_EQ(o, ~o) | SHL(down, N0)`).
  - *Symmetrie-Lifting + Hoare-Invariante:* **2D Latent (`5/5 PROVED`)**, **3D-FCC Latent (`8/8 PROVED`)**.
- **Closed-Loop Robotik (`40` Episoden/Regime) & C99/Verilog Export:**
  - **2D (`vis2d_ticks=67`):** `id_clean = 100.0 %`, `ood_quad = 100.0 %`, `zs_12x12 = 100.0 %`.
  - **3D (`vis3d_ticks=130`):** `id_clean_6 = 100.0 %`, `ood_octants_6 = 100.0 %`, `zs_8x8x8 = 100.0 %`.
  - **C99/Verilog (`exports/cegis_motor_servo.*`):** **`0/100` Bit-Abweichungen**, **`464 B .text`** (`672 B` Flash) vs. `512 B .text` (`752 B` Flash) Hand-Design.
- Laufzeit: `104.87 s`. Grafik: [exp28_cegis_modular.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp28_cegis_modular.png) · Wiki: [15_Modulares_CEGIS_Synthese.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/15_Modulares_CEGIS_Synthese.md).

---

## 32. Experiment 29 — Real-Pixel Kamera-Frontend, Bare-Metal C99 Live-DLL, Laptop-Webcam & ROS2-Bridge (`run_camera_servo.py`)

**Motivation:** Umsetzung von Option `1 + 3`: Brücke zwischen echten Pixel-Kameraströmen (`160×120` / `640×480` RGB/BGR/Mono, inkl. lokaler Laptop-Webcam via OpenCV) und dem CEGIS-synthetisierten `2D`-Vision- + `6.0 B`-Motor-Gehirn aus Exp. 28, ausgeführt als kompilierte Bare-Metal C99 Shared Library (`provenet_servo_step`) samt ROS2-Bridge (`sensor_msgs/Image -> geometry_msgs/Twist`) und Dead-Man-Safety.

- **Real-Pixel Benchmark (`160×120` RGB, `30` Closed-Loop Episoden/Regime, `12×12` Hex-Retina):**
  - `ProveNet CEGIS (Peak-Skeleton)`: `clean_rgb = 100.0 % (L1=0.00)`, `gauss_noise_blur = 100.0 % (0.00)`, `low_contrast_grad = 100.0 % (0.00)`, `clutter_distractors = 100.0 % (0.00)`, `ood_quad_dark_noise = 100.0 % (0.00)`.
  - `ProveNet CEGIS (Raw-Threshold)`: `60.0 %`, `63.3 %`, `90.0 %`, `80.0 %`, `73.3 %`.
  - `VisionServoCNN` (`10.484` Params = `41.936 B`): `clean_rgb = 3.3 % (L1=2.62)`, `gauss_noise_blur = 3.3 % (3.41)`, `0.0 %` in allen weiteren Regimes (`L1 = 3.68–6.57`).
- **Bare-Metal C99 Live-DLL (`exports/hexapod_visual_servo_rt.c`):** **`0/64` Bit-Abweichungen**, **`172.8 µs/Frame`** (**`5.788 FPS`**) vs. `18.343,9 µs` NumPy (**`106.2×` Speedup**), **`4.384 B` Flash** (`.text = 1.808 B`, `.rodata = 2.576 B`).
- **ROS2 Offline-Loopback & Interaktive Webcam-GUI:** `ValidLocks = 20/20`, `DeadManStops = 10/10` (`Twist = 0.0`); Laptop-Webcam via `cv2.CAP_DSHOW` (`480×640×3`) + virtueller 6-Bein Hexapod unter `src/webcam_servo_gui.py`.
- Laufzeit: `26.94 s`. Grafik & Demo-GIF: [exp29_camera_servo.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp29_camera_servo.png) · [exp29_camera_servo_demo.gif](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp29_camera_servo_demo.gif) · Wiki: [16_Kamera_Frontend_C99_und_ROS2_Bridge.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/16_Kamera_Frontend_C99_und_ROS2_Bridge.md).

---

## 33. Experiment 30 — NetResearch × ProveNet Kopplung Stufe A (`K-A`: Zertifizierter 12-Bit Arm-Servo, `run_netresearch_ka.py`)

**Motivation:** Erste direkte Projekt-Kopplung mit **NetResearch** (MuJoCo-Arm-Steuerung über `uint16` Fovea-Code $\to$ diskrete Aktion `0..8`) unter strengem **Blind-Protokoll**: Parameter-Synthese erfolgt **ausschließlich auf `side == 0`** von `arm_codes_train.csv` (`120.744` Zeilen, `164` eindeutige Codes), ohne `side == 1` oder den Test-Split jemals anzufassen.

- **Reine Integer-Synthese & `12-Bit` `Ring1D(4)`-Compilation:**
  - `ProveNet_Fovea` (`side=0`): `KAParams(t1=7, s1=1, t2=11, s2=2, r_off=-5, c_off=1, kx=4, ky=5, dead_l1=28, oov_action=5)` $\to$ kompiliert in `Ring1D(4)` (`L1_het`, `(4, 1, 1104)`, `1102` Ticks, **`0/65.536` Abweichungen**).
  - `ProveNet_NoWarp` (Ablation, `side=0`): `KAParams(..., s1=0, s2=0, r_off=-4, dead_l1=24)` $\to$ `(4, 1, 616)`, `612` Ticks, **`0/65.536` Abweichungen**.
- **Blinde Generalisierung auf `arm_codes_test.csv` (`36.000` Frames; `54.79 %` Held-Codes ungesehen in Train `side=0`):**
  - `Side0_MemorizedLUT`: `practised=81.90 %`, `held=20.90 %` (`21.79 %` sichtbar), `all=62.58 %`, `held ±1=38.22 %`.
  - `ProveNet_NoWarp` (Ablation): `practised=75.36 %`, **`held=68.55 %`** (`71.47 %` sichtbar), `all=73.21 %`, `held ±1=92.75 %`.
  - `ProveNet_Fovea` (Primär): **`practised=80.41 %`** (`99.49 %` Bayes-Ceiling), **`held=66.35 %`** (`69.17 %` sichtbar, **`92.76 % ±1 Oktant / ±45°`**, `+45.45 Pp.` vs. LUT!), **`all=75.95 %`** (`94.97 %` Ceiling).
  - `Bayes_Ceiling`: `practised=80.82 %`, `held=78.15 %`, `all=79.97 %`.
- **Formale Verifikation (`4/4 PROVED` über alle `65.536` Codes in `55.5 ms`):**
  `valid_action_range` (`956` AIG-Gates, `5.7 ms`), `oov_safe_recovery` (`957` Gates, `4.3 ms`), `strict_metric_contraction` (`2466` Gates, `14.5 ms`), `exact_geometry_65536` (`5290` Gates, `31.0 ms`).
- **Übergabe & Bare-Metal C99:** `experiments/brains/exp30_ka_arm_truth_table.csv` (`65.536` Zeilen `code,action`) sowie `exports/ka_arm_provenet.c` (**`0/65.536` Fehler** unter `gcc -O2/-Os -Werror`, `.text = 544 B`, Flash `9.584 B`, `35.64 µs` / Block).
- Grafik: [exp30_netresearch_ka.png](file:///C:/Users/thomas/Projekte/ProveNet/wiki/images/exp30_netresearch_ka.png) · Wiki: [17_NetResearch_Kopplung_KA_Arm.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/17_NetResearch_Kopplung_KA_Arm.md).














