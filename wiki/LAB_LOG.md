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

---

## 2026-11-28 – Beobachtungslauf 2: Lokale horizontale Vererbung & Strukturierte Initialisierung

### Setup & Umgebung
- **Neue Mechanismen (Spec Abschnitt 8):**
  - Lokale horizontale Übernahme bei $R[x] < 0.25$ und $R[n^*] > 2.0 \cdot R[x]$ mit `copy_mutation_rate = 0.1` und Reset von `pc`, `mod`, `cond`, `o[-1]`.
  - Strukturierte Initialisierung (`init_mode="random"` mit `o ~ Uniform(0..65535)` als neuem Default sowie `init_mode="seeded"` mit 2 Start-Positionen des reinen 12-Bit-ISA-Harvester-Genoms `build_harvester_genome` -> `L0.o = 0xFFF0`).
- **Skripte:** `experiments/observe_small.py` (`1200` Takte, Seed `42`) und `experiments/baseline.py --init-mode seeded --epochs 5 --steps-per-epoch 100 --seed 42`.

### Gemessene Ergebnisse: `observe_small.py` (`1200` Takte, Seed `42`)

#### 1. `Ring1D(32)`
| Szenario | $H(R)/H_{\max}$ | $\text{var}(R)$ | $\max(R)$ | $\text{Gini}(R)$ | Takte (min/avg/max) | Übernahmen | Linien | Seed-Zellen | $\lvert \sum R - N \rvert$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A. Random, ohne Selektion (`r_starve=0.0`) | `0.9077` | `0.674` | `2.601` | `0.439` | `591 / 974 / 1200` | `0` | `32` | `0` | `6.4e-14` |
| B. Random, mit Selektion (`r_starve=0.25`) | `0.8414` | `1.614` | `6.232` | `0.550` | `258 / 896 / 1200` | `2389` | `18` | `0` | `1.4e-13` |
| C. Seeded, ohne Selektion (`r_starve=0.0`) | `0.9429` | `0.431` | `2.880` | `0.354` | `402 / 901 / 1200` | `0` | `32` | `2` | `7.1e-14` |
| D. Seeded, mit Selektion (`r_starve=0.25`) | `0.9293` | `0.517` | `2.832` | `0.392` | `451 / 927 / 1200` | `3766` | `14` | `3` | `8.5e-14` |

#### 2. `HexGrid2D(8, 8)`
| Szenario | $H(R)/H_{\max}$ | $\text{var}(R)$ | $\max(R)$ | $\text{Gini}(R)$ | Takte (min/avg/max) | Übernahmen | Linien | Seed-Zellen | $\lvert \sum R - N \rvert$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A. Random, ohne Selektion (`r_starve=0.0`) | `0.9445` | `0.560` | `4.377` | `0.372` | `478 / 974 / 1200` | `0` | `64` | `0` | `1.1e-13` |
| B. Random, mit Selektion (`r_starve=0.25`) | `0.9752` | `0.202` | `1.940` | `0.255` | `605 / 1047 / 1200` | `2004` | `29` | `0` | `1.3e-13` |
| C. Seeded, ohne Selektion (`r_starve=0.0`) | `0.9433` | `0.597` | `5.225` | `0.371` | `447 / 985 / 1200` | `0` | `64` | `2` | `1.4e-13` |
| D. Seeded, mit Selektion (`r_starve=0.25`) | `0.9232` | `0.758` | `4.072` | `0.438` | `362 / 921 / 1199` | `5482` | `29` | `9` | `1.3e-13` |

### Gemessene Ergebnisse: `baseline.py --init-mode seeded` (`500` Takte, Seed `42`)
- **`Ring1D(64)` nach 5 Epochen:** `H(R)=5.4481` Bit, `max(R)=6.2151`, `var(R)=1.053219`, Takte `154 / 388.1 / 500`, `1395` Übernahmen, `42` von `64` Linien verblieben, Drift `7.105e-14`.
- **`HexGrid2D(16, 16)` nach 5 Epochen:** `H(R)=7.7333` Bit, `max(R)=4.1527`, `var(R)=0.417845`, Takte `184 / 420.1 / 500`, `2582` Übernahmen, `175` von `256` Linien verblieben, Drift `2.274e-13`.

### Erkenntnisse
1. **Spontane Selektion bereits in der Ursuppe (`Random, mit Selektion`):** In `Ring1D(32)` (Szenario B) konsolidierten `32` Start-Linien auf `18`, die Varianz stieg auf `1.614` (`max(R)=6.232`, `Gini(R)=0.550`) — allein durch horizontale Vererbung von Zufallsprogrammen ohne Seed.
2. **Vermehrung gesäter Genome:** In `HexGrid2D(8, 8)` (Szenario D) breitete sich die gesäte Harvester-Linie über `5482` Übernahme-Ereignisse von `2` auf `9` Zellen aus und erzeugte eine `3.75x` höhere Energie-Varianz (`0.758` vs. `0.202` in Szenario B).
3. **Nächster Forschungsfokus:** Untersuchen, warum die Übernahme-Zahl hoch ist (`2000..5482` in `1200` Takten): Wenn zwei gleich starke Puller sich gegenseitig leersaugen oder an einem Rand oszillieren, wechseln verhungerte Randzellen häufig ihren Besitzer (`pc=0` Reset). Interessant für weitere Experimente ist die Beobachtung längerer Läufe in der GUI (`Linien (Genom-Ausbreitung)`).

---

## 2026-11-28 – Beobachtungslauf 3: Skalierungs-Benchmark (RAM & CPU)

### Setup
- **Skript:** `experiments/benchmark_scale.py` (`HexGrid2D`, 2 Ebenen, `num_mods=4`, `mod_len=16`, `init_mode="seeded"`).
- **GUI-Modus:** `<= 1024` Zellen (`Tri 8x8` .. `Tri 32x32`) als Sechseck-Polygone im Odd-r-Zickzack-Rechteck; `> 1024` Zellen (`Tri 64x64` .. `Tri 256x256`) als vektorisierter NumPy->PPM-Raster-Renderer (`tk.PhotoImage`).

### Gemessene Werte auf diesem Rechner

| Gitter | Zellen | Array-RAM (MiB) | Delta-RSS (MiB) | ms / Takt | Takte / s | Mio Zellen / s | Raster ms | Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16x16` | `256` | `0.05` | `0.30` | `0.49` | `2032.4` | `0.52` | `n/a` | `1.1e-13` |
| `32x32` | `1.024` | `0.22` | `0.30` | `0.77` | `1301.5` | `1.33` | `n/a` | `4.5e-13` |
| `64x64` | `4.096` | `0.87` | `0.69` | `1.58` | `631.1` | `2.58` | `3.46` | `1.8e-12` |
| `128x128` | `16.384` | `3.48` | `3.59` | `6.85` | `146.0` | `2.39` | `2.95` | `0.0e+00` |
| `256x256` | `65.536` | `13.94` | `14.46` | `24.61` | `40.6` | `2.66` | `3.11` | `0.0e+00` |
| `512x512` | `262.144` | `55.75` | `49.84` | `103.57` | `9.7` | `2.53` | `5.34` | `0.0e+00` |

### Erkenntnisse zu RAM- & CPU-Grenzen
1. **Sehr geringer RAM-Bedarf (~223 Bytes/Zelle):** Selbst `512x512` (262.144 Zellen) belegt nur `55.75 MiB` in persistenten NumPy-Arrays (`49.84 MiB` Delta-RSS). Auf diesem System (~2,3 GiB freies RAM) sind **1–2 Mio. Zellen** speicherseitig problemlos möglich.
2. **CPU ist die primäre Grenze (~2,5 Mio. Zellen/s single-threaded):** Ab `64x64` sättigt die vektorisierte NumPy-Schleife konstant bei ca. `2,4–2,7 Mio. Zellen/s`.
   - **Interaktiv in der GUI (`>= 25 FPS`):** Bis **`256x256` (65.536 Zellen)** flüssig (`24.6 ms` Simulation + `3.1 ms` Raster-Rendering ≈ `36 FPS`, `14 MiB` RAM).
   - **Headless Langläufe (10.000 Takte):** `64x64` ≈ `16 s`, `128x128` ≈ `69 s`, `256x256` ≈ `4 min`, `512x512` ≈ `17 min`.

---

## 2026-11-29 – Beobachtungslauf 4: Prio 1 – Universen-Suche (Homogenes ROM, Edge-of-Chaos)

### Setup
- **Skript:** `experiments/evolve_physics.py --topology both --pop 24 --gens 25 --seed 42` (`Warmup=60`, `Window=140`, Multi-Seed-Bewertung auf Seed `42` und `143`).
- **Modus (Richtung B):** Alle Zellen einer Welt teilen sich dasselbe `4 × 16`-ROM (`128 Bytes`), Start aus Vakuum `o = 0` (`init_mode="zero"`), keine Übernahme (`r_starve = 0.0`), keine Mutation (`mutation_rate = 0.0`).
- **Fitness:** Geometrisches Mittel aus räumlicher Struktur (`mean_std`), zeitlicher Aktivität (`mean_dR`), `zlib`-Komplexität (`comp_ratio`), Damage-Spreading-Kritikalität (`damage` nach konservativer Störung an Zelle `0`) und Lag-8-Persistenz (`autocorr_lag`).

### Gemessene Ergebnisse

#### 1. `Ring1D(32)` -> Skalierung auf `Ring1D(64)` (`experiments/genomes/best_ring1d.json`)
- **Evolution (`141.1 s`):** `BestFit` stieg von `0.8560` (Gen 1, `MeanFit=0.4837`) auf `0.8894` (Gen 5–25, `MeanFit=0.8766`).
- **Skalierungs-Check auf `Ring1D(64)` (64 Zellen, Seed `819`):**
  - `Fit = 0.9167` | `Struct = 0.785` | `Act = 0.954` | `Comp = 0.991` (`comp_ratio = 0.221`) | `Crit = 0.983` (`damage = 0.2131`) | `Pers = 0.959` | `max(R) = 5.752` | `Drift = 2.1e-14`.

#### 2. `Tri2D(8x8)` -> Skalierung auf `Tri2D(32x32)` (`experiments/genomes/best_tri2d.json`)
- **Evolution (`145.1 s`):** `BestFit` stieg von `0.8235` (Gen 1, `MeanFit=0.5652`) auf `0.9091` (Gen 17–25, `MeanFit=0.8990`).
- **Skalierungs-Check auf `HexGrid2D(32, 32)` (1.024 Zellen, 16× größer, Seed `819`):**
  - `Fit = 0.9002` | `Struct = 0.729` | `Act = 0.979` | `Comp = 0.936` (`comp_ratio = 0.291`) | `Crit = 1.000` (`damage = 0.1482`) | `Pers = 0.979` | `max(R) = 4.918` | `Drift = 2.3e-13`.

### Erkenntnisse
1. **Starke Generalisierung über Skalen:** Beide auf kleinen Gittern (`32` bzw. `64` Zellen) evolvierten `128-Byte`-Naturgesetze behalten auf größeren Gittern (`64` bzw. `1.024` Zellen) und fremdem Startrauschen ihre volle Struktur-, Dynamik- und Kritikalitäts-Signatur (`Fit > 0.90`).
2. **Echte Kopplung an `R(x)` durch Vakuum-Start:** Durch `o = 0` beim Start brechen alle Zellen nur über den quantisierten Realitäts-Sensor `i_down` und Nachbar-Asymmetrien aus dem Gleichgewicht aus (`comp_ratio ≈ 0.22–0.29`, statt Periodik oder weißem Rauschen).
3. **GUI-Integration:** Beide Genome können in `src/gui.py` direkt über **`Genom...`** geladen und live (z. B. als Raum-Zeit-Kymograph auf `Ring 64` oder als Raster auf `Tri 32x32` / `Tri 64x64`) beobachtet werden.



