# 01 — Architektur, Thermodynamik & Emergente Physik

[<- Zurück zur Wiki-Startseite](Home.md) | [SPEC.md](SPEC.md) | [DECISIONS.md](DECISIONS.md) | [LAB_LOG.md](LAB_LOG.md)

![Emergente Physik & Thermodynamische Energie-Bündelung](images/wiki_physics_kymographs.png)

---

## 1. Kernprinzipien der Architektur

- **Totalität & Zero-Immediate (`src/isa.py`):** Jedes `12-Bit`-Befehlswort (`0..4095`) wird deterministisch über genau `16` totale Opcodes (`NOP`, `AND`, `OR`, `XOR`, `ADD`, `SHL`, `SHR`, `ROL`, `ROR`, `SET_ONE`, `COND_NZ`, `COND_EQ`, `COND_LT`, `SELECT`, `JUMP`, `MOD`) auf `uint16`-Werten ausgeführt. Es gibt keine eingebetteten Konstanten — alle Daten kommen aus `o`, `down` oder den bis zu `6` Nachbarn (`N0..N5`).
- **Topologien (`src/topology.py`):** `Ring1D(size)` (2 Nachbarn) sowie `HexGrid2D(width, height)` (6er Odd-r-Zickzack-Torus mit geradem `height`, isomorph zu einer (111)-Schicht eines 3D-FCC-Gitters) plus `BatchedTopology` für massiven NumPy-Batch-Durchsatz.
- **Konservative Realitäts-Ebene (`src/env.py`):** Strenger Erhaltungssatz $\sum_x R(x) = \text{const.}$ in `float64` (Diffusion $\alpha$, proportional skalierte Pump-Aktorik durch `L0.o`, Stoffwechsel-Wärmeverlust $\beta$, Energy-Clocking `clock_threshold`).
- **Single-Top-ROM-Invariante (`src/stack.py`):** Nur die oberste Ebene $L_{K-1}$ besitzt Programmspeicher (`Memory[mod, pc]`); alle unteren Ebenen $L_0 \dots L_{K-2}$ sind rein dynamisch über `i_up` gesteuert — die Voraussetzung dafür, dass [src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py) ein ganzes Mehrebenen-Netz exakt auf das oberste ROM reduzieren kann.

---

## 2. Skalierungs- & Ökosystem-Benchmarks (`LAB_LOG.md`)

Gemessen mit [experiments/benchmark_scale.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/benchmark_scale.py) auf `HexGrid2D`:

| Gitter | Zellen | Array-RAM | ms / Takt | Mio. Zellen / s | Raster ms | Massen-Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `16×16` | `256` | `0.05 MiB` | `0.49` | `0.52` | `n/a` | `1.1e-13` |
| `64×64` | `4.096` | `0.87 MiB` | `1.58` | `2.58` | `3.46` | `1.8e-12` |
| `256×256` | `65.536` | `13.94 MiB` | `24.61` | **`2.66`** | `3.11` | `0.0e+00` |
| `512×512` | `262.144` | `55.75 MiB` | `103.57` | `2.53` | `5.34` | `0.0e+00` |

- **Hardware-Effizienz:** ~`223 Bytes/Zelle` persistent, ~`2.5 Mio. Zellen/s` single-threaded in NumPy; interaktive Observer-GUI (`src/gui.py`) läuft bis `256×256` flüssig (~`36 FPS`).
- **Thermodynamische Selektion (Beobachtungslauf 1 & 2):** Lokales Pumpen konzentriert Energie $R(x)$ und kauft dadurch bis zu `40.8 %` mehr Rechentakte (`1999` vs. `1420.2` in 1D); horizontale Übernahme bei Hunger ($R < 0.25$) konsolidiert Zufalls-Populationen auf erfolgreiche Replikator-Linien.

---

## 3. Emergente Physik & Solitonen-Suche (Exp. 1–3)

Wenn alle Zellen einer Welt dasselbe **`128-Byte`-ROM (`4 × 16` Wörter)** teilen, sucht [experiments/evolve_physics.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/evolve_physics.py) nach „Naturgesetzen“ am *Edge of Chaos*:

| Experiment / Genom | Gitter (Skalierung) | Fitness | Komplexität (`zlib`) | Kritikalität (`damage`) | Dynamik / Transport |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp. 1:** `best_ring1d.json` | `Ring1D(32) -> Ring1D(64)` | **`0.9167`** | `0.991` (`0.221`) | `0.983` (`0.213`) | `6` atmende Peaks (`R <= 0.8: PUSH`, `R >= 1.2: PULL`) |
| **Exp. 1:** `best_tri2d.json` | `HexGrid2D(8,8) -> (32,32)` | **`0.9002`** | `0.936` (`0.291`) | `1.000` (`0.148`) | `108` lokale Energie-Sterne (`max R = 4.918`) |
| **Exp. 2:** `soliton_tri2d.json` | `HexGrid2D(32, 32)` | `0.4298` | `0.996` (`0.253`) | `0.323` | Alle `4` Module aktiv (`MOD`/`JUMP`), `ShCorr = 0.442` |
| **Exp. 3:** `Harvester` (`PULL N0`, $\alpha=0.02, \beta=0.005$) | `Ring1D(64)` | **`0.7584`** | `0.710` | `0.917` | **Echte Wanderwelle (`ShCorr = 0.937` bei `N1*2`, `0.25 Zellen/Takt`)** |
| **Exp. 3:** `Harvester` (`PULL N0`, $\alpha=0.02, \beta=0.005$) | `HexGrid2D(32, 32)` | `0.4282` | `0.630` | `0.302` | **2D-Wanderwelle (`ShCorr = 0.935` bei `N3*2`)** |

**Wissenschaftliche Grenze (Exp. 3 & Abschnitt 4 in [RESEARCH_LOG.md](RESEARCH_LOG.md)):** Ein einzelnes konservatives Skalarfeld $R(x)$ ohne eigenes Impulserhaltungsfeld kann über `Energy-Clocking` gerichtete Dichtewellen transportieren (`0.937` in 1D / `0.935` in 2D), doch **gegenläufig elastisch kollidierende Teilchen** erfordern explizite Mehr-Feld-/Impulsvariablen oder erweiterte Zellwörter.
