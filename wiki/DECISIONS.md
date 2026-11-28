# DECISIONS.md – Präzisierungen zur Spezifikation

Dieses Dokument hält die verbindlichen Implementierungsentscheidungen fest, die ergänzend zu [SPEC.md](SPEC.md) festgelegt wurden.

## 1. Oberste Ebene $L_{K-1}$ & `Memory`
- **Ausführung:** $L_{K-1}$ führt den aus `Memory[x, mod, pc]` gelesenen 12-Bit-Wert über exakt dieselbe 12-Bit-ALU (`step_layer`) aus. Der daraus berechnete Output `o` bildet den Opcode (`i_up`) für $L_{K-2}$. Dadurch bleibt die Architektur homogen und $L_{K-1}$ kann auf Feedback `i_down` aus $L_{K-2}$ reagieren.
- **Schreibschutz:** `Memory` ist zur Laufzeit schreibgeschützt; einzige Ausnahme ist `mutation_rate`. Muster-Ausbreitung und Selbstreplikation entstehen rein dynamisch über die Zellzustände `o`.
- **Standardgrößen & Initialisierung:**
  - `num_mods = 4`, `mod_len = 16`
  - `Memory`: initialisiert mit gleichverteilten zufälligen 12-Bit-Werten (`0..4095`).
  - `o`: initial `0` für alle Ebenen (und `cond` initial `False`, `pc = 0`, `mod = 0`).

## 2. ISA-Randfälle (`src/isa.py`)
- **PC-Fortschaltung:** In aktiven Zellen mit `PC`-Modus wird `pc` pro Takt automatisch auf `(pc + 1) % mod_len` gesetzt – außer ein `JUMP` oder `MOD` mit `cond == True` greift (dann gilt direkt der Ziel-`pc` bzw. `0`).
- **Output `o` bei Kontroll-/Vergleichsbefehlen:** Bei `COND_NZ`, `COND_EQ`, `COND_LT`, `JUMP` und `MOD` bleibt `o` unverändert (wie bei `NOP`). Auf Ebenen ohne `PC`-Modus verhalten sich `JUMP` und `MOD` exakt wie `NOP`.
- **`COND_LT` (`OP = 12`):** Unsigned (`uint16`) Vergleich `A < B`. Nur `JUMP` interpretiert `A` als signed `int16` für relative Rückwärtssprünge.

## 3. Wertebereich von $R(x)$ & Sensor-Quantisierung ($R \to L_0$)
- **Größenordnung:** Startwerte um `1.0` pro Zelle (Gesamtenergie $\sum R(x) = \text{num\_cells}$).
- **Quantisierung:** Konfigurierbarer Skalierungsfaktor `sensor_scale` (Default: `1000.0`):
  `i_down_L0 = np.clip(np.round(R * sensor_scale), 0, 65535).astype(np.uint16)`.
- **Numerische Präzision:** Intern wird `R` (ebenso `clock_acc`) in `np.float64` geführt, damit der strenge Erhaltungssatz (`|R.sum() - initial_sum| < 1e-5`) auch über viele Takte und größere Gitter (z. B. `256` Zellen, bei denen `float32`-ULP bereits $> 10^{-5}$ wäre) eingehalten bleibt.

## 4. Aktives Pumpen durch $L_0$ (`src/env.py`)
- **Kopplung an `active_mask`:** Es pumpen ausschließlich Zellen mit `active_mask == True` im jeweiligen Realitäts-Takt.
- **Pump-Formel:** `p = ((o >> 4) & 0x0F) / 15.0 * p_max` (`0` = kein Pumpen).
  - Ziehen (`Bit 3 == 0`): bezieht sich auf `R[dir]` der Nachbarzelle.
  - Schieben (`Bit 3 == 1`): bezieht sich auf `R[x]` der aktuellen Zelle.
- **Konfliktauflösung:** Ist die Summe aller angeforderten Abflüsse aus einer Quellzelle `src` größer als `R[src]`, werden alle Abflüsse dieser Zelle proportional herunterskaliert (mit einem minimalen Sicherheitsfaktor `1 - 1e-12` gegen Rundung unter `0`), sodass `R >= 0.0` und die Massenerhaltung streng garantiert bleiben.

## 5. Mutation / Rauschen (`mutation_rate`)
- **Persistent auf `Memory`:** Pro aktiver Zelle in $L_{K-1}$ und Takt wird mit Wahrscheinlichkeit `mutation_rate` genau ein zufälliges Bit (`0..11`) in einem zufälligen der `num_mods * mod_len` Einträge von `Memory[x]` geflippt.

## 6. Energy-Clocking & Default-Parameter (`experiments/baseline.py`)
- **Max. 1 Takt pro Realitäts-Takt:** Wenn `clock_acc[x] >= clock_threshold`, wird genau 1 Rechentakt ausgelöst und `clock_threshold` abgezogen (der Rest verbleibt im Akkumulator).
- **Default-Werte für `baseline.py`:**
  - Anfangsverteilung $R$: `1.0 + Uniform(-0.1, 0.1)`, normiert auf `R.sum() == num_cells`
  - `alpha` (Diffusion): `0.10`
  - `p_max` (max. Pumpstärke): `0.25`
  - `clock_threshold`: `1.0`
  - `beta` (Stoffwechsel-Wärmeverlust pro aktivem Takt): `0.02`
  - `mutation_rate`: `1e-4`
  - `sensor_scale`: `1000.0`

## 7. Genetische Selektion & Initialisierung
- **Lokale horizontale Übernahme (`apply_selection` / `apply_horizontal_takeovers`):**
  - Synchroner Snapshot-Mechanismus am Ende jedes `Environment.step()` (verändert `R` nicht; Massenerhaltung bleibt exakt gewahrt).
  - Bei $R[x] < r_{\text{starve}}$ und $R[n^*] > \gamma \cdot R[x]$ werden `Memory[x]` (mit optionaler Kopier-Mutation `copy_mutation_rate`) sowie `lineage[x]` von $n^*$ übernommen; gleichzeitig werden `pc[x] = 0`, `mod[x] = 0`, `cond[:, x] = False` und `o[-1, x] = 0` zurückgesetzt.
- **Initialisierungsmodi (`init_mode`):**
  - `"random"` (Default): `Memory ~ Uniform(0..4095)`, `o ~ Uniform(0..65535)`, `cond = False`.
  - `"seeded"`: Wie `"random"`, jedoch erhalten `seed_positions` (Default `(0,)` für `< 8` Zellen bzw. `(0, num_cells // 2)` sonst) ein reines 12-Bit-Zero-Immediate-Minimalgenom (`build_harvester_genome`), das `L0.o` in 16 Takten von jedem Startzustand auf `0xFFF0` (`PULL` von `N0` mit maximaler Pumpstärke) treibt und über `MOD(~0x0004)` in ein `NOP`-Haltemodul springt.
  - `"zero"`: Optionaler Modus für deterministische Einzel- und Kopplungstests (`o = 0`).

## 8. Gleichseitiges Dreiecksgitter (Zickzack-Torus & FCC-Vorbereitung)
- **Topologie (`HexGrid2D` / Alias `TriangularGrid2D`):** Rechteckiges Odd-r-Zickzack-Gitter mit 6 Nachbarn (`N0..N5`) in gleichseitigen Dreiecks-Abständen (entspricht einer (111)-Schicht eines späteren 3D-FCC-Gitters). Ungerade Zeilen (`row & 1 == 1`) sind um `+0.5` nach rechts eingerückt; `height` muss gerade und $\ge 2$ sein, damit der obere und untere Torus-Rand streng reziprok anschließen.
- **GUI-Darstellung (`src/gui.py`):**
  - Bis `1024` Zellen (`<= 32x32`): nahtlose Pointy-Top-Sechseck-Voronoi-Zellen im kompakten Odd-r-Zickzack-Rechteck (linker/rechter Rand ohne diagonale Gesamtverschiebung) inkl. aktiver/übernommener Ränder und Pump-Pfeile.
  - Ab `> 1024` Zellen (`64x64`, `128x128`, `256x256`): vektorisierter NumPy->PPM-Raster-Renderer (`tk.PhotoImage`) für flüssige Darstellung großer Netze bei geringem RAM-Verbrauch.


