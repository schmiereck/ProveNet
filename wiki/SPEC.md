# SPEC.md – Hierarchische Zellular-Architektur mit thermodynamischer Selektion

## 1. Projektziel & Leitprinzipien
Entwicklung einer minimalen, Turing-vollständigen und **100 % totalen** (absturzfreien) zellulären Rechenarchitektur in Python/NumPy für Experimente mit:
- parallelen Berechnungen auf 1D- und 2D-Hexagonal-Gittern,
- konkurrierenden, selbstreplizierenden Programmen ohne künstliche Übernahme-Befehle,
- gestapelten Meta-Ebenen ($L_0 \dots L_k$), bei denen der Output von $L_{m+1}$ den Opcode-Strom für $L_m$ bildet,
- thermodynamischer Selektion (Rechenzeit als Belohnung für lokale Energie-/Werte-Bündelung gegen Entropie).

**Design-Regeln:**
1. **Totalität:** Jedes beliebige 12-Bit-Muster ist ein gültiger, deterministischer Befehl. Keine Exceptions, kein Undefined Behavior, kein Hardware-Stack.
2. **Zero-Immediate:** Befehle enthalten keine eingebetteten Konstanten. Alle Operanden (Daten, Shift-Weiten, Sprung-Offsets, Modulnummern) stammen ausschließlich aus den Datenkanälen.
3. **Homogenität:** Jede Zelle in jeder Ebene $L_0 \dots L_k$ nutzt exakt dasselbe Interface und denselben Decoder.
4. **Performance:** Alle Gitter-Updates erfolgen vollständig vektorisiert über NumPy (`uint16` / `float32`) mit synchronem Double-Buffering.

---

## 2. Modul-Architektur

```text
repo/
├── wiki/                # Anforderungen, Dokumentation, Labor-Logbuch, Ergebnisse
│   └── SPEC.md
├── src/
│   ├── topology.py      # Gitter-Geometrien (Ring1D, HexGrid2D)
│   ├── isa.py           # 12-Bit-Befehlssatz, Decoder, vektorisierte ALU
│   ├── stack.py         # Vertikale Kopplung L0..Lk, optionaler PC/MOD-Modus
│   └── env.py           # Konservative Realitäts-Ebene (Diffusion, Pumpen, Energy-Clocking)
├── tests/
│   ├── test_isa.py      # Vollständigkeits- & Determinismus-Tests
│   ├── test_topology.py # Nachbarschafts- & Modulo-Tests
│   └── test_env.py      # Erhaltungssatz-Tests (Masse/Energie streng konstant)
└── experiments/
    └── baseline.py      # Erstes 2-Ebenen-Experiment mit Entropie- & Takt-Logging
```

---

## 3. Topologie (`topology.py`)

Abstrakte Basisklasse `Topology`:
- `num_cells: int`
- `num_neighbors: int`
- `neighbors: np.ndarray` der Form `(num_cells, num_neighbors)` mit den Zell-Indizes der Nachbarn.

**Zu implementierende Topologien:**
1. **`Ring1D(size)`**: 1D-Ring, `num_neighbors = 2` (`N0 = links`, `N1 = rechts`, periodisch).
2. **`HexGrid2D(width, height)`** *(Alias `TriangularGrid2D`)*: 2D-Gleichseitiges-Dreiecksgitter (rechteckiger Odd-r-Zickzack-Torus mit geradem `height`, kompatibel zu einer (111)-Schicht eines 3D-FCC-Gitters), `num_neighbors = 6` (`N0..N5`).

**Topologie-Unabhängigkeit:**
Die ISA adressiert bis zu 6 Nachbarn (`SRC` 2..7). Bei Topologien mit weniger als 6 Nachbarn wird der Quell-Index per Modulo abgebildet:
`neighbor_slot = (src - 2) % num_neighbors`.

---

## 4. Zellen-Zustand & 12-Bit-ISA (`isa.py`)

### 4.1 Wortbreite & Zustand pro Zelle
- **Datenwortbreite:** `N = 16 Bit` (`np.uint16`).
- **Ausgang:** Genau **1 Output `o`** (`uint16`), der am Taktende als neuer Zellzustand an alle horizontalen Nachbarn sowie vertikal nach oben und unten sichtbar ist.
- **Bedingungszustand:** `cond` (`bool`, 1 Bit) – steuert bedingte Ausführung im Folgetakt.
- **Optionaler Kontrollfluss (nur für autonome Ebenen, z. B. $L_k$):**
  - `pc` (`uint16`): Programmzeiger innerhalb des aktiven Moduls.
  - `mod` (`uint16`): Aktive Modul-ID.
  - **Kein Hardware-Stack.**

### 4.2 12-Bit-Opcode-Layout
Jeder Befehl wird aus den unteren 12 Bit eines `uint16`-Wortes dekodiert:

| Bits | Feld | Breite | Bedeutung |
| :--- | :--- | :---: | :--- |
| `0..3` | `OP` | 4 Bit | Opcode (`0..15`, alle 16 Werte belegt) |
| `4..6` | `SRC_A` | 3 Bit | Quelle A: `0`=`o`, `1`=`i_down`, `2..7`=`N0..N5` |
| `7` | `NEG_A` | 1 Bit | Wenn `1`: `A = ~A` (bitweise 16-Bit-Negation) |
| `8..10` | `SRC_B` | 3 Bit | Quelle B: `0`=`o`, `1`=`i_down`, `2..7`=`N0..N5` |
| `11` | `NEG_B` | 1 Bit | Wenn `1`: `B = ~B` (bitweise 16-Bit-Negation) |

### 4.3 Befehlssatz (16 totale Opcodes)
*Hinweis: `A` und `B` bezeichnen die bereits ggf. negierten 16-Bit-Werte.*

| OP | Name | Wirkung |
| :-: | :--- | :--- |
| `0` | `NOP` | `o` bleibt unverändert |
| `1` | `AND` | `o = A & B` |
| `2` | `OR` | `o = A \| B` |
| `3` | `XOR` | `o = A ^ B` |
| `4` | `ADD` | `o = (A + B) & 0xFFFF` *(Subtraktion via `NEG_B` + `1`)* |
| `5` | `SHL` | `o = (A << (B & 0x0F)) & 0xFFFF` |
| `6` | `SHR` | `o = A >> (B & 0x0F)` |
| `7` | `ROL` | Bit-Rotation von `A` um `(B & 0x0F)` nach links |
| `8` | `ROR` | Bit-Rotation von `A` um `(B & 0x0F)` nach rechts |
| `9` | `SET_ONE` | `o = 1` *(GA-Abkürzung; `0` = `A & ~A`, `0xFFFF` = `A \| ~A`)* |
| `10` | `COND_NZ` | `cond = (A != 0)` |
| `11` | `COND_EQ` | `cond = (A == B)` |
| `12` | `COND_LT` | `cond = (A < B)` |
| `13` | `SELECT` | `o = A if cond else B` *(verzweigungsloses IF)* |
| `14` | `JUMP` | Wenn `cond` und `PC` aktiv: `PC = (PC + int16(A)) % MOD_LEN` |
| `15` | `MOD` | Wenn `cond` und `PC` aktiv: `MOD = A % NUM_MODS; PC = 0` *(Tail-Call)* |

---

## 5. Vertikale Ebenen-Kopplung (`stack.py`)

Das System besteht aus $K$ gestapelten Ebenen $L_0, L_1, \dots, L_{K-1}$ über derselben `Topology`:

```text
Realität (R)  ──[Sensor: i_down]──►  L0  ──[o -> i_down]──►  L1  ──► ... ──► Lk
Realität (R)  ◄──[Aktor: o]────────  L0  ◄──[o -> i_up]────  L1  ◄── ... ◄── Lk
```

- **Aufwärts (Feedback):** `i_down` von $L_m$ erhält den Output `o` von $L_{m-1}$ (für $L_0$: den quantisierten Realitätswert `uint16(R[x])`).
- **Abwärts (Steuerung):** `i_up` von $L_m$ erhält den Output `o` von $L_{m+1}$ und nutzt dessen untere 12 Bit als aktuellen Opcode.
- **Oberste Ebene $L_{K-1}$:** Läuft im autonomen `PC`/`MOD`-Modus mit eigenem Modulspeicher `Memory[num_cells, num_mods, mod_len]` (oder optional ebenfalls fremdgesteuert/verrauscht).
- **Double-Buffering:** Alle aktiven Zellen lesen aus dem Zustand $t$ und schreiben synchron in den Puffer $t+1$.

---

## 6. Realitäts-Ebene & Thermodynamische Selektion (`env.py`)

Die Realität ist ein **konservatives Skalarfeld** $R(x) \in \mathbb{R}_{\ge 0}$ auf derselben `Topology`.

### 6.1 Strenger Erhaltungssatz
$$\sum_{x} R(x) = \text{const.}$$
Kein Schritt (weder Diffusion noch Aktor-Pumpen noch Stoffwechsel) darf Energie erzeugen oder vernichten.

### 6.2 Dynamik pro Realitäts-Takt
1. **Natürliche Entropie (Diffusion):**
   Jede Zelle gibt einen festen Anteil $\alpha \in (0, 0.5)$ (z. B. `0.10`) ihres Wertes gleichmäßig an ihre Nachbarn ab:
   $$\Delta R_{\text{diff}}(x) = -\alpha R(x) + \frac{\alpha}{\text{deg}(x)} \sum_{n \in N(x)} R(n)$$
2. **Aktives Pumpen durch $L_0$ (Aktorik):**
   Der Output `o` jeder Zelle in $L_0$ steuert einen gerichteten Fluss zu/von einem Nachbarn (ohne Masse zu erzeugen):
   - Untere 3 Bit von `o`: Ziel-Nachbar `dir = (o & 0x07) % num_neighbors`.
   - Bit 3 von `o`: Richtung (`0` = ziehen von `dir` nach `x`, `1` = schieben von `x` nach `dir`).
   - Bits `4..7` von `o`: Pumpstärke $p \in [0, p_{\max}]$ (z. B. $p_{\max} = 0.25$ des verfügbaren Wertes der Quellzelle).
   - Alle Flüsse werden konservativ bilanziert (bei Konflikten proportional skaliert, sodass $R(x) \ge 0$ garantiert bleibt).
3. **Energy-Clocking (Rechenzeit als Belohnung):**
   - Jede räumliche Position $x$ besitzt einen Takt-Akkumulator `clock_acc[x]`.
   - Pro Realitäts-Takt: `clock_acc[x] += R[x]`.
   - Alle Positionen mit `clock_acc[x] >= CLOCK_THRESHOLD` bilden eine Boolean-Maske `active_mask`.
   - Nur die vertikalen Türme ($L_0 \dots L_{K-1}$) an Positionen mit `active_mask == True` führen einen Rechentakt aus und ziehen `CLOCK_THRESHOLD` von `clock_acc[x]` ab.
   - **Stoffwechsel-Kosten (konfigurierbar):** Jeder ausgeführte Rechentakt dissipiert einen kleinen Anteil $\beta \cdot R(x)$ gleichmäßig an die Nachbarn (Wärmeverlust).
4. **Mutation / Rauschen:**
   - Konfigurierbare Bit-Flip-Rate `mutation_rate` auf den aktiven Opcodes/Zuständen der obersten Ebene.

---

## 7. Abnahme-Kriterien & Erste Experimente

Der Coding-Agent soll in dieser Reihenfolge implementieren und verifizieren:
1. **`tests/test_topology.py`**: Symmetrie und Periodizität von `Ring1D` und `HexGrid2D` prüfen.
2. **`tests/test_isa.py`**:
   - Alle 16 Opcodes mit beliebigen 12-Bit-Zufallsmustern testen (keine Crashes).
   - Nachweisen, dass Konstanten (`0`, `0xFFFF`), ein einfacher Zähler und gerichteter Signaltransport in `Ring1D` funktionieren.
3. **`tests/test_env.py`**:
   - Über 1.000 Takte mit zufälligen $L_0$-Outputs sicherstellen, dass `abs(R.sum() - initial_sum) < 1e-5` und `R.min() >= 0.0` gilt.
   - Nachweisen, dass Zellen mit höherem $R(x)$ signifikant mehr Rechentakte erhalten.
4. **`experiments/baseline.py`**:
   - Ein 2-Ebenen-System ($L_0, L_1$) auf `Ring1D(64)` und `HexGrid2D(16, 16)` starten.
   - Logging pro Epoche: Shannon-Entropie von $R$, Maximum/Varianz von $R$, ausgeführte Takte pro Zelle, sowie Zustands-Entropie von $L_0$ vs. $L_1$.

---

## 8. Genetische Selektion & Initialisierung

### 8.1 Lokale horizontale Vererbung (`env.py` / `stack.py`)
Statt einer äußeren GA-Schleife erfolgt die Selektion direkt auf dem Gitter über Energiegefälle (Verhungern & Übernahme):
- **Bedingung pro Realitäts-Takt:** Für jede Zelle $x$ mit $R[x] < R_{\text{starve}}$ wird der energiereichste direkte Nachbar $n^* = \arg\max_{n \in N(x)} R[n]$ geprüft.
- **Übernahme:** Wenn $R[n^*] > \gamma \cdot R[x]$ gilt, überschreibt der Nachbar $n^*$ die Zelle $x$:
  - `Memory[x] = Memory[n*].copy()`
  - **Kopier-Mutation:** Mit Wahrscheinlichkeit `copy_mutation_rate` wird dabei sofort ein zufälliges Bit in `Memory[x]` geflippt (zusätzlich zur laufenden `mutation_rate`).
  - **Reset der übernommenen Zelle:** `pc[x] = 0`, `mod[x] = 0`, `cond[x] = False` und `o[-1, x] = 0` auf $L_{K-1}$, damit das neue Genom sauber startet.
- **Default-Parameter:**
  - `R_starve = 0.25` *(bei Startwert $R \approx 1.0$)*
  - `gamma = 2.0` *(Nachbar muss mindestens doppelt so viel Energie haben)*
  - `copy_mutation_rate = 0.1` *(10 % Chance auf 1 Bit-Flip bei jeder Replikation)*

### 8.2 Strukturierte Initialisierung (`init_mode`)
`stack.py` und `baseline.py` unterstützen zwei Hauptmodi:
1. **`init_mode = "random"` (Ursuppe / Default):**
   - `Memory`: `Uniform(0..4095)`
   - `o`: `Uniform(0..65535)` *(Startrauschen auf allen Ebenen)*
   - `cond`: `False`
2. **`init_mode = "seeded"` (Sanity-Check für Selektion):**
   - Wie `random`, aber an 1–2 Startpositionen wird ein handgeschriebenes Minimal-Genom in `Memory` gesetzt, das $L_0$ gezielt Energie von Nachbarn ziehen lässt.
   - **Abnahmetest (`tests/test_selection.py`):** Im `seeded`-Modus muss nach einigen Hundert Takten messbar sein, dass sich das gesäte Genom über die lokale Vererbung auf Nachbarzellen ausbreitet und die Energie-Varianz gegenüber reinem Rauschen deutlich ansteigt.
