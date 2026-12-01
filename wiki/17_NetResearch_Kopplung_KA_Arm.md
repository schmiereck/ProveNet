# Experiment 30 — NetResearch × ProveNet Kopplung Stufe A (`K-A`: Zertifizierter 12-Bit Arm-Servo)

**Erste projektübergreifende Kopplung mit NetResearch (MuJoCo-Arm, 16×16-Fovea) über einen reinen Integer-Code-Vertrag (`uint16 -> action 0..8`), streng blind auf `side = 0` synthetisiert, in eine `12-Bit` `Ring1D(4)`-ISA kompiliert, über alle `65.536` Codes formal bewiesen (`4/4 PROVED` in `55.5 ms`) und als bit-exakte C99-Funktion + `65.536`-Zeilen-Wahrheitstabelle exportiert.**

![Experiment 30 Übersicht](images/exp30_netresearch_ka.png)

---

## 1. Aufgabe & Streng Blindes Protokoll (`side = 0 -> side = 1`)

- **Datensätze:** `arm_codes_train.csv` (`180.000` MuJoCo-Frames, davon `120.744` mit `side = 0` und `164` eindeutigen `uint16`-Codes) und `arm_codes_test.csv` (`36.000` Frames aus separaten Szenen: `24.596` `side = 0` geübt, `11.404` `side = 1` zurückgehalten).
- **16-Bit-Code-Format (`uint16`):** `code = hc | (hr << 4) | (cc << 8) | (cr << 12)` auf Zellen `0..15` der 16×16-Fovea (mit `cube = (7, 7)` zentriert) sowie `0xFFFF` für „Hand außer Sicht“ (`OOV`).
- **Blind-Invariante:** Die gesamte Parametersynthese (`src/netresearch_ka.py`: `synthesize_ka_params_side0`) sieht **ausschließlich Trainingszeilen mit `side == 0`**. Auf dem gehaltenen Test-Split (`side == 1`) sind **`54.79 %`** der vorkommenden `uint16`-Codes im `side = 0`-Training überhaupt nicht vorgekommen.

---

## 2. Rein ganzzahlige Fovea-Geometrie & `12-Bit` `Ring1D(4)`-Compilation

Ohne eine einzige Fließkommazahl oder Multiplikation zur Laufzeit rekonstruiert ProveNet auf `side = 0` eine stückweise lineare Fovea-Entzerrung plus Oktanten-Metrik (`eval_ka_integer_spec`):
- **Synthetisierte Fovea-Parameter (`ProveNet_Fovea`, aus `side == 0`):**
  `t1=7, s1=1, t2=11, s2=2, r_off=-5, c_off=1, kx=4, ky=5, dead_l1=28, oov_action=5` (`Train side=0 = 80.30 %`).
- **Lineare Ablation (`ProveNet_NoWarp`, aus `side == 0`):**
  `s1=0, s2=0, r_off=-4, c_off=1, kx=4, ky=5, dead_l1=24, oov_action=5` (`Train side=0 = 75.67 %`).
- **Kompilierung auf `Ring1D(4)` (`L1_het`, `12-Bit` ISA):**
  - `ProveNet_Fovea`: Form `(4, 1, 1104)`, `1102` Ticks, **`0/65.536` Bit-Abweichungen** zwischen `LayerStack` und `eval_ka_integer_spec`.
  - `ProveNet_NoWarp`: Form `(4, 1, 616)`, `612` Ticks, **`0/65.536` Bit-Abweichungen**.

---

## 3. Blinde Test-Ergebnisse (`arm_codes_test.csv`, `36.000` Frames)

| Modell | Geübt (`side=0`) | Blind Held (`side=1`) | Held sichtbar (`!= 0xFFFF`) | Held `±1 Oktant` (`±45°`) | Gesamt (`All`) | Held `% Bayes-Ceiling` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Side0_MemorizedLUT`** (Baseline) | `81.90 %` | `20.90 %` | `21.79 %` | `38.22 %` | `62.58 %` | `26.75 %` |
| **`ProveNet_NoWarp`** (Ablation, `616 W`) | `75.36 %` | **`68.55 %`** | **`71.47 %`** | `92.75 %` | `73.21 %` | `87.72 %` |
| **`ProveNet_Fovea`** (**Primär, `12-Bit Ring1D(4)`**) | **`80.41 %`** | **`66.35 %`** | **`69.17 %`** | **`92.76 %`** | **`75.95 %`** | `84.90 %` |
| **`Bayes_Ceiling`** (`arm_ceiling.json`) | `80.82 %` | `78.15 %` | `—` | `—` | `79.97 %` | `100.00 %` |

**Zwei physikalische Befunde der blinden Evaluation (`side = 1`):**
1. **Richtungstreue trotz Null-Training auf `side = 1`:** Eine reine Lookup-Tabelle bricht auf `20.90 %` ein, während **`ProveNet_Fovea`** **`99.49 %`** des Bayes-Ceilings auf `side = 0` erreicht und blind auf `side = 1` **`92.76 %`** innerhalb `±1 Oktant (±45°)` korrekt steuert (`+45.45` Prozentpunkte exakt gegenüber der LUT).
2. **Parallaxe (`hr ≈ 4.5`) & OOV-Limit (`0xFFFF`):** Da die Überblickskamera eine Parallaxe besitzt (`r_off = -5` für `action = 0` bei `(hc≈7.5, hr≈4.5)`), verschiebt der nichtlineare Fovea-Warp an den Randoktanten ca. `26 %` der `side=1`-Fälle um genau einen Oktanten (`100 %` auf `Aktion 3`, `95.3 %` auf `Aktion 8` innerhalb `±45°`). Gleichzeitig liefern **`4.08 %`** blinde `0xFFFF`-OOV-Frames ohne Zustandsspeicher (`oov_action=5`) systematisch `0 %` auf `side = 1` — im geschlossenen MuJoCo-Regelkreis bewegt sich die Hand aus `side = 1` dennoch strikt auf den Würfel zu.

---

## 4. Formale Verifikation (`4/4 PROVED`) & Bare-Metal C99 Export

Alle vier Sicherheits- und Geometrie-Theoreme wurden direkt über dem symbolisch abgerollten `12-Bit` `Ring1D(4)`-Stack (`ticks = 1102`) über alle **`65.536` `uint16`-Eingangscodes** vollständig mit `tier2_bitparallel` bewiesen:

| Theorem | Bedeutung | Status | Solver-Tier | Kegel (`Vars / Gates`) | Laufzeit |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`valid_action_range`** | Für alle `65.536` Codes gilt `action in 0..8` | **`PROVED`** | `tier2_bitparallel` | `16 / 956` | `5.70 ms` |
| **`oov_safe_recovery`** | `code == 0xFFFF -> action == 5` deterministisch | **`PROVED`** | `tier2_bitparallel` | `16 / 957` | `4.30 ms` |
| **`strict_metric_contraction`** | Jede Bewegungsaktion `1..8` reduziert gewählte `ux/uy`-Distanz strikt | **`PROVED`** | `tier2_bitparallel` | `16 / 2466` | `14.50 ms` |
| **`exact_geometry_65536`** | Bit-exakte Äquivalenz zur Fovea-Oktanten-Spezifikation über alle `65.536` Codes | **`PROVED`** | `tier2_bitparallel` | `16 / 5290` | `31.00 ms` |

- **Bare-Metal C99 (`exports/ka_arm_provenet.c`):** Unter `gcc -O2 / -Os -std=c99 -Wall -Wextra -Werror` warnungsfrei kompiliert, gegen alle **`65.536` Codes** bit-exakt verifiziert (`0/65.536` Abweichungen), **`.text = 544 B`** (`flash = 9.584 B` inkl. `.rodata`), **`35.64 µs` / Block (`1102` Ticks)**.
- **Übergabe an NetResearch:** Vollständige `65.536`-Zeilen-Wahrheitstabelle unter `experiments/brains/exp30_ka_arm_truth_table.csv` (`code,action`).

---

## 5. Reproduzierung & Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_netresearch_ka.py -v
.\.venv\Scripts\python.exe experiments\run_netresearch_ka.py
.\.venv\Scripts\python.exe experiments\plot_netresearch_ka.py
```

- Implementierung: [src/netresearch_ka.py](file:///C:/Users/thomas/Projekte/ProveNet/src/netresearch_ka.py)
- Tests (`4` Tests): [tests/test_netresearch_ka.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_netresearch_ka.py)
- Rohdaten & Wahrheitstabelle: [exp30_netresearch_ka.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp30_netresearch_ka.json) · [exp30_ka_arm_truth_table.csv](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp30_ka_arm_truth_table.csv) · [ka_arm_provenet.c](file:///C:/Users/thomas/Projekte/ProveNet/exports/ka_arm_provenet.c)
