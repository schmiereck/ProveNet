# 21a — Vorstudien-Plan Etappe 6.3b: Offline-Machbarkeitsstudie Aktions-JEPA

**Stand:** 2027-01-01 (`[I]` Entwurf durch Architektin `antigravity` — **nichts gestartet**, Übergabe an `NetResearch` erst nach Abschluss von 6.1, Trainingsstart nur auf Thomas' eigenes Go)  
**Bezug:** Konkretisiert Abschnitt 3 und 4 aus [wiki/21](21_Offene_Objektkarte_JEPA_und_Doppelspur.md) sowie Etappe 6.3b in [wiki/20 §14](20_Roboter_Sprache_und_Auftragsebene.md).

---

## 1. Kernfrage (falsifizierbar)

Bevor ein größerer Umbau für „ständiges Mitlernen“ oder klassenlose 16-Objekt-Erkennung (Spur B) gestartet wird, soll eine **kleine, rein offline laufende Vorstudie (~1–2 Stunden auf dem Worker)** genau zwei Fragen beantworten:

1. **Trägt das unbeschriftete Aktions-Signal auf unseren `48×48`-Live-Bildern überhaupt?**  
   Lernt ein Aktions-JEPA-Encoder aus `(Bild_t, Aktion_t, ΔKopf_t, Gyro Δyaw_t) → Bild_{t+1}` ohne Deckenkamera-Labels echte Geometrie (Tiefe, Parallaxe, Eigenbewegung) — oder kollabiert er bzw. lernt nur statischen Zimmer-Hintergrund auswendig?
2. **Hilft ein Wach-/Schlaf-Adapter einem bestehenden Encoder ohne Vergessen?**  
   Verbessert ein leichtgewichtiger JEPA-Adapter auf dem aktuellen `u48`-Encoder (`evC@0` bzw. 6.1-Nachfolger) die Robustheit auf neuen Prüfläufen (`vd17`–Schritt 5), ohne die überwachten Kern-Metriken (`nah richtig`, `Grün-als-Gelb`, Hintergrund-Tests) zu beschädigen?

---

## 2. Daten-Bestandsaufnahme (Stand 2027-01-01, lokal geprüft)

Alle Live-Rohbild-Archive liegen in `HexaPush/data/raw/live_fsm/*.npz` (**91 Läufe, 316,5 MB**, `100 %` Rohbild-Abdeckung für jeden einzelnen Schritt), die zugehörigen Episoden (Aktionen, Kopfwinkel, 50-Hz-`gyro_log`, Deckenkamera-Wahrheit nur für Auswertung) in `HexaPush/data/episodes/live_fsm/*.npz`.

Die zeitliche Trennung übernimmt **exakt die saubere Daten-Grenze aus 6.1 (`NetResearch/PLAN_ENCODER_61.md`)**, damit Prüfergebnisse direkt vergleichbar bleiben und kein Testlauf je ins Training rutscht:

| Satz | Zeitraum / Läufe | Läufe | Konsekutive Paare `(t, t+1)` | Davon mit 50-Hz-`gyro_log` | Kopf ruhig / bewegt | Decken-Pose `gt_valid` | Verwendung |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Lernen** | `≤ 1798401424` (bis `vd14/vd15`) | **47** | **13.490** | 11.123 (43 Läufe) | 12.296 / 1.194 | 13.412 | Selbstüberwachtes Training (+ Linear-Probes) |
| **Auswahl** | `1798401425 .. 1798607449` (`vd16` + Stillstands-Läufe) | **14** | **1.323** | 1.323 (100 %) | 1.267 / 56 | 1.317 | Hyperparameter, Kollaps-Check, EMA-Rate |
| **Prüfen** | `≥ 1798607450` (`vd17`, `vd18`, `vd19b`, Schritt 5) | **30** | **4.853** | 4.853 (100 %) | 4.622 / 231 | 4.781 | **Einmalig am Ende** (unberührter Test-Satz) |
| **Gesamt (Rohbilder)** | alle `--raw-dir`-Läufe | **91** | **19.666** | **17.299** | 18.185 / 1.481 | 19.510 | Kein Rohbild verlässt den PC (nur `u48` + `16×16`) |

**Aktionsverteilung in den 13.490 Lern-Paaren** (ausreichende Vielfalt für Parallaxe und Drehung):
- Fortbewegung: `FWD` `4.171` (30,9 %), `BACK` `922` (6,8 %), `ARC_L/R` `490 / 595` (8,0 %)
- Drehung auf der Stelle: `TURN_L/R` `3.365 / 2.306` (42,0 %)
- Kopfbewegung (`LOOK_L/R/HOME`): `1.194` (8,9 %)
- Stillstand (`STOP`): `447` (3,3 %)

*(Zusatz-Reserve, zunächst nicht nötig: `652` ältere Live-Läufe ohne Rohbilder und ohne `gyro_log` mit `85.702` gespeicherten `fovea_rgb`-Paaren sowie unbegrenzte Simulator-Episoden inkl. unbekannter `foreign`-Objekte aus `6.3a`.)*

**Datenschutz / Datenhygiene (wie 6.1):** Auf den Worker gehen ausschließlich die gleichmäßigen `48×48`-Ausschnitte (`u48`) und `16×16`-Peripherie-Bilder plus `(action_id, Δpan, Δtilt, gyro_Δyaw, gyro_valid)`. Rohbilder (`320×240`) bleiben lokal.

---

## 3. Modell & Versuchsarme (minimal, ohne Umbau an Spur A)

**Eingabe & Basis-Architektur:** Identischer `u48`-Encoder wie in `netresearch/hexa_percept.py` (`fov 48×48` + `per 16×16` + `head` → `h ∈ R^128`), damit Ergebnisse 1:1 mit `evC@0` / dem 6.1-Nachfolger vergleichbar sind.

**Aktions-JEPA-Kern:**
- **Schüler-Encoder `E_s`** → `z_t ∈ R^128`
- **EMA-Lehrer `E_t`** (`τ = 0,996 → 0,999`, `stop_grad`) → Ziel `z_{t+1}`
- **Prädiktor `P(z_t, u_t) → ẑ_{t+1}`** (kleines 2-Schicht-MLP, `u_t = [one_hot(action_id), Δpan/60, Δtilt/60, gyro_Δyaw_rad, gyro_valid]`)
- **Verlust gegen Repräsentations-Kollaps (Pflicht bei 13,5k Paaren!):**
  - Prädiktions-Loss: `SmoothL1 / MSE(norm(ẑ_{t+1}), norm(z_{t+1}))`
  - **VICReg-Varianz- und Kovarianz-Term** auf `z_t` (verhindert, dass der Encoder einen konstanten Vektor ausgibt und den Loss trivial auf 0 drückt).

### Vier kompakte Vergleichsarme

| Arm | Start & Training | Zweck |
| :--- | :--- | :--- |
| **J0 (Referenz)** | Eingefrorener überwachter `u48`-Encoder (`evC@0` bzw. 6.1-Kandidat), kein JEPA | Basislinie für alle 4 Probes |
| **J1 (Reines Aktions-JEPA)** | Von Zufallsgewichten, **null Labels**, nur auf den `13.490` Live-Paaren (`Lernen`) | Prüft Frage 1: Wie viel Geometrie/Tiefe steckt allein im Bewegungs-Signal? |
| **J1-noAct (Kontroll-Ablation)** | Wie `J1`, aber Prädiktor bekommt `u_t = 0` (blind für Aktion/Kopf/Gyro) | Trennt echte Parallaxe/Bewegung von bloßer Bild-Ähnlichkeit (`z_{t+1} ≈ z_t`) |
| **J2 (Wach-/Schlaf-Adapter)** | Start bei `J0` + kleiner Adapter/LoRA (oder sehr kleiner LR), trainiert **gemeinsam** mit JEPA-Loss auf Live-Paaren + überwachtem Anker-Loss (Sim/Altdaten) | Prüft Frage 2 (`wiki/21 §3.2`): Verbessert die „Schlafphase“ `J0` ohne Vergessen? |

*(Hinweis: Optional kann `J1` in einem zweiten Schritt mit unbeschrifteten Simulator-Paaren inkl. `foreign`-Objekten ergänzt werden, falls `13.490` Live-Paare allein zu klein sind — in der Vorstudie bleiben die vier Arme oben aber bewusst schlank.)*

---

## 4. Vorab festgelegte Auswertung (4 eingefrorene Probes + Kollaps-Check)

Ausgewertet wird ausschließlich auf den **30 unberührten Prüfläufen (`≥ 1798607450`, 4.853 Paare)**. Die linearen Probes werden nur auf `Lernen` (`≤ vd15`) auf den **eingefrorenen** Merkmalen `z_t` angepasst:

| Probe | Aufgabe auf eingefrorenem `z_t` (bzw. `[z_t, z_{t+1}]`) | Was wird gemessen? |
| :--- | :--- | :--- |
| **P1: Tiefe & Richtung** | Linear-Probe auf `log(Abstand)` und `(sin, cos) Richtung` sichtbarer Dosen | Löst Bewegung/Parallaxe die Skalen-Ambiguität („Stuhlbein vs. Blumentopf“)? |
| **P2: Eigenbewegung & Stillstand** | Linear-Probe auf `[z_t, z_{t+1}]` für (a) echtes `Δyaw` (gegen Gyro) und (b) Stillstand an der Bande (gegen Deckenkamera `gt_robot_xy_yaw`) | Kodiert `z` echte Bildbewegung und Stillstand? |
| **P3: Wenig-Label-Effizienz** | Linear-Probe für Dosensichtbarkeit & Position, trainiert auf **nur 5 zufällig gewählten Lern-Läufen (~10 %)** | Verallgemeinert JEPA stärker, wenn kaum Labels da sind? |
| **P4: Kollaps & Hintergrund** | (a) Effektiver Rang (`exp(Entropie der Singulärwerte)`) und minimale Dimension-Std. von `z_t`; (b) bei `J2` zusätzlich alle **Hintergrund-Tests aus 6.1 Regel 5** + Kern-Metriken (`nah richtig`, `Grün-als-Gelb`) | Schließt Kollaps, Zimmer-Auswendiglernen und Vergessen aus |

---

## 5. Entscheidungskriterien (vor dem Start fest)

Die Vorstudie gilt als **Erfolg (grünes Licht für den Ausbau in Richtung Spur B / 16-Objekt-Erkennung)**, wenn **alle** Sicherheitsbedingungen und mindestens ein Nutzen-Kriterium erfüllt sind:

1. **Kein Kollaps (`P4a`):** Effektiver Rang von `z_t` auf den 30 Prüfläufen `≥ 32` (von 128), keine toten Dimensionen (`std_min > 0,05`).
2. **Echte Aktions-Nutzung:** `J1` schlägt die blinde Kontrolle `J1-noAct` auf **P1 (Tiefe/Richtung)** oder **P2 (`Δyaw`/Stillstand)** gepaart über die 30 Prüfläufe (Vorzeichentest einseitig `p < 0,05`).
3. **Mindestens ein tragfähiger Nutzen:**
   - **Entweder (Wach-/Schlaf-Nutzen):** `J2` verbessert gegenüber `J0` mindestens eine der Probes `P1–P3` signifikant (`p < 0,05` über die 30 Läufe), **ohne** bei den bestehenden überwachten 6.1-Kernwerten mehr als `1,0` Prozentpunkt zu verlieren und ohne Regression in den Hintergrund-Tests (`P4b`).
   - **Oder (Unüberwachtes Potenzial für Fremdobjekte):** Das rein ohne Labels trainierte `J1` erreicht auf **P1 (Tiefe)** mindestens **70 %** der Vorhersagegüte (`R²` bzw. Fehler-Reduktion gegen Mittelwert) des voll überwachten `J0`.

**Ehrlicher Abbruchpfad (Rot):**  
Kollabiert `J1`, unterscheidet es sich kaum von `J1-noAct`, oder bringt `J2` keinen messbaren Gewinn über `J0`, wird Aktions-JEPA auf `48×48`-Einzelbildern als unrentabel abgehakt. Für unbekannte Hindernisse in Spur B (`wiki/21`) gehen wir dann direkt den pragmatischen Weg über (a) zufällige `foreign`-Objekte im Simulator (`6.3a`) oder (b) ein kleines vortrainiertes Vision-Backbone auf dem PC.

---

## 6. Nächster Schritt (erst nach 6.1)

1. Nach Abschluss von 6.1 prüft `NetResearch` diesen Entwurf, ergänzt seine vorab festgelegte Vorhersage im `LOGBUCH` und schätzt die genaue Rechenzeit auf dem Worker.
2. Start der Vorstudie erst nach Thomas' eigenem Go.
