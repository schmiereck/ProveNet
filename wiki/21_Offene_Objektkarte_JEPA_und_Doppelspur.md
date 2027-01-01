# 21 — Forschungsrichtung: Doppelspur-Architektur, Offene 16-Objekt-Karte & Aktions-JEPA

**Status:** `[I]` Langfristige Forschungs- und Architektur-Richtung (Festgehalten am 2026-12-30 auf Wunsch von Thomas; **nichts gestartet**, setzt bewusst erst nach Abschluss von Paket 2 / Schritt 5 ein).  
**Bezug:** Baut unmittelbar auf der modularen Architektur aus [wiki/19](19_Hierarchische_Zeitskalen_und_Experten.md) (`E3 → E0`), [wiki/20](20_Roboter_Sprache_und_Auftragsebene.md) (Roboter-Sprache, `obs_v2`, `robot_v5`) und der Map-Visualisierung (`HexaPush/robot/map_view.py`) auf.

---

## 1. Leitmotiv: Doppelspur-Architektur („Stabil + Schlau parallel“)

Ein zentrales Architektur-Prinzip für alle zukünftigen Ausbaustufen ist die **konsequente Zwei- bzw. Mehrgleisigkeit (Dual-Track / Shadow-Mode)**:

> Zu jedem neuen, „schlauen“, lernenden und potenziell noch instabilen Modul (**Spur B**) läuft immer ein einfaches, „dummes“, bewährtes und stabiles Basis-Modul (**Spur A**) parallel mit.

```mermaid
flowchart LR
    IN["Sensoren / Kamerabild / Auftrag"] --> A["Spur A: Stabil & Bewaehrt (z.B. v18c + 4-Dosen-Map + ppo_e6_s0)"]
    IN --> B["Spur B: Schlau & Experimentell (z.B. 16-Objekt-JEPA / neues RL-Netz)"]
    A --> ARBITER["Profil-Schiedsrichter & Shadow-Logger"]
    B -.->|"Shadow-Betrieb: nur loggen & messen"| ARBITER
    B -->|"Aktiv-Betrieb: nur bei klarem Bedarf & Rueckfall auf A"| ARBITER
    ARBITER --> E0["E0 Safety Shield (formal bewiesen)"]
    E0 --> HW["Roboter / Simulator"]
```

### Vier Betriebsmodi der Doppelspur

| Stufe | Rolle von Spur B (Experimentell) | Wirkung auf den Roboter | Beispiel aus heutigem System |
| :--- | :--- | :--- | :--- |
| **0. Offline-Replay** | Läuft nur auf gespeicherten `--raw-dir`-Episoden | Keine | `TurnVO` Offline-Abnahme (`vd14+vd15`) |
| **1. Shadow-Mode (passiv)** | Rechnet live parallel mit, schreibt Ausgaben in die Episode und erscheint optional in `map_view.py` | **Keine** — Spur A steuert 100 % | `vo_angle` & `no_progress_steps` im Gyro-Betrieb |
| **2. Begrenzte Delegation mit Rückfall** | Spur B übernimmt in einem eng definierten Bereich; bei Unsicherheit, Stocken oder Budget-Ende übernimmt sofort Spur A | Gesteuert, aber abgesichert durch Spur A | **`TwoNets` (`robot_v5`):** `t2_r2` nahe markierter Dose, Rückfall auf `ppo_e6_s0` nach `10` ohne Fortschritt / `40` Schritten |
| **3. Ablösung nach Abnahme** | Erst nach bestandenen Vorab-Regeln (Sim mit+ohne Gyro + Live) wird Spur B selbst zur neuen Spur A | Neues Standard-Profil | `evC@0` löst `v17s` ab (`robot_v4` → `robot_v5`) |

**Architektur-Gewinn:** Forschung und Experimente können jederzeit direkt am echten Tischdaten-Strom mitlaufen, ohne jemals die erreichte Zuverlässigkeit des Roboters zu gefährden — und jede neue Idee muss sich im echten Vergleich gegen das „dumme“ Modul beweisen.

---

## 2. Offene Objekt-Karte: Der geplante 16-Objekt-Vektor

### 2.1 Grenze der heutigen 4-Dosen-Karte (Spur A)
Heute kennt der Roboter nur genau **4 benannte Farbslots** (`Rot, Grün, Blau, Gelb`) plus die 2 Tore (`A, B`):
- Vision (`v18c@1`, `b1@0`, `evC@0`) → `GyroPose`/`RemotePose` (`_cans[4, 2]`) → `build_obs_v1` (36) / `build_obs_v2` (46) → `ppo_e6_s0` / `t2_r2`.
- **Folge:** Unbeklebte Dosen, Holzklötze, Becher oder reale Raum-Gegenstände fallen komplett durch das Raster.

### 2.2 Zielbild: 16 generische Objekt-Slots (Spur B)
Um den späteren Übergang ohne Bruch vorzubereiten, wird neben der festen 4-Dosen-Karte ein **generischer Objekt-Vektor für bis zu `N = 16` erkannte Objekte pro Kamerabild** eingeplant (ausreichend für ein typisches `53°`-Kamerabild im Labor oder einem belebteren Zimmer).

**Geplanter Datenvertrag pro Bild (`frame_objects_v1`, umgesetzt in `HexaPush/robot/planner/frame_objects.py`):**

```text
Pro Bild: bis zu N = 16 Objekt-Slots i = 0 .. 15
  obj_i      : float in [0, 1]     # Klassenlose "Objectness": steht hier ueberhaupt ein Koerper (kein Tisch/Bande)?
  dx_i, dy_i : float [m]           # Lage relativ zur Robotermitte (egozentrisch, wie heute)
  radius_i   : float [m]           # Geschaetzter Fussabdruck / Breite fuer Ausweichabstand
  z_i        : float[D]            # Kontinuierlicher Objekt-Vektor im Latent-Space (D = 16, Norm 1)
```

**Vorgemerkte Erweiterung für `frame_objects_v2` (Ausrichtung & Grundform nicht-runder Objekte, `[I]`, Thomas / HighLevel 2027-01-01):**  
Für längliche Gegenstände (Klötze, liegende Dosen mit Rollrichtung) und perspektivisch auch für Pick-&-Place mit einem 2-Finger-Parallel-Greifer soll der künftige Detektor von Anfang an in seinen **Trainingsbeschriftungen** (und mit Einführung des Detektors als `frame_objects_v2`) zusätzlich vorsehen:
- **Hauptachse (180°-symmetrisch, ohne Vorn/Hinten):** `(cos 2θ, sin 2θ)` im Roboterrahmen
- **Orientierungs-Sicherheit:** `orient_conf ∈ [0, 1]` (bei stehenden runden Dosen / Bällen `0`)
- **Größe & Streckung:** halbe Länge & halbe Breite `(r_major, r_minor)` (+ optional `height` im 3D-/Arm-Einsatz) statt nur Kreis-Radius — kodiert zugleich unabhängige Größe (`r_major`), Schlankheit (`r_minor / r_major`) und die Greifbreite (`2 · r_minor`).
- **Grundform (2 kontinuierliche Form-Skalare statt starrer Klassen):**
  - `roundness ∈ [0, 1]`: eckig (`0` = Würfel/Klotz) ↔ rund (`1` = Dose/Zylinder/Ball)
  - `solidity ∈ [0, 1]`: voll/konvex (`1` = Klotz/Dose) ↔ konkav/hohl (`< 0,7` = `L`-, `U`- oder `O`-Form; Flächenanteil an der konvexen Hülle).
- **Komplexe Topologie (`L`, `U`, `O`, Henkel):** bleibt bewusst im kontinuierlichen Vektor **`z[16]`** (für Wiedererkennung & gelernte Greifpunkte) – bzw. für kollisionsfreies Greifen/Umfahren lässt sich eine große `L`/`U`-Form in der 16-Slot-Karte geometrisch auch als 2–3 Einzelbalken darstellen.  
*(In `frame_objects_v1` wird dies bewusst noch nicht als totes Feld eingebaut, solange kein Detektor es füllt; ebenso bleibt `obs_v2` für 6.2 bei 46 Werten.)*

**Wie die offene Karte (Spur B) damit arbeitet:**
1. **Geometrie bleibt sauber getrennt:** Wie heute dreht Python `(dx_i, dy_i)` per `cos(yaw), sin(yaw)` in feste Weltkoordinaten — das Vision-Netz muss keine absolute Tisch-Geometrie auswendig lernen.
2. **Daten-Assoziation über Ort + Vektor-Ähnlichkeit:** Ein gesehenes Objekt wird einem vorhandenen Map-Eintrag `(x, y, radius, z_mittel, age, hits)` zugeordnet, wenn Abstand **und** Kosinus-Ähnlichkeit `cos(z_i, z_mittel)` passen; sonst entsteht ein neuer Eintrag (z. B. bis `32–64` Einträge in der Weltkarte).
3. **Alte Klassen als Prototypen ohne Bruch:**
   - „Rote Dose“, „Gelbe Dose“ oder „Tor A“ sind schlicht **Prototyp-Vektoren** (oder lineare Abfragen) in demselben Raum `z`.
   - Eine **lila Dose** liegt im Vektorraum `z` kontinuierlich zwischen Rot und Blau.
   - Ein **unbekannter grauer Würfel** erzeugt `obj_i ≈ 1`, landet als unbekannter Vektor in der Karte und kann **sofort als Hindernis umfahren werden**, ohne dass er vorher einer bekannten Klasse zugeordnet werden muss!
   - Wird später auf Würfel nachgelernt (oder per Few-Shot ein Prototyp benannt), bildet sich eine neue Region im Raum `z` — **ohne Änderung an Map-Format, Protokoll oder Fahr-Schnittstelle**.
4. **Anbindung ans Fahren (Doppelspur):**
   - **Spur A** fährt weiter auf der bewährten 4-Dosen-Karte.
   - **Spur B** kann im ersten Schritt den nächstgelegenen unbekannten Hindernis-Eintrag direkt über denselben Ausweich-Kanal (`avoid`-Geometrie / `AvoidNet`) einspeisen oder später die `K` nächsten Hindernisse `(dx, dy, radius, role)` an ein `obs_v3`-Netz übergeben.
5. **Visualisierung (`robot/map_view.py`):**
   - Das bestehende `MapSnapshot`-Format lässt sich später sauber um ein optionales Feld `extra_objects: list[tuple[float, float, float, float, str]]` (`x, y, radius, conf, label`) erweitern, um Spur B direkt als halbtransparente Hindernisse in derselben Live- und Sim-Karte anzuzeigen.

### 2.3 Bekannte Grenzen (ehrlich aus früheren Experimenten von Thomas)
- **Skalen-Ambiguität bei kleiner Auflösung:** Bei `48×48` und einfarbigen geometrischen Körpern ist im Einzelbild ein nahes schmales Objekt (z. B. Stuhlbein) kaum von einem fernen größeren Objekt (z. B. Blumentopf) unterscheidbar.
- **Reine 4-Farben-Klassifikatoren unterdrücken Unbekanntes:** Ein nur auf 4 Farben trainiertes Netz ignoriert fremde Körper aktiv. Für echte klassenlose `obj_i`-Erkennung braucht es daher entweder (a) zufällige Fremdkörper im Simulator-Training *oder* (b) Bewegung/Parallaxe (siehe Abschnitt 3) *oder* (c) ein kleines vortrainiertes Vision-Backbone auf dem PC.
- **Automatische unüberwachte Klassenbildung** im laufenden Betrieb ist als sehr datenhungrig und wackelig bekannt und vorerst **kein** Ziel — zuerst geht es um **stabile Hindernis-Erkennung + kontinuierliche `z`-Repräsentation**.

---

## 3. Aktions-JEPA & dauerhafte Anpassung („Wach-/Schlaf-Zyklus“)

### 3.1 Warum Aktions-JEPA statt reinem Einzelbild-JEPA?
- **Klassisches I-JEPA** (verdeckte Bildausschnitte im Einzelbild) findet auf kleinen, texturarmen `48×48`-Tischbildern wenig Struktur.
- **Aktions-JEPA über die Zeit (Action-Conditioned V-JEPA)** nutzt dagegen genau das, was ein fahrender Roboter ohnehin hat:

```mermaid
flowchart LR
    I0["Bild(t)"] --> ES["Schueler-Encoder E_s"]
    ES --> Z0["z(t)"]
    Z0 --> PRED["Predictor P"]
    ACT["Aktion(t) + Gyro d_yaw"] --> PRED
    PRED --> Z1H["Vorhersage z_hat(t+1)"]
    I1["Bild(t+1)"] --> ET["EMA-Lehrer-Encoder E_t (stop-grad)"]
    ET --> Z1["Ziel z(t+1)"]
    Z1H -.->|"Latent-Loss (kein Pixel-Rebuild!)"| LOSS["Verlust || z_hat(t+1) - z(t+1) ||"]
    Z1 -.-> LOSS
```

- **Löst das Stuhlbein-/Blumentopf-Problem physikalisch:** Durch die bekannte Eigenbewegung `(Aktion, Δyaw)` bewegen sich nahe Objekte im Bild stark (große Parallaxe) und ferne Objekte schwach. Um `z(t+1)` richtig vorherzusagen, **muss** der Encoder Tiefe, Raumgeometrie und bewegliche vs. starre Objekte im Vektor `z` kodieren.
- **Kostenloses Selbst-Lernsignal im Betrieb:** Jeder echte Schritt mit `--raw-dir` und `--gyro-log` liefert automatisch ein Trainings-Triplet `(Bild_t, Aktion_t, Δyaw, Bild_{t+1})` — **ohne Deckenkamera und ohne manuelle Labels**.

### 3.2 Sicheres „ständiges Mitlernen“: Das Wach-/Schlaf-Prinzip
Naives Live-Update von Netzgewichten während der Fahrt scheitert fast immer an zwei Problemen:
1. **Katastrophales Vergessen** (5 Minuten vor einer weißen Wand löschen die gelbe Dose).
2. **Moving Target** (verschiebt sich `z(t)` im Betrieb, werden nachgeschaltete Köpfe für Abstand/Richtung/Schieber sofort blind).

Die Doppelspur-Lösung dafür ist der **Wach-/Schlaf-Zyklus**:

1. **Wachphase (Betrieb am Tisch — Gewichte eingefroren):**
   - Spur A steuert stabil; Spur B läuft im Shadow-Mode mit.
   - Der Roboter zeichnet nebenbei automatisch neue `(Bild_t, Aktion_t, Δyaw, Bild_{t+1})`-Folgen in einen Replay-Puffer auf.
   - Sofortige Anpassung an neue Objekte erfolgt gefahrlos über neue Einträge/Prototypen in der **Map** (episodisches Gedächtnis, keine Gewichtsänderung).
2. **Schlafphase (zwischen Läufen / nachts auf PC oder Worker):**
   - Ein **JEPA-Adapter / LoRA-Modul** auf Spur B lernt gemeinsam auf:
     - **neuen Live-Erfahrungen** (Aktions-JEPA-Loss ohne Labels → Anpassung an neues Licht, neue Möbel, neue Hindernisse), **und**
     - **alten Anker-Daten mit Labels** (Simulator + bisherige Live-Läufe → verhindert Vergessen und hält den `z`-Raum für metrische Köpfe verankert!).
3. **Automatisches Sicherheits-Gate:**
   - Nach jeder Schlafphase laufen feste Offline- und Simulator-Prüfungen (z. B. `vd14–vd18`-Anker + Kontrollfahrten).
   - **Nur bei grünem Gate** rückt der neue Spur-B-Stand nach; bei Rückschritt bleibt Spur A unberührt und der Schlaf-Kandidat wird verworfen.

---

## 4. Einordnung in den Fahrplan (wann was dran ist)

Diese Forschungsrichtung startet **nicht** vor Abschluss der laufenden Etappen, ist aber ab jetzt beim Entwurf neuer Schnittstellen (insbesondere `map_view.py`, `WorldState` und zukünftigem `obs_v3`) mitgedacht:

1. **Jetzt (laufend):** Paket 2 abschließen (Schritt C „Blick nach unten“ im Simulator, `vo`-Live-Check nach Servo-Tausch) + **Schritt 5** (echtes LLM über `/command` + `/status` ohne Decken-Hilfe, optional Choice-/Logit-API).
2. **Etappe 6.3b (Forschungs-Vorstudie bei `NetResearch`, offline, Null Risiko):**  
   Aktions-JEPA auf den **bereits vorhandenen `--raw-dir`-Live-Läufen** (`91` Läufe / `19.666` Paare, streng nach `Lernen`/`Auswahl`/`Prüfen` getrennt) als reine Offline-Machbarkeitsstudie — detaillierter, falsifizierbarer Vorstudien-Plan inkl. Daten-Bestandsaufnahme in [wiki/21a](21a_Vorstudie_Aktions_JEPA_63b.md).
3. **Etappe 6b (Spur B im Shadow-Mode):**  
   16-Objekt-Slot-Detektor (`frame_objects_v1`) mit zufälligen Fremdkörpern im Simulator trainieren, als **Spur B** parallel zur 4-Dosen-Karte mitlaufen lassen und in `map_view.py` sichtbar machen.
4. **Etappe 6c (Unbekannte Hindernisse umfahren):**  
   Sobald Spur B unbekannte Gegenstände (unbeklebte Dosen, Klötze) im Shadow-Mode sauber lokalisiert, Übergabe des nächsten Hindernisses an `AvoidNet` (mit Rückfall auf Spur A).
