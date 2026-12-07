# Architektur-Notiz 18 — Kompass-minus-Veto („Nicht!“-Steuerung & Distanz-Phasenkopplung)

**Projektübergreifende Architektur- und Trainings-Leitlinie für `NetResearch` × `ProveNet` × `HexaPush` (Stand: 2026-12-06): Übergang von starrer Mittellinien-Regelung zu einer biologisch und regelungstechnisch motivierten Zweipfad-Steuerung aus grobem Ziel-Kompass (*Go*) und dominantem lokalem Freiraum-Inhibitor (*No-Go / Veto*).**

---

## 1. Leitmotiv & Physikalische Beobachtung

Zwei Alltagsbeobachtungen beschreiben ein Steuerungsprinzip, das klassische 1-Hot-Imitation und reine Endpunkt-Belohnungen systematisch verfehlen:

1. **Fernphase — „Durch den Wald zur Blume“:**
   Weiter weg vom Ziel folgt man keiner mathematischen Ideallinie zur Blume. Die Blume liefert lediglich eine breite **Kompass-Richtung** (*„ungefähr nach vorn-links“*), während lokale Hindernisse (Bäume) über **„Nicht hier lang!“-Signale** die tatsächliche Spurwahl dominieren und den Weg auf einen freien Korridor *drücken*.
2. **Nahphase — „Hand ins Wandloch zur Schraube“:**
   Greift eine Hand in eine Öffnung, zielt sie zuerst darauf, **nicht mit den Knöcheln am Rand anzuschlagen**. Erst auf den letzten Zentimetern übernimmt die feine Ausrichtung auf die Schraube im Inneren.
   - **Direkte Entsprechung am RaspClaws (`SPEC v0.1.4`):** Das Schieber-Maul vorn ist nur **`10 cm`** breit, der Roboter mit ausgefahrenen Vorderbeinen aber **`22 cm`**. Die links und rechts je `~6 cm` überstehenden Vorderbeine *sind* die „Knöchel“ — schlägt eine Dose dort an statt mittig in den Schieber einzulaufen, kickt das Bein sie weg oder klemmt sie ein (exakt beobachtet in Live-Lauf 31: 40 Schritte am linken Bein festgeklemmt).

---

## 2. Diagnose des Ist-Standes (`HexaPush` / `NetResearch` / `ProveNet`)

Aktuell wird dieses Prinzip **weder explizit vorgegeben noch implizit gelernt**:

| Ebene | Befund im aktuellen Stand (`2026-12-06`) | Konsequenz im Verhalten |
| :--- | :--- | :--- |
| **Regel & DAgger-Lehrer** (`hexapush_fsm_v2..v8`, `pol_v8_d0`) | Bei sichtbarer Zieldose existiert in der Fernphase kein tolerantes `FORWARD` im Kompass-Kegel: `sect <= 3 -> ARC_RIGHT`, `sect >= 4 -> ARC_LEFT`. | Selbst in `> 0,60 m` Entfernung pendelt der Roboter um die mathematische Mittellinie `y = 0`, statt ruhig geradeaus zu laufen, solange kein Hindernis stört. |
| **Port-Schnittstelle** (`code_v0` in `hexa_code.py`, `h0` in `hexa_home.py`) | 1. `bit 6` (`obs`) wird **nur berechnet, wenn gleichzeitig die Zieldose sichtbar ist** (`if vis[target_can] > 0.5`).<br>2. `obs` hat **kein Links/Rechts-Vorzeichen** (`\|y\| < 0.10 m`).<br>3. Im Homing-Code `h0` fehlen Fremddosen komplett; in Capture liegen **Bits `7..9`** ungenutzt brach.<br>4. Bei `dist == 0/1` fehlt die Trennung *Schieber-Trichter* vs. *Vorderbein („Knöchel“)*. | 1. Im Gedächtnislauf oder bei kurzer Verdeckung ist der Roboter für Fremddosen komplett blind (`obs = 0`).<br>2. Bei `obs = 1` weicht die Steuerung *immer* mit `ARC_LEFT` aus — selbst wenn das Hindernis links steht.<br>3. Nah-Fehlgriffe werden erst nachträglich über den reaktiven `close_stuck`-Zähler (`v8`) repariert. |
| **Training** (`hexa_policy.py`) | 1. **1-Hot-DAgger (Cross-Entropy):** Erzwingt genau *eine* Lehrer-Aktion und drückt alle 12 Alternativen gleich stark herunter.<br>2. **Sparse-REINFORCE:** Nur Episoden-Endsignal (`a34a5d8`: kein Gewinn über DAgger). | Das Netz lernt keinen Unterschied zwischen *„harmlose Nachbarspur im Kompass-Kegel“* und *„verbotene Kollisionsspur“*. |

---

## 3. Ziel-Architektur: Subtraktive Go / No-Go-Zerlegung

```mermaid
flowchart LR
    OBS["Kamerabild + Kopfwinkel"] --> ENC["Wahrnehmung / Port (code_v1)"]
    ENC -->|"Ziel-Richtung & Distanz d"| GO["Kompass-Pfad L_Kompass(a, Ziel)"]
    ENC -->|"Lokale Geometrie (zielunabhängig)"| NOGO["Veto-Pfad V_Nicht(a) >= 0"]
    ENC -->|"safety_v2"| SHIELD["Harter ProveNet-Schild M_Schild(a)"]
    GO -->|"+ alpha(d) * L_Kompass"| SUM["Aktions-Score L(a)"]
    NOGO -->|"- beta(d) * V_Nicht"| SUM
    SHIELD -->|"- inf * M_Schild"| SUM
    SUM --> ACT["Gewählte Aktion a*"]
```

Für jede diskrete Aktion $a \in \{0..12\}$ wird die Entscheidung explizit in **Anziehung minus Hemmung** zerlegt:

$$L(a) \;=\; \alpha(d)\cdot L_{\text{Kompass}}(a,\,\text{Ziel}) \;-\; \beta(d)\cdot V_{\text{Nicht}}(a) \;-\; \infty \cdot M_{\text{Schild}}(a)$$

### Phasen-Kopplung über die Zieldistanz $d$

| Phase | Distanz-Bereich | Kompass-Gewicht $\alpha(d) \cdot L_{\text{Kompass}}$ | Veto-Gewicht $\beta(d) \cdot V_{\text{Nicht}}$ | Resultierendes Verhalten |
| :--- | :--- | :--- | :--- | :--- |
| **1. Fernphase („Wald“)** | `dist >= 2` (`> 0,30 m`) | **Breit & flach:** `FORWARD`, `ARC_LEFT`, `ARC_RIGHT` im groben Ziel-Halbraum (`±35°..45°`) nahezu gleichwertig. | **Dominant:** Fremddosen & schräge Banden hemmen jede Spur, die in ihren Korridor führt. | Ziel wirkt nur als Kompass; Hindernisse *drücken* den Laufweg früh und glatt auf eine freie Linie. |
| **2. Übergang („Lochrand“)** | `dist == 1` (`0,15..0,30 m`) | **Mittel:** Verengung auf die vorderen Sektoren `3/4`. | **Stark + Knöchel-Schutz:** Fremddosen weiter gehemmt; zusätzlich hemmt eine seitlich versetzte Zieldose vor den Vorderbeinen reines `FORWARD`. | Roboter fädelt sich vor die Öffnung ein, ohne die Dose mit dem Vorderbein wegzustoßen. |
| **3. Endphase („Schraube“)** | `dist == 0` (`< 0,15 m`, im Trichter) | **Scharf:** Präziser Einzug in das Schieber-Maul (`FORWARD` / Fang-Nachschub). | Zieldose im Maul ist erlaubt (`can_in_pusher`), Fremddosen & seitliche Bande bleiben gehemmt. | Sauberer Abschlussgriff ohne Übersteuern. |

> [!IMPORTANT]
> **Aufgaben-Invarianz des „Nicht!“-Pfades:**  
> $V_{\text{Nicht}}(a)$ hängt **nicht** vom Auftrag (`target_can` oder `target_goal` oder `homing`) ab, sondern nur von *„Was darf ich bei den nächsten Schritten nicht mit Beinen/Rumpf rammen?“* (alle Nicht-Ziel-Objekte, Banden, Bein-Kanten). Dasselbe gelernte oder bewiesene Veto-Modul trägt damit **Capture, Push-to-Goal und Homing gleichzeitig**.

---

## 4. Erkenntnisse aus dem Peer-Review (`NetResearch` & `ProveNet/HexaPush`, Live-Läufe 31–42)

Die Rückmeldungen beider Sessions ergänzen die Theorie um vier harte Hardware-Befunde aus den Läufen 31–42:

1. **Klassen-unabhängiges Veto („irgendein Hindernis“, inkl. freigegebener Zieldose im Homing):**
   - Aktuell gibt der Encoder nur die 4 Spieldosen + 2 Tore aus (keine Fremddosen/Möbel). Gleichzeitig ist im **Homing** (Live-Lauf 37 & 40) die **gerade selbst abgelegte Zieldose** das häufigste Hindernis (Lauf 40 schob sie mit dem rechten Bein mit), und bei kurzen Farb-Fehlklassifikationen (Lauf 35/36/40) würde ein klassengefiltertes Hindernis-Bit versagen.
   - **Konsequenz:** $V_{\text{Nicht}}(a)$ muss **klassen- und aufgabenunabhängig** vor *jedem* Kontakt außerhalb des aktiven Fangtrichters warnen.
2. **Geometrie des „Knöchel“-Totwinkels (Live-Läufe 31, 32, 40, 42):**
   - Berührt eine Dose bereits das Vorderbein, liegt sie im **toten Winkel** unter/neben der Kamera (Recall dort nur `0,50–0,65`; in Lauf 40 nur noch als schmaler Streifen unten rechts sichtbar). Außerdem zeigen die Live-Serien (`gleiche Seite nah`: Erfolg bis `7` Schritte, Fehlschlag `5–27`), dass ein reiner Schrittzähler Trichter und Bein nicht trennen kann.
   - **Konsequenz:** Das Knöchel-Veto muss **1–2 Schritte vor dem Beinkontakt** (`dist = 1`, `15–30 cm`) aus der Rand-/Teilsichtbarkeit im Bild feuern (wo `sector8` mit `45°`-Breite aktuell „leicht links im Trichter“ und „linker Bildrand vor dem Bein“ in Sektor 4 zusammenwirft) und im Automaten kurz nachgehalten werden (analog zur `wall_latch`-Hysterese). Alle Veto-Korridore werden bei geschwenktem Kopf im **Körperrahmen** geführt.
3. **Kontrafaktisches Direkt-Labeling via `mj_copyData` (kein Hand-Tuning nötig):**
   - In MuJoCo lässt sich $V_{\text{Nicht}}[13]$ exakt und billig ohne handgesetzte Geometrie-Schwellen labeln: Vom aktuellen Zustand aus verzweigt `mj_copyData` für alle `13` Aktionen über $k = 2..4$ Schritte und setzt Label `1`, sobald Bein-, Fremddosen- oder Bandenkontakt auftritt.
   - Damit kann $V_{\text{Nicht}}[13]$ in **Stufe 1 direkt auf dem kontinuierlichen Encoder-Latent** getestet werden, **bevor** der 16-Bit-Port überhaupt geändert wird.
4. **Strikte Port-Versionierung (`code_v1` neben `code_v0` / `h0`):**
   - Alle 12 freien Bits von `code_v0` sind im gemeinsamen Encoder-Wort belegt (`Bits 7..9` = Tor für Push, `Bits 10..11` = `pan_b`), auch wenn die reine Capture-FSM `Bits 7..9` aktuell ignoriert. Bestehende bewiesene Automaten (`fsm_v8`, `home_h*`) hängen bitgenau an `code_v0` bzw. `h0`.
   - Neue Veto-Bits werden daher ausschließlich als **explizit versionierter Port `code_v1` / `h1`** (phasenspezifisch wie `h0`: in Capture sind die 3 Tor-Bits für gerichtete Veto-/Knöchel-Bits frei; in `h1` rücken `obs_left`/`obs_right` gegen das Mitziehen der abgelegten Dose ein) eingeführt, erst nachdem der Encoder-Recall auf diesen Bits gemessen ist.

---

## 5. Konkrete Umsetzung auf den drei Ebenen

### A. Kontinuierliches Veto- & Kompass-Training (`L1` in `NetResearch`)
1. **Neuer Hindernis-Benchmark (`sim_obstacle`) als Messvoraussetzung:**
   - Der bisherige 80-Szenen-Standardbenchmark enthält keine Fremddosen (Rot live bereits `6/6`, Sim `75 %`). Um den Gewinn von $V_{\text{Nicht}}$ sauber mit Vorhersage im `LOGBUCH` zu messen, braucht es zuerst ein Hindernis-Testset: Fremddosen im Laufweg, Start mit Dose nahe Bein/Bande sowie Homing an der gerade abgelegten Dose vorbei.
2. **Dichtes Training von $V_{\text{Nicht}}[13]$ auf dem Encoder-Latent:**
   - Unabhängige Binary Cross-Entropy pro Aktion aus `mj_copyData`-Verzweigungen ($k = 2..4$ Schritte: Bein-/Fremddosen-/Bandenkontakt = `1`).
3. **Weicher Kompass-Loss in der Fernphase (`dist >= 2`):**
   - Mengen-/Margin-Ziel über alle zielgerichteten Kompass-Aktionen (`FORWARD`, `ARC_LEFT`, `ARC_RIGHT`), sodass $-\beta(d)\cdot V_{\text{Nicht}}(a)$ frei auf die hindernisfreie Spur drücken kann.

### B. Versionierter Port-Vertrag (`code_v1` / `h1`)
- Erst **nach** positivem L1-Nachweis und Messung der Encoder-Trennschärfe am Bildrand:
  - `obs_left` / `obs_right` **immer aktiv** (unabhängig von `c_vis`, sowohl in `capture_v1` als auch in `home_v1`).
  - `knuckle_offset` (oder feinere Rand-Sektoren vor den Vorderbeinen bei `dist = 1`) inkl. kurzer Totwinkel-Hysterese.

### C. Kompilation & Formale Beweise (`L2` in `ProveNet` / `HexaPush`)
1. **Verbotsmaske + Präferenzliste in `Ring1D(4)`:**
   - Darstellung als **13-Bit-Verbotsmaske `forbid_mask(state, port)`** (Vorbild: `apply_safety_shield_v1`) plus Kompass-Präferenzwähler — vermeidet die `37k`-Tick-Blattexplosion rein positiver Entscheidungsbäume.
2. **Formale Clearance-Theoreme (*Diskrete Control Barrier Functions*) über alle `4.194.304` Paare:**
   - `left_clearance_guard`: `obs_left = 1` $\land$ `obs_right = 0` $\implies a \neq \text{ARC\_LEFT}$
   - `right_clearance_guard`: `obs_right = 1` $\land$ `obs_left = 0` $\implies a \neq \text{ARC\_RIGHT}$
   - `knuckle_rim_guard`: `c_vis = 1` $\land$ `knuckle_offset = 1` $\implies a \neq \text{FORWARD}$

---

## 6. Empfohlene Reihenfolge (ohne Störung laufender Jobs)

1. **Laufende Arbeiten abschließen:** `v9col` (reale Dosenfarben Grün/Cyan/Gelb in `NetResearch`) sowie `home_h3bc3k` (`15/15 PROVED`) + `v8live`-Auswertung (`HexaPush`).
2. **Stufe 1 — Hindernis-Benchmark (`sim_obstacle`) definieren:** Fremddosen im Korridor, Nah-Bein-Starts und Homing mit abgelegter Dose vor dem Roboter.
3. **Stufe 2 — `L1`-Studie mit `LOGBUCH`-Forecast (`NetResearch`):** Kontrafaktisch (`mj_copyData`) trainierter, aufgabenunabhängiger $V_{\text{Nicht}}[13]$-Kopf + breiter Fern-Kompass auf dem Encoder-Latent (noch ganz ohne Port-Umbau!).
4. **Stufe 3 — Gemeinsamer `code_v1`/`h1`-Entwurf & `L2`-Verbotsmasken-Beweis (`ProveNet` × `NetResearch`):** Übernahme der empirisch wirksamen Veto-Bits in einen versionierten Port und Destillation in zertifizierte `Ring1D(4)`-Clearance-Automaten.
