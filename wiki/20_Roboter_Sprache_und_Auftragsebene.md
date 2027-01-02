# Architektur-Notiz 20 — Roboter-Sprache & Auftragsebene

**Stand: 2026-12-26. Status: Stufe 1 bis 3 umgesetzt** (`HexaPush/robot/language/`, `robot/planner/command_stack.py`; am Roboter erprobt `vd1`–`vd13`), **Architektur-Leitplanken & Fahrplan festgezogen (Abschnitt 10), Stufe 4 als nächster großer Trainings-Meilenstein nach `res_v1`.** Beschreibt, wie die Planner-Schicht von HexaPush von der Einzelaufgabe „schiebe Dosen zu den Toren“ zu allgemeinen Befehlen nach dem [Sprachkonzept](roboter_sprache_konzept.md) kommt.

> **Architekten- & Review-Rolle [E, 2026-12-26]:** Thomas hat die Rolle der **Architektin und Reviewerin** ab 2026-12-26 wieder bei **antigravity** in den Vordergrund gestellt (Dank an HighLevel für die sehr saubere Zwischenführung in Stufen 1–3 und `vd1`–`vd13`). Sie überwacht die Einhaltung der Leitplanken aus Abschnitt 10 und gibt das Review vor neuen Verträgen, Schaltern und Stufenübergängen. Live-Läufe brauchen weiterhin jedes Mal Thomas' eigenes Go.

Kennzeichen wie im Sprachkonzept: **[E]** von Thomas entschieden, **[V]** Vorschlag, **[O]** offen.

---

## 1. Ausgangslage (HexaPush `0282592`)

| Befund | Wo |
|---|---|
| **Aufträge stecken im Code.** Jeder Experte ist ein ganzes Programm aus Suchen, Ausrichten, Fangen, Schieben und Loslassen, teils mit Heimfahrt. Eine neue Aufgabe heißt neue Klasse. | `robot/planner/e3b_experts.py` |
| **Der RL-Skill ist in der Form allgemein, im Training speziell.** `obs_v1` (36 Werte) enthält Zieldose und Zielpunkt relativ zum Roboter. Trainiert wird nur auf die zwei Tore. | `rl_push.py`, `sim/rl_push_env.py` |
| **Die Ankunftserkennung ist torspezifisch** und löst fest Loslassen und Heimfahrt aus. | `RLPushStack.decide` |
| **Es gibt keine Rückmeldung mit Grund**, nur Phasen und `done`. | `e3b_experts.py` |
| **„Geliefert“ ist uneinheitlich definiert:** höchstens 35 cm im RL-Environment und in `STAND.md`, höchstens 25 cm in `sim_obstacle.py` (Dosenmitte bis Tormitte). | siehe 4 |

E3a (Karte) und E0 (bewiesener Schild) sind bereits unabhängig von der Aufgabe und bleiben unverändert.

---

## 2. Zielbild

```mermaid
flowchart TD
    A["Mensch / LLM / Planer: Text + Herkunft"] --> P["Parser: prueft die Form"]
    P --> R["Aufloeser: Woerter zu Objekten und Orten, einmal beim Empfang"]
    K["E3a: Karte (unveraendert)"] --> R
    R -->|"order_v1"| X["Ausfuehrer: ein Befehl, ein Skill"]
    X --> S["Skills: RL-Push, Laufen, Ausrichten, Schauen, Ablegen"]
    S --> E["E0: Schild (unveraendert)"]
    K --> C["Pruefer: Pruefaussage geometrisch wahr?"]
    X --> C
    C -->|"RUNNING / DONE / FAILED + Grund"| A
```

### Vertrag `order_v1` [V]

Er trennt „was“ von „wie“. Oberhalb gibt es nur Wörter, unterhalb nur Geometrie.

| Feld | Bedeutung |
|---|---|
| `action` | eine der sieben Aktionen |
| `subject` | was ankommen soll: `can`, `robot` oder `gripper` |
| `can` | Dosen-Index 0..3 oder leer |
| `target_xy`, `target_yaw` | Zielpunkt in Tischkoordinaten, bei Bedarf Richtung |
| `tol_m` | wie weit das Ziel verfehlt werden darf |
| `avoid` | Dosen, zu denen zusätzlicher Abstand gilt |
| `hint_xy` | nur bei `GRAB`: Ziel des nächsten Befehls, darf leer sein |
| `origin` | `human`, `llm` oder `planner` (siehe 5); Pflicht, wird nie geraten |
| `small` | Kleinbefehl, der Lauf zählt als „unterstützt“ |

### Zuordnung der Aktionen

| Aktion | Vorhanden | Lücke |
|---|---|---|
| `GRAB` | RL-Skill bis „Dose im Schieber“, `_capture` | eigenes Ende, Fehlergründe |
| `TRANSPORT` | RL-Skill, `PushToPoint` | beliebige Zielpunkte trainieren |
| `RELEASE` | drei Schritte rückwärts | Platz hinter dem Roboter prüfen |
| `GO` | A*-Route, E2, E1, Heimfahrt | aus `_home` herauslösen |
| `FACE` | E2 mit Zielwinkel | als eigene Aktion |
| `LOOK` | Blick zu den Toren | beliebige Ziele |
| `STOP` | `hold_stop` | jederzeit abbrechen |

Die Heimfahrt ist kein Sonderfall mehr, sondern `GO` zur Mitte des Felds und danach `FACE`.

---

## 3. Entscheidungen zur Sprache

1. **Text zuerst [E].** Meldungen kommen bei Annahme und am Ende jeder Aktion [V].
2. **Greifen und Transportieren bleiben getrennt, `GRAB` darf das nächste Ziel kennen [E].** Mit Hinweis kann der Roboter die Dose gleich passend anfahren. Ohne Hinweis greift er aus beliebiger Richtung; beim Drehen auf der Stelle wird die Dose normalerweise mitgenommen. Trainiert wird beides.
3. **Laufen mit Dose heißt `TRANSPORT` [E].** Kommt mit Dose im Greifer ein `GO`, meldet der Roboter `FAILED precondition`. `FACE` ist mit Dose erlaubt [V].
4. **Weg A bleibt das Ziel [E]:** Ein Netz bekommt die 40 × n Werte. Es gibt `order_v1` aus, keine Motorbefehle. So erzwingt ein neues Wort kein neues Lauftraining.
5. **`you` und `gripper` als Bezugspunkte [E]**, Einzelheiten [V]:
   - `you` = Körpermittelpunkt. Der Roboter antwortet mit `me`. Intern ist es dasselbe Wort mit demselben Vektor.
   - `gripper` = Mitte des Schiebers, etwa 13,5 cm vor dem Körpermittelpunkt, mit denselben Achsen. `pusher` ist ein Synonym.
   - `GO` darf `gripper` als Objekt haben: `<GO <gripper _ _ _ _ _> <in_front_of 5cm _ <can blue _ _ _ _> _> _>`
   - Richtungen gehen vom Bezugspunkt aus, Abstände zu Dingen von Rand zu Rand. Die Schieberspitzen liegen 17,5 cm vor der Körpermitte, ein Abstand ab der Mitte wäre an Bande und Tor oft unmöglich.

---

## 4. Das Tor und „vor nah“

Die Tore sind A5-Holzplatten mit Muster und haben kein Inneres. Deshalb gilt nur `in_front_of near`; `in` + `goal` lehnt der Auflöser mit einem Hinweis ab **[E]**.

| | Abstand Dosenrand zu Tor | Dosenmitte zu Bande |
|---|---|---|
| **Zielpunkt [E]** | **5 cm** | 8,75 cm |
| **Erfüllt bis [E]** | **10 cm** | 13,75 cm |
| Zum Vergleich: heutige Torzone `in_goal` | 7 cm | 10,75 cm |

Seitlich muss die Dosenmitte vor der Torplatte liegen (`|y|` < 10,5 cm) **[V]**, wie heute bei `in_goal`.

**Folgen:**
- Die neue Schwelle ist viel strenger als „geliefert“ und etwas lockerer als `in_goal`. Alte Lieferquoten sind **nicht vergleichbar**. Im Referenz-Benchmark mit Schlupf standen 35,0 % geliefert nur 11,7 % im Tor gegenüber.
- Vor dem Umbau werden die gespeicherten Netze mit der neuen Schwelle neu ausgewertet. Diese Definition gilt dann überall gleich.
- Der Kartenfehler (live 4–10 cm im Median) ist so groß wie die Toleranz. Der Prüfer kann sich also irren. Falsche `DONE` werden in der Simulation an der Wahrheit und live mit der Deckenkamera gemessen. Diese Messung steuert den Roboter nicht.

---

## 5. Kleinbefehle, ohne dass sie zur Krücke werden

**Ziel [E]:** Kleinbefehle sind nicht grundsätzlich verboten. Sie dürfen nur kein Verhalten nachbauen, das der Roboter als eine Aktion lernen soll. Das gilt für Menschen wie für KI: Eine komplexe Abfolge zu trainieren ist mühsam, und nach vielen Fehlversuchen ist die Versuchung groß, die Motoren direkt zu steuern und alles selbst zu machen.

**Kleinbefehle** sind `FACE`, `LOOK` und jeder Weg relativ zum Roboter (`in_front_of 30cm you`). „Laufe 30 cm Richtung blaue Dose“ sind zwei Befehle:

```
<FACE _ <at _ _ <can blue _ _ _ _> _> _>
<GO _ <in_front_of 30cm _ <you _ _ _ _ _> _> _>
```

### Regeln

1. **Kleinbefehle ersetzen kein Greifen und kein Transportieren [E].** Folgt in der Befehlsfolge noch ein `GRAB` oder `TRANSPORT` oder ist eine Dose im Greifer, darf nur der Mensch Kleinbefehle geben; von LLM oder Planer werden sie abgelehnt. Danach sind sie für alle frei, zum Beispiel `FACE` nach der Heimfahrt. Jeder Befehl trägt seine Herkunft, außerhalb der 40 Plätze. Ein Agent, der Befehle schickt, zählt als `llm`, nie als `human`.
2. **Keine versteckte Zerlegung [V].** Ein großer Befehl löst intern keine Kleinbefehle aus. Skript-Hilfen im Skill, zum Beispiel die heutigen Kopf-Blicke in `RLPushStack`, stehen in einer Liste, werden pro Lauf gezählt und sollen weniger werden.
3. **Ehrliche Wertung [V].** Die Befehlsfolge steht vor dem Lauf fest. Ein Lauf mit Kleinbefehl vor dem letzten `GRAB` oder `TRANSPORT` zählt als „unterstützt“, nie als Erfolg. Zur Abnahme zählen nur selbständige Läufe, und die Zahl der unterstützten wird immer mit genannt.
4. **Getrenntes Training [V].** Kleinbefehle löst zuerst Geometrie (E2) ohne Netz. Später lassen sie sich aus vorhandenen Fahrten lernen, weil jede Fahrt zeigt, welche Bewegung wohin geführt hat. Ihre Quote wird nie mit der Quote der großen Befehle verrechnet.
5. **Eingriffe werden Trainingsstoff [V].** Greift ein Mensch ein, wird die Lage davor als Startszene für den großen Befehl gespeichert.

Regel 1 und 3 sind im Ausführer umgesetzt und getestet (`command_stack.py`, `assisted`). Wer sie ändern will, fragt Thomas.

**Bei einem Fehlschlag** ist die Reihenfolge: Fehler melden, Ursache im großen Skill suchen, Szene ins Training aufnehmen. Eine Kette von Kleinbefehlen oder eine neue Sonderregel ist keine Lösung.

---

## 6. Stufenplan

| Stufe | Inhalt | Fertig, wenn | Vorschlag |
|---|---|---|---|
| **0. Abschluss** | Laufende Entwicklung beenden, bestes Netz einfrieren, mit der Schwelle aus 4 neu messen | Vergleichsbasis liegt vor | NetResearch, Architektin |
| **1. Sprache** ✅ | Parser als eigenes Modul in HexaPush, ohne Abhängigkeiten | alle Beispiele laufen als Tests, ungültige werden abgelehnt | HighLevel |
| **2. Auflöser und Prüfer** ✅ | Reine Geometrie auf der Karte, offline | Tests zu Perspektive, Auswahl, Toleranz und Herkunft bestehen | HighLevel |
| **3. Ausführer** ✅ (Simulation) | Befehle an die **vorhandenen** Skills anbinden, Meldungen erzeugen | „Rote Dose zum Tor A“ läuft in der Simulation als Befehlsfolge, nicht schlechter als die Basis; `lost` wird gemeldet | HighLevel, Architektin |
| **4. Allgemeiner Skill** | `obs_v2`: zufällige Zielpunkte, Toleranz, Meide-Markierung, Greifen mit und ohne Hinweis | Abnahme auf Zielpunkten, die im Training nicht vorkamen; Tore nicht schlechter als die Basis | Architektin (Vertrag), NetResearch (Training) |
| **5. Live** | Befehlsfolgen auf dem Roboter, danach alte Experten entfernen | selbständige Läufe bestehen, falsche `DONE` sind gemessen | ProveNet, Freigabe durch Thomas |
| **6. Weg A** | Netz lernt vom Auflöser: 40 × n Werte und Objekte → `order_v1` | annähernd die Trefferquote des Auflösers | NetResearch |

**Hinweise**
- **Stufe 3 braucht kein neues Training.** Der vorhandene Skill bekommt den Torpunkt wie bisher. Damit zeigt sich früh, ob die Schichten zusammenpassen.
- **`obs_v2` erweitert `obs_v1`:** Neue Eingänge werden angehängt und starten mit Gewicht 0. So kann das beste Netz weiterlernen.
- **Prüffall Perspektive:** Mit Tor A bei `-X` und Tor B bei `+X` ist „die lange Bande links von Tor A“ dieselbe wie „die lange Bande rechts von Tor B“, nämlich die bei `-Y`.

---

## 7. Risiken

- **Genauigkeit:** Fremddosen in Sicht liegen auf der Karte im Median etwa 13 cm daneben (NetResearch-Messung vom 2026-12-22). Filter wie `near` sind damit unsicher. Liegen zwei Kandidaten zu dicht beieinander, meldet der Auflöser besser `ambiguous`, als zu raten.
- **Fremddosen:** Das Konzept setzt voraus, dass der Roboter selbst ausweicht. Der RL-Skill hat im ersten Live-Test fremde Dosen um 20 und 35 cm verschoben. Das muss Stufe 4 mitlösen.
- **Neue Farben:** Die Karte hat genau vier feste Farbplätze. „orange“ braucht auch neue Wahrnehmung, nicht nur ein neues Wort.
- **Ecken:** Die heutigen Eckziele liegen bei (±0,46, ±0,22) m, also weit vor der echten Ecke. `in` + `corner` verlangt jetzt wirklich die Ecke; das ist noch nie so trainiert oder gemessen worden.

## 8. Weitere Entscheidungen (2026-12-22)

1. **In der Ecke [E]:** die Ecke zwischen zwei Banden. Der Roboter kann die Dose hineinschieben und durch Drehen wieder herausholen. Zielpunkt an beiden Banden, erfüllt bis 5 cm Abstand zu jeder **[V]**.
2. **Distanzwörter [E]:** `near`, `contact` (berührt) und Maße. `mittel` und `fern` entfallen. Ohne Angabe gilt bei Dosen `near`.
3. **Mehrere Treffer [E]:** nachfragen, mit einer Meldung je Kandidat ([Sprachkonzept 6.4](roboter_sprache_konzept.md)).
4. **Wörter [E]:** englisch, im Code und in der Text-Schnittstelle.

## 9. Stand der Umsetzung

| Datei in `HexaPush/robot/language/` | Inhalt |
|---|---|
| `grammar.py` | Text ↔ Plätze, Formprüfung, Wortschatz |
| `vectors.py` | Plätze ↔ 40 × n Matrix (für Stufe 6) |
| `geometry.py` | Orte auf dem Tisch und eine einzige Definition jeder Beziehung für Filter, Zielprüfung und Rückmeldung |
| `world.py` | was der Auflöser liest; `world_from_e3a` ist die einzige Brücke zu E3a |
| `resolver.py` | Befehl → `order_v1`, Prüfer, Herkunftsregel |
| `describe.py` | Aussagen, Antworten auf Fragen, Meldungen |

| `../planner/command_stack.py` | Ausführer: Befehlsfolge → Skills → Prüfer → Meldungen, austauschbar mit `RLPushStack` |

Tests: `tests/test_language.py`, `tests/test_command_stack.py`. In `bench/sim_obstacle.py` startet der Zusatz `_cmd` im Namen des Players (`stack_h1_headlook_rl_cmd`) die alte Aufgabe als Befehlsfolge.

### Ergebnis Stufe 3 (2026-12-23)

Gepaarter Vergleich in der Pixel-Simulation: `push_cross`, 60 gleiche Szenen (Seeds 7 und 11, je 15 mit und ohne Schlupf), 240 Schritte, `ppo_e6_s0`, `v18c@1`, `H8all-s1`, `cip v17sfyc`.

| | alter Ablauf | Befehlsfolge | p (gepaart) |
|---|---|---|---|
| Dose am Ende vor dem Tor (≤ 10 cm, neue Schwelle) | 14/60 | 16/60 | 0,75 |
| geliefert nach alter Schwelle (≤ 25 cm) | 35/60 | 36/60 | 1,0 |
| losgelassen | 39/60 | 37/60 | 0,63 |
| davon zu Unrecht (`DONE` falsch) | 28 von 39 | 25 von 37 | 0,58 |
| Fremddose verschoben (Mittel) | 19,8 cm | 19,5 cm | – |

- **Die Schichten passen zusammen.** Kein Unterschied ist belegt; 60 Szenen schließen kleinere Unterschiede nicht aus.
- **Torplatte [E]:** Position und Abstand zur Torplatte darf und soll ein Netz lernen, sie gehört fest zur Szene. Nur der Hintergrund darf nicht auswendig gelernt werden.
- **Der Engpass war der Kartenfehler** (gelöst im nächsten Abschnitt). Rund zwei von drei `DONE` am Tor waren falsch, bei der Befehlsfolge in 20 von 25 Fällen wegen des Abstands, in 5 wegen des seitlichen Versatzes. Die alte Schwelle von 25 cm hat das verdeckt.
- **Kein Loslassen am Tor (live, yab1/yab2):** Drückt der Roboter gegen das Tor, wandert seine Karte bis zu 38 cm hinter die Platte. Der Prüfer begrenzt die getragene Dose jetzt auf den Tisch. Nachgerechnet an den 8 Läufen vom 2026-12-23 schlägt er in allen 8 an, ohne Begrenzung in 6. In 6 der 8 Fälle stimmt es laut Deckenkamera, in 2 fehlen 2 bis 3 cm. Live erprobt ist das nicht.
- **`lost` braucht einen Beleg:** Die Dose muss abseits des Schiebers gesehen werden. Ein stummer Schieber-Kopf reicht nicht, live meldet er oft nur 6 bis 55 % der Zeit.
- **Heimfahrt:** Die Folge endet mit `GO` zur Mitte und `FACE` zum anderen Tor **[E]**. Damit gelingt die ganze Aufgabe samt Heimkehr (geliefert nach alter Schwelle, höchstens 15 cm neben der Mitte, Richtung stimmt) in 9 von 60 Szenen, mit dem alten Ablauf in 10.
- **Noch ohne Wirkung:** `avoid`. Transport zu anderen Zielen als den Toren läuft über Skripte und ist nur auf einem einfachen Rechentisch getestet, nicht in der Pixel-Simulation.

### Ankunft am Tor: Abstandskopf und Stillstand (2026-12-23)

`robot/planner/arrival.py` entscheidet, ob die Dose am Tor ist. Sie muss im Schieber gemeldet sein, und eine der beiden Bedingungen muss gelten:

1. Der Encoder misst das Tor höchstens 27 cm entfernt (Median der letzten 3 Bilder). Das ist reine Geometrie: 13,5 cm bis zum Greifer, 3,75 cm Dosenradius, 10 cm erlaubter Abstand.
2. Die Karte sagt „angekommen“ und das Tor wurde in den letzten 6 Bildern höchstens 30 cm entfernt gemessen.

**Schlusstest**, dieselben 60 Szenen wie oben. Die Regel wurde an 80 anderen Läufen ausgewählt.

| | alter Ablauf | Befehle, nur Karte | Befehle, mit Abstandskopf | p (alt gegen neu) |
|---|---|---|---|---|
| Dose am Ende vor dem Tor (≤ 10 cm) | 14 | 16 | **28** | 0,004 |
| richtig losgelassen | 11 | 12 | **24** | 0,007 |
| falsch losgelassen | 28 | 25 | **7** | < 0,001 |
| Fremddose verschoben (Mittel) | 19,8 cm | 19,5 cm | 20,4 cm | – |

- **Stillstand:** Das Rohbild verrät ihn nicht, weil die Beine weiterlaufen und die Kamera schaukelt. (Berichtigt am 2026-12-26: Der mittlere Bildstreifen über drei Schritte verrät ihn doch recht gut, siehe vd13.) Der gemessene Torabstand schon: Vier Schritte vorwärts ohne Annäherung heißt Stillstand. Als zusätzlicher Beleg für die Ankunft brachte er nichts. Er hält aber die Karte an; nachgespielt sinkt ihr Fehler (p90) in 4 Live-Läufen von 46 auf 22 cm, in 25 Läufen der Simulation von 27 auf 18 cm.
- **Live nur nachgerechnet:** In den 17 RL-Läufen vom 2026-12-22 und 2026-12-23 hätte die neue Regel zehnmal zugestimmt: fünfmal richtig, dreimal fehlten höchstens 2,5 cm, einmal 8 cm, einmal ist die Dose am Tor in der Deckenkamera nicht zu sehen. Beide Läufe ohne Loslassen am Tor (yab1 L1, yab2 L2) wären erkannt worden.
- **Tor A wird live rund 5 cm zu weit gelesen**, Tor B knapp 3 cm. An Tor A stimmt der Prüfer deshalb später zu. **[O]** Eichung durch NetResearch.
- **Rest:** 26 der 60 Läufe enden noch im `TRANSPORT`, davon 18 mit der Dose weiter als 15 cm vom Tor. Das ist vor allem Aufgabe von Stufe 4. In 3 weiteren Läufen stand die Dose am Ziel, aber `RELEASE` wurde abgelehnt, weil auf der Karte eine Fremddose im Weg war. In Wahrheit war Platz, die Karte lag 6 bis 18 cm daneben. Jetzt lehnt `RELEASE` nur noch ab, wenn der Platz auch nach Abzug der Kartenunsicherheit fehlt (die Bande zählt weiter streng). Alle 3 Läufe lassen damit richtig los, zusammen also 27 statt 24. In einem davon wurde danach eine Fremddose weit verschoben (45 cm).

### Anschluss an den Roboter: `live_fsm.py --commands` (2026-12-23)

- **Schalter:** `--commands` zusätzlich zu `--full-stack --rl-weights …`. Der Auftrag aus `--task` läuft dann als `GRAB`, `TRANSPORT`, `RELEASE`, `GO` Mitte, `FACE` anderes Tor.
- **Ohne Schalter bleibt alles gleich:** Altes und neues Programm liefen in 2 Szenen gegen denselben simulierten Roboter mit echtem `policy_server`. Alle 62 Felder der Episode sind bitgleich, nur die Zeitstempel nicht.
- **Mit Schalter** kommen nur Felder dazu: `cmd_texts`, `cmd_log`, `cmd_failed`, `cmd_finished`, `cmd_index`, `cmd_standstill`, `cmd_regrabs`, `cmd_search_steps`.
- **Stillstand am Tor:** E3a im `policy_server` bekommt für diesen Schritt `STOP`.
- **Bei `FAILED` bleibt der Roboter stehen**, ohne Heimweg. Der Grund steht in `termination_reason` (`command_failed_…`). Verfehlt er das Tor, sucht er bis zu 200 Schritte weiter, statt wie früher daneben loszulassen.
- **Erster Live-Test (vc1, 4 Läufe, 2026-12-23):** 3 von 4 Dosen losgelassen, alle 3 direkt an der Bande, danach Heimweg 3 bis 10 cm genau. Nach der Schwelle aus Abschnitt 4 stehen 2 davon vor dem Tor; in Lauf 3 (`task3_1798037938`) steht die Dose 15 cm neben der Mitte statt höchstens 10,5 cm, das `DONE` war also falsch. Lauf 2 endete mit `FAILED unreachable`, weil die Position des Roboters nach dem Umschauen gekippt ist.
- **Seitlicher Versatz:** Der Roboter kann ihn nicht zuverlässig selbst prüfen. Seine Schätzung liegt im Median 3 bis 5 cm daneben (p90 7 bis 15 cm), die Toleranz ist 10,5 cm. Eine Sperre hätte in der Simulation 1 von 4 seitlichen Fehlern verhindert und 4 von 26 richtige Ablagen blockiert. Von außen ist der Versatz leicht zu sehen, deshalb wartet der Roboter auch nach dem letzten Befehl.

**Noch grob:** `E3aState` liefert keine Unsicherheit je Dose, deshalb schätzt `world_from_e3a` sie aus dem Alter der Sichtung. Für Stufe 3 braucht es echte Werte und die Farbe der Dose im Greifer.

### Folgebefehle von außen: `--command-port` (2026-12-23)

**Plan [E]:** Bei `FAILED` schaut jemand von außen auf die Lage (Deckenkamera und Roboterstatus) und schickt den nächsten Befehl. Später ist das ein LLM, in den Testläufen der ProveNet-Agent. **Berichtigt am 2026-12-31 (Thomas):** nur noch der Roboterstatus, keine Deckenkamera (§13.45).

Mit `--commands --command-port 6075` bleibt `live_fsm.py` bei `FAILED` und nach dem letzten Befehl offen, der Roboter steht. Der Zugang geht nur vom selben Rechner aus (`robot/planner/command_link.py`):

| Anfrage | Wirkung |
|---|---|
| `GET /status` | was der Roboter selbst glaubt: Zustand, Grund, Meldungen, Dose im Greifer, eigene Position mit Unsicherheit (`sigma`: m, m, rad), bekannte Dosen |
| `POST /command` `{"commands": ["<…>", …]}`, dazu wahlweise `"pose": [x, y, Gier in rad]` und `"cans": {"red": [x, y]}` | ersetzt den Rest der Folge; nur während des Wartens (sonst 409). Ein falscher Satz kommt mit Begründung zurück (400), der Roboter wartet weiter |
| `POST /end` | Lauf beenden; ohne Antwort endet er nach `--command-wait` (300 s) |

- **Regeln [V]:** Der Absender zählt immer als `llm`, also keine Kleinbefehle vor `GRAB` oder `TRANSPORT`. Alles bleibt eine Episode, die Folgebefehle stehen in `cmd_follow_ups`. Läufe mit Folgebefehl werden getrennt gezählt.
- **Schrittvorrat:** Mit Port fragt der Roboter auch dann nach, wenn die Schritte ausgehen. Jede neue Folge bekommt wieder `--steps` + `--home-steps`.
- **Ein Folgebefehl allein heilt keine falsche Position.** Er wird auf der Karte des Roboters aufgelöst. Im ersten Live-Test (`task0_1798037678`) lag sie am Ende 108 cm daneben. In der Simulation (Szene 7_8) lag sie bei `FAILED` 67 cm daneben, nach dem Folgebefehl „bring die Dose zum Tor A“ 107 cm; die Dose kam nicht an. Dafür gibt es den Hinweis von außen und `ORIENT` (nächster Abschnitt).

### Wo bin ich? Hinweis von außen und `ORIENT` (2026-12-23)

**Leitlinie [E]:** Der Roboter braucht nur so viel Intelligenz wie nötig. Hinweise von außen sind erwünscht, solange sie wenig Aufwand machen. Ziel ist ein Zusammenspiel aus einem möglichst kleinen LLM und der Robotersteuerung mit wenig Ressourcen auf beiden Seiten. Ausblick, noch nicht dran: ein Entscheidungsmodell mit Bildverständnis und ein großes LLM darüber.

- **Ebenen bleiben getrennt [E]:** ~~Die Deckenkamera ist die Sicht des steuernden LLM. Es fragt sie selbst über ihre eigene Schnittstelle ab (`overhead_oracle`, Port 5560).~~ Ersetzt am 2026-12-31 (Thomas): Die Deckenkamera ist nur Messwerkzeug im Labor, das LLM fragt den Roboter (§13.45). `live_fsm.py` und `/status` geben nichts von ihr weiter; `--overhead` schreibt nur Messwerte in die Aufzeichnung.
- **Folge daraus** (überholt, siehe §13.45)**:** Das LLM schickt als Hinweis nur `pose`. Mit den Dosenpositionen wählt es den nächsten Befehl; der Roboter findet die Dosen selbst. `cans` bleibt technisch möglich, wird live aber nicht benutzt.
- **Technik:** `pose` und `cans` kommen mit dem Folgebefehl. Die alte Dosenkarte wird dabei verworfen. Liegt die Dose laut Hinweis nicht am Greifer, gilt der Greifer als leer.
- **`<ORIENT _ _ _>` [E: Idee, V: Name]:** Der Roboter dreht sich einmal auf der Stelle und sucht den Ort, der zu allen Torsichtungen passt (`robot/planner/orient.py`, kein Netz). Er meldet, wo er steht, wohin er zeigt und was im Greifer ist, oder `FAILED not_found`, wenn es nicht eindeutig ist. Es ist kein Kleinbefehl, auch ein LLM darf es jederzeit schicken.
- **Neustart von E3a:** `hexa_e3a_reset` im `policy_server` nimmt eine Pose an (NetResearch `f0c3bf2`), ohne neues Training. Die Ursache des Kippens bleibt; nach 45 bis 60 Schritten ist die Gier nach einem früheren Kipper wieder in 25 % der Schritte falsch (gespeicherte Live-Läufe).

**Drehung allein** (Pixel-Simulation, beliebige Standorte, Schwellen an anderen 96 Drehungen gewählt): 93 von 96 Drehungen geben eine Antwort, 3 davon sind falsch (> 25 cm oder > 45°). Median 8 cm und 7°, im Mittel 25 Schritte. In der Simulation rutscht eine Dose bei einer vollen Drehung aus dem Schieber; der Ablauf prüft das danach und greift neu.

**Weiterfahren nach dem Fehlschlag:** 15 Szenen, in denen der Transport früher gescheitert war, `live_fsm.py` mit echtem `policy_server` gegen die Pixel-Simulation, höchstens 2 Folgebefehle. Der Hinweis hatte 1 cm und 2° Rauschen. In 3 Szenen klappte es diesmal ohne Folgebefehl.

| | nur Folgebefehl | erst `ORIENT` | Hinweis mit Position und Dosen |
|---|---|---|---|
| Dose am Ende vor dem Tor | 10 | 11 | **14** |
| dazu höchstens 15 cm neben der Mitte | 3 | 2 | **8** |
| Schritte im Median | 415 | 456 | **280** |

- **Rangfolge:** Hinweis, wenn jemand von oben sieht; sonst `ORIENT`. Mit 15 Szenen ist der Vorsprung des Hinweises noch nicht gesichert (4 zu 0 gegen „nur Folgebefehl“, p = 0,13), und `ORIENT` ist von „nur Folgebefehl“ nicht zu unterscheiden. In 5 von 21 Fällen antwortete er dabei „weiß nicht“.
- **Fünfzehnte Szene (7_13):** Der Roboter meldete `DONE`, die Dose stand 12 cm neben der Mitte. Seit er auch nach dem letzten Befehl wartet, löst ein Folgebefehl mit Hinweis auch das.
- **Fremddosen** werden weiter verschoben, im Median etwa 25 cm bei der am stärksten bewegten. Daran ändern die Hinweise nichts (Stufe 4).
- **Nur Position, ohne Dosen (später nachgerechnet):** In 12 Szenen, die einen Folgebefehl brauchten, steht die Dose mit `pose` allein in 11 am Ende vor dem Tor, mit `pose` und `cans` in 12. In beiden Fällen wartet der Roboter schon auch nach dem letzten Befehl. Die Position reicht also. Der Absender in der Simulation kannte die wahre Lage; live hängt es davon ab, wie gut das LLM sie liest.
- **Eigene erste Befehle:** `--command '<ORIENT _ _ _>'` startet einen Lauf mit einer eigenen Folge statt der aus `--task`.
- **Aufstellung [E]:** Außer bei Vergleichen stehen die Dosen jedes Mal anders, damit die gesammelten Daten vielfältig bleiben. Thomas verteilt sie frei von Hand, die Deckenkamera hält die Lage fest.
- **Phantomdosen:** Bei Sichtbarkeit 0,5 bis 0,7 liegt ein großer Teil der Dosenmeldungen falsch, vor allem bei Gelb (NetResearch `0f44aeb`, 31 Live-Läufe: 93 von 173). Strengere Schwellen (0,8 für Grün und Gelb, 0,7 für Blau) sind im ganzen Ablauf geprüft und **verworfen**: 28 von 60 Dosen am Tor, vorher wie nachher, fremde Dosen werden nicht seltener verschoben (22 statt 20 cm).

### Live mit Folgebefehlen (or1 und vd1, 2026-12-23)

**`ORIENT`, 3 Läufe nahe der Mitte:** alle 3 richtig, am Ende 11, 10 und 2 cm sowie 24°, 17° und 6° daneben. Ein Teil davon ist Nachdrehen: Nach dem letzten Bild macht der Roboter den Schritt fertig und dreht rund 7° weiter. Das wird jetzt aufgeschlagen (`TURN_ON_DEG`); nachgefahren ist es noch nicht.

**Vier Aufgaben, Dosen von Hand verteilt, Hinweis nur mit `pose`:**

| Lauf | Ergebnis | Folgebefehle |
|---|---|---|
| Gelb → A | am Tor (7,2 cm) | 0 |
| Rot → A | am Tor (1,2 cm), vom Roboter nicht bemerkt | 1 |
| Grün → B | am Tor (9,9 cm, knapp) | 0 |
| Blau → B | am Tor laut Thomas, die Deckenkamera sieht Blau dort nicht | 2, davon 1 unnötig |

- **Zählung:** 4 von 4 am Ende ihres Laufs am Tor, 2 davon ohne Hilfe. Rot hat Gelb danach 13 cm verschoben, seitlich aus dem Ziel.
- **Warum Rot nicht bemerkt wurde:** Ab Schritt 150 stand die Dose am Tor A. Aus höchstens 28 cm und mit der Dose davor meldete der Encoder zeitweise Tor B (Sichtbarkeit bis 0,99) und Tor A fast nie. Der Abstandskopf konnte die Ankunft deshalb nicht bestätigen, und der Roboter schob bis Schritt 212 weiter. **[O]** NetResearch.
- **`STOP` während der Fahrt:** Neu nimmt `/command` ein einzelnes `<STOP _ _ _>` auch an, wenn der Roboter läuft. Er bleibt stehen und wartet. So kann das LLM eingreifen, sobald es von oben sieht, dass die Dose am Tor steht. Live noch nicht erprobt.
- **Zieldose von oben unsichtbar:** Nicht sofort neu greifen. Hat der Roboter `DONE` für den Transport gemeldet, gilt sie als abgeliefert; sonst zählt ihr letzter gesehener Ort.
- **Verworfen: Torsperre in E3a.** Nahe Sichtungen des falschen Tors zu verwerfen bringt nichts (NetResearch `622b827`, 38 Live-Läufe): ohne Kipper unverändert, nach einem Kipper p90 64 statt 55 cm. Im Rot-Lauf griffe sie nie, weil die Position schon ab etwa Schritt 71 falsch war. Der Schalter bleibt aus. Gegen Kipper helfen der Hinweis von außen und `ORIENT`.

### Umgekehrte Aufgaben und früheres Eingreifen (vd2, vd3, 2026-12-23)

- **vd2, Aufgaben 6 0 3 5:** 4 von 4 am Tor, ohne Folgebefehl. **vd3, Aufgaben 7 1 2 4:** 2 von 4 am Tor, beide mit Folgebefehl. In einem der beiden Fehlläufe verdeckte ein Kabel dem Overhead die Marker.
- **Ursache in vd3:** Die eigene Position kippt nach 23 bis 87 Schritten, zuerst die Richtung. Von 164 Schritten mit stark wachsendem Richtungsfehler war in 139 kein Tor im Bild.
- **Warum (NetResearch `8a1c897`):** Das E3a-GRU rechnet Drehungen umso weniger an, je länger die letzte Torsichtung her ist: anfangs 97 %, nach 30 Schritten 56 %. Bei den umgekehrten Aufgaben dreht der Roboter lange, ohne ein Tor zu sehen.
- **Verworfen:** zwischen Torsichtungen nur mit dem Bewegungsmodell rechnen, auch mit gemessener Bewegung. Am Ende verirrt sind 6 von 12 Läufen, vorher wie nachher.
- **Vorschlag [O]:** E3a nachtrainieren, wobei Torsichtungen für 20 bis 60 Schritte ausgeblendet werden. vd1 bis vd3 bleiben für die Abnahme draußen. Thomas hat das Go am 2026-12-23 gegeben.
- **Früher eingreifen:** Liegt `/status.pose` in 5 Lesungen in Folge mehr als 30 cm oder 45° neben der Deckenkamera, schickt das LLM `STOP` und danach die richtige `pose` mit den restlichen Befehlen.

| Simulation, gleiche Szenen | auf `FAILED` warten (höchstens 2 Folgebefehle) | früh eingreifen (höchstens 4) |
|---|---|---|
| 12 schwere: Dose am Tor | 11 | 11 |
| 12 schwere: Schritte zusammen | 4110 | 2933 |
| 12 schwere: Folgebefehle je Lauf | 1,3 | 2,5 |
| 6 weitere: Dose am Tor | 4 | 5 |

Der Gewinn ist also Zeit, nicht Trefferquote. Er kostet mehr Eingriffe, und die Obergrenzen waren verschieden. Live noch nicht erprobt.

### Orientierung ohne Tor im Bild (Ideen von Thomas, 2026-12-23)

- **An den Banden [O]:** Im Latent von `v18c@1` steckt der Abstand zur Bande brauchbar (Median rund 8 bis 13 cm, auch bei fremdem Hintergrund), der Winkel nicht (etwa ein Drittel der Bilder mehr als 25° daneben; NetResearch `1dda3c2`). Eine klassische Kantensuche auf 48×48 taugt auch nicht, zweimal unabhängig gemessen (ProveNet und Nachrechnung mit neu abgeglichener Kamera): Bei einer Startrichtung, die um bis zu 30° falsch ist, bleibt der Fehler im Median bei 13° (ältere Läufe) und 24° (vd1 bis vd3). Raten hieße 15°. Mit bloßem Auge ist die Bande in vielen dieser Bilder klar zu sehen, die Kanten von Regal und Schrank stören aber die Suche. Der nächste Schritt wäre ein gelernter Kopf auf den Bildpunkten; Labels aus der Deckenkamera liegen lokal in `HexaPush/data/labels/rail_v0`.
- **An den Dosen der eigenen Karte:** 68 Live-Läufe nachgerechnet. Als Karte diente die Lage der Dosen laut Deckenkamera mindestens 10 Schritte vorher, also eine bessere Karte, als der Roboter sie hat.

| Bilder ohne Tor | eine bekannte, unbewegte Dose im Bild | Richtungsfehler Median / p90 |
|---|---|---|
| alle | 21 % | 6,7° / 17,7° |
| beim Drehen | 24 % | 6,7° / 16,9° |
| beim Drehen, Dose im Schieber | 5 % (23 Bilder) | 7,3° / 32,8° |

- **Folgerung:** Das Signal ist gut, fehlt aber meist dann, wenn der Roboter eine Dose schiebt. Ein einfaches Filter mit eigener Dosenkarte verirrt sich nicht seltener (>45° daneben in vd1 bis vd3: 28 % ohne, 31 % mit Dosen, E3a 31 %). Kein eigener Baustein.
- **Weg dafür:** E3a bekommt Dosensichtungen und Dosenkarte schon als Eingang. Beim vorgeschlagenen Nachtraining werden nur die Tore ausgeblendet, die Dosen bleiben. Das Netz kann dabei lernen, sie zu nutzen.

### vd4 und das Muster aus vier Serien (2026-12-23)

- **vd4, Aufgaben 7 1 2 4 mit frühem Eingreifen:** 4 von 4 am Tor (5,4 bis 8,4 cm), 2 ohne Folgebefehl, 2 mit je einem. Fremde Dosen höchstens 1,9 cm verschoben. Ein `STOP` wegen falscher Position (Grün → A, 82° daneben), danach mit der richtigen `pose` abgeliefert.
- **Nicht mit vd3 vergleichbar:** In vd4 lag jede Dose schon auf der Tischhälfte ihres Tors.

| vd1 bis vd4 zusammen | Läufe | ohne Hilfe fertig | am Ende am Tor |
|---|---|---|---|
| Dose auf der Hälfte ihres Tors | 10 | 8 | 10 |
| Dose muss auf die andere Hälfte | 6 | 0 | 4 |

- **Folgerung:** Schwer ist nicht die Aufgabe, sondern der Weg über den Tisch. In einem der 6 schweren Läufe (vd3, Gelb → B) verdeckte ein Kabel die Marker, er bekam deshalb keine Hilfe.
- **Nächster Prüfstein:** eine feste Aufstellung, bei der alle vier Dosen über den Tisch müssen, einmal mit dem heutigen und einmal mit dem nachtrainierten E3a.
- **Rohbilder [E]:** `live_fsm.py --raw-dir data/raw/live_fsm` legt jedes Kamerabild in voller Größe als JPEG ab, eine Datei je Lauf (HexaPush `0fde270`, Lesen mit `robot/raw_frames.py`). Standard ist aus. Die Bilder zeigen den Raum: nicht nach Git (`data/raw/` ist ausgenommen), auf das private OneDrive von Thomas dürfen sie.
- **Höhere Auflösung [O]:** Ob 64×64 oder 128×128 mehr bringt, lässt sich zuerst in der Simulation prüfen, weil sie in jeder Größe zeichnen kann. Destillation vom heutigen Netz spart Training, bringt allein aber kein neues Wissen: Der Lehrer sieht nur 48×48.

### Nachtraining H9 verworfen; der Roboter kann selbst merken, dass er verirrt ist (2026-12-23)

- **H9 (E3a mit ausgeblendeten Toren, NetResearch `add9b25`):** Abnahme 3 von 5. Auf vd1 und vd3 verirrt es sich so oft wie vorher (9 von 11 Läufen). Im ganzen Ablauf auf den 60 schweren Szenen kommen 17 statt 28 Dosen ans Tor (nur mit H9: 9, nur mit H8all: 20, p = 0,06). **Live bleibt H8all-s1.**
- **Falsche Fährte Drehdämpfung:** Sie ist echt, erklärt die Fehler auf dem Weg über den Tisch aber nicht. Behoben ist sie in der Simulation, das Verirren bleibt.
- **Nebenfund Encoder [O]:** Mit einer Dose im Schieber erkennt `v18c@1` ein Tor in 1,0 bis 1,6 m schlecht, auch wenn es frei zu sehen ist (65 Bilder: 33 % bis 1,2 m, darüber 8 %; leer 97 % und 84 %). Gegenprobe mit einkopierter Dose: ab 1,2 m 42 bis 68 % statt 89 %, mit Tischfarbe statt Dose 84 %.
- **Lohnt trotzdem kein Training:** Beim Weg über den Tisch mit Dose ist in 74 % der Schritte kein Tor im Blickfeld, in 20 % eines erkannt und nur in 2 % eines übersehen. Selbst mit perfekter Torerkennung verirrt sich ein einfaches Filter gleich oft (15 bis 18 statt 16 von 57 Läufen am Ende).
- **Eigener Alarm:** Laut eigener Position müsste ein Tor im Bild sein (bis 15° neben der Mitte, 0,35 bis 1,2 m), es wird dort aber dreimal nicht erkannt, ohne passende Sichtung dazwischen.

| Alarm an gespeicherten Läufen | ältere 56 Läufe | vd1 bis vd3 (12 Läufe) |
|---|---|---|
| Alarm berechtigt | 86 % | 93 % |
| verirrte Strecken bemerkt | 17 von 35 | 6 von 11 |
| Verzögerung, Median | 18 Schritte | 14 Schritte |

- **Vorschlag [O]:** Beim Alarm bleibt der Roboter stehen und meldet `FAILED lost`. Von außen kommt dann die richtige `pose`; ohne Hilfe von außen macht er `ORIENT`. Kein Training nötig.

### Eigener Alarm gebaut (2026-12-24)

Schalter `live_fsm.py --lost-alarm SEK`, Standard aus (`robot/planner/lost_alarm.py`).

- **Ablauf [E]:** Beim Alarm bleibt der Roboter stehen und meldet `FAILED pose_unknown` (eigener Grund, weil `lost` die verlorene Dose meint). Von außen kommen `pose` und die restlichen Befehle.
- **Ohne Antwort:** Nach SEK Sekunden macht er selbst `ORIENT`, höchstens zweimal je Lauf, und setzt den Befehl fort. Eine Dose im Schieber stellt er vorher ab und greift sie danach neu.
- **Vertrauen:** Nach einer neuen Pose schweigt der Alarm 20 Schritte.

**Mit Hilfe von außen**, 18 Szenen über den Tisch, ganzer Ablauf mit echtem Policy-Server und simuliertem Helfer:

| | Dose am Tor | Schritte gesamt | Nachrichten je Lauf |
|---|---|---|---|
| Helfer wartet auf `FAILED` (höchstens 2 Nachrichten) | 15 | 6184 | 1,3 |
| Helfer überwacht `/status.pose` und stoppt (höchstens 4) | 16 | 4706 | 2,3 |
| **eigener Alarm (höchstens 4)** | **18** | 4733 | 1,7 |

**Ohne Hilfe**, 60 schwere Szenen, bis 400 Schritte:

| | Dose am Tor | nach 240 Schritten |
|---|---|---|
| ohne Alarm | 30 | 28 |
| Alarm, dreht mit der Dose im Schieber (verworfen) | 28 | 23 |
| **Alarm, stellt die Dose vorher ab** | **32** | 26 |

- **Mit Hilfe:** beste der drei Varianten, der Vorsprung ist bei 18 Szenen aber nicht belegt. Der Helfer muss die Position nicht mehr ständig überwachen.
- **Ohne Hilfe:** kein belegter Unterschied (7 Szenen gewonnen, 5 verloren).
- **`ORIENT` ist genau:** 51 von 51 Antworten brauchbar, im Mittel 8 cm und 7° daneben.
- **Drehen mit Dose verliert sie immer** (43 von 43). Das gilt auch für ein `ORIENT` von außen: vorher `RELEASE`, danach `GRAB`.
- **Fehlalarme beim Schieben:** In der Simulation war die Position nur in 25 von 44 Fällen mehr als 20 cm oder 25° falsch, weil `v18c@1` mit Dose im Schieber ferne Tore übersieht. An den gespeicherten echten Läufen waren es 92 von 98, beim jeweils ersten Alarm eines Laufs 14 von 19.
- **Nächster Schritt:** Live-Serie über den Tisch mit `--lost-alarm 20` und `--raw-dir data/raw/live_fsm`, nur auf Go von Thomas. Der Helfer muss `pose_unknown` mit `pose` und Restbefehlen beantworten.

### Live mit eigenem Alarm (vd5, 2026-12-24)

Vier Aufgaben über den Tisch, `--lost-alarm 20`, höchstens 4 Folgebefehle, Dosen frei verteilt. Die Deckenkamera hat Abweichungen nur gemessen, nicht gestoppt.

| Lauf | Aufgabe | am Tor | Abstand | Folgebefehle | Schritte | Alarme (Fehler der Position) |
|---|---|---|---|---|---|---|
| 1798099285 | Gelb→B | ja | 6,4 cm | 4 | 1069 | 910 (8 cm/34°), 939 (17 cm/5°), 1007 (20 cm/94°) |
| 1798100914 | Rot→B | ja | 4,3 cm | 0 | 89 | keiner |
| 1798101427 | Grün→A | ja | 4,0 cm | 3 | 472 | 363 (45 cm/94°) |
| 1798101895 | Blau→A | ja | 8,0 cm | 4 | 745 | 640 (34 cm/111°) |

- **Ergebnis [E]:** 4 von 4 am Tor, einer davon ohne Hilfe. Bei vd3 waren es mit denselben Aufgaben 2 von 4 und keiner ohne Hilfe. Die Dosen lagen anders, der Vergleich ist also nur ein Anhalt.
- **Alarm richtig, aber zu selten:** 4 von 5 Alarmen waren berechtigt (mehr als 20 cm oder 25°). Von 13 Strecken mit stark falscher Position (mehr als 30 cm oder 45°, mindestens 6 Schritte) endeten nur 3 mit einem Alarm.
- **Warum er schweigt:** Er prüft nur, wenn die eigene Position ein Tor in 0,35 bis 1,2 m voraus erwartet. In den 10 verpassten Strecken kam das selten vor, und wenn, dann wurde das Tor auch erkannt. In Lauf 1 steckte der Roboter rund 250 Schritte in der Ecke neben Tor B, ohne dass die Regel greifen konnte.
- **Falsches `DONE`:** 3 der 11 Folgebefehle waren nötig, weil der Roboter die Dose am Tor glaubte (zweimal 12 cm seitlich daneben, einmal 33 cm entfernt).
- **Weitere Gründe:** `unreachable` 4, Alarm 3, Stopp von außen am Tor 1.
- **`ORIENT` live:** zweimal nach dem Alarm. Das eine Mal war der Drehfehler groß, er sank von 94° auf rund 10°. Position danach 13 und 7 cm daneben.
- **Fremde Dosen:** in den Läufen nach B um 39 und 29 cm verschoben, in den Läufen nach A höchstens 2 cm.
- **Rohbilder:** 240×320, JPEG, rund 16 KB je Bild.

### Hilfe von außen: anhalten oder nur ein Hinweis? (2026-12-24)

Pixel-Simulation, 60 Szenen über den Tisch, bis 400 Schritte, höchstens 4 Befehlsnachrichten. Der eigene Alarm ist immer an, ein simulierter Helfer kennt die wahre Position.

| Helfer | am Tor | Schritte im Mittel | Befehle je Lauf | Stopps | Hinweise |
|---|---|---|---|---|---|
| antwortet nur, wenn der Roboter fragt | 48 | 202 | 1,5 | 0 | 0 |
| stoppt zusätzlich bei mehr als 30 cm oder 45° | 46 | 168 | 1,8 | 0,8 | 0 |
| gibt stattdessen die Position während der Fahrt | 47 | 169 | 1,2 | 0 | 1,0 |
| dasselbe schon ab 20 cm oder 25° | 39 | 159 | 0,6 | 0 | 4,9 |

- **Ergebnis [E]:** Die ersten drei sind beim Anliefern gleich gut (p = 0,73 und 1,0). Stopp und Hinweis sparen rund 16 % der Schritte.
- **Häufigere Hinweise helfen nicht** (39 gegen 48, p = 0,05). Ein Teil davon kommt aus der Simulation: Sie bricht ab, sobald eine fremde Dose ins Tor rutscht oder eine Dose vom Tisch fällt. Das kam dort öfter vor (17 statt 10 Läufe).
- **Entscheidung:** Keine neue Schnittstelle für Hinweise während der Fahrt. Der vorhandene Stopp (`POSE_STOP=1` im Helfer) reicht, wenn Zeit zählt.

### Ursache des Verirrens: die Drehung (2026-12-24)

- **Nicht die Torerkennung [E]:** In vd5 lag in 127 von 1061 Schritten mit Dose im Schieber ein Tor voraus (bis 15° neben der Mitte, weiter als 35 cm). Übersehen wurde es einmal. Das Encoder-Nachtraining (Plan `v18cp`, NetResearch) liegt deshalb auf Eis.
- **Befohlen statt gemessen:** Ohne Tor im Bild zählt die Position die befohlene Drehung. In der Ecke neben Tor B drehte sich der Roboter kaum, seine Position drehte sich in rund 10 Schritten um etwa 150° weiter.
- **Gyro ist vorhanden [O]:** Laut `Adeept_RaspClaws` sitzt ein MPU6050 im Roboter. Seine Werte kommen etwa fünfmal je Sekunde in den Statuszeilen an und wurden bisher verworfen.

Rechnung auf 68 gespeicherten Läufen, einfaches EKF aus Tor-Sichtungen und Bewegung. Der Gyro ist die Drehung der Deckenkamera mit künstlichen Fehlern:

| | stark verirrte Schritte | am Ende verirrt |
|---|---|---|
| E3a heute | 23 % | 17 |
| EKF mit befohlener Drehung | 23 % | 16 |
| guter Gyro (Rauschen 1° je Schritt, Skala 1 %, Nullpunkt 0,1° je Schritt) | 5 % | 4 |
| mittlerer Gyro (2°, 3 %, 0,3°) | 8 % | 3 |
| schlechter Gyro (4°, 5 %, 1°) | 24 % | 20 |

- **Messen [O]:** `live_fsm.py --gyro-log` schreibt die Werte mit und steuert nichts (`robot/gyro_log.py`, vorher 5 s Stillstand). Achse, Vorzeichen, Einheit und Güte des echten Gyros sind noch offen. Der erste Messlauf (vg1) wurde wegen des verdrillten Kabels abgebrochen und hat keine Daten.
- **Danach:** Ist er gut, ersetzt er die befohlene Drehung in einem einfachen Filter, ohne Training. `H8all-s1` würde ihn ohne Nachtraining laut NetResearch kaum nutzen.

### Der echte Gyro (vg2, 2026-12-24)

Ein Lauf mit 154 Schritten, 644 Werte (`live_fsm_live_task7_1798106266`), verglichen mit der Drehung aus der Deckenkamera.

- **Er funktioniert [E]:** Die z-Achse zeigt nach oben, positiv ist links herum, die Einheit ist rad/s. Korrelation mit der wahren Drehung 0,92 je Schritt und 0,96 über 10 Schritte. Skala rund 0,8, Verzögerung rund 0,1 s, Nullpunkt unter 0,5°/s.
- **Einheit in `Adeept_RaspClaws` falsch angenommen:** Der Server behandelt die Werte als Grad je Sekunde. Das ROS-Thema `/raspclaws/imu` ist deshalb um den Faktor 57 zu klein. Der IMU-Winkel der Dreh-Aktion (`action_servers.py`) bleibt immer 0, weil dort ein Wörterbuch erwartet wird, aber ein Text ankommt (nur im Code gelesen, nicht ausprobiert).
- **Zu selten abgetastet:** 4,7 Momentanwerte je Sekunde bei einem wackelnden Gang. Daher das Rauschen.
- **Die ersten 12 s fehlen:** Der Server schickt nach dem Verbinden erst zehnmal `VIDEO_READY`, danach die Statuszeilen.

Fehler der Drehung, Anpassung an der einen Hälfte des Laufs und Test an der anderen:

| Drehung aus | 1 Schritt | 10 Schritte | 20 Schritte |
|---|---|---|---|
| Befehl (Skala angepasst) | 4,0° | 11° | 14° |
| Gyro | 3,6° | 11° | 17° |
| beides zusammen | 3,0° | 7° | 9° |

- **Einordnung:** In diesem Lauf hing der Roboter nie fest, dort ist der Befehl schon ordentlich. Der Vorteil des Gyros beim Festhängen ist damit noch nicht am echten Gerät gezeigt.
- **Rechnung auf 75 gespeicherten Läufen** mit der gemessenen Güte (3,5° je Schritt): stark verirrte Schritte 10 bis 12 % statt 23 %, am Ende verirrt 4 bis 5 statt 17. Mit 1,5° je Schritt wären es 6 % und 2.
- **Vorschlag [O]:** Der Roboter liest den Gyro selbst schnell aus, summiert den Winkel und schickt ihn mit der Statuszeile. Das ist eine Änderung in `Adeept_RaspClaws`, nur nach Absprache mit Thomas. Zu klären ist, ob das schnelle Lesen die Servos stört (gleicher I2C-Bus).

### Der Roboter summiert den Winkel selbst (vg3), Pose mit Gyro (2026-12-24)

**Umgesetzt:** `Adeept_RaspClaws` liest den Gyro mit 50 Hz, summiert den Winkel und schickt ihn mit jeder Statuszeile (Commit `bd93721`, dort `Docu/Changes/FT55`). Im Stand: 0,0° Drift in 40 s.

**vg3** (`live_fsm_live_task7_1798108433`, 154 Schritte, insgesamt 766° gedreht), Winkel gegen Deckenkamera [E]:

| Drehung aus | Streuung über 1 / 20 / 50 Schritte | größter Fehler über 50 Schritte | Fehler am Ende |
|---|---|---|---|
| Gyro, ohne jede Anpassung (Skala 1,000) | 0,9° / 1,6° / 1,7° | 5° | 2° |
| Befehl | 4,2° / 22° / 29° | 130° | 215° |

**Neue Posequelle:** `live_fsm.py --home-e3a gyro` (`HexaPush/robot/planner/gyro_pose.py`, Commit `8c37280`), standardmäßig aus. Ein einfaches Filter ohne Netz: Drehung vom Gyro, Weg aus dem Befehl, Korrektur durch gesehene Tore. Fehlt ein Gyro-Wert, gilt für diesen Schritt der Befehl.

Nachgerechnet (stark verirrt = mehr als 30 cm oder 45° daneben):

| | E3a (`H8all-s1`) | Pose mit Gyro |
|---|---|---|
| vg3, echte Bilder und echter Gyro: stark verirrte Schritte | 64 % | 0 % |
| vg3: Fehler Richtung / Ort (Median) | 45° / 30 cm | 2° / 18 cm |
| 56 ältere Läufe, nachgebildeter Gyro: stark verirrte Schritte | 20 % | 5 % |
| 19 Läufe seit or1, nachgebildeter Gyro | 30 % | 7 % |

vg3 ist ein einzelner Lauf, und das Filter ist dort nur nachgerechnet, nicht gefahren. Zwei Parameter sind an den 56 älteren Läufen gewählt.

**Simulator**, 60 gleiche Szenen (`push_cross`, 400 Schritte, Gyro mit den Fehlern aus vg3):

| | E3a | Pose mit Gyro |
|---|---|---|
| ohne Hilfe: am Tor | 30 | 37 (+19, −12, p = 0,28) |
| ohne Hilfe: `FAILED` | 16 | 2 |
| ohne Hilfe: mittlere Schrittzahl | 174 | 128 |
| Hilfe nur auf Nachfrage: am Tor | 48 | 45 (p = 0,65) |
| dabei Folgebefehle insgesamt | 88 | 38 |
| Fehler Richtung (Median, ohne Hilfe) | 19° | 6,5° |

- **Gesichert ist:** Die Richtung stimmt viel besser, und der Roboter braucht weniger als halb so viel Hilfe. **Nicht gesichert ist**, dass mehr Dosen ankommen.
- **Was danach übrig bleibt (ohne Hilfe, 23 Fehlschläge):** In 12 Läufen landet meist eine fremde Dose im Tor (Abbruch durch den Simulator), in 9 steht die eigene Dose nah am Tor, aber seitlich daneben. Der Ort ist weiter um rund 9 cm falsch.
- **Offen [O]:** Fahrt mit der neuen Pose am echten Roboter. Danach der Ort (Weg je Schritt, seitliches Absetzen) und die fremden Dosen.

### Erster Lauf mit der Gyro-Pose (vd6_1) und zwei Verbesserungen (2026-12-24)

**vd6_1** (`live_fsm_live_task7_1798112672`, Gelb→B, erste Fassung des Filters), daneben der Lauf mit derselben Aufgabe aus vd5. Aufstellung und Verlauf sind verschieden, es ist je ein Lauf:

| | vd5 L1 (E3a) | vd6_1 (Gyro) |
|---|---|---|
| Dose am Tor | ja | ja, an der Platte |
| Schritte | 1069 | 714 |
| Folgebefehle | 4 | 3 (2× `unreachable`, 1× Alarm) |
| stark verirrte Schritte | 25 % | 1 % |
| Fehler Richtung, Median / p90 | 15° / 103° | 9,5° / 19° |
| Fehler Ort, Median / p90 | 9 / 22 cm | 12 / 20 cm |

**Zwei Ursachen für den Rest [E]:**
- **Torsichtungen am Bildrand und aus der Nähe:** Der Encoder meldet die Platte 20 bis 30° zu weit in der Bildmitte. Das zog die gute Gyro-Richtung mit. Der Gyro selbst driftete nur 17° auf 600 Schritte.
- **Bande:** Mit der Nase zur Seitenbande und weniger als 5 cm vor dem Anschlag kommt der Roboter nur auf rund 30 % des Weges aus der Tabelle, frei auf rund 90 %. Seine Mitte kommt nie weiter als etwa x 0,64 / y 0,28 bis 0,30 m.

**Zweite Fassung** (HexaPush `06a7c5f`): Torrichtung mit 18° statt 8° Unsicherheit, Anschlag an den Banden, halber Weg kurz davor. Gewählt nach mehreren Varianten an den gespeicherten Läufen. Nachgerechnet, Median von Ort / Richtung und Anteil stark verirrter Schritte:

| | erste Fassung | zweite Fassung |
|---|---|---|
| 56 ältere Läufe | 8,5 cm / 4,5° / 4,7 % | 6,9 cm / 3,9° / 1,9 % |
| 19 Läufe seit or1 | 10,3 cm / 4,4° / 5,8 % | 7,7 cm / 2,9° / 0,1 % |
| vg3 (echter Gyro) | 18,0 cm / 1,7° / 0 % | 11,2 cm / 1,5° / 0 % |
| vd6_1 (echter Gyro) | 12,5 cm / 9,6° / 1,0 % | 8,3 cm / 4,2° / 0 % |

Simulator, dieselben 60 Szenen: ohne Hilfe 38 am Tor (erste Fassung 37, E3a 30; gegen E3a p = 0,17), mit Hilfe auf Nachfrage 48 (45, 48) bei 39 Folgebefehlen (38, 88). Fehler Ort ohne Hilfe 7,2 statt 9,3 cm.

**Übrig [O]:** Ohne Hilfe enden 13 der 22 Fehlschläge im Abbruch, meist weil eine fremde Dose im Tor liegt.

### Serie vd6 (Gyro-Pose) und die gestauchte Richtung des Encoders (2026-12-24)

vd6_1 mit der ersten, vd6_2 bis 4 mit der zweiten Fassung des Filters:

| Lauf | Aufgabe | am Tor | Folgebefehle | Schritte | stark verirrt | Ort / Richtung (Median) |
|---|---|---|---|---|---|---|
| vd6_1 | Gelb→B | ja, −0,9 cm | 3 | 714 | 1 % | 12 cm / 9,5° |
| vd6_2 | Rot→A | ja, 5,7 cm | 0 | 135 | 0 % | 12 cm / 6,3° |
| vd6_3 | Grün→B | nein, 13 cm seitlich | 2 | 297 | 0 % | 7 cm / 3,8° |
| vd6_4 | Blau→A | ja, 5,3 cm | 1 | 127 | 0 % | 7 cm / 3,6° |

- **Vergleich mit vd5** (4 von 4 am Tor, 1 ohne Hilfe, 11 Folgebefehle): 3 von 4 am Tor, 1 ohne Hilfe, 6 Folgebefehle. Bei je vier Läufen ist der Unterschied am Tor nicht aussagekräftig. Das Verirren ist praktisch weg.
- **Fehlschlag vd6_3:** Vor dem Tor glaubte sich der Roboter rund 12 cm weiter in der Mitte und meldete deshalb zweimal `DONE`. Ein neuer `GRAB` mit Pose aus der Tischmitte half nicht, weil der Fehler auf dem Weg zum Tor wieder wuchs.

**Ursache [E]:** Der Encoder `v18c@1` meldet Richtungen zu weit in der Bildmitte. 68 Läufe unter der Deckenkamera, Kopf geradeaus, Abstand 0,3 bis 1,1 m, wahre Richtung bis ±25°:

| | gemeldete Richtung | n |
|---|---|---|
| Dosen | 0,73 · wahr + 2,3° | 2930 |
| Tore, Greifer leer | 0,61 · wahr + 2,0° | 2385 |
| Tore, Dose im Greifer | 0,33 · wahr + 1,6° | 430 |

- In ruhigen Momenten (Drehung unter 3° je Schritt) ist es genauso, es liegt also nicht am Zeitversatz. Bei den Toren hängt es kaum vom Abstand ab. Der Streuung nach (7°) kommt noch zufälliger Fehler dazu.
- Mit Dose im Greifer ist die Torrichtung fast wertlos, also gerade beim `TRANSPORT`.
- **Im Filter herausrechnen hilft kaum:** Die Schieflage der Pose verschwindet, der Seitenfehler am Tor sinkt aber nur um rund 1 cm, und in den älteren Läufen findet das Filter schlechter zurück. Deshalb nicht übernommen.
- **Offen [O]:** Woher kommt die Stauchung (Training, Beschriftung, Abstand zwischen Simulator und Wirklichkeit)? Anfrage an NetResearch. Ein Nachtraining nur auf Thomas' Go.

**Antwort von NetResearch (2026-12-24, dort im LOGBUCH):** Auf 71 Live-Läufen bestätigt, im Simulator genauso. Es liegt also nicht an der Kamerageometrie und nicht an der Beschriftung. Der Kopf schätzt vorsichtig zur Mitte hin, weil die Richtung schon vor dem 128er-Latent verloren geht. In den CNN-Merkmalen davor ist sie noch besser enthalten.

Nachgerechnet, Seitenfehler der eigenen Pose am Tor (|x| > 0,5 m), Median / p90 in cm:

| | 56 ältere Läufe | 19 seit or1 | 5 mit echtem Gyro |
|---|---|---|---|
| Filter heute | 4,5 / 13,8 | 4,2 / 12,2 | 7,2 / 20,9 |
| Stauchung herausgerechnet, getrennt nach Dose im Greifer (beste von 4 Varianten je Spalte) | 4,2 / 19,7 | 4,0 / 12,2 | 5,9 / 16,5 |
| **angenommen**, die Torrichtung wäre unverzerrt mit 6° Streuung | 2,9 / 8,8 | 3,8 / 10,1 | 3,6 / 9,8 |

- **Herausrechnen lohnt nicht:** kaum Gewinn, in den älteren Läufen mehr grobe Fehler.
- **Ein besserer Richtungskopf lohnt vermutlich.** 6° Streuung entspricht etwa dem, was die Sonde von NetResearch erreicht (mittlerer Fehler 4,6° statt 8,4°). Die Rechnung ist eher günstig, denn sie setzt voraus, dass kein fester Versatz bleibt.
- **Vorschlag [O], nur auf Thomas' Go:** eigener Richtungskopf auf den CNN-Merkmalen, alles andere eingefroren, höchstens rund 25 min je Seed. Pflicht ist ein Test, dass er sich nicht am Hintergrund orientiert.

### Richtungskopf b1 in der Gyro-Pose gemessen (2026-12-24)

NetResearch hat den Richtungskopf `b1@0` auf Thomas' Go trainiert. Torrichtung mit Dose im Greifer: 4,4° statt 13,9° mittlerer Fehler (Test, 59 Sichtungen). Die **Abnahme ist nicht bestanden**: Fremde oder graue Räume machen fast nichts aus (höchstens +0,3°), volles Pixelrauschen im Raum aber +3,3° / +4,2° (erlaubt +2°), und die Prüfung „nur Raum sichtbar“ ist mit Dose ganz knapp verfehlt. Die eigene Streuung meldet er zu klein. Er ist deshalb nur ein Schalter, Standard ist aus: `live_fsm.py --home-e3a gyro --bearing-head b1@0`, Simulator `--bearing b1@0`. Das Filter rechnet mit festen 9°.

**Gespeicherte Live-Läufe,** Median / p90; die 5 Testläufe kennt der Kopf nicht aus dem Training, die älteren überwiegend schon:

| | Ort cm | Richtung | Seitenfehler am Tor cm |
|---|---|---|---|
| 75 ältere, bisher | 7,1 / 15,5 | 3,6° / 9,3° | 4,3 / 13,1 |
| 75 ältere, b1 | 5,6 / 13,2 | 2,3° / 6,9° | 3,5 / 10,6 |
| 5 Testläufe, bisher | 8,3 / 16,3 | 3,8° / 9,0° | 7,2 / 20,9 |
| 5 Testläufe, b1 | 6,8 / 15,2 | 3,2° / 12,5° | 4,4 / 9,4 |

**Fehler in unserer Simulator-Messung:** Der Simulator bricht ab, sobald eine fremde Dose in ein Tor rollt. Live geht es weiter. Das betraf 27 von 120 Szenen und hat die bisherigen Zahlen „am Tor“ zu klein gemacht. Neue Option `--foreign-goes-on`; die älteren Tabellen oben gelten weiter mit Abbruch.

120 Szenen (Seeds 7, 11, 13, 17, trocken und rutschig), ohne Hilfe von außen:

| Pose | am Tor mit Abbruch | am Tor ohne Abbruch | Ort cm | gibt auf |
|---|---|---|---|---|
| Gyro bisher | 65 | 79 | 7,1 / 13,8 | 19 |
| Gyro + b1 | 70 | **92** | 5,7 / 9,2 | 12 |
| wahre Pose (Obergrenze) | 63 | 89 | 1,7 / 2,7 | 12 |

- b1 gegen bisher: 27 Szenen besser, 14 schlechter, p = 0,06. Ein deutlicher Hinweis, kein Beweis. Mit Hilfe auf Nachfrage (60 Szenen, ohne Abbruch) 58 statt 56 bei 45 statt 44 Folgebefehlen, also kein Unterschied erkennbar.
- **Mit b1 ist die Pose im Simulator nicht mehr der Engpass:** Die wahre Pose bringt nicht mehr (89, p = 0,75). Ein noch genauerer Kopf (b2) lohnt sich für den Erfolg am Tor deshalb derzeit nicht.
- **Was übrig bleibt [O]:** Auch mit wahrer Pose liegt die Dose in 21 von 120 Szenen nah genug, aber seitlich neben dem Tor, davon 19 um höchstens 5 cm. Das liegt nicht an der Pose, sondern vor allem an der Ankunftsprüfung (nächster Abschnitt). In rund 30 von 120 Szenen gerät außerdem eine fremde Dose in ein Tor.
- **Nächster Schritt [O]:** kurze Live-Serie mit `--bearing-head b1@0`, nur auf Thomas' Go.

**Ausrichtung in den Testläufen:** Der höhere p90 mit b1 (12,5° statt 9,0°) kommt aus einem einzigen Lauf (vd6_1, 713 Schritte). In drei der vier anderen wird die Ausrichtung besser, in vg3 etwas schlechter (4,2° statt 3,0°). Größere Streuung mit Dose im Greifer ändert wenig, deshalb bleiben die 9°.

### Seitenprüfung am Tor (2026-12-24)

`TRANSPORT` galt als fertig, sobald die gemessene Torentfernung passte. Ob die Dose seitlich vor der Platte steht, wurde nicht geprüft, denn früher war die eigene Seitenposition dafür zu ungenau. Viele Dosen wurden deshalb 11 bis 14 cm neben der Mitte abgesetzt (Platte: 10,5 cm).

Neu: Liegt die Dose laut eigener Pose mehr als 9,5 cm neben der Mitte, schiebt das Netz weiter, höchstens 12 Schritte je `TRANSPORT`. Schalter `live_fsm.py --side-steps 12`, Simulator-Spieler `_side`, Standard aus. Gleiche 120 Szenen, ohne Hilfe, ohne Abbruch:

| | ohne Seitenprüfung | mit |
|---|---|---|
| Gyro bisher | 79 | 81 |
| Gyro + b1 | 92 | **97** |

- Beide Schalter zusammen gegen den heutigen Stand: 27 Szenen besser, 9 schlechter, p = 0,004.
- Die Prüfung allein ist mit b1 nicht gesichert (6 besser, 1 schlechter, p = 0,13). Sie griff in 18 Szenen ein, meist genügten 1 bis 3 Schritte.
- Übrig sind 23 Fehlschläge: 13 seitlich daneben, 10 zu weit weg; in 7 davon gibt der Roboter auf.
- **Vorschlag für die Live-Serie [O], nur auf Thomas' Go:** `--home-e3a gyro --bearing-head b1@0 --side-steps 12`, Dosen frei verteilt. Hauptmaß: am Tor ohne Hilfe. Dazu wird aus denselben Bildern nachgerechnet, wo sich der Roboter ohne b1 geglaubt hätte. Vorhersage: Seitenfehler der Pose am Tor im Median unter 6 cm und kleiner als ohne b1.

### Serie vd7: Greifsignal bei Gelb, zwei Dosen in der Ecke, falsche Tore (2026-12-25)

Drei von vier geplanten Läufen mit `--home-e3a gyro --bearing-head b1@0 --side-steps 12`, Dosen frei verteilt. Lauf 4 fiel aus, weil Blau und Grün nicht mehr zu sehen waren.

| Lauf | Ergebnis | Hauptgrund |
|---|---|---|
| 1, Rot nach A | am Tor ohne Hilfe, Lücke 5,5 cm | |
| 2, Gelb nach B | nicht am Tor, 4 Folgebefehle | Greifsignal fehlt, die Dose geht beim Drehen verloren und landet an der Bande |
| 3, Grün nach A | nicht am Tor, 4 Folgebefehle | Gelb lag seit Lauf 2 neben Grün in der Ecke, der Roboter schob beide hinein |

**Pose, nachgerechnet aus denselben Bildern** (Median / p90): ohne b1 Ort 5,9 / 17,0 cm, Seitenfehler am Tor 3,7 / 14,1 cm; mit b1 wie gefahren 5,1 / 19,2 und 3,3 / 14,7 cm. Die Vorhersage (Median unter 6 cm und kleiner als ohne b1) ist erfüllt, der Abstand ist aber klein, und der p90 war mit b1 nicht besser. Die Seitenprüfung kam nie zum Einsatz.

**Falsche Tore:** In Lauf 3 meldete der Encoder in der Ecke 61-mal Tor B, 32-mal davon war es gar nicht im Bild. Nach 5 unpassenden Sichtungen wurde das Filter unsicher und übernahm eine falsche; die Pose sprang um bis zu 1,1 m. Jetzt zweifelt es erst nach 8: grob verirrt in vd7 0,5 statt 7,3 % der Schritte, p90 des Ortes 12,1 statt 19,2 cm. In den 80 älteren Läufen und im Simulator ändert sich praktisch nichts. Das ist der neue Standard.

**Greifsignal:** Anteil der Bilder, in denen „Zieldose im Schieber“ gemeldet wird, wenn sie laut Deckenkamera dort ist (gespeicherte Läufe): Rot 92 %, Blau 76 %, Grün 53 %, Gelb 23 %, Gelb in Lauf 2 nur 5 %. In der Simulation sind es bei Gelb 46 %, die Szenen dort sind für Gelb also zu leicht. Nachspielen von Lauf 2 mit dem echten Programm (99 % gleiche Entscheidungen): Beim Drehen zum Tor rutscht die Dose im Schieber etwas zur Seite, und weil „leer“ gemeldet wird, dreht das Netz zurück oder setzt zurück.

Neu ist `live_fsm.py --capture-map` (Simulator-Spieler `_map`, Standard aus): Eine gegriffene Dose gilt auch dann als im Schieber, wenn das Pixel-Bit irgendeine Dose dort zeigt und die eigene Karte die Zieldose dort hat. Live-Bilder seit vc: Gelb 52 statt 32 %, Fehlmeldungen 2,4 statt 1,4 %, andere Farben unverändert. In Lauf 2 hätte das Netz den Griff in 64 statt 4 % der Bilder gemeldet bekommen und nie zurückgesetzt (vorher 18 von 82).

Simulator, 60 Szenen (Seeds 11, 17), b1 und Seitenprüfung an, ohne Hilfe; „schwach“ = nur 10 % der Meldungen kommen beim Tragen durch:

| | Signal normal | Signal schwach |
|---|---|---|
| bisher | 50 | 50 |
| Griff gemerkt, bis die Dose woanders gesehen wird | 23 | 22 |
| Karten-Regel | 49 | **55** |
| Karten-Regel und Gedächtnis von 4 Bildern | 51 | 51 |
| **eingebaut** (Karten-Regel, Zweifel nach 8) | 50 | **55** |

- **Verworfen:** den Griff länger merken. Eine herausgerutschte Dose fällt dann nicht mehr auf.
- **Nicht gesichert:** 55 gegen 50 sind 8 Szenen besser, 3 schlechter, p = 0,23. Das schwache Signal allein kostet im Simulator nichts; es erklärt Lauf 2 also vermutlich nicht vollständig. Die Regel ist eingebaut, weil sie im Simulator nicht schadet und im nachgespielten Lauf 2 die Rückzieher beseitigt.
- **Grenze:** Das Pixel-Bit kennt keine Farbe. Liegen zwei Dosen zusammen vor dem Schieber wie in Lauf 3, meldet die Regel häufiger fälschlich einen Griff (27 statt 6 % der Bilder ohne Zieldose).
- **Offen [O]:** Der Roboter merkt nicht, dass er feststeckt. In Lauf 3 drückte er rund 1000 Schritte in die Ecke, und die Folgebefehle wiederholten nur denselben Auftrag. Ein eigener Grund „steckt fest“ nach etwa 60 Schritten ohne Weg würde der Seite außen früher helfen.
- **Nächste Serie [O], nur auf Thomas' Go:** wie vd7, dazu `--capture-map`. Dosen, die in einer Ecke aneinanderliegen, vorher auseinanderziehen.

### Serie vd8: vier von vier am Tor (2026-12-25)

Wie vd7, dazu `--capture-map` und auf der Seite außen die Festfahr-Regel von ProveNet (60 Schritte im Umkreis von 8 cm → anhalten, loslassen, zur Mitte, neu greifen). Dosen frei verteilt, keine in einer Ecke.

| Lauf | Lücke | Folgebefehle | Ort cm, Median / p90 | Kopf meldet den Griff | nur die Karten-Regel |
|---|---|---|---|---|---|
| 1, Gelb nach A | 2,4 cm | 1 (Alarm) | 4,3 / 14,8 | 11 % | 34 Bilder |
| 2, Rot nach B | 8,7 cm | 0 | 5,1 / 14,6 | 90 % | 1 |
| 3, Grün nach A | 4,1 cm | 0 | 7,5 / 14,4 | 68 % | 8 |
| 4, Blau nach B | 7,3 cm | 1 (Alarm) | 4,7 / 10,1 | 88 % | 4 |

- Festfahr-Regel und Seitenprüfung kamen nicht zum Einsatz. Vier Läufe ohne Dosen in Ecken sind kein Beweis, dass die Fälle aus vd7 gelöst sind.
- **Beide Alarme waren unnötig** (19 cm / 5° und 7 cm / 5° daneben; gedacht ist er ab 20 cm / 25°), beide beim Tragen, wo die Dose oft das Tor verdeckt.
- **Alarm geändert:** Beim Tragen sind jetzt 6 statt 3 fehlende Tor-Sichtungen nötig. 87 gespeicherte Läufe mit Gyro-Pose nachgerechnet: beim Tragen war 1 von 10 Alarmen richtig, ohne Dose 6 von 7; mit der neuen Regel sind insgesamt 7 von 10 statt 7 von 17 richtig. Lange Strecken mit falscher Pose bemerkt der Alarm weiterhin selten (2 von 13).
- Simulator, 60 Szenen (Seeds 11, 17) mit Hilfe auf Nachfrage: 27 statt 39 Folgebefehle, 58 statt 57 am Tor, 41 statt 35 davon ganz ohne Hilfe.
- **Nächste Serie [O], nur auf Thomas' Go:** gleiche Schalter, 6 Läufe, Dosen frei verteilt, auch nah an der Bande. Hauptmaß: am Tor ohne Hilfe.

### Serie vd9: vier von fünf, und eine umgekippte Dose (2026-12-25)

Schalter wie vd8, HexaPush `8d12617`, Dosen frei verteilt. Vor Lauf 5 neu verteilt; Blau nach B wurde nicht gefahren, weil das Zurückstellen scheiterte.

| Lauf | Lücke | Folgebefehle | Ort cm, Median / p90 | Kopf meldet den Griff | nur die Karten-Regel |
|---|---|---|---|---|---|
| 1, Rot nach A | 4,0 cm | 0 | 4,1 / 7,2 | 83 % | 3 Bilder |
| 2, Grün nach B | 1,1 cm | 1 (STOP, er schob am Tor weiter) | 3,1 / 13,7 | 54 % | 10 |
| 3, Blau nach A | 5,0 cm | 0 | 7,6 / 17,2 | 83 % | 2 |
| 4, Gelb nach A | 1,2 cm | 0 | 5,6 / 9,6 | 26 % | 5 |
| 5, Rot nach B | **29,5 cm** | 4 | 4,8 / 19,8 | 32 % | 9 |

**Lauf 5: Die rote Dose ist umgekippt**, etwa bei Schritt 40, als der Roboter sie an der Bande drehte. Sie lag rund 800 der 847 Schritte auf der Seite (gespeicherte Roboterbilder). Der Lauf sagt deshalb nichts über das Schieben stehender Dosen.

- **Der Encoder kennt keine liegenden Dosen.** Im letzten `GRAB` lag Rot fünfmal gut sichtbar 40 bis 60 cm vor dem Roboter, gemeldet wurde „sichtbar“ mit 0,0 bis 0,4. Er drehte sich in diesem einen Befehl um 1940° nach links; insgesamt kamen 3080° zusammen, und das Kabel verdrillte sich.
- **Das falsche `held` kam nicht von `--capture-map`.** Vor den beiden STOPs (t79, t217) hielt die Regel in je 60 Schritten nur bei t38, t40 und t211, die Dose war dabei wirklich 5, 1 und 11 cm vom Schieber entfernt. `held` blieb stehen, weil die geschätzte Lage der liegenden Dose oft im Schieber lag (1 bis 8 statt 10 bis 18 cm).
- **Die Pose sprang um 74° und 110°**, obwohl der Gyro im ganzen Lauf auf etwa 6° stimmte. Nach 8 unpassenden Tor-Sichtungen machte das Filter auch die Richtung um 30° unsicher und übernahm dann eine falsche.

**Geändert (HexaPush `2e86c26`):**
- **Zweifel an der Richtung 15 statt 30°.** Lauf 5 nachgerechnet: Richtung p90 8 statt 17°, grob verirrt 3,7 statt 8,7 % der Schritte; alle anderen Läufe unverändert oder minimal besser. Preis: Eine wirklich falsche Richtung (115°) wird aus beiden Toren erst nach 17 statt 8 Bildern gefunden.
- **Suche mit Ende.** 540° in eine Richtung, ohne die Zieldose zu sehen: `GRAB` endet mit `not_found`, `TRANSPORT` mit `lost`. In den Läufen, die am Tor endeten, waren es höchstens rund 340°.
- **Kabel entdrillen** (Idee von Thomas): `live_fsm.py --cable-twist GRAD` (Verdrillung zu Laufbeginn, links positiv; Simulator-Spieler `_unwind`; Standard aus). Ab 90° Verdrillung dreht der Roboter beim Suchen und bei Drehungen ab 135° auf dem Heimweg andersherum. Solange die Zieldose auf der Karte steht, entscheidet das Netz allein. `/status` meldet `twist`, die Aufzeichnung `cmd_twist` und `cmd_unwinds`.

Simulator, 60 Szenen (Seeds 11, 17) mit Hilfe auf Nachfrage, alles drei zusammen:

| | bisher | neu |
|---|---|---|
| am Tor | 58 | 59 |
| am Tor ganz ohne Hilfe | 41 | 42 |
| am Tor und gut zu Hause | 37 | 36 |
| Verdrillung am Ende, Median / p90 | 349 / 1063° | **8 / 357°** |
| Schritte im Mittel | 160 | 155 |

Beim Ergebnis am Tor ist das kein Unterschied, es sollte nur nicht schaden. Umgekippte Dosen kommen im Simulator nicht vor.

- **Offen [O]:** Liegende Dosen erkennt ProveNet auf der Seite außen mit der Deckenkamera (Form statt nur Farbe), hält an und sagt Thomas Bescheid. Zum Einstellen legt Thomas je Farbe einmal eine Dose hin. Der Roboter selbst kann mit einer liegenden Dose nichts anfangen.
- **Offen [O]:** Drehen mit einer Dose direkt an der Bande kann sie umwerfen. Bisher ein Fall.
- Nächste Serie: siehe vd10 unten.

### Serie vd10: drei von drei, und ein verlorener Befehl (2026-12-25)

Nach dem Tausch des Servos vorne links, neuer Kalibrierung und geradem Kabel. Schalter wie vd9, dazu `--cable-twist` und die Umfall-Prüfung bei Ereignissen.

| Lauf | Abstand am Ende | Folgebefehle | Pose Median / p90 (cm) |
|---|---|---|---|
| 1, Blau nach B | 1,9 cm | 0 bis zum Tor, 1 auf dem Heimweg | 11,6 / 35,6 |
| 2, Rot nach B | 7,9 cm | 0 | 10,0 / 13,5 |
| 3, Grün nach A | 7,9 cm | 1 (STOP von außen, Dose an der Bande) | 8,5 / 14,2 |

**Lauf 1, Heimweg: Der Roboter lief rückwärts, obwohl „rechts drehen“ befohlen war**, etwa bei Schritt 63 bis 100, von x = +0,38 bis −0,66. Ursache ist die Übertragung, nicht das Netz oder die Pose. Der PC schickt beim Wechsel zwei Befehle ohne Trennzeichen (`DS`, dann `right`). Hier kamen sie in einem Paket an, der Server kannte `DSright` nicht und verwarf beides (Protokoll des Roboters, 22:44:52). Weil der PC denselben Gang nicht noch einmal sendet, blieb es dabei. Danach stimmte die Pose nicht mehr, daher `unreachable`.

- **Selten, aber nicht neu:** In 618 gespeicherten Läufen gibt es zwei weitere längere Fälle, in denen der Roboter statt zu drehen im alten Gang weiterlief (`1797356955`, `1798192552`, 10 und 13 Schritte). Dazu passt dieselbe Ursache, das Protokoll von damals ist aber nicht mehr geprüft. Im Protokoll vom 25.12. ist es 1 von 1136 Empfängen.
- **Auch ein Stopp kann so verloren gehen** (`DSTS`).
- **Behoben (Adeept_RaspClaws `be62695`):** Der Server zerlegt empfangene Daten in einzelne Befehle, alle Paare von Befehlen sind getestet. Clients brauchen keine Änderung. **Seit 25.12., 23:53 auf dem Roboter.** Zwei Abfragen in einem Paket werden dort beide beantwortet (ohne Bewegung geprüft). Alte Fassung in `/home/pi/backup_vor_be62695/`. Dazu meldet `/status` jetzt die ausgeführte Aktion `act` und den Gyro-Winkel `gyro` (HexaPush `111337e`), damit die Seite außen prüfen kann, ob der Roboter tut, was befohlen ist.

**Gang nach dem Servotausch** (je 8 Schritte, Median Gyro): links +17,3°, rechts −18,7°, vorwärts 3,44 cm und +1,0°, Linksbogen +4,75°, Rechtsbogen −5,4°. In vd7 bis vd9 waren es beim Drehen meist 13 bis 15°. Simulator, 60 Szenen mit den neuen Werten für Drehen und Vorwärts: 58 statt 59 am Tor, ohne Hilfe 42 wie bisher. Empfindlich sind die Bögen: um 3,2° nach links verschoben (angenommen, nicht gemessen) nur noch 53 am Tor und 33 ohne Hilfe. Die gemessenen Bögen liegen im bisherigen Bereich.

**Umgekippte Dosen** lassen sich aus der Form im Deckenbild nicht sicher erkennen (liegend zur Bildmitte sieht aus wie stehend, Gelb flackert). Statt eines automatischen Abbruchs schaut ProveNet bei `not_found`, `lost` und STOP auf einen gespeicherten Ausschnitt. In Lauf 3 erstmals benutzt: Grün stand.

- **Offen [O]:** Fremde Dosen werden mitgeschoben (Rot in Lauf 1, Gelb in Lauf 3 bis vor Tor A).
- **Nächste Serie [O], nur auf Thomas' Go:** Dosen frei verteilt, gleiche Schalter.

### Serie vd11: abgebrochen, beide Dosen an der Seitenbande (2026-12-25)

Zwei von vier geplanten Läufen, noch mit dem alten Server, Dosen frei verteilt. Keine Dose kam ans Tor, beide standen noch.

| Lauf | Ergebnis | Pose Median / p90 (cm) |
|---|---|---|
| 1, Gelb nach B | `GRAB` endet mit `not_found` (t156), Dose von y +0,29 bis +0,39 an die Bande geschoben | 6,6 / 12,6 |
| 2, Rot nach A | STOP von außen (t80), Dose von y −0,20 bis −0,33 an die Bande geschoben | 4,7 / 8,3 |

- **Gleiches Muster wie Grün in vd10, Lauf 3:** Der Roboter schiebt die Dose beim Greifen seitlich an die Bande und dreht dann davor hin und her, ohne sie wieder wegzubekommen. Drei der fünf Läufe vom Abend blieben so hängen. Pose und Übertragung waren hier in Ordnung.
- Die Suchgrenze (540°) hat in Lauf 1 zum ersten Mal live gegriffen, wie vorgesehen.
- **Offen [O], jetzt der wichtigste Punkt:** Dosen an der Seitenbande. Siehe nächster Abschnitt.

### Dosen an der Seitenbande: Ursachen und zwei Schalter (2026-12-26)

**Wie oft:** In den Live-Läufen seit dem 23.12. lag die Zieldose 44-mal an einer Seitenbande (|y| über 0,32) und der Roboter stand davor. Ohne Hilfe von außen war sie in 43 % der Fälle nach 30 Schritten wieder weg (|y| unter 0,28), in 59 % nach 60 Schritten, in 34 % nie ohne Hilfe (erst nach einem Befehl von außen, erst am Tor oder gar nicht bis zum Laufende).

**Das Netz selbst kann es:** Aus den echten Hängestellen gestartet und mit wahren Eingaben bekommt es die Dose im Zustands-Simulator in 94 % der Fälle innerhalb von 60 Schritten weg. Live bekommt es an der Bande zwei falsche Eingaben:

| gemessen an gespeicherten Läufen | bisher | neu |
|---|---|---|
| Richtung der Zieldose auf der Karte mehr als 20° falsch (14 bis 24 cm) | 43 % | 16 % (Richtungskopf b1) |
| „Wand nah“ gemeldet, wenn sie nah ist (unter 20 cm voraus) | 4 % | 89 % (eigene Karte) |
| „Wand nah“ gemeldet, wenn sie nicht nah ist, sperrt vorwärts und Bögen | 19 % | 9 % (eigene Karte) |

**Zwei neue Schalter in `live_fsm.py` (HexaPush `334b24d`), ohne Angabe bleibt alles wie bisher:**
- `--can-bearing` (braucht `--bearing-head`): Auch die Richtung der Dosen kommt aus b1, der Abstand weiter aus dem Encoder.
- `--wall-map` (braucht `--commands`): Das Bit „Wand nah“ kommt aus der eigenen Karte. Mit der Gyro-Pose gilt das immer: Sie meldet sich nie als ungültig, auch nicht, wenn sie unsicher ist (Hinweis von ProveNet). Die Sicherheitsschicht selbst (`apply_safety_shield_v1`) ist unverändert, sie bekommt aber eine andere Eingabe. Der formale Nachweis gilt damit nur relativ zur Pose. Stimmt die Pose nicht, ist auch das Bit falsch. Was das Bild gesagt hat, steht im Lauf als `cmd_wall_picture`.

**Wand-Signal je nach wahrem Fehler der Pose** (3864 Live-Schritte, Deckenkamera als Wahrheit; erkannt = Bande unter 20 cm voraus und gemeldet, falsch = gemeldet, aber nicht nah):

| Fehler der Pose | nahe Schritte | Bild erkannt / falsch | Karte erkannt / falsch | eins von beiden erkannt / falsch |
|---|---|---|---|---|
| bis 5 cm | 368 | 6 / 17 % | 96 / 3 % | 96 / 20 % |
| 5 bis 10 cm | 183 | 2 / 22 % | 85 / 8 % | 86 / 30 % |
| 10 bis 20 cm | 18 | 0 / 16 % | 17 / 20 % | 17 / 34 % |
| über 20 cm | 32 | 3 / 30 % | 72 / 20 % | 75 / 50 % |

Bei unsicherer Pose zusätzlich das Bild zu nehmen (Vorschlag von ProveNet) lohnt also nicht: Es erkennt fast keine Bande mehr, sperrt aber deutlich öfter grundlos. Ab 10 cm Fehler ist die Karte ein schwacher Schutz, das Bild war dort auch keiner. Läuft der Roboter dann gegen die 4,5 cm hohe Bande, fangen das nur der Stillstand-Wächter und die Deckenkamera ab. Geprüft wird nur geradeaus, seitliches Streifen in Bögen bleibt wie bisher ungeschützt.

**Simulator mit Kamerabildern**, alt gegen beide Schalter:

| | alt | neu | p |
|---|---|---|---|
| Zieldose an der Bande (48 Szenen), am Tor ohne Hilfe | 26 | **39** | 0,004 |
| dieselben, am Tor mit Hilfe | 43 | 45 | 0,69 |
| normale Aufstellungen (120 Szenen), am Tor ohne Hilfe | 71 | 71 | 1,0 |
| dieselben, am Tor mit Hilfe | 113 | 110 | 0,58 |

Nur `--can-bearing` an der Bande: 34 ohne Hilfe (p 0,13), der größere Teil kommt also von dort, einzeln ist er nicht gesichert.

- **Gegenprobe ohne klares Ergebnis:** Im Zustands-Simulator mit den aufgezeichneten Live-Fehlern ist die Dose nach 60 Schritten in 80 % der Fälle weg, mit den Fehlern der neuen Eingaben in 74 % (80 Starts). Er zeigt also keinen Gewinn. Er bildet das Hängenbleiben auch nicht so stark nach wie live (59 %), es fehlt dort vermutlich noch etwas. Ob die Schalter live helfen, kann nur eine Serie zeigen.
- **Verworfen:** feste Regeln beim Hängenbleiben. Drei Schritte zurück ist schlechter (62 statt 80 % nach 60 Schritten), zielen und vorwärts bringt nichts (81 %).
- **Live-Serie mit beiden Schaltern:** siehe vd12 unten. Bleiben Dosen weiter hängen, ist ein Nachtraining mit Bandenszenen und echten Eingabefehlern der nächste Vorschlag.

### Serie vd12: vier von vier, und ein falsches Wand-Signal hält den Roboter fest (2026-12-26)

Mit `--can-bearing` und `--wall-map` (HexaPush `334b24d`), sonst wie vd11.

| Lauf | Abstand am Ende | Folgebefehle | Schritte | Pose Median / p90 (cm) |
|---|---|---|---|---|
| 1, Gelb nach B | 2,4 cm | 3 | 512 | 8,5 / 22,1 |
| 2, Rot nach A | 8,8 cm | 0 | 96 | 5,3 / 14,3 |
| 3, Grün nach B (stand schon nah) | 3,8 cm | 0 | 66 | 6,0 / 8,2 |
| 4, Blau nach A | 0,6 cm | 0 | 117 | 4,6 / 10,1 |

**Lauf 1:** Gelb wurde wieder an die Bande geschoben, erst der dritte Anlauf hat die Dose geholt. Von Schritt 290 bis 391 kam der Roboter gar nicht voran:
- Er drehte 83-mal vor der Bande und rutschte dabei langsam rückwärts, von y +0,10 bis −0,04. Das Bewegungsmodell kennt beim Drehen keinen Weg, und ohne Tor im Bild fehlt jede Korrektur. Die eigene Pose blieb bei y +0,24, am Ende 28 cm daneben.
- **`--wall-map` meldete deshalb in 76 von 101 Schritten fälschlich „Wand nah“** und sperrte vorwärts. Das Bild meldete in dieser Zeit nichts. Ohne den Schalter wäre dort also nichts gesperrt gewesen. Geholfen hat erst die Pose von außen.

### Serie vd13 und die Pose an der Bande (2026-12-26)

Ohne `--wall-map`, mit `--can-bearing` (HexaPush `334b24d`), jede Dose zum fernen Tor. Danach Schluss für diesen Tag.

| Lauf | Ergebnis | Schritte | Pose Median / p90 (cm) |
|---|---|---|---|
| 1, Rot nach B | am Tor, 8,8 cm | 146 | 7,4 / 12,5 |
| b1, Grün nach A | am Tor, 10,0 cm | 107 | 3,5 / 8,0 |
| b2, Blau nach B | am Tor, 8,4 cm | 97 | 8,9 / 16,4 |
| b3, Gelb nach A | Stillstand (t165) an der kurzen Bande neben Tor A, beendet | 169 | 8,6 / 20,7 |

Die drei Erfolge brauchten keinen Folgebefehl. Dabei wurden wieder fremde Dosen mitgeschoben (Grün in den Eingang von B, Rot an die Stirnbande).

**Zwei verschiedene Ursachen für die falsche Pose vor einer Bande:**
1. **Wegrutschen beim Drehen (vd12 Lauf 1):** Vor einer Bande schiebt sich der Roboter bei jedem Dreh-Schritt im Mittel 3,3 mm zurück (1080 Abschnitte aus 88 Live-Läufen), frei auf dem Tisch 1 mm. Die Pose rechnete mit 0.
2. **Schräg gegen die kurze Bande drücken (vd13 b3):** Der Roboter stand fest, die Pose wanderte an der Bande entlang, von y −0,13 bis +0,01 statt −0,19.

**Abhilfe für 1: `--rail-pose`** (braucht `--can-bearing`, Standard aus, HexaPush `5e586b8`):
- Drehen vor einer Bande (näher als 26 cm) schiebt die Pose um 3,3 mm je Schritt zurück.
- Eine Dose kann nicht hinter der Bande stehen. Liegt eine gesehene Dose laut Karte mehr als 5 cm dahinter, wird die Position um den Rest korrigiert, die Blickrichtung bleibt beim Gyro.

| gespeicherte Läufe nachgerechnet | ohne | mit |
|---|---|---|
| Pose p90, alle 27 Läufe | 14,4 cm | 13,7 cm |
| Pose p90, vd12 Lauf 1 | 22,2 cm | 8,0 cm |
| „Wand nah“ falsch gemeldet | 9,3 % | 3,2 % |
| „Wand nah“ richtig erkannt | 83 % | 78 % |
| **nur vd13** (nicht zum Einstellen der 5 cm benutzt): Pose p90 | 16,0 cm | 15,9 cm |

- **Ehrlich eingeordnet:** Der große Gewinn kommt aus dem Lauf, der die Regel veranlasst hat. In vd13 hilft sie nicht, denn dort war es Ursache 2. In einem Lauf (`1798186132`) wird die Blickrichtung schlechter (p90 6 auf 12°), die Position besser (14,1 auf 8,8 cm).
- **Für 2 gibt es noch keine gute Lösung.** An der kurzen Bande kommt der Roboter seitlich nur auf etwa 15 % des angenommenen Wegs, die Pose rechnet mit 50 %. Den gemessenen Wert einzusetzen hilft vd13 b3 (20 auf 13 cm), macht aber `1798186132` schlechter (9 auf 13 cm) und bringt insgesamt nichts. Nicht übernommen.
- **Stillstand aus dem Bild, gemessen, nicht eingebaut:** Verglichen werden die mittleren 16 Zeilen der Fovea über drei Vorwärts- oder Bogenschritte bei ruhigem Kopf. In 21 älteren Läufen trennt das Stehen und Laufen mit 0,93 (1 = perfekt), in vd12 und vd13 mit 0,87. Unter der Schwelle 14 werden dort 65 % der Stillstände erkannt, bei 7 % falschen Treffern. Hält man die Pose nur dann an, wenn laut Karte auch eine Bande voraus ist (unter 26 cm), sinkt p90 in vd13 b3 von rund 20 auf 14 cm, und kein Lauf wird im p90 merklich schlechter. Über alle 27 Läufe ist der Gewinn klein (13,8 auf 13,4 cm). Nicht eingebaut, weil er bisher nur an einem Lauf hängt und 14 cm Fehler bleiben. Erst wenn der Hänger in der nächsten Serie wiederkommt, lohnt es sich.
  - **Korrektur 2026-12-26: Diese Zahlen klingen zu gut.** 191 der 274 Stillstände stammen aus einem einzigen Lauf (`1798186132`), alle liegen näher als 26 cm an einer Bande. Zählt man nur dort und lässt diesen Lauf weg (83 Stillstände aus 10 Läufen), trennt das Maß mit **0,82**, und die Schwelle 14 findet **45 %** bei 7 % falschen Treffern. Dreht sich der Roboter in den drei Schritten um mehr als 3°, findet sie nur noch rund ein Fünftel. Als Festfahr-Melder allein reicht das Bildmaß also nicht. Skript mit genauer Definition und Fallliste: `experiments/hexa_standstill/standstill_cases.py`.
  - **Besser mit ausgerichtetem Bild** (NetResearch `47636a7`, von HighLevel nachgerechnet): Das spätere Bild wird vor dem Vergleich seitlich um bis zu 16 Spalten verschoben (Spalten 8 bis 39), es zählt der kleinste Unterschied. Auf denselben 83 Stillständen trennt das mit **0,89** statt 0,82, je Lauf im Mittel 0,87 statt 0,70, und findet 59 statt 36 % bei 5 % Fehlalarm. Es ist das beste von fünf Maßen auf denselben Fällen, also eher zu gut. Für den `stuck`-Melder ein Zeichen von mehreren, Abnahme erst auf neuen Läufen mit vorher festgelegter Schwelle.
- **Simulator mit Kamerabildern (108 Szenen), beide anderen Schalter an, ohne gegen mit `--rail-pose`:** kein Schaden nachweisbar. Am Tor 100 gegen 105, ohne Hilfe 75 gegen 73 (Dose an der Bande 39 gegen 34 von 48, p 0,27; normale Aufstellungen 36 gegen 39 von 60). Das Wegrutschen beim Drehen kennt der Simulator nicht, den Gewinn live kann er also nicht zeigen.
- **Offen [O]:** Dosen werden beim Greifen weiter an die Bande geschoben. Nächste Serie mit `--can-bearing --wall-map --rail-pose` nur auf Thomas' Go.

### Die Bande im Simulator wie live, und `--rail-pose` darin geprüft (2026-12-26)

Frage von Thomas: Lässt sich das nicht auch in der Simulation prüfen? Dafür musste der Simulator an der Bande erst realistischer werden: `rail_live` in `sim/hexapush_sim.py`, im Prüfstand `--rail-live` (HexaPush `9b718c4`, Standard aus).

| Verhalten an der Bande | live | Simulator bisher | mit `--rail-live` |
|---|---|---|---|
| Drehen davor, Weg zurück je Schritt | 3,3 mm | 1,2 mm | 3,0 bis 3,3 mm |
| Weg entlang der Bande, 14 bis 17 cm davor (kurze / Seitenbande), Anteil des befohlenen | 0,37 / 0,58 | 0,57 / 0,68 | 0,25 bis 0,36 / 0,41 |

Der Simulator lässt den Roboter schon ab etwa 17,5 cm nicht mehr näher heran, live steht er oft bei 10 bis 14 cm.

**108 Szenen mit Kamerabildern** (48 mit der Zieldose an der Bande, 60 normale), alle mit `--rail-live`:

| Dose am Tor | alter Stand | `--can-bearing --wall-map` | dazu `--rail-pose` |
|---|---|---|---|
| ohne Hilfe, Dose an der Bande | 28 | 26 | **36** |
| ohne Hilfe, normal | 40 | 37 | 40 |
| ohne Hilfe, zusammen | 68 | 63 | **76** |
| mit Hilfe, zusammen | 100 | 101 | 105 |
| Eingriffe von außen | 62 | 62 | 45 |
| Pose, p90 der Läufe an der Bande | 8,7 cm | 11,5 cm | 7,8 cm |

- **`--rail-pose` gehört dazu:** gegen die beiden anderen Schalter allein p = 0,015 (19 Szenen besser, 6 schlechter).
- **Die beiden Schalter allein bringen hier nichts mehr.** Ihr Gewinn vom Vormittag (26 auf 39 an der Bande) kam aus einem Simulator ohne das Zurückrutschen. Mit ihm wird die Pose schlechter, wie live in vd12 Lauf 1.
- **Alle drei gegen den alten Stand: noch nicht gesichert** (68 auf 76, p = 0,27).
- **Eher günstig gerechnet:** Der Simulator rutscht mit genau den 3,3 mm zurück, die `--rail-pose` annimmt. Live schwankt das.

**Folge:** `--can-bearing` und `--wall-map` nur zusammen mit `--rail-pose` benutzen. Den Vergleich 48, 64 und 128 Pixel hat NetResearch auf Thomas' Wunsch als `res_v1` gestartet (dort im LOGBUCH).

### Serie vd14 mit allen drei Banden-Schaltern (2026-12-27)

`--can-bearing --wall-map --rail-pose`, Dosen frei verteilt, je zum fernen Tor, `--raw-dir` an. **Ohne Hilfe 2 von 4 am Tor, mit Hilfe 4 von 4.**

| Lauf | Aufgabe | Folgebefehle | Abstand | Pose p90 | Was war |
|---|---|---|---|---|---|
| 1798368952 | Rot→A | 0 | 3,3 cm | 3,1 cm | 97 s, sauber |
| 1798369077 | Grün→A | 2 | 6,1 cm | 11,5 cm | falsches `DONE`, danach falscher Alarm |
| 1798369445 | Blau→B | 0 | 1,3 cm | 9,3 cm | sauber |
| 1798369733 | Gelb→B | 1 | 5,8 cm | 17,1 cm | Griff nicht erkannt, `unreachable` |

- **Die Bande war diesmal nicht das Problem.** Kein Hänger. `--rail-pose` ändert nachgerechnet nichts (p90 12,4 gegen 12,6 cm). Ob die drei Schalter ins Profil gehören, zeigt die Serie also nicht. Falsch „Wand nah“ meldete die Karte 29-mal, das Bild hätte es 87-mal getan.
- **Gelb: Der Roboter hatte die Dose und merkte es nicht.** In 86 von 160 Schritten lag sie laut Deckenkamera im Schieber, der Schieber-Kopf (Schwelle 0,5) meldete es nie. Die eigene Pose war anfangs gut (2 bis 4 cm) und lief erst beim Herumschieben davon (22 cm in y). Der Pose-Fehler ist hier Folge, nicht Ursache.
- **Grün: falsches `DONE`.** Die Dose stand 14 cm neben der Mitte, laut eigener Karte 9 cm, erlaubt sind 9,5 cm.
- **Eigener Alarm:** wieder falsch (Pose 11 cm daneben). Seit dem Gyro sind es 5 Alarme in 33 Läufen, einer davon berechtigt.

**Griff erkennen über den gemessenen Abstand [V, noch nicht eingebaut].** Der Entfernungskopf des Encoders misst die Dose ohnehin in jedem Bild. 26 Läufe mit Gyro, Kopf geradeaus, Wahrheit aus der Deckenkamera:

| Dose im Schieber gemeldet | Rot | Grün | Blau | Gelb | falsch, Dose über 20 cm weg (Gelb) |
|---|---|---|---|---|---|
| Schieber-Kopf ≥ 0,5 | 89 % | 70 % | 93 % | **18 %** | 0,6 % |
| Pixel-Bit | 65 % | 68 % | 73 % | 43 % | 2,5 % |
| Abstand unter 16 cm | 79 % | 80 % | 97 % | **48 %** | 0,6 % |

- **Durchgespielt an allen 58 Greifphasen:** Zählt „Abstand unter 16 cm in 3 von 8 Schritten“ zusätzlich als Griff, hätte der Roboter ihn in 9 Phasen früher gemeldet und zusammen 230 Schritte gespart. In 8 davon war die Dose laut Deckenkamera wirklich da (höchstens 16 cm), in einer fehlt die Messung. In 1798369733 wäre es Schritt 64 gewesen statt des Abbruchs bei 184.
- **Einschränkung:** beste von vier Varianten auf denselben Läufen. Der Gewinn kommt fast nur von Gelb. Was der Roboter nach dem früheren Griff getan hätte, zeigt das Nachspielen nicht.
- **Vorschlag war:** kein neuer Dauerschalter, sondern Teil der Griff-Erkennung im Profil. Erst im Simulator prüfen, dann live.

**Ergebnis im Simulator (2026-12-27): nicht einbauen [V].** Gepaart, je 48 Szenen (Seeds 11 und 17, mit und ohne Schlupf), alle drei Banden-Schalter an. Bei „Gelb“ kommen nur 3 % der Griff-Meldungen durch, das ahmt den schwachen Schieber-Kopf nach.

| Regel gilt | Szenen | ohne Hilfe am Tor | p | mit Hilfe |
|---|---|---|---|---|
| beim Greifen und Schieben | Gelb | 32 → 28 | 0,48 | 46 → 46 |
| beim Greifen und Schieben | Fremddose 8 bis 11 cm neben der Zieldose | 28 → 27 | 1,0 | 45 → 45 |
| beim Greifen und Schieben | normal | 32 → 28 | 0,34 | 47 → 46 |
| nur beim Greifen | Gelb | 32 → 29 | 0,63 | 46 → 45 |
| überall, aber nicht für „am Tor angekommen“ | Gelb | 32 → **11** | < 0,001 | 46 → 46 |

- **Der Griff wird viel früher erkannt** (Gelb: Schritt 16 statt 35, im Median), und keine einzige Meldung der Regel war falsch. Ohne Hilfe ans Tor kommt der Roboter dadurch trotzdem nicht öfter. Mit der Regel ist häufiger ein falsches „fertig“ der erste Grund für Hilfe (12- statt 3-mal, nur beim Greifen 6-mal).
- **Grenze der Prüfung:** Im Simulator wird auch der schwach gemeldete Griff irgendwann erkannt. In 1798369733 geschah das live nie. Für genau diesen Fall sagt der Vergleich wenig. Die Varianten „nur beim Greifen“ und „nicht für angekommen“ sind nur mit Gelb geprüft.
- **Folge:** Die Schwäche bei Gelb gehört in den neuen Encoder (NetResearch misst Gelb im Schieber mit), nicht in eine weitere Regel.

---

## 10. Architektur-Review, Leitplanken & verbindlicher Fahrplan (2026-12-26) [E]

Architektur-Review am 2026-12-26 auf Basis von `vd1`–`vd13`, `command_stack.py`, `command_link.py`, `gyro_pose.py` und `res_v1`; von Thomas am 2026-12-26 freigegeben **[E]**.

**Befund:** Die Grundarchitektur (Sprachvertrag `order_v1` + autonome Skills + 50-Hz-Gyro + `arrival.py` + `rail_live`) stimmt. Drei schleichende Drifts werden ab sofort aktiv eingefangen:
1. **Deckenkamera-Babysitting („zu viel Außen-Gehirn“):** Externe Überwachung (`pose`-Nachschub, 8-cm-Festfahr-Watchdog, Tor-Stopps, `/crop`-Prüfung) verdeckt Lücken der Roboter-Autonomie und passt nicht zum Ziel „kleines LLM mit wenig Ressourcen, ohne Dauer-Deckenkamera“.
2. **Gyro als Kamera-Ersatz:** Bisher misst keine Komponente visuelle Eigenbewegung (`frame[t-1] → frame[t]`). Der Gyro ist ein wertvoller Fusions-Sensor, darf aber die Orientierung durch die Kamera nicht ersetzen.
3. **Schalter-Wildwuchs statt Stufe 4:** ~13 „Standard-aus“-Schalter in 3 Tagen erhöhen Wechselwirkungen (`--wall-map` ohne `--rail-pose` in `vd12`), während das eigentliche RL-Netz (`ppo_e6_s0`) seit 2026-12-22 eingefroren ist (nur Tore, kein `avoid`, kein `rail_live`).

### 10.1 Rollenverteilung [E]

| Rolle | Verantwortung |
|---|---|
| **Architektin & Reviewerin (antigravity)** | Hütet die fünf Leitplanken, gibt vor neuen Verträgen (`obs_v2`, VO/Gyro-Fusion), neuen Schaltern und Stufenübergängen das Architektur-Review. |
| **HighLevel** | Umsetzung auf Sprach-, Ausführer- und Stack-Ebene (`robot/language/`, `CommandStack`, Konsolidierung, interner `stuck`-Melder). Neue Schalter/Verträge laufen vorher kurz über das Architektur-Review. |
| **NetResearch** | Wahrnehmung, Trainings & wissenschaftliche Abnahmen (`res_v1`, visuelle Eigenbewegung, `obs_v2`-RL) mit Forecast-/LOGBUCH-Disziplin. |
| **ProveNet** | Hardware, Live-Tests & Deckenkamera-Messung (Oracle). Live-Serien weiter nur auf Thomas' Go; Auswertungen trennen „ohne Hilfe“ und „mit Hilfe“ strikt. |

### 10.2 Fünf verbindliche Architektur-Leitplanken [E]

1. **Kamera zuerst, Gyro als Fusion (kein Ersatz):** Visuelle Eigenbewegung (`Δyaw` + Stillstand aus `frame[t-1] → frame[t]` über raum-unabhängigen Bildversatz / optischen Fluss an Hintergrund, Banden und Dosen — kein Hintergrund-Auswendiglernen) wird eine explizite Komponente. Jede Orientierungs-Abnahme wird **mit und ohne Gyro** gemessen. **Pflichtregel für alle neuen Live-Läufe:** immer mit `--raw-dir` (ohne Rohbilder lassen sich weder VO/Stillstand noch andere Retina-Aufteilungen nachrechnen).
2. **Kein Decken-Babysitting (Balance LLM vs. Roboter):** Das LLM plant Aufgaben und sendet nur große Sprachbefehle (`GRAB`, `TRANSPORT`, `RELEASE`, `GO`, `FACE`, `ORIENT`). Festfahren, Stillstand und Selbst-Orientierung liegen **im Roboter**. Haupt-Abnahmemaß ist immer **„am Tor ohne Hilfe / ohne Decken-`pose`“**; die Deckenkamera bleibt Messgerät, nicht Dauer-GPS.
3. **Schalter-Stopp & Konsolidierung:** Keine neuen dauerhaften „Standard-aus“-Schalter ohne Architektur-Review. Experiment-Schalter werden zeitnah entweder ins eine Standard-Profil übernommen oder wieder entfernt.
4. **Stufe 4 (`obs_v2`) vor neuen Skript-Pflastern:** Fremddosen-Ausweichen, `avoid`, Banden-Befreiung (`rail_live`) und beliebige Zielpunkte (Ecken, neben Dosen) werden im **RL-Skill gelernt**, nicht als neue Sonderregeln in `CommandStack` nachgebaut. **`obs_v2` bleibt retina-unabhängig** (nur metrische/semantische Größen, keine Fovea-Bindung), damit ein späterer Encoder-/Retina-Wechsel das RL nicht entwertet.
5. **Echter Klein-LLM-Test:** Die Sprachschnittstelle wird früh mit einem **echten kleinen LLM** (nicht nur Claude) gegen `robot/language` geprüft, bevor Stufe 5/6 zementiert wird.

### 10.3 Verbindlicher Fahrplan (Schritte 0–5) [E]

| Schritt | Inhalt | Fertig, wenn | Zuständig |
|---|---|---|---|
| **0. Festzurren** ✅ | Rollen, 5 Leitplanken & Fahrplan in `wiki/20` + `HexaPush/STAND.md` verankern und per ACC mit allen Peers abstimmen | Alle Peers bestätigt (erledigt 2026-12-26) | Architektin |
| **1. `res_v1` (`(b)` bereit)** | `48×48` gleichmäßig (`u48`) steht als Format fest (`(a)` abgeschlossen: `u64`/`u96` verfehlt); konstante Umrechnung auf `vd14+vd15` bestanden → Arm C (`u48` + 592 Altläufe, ganzes Bild) freigeschaltet. Plan & Schwellen für `(b)` (35 Lern- vs. 12 Prüfläufe `vd14+vd15`, inkl. Gelb-`cip ≥ 2× v17s` & Torrichtung mit/ohne Dose) im Review freigegeben | Format- und Retina-Entscheidung im LOGBUCH + Review | NetResearch, Architektin |
| **2. Visuelle Eigenbewegung (`VO`)** | **2a (`TurnVO`, `NetResearch 07079f5`) LIVE ANGENOMMEN ✅:** ohne Gyro `3,0° / 8,5°` über 10 Schritte (Tabelle `8,4° / 25,1°`), `82 %` gültig, `0,57°` Median gegen Gyro (`picture_watch.py`, `4–5 ms`). **2b (Stillstand, `d5633d3`):** knapp nicht bestanden (`44,4 %` statt `45 %`, FA `2,4 %`, AUC `0,913`) → wird weiter mitgeschrieben, nicht im `stuck`-Melder | **2a ✅ erledigt**; 2b vorerst passiv | NetResearch, Architektin, HighLevel |
| **3. Konsolidierung & Autonomie** | **3a ✅:** Profil `robot_v1` (`HexaPush 115880b`, schrittidentisch, Sim-Brücke `73/108`) + `picture_watch.py` (`3c7da39`). Abstands-Griff `< 16 cm` im Sim nicht bestanden → verworfen. **3b ✅ (2026-12-28):** alter Ablauf entfernt (`HexaPush e928a02`, alter Stand unter Tag `pre-step3-legacy-cleanup`). **`robot_v2` ✅** (Faktor `1,27` auf `b1@0`-Torrichtung bei `held` + Sim-Fehlermodell `0,75`), **`robot_v3` ✅** (`48e8c09`, noch nicht live). Interner `stuck`-Melder gemessen und verworfen, stattdessen wird `no_progress_steps` mitgeschrieben. **Schritt 3 abgeschlossen (2026-12-28)** | Ein klares Standard-Profil, Altcode weg, interner `stuck`-Melder live belegt | HighLevel, Architektin (Review) |
| **4. Stufe 4 (`obs_v2`-RL)** | Retina-unabhängigen Vertrag `obs_v2` (beliebige Zielpunkte inkl. Ecken/Banden, `avoid`, Toleranz) festziehen und auf `sim_s1_v7 --rail-live` mit dem stabilen `VO/Gyro`-Rauschen trainieren (wartet **nicht** auf Retina-Wechsel `(b)`) | Abnahme auf neuen Zielen, signifikant weniger Fremddosen-Schaden, Banden-Befreiung gelernt | Architektin (Vertrag), NetResearch (Training) |
| **5. Klein-LLM-Test & Live ohne Hilfe** | Erst Trockentest (10 Aufgaben + 5 Fehlerfälle) mit einem echten kleinen LLM gegen `robot/language`, dann Live-Abnahme über `/command` + `/status` ohne Decken-`pose` | Kleines LLM steuert sicher; selbständige Live-Quote ohne Decken-Hilfe gemessen | HighLevel, ProveNet, Architektin (Review) |

---

## 11. Schalterliste für Schritt 3 (2026-12-26) [E: Review durch die Architektin am 2026-12-26]

Bestandsaufnahme von `robot/live_fsm.py` (HexaPush `db76af1`), am Code nichts geändert. Von **71 Optionen** haben **19 bei Läufen mit `--commands` keine Wirkung**. Grundlage: der Code, das Startskript von ProveNet und die Aufzeichnungen der letzten 45 Läufe.

| Gruppe | Anzahl | Optionen | Vorschlag |
|---|---|---|---|
| **A. In allen Serien gleich** | 22 | `full-stack`, `commands`, `rl-weights`, `encoder`, `cip-encoder`, `range-head`, `home-e3a`, `stack-look-head`, `stack-fix-pan`, `target-memory`, `pixel-target-color`, `release-steps`, `capture-learned`, `-learned-thr`, `-pixel-gate`, `-pixel-gate-colors`, `-head-needs-pixel`, `-head-votes`, `-pixel-strong`, `-pixel-strong-maxdist`, `-window`, `-votes` | **ins Profil** mit den heutigen Werten |
| **B. Belegt, in den letzten Serien an** | 3 | `bearing-head b1@0`, `side-steps 12`, `capture-map` | **ins Profil** (Belege unten) |
| **C. Banden-Schalter** | 3 | `can-bearing`, `wall-map`, `rail-pose` | **nach der Live-Serie entscheiden**, nur alle drei zusammen |
| **D. Eigener Alarm** | 1 | `lost-alarm` | **nicht ins Profil**, durch `stuck`-Melder und VO ersetzen (unten) |
| **E. Vergleich ohne Gyro** | 2 | `home-e3a-weights`, `home-e3a-yaw-var-scale` (nur für `home-e3a h1`) | bis Schritt 2 **behalten**: `h1` ist heute der einzige Vergleich ohne Gyro (Leitplanke 1). `pf` und `b1` als Posequelle entfernen |
| **F. Angaben je Lauf und Technik** | 21 | `task`, `command`, `command-port`, `command-wait`, `steps`, `home-steps`, `cable-twist`, `overhead`, `raw-dir`, `out-dir`, `gyro-log`, `gyro-still`, `dry-run`, `host`, `port`, `start-server`, `no-gui`, `dt`, `hold`, `head-dt`, `settle` | **bleiben**. `raw-dir` im Profil an |
| **G. Nur alter Ablauf** | 19 | `fsm-npz`, `home-npz`, `home-only`, `home-stack`, `home-check`, `home-overhead`, `home-without-capture`, `goal-guard`, `can-guard`, `expert`, `expert-cans`, `gru`, `mirror`, `nudge-steps`, `-colors`, `-wall-m`, `capture-creep`, `capture-done`, `no-timeout-capture` | **entfernen**, samt altem Ablauf. Vorher ein Git-Tag |

**Belege zu B und C** (Simulator mit Kamerabildern, am Tor ohne Hilfe):

| Schalter | Wirkung | gesichert? |
|---|---|---|
| `bearing-head` + `side-steps` | 79 → 97 von 120 | ja, p = 0,004 |
| `side-steps` allein, mit b1 | 92 → 97 von 120 | nein, p = 0,13; live in 2 von 25 Läufen eingegriffen |
| `capture-map` | 50 → 55 von 60 bei schwachem Signal | nein, p = 0,23; schadet im Simulator nicht, live oft gebraucht (bis 34 Schritte je Lauf) |
| `can-bearing` + `wall-map` + `rail-pose` | 68 → 76 von 108 | nein, p = 0,27; `rail-pose` gegen die beiden anderen allein p = 0,015 |

Bei `bearing-head` bleibt zu bedenken: `b1@0` hat die Abnahme von NetResearch bei starkem Raumrauschen nicht bestanden. Bringt `res_v1` einen neuen Encoder, muss dieser Punkt neu geprüft werden.

**Zu D, der eigene Alarm lohnt sich mit dem Gyro nicht mehr:** In den 29 Läufen mit Gyro-Pose schlug er 4-mal an, davon einmal zu Recht (37 cm daneben; die anderen 16, 18 und 9 cm bei höchstens 8°). In drei Läufen war die Pose in 9, 15 und 20 % der Schritte stark falsch (über 30 cm oder 45°), und er schwieg. Mit der Posequelle `h1` waren es in vd5 noch 4 von 5 berechtigt.

**Zwei Unterschiede zwischen Simulator und Roboter**, beim Zusammenlegen mit zu beheben:
1. Das Farb-Gate gilt live für Grün **und** Gelb, im Simulator nur für Gelb.
2. Den Fang über ein starkes Pixel-Bit (`capture-pixel-strong 8`, `-maxdist 1`) gibt es nur live.

**Umsetzung (erst nach der Live-Serie und dem Ergebnis von `res_v1`):**
1. **Ein Profil** in einer Datei, aus der `live_fsm.py`, `bench/sim_obstacle.py` und das Startskript lesen. Name und Version stehen in jeder Aufzeichnung.
2. **Prüfung:** Lauf mit Profil und Lauf mit den heutigen Schaltern entscheiden an gespeicherten Bildern in jedem Schritt gleich.
3. **Alten Ablauf entfernen**, in einem eigenen Commit. `robot/home_overhead.py` bleibt, `overhead_goto.py` braucht es. `can_guard.py` wird noch vom Simulator benutzt.
4. **`stuck`-Melder** einbauen. Der Decken-Watchdog läuft mit, bis der Melder live gezeigt hat, dass er die Fälle findet.

**Ergebnis des Reviews (antigravity, 2026-12-26) [E]:** Liste und Umsetzung sind freigegeben. Dazu gilt:
- `lost-alarm` kommt nicht ins Profil. Bis Schritt 2/3 bleibt er höchstens als Rückfall für `h1`.
- Der alte Ablauf (Gruppe G) wird nach einem Git-Tag entfernt. `home_overhead.py`, `can_guard.py` und die Sicherheitsschicht E0 bleiben unberührt.
- Der Simulator wird an den Roboter angeglichen. Dazu gehört einmalig eine Messung alt gegen Profil auf denselben 108 oder 120 Szenen, damit frühere Zahlen vergleichbar bleiben.
- `b1@0` steht im Profil ausdrücklich als vorläufig, bis `res_v1` entschieden ist.
- Bei `home-e3a h1` schaltet das Profil alles ab, was den Gyro braucht (z. B. `bearing-head`), statt mit einem Fehler abzubrechen.

**Stand der Umsetzung (2026-12-27):**
- **Profil `robot_v1` ist da** (HexaPush `profiles/robot_v1.json`): die Werte aus vd14, dazu Gruppe C. Vorläufig sind darin `bearing-head`, `can-bearing`, `wall-map` und `rail-pose`. `lost-alarm` fehlt wie beschlossen. `live_fsm.py` und `bench/sim_obstacle.py` lesen es mit `--profile robot_v1`. Die Aufzeichnung enthält den Namen und jeden abweichenden Wert.
- **Schrittidentisch geprüft:** `tools/live_replay.py` lässt `live_fsm.py` auf den Bildern eines echten Laufs laufen. Alte Schalter gegen Profil: in allen 649 Schritten der vier vd14-Läufe sind alle Felder gleich.
- **Dritter Unterschied zwischen Simulator und Roboter gefunden:** Der Simulator rechnete mit dem Schieber-Kopf `v17sfyc`, live läuft `v17s`. Das Profil nimmt für beide `v17s`.
- **Vergleichsbrücke gemessen:** bisheriger Simulator gegen Profil auf denselben 108 Szenen (Seeds 11 und 17): ohne Hilfe **76 → 73** (+10 −13, p = 0,68), mit Hilfe 105 → 102 (p = 0,25), Folgebefehle 45 → 56. Szenen an der Bande 36 → 30 (p = 0,07), normale 40 → 43, Gelb 17 → 13 von 20. Kein gesicherter Unterschied, der Roboter selbst hat sich nicht geändert. **Neue Vergleichszahl mit Profil: 73 von 108.** Ältere Zahlen nur untereinander vergleichen. Gelb bleibt im Simulator trotzdem leichter als live.
- **Drehung und Stillstand aus dem Bild werden mitgeschrieben** (HexaPush `3c7da39`, `robot/picture_watch.py`, Felder `cmd_watch_*`), bei jedem Lauf mit `--commands`. Nichts liest sie während des Laufs. Nachgespielt auf den vier vd14-Läufen: keine Entscheidung ändert sich, 6,5 ms je Schritt. Die Drehung weicht vom Gyro im Median um 0,5° je Schritt ab (p90 1,7°) und ist in 79 bis 90 % der Schritte verwertbar. Das Stillstand-Maß (Schwelle 7,4, vorher festgelegt) fand 9 von 11 Stillständen, alle von einer Stelle in einem Lauf, bei 1 von 187 falschen Meldungen. Das ist noch kein Nachweis, dafür braucht es neue Läufe.
- **Prüfpunkt für den neuen Encoder:** Bei Gelb und Grün zählt der Schieber-Kopf nur zusammen mit dem Pixel-Bit (`capture-head-needs-pixel`). Das ist bei Gelb im Schieber nur in 37 % der Schritte an (NetResearch, `results/hexa_cip_unseen.json`). Beim Schieben käme also auch ein perfekter Kopf nicht darüber. Bis dahin bleibt die Regel, sie verhindert Fehlgriffe 16 bis 26 cm vor der Dose.
- **Offen:** alten Ablauf entfernen (nach Git-Tag), `stuck`-Melder.

**Serie vd15, vor dem Start festgelegt (2026-12-27) [V]:** 8 Läufe mit Profil `robot_v1`, zwei Aufstellungen, mindestens 2-mal Gelb, einige Zieldosen nahe der Seitenbande, Rohbilder an, kein eigener Alarm. Start nur auf Thomas' Go.
- **Zweck:** Die Messungen aus dem Bild an neuen Läufen prüfen und neue Prüfläufe für den Encoder-Vergleich sammeln. Das Verhalten ist dasselbe wie in vd14.
- **Vorhersage:** ohne Hilfe 4 von 8 am Tor (3 bis 6), mit Hilfe mindestens 7. Drehung aus dem Bild in mindestens 75 % der Schritte verwertbar, Abweichung vom Gyro im Median höchstens 0,7° je Schritt.
- **Stillstand:** Schwelle 7,4 und die Abnahmeregeln von NetResearch (LOGBUCH, `98fed69`) bleiben unverändert. Kommen zu wenige Stillstände vor, gibt es kein Urteil.

**Serie vd15, Ergebnis (2026-12-27):** 8 Läufe, alle mit Profil `robot_v1`, Rohbildern und fehlerfreiem Mitschreiben.

| Vorhersage | Ergebnis | erfüllt |
|---|---|---|
| ohne Hilfe 4 von 8 (3 bis 6) | **2 von 8** | nein |
| mit Hilfe mindestens 7 | 6 von 8 | nein |
| Drehung aus dem Bild in mindestens 75 % der Schritte verwertbar | 82 % (je Lauf 78 bis 91 %) | ja |
| Abweichung vom Gyro höchstens 0,7° je Schritt (Median) | 0,57° | ja |
| Stillstand | zu wenige Fälle, kein Urteil | offen |

NetResearch hat die Drehung aus dem Bild (2a) nach seinen vorab festgelegten Regeln als Ersatz ohne Gyro angenommen (`07079f5`). Mit Gyro wird sie weiter nur mitgeschrieben.

- **„Fertig" neben dem Tor:** In vd14 und vd15 stand die Dose bei 5 von 14 Fertig-Meldungen neben dem Tor (10,7 bis 14,2 cm neben der Mitte, Grenze 10,5). Der Roboter glaubte sie jedes Mal weiter in der Mitte. Dreimal war es derselbe Lauf mit nur 2 bis 8 mm zu viel.
- **Kein „Fertig" vor dem Tor (Rot nach A):** Die Karte stimmte, aber der gemessene Abstand war 5 bis 13 cm zu groß. ProveNets Tor-STOP hat den Lauf nach 15 Schritten zu Recht beendet. Er zählt als „mit Hilfe".
- **Gelb:** In einem Lauf schob der Roboter die Dose rund 90 Schritte quer über den Tisch bis vor das Tor. Der Schieber-Kopf meldete sie dabei in 3 Schritten. Dafür ist der neue Encoder da.

**Ursache gefunden: Der Richtungskopf b1 meldet die Torrichtung zu klein, wenn eine Dose im Schieber ist (2026-12-27).** Wahr / gemeldet (NetResearch, `scripts/hexa_b1_factor.py`): mit Dose 1,27 (95 %: 1,18 bis 1,35) vor vd14 und 1,39 (1,22 bis 1,57) in vd14 und vd15, ohne Dose 1,08 und 1,04. Zuerst sah es nach einem Fehler der Nähe aus, weil er am Tor fast immer eine Dose hält.

- **Der Simulator hat diesen Fehler nicht** (dort 0,93 unter 30 cm). Seine 73 von 108 sind deshalb zu günstig. Mit künstlich eingesetztem Fehler (Faktor 0,75, nur mit Dose) fallen dieselben 108 Szenen ohne Hilfe auf **55** (+8 −26, p = 0,003), die Folgebefehle steigen von 56 auf 87. Das ist der **vierte Unterschied zwischen Simulator und Roboter**.
- **Vorschlag [O], nicht eingebaut:** Faktor 1,27 auf die Torrichtung, nur solange der Roboter eine Dose trägt (eigener Zustand `held`, nicht das flackernde Bit). Nachgerechnet mit der echten GyroPose: Seitenfehler beim „Fertig" in vd14 und vd15 im Median 3,8 → 3,0 cm, p90 6,3 → 5,0. Von den 5 falschen Meldungen würden 2 aufgehalten, von den 9 richtigen keine. In den älteren Läufen kein Gewinn (1,6 → 1,5 cm), dort würden 3 statt 1 von 16 richtigen aufgehalten.
- **Im Simulator gemessen (108 Szenen, ohne Hilfe):**

| Fehler eingesetzt | Korrektur 1,27 | ohne Hilfe | mit Hilfe | Folgebefehle |
|---|---|---|---|---|
| nein | nein (heute) | 73 | 102 | 56 |
| ja | nein | **55** | 101 | 87 |
| ja | ja | **69** | 101 | 68 |
| nein | ja | 77 | 104 | 49 |

  Mit Fehler bringt die Korrektur 55 → 69 (+26 −12, p = 0,03). Fehlt der Fehler, schadet sie nicht (73 → 77, p = 0,54). Der eingesetzte Fehler ist eine Annahme (Faktor 0,75, im wahren Bereich von NetResearch), live belegt ist der Gewinn damit nicht.
- **Vorbehalt:** Die Aufteilung nach „mit Dose / ohne Dose" entstand erst nach dem ersten Blick auf die Daten.
- **Strengere Seitengrenze statt Korrektur:** hilft kaum, weil die Pose falsch ist, nicht die Regel.
- **Prüfpunkte für den neuen Encoder (NetResearch hat sie eingetragen):** Torrichtung und Torabstand mit Dose im Schieber getrennt ausweisen, unter 30 cm gesondert.
- **Ergebnis des Reviews (antigravity, 2026-12-27) [E]:**
  - **Einbau als `robot_v2` freigegeben:** Faktor `1,27` auf die Torrichtung bei gesetztem `CommandStack.held`, fest im Profil (kein neuer CLI-Schalter), **strikt gekoppelt an `bearing_head == "b1@0"`** (fällt automatisch weg, sobald der neue Encoder aus `(b)` den Prüfpunkt „Torrichtung mit Dose“ besteht). Danach `vd16` (nur auf Thomas' Go) mit gleicher Vorhersageform.
  - **Simulator-Kalibrierung (`0,75` bei gehaltener Dose):** Ja, für `b1@0` fest im Simulator nachbilden (neue Vergleichsbasis `55` ohne / `69` mit Korrektur statt `73`), damit der vierte Sim/Live-Unterschied geschlossen ist.
  - **Schritt 3b freigegeben:** Nach Git-Tag den alten Ablauf (Gruppe G) wie in Abschnitt 11 beschlossen entfernen.

**Absichtlicher Stillstand für die Abnahme 2b:** Thomas hat den Läufen zugestimmt, Start jeweils nur auf sein Go bei ProveNet. Weg ohne Änderung am Roboter: blaue Dose im Schieber, 30 cm vor der langen Bande, Blick quer dazu, `TRANSPORT` zu dem Tor, auf das er zu blicken glaubt. Der erste Versuch neben Tor B (1798405713) ergab keinen Stillstand: Der Roboter sah das echte Tor und lieferte die Dose dort ab. Im Simulator tat er das nicht. Diese Läufe zählen nur für 2b. Der zweite Versuch an der langen Bande (1798406019) hatte zu viel Anlauf. Startet er mit der Dose schon an der Bande, klappt es: 1798406711 ergab nach ProveNets Zählung 6 Fenster, 1798407229 4 bis 5, 1798407541 keins (er drehte weg). Gewertet wird erst von NetResearch.

**Profil `robot_v2` ist da (HexaPush `7e135aa`, Freigabe antigravity, 2026-12-27):** wie `robot_v1`, dazu Faktor 1,27 auf die Torrichtung, solange der Roboter eine Dose trägt. Er gilt nur für den Kopf `b1@0`, ein neuer Kopf bekommt ihn nicht. Kein neuer Schalter.
- **Der Simulator hat den Live-Fehler jetzt fest eingebaut** (Faktor 0,75, solange wirklich eine Dose im Schieber ist, nicht nach dem Glauben des Roboters). **Neue Vergleichszahlen, ohne Hilfe: `robot_v1` 60 von 108, `robot_v2` 75 von 108** (+25 −10, p = 0,02). Mit Hilfe 102 → 103, Folgebefehle 82 → 59. Die Zahlen 73, 55 und 69 weiter oben stammen aus Vorversuchen, die 55 und 69 mit dem Fehler nach dem Glauben des Roboters. Nicht mit den neuen vergleichen.
- **Geprüft:** `robot_v1` entscheidet auf echten Bildern wie vorher (137 Schritte, alle Felder gleich). Im Lauf 1798399834 (Grün nach A) hält `robot_v2` die falsche Fertig-Meldung bei Schritt 51 zurück.

**Serie vd16, vor dem Start festgelegt (2026-12-27) [V]:** 8 Läufe mit Profil `robot_v2`, sonst Aufbau wie vd15 (zwei Aufstellungen, mindestens 2-mal Gelb, einige Zieldosen nahe der Seitenbande, Rohbilder an). Start nur auf Thomas' Go.
- **Zweck:** Hilft die Korrektur auch am echten Roboter?
- **Hauptmaß:** Seitenfehler beim „Fertig" am Tor. Vorhersage: Median höchstens 3,0 cm (vd14 und vd15 mit `robot_v1`: 3,8) und höchstens 1 Fertig-Meldung neben dem Tor (vorher 5 von 14).
- **Am Tor ohne Hilfe:** Vorhersage 4 von 8 (3 bis 6), mit Hilfe mindestens 7. Acht Läufe sind zu wenige, um `robot_v2` allein daran von `robot_v1` zu unterscheiden (vd15: 2 von 8).
- **Bekannte Grenze:** Gelb wird im Schieber weiter selten gemeldet, daran ändert `robot_v2` nichts.

**Serie vd16, Ergebnis (2026-12-27, 8 Läufe mit `robot_v2`, gemessen von ProveNet, Seitenfehler von HighLevel):**

| | Vorhersage | vd16 | vorher mit `robot_v1` |
|---|---|---|---|
| Seitenfehler beim „Fertig" am Tor (geglaubt gegen wahr), Median | höchstens 3,0 cm | **1,0 cm** (p90 2,0; größter 4,3; 9 Meldungen) ✅ | vd15 4,6 (p90 6,7), vd14 und vd15 zusammen 3,8 |
| „Fertig" neben dem Tor | höchstens 1 | **1 von 9** ✅ | 5 von 14 |
| Am Tor ohne Hilfe | 4 (3 bis 6) | **6 von 8** ✅ | vd15 2 von 8 |
| Mit Hilfe | mindestens 7 | 8 von 8 ✅ | vd15 6 von 8 |

- **Berichtigt am 2026-12-28: 1798413317 (Rot → A) ist gültig.** Zuerst galt der Lauf als ungültig, weil die Dose schon beim Start gelegen habe. Die Bilder der Roboterkamera zeigen sie aber bis Schritt 34 stehend. In Schritt 35 fiel sie um: Der Roboter hatte sie an der Seitenbande gegriffen (8,8 cm davor) und drehte sich mit ihr nach rechts, dabei drückte er sie gegen die Bande. Bildfolge: `HexaPush/data/fallcheck/vd16e_2_robot_camera_topple.png` (lokal). Die automatische Prüfung „steht" beim Start war richtig.
- **Danach rollte er die liegende Dose bis vor Tor A.** Er wechselte rund 20-mal zwischen Greifen und Schieben, verlor sie einmal (`FAILED lost`) und fing sie selbst wieder ein. Dann kamen ein Tor-STOP und ein Folgebefehl, der Lauf zählt also mit Hilfe. Er bleibt zugleich der Prüffall „Robustheit: liegende Dose" (ab Schritt 35). Nachspielen (`tools/live_replay.py`) zeigt nur, ob dieselben Bilder zu denselben Entscheidungen führen.
- **Wie sicher:** 6 von 8 gegen 2 von 8 ist ein gutes Zeichen, aber nicht gesichert (Fisher, zweiseitig p = 0,13). Die Aufstellungen waren nicht dieselben wie in vd15. Am deutlichsten ist der Seitenfehler, und genau dort setzt die Korrektur an.
- **Das eine falsche „Fertig" ist kein Messfehler mehr** (1798413064, Grün → B): Der Roboter wusste auf 0,2 cm genau, dass die Dose 15,5 cm neben der Mitte lag. Er schob die erlaubten 12 Schritte (`side-steps`), kam an der Bande neben der Platte nicht weiter und meldete danach trotzdem `DONE`. **Vorschlag [V]:** Sind die 12 Schritte verbraucht und die Dose liegt laut Karte noch daneben, meldet er `FAILED unreachable` statt `DONE`. Das Wort gibt es in der Sprache schon.
- **Gelb** kam 2-mal ohne Hilfe an, obwohl der Schieber-Kopf es nur in 15 % und 9 % der Schritte meldete. Die eigene Karte (`capture-map`) hat 30- und 41-mal ausgeholfen.
- **Fremde Dosen** werden weiter mitgeschoben: Gelb schob Rot in die Ecke bei A, und einmal landete Blau mit vor Tor B. Das bleibt Aufgabe von `obs_v2`.

**Liegende und rollende Dosen (2026-12-28).** Entscheidung von Thomas: keine Bestätigung vor dem Start, stattdessen sollen Erkennung und Umgang besser werden. Messung von HighLevel in vd16, Schritte mit der Zieldose wirklich im Schieber (Deckenkamera, Kopf geradeaus). Anteil, in dem der jeweilige Sinn sie dort meldet:

| Lauf | Schieber-Kopf (`v17s`) | Pixel-Bit | Positionskopf (näher als 18 cm, höchstens 5 cm seitlich) | Richtungsfehler zur Dose (Median) |
|---|---|---|---|---|
| **Rot, liegend ab Schritt 35** (1798413317, 103 Schritte, davon 6 noch stehend) | 22 % (nur liegend 20 %) | 11 % | 32 % | 12,9° |
| Rot, stehend (1798411492) | 100 % | 64 % | 98 % | 5,7° |
| Blau, stehend (2 Läufe) | 95 und 100 % | 73 und 97 % | 100 % | 3,4 und 6,4° |
| Grün, stehend (2 Läufe) | 51 und 38 % | 37 und 73 % | 70 und 88 % | 5,2 und 9,9° |
| **Gelb, stehend** (2 Läufe) | 15 und 11 % | 28 und 57 % | 48 und 41 % | 12,7 und 12,6° |

- **Es ist ein Problem der Wahrnehmung, nicht der Regeln.** Bei der liegenden Dose versagen alle drei Sinne zugleich. Eine neue Regel im Roboter hätte nichts, worauf sie sich stützen kann. Gemessen ist es an einem Lauf, in vd9 fiel derselbe Mangel schon auf.
- **Der Roboter hat die Dose selbst umgeworfen**, beim Drehen an der Seitenbande. Im Simulator kippte dort nie eine Dose (jetzt einstellbar, siehe unten). Dosen, die erst unterwegs umfallen, gehören deshalb mit in die Übungswelt, nicht nur solche, die schon beim Start liegen. Besser noch lernt das Netz, sich mit einer Dose an der Bande nicht auf der Stelle zu drehen.
- **Gelb stehend ist fast genauso schlecht** und kommt viel häufiger vor. Neue Trainingsbilder sollten beides abdecken.
- **Vorschlag [V]:** (1) NetResearch lernt liegende und rollende Dosen im Simulator mit, live wird nur geprüft. (2) In die Übungswelt für `obs_v2` kommen eine Dose, die wegrollt, und ein Schieber-Signal, das so oft ausfällt wie hier. Das Netz soll das Nachfassen lernen. (3) Keine neue Regel im Roboter. Ist die Dose verloren, bleibt es bei `FAILED lost` und bis zu zwei neuen Greifversuchen.

**Schritt 3b ist fertig (HexaPush `e928a02`, 2026-12-28).** Der alte Ablauf ohne Kommandos ist weg, mit 19 Schaltern; `live_fsm.py` hat 793 statt 1300 Zeilen und läuft nur noch mit einem Profil. Der alte Stand liegt unter dem Git-Tag `pre-step3-legacy-cleanup`.
- **Geprüft:** Zwei Läufe aus vd16 nachgespielt (189 und 148 Schritte), alt und neu entscheiden gleich. ProveNet hat dasselbe mit einem dritten Lauf bestätigt (74 Schritte). 54 Simulator-Szenen verlaufen gleich. Alle Tests sind grün.

**Profil `robot_v3` ist da (HexaPush `48e8c09`, Freigabe antigravity, 2026-12-28), noch nicht live gefahren:** wie `robot_v2`, dazu eine Änderung. Sind die 12 Seitenschritte verbraucht und die Dose liegt laut eigener Karte mehr als 10,5 cm neben der Mitte der Torplatte, meldet er `FAILED unreachable` statt `DONE`. Kein neuer Schalter.
- **Am echten Fall geprüft:** 1798413064 nachgespielt, `robot_v3` meldet in Schritt 90 `FAILED unreachable`, wo `robot_v2` fälschlich `DONE` sagte.
- **Im Simulator:** 108 Szenen, alle Verläufe gleich wie mit `robot_v2` (ohne Hilfe 75, mit Hilfe 103). Die Änderung schadet dort also nicht. Einen Nutzen zeigt der Simulator aber auch nicht, die neue Meldung kam in keiner Szene vor.

**Liegende Dosen im Simulator (HexaPush `692293e`, HighLevel, 2026-12-28).** Zwei Werte in `Randomization`, beide sonst 0; dann sind Physik und Bilder bitgleich mit vorher (570 Schritte verglichen):
- **`can_lying_p`:** Anteil der Dosen, die beim Start liegen, zufällig gedreht. Gilt auch in den Prüfstand-Szenen und in `RLPushEnv`.
- **`can_topple_p`:** Wahrscheinlichkeit je Drehschritt, dass die Dose im Schieber umkippt, wenn ihre Mitte höchstens 7,5 cm von der Bande entfernt ist. Von selbst kippt im Simulator auch in der nachgestellten Lage keine (0 von 40 Versuchen), deshalb wird es gewürfelt. In echt sind drei Fälle bekannt (1798377444, 1798197799, 1798413317), alle genau in dieser Lage, bei 1105 solchen Drehschritten in 516 Läufen. Das ist eine Untergrenze von rund 0,3 % je Schritt, denn nicht jeder Sturz ist bekannt.
- **`gt_can_lying`:** Etikett je Schritt und Dose (Achse mehr als 45° geneigt), auch in den Aufnahmen von `sim/generate.py` (`--can-lying-p`, `--can-topple-p`).
- **An den drei echten Läufen eingestellt:** Nach einem Vorwärtsschritt liegt die Dose im Mittel 14,0 cm vor dem Roboter (echt 14,4). Ohne Berührung bleibt sie wie in echt fast still. **Grenzen:** Sie bewegt sich je Schritt mehr als in echt (rund 2,9 statt 1,3 cm), und in echt liegt sie häufiger weiter vorn (90 % unter 19,5 cm, im Simulator unter 15). Quer liegende Dosen berühren die Drähte des Schiebers im Simulator nicht, sonst blieben sie vor deren Spitzen hängen.
- **Erkennung, Stand NetResearch (`2fd262d`):** In allen drei Läufen zusammen meldet der Schieber-Kopf die liegende rote Dose nur in 19 % von 183 Schritten. Andere Farben sind liegend noch nicht gemessen.
- **Es fehlt vor allem die Sicht (NetResearch `473dad5`, `af16f05`, 2026-12-28).** Bei waagerechtem Kopf liegt eine umgekippte Dose im Schieber großteils unter dem Bildrand; in 43 der 183 Live-Schritte (23 %) ist praktisch nichts von ihr zu sehen. Im Simulator (400 Szenen, heutige Netze, kein neues Training) meldet `v17s` die liegende Dose waagerecht in 15,8 %, mit 9,93° gesenktem Kopf in **75,8 %**, stehende Dosen in 98,8 und 96,5 %, ohne Dose nie. Der Positionskopf taugt bei gesenktem Kopf nicht für die Schiebertasche (stehend 28 statt 92,5 %). Live ist das nicht gemessen, und für Gelb darf man es nicht übertragen (im Simulator viel zu leicht).
- **Entscheidung antigravity [E]:** `obs_v2` bleibt bei 46 Werten und 7 Fahraktionen, das Netz kann den Kopf also nicht senken. Zuerst (b), dann Training mit liegenden Dosen bei waagerechtem Kopf. Bleibt das klar unter den 76 %, kommt der Blick nach unten in einer späteren Fassung dazu, vorher mit einer kleinen Live-Messung auf Thomas' Go.

**Interner `stuck`-Melder: gemessen, in zwei Formen durchgefallen, nicht auf `main` (HighLevel, 2026-12-28) [O: Review].** Regel: Ein Befehl (`GRAB`, `TRANSPORT`, `GO`) hat den Roboter N Schritte lang nicht um mindestens 5 cm näher an Dose oder Ziel gebracht als je zuvor. Beim Tragen und Laufen zählt die eigene Karte, beim Greifen der gemessene Abstand zur Dose. Glaubt er beim Drücken gegen die Bande zu laufen, wird der beste Abstand trotzdem bald nicht mehr besser.
- **87 echte Läufe, N = 60:** 41 von 75 gescheiterten Befehlen erkannt, 8 Fehlalarme bei 265 erfüllten. Eine reine Zeitgrenze von 100 Schritten: 41 und 10. Mit der wahren Lage aus der Deckenkamera statt der eigenen: 42 und 7, das eigene Maß ist also gut genug. N ist an denselben Läufen gewählt. Von den 22 Läufen mit `robot_v1` und `robot_v2` steckten nur wenige lange fest.
- **Simulator, N = 60, `FAILED stuck` beendet den Befehl (Szenen 11 und 17):** ohne Hilfe 75 → 74 von 108, mit Hilfe 103 → 103.
- **Neue Szenen (13 und 19), Melder nur mitgeschrieben:** deutlich schlechter.

| N | hätte Läufe unterbrochen, die allein ankamen (Szenen 13, 19) | alle 216 Szenen | schlägt an in Läufen, die Hilfe brauchten oder scheiterten (216 Szenen) |
|---|---|---|---|
| 40 | 16 von 55 | 23 von 130 | 33 von 86 |
| 60 | 8 von 55 | 9 von 130 | 20 von 86 |
| 80 | 6 von 55 | 7 von 130 | 13 von 86 |
| 100 | 2 von 55 | 3 von 130 | 8 von 86 |

- **Folge:** Keine Grenze trennt gut genug, um den Befehl einfach abzubrechen. Im Simulator befreit sich der Roboter beim Tragen oft nach 50 bis 100 Schritten von selbst.
- **Vorschlag [V]:** `FAILED stuck` fragt nur. Kommt in der Wartezeit keine Antwort von außen, macht er mit demselben Befehl weiter (so ähnlich wie bei `pose_unknown`). Ohne Hilfe geht dann kein Lauf verloren, und ein kleines LLM erfährt es früh. Je Befehl höchstens eine solche Frage.
- **Ergebnis dieses Vorschlags (N = 60, dieselben 216 Szenen, Bedingungen vorher mit antigravity festgelegt): nicht bestanden.** Gefragt wird in 29 Szenen, die übrigen 187 verlaufen gleich.

| | allein am Tor | am Tor | Befehle von außen | Schritte im Mittel | Schritte in den 29 Szenen |
|---|---|---|---|---|---|
| `robot_v3` | 130 | 204 | 138 | 174 | 289 |
| fragt, niemand antwortet | 128 (+3 −5) | 205 | 141 | 176 | 300 |
| fragt, Helfer antwortet | 121 (+0 −9) | 202 (+2 −4) | 157 | 171 | 266 |

  - **Ohne Antwort** war verlangt, dass keine Szene verloren geht. 128 statt 130 ist im Bereich des Zufalls (p = 0,73), denn schon ein Schritt Stehen ändert den weiteren Verlauf. Belegt ist „kostet nichts" damit aber nicht.
  - **Mit Antwort** war ein klarer Gewinn verlangt. Die betroffenen Läufe werden etwas kürzer, es kommen aber nicht mehr an, und es braucht mehr Befehle.
  - **Deutung (nicht eigens geprüft):** Der Helfer schickt Pose und denselben Auftrag noch einmal. Das hilft, wenn der Roboter sich verirrt hat, nicht aber, wenn er beim Schieben nicht vorankommt. Das wäre Aufgabe von `obs_v2`. Andere Antworten (loslassen und neu greifen) sind nicht geprüft.
- **Neuer Vorschlag [V]:** Kein Anhalten. Die Zahl „seit so vielen Schritten nicht näher" nur mitschreiben und in `/status` zeigen, ohne Einfluss auf das Verhalten. So lässt sie sich in den nächsten Serien mit dem Decken-Watchdog vergleichen. Der Zweig `stuck` bleibt lokal liegen.
- **Angenommen von antigravity [E] und eingebaut (HexaPush `2df6135`):** `no_progress_steps` in `/status`, `cmd_no_progress_steps` je Schritt in der Aufzeichnung. Kein neuer Grund `stuck` in der Sprache, kein `robot_v4`. Geprüft: Zwei echte Läufe nachgespielt (148 und 338 Schritte) und 54 Simulator-Szenen, alle Entscheidungen wie vorher. **Damit ist Schritt 3 abgeschlossen.** Der Decken-Watchdog bleibt an, bis `obs_v2` und Live-Daten ihn überflüssig machen.

**Abnahme 2b (Stillstand aus dem Bild), gerechnet von NetResearch (`d5633d3`): knapp nicht bestanden.** 27 Stillstände aus 6 Läufen, 292 Fenster mit Fahrt, Regeln unverändert (`98fed69`).

| Maß | gefunden (verlangt 45 %) | Fehlalarm (erlaubt 8 %) | Trennung |
|---|---|---|---|
| ausgerichtet, Schwelle 7,4 | 12 von 27 = 44,4 % | 2,4 % | 0,913 |
| HighLevels Maß, Schwelle 14 | 6 von 27 = 22,2 % | 3,8 % | 0,836 |

- Es fehlt ein einziger Fall, die Regel wird nicht nachträglich gelockert. Von den 14 herbeigeführten Stillständen fand das Maß nur 2, von den 13 von selbst entstandenen 10 (12 davon aus einem Lauf).
- **Folge:** Das Zeichen kommt nicht in den internen `stuck`-Melder, es wird weiter nur mitgeschrieben. Der Melder muss vorerst ohne es auskommen. Keine weiteren Festlauf-Läufe dafür, normale Serien sammeln von selbst Fälle.
- **Einschränkung:** Alle herbeigeführten Stillstände liegen an der langen Bande, fast alle bei x = 0.

---

## 12. Vertrag `obs_v2` — allgemeiner RL-Skill für Stufe 4 (2026-12-27) [E: konsolidiert in §12.7]

Entwurf der Architektin (`antigravity`) für **Schritt 4** des Fahrplans (§10.3). Noch **keine Code-Änderung in `HexaPush` und kein Training** — zuerst Gegenprüfung durch **HighLevel** (`CommandStack` / `order_v1`) und **NetResearch** (Wahrnehmungs-Realismus: Fehler, Ausfälle, Verzug).

### 12.1 Geltungsbereich & Architektur-Prinzipien

- **Zuständigkeit des Skills:** Ein gemeinsamer, gelernter RL-Skill über `E0` (`safety_v2.8`) ersetzt das bisherige `obs_v1` (`ppo_e6_s0`) **und** das Skript-Fallback `push_point` (`_route + E2 + E1`):
  - Deckt **`GRAB`** (mit oder ohne Folgeziel `hint_xy`) **und jedes `TRANSPORT`** (Tore A/B, Ecken, Banden, freie Feldpunkte, neben/zwischen anderen Dosen) ab.
  - **`GO`, `RELEASE`, `FACE`, `LOOK`, `ORIENT`**, aktive Kopfschwenks (`LOOK_LEFT/RIGHT/HOME`), Kabel-Entdrillen und die Abbruch-/Erfolgsprüfung (`_judge`, `GoalRange`, `_beside`, `_is_lost`, künftiger `stuck`-Melder) bleiben klar getrennt in `CommandStack` / `RLPushStack`.
- **Strikt retina-unabhängig (Pflichtregel aus Schritt 1 / Leitplanke 4):** `obs_v2` nimmt **keine Rohpixel, keine Fovea-/Peripherie-Indizes, keine Encoder-Latents und keine farb-spezifischen Sonderfälle** entgegen — ausschließlich metrische/semantische Größen aus `E3aState`, `CaptureState` und `Order` (`order_v1`). Ein späterer Wechsel von `r48` auf `u48` oder neuer Köpfe entwertet kein trainiertes `obs_v2`-Netz.
- **Aktionsraum & Sicherheitsschicht unverändert:** 7 Fahraktionen (`0=STOP, 1=FWD, 2=BWD, 3=TL, 4=TR, 5=AL, 6=AR`), maskiert durch `legal_action_mask(safety_bits)` und geschützt durch `apply_safety_shield_v1` (`E0`) direkt im Trainings-`step()`.
- **Checkpoints & Laufzeit:** Selbstbeschreibende Checkpoints (`.pt` + reines NumPy `.npz` für `ProveNet/.venv`, kein `torch` im Live-Prozess, `< 0,5 ms/Schritt`) mit `obs_version = "obs_v2"` und `obs_dim = 44`; `obs_v1` bleibt während der Übergangsphase parallel ladbar.

### 12.2 Beobachtungsvektor `obs_v2` (44 `float32`, rein egozentrisch, skaliert ~`[-1, 1]`)

Gegenüber `obs_v1` (36 Werte) kommen genau **+8 gezielte Werte** hinzu — jedes neue Feld bildet direkt einen offenen Punkt aus `order_v1` oder den Live-Serien `vd7`–`vd13` ab:

| Index | Anz. | Block | Felder & Skalierung | Neu ggü. `obs_v1` / Zweck |
|---|---:|---|---|---|
| `[0:7]` | 7 | **Zieldose** (Roboter-Frame) | `dx/1.0, dy/1.0, r/1.5, sin(b), cos(b), known, age/60` | unverändert bewährt (`dx, dy` clip `±1,6`, `r/1.5` clip `[0, 1.5]`) |
| `[7:15]` | 8 | **Zielpunkt & Modus** (`order_v1`) | `gx/1.5, gy/1.5, gr/1.8, sin(gb), cos(gb), has_target, is_transport, tol_m/0.25` | **+3:** `has_target` (`0` bei reinem `GRAB` ohne `hint_xy`, dann `gx..cos(gb)=0`), `is_transport` (`0=GRAB, 1=TRANSPORT`), `tol_norm` (clip `[0, 1.5]`, z. B. `0,20` für 5-cm-Tor/Ecke vs. `0,80` für `near` 20 cm) |
| `[15:30]` | 15 | **3 Fremddosen** (nach Abstand sortiert, unbekannt zuletzt) | je 5: `dx/1.0, dy/1.0, known, age/60, is_avoid` | **+3 (1 je Fremddose):** `is_avoid = 1.0`, wenn Dose `k ∈ Order.avoid`, sonst `0.0` — schaltet `avoid` aus `order_v1` erstmals im Skill scharf |
| `[30:35]` | 5 | **Banden-Geometrie** (egozentrisch) | `ray_wall_dists(pose)` (`front, back, left, right` in m, clip `[0, 1.6]`), `can_wall_clear` | **+1:** `can_wall_clear = clip(min(TABLE_X - |cx|, TABLE_Y - |cy|) / 0.40, 0, 1)` (`0,5` wenn unbekannt/ungültig) — meldet explizit, wenn die Zieldose an einer Bande klemmt |
| `[35:41]` | 6 | **Greifer & Unsicherheit** | `cip_target, cip_any, held_flag, sigma_pos/0.30, sigma_yaw_rad/1.0, since_fix/40` | **+1:** `held_flag = 1.0`, wenn `CommandStack.held == tc` (trennt flackerndes Roh-Bit `cip_target` — bei Gelb ~77 % Ausfall — vom stabilen Haltezustand; echtes Verlieren bleibt über `[0:7]` + `cip_target=0` sichtbar) |
| `[41:44]` | 3 | **Vorherige Fahraktion** | `prev_v, prev_w, prev_is_arc` | unverändert (`0..6`) |

**Übergabe aus `CommandStack`:** `CommandStack._run()` ruft den RL-Skill künftig für `o.action in ("GRAB", "TRANSPORT")` (nicht mehr nur `o.goal.anchor.cls == "goal"`) mit `(o.action, o.can, target_xy, o.tol_m, o.avoid, held=(self.held == o.can))` auf, wobei bei `GRAB` `target_xy = o.hint_xy` (`has_target = o.hint_xy is not None`) gilt.

### 12.3 Trainingsumgebung, Rauschmodell & Aufgabenverteilung (`RLPushEnvV2`)

1. **Physik:** Zwingend `sim_s1_v7` mit **`rail_live=True`** (`HexaPush 9b718c4`: ~3,3 mm Zurückrutschen beim Drehen an der Bande, realistischer Seiten-Schlupf entlang kurzer/langer Banden) **plus** `--real-slip`-Domain-Randomisierung.
2. **Realistisches Rauschmodell (`E3aNoiseParamsV2` — Kalibrierung durch NetResearch):**
   - Statt des alten `H8all-s1`-Rauschens (`v2`/`stress` mit 23–130°-Giersprüngen) trainiert jede Episode auf einer **Mischung zweier real gemessener Profile** (aus `vd6`–`vd14`):
     - **70 % Gyro+VO-Nominal:** kleine Gierdrift (`~2–4°` Median / `~8–12°` p90), Positionsdrift (`~5–8 cm` / `~14–18 cm`, inkl. Bandendrift), realistischer Dosen-Richtungsfehler, asymmetrischer `cip`-Ausfall (wie mit `capture_map`), **1-Schritt-Verzug** zwischen Aktion und Bild/Pose-Update sowie realistische `held_flag`-Simulation (exakte `_is_lost`-Logik aus `CommandStack`, damit das Netz `held_flag` nicht blind glaubt!).
     - **30 % Ohne-Gyro / VO-Stress:** größeres Gier-Rauschen entsprechend `TurnVO` allein (`~2,6° / 7,6°` über 10 Schritte) und häufigere Banden-/Fehlsichtungen, damit der Skill auch **ohne Gyro** stabil läuft (Leitplanke 1).
3. **Aufgaben-Mix je Episode:**
   - **25 % Tor A/B (`GRAB + TRANSPORT`)** — klassische Aufgabe, offen und bandennah, `tol_m = 0,05–0,10 m`.
   - **25 % Zieldose an der Bande (`GRAB + TRANSPORT`)** — Start der Zieldose 4–10 cm vor Seiten- oder Stirnbande (trainiert direkt das Wegziehen statt Festdrücken wie in `vd10`–`vd13`).
   - **25 % Allgemeine Zielpunkte (`GRAB + TRANSPORT`)** — zufällige gültige Tischziele: Ecken (`tol_m = 0,05`), an Banden (`0,05–0,10`), freie Feldpunkte (`0,05–0,10`), neben/zwischen anderen Dosen (`0,08–0,15`).
   - **15 % Reines `GRAB`** (halb `has_target=0`, halb mit `hint_xy`).
   - **10 % Korridor / erzwungenes `avoid`** (eine Fremddose gezielt nahe der direkten Linie mit `is_avoid=1.0`); zusätzlich wird `is_avoid=1.0` in den übrigen Episoden zufällig (`p ≈ 0,35`) auf einer nahen Fremddose aktiviert.
4. **Belohnungsvertrag (`RewardParamsV2`, basierend auf `PPO E6`-Lehren):**
   - `progress_scale = 6.0` (je Meter Annäherung Zieldose → `target_xy` im Modus `TRANSPORT`; `0` bei `GRAB` ohne `hint_xy`), `approach_scale = 0.6`, `capture_bonus = +1.0` (`+4.0` Abschlussbonus bei reinem `GRAB`, wenn 2 Schritte sauber gehalten und nicht gegen Bande gedrückt), `drop_penalty = -0.3`.
   - `rail_pin_penalty = -0.15` je Schritt, wenn die Zieldose beim `GRAB` innerhalb 10 cm einer Bande noch näher an die Bande geschoben wird.
   - `reached_bonus = +8.0` bei `||can_xy - target_xy|| <= tol_m` (bei Toren gestuft: `+4.0` unter `0,25 m`, `+6.0` innerhalb `tol_m = 0,10 m` und seitlich `|y| <= 0,095 m`).
   - `foreign_move_penalty = -6.0` je Meter Bewegung einer normalen Fremddose (`PPO E6`-Optimum); **`avoid_move_penalty = -15.0`** je Meter Bewegung einer `is_avoid`-Dose plus `avoid_clearance_penalty = -0.05` je Schritt unter `0,18 m` Mittenabstand.
   - `wrong_capture_penalty = -0.8` (`-2.0` bei `is_avoid`-Dose), `e0_block_penalty = -0.05`, `step_penalty = -0.015`, `stop_penalty = -0.02`.

### 12.4 Abnahme-Kriterien (gepaarte Pixel-Sim `--rail-live`, ohne externe Hilfe, Vorhersage vor Training)

Ein `obs_v2`-Netz ersetzt `ppo_e6_s0` erst, wenn alle 5 Kriterien bestanden sind:
1. **Kein Rückschritt an Toren A/B + Gewinn an der Bande:** Auf 120 normalen Szenen mindestens gleichauf mit `ppo_e6_s0`, auf 48 Banden-Szenen signifikant höhere Quote **„am Tor ohne Hilfe“** (`p < 0,05`).
2. **Fremddosen & `avoid`:** Messbar weniger verschobene Fremddosen / falsche Griffe als `ppo_e6_s0`; bei explizitem `avoid` signifikant weniger Kontakt/Bewegung der markierten Dose im gepaarten Vergleich (`p < 0,05`, dieselben Szenen mit vs. ohne `avoid`).
3. **Allgemeine Nicht-Tor-Ziele (60 neue Szenen: Ecken, Banden, Feldpunkte, neben/zwischen Dosen):** Klare Verbesserung der Ankunftsquote ohne Hilfe gegenüber dem bisherigen Skript `push_point` (`p < 0,05`).
4. **Beide Pose-Modi (Leitplanke 1):** Gemessen **mit GyroPose** *und* **ohne Gyro** (VO-/Ohne-Gyro-Profil).
5. **Laufzeit & Kompatibilität:** Reines NumPy `.npz` `< 0,5 ms/Schritt`, alle `robot/language`- und `CommandStack`-Tests grün.

### 12.5 Offene Review-Fragen an HighLevel & NetResearch [O]

- **An HighLevel (`CommandStack` / `order_v1`):**
  1. Reicht `Order` (`action, can, target_xy, hint_xy, tol_m, avoid`) sauber für alle 44 Felder, oder fehlt ein Fall (z. B. `TRANSPORT` relativ zu einer anderen Dose, deren Kartenposition sich während der Fahrt leicht verschiebt — fester Punkt `o.target_xy` vs. nachgeführter Anker)?
  2. Passt `held_flag` sauber zu `_is_lost()` / `capture_map` und den Kopf-Glances in `RLPushStack`, oder gibt es Kantenfälle beim Übergang `GRAB → TRANSPORT`?
  3. Ist `wall_map` (Bit 0 aus Karte) im `obs_v2`-Training der richtige Standard, sobald Gruppe C live geklärt ist?
- **An NetResearch (Wahrnehmungs-Realismus & Training):**
  1. Passen die Rausch-Bausteine (`Gyro+VO` 70 % / `VO-only` 30 %, 1-Schritt-Verzug, `cip`-Ausfall mit `capture_map`, Bandendrift, realistische `held_flag`-Simulation) zu dem, was die Wahrnehmung live wirklich liefert — was fehlt oder ist über-/unterschätzt?
  2. Siehst du bei `can_wall_clear`, `tol_norm` oder `avoid_move_penalty = -15.0` ein Risiko für Belohnungs-Kipppunkte (vgl. `PPO C`/`D`) oder Sim-zu-Live-Lücken?
  3. Welcher Trainingsaufwand (Worker-Stunden / Seeds) ist für `RLPushEnvV2` realistisch, sobald Schritt 3 + die Banden-Live-Serie durch sind?

### 12.6 Review HighLevel (2026-12-27) [O: Entscheidung Architektin]

Geprüft gegen `command_stack.py`, `resolver.py`, `arrival.py`, `rl_push.py` und `rl_push_env.py` (HexaPush `44da369`), nur gelesen und gemessen. **Aufteilung, Geltungsbereich und die Größe von 44 Werten passen.** Vor dem Training zu ändern:

**Vertrag**
1. **`held_flag` ist überflüssig.** `TRANSPORT` läuft nur mit gehaltener Dose, `GRAB` nur ohne; bei `lost` endet der Befehl sofort. In 1533 Netz-Aufrufen der Tests war `held_flag` immer gleich `is_transport`. **Stattdessen `cip_silent`:** Schritte seit der letzten Meldung des Schiebers / 20, begrenzt auf 1, bei gedrehtem Kopf angehalten. Das unterscheidet kurzes Flackern von wirklichem Verlust.
2. **Neue Werte hinten anhängen** (`[36:44]`), `[0:36]` wie in `obs_v1` lassen. So war es in Abschnitt 6 vereinbart: Neue Eingänge starten mit Gewicht 0, und `ppo_e6_s0` kann weiterlernen. Mit der jetzigen Reihenfolge geht das nur über eine Umsortierung.
3. **`tol_norm` durch 0,10 statt 0,25 teilen.** Die geprüften Sätze ergeben 0,03 bis 0,10 m, Tor und Ecke 0,05 m. `near` neben einer Dose ist 0,10 m, nicht 0,20 m.
4. **`can_wall_clear` durch 0,15 statt 0,40 teilen.** Eine Dose an der Bande hat 0,0375 m. Der wichtige Bereich bis 0,10 m läge sonst zwischen 0,09 und 0,25.

**Zu Frage 1, Ziel relativ zu einer Dose:** `Order` reicht, der Zielpunkt muss aber nachgeführt werden. Der Prüfer rechnet schon heute mit der aktuellen Lage der Bezugsdose, `target_xy` bleibt fest. Das Netz liefe also auf einen Punkt zu, den der Prüfer nicht mehr meint. `CommandStack` verschiebt `target_xy` künftig je Schritt um die Bewegung der Bezugsdose (bei `between` um das Mittel beider), begrenzt auf den Tisch. Kein neues Feld nötig.

**Am Tor ändert sich die Bedeutung.** Heute bekommt das Netz die Tormitte (0,75 | 0), `order_v1` nennt den Punkt 5 cm davor (0,6625 | 0). Das ist richtig so, aber das Netz könnte dort stehen bleiben, während `GoalRange` noch keine Ankunft meldet, weil das Tor gerade nicht erkannt wird.

**Zu Frage 2, Übergang `GRAB → TRANSPORT`:** Der Übergang selbst ist sauber. Zwei Eigenheiten muss das Training nachbilden:
- Fällt die Meldung im `TRANSPORT` einen Schritt aus, schaltet der Stapel auf die Abstimmung vom Greifen zurück. Sie braucht dann wieder mehrere Bilder, die Lücke wird also länger als der Aussetzer selbst.
- `GRAB` endet mit der ersten bestätigten Meldung. „2 Schritte sauber gehalten“ sieht das Netz nie.

**Zu Frage 3, `wall_map` im Training:** Ja, wenn die drei Banden-Schalter die Live-Serie bestehen. Das Bit muss dann aus der **verrauschten** Pose kommen. Heute nimmt die Trainingsumgebung die wahre.

**Trainingsumgebung, größte Lücken zu live**
1. **Die Sicherheitsbits sind im Training perfekt.** Live schweigt das Schieber-Bit in 41 % der Schritte, in denen die Zieldose wirklich im Schieber ist (Rot 44, Grün 32, Blau 30, Gelb 58 %; 3095 Schritte). Nahe der Bande sperrt E0 dann vorwärts. Ecken und Banden als Ziel sind davon besonders betroffen.
2. **Aussetzer kommen in Folge.** Eine Lücke dauert live im Mittel 3,1 Schritte, unabhängig gewürfelt wären es 1,7. 55 % der stummen Schritte liegen in Lücken ab 5 Schritten.
3. **`cip_any` sagt live etwas anderes.** Im Training meldet es auch fremde Dosen. Live schlägt es an, wenn die Zielfarbe erkannt wird: Bei nur einer fremden Dose im Schieber war das Bit in 9 % von 216 Schritten an. Das Netz lernt also ein Warnsignal, das es live kaum gibt.
4. **Das Ende der Episode** muss derselbe Prüfer entscheiden wie live (`check`, `GoalRange`, `side_steps`, `_is_lost`, alles auf verrauschter Karte). Belohnt wird nach der Wahrheit, mit `goal_margin(...) >= 0` als einziger Definition statt eines Kreises um den Zielpunkt. Sonst gelten am Tor drei verschiedene Grenzen (0,05, 0,10 und 0,25 m).

**Abnahme**
- **Nicht-Tor-Ziele (Kriterium 3) zusätzlich mit wahrer Pose messen.** Die Toleranz ist 5 cm, der Kartenfehler im Median 5 bis 8 cm. Sonst misst man vor allem die Karte und nicht den Skill.
- **`avoid` gilt nur für `GRAB` und `TRANSPORT`.** `GO` läuft weiter über `_route`, das `avoid` nicht kennt. Bitte im Vertrag nennen.
- **`avoid_clearance`:** Bitte festlegen, zwischen welchen Mittelpunkten die 0,18 m gelten. Von der Robotermitte aus wäre es zu wenig, die Schieberspitzen reichen 0,175 m weit.
- **`obs_v2` live mitschreiben**, dann lassen sich Training und Wirklichkeit Feld für Feld vergleichen.

### 12.7 Konsolidierter Vertrag `obs_v2` (Architektur-Entscheidung 2026-12-27) [E]

Beide Reviews (**HighLevel** §12.6 und **NetResearch** `LOGBUCH` 2026-12-27 / `results/hexa_obsv2_live.json`) haben unabhängig dieselben echten Blocker aufgedeckt. Alle Korrekturen werden verbindlich übernommen — damit steht **Vertrag `obs_v2` (46 `float32`)** fest:

#### 1. Endgültiges Vektor-Layout `obs_v2` (46 `float32`, abwärtskompatibel zu `obs_v1` `[0:36]`)

- **`[0:36]` identisch zu `obs_v1`:** So kann `ppo_e6_s0` direkt mit Null-Gewichten auf `[36:46]` weiterlernen (kein Umsortieren). Bei `has_target = 0` werden `[7:12]` genullt; bei `TRANSPORT` relativ zu einer anderen Dose verschiebt `CommandStack` `target_xy` je Schritt mit der aktuellen Kartenlage der Bezugsdose (bei `between` dem Mittel beider, begrenzt auf den Tisch).
- **`[36:46]` (+10 neue Felder hinten angehängt, alle strikt aus der verrauschten Karte / Wahrnehmung, nie aus der Wahrheit):**
  - `[36]`: `has_target` (`0,0` bei reinem `GRAB` ohne `hint_xy`, sonst `1,0`)
  - `[37]`: `is_transport` (`0,0 = GRAB`, `1,0 = TRANSPORT`; ersetzt das redundante `held_flag`, das in 1533/1533 Aufrufen identisch war)
  - `[38]`: `tol_norm = clip(tol_m / 0.10, 0.0, 2.0)` (Skala `/ 0,10 m` statt `0,25 m`)
  - `[39:42]`: `foreign_is_avoid[0..2]` (`1,0`, wenn Fremddose `i ∈ Order.avoid`, in derselben Abstandsreihenfolge wie `[12:24]`; `avoid` gilt ausdrücklich für `GRAB` und `TRANSPORT`, nicht für `GO`)
  - `[42:45]`: **Banden-Geometrie der Zieldose** (aus verrauschter Karte, nie Wahrheit): `can_wall_clear = clip(min_wall_gap / 0.15, 0.0, 1.5)` (`1,0` wenn unbekannt), plus Richtung zur nächsten Bande im Roboter-Frame `sin(dir), cos(dir)` (`0, 0` wenn unbekannt)
  - `[45]`: `cip_silent = clip(steps_since_cip / 20.0, 0.0, 1.0)` (Schritte seit letzter Schieber-Meldung, bei gedrehtem Kopf angehalten — trennt kurzes Flackern von echtem Verlust)
- **Live-Protokollierung:** `obs_v2` wird künftig im Live-Lauf mitgeschrieben, damit Training und Wirklichkeit Feld für Feld vergleichbar bleiben.

#### 2. Verbindliche Korrekturen an Trainingsumgebung & Belohnung (`RLPushEnvV2`)

1. **Echter `GyroPose`-Filter im Env (NetResearch):** Statt handgebauter AR(1)-Fehler und Formel-`sigma` läuft der echte `GyroPose`-Filter im Env, gespeist mit simulierten Tor-/Dosensichtungen (inkl. korrelierter Nah-Dosen-Fehler, Linksneigung und effektiver Torrichtungs-Skalierung bei gehaltener Dose `0,65..1,05` ohne Doppel-Korrektur, damit der Skill sowohl heutiges `b1@0` als auch künftige `u48`-Encoder abdeckt; `NetResearch c9468e4`) sowie Gyro- bzw. TurnVO-Drift bzw. Tabelle. Bandenanteil und Nachlauf bei Drehungen (`8,8° / 14,9° / 3,6°`, sofern `sim_s1_v7` nicht schon passend) werden realistisch abgebildet.
2. **Realistische, korrelierte Sicherheits- und Greif-Bits (HighLevel + NetResearch):**
   - `cip`-Aussetzer als **Zwei-Zustands-Markov-Kette** (Parameterdatei von NetResearch; inkl. Rückfall auf Greif-Abstimmung nach Aussetzern; die im Sim nicht bestandene Abstands-Greifregel `< 16 cm` wird **nicht** aufgenommen).
   - `cip_any` meldet fremde Dosen nur noch realistisch (~9 %), nicht perfekt.
   - `E0`-Sicherheitsbits im Training aus der **verrauschten** Pose (`wall_map`) und dem **verrauschten** `cip`-Bit (so lernt das Netz den Umgang mit `E0`-Sperren an Banden/Ecken bei `cip`-Lücken).
3. **Episodenende wie live, Belohnung nach Wahrheit (Blocker B):**
   - Die Episode endet nach dem **exakten Live-Prüfer** (`check`, `GoalRange`, `side_steps`, `_is_lost`, `GRAB` beim ersten bestätigten Fang — alles auf der verrauschten Karte).
   - Die Belohnung rechnet nach **Wahrheit** mit **`goal_margin(...) >= 0`** als einziger Zieldefinition (kleine Strafe bei falschem Prüfer-Ende).
4. **Belohnung ohne Greif-Schleife & ohne Kipppunkte (Blocker A):**
   - `capture_bonus` (sowie Tor-Stufen / `GRAB`-Bonus) **höchstens einmal je Episode** (oder `drop_penalty = -capture_bonus` überall) → keine Loslassen/Wiedergreifen-Schleife mehr.
   - `rail_pin_penalty` **je Meter** statt je Schritt.
   - **`avoid`-Abstimmung als 2-Arm-Pilot:** Arm 1 startet konservativ mit `avoid_move_penalty = -8,0`, `avoid_wrong_capture = -1,0` (ohne `avoid_clearance`), Arm 2 prüft `-15,0` / `-1,5`.
5. **Liegende/rollende Dosen & Gelb-Aussetzer im Env (Thomas 2026-12-28):**
   - Kleiner Anteil (~5–10 %) der `RLPushEnvV2`-Episoden startet mit einer liegenden/wegrollenden Dose (Simulator-Flag + Lage-Etikett `liegt/steht` durch HighLevel), kombiniert mit der schweren `cip`-Ausfall-Markov-Kette (deckt stehendes Gelb ~11–15 % und liegende Dosen ~22 % gemeinsam ab), damit der RL-Skill das Nachfassen lernt.
   - **Kein** zusätzliches Feld `liegt` im Encoder und **kein** neues Feld im 46er-`obs_v2`-Vektor; keine neue Skript-Regel im Roboter (Leitplanke 4). Wahrnehmung lernt liegende/rollende Dosen erst **nach** Abschluss von Schritt 1 `(b)` im Simulator (Bedingung: kein Rückschritt bei stehenden Dosen).

#### 3. Pflicht-Vorbedingung vor jedem Training & geschärfte Abnahme

- **Vorbedingung (Env-Kalibrierungs-Gate, vor 1 Worker-Tag Rechenzeit):**
  - **Bezugsbasis:** Neue gepaarte Pixel-Sim-Messung der vier bekannten Policies (**Skript, `ppo_b`, `ppo_e6_s0`, `ppo_d_s2`**) auf **demselben Stack wie `RLPushEnvV2`** (`GyroPose`, `--rail-live`, Profil-Greiferkennung `robot_v2` — nicht die alten `H8all`-Zahlen!).
  - **Gate-Regel:** Skript klar zuletzt; korrekte Reihenfolge für jedes Paar, das sich in der neuen Pixel-Sim gepaart mit `p < 0,05` trennt; **und** `ppo_e6_s0` innerhalb von **±10 Prozentpunkten** seiner neuen Pixel-Sim-Quote.
  - **Erster Durchgang (HighLevel, 2026-12-28; 216 Szenen, Seeds 11/13/17/19, `robot_v3`): nach dieser Regel nicht bestanden.** Allein am Tor über die ganze Befehlsfolge, Pixel-Sim gegen `RLPushEnvV2` (HexaPush `85bacc6`, Fehlermodell NetResearch `c9468e4`): `ppo_e6_s0` 60,2 gegen 70,4 % (+10,2 ± 8,9), `ppo_b` 58,3 gegen 67,6 % (+9,3 ± 8,6). In der Pixel-Sim trennt sich kein Netzpaar (`p` 0,75 / 0,74 / 1,0). Der Unterschied entsteht vor allem auf dem Heimweg: 16 von 35 `pose_unknown` der Pixel-Sim fallen nach `RELEASE`, im Env 4 von 11. Bis zum Absetzen sind es +5,1 (`ppo_e6_s0`) und +2,3 Punkte (`ppo_b`). Diese Aufteilung entstand erst nach dem Ergebnis und zählt deshalb nicht.
  - **Neue Gate-Regel (antigravity, 2026-12-28, festgelegt vor dem zweiten Durchgang):** Gemessen wird **bis zum Absetzen**: kein `FAILED`, das Hilfe braucht, bevor der Roboter die Dose absetzt, und in diesem Moment steht sie wirklich am Tor (`goal_margin >= 0`). Neue Szenen: Seeds 23 und 29, je 108 (48 Banden-, 60 normale; trocken und mit Schlupf). Bestanden, wenn `ppo_e6_s0` **und** `ppo_d_s2` im Env höchstens 10 Prozentpunkte von der Pixel-Sim abweichen und das Skript in beiden Simulationen hinter beiden Netzen liegt (Vorzeichentest, je `p < 0,05`). Die ganze Folge wird mitberichtet, entscheidet aber nicht.
  - **Erster Durchgang, nachgetragen:** `ppo_d_s2` 58,3 gegen 71,8 % über die ganze Folge (+13,4 ± 8,0), bis zum Absetzen +3,2 ± 7,3. Skript im Env 34,7 % und klar hinter allen Netzen; in der Pixel-Sim auf diesen Seeds nicht zu Ende gemessen.
  - **Zweiter Durchgang (HighLevel, 2026-12-28; Seeds 23/29, 216 Szenen): nach der neuen Regel bestanden.**

    | Policy | bis zum Absetzen: Pixel → Env | Differenz | ganze Folge (nur berichtet) |
    |---|---|---|---|
    | `ppo_e6_s0` | 80,6 → 74,1 % | −6,5 ± 7,8 | 62,0 → 65,7 % (+3,7 ± 9,0) |
    | `ppo_d_s2` | 71,3 → 75,5 % | +4,2 ± 8,4 | 59,7 → 66,2 % (+6,5 ± 8,8) |
    | Skript | 59,7 → 49,1 % | −10,6 ± 9,1 | 50,0 → 46,3 % (−3,7 ± 8,9) |

    Das Skript liegt in beiden Simulationen hinter beiden Netzen (Pixel `p` < 0,001 und 0,013, Env je < 0,001). Für das Skript galt keine ±10-Grenze.
  - **Einschränkungen (Aufschlüsselung nach dem Ergebnis, ändert das Urteil nicht):**
    1. *Falsches Absetzen ist im Env seltener.* Beide Durchgänge zusammen (432 Szenen), falsch oder gar nicht abgesetzt: `ppo_e6_s0` Pixel 68, Env 50; `ppo_d_s2` Pixel 75, Env 46. Hilfe vor dem Absetzen nötig: 40 gegen 61 und 50 gegen 63. Erfolg fast gleich: 75,0 gegen 74,3 % und 71,1 gegen 74,8 %. Zwei weitere Env-Durchgänge auf Seeds 23/29 mit neuen Zufallszahlen bestätigen das (Erfolg über alle drei 76,1 und 74,2 %, falsch abgesetzt 9,4 und 7,9 %).
    2. *Dose beim ersten Umschauen nicht gefunden:* Env 48 von 1080 (4,4 %), Pixel 8 von 432 (1,9 %, `ppo_e6_s0`), echte Läufe mit `v18c@1` 0 von 87. Hier ist das Env vermutlich zu streng. Im Training zählt es nicht: Episoden, die enden, bevor das Netz gefragt wird, werden verworfen.
    3. *Reihenfolge der Netze:* In der Pixel-Sim liegt `ppo_e6_s0` in diesem Durchgang vor `ppo_d_s2` (+50 −30, `p` = 0,033), im Env nicht (+29 −32). Die alte Regel hätte diese Reihenfolge verlangt, die neue nicht. Über beide Durchgänge (432 Szenen) ist der Unterschied in der Pixel-Sim nicht gesichert (75,0 gegen 71,1 %, `p` = 0,19).
    4. Kleine Unterschiede zwischen Netzen zeigt das Env nicht zuverlässig. Abgenommen wird ein neues Netz deshalb nur in der Pixel-Sim; „falsch abgesetzt“ dort getrennt zählen.
  - **Ursachensuche zu 1 (HighLevel, 2026-12-28): kein Fehler im Env gefunden, der den Unterschied erklärt.** Kartenfehler (Median; Pose des Roboters gegen die Wahrheit, live gegen die Deckenkamera):

    | | Median im Lauf | beim Absetzen |
    |---|---|---|
    | Env, `ppo_e6_s0` | 5,3 cm / 1,9° | 3,3 cm / 2,5° (179) |
    | Pixel-Sim, `ppo_e6_s0` | 5,6 cm / 5,1° | nicht aufgezeichnet |
    | live `robot_v1` (9 Läufe) | 5,8 cm / 2,7° | 3,4 cm / 1,8° (6) |
    | live `robot_v2` (8 Läufe) | 5,3 cm / 1,6° | 2,0 cm / 2,6° (8) |

    Env und Pixel-Sim: nur Läufe ohne Hilfe; live alle Läufe, zum Teil mit Folgebefehlen. In der Blickrichtung liegt das Env nahe am echten Roboter, die Pixel-Sim hat zwei- bis dreimal so viel Fehler. Das ist wahrscheinlich der Grund für ihr häufigeres falsches Absetzen, bewiesen ist es nicht. Offen bleibt: Live war das erste Absetzen mit `robot_v1`/`robot_v2` in 4 von 14 Läufen falsch, also eher öfter als in beiden Simulationen (kleine Zahl), und weite Fehlschläge (über 15 cm) kommen im Env kaum vor (1 von 21, in der Pixel-Sim im zweiten Durchgang 6 von 29 und 14 von 41).
  - **Review (antigravity, 2026-12-28):** HexaPush `3ed8c97` ohne Befund; `85bacc6` mit drei Befunden, bearbeitet in `b777b5a`: (1) Selbstalarm jetzt Parameter, Standard aus wie im Profil; im Gate war er auf beiden Seiten an. (2) Bei `avoid` mit Nicht-Tor-Ziel lag die Dose am Weg zum Tor statt zum Ziel, behoben. (3) Ablese-Rauschen des Gyros 1,0° ist eine Obergrenze (live im Stand 0,03 bis 0,06°, beim Drehen bis 2° gegen die Deckenkamera); bleibt gleich wie in der Pixel-Sim, Änderung nur in beiden.
  - **Freigabe (antigravity, 2026-12-28):** `RLPushEnvV2` ab HexaPush `b777b5a` ist die Trainingsumgebung für `obs_v2`. Keine Zahlen nachstellen; Abnahme gepaart in der Pixel-Sim, falsches Absetzen getrennt gezählt. Trainingsstart erst nach dem Encoder-Vergleich (b) von NetResearch, der neu berechneten Fehlerdatei und Thomas' Go.
  - **Nachtrag (NetResearch, 2026-12-28):** Beim Zeitende war die letzte Beobachtung immer null, das Training hätte dort mit einem falschen Wert weitergerechnet. Behoben in HexaPush `e6e1b5e` (`info["truncated"]`). Für das Training gilt dieser Stand oder neuer.
- **Geschärfte Abnahme (§12.4 ergänzt):**
  - Checkpoints werden **nie** auf den Abnahme-Szenen ausgewählt (strikte Trennung).
  - „Gleichauf“ auf normalen Tor-Szenen = **höchstens 5 Prozentpunkte schlechter** auf **240 Szenen** (statt 120).
  - Kriterium 3 (Nicht-Tor-Ziele, 5-cm-Toleranz): Vergleich gegen `push_point` (keine starre Quote) **zusätzlich mit wahrer Pose** gemessen, um Skill-Qualität vom 5–8-cm-Kartenfehler zu trennen.
- **Reihenfolge & Budget:** Trainingsstart (~1 Worker-Tag: Lehrer+BC, Pilot 3×1 Seed, Hauptlauf 2×3 Seeds) erst **nach Schritt 3**, bestandenem **Env-Kalibrierungs-Gate** und **Thomas' Go**.

---

**Neues Schieber-Netz und gemischte Fehlerdateien (2026-12-28) [V]**
- Fehlerdatei `obsv2_noise_v1b.json` (NetResearch `5247c11`): nur die Schieber-Werte sind neu, gemessen mit evC@0. v1 ist überholt (liegende rote Dose falsch zugeordnet).
- `RLPushEnvV2([(datei, anteil), ...])` zieht je Episode eine Datei (HexaPush `424bdde`). Jede bringt ihre eigene Regel `capture_head_needs_pixel` mit; ohne Schlüssel in der Datei gilt `true`. Mit einer einzelnen Datei ist die Folge identisch zu vorher (12 von 12 Szenen).
- Profil `robot_v4` (HexaPush `e721558`) = `robot_v3` mit `cip_encoder` evC@0 und `capture_head_needs_pixel` false, Schwellen je Farbe vom `policy_server`. **Kandidat, auf dem Roboter noch nicht gelaufen.**
- Abnahme-Satz (216 Szenen, gleiche Seeds), v0 → v1b, bis zum Absetzen: e6 74,1 → 74,1 %, d_s2 75,5 → 75,0 %, Skript 49,1 → 47,2 %. Falsch abgesetzt: 9,3 → 7,9 / 9,3 → 6,0 / 3,7 → 6,9 %. Kein Unterschied gesichert, Netze gegen Skript weiter p < 0,0001.
- „Greifen gemeldet, Dose nie im Schieber“: 2 → 2, 2 → 2, 4 → 2 von 216. Keine neue Abkürzung gefunden.
- Nach Farbe über alle drei Steuerungen: Gelb 27 besser, 15 schlechter (p 0,09), Grün 24 besser, 38 schlechter (p 0,10). Beides offen, im Training nach Farbe auswerten.


## 13. Trockentest mit kleinem LLM (Schritt 5a, 2026-12-28) [V]

**Stand:** Mit `qwen3:4b-instruct` (2,5 GB, lokal, nur CPU) gelaufen, HexaPush `ee61f45`, `bench/llm_dry.py`. Ergebnis in 13.1.

- **Trocken-Roboter:** prüft Befehle mit dem echten `robot/language` und meldet wie `CommandStack`, aber ohne Physik. Jeder angenommene Befehl gelingt, außer der Fall gibt eine Störung vor. Gemessen werden also Sprache und Entscheidungen des LLM, nicht das Fahren.
- **10 Aufgaben:** Tor A und B, neben eine Dose, Mitte, eine Dose meiden, zwischen zwei Dosen, zwei Dosen nacheinander, lange Bande, Dose schon im Greifer, Fahren und Drehen ohne Dose.
- **5 Fehlerfälle:** `not_found`, `lost`, `pose_unknown`, `unreachable` und eine Dose, die es nicht gibt (orange).
- **Bewertet wird die Lage am Ende**, nicht der Wortlaut. Getrennt gezählt: ungültige Sätze, abgelehnte Befehle, Runden (höchstens 8), Sekunden.
- **Das LLM bekommt** die Aufgabe auf Deutsch, eine kurze englische Anleitung und den Teil von `/status`, den es braucht. Keine Deckenkamera.
- **Aufruf:** `python -m bench.llm_dry --model <name>` gegen ein lokales Ollama; es geht nichts nach außen.

### 13.1 Ergebnis (2026-12-28) [V]

| Runde | Änderung | Aufgaben t | Fehlerfälle e | Prüfgruppe v |
|---|---|---|---|---|
| 1 | Anleitung wie entworfen | 0/10 | 1/5 | – |
| 2 | feste Satzform beim Schreiben, Dose im TRANSPORT genannt, FACE mit Beispiel | 7/10 | 3/5 | – |
| 3 | Klartextsatz zum Status, Farben frei, zwei Regeln mehr | 8/10 | 4/5 | – |
| 4 | Klartextsatz: Dose noch im Greifer = nicht fertig | 9/10 | 5/5 | **9/11** |

Die Zahl, die zählt, ist die der Prüfgruppe: 11 Aufgaben mit anderen Farben und Worten, vor der ersten Änderung geschrieben und nur einmal gelaufen (Runde 4). Auf t und e wurde die Anleitung abgestimmt. Jeder Fall lief je Runde einmal (Temperatur 0), Unterschiede von ein, zwei Fällen sagen also nichts.

**Was gelernt wurde**
- **Das kleine Modell versteht den Auftrag, kann aber die `_` nicht zählen.** Daran scheiterte Runde 1 fast überall. Die Form wird deshalb beim Schreiben erzwungen (regulärer Ausdruck `sentence_pattern()` im JSON-Schema von Ollama). Die Robotersprache bleibt unverändert.
- **Nur die Form festlegen, nie den Inhalt.** Mit einer geschlossenen Farbliste wurde aus „orange“ still die gelbe Dose. Jetzt darf das Modell jede Farbe schreiben, und der Roboter lehnt unbekannte ab.
- **Der Status braucht einen Klartextsatz** (`in_short()`): was erledigt ist, woran es hängt, was im Greifer ist. Er entsteht ohne LLM allein aus der Antwort des Roboters und gehört auf die Seite des LLM, nicht in den Roboter.
- **`say` ist kein Beleg.** Das Modell meldet auch Erfolg, wenn die Dose falsch steht. Ob es geklappt hat, muss aus den Berichten des Roboters kommen.

**Offen nach Runde 4** (weiter in 13.2)
- „Mitte der langen Bande“ wird zu „Mitte des Tisches“ (t08 in Runde 3 und 4, v06).
- v02 „Rot zu Tor B, ohne Blau anzurühren“ (ohne Verb): das Modell dreht sich nur zum Tor.
- **Unnötiges Meiden:** in 20 von 24 Fällen der Runde 4 nennt das Modell ungefragt eine Dose als „nicht berühren“. Im Trockentest schadet das nicht, am Roboter kann es Umwege kosten. Vor dem Einsatz lösen, danach mit einer neuen Prüfgruppe messen.
- Tempo: im Mittel 19 s je Antwort in Runde 4, etwa 11 s in den ersten Läufen; der Unterschied ist nicht untersucht. Eine Aufgabe braucht mindestens zwei Antworten.
- Geprüft sind nur Sprache und Entscheidungen. Fahren, Kamera und Zeitverhalten kommen hier nicht vor.

### 13.2 Zweite Anleitung: weniger unnötiges Meiden (2026-12-28) [V]

HexaPush `cd456f1`. Die Anleitung erklärt AVOID mit einem Gegenbeispiel, trennt Bandenmitte und Tischmitte und nennt Sätze ohne Verb. Neue Prüfgruppe w (11 Aufgaben), vor der Änderung geschrieben und einmal gelaufen. Die Gruppe v ist verbraucht, weil ihre Fehler zu dieser Änderung geführt haben.

| | Runde 4 | Runde 5 |
|---|---|---|
| ungesehene Prüfgruppe | 9/11 (v) | **8/11 (w)** |
| bekannte Fälle t / e | 9/10, 5/5 | 10/10, 3/5 |
| unnötiges Meiden | 20 von 24 | **4 von 24** (in w 2 von 9) |

- **Ziel erreicht nur beim Meiden.** Gelöst wird nicht mehr als vorher: rund acht von zehn ungesehenen Aufgaben.
- Einmal fehlt jetzt ein verlangtes Meiden (w07 „Gelb in Ruhe lassen“).
- Bandenmitte wird weiter mit der Tischmitte verwechselt (w08, v06; w04 und t08 richtig), Sätze ohne Verb scheitern weiter (v02, w10).
- Nach FAILED gibt das Modell in zwei Fällen auf (e01, e04), obwohl die Anleitung den nächsten Schritt nennt.
- **Vorschlag:** den nächsten Schritt nach FAILED in den Klartextsatz `in_short()` schreiben, statt weiter an der Anleitung zu feilen. Danach ein zweites kleines Modell mit denselben Aufgaben vergleichen (Download nur mit Thomas' Ja).

### 13.3 Nächster Schritt nach FAILED, Vergleich zweier Modelle (2026-12-28) [V]

HexaPush `ad91493`. `in_short()` nennt nach FAILED den nächsten Schritt (z. B. „ORIENT, then send this command and the rest again“). Beide Modelle liefen einmal mit denselben 37 Aufgaben und derselben Anleitung, ohne „Nachdenken“ und ohne Wiederholungsstrafe (qwen3.5 bringt eine mit, unsere Sätze bestehen aus vielen `_`).

| | qwen3:4b-instruct (2,5 GB) | qwen3.5:4b (3,4 GB) |
|---|---|---|
| Aufgaben t | 10/10 | 8/10 |
| Fehlerfälle e | 5/5 | 5/5 |
| Prüfgruppe v | 9/11 | 8/11 |
| Prüfgruppe w | 8/11 | 6/11 |
| **zusammen** | **32/37** | **27/37** |
| unnötiges Meiden | 4 | 1 |
| Sekunden je Antwort | 10 | 14 |

- **Der Hinweis nach FAILED wirkt:** Beide Modelle lösen jetzt 6 der 7 Störfälle mit einer bekannten Dose; bei w10 verstehen sie schon den Auftrag falsch. In Runde 5 gab qwen3 bei e01 und e04 noch auf.
- **qwen3:4b-instruct bleibt.** Der Unterschied (6 Aufgaben nur von qwen3 gelöst, 1 nur von qwen3.5) ist nicht gesichert (p 0,13), und die Anleitung ist an qwen3 entstanden. Für einen Wechsel spricht aber nichts.
- **qwen3.5 nimmt still die falsche Dose:** Aus „lila“ wurde die blaue (v11). Bei der verlangten Dose fehlt das Meiden zweimal nur im GRAB (t05, w02).
- **Beide scheitern an denselben vier:** v02 und w10 (Satz ohne Verb), w08 (Bandenmitte), w07 („in Ruhe lassen“). Das spricht für eine Grenze der Schnittstelle oder dieser Modellgröße, nicht für eine Schwäche eines einzelnen Modells.
- **Vorschlag:** Das Modell füllt zuerst kurz aus, was es verstanden hat (welche Dose, wohin, was meiden), und schreibt erst dann die Befehle. Eine einfache Prüfung ohne LLM kann beides vergleichen. Danach eine neue Prüfgruppe.

### 13.4 Schritt 5b: das kleine LLM steuert den Simulator (2026-12-28) [V]

HexaPush `20b2052`, `bench/llm_sim.py`. Der simulierte Roboter (`RLPushEnvV2`, Profil `robot_v4`, Fehlerdatei v1b, Netz `ppo_e6_s0`) steht hinter dem echten `CommandLink`; das LLM kennt nur `/status` und `/command`, keine Deckenkamera. 30 Aufgaben ohne vorgegebene Störung, je Aufstellung sind die Dosen um bis zu 3 cm verschoben. Es zählt, wo die Dosen wirklich stehen. `--right` schickt statt des LLM immer die richtigen Befehle: Mehr gibt das Fahren nicht her.

**LLM gegen richtige Befehle** (qwen3:4b-instruct, je Zeile dieselben Aufgaben)

| | LLM gelöst | richtige Befehle gelöst | Auftrag verstanden |
|---|---|---|---|
| Aufstellung 0 und 1 | 21/60 | 22/60 | 45/60 |
| Aufstellung 2 und 3, leere Dosenliste heißt „not seen yet“ | 23/59 | 23/59 | 44/59 |

- **Der Gleichstand täuscht.** Das Fahren scheitert so oft, dass falsche Befehle kaum auffallen. „Verstanden“ zählt deshalb getrennt: Stimmen Dose, Ziel und Meiden im letzten `TRANSPORT`, egal was der Roboter daraus macht?
- **Rund drei von vier Aufträgen sind verstanden, und es scheitern immer dieselben:** v02 (Satz ohne Verb), w02 und w07 (Meiden) und w08 (Bandenmitte) in 4 von 4 Läufen, w03 und w04 in 3 von 4.
- **Neuer Fehler gegenüber dem Trockentest:** Das Modell fährt mit `GO` zum Ziel, fasst die Dose nie an und meldet Erfolg (t04, w03, w05).
- Die neue Form der leeren Liste hat das Verstehen **nicht** verbessert (45/60 und 44/59), unnötige `GO` 15 und 11. Sie bleibt, weil sie wahr ist. Der Satz „fang mit GRAB an“ hat geschadet und ist verworfen.
- 14 s je Antwort, 3,6 Antworten je Auftrag.

**Was das Fahren hergibt** (richtige Befehle, 5 Aufstellungen; dazu 15/15 „gibt es nicht“ und 6/10 „nur fahren“, zusammen 57/149)

| Ziel | Läufe | gelöst | am Ende alles `DONE`, aber falsch | Roboter meldet Misserfolg |
|---|---|---|---|---|
| eine Dose zu einem Tor | 24 | 16 | 8 | 0 |
| Tor, dabei eine Dose meiden | 15 | 5 | 10 (5-mal nur berührt) | 0 |
| zwei Dosen zu Toren | 15 | 10 | 5 | 0 |
| neben, hinter, zwischen Dosen | 40 | 5 | 17 | 18 |
| Tischmitte | 10 | 0 | 7 | 3 |
| lange Bande | 20 | 0 | 18 | 2 |

- **Am Tor geht es um Zentimeter:** 6 der 8 Fehlschläge liegen 1 bis 3 cm seitlich neben der Toleranz, 2 zählen nach den drei Schritten rückwärts noch als „im Greifer“.
- **Sonst ist die eigene Position zu ungenau.** Beim `DONE` des `TRANSPORT` mit der Dose im Greifer:

| Ziel | `DONE` | davon falsch | Dose im Greifer: daneben (Median) | Positionsfehler dabei (Median) | Greifer leer |
|---|---|---|---|---|---|
| Tor | 25 | 2 | 2 cm | 4 cm | 0 |
| Tischmitte | 8 | 8 | 4 cm | 7 cm | 1 |
| lange Bande | 16 | 16 | 10 cm | 13 cm | 4 |
| neben, hinter (t03, v03, w01, w03) | 9 | 8 | 7 cm | 9 cm | 2 |

- **Folge für `obs_v2` [O]:** Am Tor misst der Roboter den Abstand zuletzt direkt, anderswo verlässt er sich auf seine Karte. Ein besseres Netz allein hebt diese Grenze nicht, außer es lernt, vor dem Absetzen die Position noch einmal zu sichern. Die Abnahme an freien Zielen sollte deshalb neben „gelöst“ den Abstand zum Ziel und den Positionsfehler ausweisen.
- **Folge für die Seite außen [O]:** `DONE` ist kein Beweis, und das LLM merkt es nicht.

**Gefundene Fehler**
- **Zieldose bei zwei `GRAB` in einer Folge** (`0ae6b60`): Mit der ersten Dose im Greifer wurde schon die zweite zum Ziel. Der Roboter verlor die erste, brachte die zweite und meldete die erste. „Zwei Dosen zu Toren“ 1/15 → 10/15. Kein Live-Lauf betroffen (ProveNet), kein Einfluss auf das Training (NetResearch, 80 von 80 Episoden gleich).
- **`ORIENT` mit Dose im Greifer kann sie verlieren,** danach kommt `precondition`. `in_short()` rät dann, neu zu greifen.
- `ORIENT` am Anfang ersetzt die genau bekannte Startpose durch eine, die im Median 9 cm und 11° daneben liegt (60 Läufe).
- Der Ollama-Prozess wächst in zwei Stunden von 4 auf 10 GB; der Prüfstand entlädt das Modell alle 10 Aufträge.

**Vorschlag:** Das LLM füllt zuerst ein festes Feld aus (welche Dose, wohin, was meiden), ein Prüfschritt ohne LLM vergleicht es mit den Befehlen. Das fängt „nur `GO`, nie gegriffen“ und das vergessene Meiden, wenn das Feld stimmt. Gegen falsch verstandene Aufträge hilft es nicht. Dafür eine neue Prüfgruppe schreiben, t, v und w sind verbraucht.

### 13.5 Vorschlag vor dem Training: Bezugsdose vorher suchen und Reserve beim `DONE` (2026-12-28) [V: eingebaut, HexaPush `bcb7310`]

Anlass ist NetResearchs Messung zu freien Zielen (LOGBUCH 2026-12-28, `99a3f13`): heute 18,5 % allein geschafft, mit exakter eigener Position 33 %, dazu 2 cm Reserve 55 %. Hier dieselben 200 Zielpunkt-Aufgaben (Mischung v1b/v0, e6 auf `obs_v2` erweitert, nichts trainiert), die Änderungen nur als Probe außerhalb des Repos. **In `CommandStack` ist nichts eingebaut.**

- **Suche vorher:** Nennt das nächste `TRANSPORT` eine Dose, die nicht auf der Karte steht, sucht der Roboter sie vor dem `GRAB` (höchstens 30 Schritte).
- **Suche beim Halten:** dasselbe, wenn `TRANSPORT` mit Dose im Greifer `not_found` ergibt. Heute wird nur mit leerem Greifer gesucht.
- **Reserve:** `DONE` an freien Zielen erst 2 cm innerhalb der Toleranz. Tore bleiben unverändert.

| | geschafft | gegen heute (gewonnen / verloren) | neben und zwischen Dosen | Schritte (Median) |
|---|---|---|---|---|
| heute | 37/200 | | 3/58 | 70 |
| Suche vorher | 41/200 | 4 / 0 | 7/58 | 88 |
| Suche beim Halten | 41/200 | 4 / 0 | 6/58 | 81 |
| beide Suchen | 43/200 | 6 / 0 | 8/58 | 92 |
| Reserve | 45/200 | 14 / 6 | 7/58 | 87 |
| **Suche vorher + Reserve** | **52/200** | **21 / 6 (p 0,006)** | **13/58** | 112 |

- **Empfehlung:** Suche vorher und Reserve einbauen, ein Commit, Reserve höchstens die halbe Toleranz am Zielpunkt. Die Obergrenze war in der Probe nicht dabei.
- **Suche beim Halten weglassen:** bringt zusätzlich nur 2 Aufgaben, und beim Drehen kann die Dose verloren gehen.
- **Preis:** im Median rund 40 Schritte mehr.
- **Grenze bleibt die eigene Position.** Auch damit ist nur rund ein Drittel der `DONE` wahr (52 von 141, heute 37 von 133).
- **Reihenfolge:** erst einbauen, dann misst NetResearch den Ausgangswert neu und berichtigt die Vorhersage, erst dann Thomas' Go. Sonst lernt das Netz mit Regeln, die danach geändert werden.

**Bestätigung mit der genauen Regel auf frischen Aufgaben [V]** (Seeds ab 917300000). Die Probe oben war zu günstig angelegt: Beide Änderungen wurden an denselben 200 Aufgaben ausgewählt, und gesucht wurden auch Dosen, die nur unter `avoid` standen. Die Regel, wie sie eingebaut würde (Punkte von NetResearch):
- Gesucht wird nur eine Dose aus dem Zielfeld des folgenden `TRANSPORT`, einmal je Befehlsfolge, mit eigenem Budget von 30 Schritten neben `STEP_LIMIT`.
- Reserve = min(2 cm, `tol_m`/2) an freien Zielen; `obs_v2` bleibt unverändert.

| | heute | mit Regel | gewonnen / verloren |
|---|---|---|---|
| freie Ziele (`point`) | 58/300 | **80/300** | 25 / 3 (p < 0,001) |
| davon neben, zwischen Dosen | 8/103 | 14/103 | |
| Dose liegt an der Bande, Ziel Tor (`rail`) | 89/150 | 89/150 | alle 150 Läufe gleich |
| Ziel Tor (`goal`) | 41/60 | 41/60 | alle 60 Läufe gleich |

Wahre `DONE` an freien Zielen 84 von 188 statt 58 von 189. Schritte im Median 96 statt 74, über 370 Schritte 7 statt 3 von 300.

**Eingebaut [V]** nach antigravitys Freigabe: HexaPush `bcb7310`, immer an, kein Schalter. Beim Einbau fiel ein Fehler der Probe auf: War die Zieldose schon bekannt, wählte die Kabelzählung (`cable_twist`) die Drehrichtung in jedem Schritt neu. Der Roboter pendelte dann um 90°, 23 von 30 Schritten waren verschenkt. Jetzt hält er die Richtung und dreht sich ganz herum. Kontrolle auf frischen Aufgaben (ab 918400000):

| | vorher | eingebaut | gewonnen / verloren |
|---|---|---|---|
| freie Ziele (`point`) | 63/300 | **82/300** | 30 / 11 (p 0,004) |
| nur greifen (`grab`) | 75/100 | 77/100 | 2 / 0 |
| mit Meiden (`avoid`) | 27/100 | 33/100 | 6 / 0 (p 0,03) |
| Ziel Tor, Dose an der Bande (`goal`, `rail`) | 66/100 | 66/100 | alle 100 Läufe gleich |

- Die Probefassung kam auf 80/300: Der Gewinn durch das Richtunghalten allein ist nicht nachweisbar.
- Schritte im Median an freien Zielen 105 statt 75, über 370 Schritte unverändert 3 von 300.
- Kennzahlen in `info()`: `ref_search_steps` (nur diese Suche) und `search_steps` (alle).
- NetResearch hat den Commit für das `obs_v2`-Training festgelegt. Bis zu dessen Ende bleiben `sim/` und `command_stack.py` unverändert.

### 13.6 Das LLM füllt erst aus, was es verstanden hat (2026-12-28) [V: Trockentest]

Freigegeben von antigravity. Vor den Befehlen füllt das LLM feste Felder aus: welche Dose, wohin, was nicht berührt werden darf. Eine Prüfung ohne LLM vergleicht sie mit den Befehlen. Passt etwas nicht, wird nichts ausgeführt und der Grund geht zurück. Alles liegt auf der LLM-Seite (`bench/llm_dry.py`, HexaPush `9a065d9`), der Roboter bleibt unverändert.

Gemessen mit `qwen3:4b-instruct` an einer neuen Prüfgruppe (x01 bis x16, vor dem Formular geschrieben), auf Englisch, ohne Physik, je ein Durchgang:

| | alter Prompt | mit Formular |
|---|---|---|
| gelöst | 11/16 | 12/16 |
| falsch ausgeführt und Erfolg gemeldet | 5 | **1** |
| stehen geblieben, nichts ausgeführt | 0 | 3 |
| Zeit je Auftrag | 22 s | 33 s |

- **Gelöst wird nicht nachweisbar mehr** (2 gewonnen, 1 verloren). Der Nutzen ist die Art der Fehler: Das LLM meldet kaum noch Erfolg für etwas, das niemand wollte.
- **Preis:** In 2 der 3 Abbrüche (x01, x12) waren die Befehle richtig und nur das Formular falsch („vor einer Dose“ statt „Tor“). Beim dritten (x10) setzt es die Dose ab, ohne sie hinzubringen, auch nach dem Hinweis.
- **Die Prüfung findet nur Widersprüche.** Versteht das LLM den Auftrag schon im Formular falsch, merkt sie nichts: „Tor C“ wurde Tor B (x16).
- **Englisch und Deutsch wurden auf dieser Gruppe nicht verglichen.** An verbrauchten deutschen Aufträgen schrieb es Farben teils deutsch („blau“) und machte aus einem Satz ohne Verb „dreh dich“.
- **Keine feste Farbliste, auch nicht mit „other“:** Aus der orangen Dose wurde sofort wieder heimlich die gelbe.
- Ollama schreibt die Felder alphabetisch, egal was im Schema steht. Deshalb heißt das Formular `asked` und steht so vor `commands`.
- **Ende der Arbeit am 4B-Modell.** Das Formular bleibt, es gilt auch für ein größeres Modell. Jede weitere Änderung am Prompt braucht eine neue Prüfgruppe.

### 13.7 Merkposten für später: Choice-/Logit-API als Decision-Adapter (Idee Thomas, 2026-12-28) [I]

- **Idee:** Für Modelle wie Qwen3 eine **Choice-/Logit-API** (gezieltes Logit-Scoring / `guided_choice` / `logprobs` ähnlich einem Decision Model) auf der LLM-Seite prüfen, statt lange Befehlssätze Token für Token generieren zu lassen (`robot/language` bleibt unverändert).
- **Erwarteter Nutzen:**
  1. **Latenz:** Ein einzelner Forward-Pass über eine kleine Kandidatenmenge (z. B. `< 1 s` statt `22–33 s` auf CPU).
  2. **Kalibrierte Unsicherheit:** Die Logit-Spanne zwischen Platz 1 und Platz 2 liefert ein direktes Konfidenzmaß, um bei Unsicherheit sauber nachzufragen statt falsch zu handeln.
  3. **Passende Einsatzorte:** Besonders geeignet für **Fehler-Erholung** nach `FAILED lost / unreachable / not_found` (kleine feste Auswahl gültiger Folgeaktionen) sowie ggf. schrittweise Slot-Auswahl.
- **Bekannte Falle aus §13.6 mitnehmen:** Geschlossene Auswahllisten (selbst mit `other`) können unbekannte Begriffe wie „orange“ still auf eine gültige Farbe abbilden — bei offenen Nutzereingaben muss entweder die Logit-Unsicherheit sauber greifen oder die freie Benennung erhalten bleiben.
- **Timing:** Kein Umbau während Schritt 4 (`obs_v2`); erst bei einem späteren Ausbau der LLM-Anbindung in Schritt 5 wieder aufgreifen.

### 13.7 Abnahme-Skript für `obs_v2`, und ein Fehler beim Suchen (2026-12-28) [E: Regeln von antigravity festgelegt]

**`bench/accept_obs_v2.py`** (HexaPush `6633856`) prüft ein neues Schiebenetz nach §12.4 und §12.7 im Bild-Simulator, gepaart gegen `ppo_e6_s0`.
- **Szenen:** 240 normale Tor-Fahrten, 48 mit Dose an der Bande, 60 freie Ziele, 120 mit markierter Dose (jede auch ohne Marke). Alle neu, keine kommt im Training vor. Auf ihnen wird kein Checkpoint ausgewählt.
- **Pose:** mit Gyro (`gyro`), ohne (`h1`), freie Ziele zusätzlich mit exakter Pose (`true`).
- **Gelöst:** kein `FAILED` vor dem Absetzen, und die Dose steht in diesem Moment wirklich richtig. Getrennt ausgewiesen: falsch abgesetzt, Abstand zum Ziel, eigener Positionsfehler, bewegte und falsch gegriffene Dosen.
- **Anders als beim Gate (§12.7):** Der Selbstalarm ist aus wie im Profil und im Training. Der Heimweg fehlt, er hängt nicht vom Schiebenetz ab.
- **`robot_v4` im Bild-Simulator:** lief bisher nicht, weil evC@0 das ganze Kamerabild braucht. Das Skript reicht es weiter und setzt die Schwellen je Farbe.
- **Rechenzeit:** etwa 7 bis 9 s je Szene mit 4 Prozessen, je Netz grob 3 Stunden für alle drei Pose-Arten.

**Was entscheidet [E]** (antigravity, 2026-12-28, bevor es ein neues Netz gab; im Skript fest ab HexaPush `2d8dfc6`):
1. Beide Netze laufen mit `robot_v4`. Mit Gyro zählen alle Kriterien, ohne Gyro nur 1a (normale Tore höchstens 5 Punkte schlechter).
2. Freie Ziele: Es entscheidet die verrauschte Pose, die exakte wird berichtet.
3. Ist evC@0 bis dahin nicht live bestätigt, wird zusätzlich ein Vergleich mit `robot_v3` an Toren und Bande berichtet.
4. Selbstalarm aus, Heimweg weggelassen.
5. `steady-search` kommt nach dem Vorversuch und vor dem Hauptlauf in `main` (vereinbart mit NetResearch und antigravity). Der Vorversuch bleibt auf `bcb7310`, Hauptlauf und Abnahme laufen für beide Netze mit `237a129`. Sonst übt das Netz genau die Aufgaben nie, die die Abnahme danach enthält. Die Probeläufe unten zählen dann nicht, das Skript lehnt Ergebnisse von verschiedenen Code-Ständen ab.

**Probe mit `ppo_e6_s0`** (je 12 Szenen, nur zum Prüfen des Skripts):

| gelöst | mit Gyro | ohne Gyro | exakte Pose |
|---|---|---|---|
| Tor | 11/12 | 7/12 | |
| Dose an der Bande | 9/12 | 4/12 | |
| freie Ziele | 3/12 | 1/12 | 4/12 |
| mit Marke / ohne Marke | 3/12, 3/12 | 1/12, 2/12 | |

**Ausgangswert für die Abnahme [V]** (2026-12-29, `ppo_e6_s0`, HexaPush `e3b30bd`, `robot_v4`, alle Szenen; Rohdaten lokal in `HexaPush/data/accept_obs_v2/`, nicht in git):

| gelöst | mit Gyro | ohne Gyro | exakte Pose |
|---|---|---|---|
| Tor (240) | 178 (74 %) | 110 (46 %) | |
| Dose an der Bande (48) | 37 (77 %) | 21 (44 %) | |
| freie Ziele (60) | 13 (22 %) | 6 (10 %) | 22 (37 %) |
| mit Marke (120) | 61 (51 %) | 40 (33 %) | |
| dieselben ohne Marke (120) | 61 (51 %) | 43 (36 %) | |

- **Falsch abgesetzt** (der Roboter meldet Erfolg, die Dose steht aber falsch): Tor 42 von 240 mit und 43 ohne Gyro, freie Ziele je 21 von 60. Mit exakter Pose sind es bei freien Zielen nur 2 von 60.
- **Eigener Positionsfehler** beim Absetzen am Tor (Median): 3,0 cm und 2,1° mit Gyro, 9,6 cm und 12,2° ohne.
- **Die Marke schützt die Dose heute nicht:** Die markierte Dose wird mit Gyro in 91 von 120 Szenen über 2 cm bewegt, ohne Marke in 94. Weder das Netz noch das Ziel-Skript `push_point` beachten die Marke. Sie bewirkt nur, dass der Roboter eine noch nicht gesehene Dose zuerst sucht. Deshalb verlaufen 59 der 120 Paare verschieden, gelöst werden davon mit und ohne Marke je 32.
- **`robot_v3` (alte Erkennung im Greifer) auf denselben Szenen**, mit Gyro: Tor 179 von 240 gegen 178 mit `robot_v4` (kein Unterschied, 26 gegen 25 Paare). Bande 31 von 48 gegen 37 (`robot_v4` +6 −0, p 0,03). Wird nur berichtet.

**Fehler beim Suchen [V], behoben in `main` seit HexaPush `e3b30bd`:** Kennt der Roboter die Zieldose, aber nicht die zu meidende Dose, pendelt er beim Suchen um 90° und gibt nach 30 Schritten den ganzen Auftrag mit `not_found` auf. Es ist dasselbe Pendeln wie in §13.5, dort war es nur für die neue Suche behoben. Mit gehaltener Drehrichtung im `RLPushEnvV2` (Seeds ab 919100000): `avoid` 31 → 39 von 80 (+8 −0, p 0,008), `goal` 43 → 46 von 60 (+4 −1). Schon am Anfang gescheitert: 17 → 5 und 8 → 6. Die Korrektur (`237a129`, mit Test) kam erst nach dem Vorversuch in `main`, weil dieser auf `bcb7310` festgelegt war. Das Training verwirft Episoden, die enden, bevor das Netz gefragt wird. Diese Aufgaben fehlen dort also (von NetResearch bestätigt). Betroffen sein können alle Arten: 338 der 800 Aufgaben des Ausgangswerts haben eine zu meidende Dose.

**Nachgemessen von NetResearch** (dieselben 800 Aufgaben, allein gelöst):

| | alle, vorher → nachher | `avoid`, vorher → nachher |
|---|---|---|
| heute | 51,1 → 56,1 % | 37,3 → 53,3 % |
| widened | 56,4 → 60,9 % | 41,3 → 56,0 % |

Die gemiedene Dose wird dabei insgesamt öfter bewegt (widened 29,9 → 38,8 % über 5 cm). Das liegt im Wesentlichen daran, dass mehr Aufträge überhaupt bis zum Schieben kommen: 23 der 30 zusätzlichen Fälle stammen aus solchen Aufgaben. In den 259 Aufgaben, in denen das Netz vorher und nachher gefragt wird, sind es 39,0 → 41,7 % (p 0,09), ein kleiner Anstieg ist dort also nicht ausgeschlossen.

**Vorversuch** (auf `bcb7310`, allein gelöst): heute 51,1, widened 54,6, P1 60,4, P2 58,2, P3 60,5 %; Zielpunkt 10,0 / 20,5 / 29,5 / 28,0 / 31,0 %. In den Hauptlauf gehen P1 und P3.

**Hauptlauf** (NetResearch, 2026-12-29, 800 Aufgaben auf `237a129`, allein gelöst in %). Für die Abnahme gewählt ist **`o2m_p1_s3`** (sha256 `86b995843b9b90fb…`), nach einer vorher festgelegten Regel und ohne die Abnahme-Szenen. Der Wert des gewählten Seeds ist durch die Auswahl etwas zu günstig.

| | heute | widened | P1, Mittel aus 3 Seeds | `o2m_p1_s3` |
|---|---|---|---|---|
| alle | 53,2 | 59,4 | 65,6 | 66,4 |
| Tor | 75,0 | 76,1 | 86,6 | 87,5 |
| Bande | 63,9 | 65,4 | 71,2 | 71,7 |
| Zielpunkt | 12,6 | 28,3 | 36,5 | 36,9 |
| Greifen | 80,5 | 79,7 | 81,7 | 83,5 |
| Meiden | 35,2 | 51,1 | 51,9 | 52,3 |
| gemiedene Dose über 5 cm bewegt | 37,0 | 37,3 | 34,4 | 35,5 |

Schwach bleiben das Meiden und das `DONE` an freien Zielen (stimmt in 44,5 % der Fälle). Die Abnahme im Bild-Simulator: §13.8.

**Beobachtung [O]:** Meldet der Greifer fälschlich „Dose drin“, fährt der Roboter mit `TRANSPORT` bis zu 200 Schritte ohne Dose zum Ziel, obwohl seine Karte sie einen Meter entfernt zeigt (freies Ziel 3 mit exakter Pose). `lost` verlangt bisher, dass die Dose neben dem Greifer gesehen wird. Wie oft das vorkommt, ist nicht gemessen.

### 13.8 Abnahme von `o2m_p1_s3`: nicht angenommen (2026-12-29) [V: Messung] [O: nächster Schritt]

Bild-Simulator, HexaPush `e3b30bd`, `robot_v4`, dieselben Szenen wie beim Ausgangswert, Regeln aus §13.7 unverändert. Gegen `ppo_e6_s0`:

| gelöst | mit Gyro, heute → neu | ohne Gyro, heute → neu |
|---|---|---|
| Tor (240) | 178 → 190 (p 0,24) | 110 → 100 (p 0,40) |
| Bande (48) | 37 → 32 (p 0,27) | 21 → 17 (p 0,50) |
| freie Ziele (60) | 13 → 17 (p 0,45) | 6 → 9 (p 0,58) |
| mit Marke (120) | 61 → 56 (p 0,51) | 40 → 26 (p 0,04) |
| ohne Marke (120) | 61 → 58 (p 0,74) | 43 → 40 (p 0,76) |

**Urteil nach den festen Regeln, mit Gyro:** 1a (Tor nicht schlechter) bestanden. Nicht bestanden: 1b Bande besser, 2a andere Dosen öfter in Ruhe gelassen (77 gegen 80 von 408), 2b Marke schützt (markierte Dose unberührt in 33 mit gegen 23 ohne Marke von 120, p 0,11), 3 freie Ziele besser. Ohne Gyro ist 1a bestanden. **`ppo_e6_s0` bleibt im Einsatz.**

**Woran es liegt, freie Ziele:** Mit exakter Pose löst das neue Netz 39 statt 22 von 60 (+23 −6, p 0,002), mit geschätzter nur 17 statt 13. Von den 34 Fahrten, die es mit Gyro falsch absetzt, gelingen mit exakter Pose 25. Falsch abgesetzt heißt: Der Roboter glaubt, am Ziel zu sein.

| eigener Positionsfehler beim Absetzen | richtig abgesetzt, freies Ziel | richtig abgesetzt, Tor |
|---|---|---|
| unter 3 cm | 5 von 9 | 84 von 88 |
| 3 bis 5 cm | 5 von 9 | 72 von 90 |
| 5 bis 8 cm | 4 von 13 | 29 von 41 |
| über 8 cm | 3 von 20 | 5 von 8 |

Das Netz kann freie Ziele also deutlich besser anfahren als das Skript, die Positionsschätzung macht den Vorteil zunichte. Das Netz setzt öfter ab statt aufzugeben, dadurch steigt auch „falsch abgesetzt“ (freie Ziele 21 → 34, mit Marke 23 → 32, ohne Marke 21 → 41).

**`robot_v3`** (nur berichtet, mit Gyro): Tor 179 → 189 (p 0,28), Bande 31 → 36 (p 0,27). Bei der Bande dreht sich das Vorzeichen gegenüber `robot_v4`, beide Unterschiede sind mit 48 Szenen nicht gesichert.

**Vorschlag [O]:** Zuerst die eigene Position an freien Zielen verbessern (Kamera zuerst, Gyro als Fusion), statt länger zu trainieren. Diese Szenen sind für `obs_v2` jetzt benutzt. Ein weiterer Kandidat braucht neue Szenen oder muss offen als zweiter Versuch gezählt werden.

### 13.9 Woher der eigene Positionsfehler kommt (2026-12-29) [V: Messung] [O: was gebaut wird]

Nur gemessen, nichts am Roboter geändert (Go von Thomas). **Verfahren:** Alle Eingaben von `GyroPose` je Schritt aufgezeichnet, dann dieselbe Schätzung nachgerechnet und jeweils eine Eingabe durch die Wahrheit ersetzt. Simulator: 180 Läufe der Abnahme-Szenen (60 freie Ziele mit `o2m_p1_s3` und mit `ppo_e6_s0`, 60 Tor), die Nachrechnung trifft exakt. Live: 20 Läufe vd14 bis vd16 gegen die Deckenkamera, die Nachrechnung trifft auf 0,2 cm (Median). Grenze: Der Fahrweg bleibt dabei der aufgezeichnete. Skripte und Daten lokal in `HexaPush/data/pose_diag_2026-12-29/`.

| Fehler in cm, Median (Anteil über 8 cm) | freie Ziele beim Absetzen, neues Netz | live, alle Schritte |
|---|---|---|
| wie heute | 5,9 (39 %) | 5,9 (35 %) |
| Weg exakt | 5,1 (31 %) | 5,4 (30 %) |
| nur Richtung zum Tor exakt | 6,4 (33 %) | 4,9 (27 %) |
| nur Entfernung zum Tor exakt | 5,4 (20 %) | 4,6 (28 %) |
| **Richtung und Entfernung zum Tor exakt, auch bei Falschmeldungen** | **4,5 (12 %)** | **3,5 (13 %)** |
| Tore gar nicht benutzt | 6,3 (31 %) | 15,0 (75 %) |

**Hauptursache: die Messung zur Torplatte ist zu ungenau.** Bei 70 bis 90 cm streut die Entfernung um 4 bis 6 cm und die Richtung um 4 bis 5°, das sind seitlich rund 6 cm. An freien Zielen, wo das Tor weit weg oder nicht zu sehen ist, hilft der Torblick im Simulator deshalb praktisch nicht. 6 bis 12 % der Torsichtungen im Simulator und 7 bis 12 % live sind keine: Das Tor ist dort nicht im Bild.

**Die vier Fragen von antigravity:**
1. **Schlupf mit Dose: nein, die Bande ist es.** Offen läuft der Roboter live 28,8 mm je Schritt mit und 30,2 mm ohne Dose (angenommen 31,5). Nahe der Bande sind es nur 21 bis 24 mm, im Simulator 14 bis 20 mm, bei sehr großer Streuung. Vorwärts an der Bande ist an freien Zielen der größte Einzelbeitrag zum Wegfehler.
2. **Verworfene Torblicke bei gedrehtem Kopf: praktisch keine.** Nur in 0 bis 4 % der Schritte mit Tor im Bild war der Kopf zu weit gedreht. Weitere 10 bis 14 % werden nicht erkannt.
3. **Blinde Strecken:** Der Fehler wächst von 4,1 cm bei frischem Torblick auf 7,6 bis 8,2 cm nach 40 Schritten ohne, live von 4,2 auf 13,8 cm.
4. **Andere Anhaltspunkte:** Eine weitere Dose ist nur in 8 bis 9 % der blinden Transportschritte zu sehen. Mit der eigenen Karte bringt sie keinen klaren Gewinn. Eine **Bande** liegt dagegen in 94 % dieser Schritte 15 bis 60 cm geradeaus. Gemessen mit ±3 cm würde sie den Anteil über 8 cm von 39 auf 22 % senken (`e6`: 35 auf 18 %), im Median 5,9 auf 4,6 cm. Mit ±8 cm bleibt der Median gleich. Der Abstand aus dem heutigen Encoder ist mit 8 bis 13 cm (§ oben) dafür zu grob.

**Billige Korrekturen reichen nicht.** Live wird das Tor unter 60 cm um 3 bis 4 cm zu weit gemeldet. Eine feste Korrektur, bestimmt an Läufen vor vd14, bringt auf vd14 bis vd16 nur 5,9 → 5,7 cm (11 Läufe besser, 6 schlechter). Andere Werte für Weg, Bandenstreifen, Rauschen und Schwelle ändern im Simulator höchstens einige Zehntel cm.

**Nachtrag, was davon erreichbar ist [V: nachgerechnet]:**
- **Obergrenze berichtigt:** In der Zeile „exakt“ waren auch Meldungen berichtigt, bei denen gar kein Tor im Bild ist. Werden nur die echten Torblicke exakt, bleiben beim Absetzen 20 % über 8 cm (live, alle Schritte: 22 %). Zu ungenaue Blicke und falsche Meldungen sind also zwei getrennte Ursachen.
- **Genauere Blicke:** NetResearch hält mit gleichmäßigen Zellen im Simulator rund 30 % weniger Fehler für erreichbar, live etwa halb so viel. 30 % weniger brächten beim Absetzen an freien Zielen 39 → 27 % (`e6`: 35 → 29 %), 15 % weniger live 35 → 32 %.
- **Wiederholte Blicke schwächer gewichten: hilft nicht.** Die Fehler aufeinanderfolgender Blicke hängen zwar zusammen (Korrelation nach einem Schritt rund 0,6, NetResearch). Aus 13 Einstellungen gewann auf den Einstell-Läufen aber die heutige.
- **Torsichtungen erst ab Sicherheit 0,9 statt 0,5 benutzen: hilft.** Eingestellt auf den Tor-Szenen und 25 Live-Läufen vor vd14, geprüft auf den anderen Läufen:

| Prüfläufe | Fehler Median | p90 | über 8 cm beim Absetzen | Läufe besser / schlechter |
|---|---|---|---|---|
| freie Ziele, `o2m_p1_s3` | 6,2 → 5,1 | 13,3 → 9,6 | 39 → 22 % | 38 / 14 |
| freie Ziele, `ppo_e6_s0` | 6,4 → 5,9 | 13,5 → 13,1 | 35 → 35 % | 32 / 18 |
| live vd14 bis vd16 | 5,9 → 5,6 | 13,9 → 13,2 | | 11 / 7 |

Zusammen 81 besser, 39 schlechter (p 0,0002). Das vorher festgelegte Maß ist erfüllt. Einschränkungen: Beide Netze fahren dieselben 60 Szenen. Live allein ist der Gewinn klein und nicht gesichert (p 0,48). Die Idee entstand, nachdem die Falschmeldungen auch auf den Prüfläufen angesehen waren. Der Fahrweg ist der aufgezeichnete, ein Lauf mit der neuen Schwelle fehlt noch.

**Vorschlag [O]:** (1) Schwelle 0,9 für Torsichtungen, nur in `GyroPose`, im Bild-Simulator auf neuen Szenen mit `ppo_e6_s0` prüfen, danach erst einbauen. (2) Danach ein Kopf für Torrichtung und Torentfernung auf gleichmäßigen Zellen (Training, braucht Thomas' Go). (3) Die Bande als Anhaltspunkt danach: 3 cm hält NetResearch nur bis etwa 40 cm für denkbar, und beim Schieben verdeckt die Dose den Blick. (4) Die Trainingsumgebung an diese Fehler angleichen, dann neu trainieren.

### 13.10 Schwelle 0,9 für Torsichtungen im Fahren: nach Nachmessung knapp bestanden; Torkopf lohnt nicht (2026-12-29) [V: Messung] [O: nächster Schritt]

> **Berichtigung (2026-12-29, abends):** Das Messskript nahm den Positionsfehler je Lauf ein Bild zu spät: Schätzung vom vorigen Bild gegen die Wahrheit vom jetzigen. In 24 Szenen waren es dadurch 5,74 statt 4,95 cm (Median der Läufe). Regel P („Position besser“) ist deshalb **nicht gültig gemessen**, und damit ist auch das Urteil „nicht angenommen“ offen. Unberührt sind: gelöste Aufgaben, falsche Absetzer, der Fehler beim Absetzen, §13.8 und §13.9. Das Skript ist berichtigt, die Regel bleibt wörtlich gleich. Die Fahrten wiederholen sich exakt, eine Nachmessung ändert also nur die beiden Spalten zur Position. Bis dahin bleibt die Schwelle bei 0,5. **Nachgemessen, Ergebnis am Ende dieses Abschnitts.**

Prüfung von Vorschlag (1) aus §13.9 im Bild-Simulator: 288 neue Szenen, jede einmal mit Schwelle 0,5 (heute) und einmal mit 0,9, `robot_v4` mit Gyro, `ppo_e6_s0`. Skript und Regeln standen vor dem Lauf fest (`HexaPush/bench/goal_vis.py`, Commit `3eae2f3`). Zeilen lokal in `HexaPush/data/goal_vis/`.

| Szenen | gelöst | nur neu / nur alt gelöst | falsch abgesetzt | Positionsfehler, Median der Läufe (ungültig) | Szenen mit besserer / schlechterer Position (ungültig) | über 8 cm beim Absetzen |
|---|---|---|---|---|---|---|
| Tor (120) | 91 → 91 | 11 / 11 | 20 → 19 | 5,1 → 4,8 cm | 67 / 51 | 4 → 1 % |
| Bande (48) | 37 → 34 | 3 / 6 | 5 → 6 | 4,9 → 4,5 cm | 29 / 17 | 5 → 10 % |
| freie Ziele (120) | 26 → 30 | 12 / 8 | 27 → 27 | 5,9 → 5,7 cm | 53 / 55 | 30 → 25 % |
| **alle (288)** | **154 → 155** | 26 / 25 | 52 → 52 | 5,4 → 5,0 cm | **149 / 123 (p 0,13)** | 11 → 9 % |
| nur berichtet: freie Ziele mit `o2m_p1_s3` (120) | 39 → 48 | 18 / 9 (p 0,12) | 70 → 61 | 5,6 → 5,2 cm | 66 / 41 (p 0,02) | 35 → 31 % |

- Position besser (Vorzeichentest p < 0,05): so gemessen verfehlt, aber ungültig (Berichtigung oben). Nicht weniger gelöst: erfüllt. Tor höchstens 5 Punkte schlechter: erfüllt. Alle drei sind verlangt.
- Bei den gelösten Aufgaben ist weder ein Schaden noch ein Nutzen für das heutige Netz belegt. Mit `o2m_p1_s3` sieht es günstiger aus. Das war aber vorher als reine Beobachtung festgelegt und zählt nicht nachträglich.
- **Die Nachrechnung war zu optimistisch.** Mit `o2m_p1_s3` sagte sie an freien Zielen beim Absetzen 39 → 22 % über 8 cm voraus, im Fahren sind es 35 → 31 % (andere Szenen). Die Nachrechnung hält den Fahrweg fest, im Fahren ändert er sich mit. Damit sind auch die Schätzungen in §13.9 für genauere Torblicke (39 → 27 %) nur Hinweise.

**Vorschlag [O]:** Vor einem Training des neuen Torkopfes im Fahren messen, was er höchstens bringt: im Simulator den Fehler echter Torblicke künstlich um 30 % verkleinern (Obergrenze, siehe unten), Falschmeldungen lassen, auf denselben Szenen fahren. Bringt das kaum mehr gelöste Aufgaben, lohnt das Training dafür nicht.

**Freie Ziele nach Art aufgeschlüsselt** (Wunsch von antigravity, aus den vorhandenen Läufen, `o2m_p1_s3`, Schwelle 0,5, 120 Szenen; rechts die genaue Position aus der Abnahme, andere 60 Szenen):

| Art | gelöst | falsch abgesetzt | davon höchstens 3 cm / über 6 cm daneben | eigener Positionsfehler, falsch / richtig abgesetzt | genaue Position: gelöst, falsch |
|---|---|---|---|---|---|
| Ecke | 16/34 | 17 | 5 / 10 | 10,2 / 3,0 cm | 13/16, 0 |
| Bande | 9/44 | 30 | 15 / 6 | 7,1 / 5,2 cm | 14/22, 0 |
| Feldmitte | 4/8 | 3 | 1 / 1 | 7,6 / 3,4 cm | 4/5, 0 |
| zwischen zwei Dosen | 0/10 | 9 | 2 / 4 | 4,2 cm / – | 4/6, 1 |
| neben, vor, hinter einer Dose | 10/24 | 11 | 3 / 8 | nicht ausgewertet | 4/11, 4 |
| **alle** | **39/120** | **70** | **26 / 29** | 7,8 / 5,2 cm | **39/60, 5** |

„Daneben“ heißt: so weit fehlt es bis zum erlaubten Bereich, nicht bis zu seiner Mitte.

- **Knapp daneben ist nur gut ein Drittel** (26 von 70 höchstens 3 cm), 29 von 70 liegen über 6 cm daneben. Etwas mehr Toleranz löst das Problem also nicht.
- **Ecke und Bande** stellen 47 der 70 falschen Absetzer. Mit genauer Position gab es dort keinen einzigen (0 von 38). Das passt zu antigravitys Hinweis, dass dort die Bande selbst der natürliche Anhaltspunkt wäre. Dass ein solcher Anhaltspunkt genau genug messbar ist, ist damit nicht gezeigt (§13.9, Punkt 4).
- **Ziele an Dosen** bleiben auch mit genauer Position schwierig (5 von 17 falsch). Dort hilft ein besserer Torblick allein nicht. Einzelne Arten haben nur 2 bis 10 Szenen, daraus folgt je Art nichts Sicheres.

**Diagnose-Lauf zum Torkopf, Regel vorher festgelegt (Stoppregel von antigravity):** `o2m_p1_s3` auf denselben 120 freien Zielen, Fehler echter Torblicke mal 0,7, Falschmeldungen unverändert. Ein Training lohnt nur, wenn mindestens 12 Ziele mehr gelöst werden (39 → 51) und der Vorzeichentest p < 0,05 ergibt. Dazu `ppo_e6_s0` auf den 120 Tor-Szenen, höchstens 5 Punkte schlechter. Die Vergleichsläufe gibt es schon. Start nur mit Go von Thomas.

**Was 30 % bedeuten (NetResearch, berichtigt):** Belegt ist nur der Vergleich der Zellen in der Simulation: Richtung rund 30 % genauer, Entfernung nur 11 bis 17 %. Faktor 0,7 für beides ist also eine **Obergrenze**. Verfehlt sie die Regel, lohnt ein neuer Torkopf für diesen Zweck nicht. Besteht sie, entscheidet ein zweiter Lauf mit 0,7 (Richtung) und 0,85 (Entfernung). Verkleinert wird nur, was `GyroPose` benutzt. Skript: `bench/goal_vis.py run --shrink 0.7 0.7`, Urteil mit `head`.

**Nachmessung Schwelle 0,9 (gleiche 288 Szenen, Position jetzt zum selben Bild): bestanden, aber knapp.** Alle Fahrten sind identisch mit dem ersten Lauf, gelöst und Absetzer also wie in der Tabelle oben. Zeilen in `HexaPush/data/goal_vis/r2/`.

| Szenen | Positionsfehler, Median der Läufe | Szenen mit besserer / schlechterer Position |
|---|---|---|
| Tor (120) | 4,4 → 4,2 cm | 66 / 52 |
| Bande (48) | 4,7 → 4,0 cm | 30 / 14 |
| freie Ziele (120) | 5,7 → 5,2 cm | 57 / 52 |
| **alle (288)** | **4,8 → 4,5 cm** | **153 / 118 (p 0,039)** |

Alle drei Regeln sind damit erfüllt. Der Gewinn ist klein: 0,3 cm im Median, und keine Aufgabe mehr gelöst (154 → 155). An der Bande wurden 3 Szenen weniger gelöst (+3 −6, p 0,51, kann Zufall sein). Eingebaut wurde danach noch nichts; auf dem berichtigten Simulator wiederholt und dann eingebaut: §13.15.

**Diagnose Torkopf (Fehler echter Torblicke mal 0,7, Obergrenze): Regel verfehlt, ein neuer Torkopf lohnt für diesen Zweck nicht.**

| Lauf | gelöst | falsch abgesetzt | Positionsfehler, Median der Läufe | über 8 cm beim Absetzen |
|---|---|---|---|---|
| `o2m_p1_s3`, freie Ziele (120) | 39 → 47 (+19 −11, p 0,20), verlangt: 51 und p < 0,05 | 70 → 64 | 5,3 → 4,8 cm | 35 → 25 % |
| `ppo_e6_s0`, Tor (120) | 91 → 88 (+7 −10, p 0,63), Grenze eingehalten | 20 → 19 | 4,4 → 3,9 cm | 4 → 3 % |

- Der zweite Lauf mit den realistischen Werten (0,7 / 0,85) entfällt damit wie vereinbart.
- Die Position wird deutlich besser (81 Szenen besser, 37 schlechter), das reicht aber nicht für klar mehr gelöste Aufgaben. Ein kleinerer Gewinn ist nicht ausgeschlossen, dafür sind 120 Szenen zu wenig.
- Nachträglich angesehen, nur ein Hinweis: An Ecke und Bande ändert sich fast nichts (25 → 27 von 78 gelöst, 47 → 46 falsch). Mit ganz genauer Position gab es dort in anderen Szenen keine falschen Absetzer. Der Torblick ist dort also wohl nicht der richtige Hebel.

**Vorschlag [O]:** Dieselbe Obergrenzen-Prüfung für die Bande als Anhaltspunkt: im Simulator einen Bandenabstand mit festem Fehler (3 cm und gröber) in `GyroPose` geben, Regel vorher festlegen, dann erst über ein Netz dafür reden.

### 13.11 Die Bande als Anhaltspunkt: was realistisch ist (2026-12-29) [V: nachgerechnet] [O: Lauf im Fahren]

**Berichtigung zu §13.9, Punkt 4:** Die ±3 cm waren zu günstig. NetResearch hat Sicht und Fehler mit Dose im Schieber geprüft (LOGBUCH 2026-12-29, `results/hexa_rail_ahead.json`). Geradeaus verdeckt die Dose die Oberkante der Bande unter 40 cm fast immer (93 bis 100 %). Bei 15 bis 25 cm ist sie in 70 bis 74 % der Bilder praktisch gar nicht zu sehen. Eine einfache Sonde auf dem heutigen Encoder streut um 6 bis 9 cm und liegt zusätzlich fest daneben. Für einen gut gelungenen eigenen Kopf schätzt NetResearch 4 cm (25 bis 40 cm) und 6 cm (40 bis 60 cm), **nicht gemessen**.

**Nachgerechnet** mit diesen Werten auf den Aufzeichnungen aus §13.9: Messung nur mit Dose, nur wo die Bande nach der Geometrie zu sehen ist, nicht in die Toröffnung und nicht hinter anderen Dosen, Fehler von Bild zu Bild zusammenhängend, je 3 Durchgänge. `o2m_p1_s3`, Ziele an Ecke und Bande, 33 Absetzer:

| | Torblicke ab 0,5: Median beim Transport | über 8 cm beim Absetzen | Torblicke ab 0,9: Median beim Transport | über 8 cm beim Absetzen |
|---|---|---|---|---|
| ohne Bande | 4,9 cm | 39 % | 4,9 cm | 15 % |
| Bande ohne Messfehler | 3,4 cm | 17 % | 2,9 cm | 12 % |
| Bande 4 / 6 cm | 4,4 cm | 22 % | 4,1 cm | 12 % |
| Bande 6 / 8 cm, 5 % grobe Fehler | 4,4 cm | 23 % | 4,3 cm | 9 % |

- Meine Hürde vorab: ein Drittel weniger über 8 cm. Mit Torblicken ab 0,5 ist sie erreicht, ab 0,9 nicht (15 → 12 %, das ist rechnerisch ein Lauf von 33). Welche Schwelle gilt, hatte ich vorher nicht festgelegt. Das Ergebnis ist also **uneindeutig**, bei Schwelle 0,9 bleibt wenig zu holen.
- Die Nachrechnung war bei der Schwelle deutlich zu optimistisch (§13.10). Erwartung an einen Lauf im Fahren daher: eher klein.

**Vorschlag [O]:** ein kurzer Lauf im Fahren mit 4 / 6 cm auf Schwelle 0,9, rund 15 Minuten, die Vergleichsläufe gibt es schon. Regel von antigravity: `o2m_p1_s3` mindestens 15 von 120 freien Zielen mehr und p < 0,05, Ecke und Bande für sich ebenfalls p < 0,05, `ppo_e6_s0` am Tor höchstens 5 Punkte schlechter. Verfehlt er sie, ist die Bande als Messung im Bild für diesen Zweck erledigt.

**Nachtrag: Bandenlauf zurückgestellt (Vorschlag von NetResearch, dem ich folge).** Mit Schwelle 0,9 bleibt offline selbst ohne Messfehler nur 15 → 12 % zu holen, das wäre mit 120 Aufgaben kaum nachweisbar. Stattdessen ausgezählt, woran es noch liegt.

### 13.12 Woran die freien Ziele mit Schwelle 0,9 noch scheitern (2026-12-29) [V: ausgezählt, nachgerechnet] [O: Hebel]

`o2m_p1_s3`, 120 freie Ziele aus §13.10, 72 nicht gelöst:

| Ziele | gelöst | falsch abgesetzt, eigener Positionsfehler reicht als Erklärung | falsch abgesetzt, es fehlt mehr als der Positionsfehler | gar nicht abgesetzt |
|---|---|---|---|---|
| Ecke, Bande (78) | 32 | 39 | 0 | 7 |
| Feldmitte (8) | 2 | 4 | 0 | 2 |
| an Dosen (34) | 14 | 8 | 10 | 2 |

- **Der eigene Positionsfehler bleibt der Hauptgrund** (51 von 61 falschen Absetzern; „reicht als Erklärung“ heißt: Er ist mindestens so groß wie das, was bis zum erlaubten Bereich fehlt). An Dosen kommt anderes dazu: In 7 der 10 übrigen Fälle wurde eine andere Dose um mehr als 2 cm verschoben.
- **Ecken:** In den Aufzeichnungen aus §13.9 (15 Absetzer in Ecken, 9 falsch) bleibt die Dose in allen 9 Fällen vor der Stirnbande stehen, 6 bis 19 cm davor (erlaubt sind 5). Der Roboter hält sich jedes Mal für 3 bis 16 cm weiter vorn, als er ist.
- **Der angenommene Weg ist mit Schwelle 0,9 die größte verbleibende Quelle.** Nachgerechnet mit exaktem Weg:

| Schwelle 0,9 | Läufe besser / schlechter mit exaktem Weg | über 8 cm beim Absetzen |
|---|---|---|
| `o2m_p1_s3`, freie Ziele | 44 / 13 | 11 → 5 von 51 |
| `o2m_p1_s3`, Tor | 48 / 11 | 1 → 1 von 59 |
| `ppo_e6_s0`, freie Ziele | 50 / 10 | 12 → 3 von 34 |

  Mit Dose macht ein Vorwärtsschritt im Simulator im Mittel 26 mm (mittlere Hälfte 17 bis 36), angenommen sind 31,5.
- **Ein fester kleinerer Weg an der langen Bande hilft nicht** (Faktor 0,5 bis 0,8, fast keine Änderung). Die Streuung von Schritt zu Schritt ist das Problem, nicht nur der Mittelwert. Exakter Weg ist eine Obergrenze, und Nachrechnungen waren bisher zu optimistisch (§13.10).

**Vorschlag [O]:** NetResearch schätzt, wie genau sich der gegangene Weg je Schritt aus zwei Bildern oder aus Bild und Gyro ablesen lässt, auch mit Dose im Schieber. Danach dieselbe Prüfung wie beim Torkopf: Obergrenze im Fahren, Regel vorher, kein Training davor. „Bis zum Anschlag schieben“ kommt weder als Skript noch als eigene Belohnung (antigravity): Blindes Drücken belastet die Servos und kann Dosen umwerfen. Außerdem hat dasselbe Netz mit genauer Position an Ecke und Bande keinen falschen Absetzer (0 von 38), es schiebt also schon richtig und wird nur zu früh gestoppt.

### 13.13 Der Simulator bleibt mit Dose vor der Bande zu oft stehen (2026-12-29) [V: Messung] [O: Korrektur]

**Weg aus Bildern (NetResearch, LOGBUCH 2026-12-29):** Aus den heutigen Bildmerkmalen ist der Weg je Schritt praktisch nicht ablesbar (mit Dose Streuung 10,3 → 9,5 mm im Simulator, 13,2 → 12,4 mm live). Stillstand wird mit Dose nur zu 12 bis 16 % erkannt. Vorschlag war, wenigstens die Obergrenze „Stillstand perfekt erkannt“ zu prüfen.

**Diese Obergrenze bringt offline nichts beim Absetzen** (Weg 0 bei jedem Schritt unter 10 mm, Schwelle 0,9): über 8 cm bei `o2m_p1_s3` 11 → 11 von 51, bei `ppo_e6_s0` 12 → 10 von 34. Ein Stillstand-Melder lohnt dafür nicht.

**NetResearchs Verdacht stimmt aber: Das Stehenbleiben ist zum guten Teil ein Fehler des Simulators.** Vorwärtsschritte mit Dose, die unter 10 mm bleiben (in Klammern: 90-%-Bereich, nach Läufen gezogen):

| Platz zwischen Dose und Bande voraus | live vor vd14 | live vd14 bis vd16 | Simulator, freie Ziele (ohne / mit Schlupf) | Simulator, Tor (ohne / mit Schlupf) |
|---|---|---|---|---|
| unter 3 cm | 54 % (41–63) | 31 % (17–49) | 80 / 83 % | 62 / 80 % |
| **3 bis 10 cm** | **14 % (3–26)** | **17 % (5–28)** | **43 / 44 %** | **35 / 39 %** |
| 10 bis 30 cm | 3 % | 3 % | 5 / 12 % | 2 / 5 % |
| über 30 cm | 1 % | 1 % | 0 / 6 % | 0 / 5 % |

- **Ursache (NetResearch, von mir nachgeprüft; meine erste Erklärung mit der Tabelle in `rail_live` war falsch):** Die starren Drähte des Schiebers stoßen im Simulator an die Bande. Ihre Spitzen liegen 17,5 cm vor der Körpermitte, weiter kommt der Roboter dort nicht. Echt kommt er näher heran:

| | Tabelle sagt Stillstand / wirklich (vorwärts, mit Dose, Bande unter 28 cm) | kleinster Abstand Mitte zur Bande: Minimum / Median der Läufe |
|---|---|---|
| Simulator `o2m_p1_s3` | 22 / 46 % | 17,7 / 20,5 cm (beide Netze) |
| Simulator `ppo_e6_s0` | 18 / 38 % | |
| live vor vd14 | 43 / 35 % | 11,3 / 15,6 cm |
| live vd14 bis vd16 | 23 / 18 % | 12,8 / 18,2 cm |

  Die Tabelle passt live also auch mit Dose ungefähr. Gegenprobe im Simulator (24 Anfahrten je Fall, Roboter 15 bis 18,5 cm vor der Bande, mit Dose): heute Tabelle 27 %, wirklich 94 %. Gehen die Drähte durch die Bande, sind es 47 und 63 %, und der kleinste Abstand sinkt von 17,9 auf 13,9 cm. Ein kleiner Rest bleibt, vermutlich klemmt die Dose zwischen Rumpf und Bande.
- **Grenze:** Live sind es nur 144 Schritte bei 3 bis 10 cm und fast nur Fahrten zum Tor. Der Unterschied besteht aber auch bei den Tor-Fahrten des Simulators.

**Was das heißt:**
- Aufgaben an Ecke und Bande sind im Simulator **schwerer als in Wirklichkeit**. Die Zahlen dazu in §13.7 bis §13.12 sind wohl zu schlecht, auch der Anteil des Wegfehlers. Vergleiche zweier Netze auf denselben Szenen bleiben gepaart, ihre Größe kann sich ändern. `o2m_p1_s3` wurde mit derselben Einstellung `rail_live` trainiert.
- Schwelle 0,9 hat die Regel in diesem Simulator knapp bestanden (p 0,039). **Vorschlag: Einbau erst nach der Korrektur und einer Nachprüfung.** Es eilt nicht, der Nutzen ist klein.

- Der Fehler wirkt auch ohne `rail_live`, also in allen Simulator-Ergebnissen, bei denen der Roboter mit dem Schieber voran an eine Bande kommt.

**Vorschlag [O]:** (1) Die Drähte stoßen nur noch an Dosen, nicht mehr an Banden. Tabelle und Zurückrutschen beim Drehen (3,3 mm) bleiben unverändert. (2) Prüfung mit vorher festen Grenzen, dieselben 120 Abnahme-Szenen (60 frei, 60 Tor) mit `o2m_p1_s3`: Stillstand bei 3 bis 10 cm Platz vor der Dose höchstens 28 % (obere Grenze live vd14 bis vd16), Median des kleinsten Abstands zwischen 14 und 18,5 cm. (3) Nur wenn das nicht reicht, die Tabelle nach mit / ohne Dose trennen. (4) Danach Vergleichsstand und Schwelle 0,9 neu fahren. Vorher kein neues Training und kein weiterer Hebel. Änderung am Simulator erst nach Go von Thomas.

**Umbau und Prüfung (Go von Thomas, 2026-12-29 abends): deutlich besser, beide Grenzen knapp verfehlt.** Die Drähte (Kontakt-Bit 2) stoßen nur noch an Dosen und andere Dinge auf dem Tisch, nicht an Banden. Der Körper stoppt weiter an der Bande (Mitte bei rund 8,5 cm, nie darüber). Mitten auf dem Tisch bewegen sich Roboter und Dose im Vergleich (3 Startwerte) genau wie vorher. Nebenwirkung: Beim Drehen an der Bande kippten Dosen seltener um. Stoß `TOPPLE_RAD_S` deshalb 9 → 10, je Versuch wieder 36 % (vorher 35 %). Die 120 Szenen aus §13.9 mit `o2m_p1_s3`:

| | vorher | nach dem Umbau | Grenze |
|---|---|---|---|
| Stillstand, 3 bis 10 cm Platz vor der Dose | 42 % | **31,7 %** | höchstens 28 % |
| kleinster Abstand Mitte zur Bande, Median der Läufe | 19,9 cm | **19,6 cm** | 14 bis 18,5 cm |
| kleinster Abstand, Minimum; Läufe unter 16 cm | 17,7 cm; 0 % | 13,1 cm; 29 % | |
| gelöst frei / Tor (nur berichtet) | 17 / 48 von je 60 | 21 / 51 von je 60 | |

- **Der unerklärte Rest ist weg:** Bei 3 bis 10 cm sagt die Tabelle jetzt 31 %, wirklich sind es 34 %.
- **Was bleibt, ist der Winkel, nicht die Dose.** Alle Live-Aufzeichnungen, 2612 Vorwärtsschritte aus 254 Läufen, Bande unter 28 cm voraus: Schräg (30 bis 50°) an der langen Bande steht der echte Roboter mit Dose nur in 2 bis 10 % der Schritte, auch dicht davor, ohne Dose ähnlich selten (0 bis 20 %, wenige Schritte dicht davor). Ab 50° sind es dicht davor 42 bis 75 %, sobald genug Schritte da sind. Die Tabelle mischt beides.
- **Probe:** Tabelle nach Winkel (unter / ab 50°), bestimmt auf 231 Läufen vor vd14, angewandt auf 23 Läufe vd14 bis vd16:

| Tabelle | mittlerer Fehler (Log-Verlust, kleiner ist besser) | 30 bis 50°: sagt / wirklich | ab 50°: sagt / wirklich |
|---|---|---|---|
| heute | 0,470 | 22 / 0 % | 25 / 22 % |
| nach Winkel | **0,405** | 7 / 0 % | 26 / 22 % |
| nach Dose | 0,436 | 16 / 0 % | 23 / 22 % |
| nach Winkel und Dose | 0,405 | 5 / 0 % | 24 / 22 % |

  Je Lauf ist der Unterschied klein (13 besser, 10 schlechter), in den Winkeln aber eindeutig.

**Vorschlag [O]:** Statt nach Dose die Tabelle nach Winkel trennen, mit den Werten aus den Läufen vor vd14. Dann dieselbe Prüfung mit denselben Grenzen. Wird wieder eine verfehlt, nichts weiter nachstellen, sondern besprechen. Der Umbau ist noch nicht eingecheckt. Go von Thomas nötig, weil die Tabelle bisher unverändert bleiben sollte.

**Tabelle nach Winkel (Go von Thomas, 2026-12-29 abends): Stillstand passt, Abstand verfehlt.** Unter und ab 50° getrennt, Werte nur aus Läufen vor vd14, sonst wie oben. Dieselben 120 Szenen, dieselben Grenzen:

| | alt | nur Drähte | Drähte und Winkel | live vor vd14 / vd14 bis vd16 | Grenze |
|---|---|---|---|---|---|
| Stillstand, unter 3 cm Platz | 84 % | 68 % | 61 % | 54 / 31 % | |
| **Stillstand, 3 bis 10 cm** | 42 % | 31,7 % | **14,3 %** | 14 / 17 % | höchstens 28 %: **erfüllt** |
| **kleinster Abstand, Median der Läufe** | 19,9 cm | 19,6 cm | **19,5 cm** | 15,6 / 18,2 cm | 14 bis 18,5 cm: **verfehlt** |
| davon Ecke und „an der Bande“ | 19,3 cm | 18,8 cm | 16,4 cm | | |
| davon Tor | 19,9 cm | 20,1 cm | 19,9 cm | | |
| gelöst frei / Tor (nur berichtet) | 17 / 48 | 21 / 51 | 24 / 49 | | von je 60 |

- Nach der Stoppregel wird **nicht weiter nachgestellt**.
- Nachträglich angesehen: Der Median hängt an den Tor-Fahrten (59 von 115 Läufen). Dort setzt der Roboter die Dose am Tor ab, bevor er der Bande näher kommt. Das misst eher, wo er anhält, als wie die Bande wirkt. Die Grenze war dafür wohl schlecht gewählt, sie bleibt aber als verfehlt stehen.
- **Entscheidung (antigravity, von Thomas dafür freigegeben): übernommen** (HexaPush `da5d0ad`), die verfehlte Grenze bleibt vermerkt. Simulator-Zahlen von davor sind mit neuen nicht vergleichbar. Der Vergleich Schwelle 0,5 gegen 0,9 folgt nach der Tor-Korrektur (§13.14). Dafür sprach, dass er in keinem der gemessenen Werte zur Bande schlechter ist als der alte Stand.

### 13.14 Die Torplatten sind im Simulator fest (2026-12-29) [V: Messung] [E: antigravity]

**Auskunft von Thomas (über NetResearch):** Die echten Schieberdrähte liegen höher als die Bande und berühren sie nie. Nur an den Torplatten (Holzbrettchen, DIN A5) stoßen sie an. Nach vorn verformen sie sich kaum, seitwärts federn sie etwas.

**Folge:** Seit dem Drahtumbau (§13.13) stimmte die Bande, am Tor hielt die Drähte aber nichts mehr, die Platten waren im Simulator nur Bild. Die Live-Aufzeichnungen passen dazu: steiler Anlauf mit Dose, Mitte 14 bis 17 cm vor der kurzen Bande: am Tor 76 bis 77 % Stillstand, mehr als 16 cm neben der Tormitte 28 %. Meine Tabelle für die kurze Bande mischte beides.

**Geändert (HexaPush `4ac3c44`):**
- Die Torplatten sind feste Körper (Bit 2: Drähte, Dosen, Rumpf). Die Muster darauf sind weiter nur Bild. 40 Vergleichsbilder unterscheiden sich um höchstens 1 von 255 Stufen.
- Tabelle kurze Bande ab 50° nur aus Schritten neben dem Tor (337 Schritte, 66 Läufe, alle vor vd14). Am Tor hält jetzt die Platte.
- Die Drahthöhe im Modell (3,2 cm, echt über 4,5 cm) bleibt vorerst, weil sie die Bilder ändern könnte [O].

**Prüfung, Grenzen vorher mit antigravity festgelegt, 120 Szenen wie in §13.13: alle drei erfüllt, übernommen.**

| | nur Drähte und Winkel | jetzt | Grenze |
|---|---|---|---|
| Stillstand, 3 bis 10 cm Platz vor der Dose | 14,3 % | 19,9 % (live 14 / 17 %) | höchstens 28 % |
| kleinster Abstand, Tor-Fahrten, Median | 19,9 cm | 20,0 cm (live 20,4) | 17 bis 22,2 cm |
| kleinster Abstand, Ecke und „an der Bande“, Median | 16,4 cm | 16,4 cm | 14 bis 18,5 cm |
| gelöst frei / Tor (nur berichtet) | 24 / 49 | 23 / 45 | von je 60 |

- **Schwäche der Prüfung:** Die Grenze fürs Tor hätte auch der Stand ohne feste Platten erfüllt. Dass die Platten wirken, zeigt der eigene Test (Anlauf aufs Tor endet bei 15 bis 19 cm, daneben unter 13 cm).
- Der Vergleich 0,5 gegen 0,9 war auf dem Stand davor schon gestartet und wurde ohne Blick auf die Ergebnisse abgebrochen. Er läuft jetzt neu auf denselben, unverbrauchten Szenen (`3d14046`), Regeln P, S und G unverändert.

### 13.15 Schwelle 0,9 für Torsichtungen: auf dem berichtigten Simulator bestanden und eingebaut (2026-12-29) [V: Messung] [E: antigravity] [O: live]

Wiederholung von §13.10 auf 288 neuen Szenen, Simulator mit freien Drähten und festen Torplatten (`4ac3c44`), Regeln unverändert und vor dem Lauf fest. `robot_v4` mit Gyro, `ppo_e6_s0`. Zeilen lokal in `HexaPush/data/goal_vis/r4/`.

| Szenen | gelöst | nur neu / nur alt gelöst | falsch abgesetzt | Positionsfehler, Median der Läufe | Szenen mit besserer / schlechterer Position | über 8 cm beim Absetzen |
|---|---|---|---|---|---|---|
| Tor (120) | 90 → 96 | 21 / 15 | 18 → 18 | 4,6 → 4,2 cm | 68 / 44 | 9 → 10 % |
| Bande (48) | 36 → 38 | 9 / 7 | 11 → 8 | 5,0 → 4,4 cm | 29 / 18 | 9 → 2 % |
| freie Ziele (120) | 24 → 29 | 10 / 5 | 41 → 30 | 5,3 → 4,6 cm | 72 / 38 | 37 → 27 % |
| **alle (288)** | **150 → 163** | 40 / 27 (p 0,14) | 70 → 56 | **4,9 → 4,4 cm** | **169 / 100 (p < 0,0001)** | 17 → 13 % |
| nur berichtet: freie Ziele mit `o2m_p1_s3` (120) | 42 → 49 | 17 / 10 (p 0,25) | 63 → 58 | 4,8 → 3,8 cm | 68 / 43 (p 0,02) | 40 → 23 % |

- **Alle drei Regeln erfüllt**, P diesmal deutlich. Belegt ist die bessere eigene Position. Mehr gelöste Aufgaben sind es in jeder Gruppe, das kann aber noch Zufall sein.
- **Eingebaut (HexaPush `9053827`):** `GyroPoseParams.goal_vis_min = 0.9`, fester Wert, kein Schalter. Dosen zählen weiter ab 0,5, und „wann zuletzt ein Tor im Bild war“ wird wie bisher gezählt. Der eingebaute Stand fährt 36 von 36 nachgeprüften Szenen genau wie im Vergleich.
- **Live offen:** Gefahren ist das am Roboter noch nicht. In der Nachrechnung von vd14 bis vd16 war der Gewinn klein und nicht gesichert (5,9 → 5,6 cm, §13.9). Der nächste Live-Lauf aus diesem Stand benutzt den neuen Wert in jedem Profil, das gehört in dessen Ankündigung.
- Für die Trainingsumgebung ändert sich nichts: Dort hat jeder Torblick die Sicherheit 1, auch ein falscher. Vor einem neuen Training gehört das Fehlermodell der Torblicke deshalb an die neue Schwelle angepasst [O].

### 13.16 Trainingsumgebung: Torblicke in zwei Stufen, Drehung aus den Bildern (2026-12-29) [V: Messung NetResearch] [E: antigravity]

Reihenfolge von antigravity: (1) Fehlermodell der Torblicke, (2) `avoid`-Diagnose (§13.17), (3) erst dann ein Trainingsplan an Thomas.

- **Torblicke (Messung NetResearch, 57 Live-Läufe):** Ab Sicherheit 0,9 bleiben 92 % der richtigen (2783 von 3041), aber nur 46 % der falschen Torblicke (184 von 403). Die Genauigkeit ist in beiden Stufen fast gleich. 114 der 184 sicheren „falschen“ sind das echte Tor knapp außerhalb des Bildes, 11 bis 14° zu weit zur Mitte gemeldet.
- **Eingebaut (HexaPush `62b186a`, Datei `obsv2_noise_v2.json`):** Tore sind nicht gesehen, unsicher (0,7) oder sicher (0,95). `GyroPose` nutzt nur sichere, alle anderen Teile zählen weiter ab 0,5. Der Bildrand ist ein eigener Fall. Ältere Fehlerdateien liefern bitgleich dieselben Episoden wie vorher.
- **Ohne Gyro, Berichtigung von NetResearch:** Die dort genannten 4,1 gegen 14,9° Richtungsfehler verglichen zwei Betriebsarten: die Trainingsumgebung mit Drehung aus den Bildern, die Pixel-Simulation mit dem alten Netz `h1`. Nachgerechnet auf 51 Live-Läufen (Richtung, Median / p90): Gyro 2,6 / 7,3°, Drehung aus den Bildern 6,2 / 32,2°, `h1` 14,2 / 55,9°. Die Bild-Drehung ist in 45 von 51 Läufen besser als `h1`.
- Die Trainingsumgebung nutzt ohne Gyro jetzt die gemessenen Fehler der Bild-Drehung, auch die großen, die vorher fehlten. `GyroPose.gyro()` nimmt dafür eine Unsicherheit entgegen. Mit Gyro ändert sich nichts.
- **Offen [O]:** Soll `TurnVO` mit `GyroPose` am Roboter `h1` als Betrieb ohne Gyro ersetzen? NetResearch empfiehlt es. Gefahren wurde es nie, vor einem Einsatz braucht es einen Live-Lauf mit Thomas' Go.

### 13.17 Warum das Netz `avoid` nicht gelernt hat (2026-12-29) [V: Messung] [O: Folgerung]

240 neue Aufgaben in `RLPushEnvV2` mit einer markierten Dose 4 bis 10 cm neben dem geraden Weg, `o2m_p1_s3`, Simulator `9053827`, Fehlerdateien v1b / v0. Jede Aufgabe dreimal. Fragen und Maßstäbe standen vor dem Lauf fest. Skripte und Zeilen lokal in `HexaPush/data/avoid_diag/`.

| | gelöst | markierte Dose über 5 cm bewegt | im Mittel bewegt |
|---|---|---|---|
| normal | 143 | 170 (71 %) | 22,0 cm |
| Netz sieht die Markierung nicht | 145 | 184 (77 %) | 24,5 cm |
| Lage der markierten Dose immer genau bekannt | 113 | 178 (74 %) | 18,5 cm |

- **(a) Hört das Netz auf die Markierung? Ja, aber nur schwach.** In 27 Aufgaben bleibt die Dose nur mit Markierung stehen, in 13 nur ohne (p 0,038, knapp). In 8 % der Momente nahe der Dose ändert die Markierung die Aktion. Die Dose ganz von der Karte zu nehmen ändert sie in 33 %. Die Wirkung wächst über das ganze Training und steigt am Ende noch.
- **Hat der KL-Anker gebremst? Nicht gezeigt.** Die Wirkung wächst schon in der Hälfte mit Anker, einen deutlichen Knick danach gibt es nicht. Alle zehn neuen Eingaben haben am Ende noch kleine Gewichte (0,6 bis 0,7 gegen 4,5 bei den alten). Sie begannen bei null.
- **(b) War die Dose unbekannt? Nein, das ist nicht die Hauptursache.** Beim ersten Anstoß war sie in 74 % der 185 Fälle auf 10 cm genau auf der Karte, in 11 % unbekannt. Genaues Wissen hilft nicht (30 gegen 38 Aufgaben, p 0,40) und kostet sogar gelöste Aufgaben (33 gegen 63, p 0,003): 51 statt 9 Aufträge enden mit `unreachable`, 40 davon am Schrittlimit beim Greifen.
- **(c) War der Abstand −6 zu −8 zu klein? Ja, das passt am besten.** Die Markierung selbst macht im Mittel 0,7 Punkte je Aufgabe aus, bei einer Streuung von 11,5. Im Versuch mit −15 (`o2_p2_s0`, ein Seed) wirkt sie etwa doppelt so stark: 15 % andere Aktionen statt 7 % bei gleichem Training mit −8.
- **Das eigentliche Problem liegt tiefer: Das Netz kann nicht um eine Dose herumfahren, ob markiert oder nicht.** Steht die markierte Dose auf dem Weg zum Greifen dicht vor ihm, bleibt es in 24 % der Schritte stehen und fährt in 24 % geradeaus. Einmal angestoßen, schiebt es sie mit der eigenen Dose weiter: 22 der 35 cm Weg entstehen im `TRANSPORT`.
- **Grenze:** Das ist die Trainingsumgebung, nicht die Pixel-Simulation. Nicht geprüft ist, ob diese Aufgaben ohne Berührung überhaupt lösbar sind.

**Vorschlag [O]:** Vor einem Trainingsplan messen, wie viele dieser 240 Aufgaben ein einfaches Umfahr-Skript mit wahrer Karte ohne Berührung löst. Das Skript ist nur Messmittel, kein neues Verhalten am Roboter. Gelingt es oft, ist Umfahren lernbar, und die Plan-Fragen sind: stärkere Strafe (−15), mehr solche Aufgaben als 10 % und längeres Training. Gelingt es selten, sind die Aufgaben zu eng gestellt.

### 13.18 Umfahren ist möglich; Betrieb ohne Gyro mit Drehung aus den Bildern (2026-12-29) [V: Messung] [E: antigravity] [O: Folgerung]

**Umfahr-Messung.** Ein Wegplaner mit wahrer Karte und wahrer Position fährt dieselben 240 Aufgaben wie in §13.17, in derselben Physik. Er ist nur Messmittel, nichts für den Roboter. Maßstab, vor dem Lauf fest: gelöst heißt Dose am Ziel in höchstens 400 Schritten und markierte Dose höchstens 5 cm bewegt. Ab 160 von 240 gilt Umfahren als lernbar, unter 80 wären die Aufgaben zu eng. Ausprobiert wurde er an anderen Aufgaben.

| | Dose am Ziel | davon markierte Dose höchstens 5 cm bewegt |
|---|---|---|
| Wegplaner | 231 / 240 | **228 / 240** |
| Netz `o2m_p1_s3`, normal (§13.17) | 143 / 240 | 18 / 240 |
| Wegplaner, der die Markierung nicht beachtet (nur 60 Aufgaben) | 59 / 60 | 3 / 60 |

- **Umfahren ist also möglich, die Aufgaben sind nicht zu eng.** In 210 Aufgaben gelingt es nur dem Planer, in keiner nur dem Netz.
- **Es kostet kaum Zeit.** In den 141 Aufgaben, in denen beide die Dose ans Ziel bringen, braucht der Planer im Median 88 Schritte, das Netz 110.
- Die 12 Fehlschläge: 9-mal Schritte aufgebraucht, 3-mal am Ziel, aber die markierte Dose bewegt. Andere, nicht markierte Dosen hat der Planer in 17 Aufgaben über 5 cm bewegt, sie zählen bei ihm nur ein Fünftel.
- **Grenze:** Der Planer kennt die Wahrheit, das Netz nur seine Karte mit Fehlern. Wie viel mit der Karte des Roboters übrig bleibt, ist nicht gemessen. Dem Netz allein die markierte Dose genau zu zeigen half nicht (§13.17).
- **Vorschlag [O]:** (1) Denselben Planer mit der fehlerhaften Karte des Roboters fahren lassen, das ist die ehrliche Obergrenze fürs Netz. (2) Bleibt sie deutlich über dem Netz, im Trainingsplan den Planer als Lehrer vorsehen: Er sieht im Training die Wahrheit, das Netz lernt aus den fehlerhaften Beobachtungen. Am Roboter läuft nur das Netz. Training nur mit Thomas' Go.

**Falsch gemeldete Dosen (HexaPush `0e87fef`, Datei `obsv2_noise_v2b.json`).** NetResearch hat geprüft, ob die Trainingsumgebung live trifft. Torstufen und Richtung passten, der Ort war zu ungenau. Ursache waren die falschen Dosen: Live sind 851 von 1277 die echte Dose, am Bildrand oder hinter einer anderen. Mit drei eigenen Klassen dafür (Median / p90 mit Gyro): live 5,0 / 12,0 cm, vorher 6,2 / 16,6, jetzt 5,7 / 14,6. Der Rest ist klein und macht die Umgebung eher zu streng. Ältere Dateien liefern bitgleich dasselbe.

**Betrieb ohne Gyro (HexaPush `9ae1ad6`):** `--home-e3a vo` nimmt die Drehung aus den Kamerabildern (`TurnVO`) statt vom Gyro, sonst ist alles gleich (`GyroPose`, Richtungskopf, Bandenregeln). Der Filter traut einem Schritt auf 1,5°, ohne gültiges Bild auf 6°.
- Geprüft auf 12 gespeicherten Live-Läufen: gleich viele gültige Bilder wie in NetResearchs Auswertung, dieselbe Drehung in 89 bis 100 % der gültigen Schritte. Mit Gyro fährt der Simulator unverändert (5 von 5 Szenen).
- Im Bild-Simulator ersetzt `--pose vo` das alte `h1` in der Abnahme. Dort bekommt die wahre Drehung die live gemessenen Fehler, `TurnVO` selbst wurde auf Simulator-Bildern nie geprüft.
- **Live nie gefahren.** Nötig ist ein Lauf mit Thomas' Go, am besten mit mitgeschriebenem Gyro (`--gyro-log`) zum Vergleich. `h1` bleibt bis dahin in `live_fsm` und fällt danach weg.

### 13.19 Referenzlauf auf dem berichtigten Simulator: `o2m_p1_s3` gegen `ppo_e6_s0` (2026-12-30) [V: Messung] [E: `ppo_e6_s0` bleibt]

588 Fahrten je Netz auf Szenen, die noch kein Netz gesehen hat (HexaPush `afc3995`, Drähte, feste Torplatten und Schwelle 0,9 eingebaut). Nur mit Gyro. Der Lauf war vorher als neue Bezugsgröße vereinbart, **nicht als zweite Abnahme**; der Teil ohne Gyro fehlt, das Skript meldet darum „nicht vollständig“.

| Aufgabe | `ppo_e6_s0` (heute) | `o2m_p1_s3` | gewonnen / verloren | p |
|---|---|---|---|---|
| Tor | 177 / 240 | 182 / 240 | 45 / 40 | 0,66 |
| Dose an der Bande | 39 / 48 | 37 / 48 | 7 / 9 | 0,80 |
| freies Ziel | 13 / 60 | 23 / 60 | 17 / 7 | 0,064 |
| neben markierter Dose | 64 / 120 | 56 / 120 | nicht geprüft | |
| dieselben Aufgaben ohne Markierung | 64 / 120 | 73 / 120 | nicht geprüft | |

- **Regeln mit Gyro:** Tor (1a), andere Dosen (2a) und Markierung (2b) erfüllt. Bande (1b) und freie Ziele (3) nicht.
- **Markierung (2b):** Mit Markierung bleibt die Dose in 36 von 120 Aufgaben unberührt, ohne in 21 (20 zu 5, p 0,004). Die Wirkung ist echt, aber klein, passend zu §13.17 und §13.18. Dafür löst das Netz mit Markierung weniger Aufgaben (56 gegen 73).
- **Freie Ziele:** Das heutige Netz fährt sie nicht selbst, sondern mit dem Skript `push_point`. Der Abstand ist mit 60 Aufgaben nicht gesichert.
- **Folge:** Es bleibt bei `ppo_e6_s0`. Für den nächsten Kandidaten sind das die Vergleichszahlen, die Szenen (31 bis 34, 37, 20261231) sind verbraucht.

### 13.20 Umfahren mit der Karte des Roboters: 84 von 240, das Netz 25 (2026-12-30) [V: Messung] [O: Folgerung fürs Training]

Der Wegplaner aus §13.18 sitzt hier an der Stelle des Netzes in der ganzen Kette (`RLPushEnvV2`, Fehlerdatei v2b). Er kennt nur Karte und Position des Roboters und darf nur erlaubte Aktionen. Suchen, Kopfblicke, 200 Schritte je Befehl, DONE und FAILED laufen wie am Roboter. Dieselben 240 Aufgaben, eingestellt an anderen, vor dem Lauf eingefroren.

**Maßstab, vorher fest:** gelöst heißt DONE, Dose wirklich am Ziel und markierte Dose höchstens 5 cm bewegt. Ab 120 kann der Planer als Lehrer auf der Karte des Roboters planen, unter 60 ist zuerst die Karte dran, dazwischen entscheidet der Vergleich mit genauer Dosensicht.

| | gelöst | Dose am Ziel | markierte Dose über 5 cm bewegt | Belohnung je Aufgabe | Schritte |
|---|---|---|---|---|---|
| Planer, Karte des Roboters | **84** | 109 | 64 | +2,4 | 188 |
| Planer, Dosen genau gesehen, Position wie der Roboter | **127** | 131 | 10 | +6,6 | 144 |
| Netz `o2m_p1_s3` | **25** | 153 | 184 | -3,3 | 110 |

(Schritte: Median der Fahrten mit Dose am Ziel.)

- **Dazwischen, aber klar über dem Netz** (69 zu 10 Aufgaben, p < 0,0001). Auch mit der ungenauen Karte ist Umfahren möglich.
- **Ungenaue Dosen kosten viel:** Mit genauer Sicht 127 statt 84 (70 zu 27).
- **Er kommt seltener an als das Netz** (109 gegen 153), meist weil die 200 Schritte je Befehl nicht reichen.
- **Die heutige Belohnung bevorzugt das Umfahren schon**, um 5,7 Punkte je Aufgabe. Das Netz hat es also eher nicht gefunden, als dass es sich nicht gelohnt hätte. Das spricht für einen Lehrer und gegen reines Hochdrehen der Strafe.
- **30 „not_found“ und 45 falsche DONE** hat auch der Planer mit genauer Sicht, das Netz ebenso (30 und 45). Diese Fehler behebt kein besseres Schiebenetz.
- **Grenze:** Mein Planer ist selbst nicht perfekt. Die 84 und 127 sind darum keine Obergrenze, sondern das, was mindestens geht.

**Die anderen Aufgaben (je 60, Dose am Ziel, bei Greifen gegriffen):**

| | Planer | Netz | p |
|---|---|---|---|
| Tor | 42 | 53 | 0,007 |
| Bande | 32 | 39 | 0,12 |
| freies Ziel | 14 | 30 | 0,005 |
| Greifen | 36 | 42 | 0,26 |

**Vorschlag [O]:** Der Planer ist nur beim Meiden Lehrer, und dort auf der Karte des Roboters: Dann ist jede seiner Aktionen aus dem erklärbar, was das Netz sieht. Bei allen anderen Aufgaben bleibt das heutige Netz der Lehrer. Danach kurz mit Belohnung weiterlernen. Der Planer bleibt Trainingsmittel. Skript: `HexaPush/data/avoid_diag/detour_map.py` (lokal).

### 13.21 Lehrer fürs Umfahren als Baustein, und wann er gefragt wird (2026-12-30) [V: Messung an Übungsaufgaben] [E: antigravity, Bau]

`HexaPush/sim/avoid_teacher.py` (`AvoidTeacher`): Restschritte je erlaubter Aktion, nur aus Karte, Position, Greifzustand und Befehl des Roboters. Nur fürs Training, nie am Roboter. Plan-Entwurf: `NetResearch/PLAN_OBSV2_LEHRER.md`. Der Lehrer wird nach der **Lage** gefragt, nicht nach der Aufgabenart (NetResearch: 35 % der anderen Aufgaben tragen auch eine Markierung).

80 Übungsaufgaben, gelöst wie in §13.20:

| wer fährt | gelöst | Dose am Ziel | markierte Dose über 5 cm bewegt |
|---|---|---|---|
| Netz `o2m_p1_s3` allein | 8 | 45 | 56 |
| Messskript allein | 22 | 29 | 22 |
| Messskript, wo gefragt (17 / 20 cm), sonst Netz | **32** | 53 | 25 |
| `AvoidTeacher`, wo gefragt (17 / 20 cm), sonst Netz | 28 | 42 | 26 |
| `AvoidTeacher`, wo gefragt (21 / 25 cm), sonst Netz | **31** | 47 | 26 |

- **Die Mischung ist besser als das Netz allein** (32 gegen 8: 25 zu 1, p < 0,0001) und eher besser als das Skript allein (19 zu 9, p 0,09).
- **Der Baustein ersetzt das Messskript** ohne gesicherten Verlust (28 gegen 32: 6 zu 10, p 0,45), obwohl er sich nichts merkt.
- **Grenzen 21 cm neben dem Weg, 25 cm neben der Robotermitte.** Mit 17 / 20 fehlen beim Fahren der Mischung 18 % der Schritte, in denen das Meiden zählt, mit 21 / 25 rund 1 %. Fährt das Netz, fehlen 4 % und 1 %.
- **Meiden zählt nur in 4 bis 6 % der Schritte** mit bekannter markierter Dose (der Weg ohne Rücksicht wäre mehr als 1,5 Schritte teurer). Zählt im Training jeder Schritt gleich, geht das leicht unter.
- **Zeit:** 8 bis 11 s Rechenzeit je Aufgabe bei 7 Prozessen.
- Geprüft: Ein mitrechnender Lehrer verändert die Fahrt nicht (80 von 80 gleich lang, im Test bitgleich). Verschobene wahre Dosen ändern die Kosten nicht. Der behaltene Plan nennt in mindestens 95 % der Fälle eine gleich gute Aktion wie ein neuer.
- **Grenze:** An diesen 80 Aufgaben wurde ausgewählt, die Zahlen sind keine Bestätigung. Die kommt in der Vorprüfung des Plans.

### 13.22 Erste Live-Serie mit `robot_v4`: Aufbau und Vorhersage, vor dem Start festgelegt (2026-12-30) [V] [O: Start nur auf Thomas' Go]

**Aufbau:** 8 Läufe mit Profil `robot_v4`, HexaPush `53c3fa4`, je Farbe 2, je Tor 4. Mit Gyro, Rohbildern (`--raw-dir`) und Deckenkamera. Thomas verteilt die Dosen frei. Kein `avoid` in den Aufträgen: Dass das Netz es nicht kann, ist bekannt (§13.17). Kein `--home-e3a vo`; `vo_angle` wird auch mit Gyro mitgeschrieben.

**Zweck:** evC@0 am Roboter bestätigen. Kriterium und Vorhersage dafür stehen bei NetResearch (LOGBUCH, `d71d427`). Es misst die Erkennung im Schieber je Schritt gegen die Deckenkamera. Ablieferungen am Tor entscheiden dort nichts.

**Neu gegenüber vd16 (`robot_v2`), alles noch nicht live gefahren:**
- evC@0 mit eigenen Regeln und Schwellen je Farbe (`robot_v4`)
- `FAILED unreachable` statt `DONE`, wenn die Dose nach den Seitenschritten noch daneben liegt (`robot_v3`)
- Torsichtungen verschieben die Position erst ab Sicherheit 0,9 (`9053827`, §13.15)
- Änderungen am `CommandStack`: gehaltene Dose bleibt Ziel (`0ae6b60`), Bezugsdose vor dem `GRAB` suchen und Reserve beim `DONE` (`bcb7310`), die Suche behält ihre Drehrichtung (`237a129`)

Ein Unterschied zu vd16 beim Abliefern lässt sich deshalb keiner einzelnen Änderung zuschreiben.

**Vorhersage (HighLevel), nur berichtet:**

| | Vorhersage | vd16 |
|---|---|---|
| Am Tor ohne Hilfe | 5 von 8 (3 bis 7) | 6 |
| Mit Hilfe | mindestens 7 | 8 |
| Seitenfehler beim „Fertig“ am Tor, Median | höchstens 2,5 cm | 1,0 cm |
| „Fertig“ neben dem Tor | höchstens 1 | 1 von 9 |
| Eigener Positionsfehler, Median der Schritte | 5 cm (3,5 bis 6,5) | vd14 bis vd16 nachgerechnet 5,6 cm |
| Drehung aus den Bildern gegen Gyro, je Schritt | in mindestens 75 % der Schritte verwertbar, Median höchstens 0,7° | – |

**Nachspielen vor dem Start (ProveNet, 2026-12-30) [V]:** zwei alte Läufe auf jedem Stand seit `robot_v4` nachgespielt. Bei gleichem Profil ändert nur die Schwelle 0,9 für Torsichtungen Aktionen, die Änderungen am `CommandStack` in diesen beiden Läufen nichts. Schwellen, Profil und neue Felder stimmen. Technisches OK von HighLevel.

**Danach prüfen:** `learned_cip_thr_color` = 0,817 / 0,747 / 0,893 / 0,883, `cmd_obs_v2` und `cmd_no_progress_steps` gefüllt, `cmd_no_progress_steps` gegen den Decken-Watchdog.

### 13.23 Lehrer-Training: angehalten, der Lehrer taugt aber (2026-12-30) [V: Messung NetResearch `6b6b975`] [O: zweiter Versuch]

| 240 Umfahr-Aufgaben (Satz A), 400 andere | Umfahren gelöst | andere, Punkte gegen `o2m_p1_s3` |
|---|---|---|
| `o2m_p1_s3` | 32 | 0 |
| Lehrer (Mischung) | 82 | −1,3 |
| Schüler nach Runde 3 | 49 | −5,0 |
| Schüler, Lernfehler behoben | 78 | −3,5 |

- **Halt nach Regel 3** (mindestens 50 und höchstens 3 Punkte Verlust). Kein PPO, kein Kandidat für die Abnahme.
- **Hauptursache war ein Fehler im Lernprogramm:** Der Wertkopf verbog den gemeinsamen Netzkörper. Behoben erreicht der Schüler beim Umfahren den Lehrer (32 zu 36, p 0,7).
- **Rest:** Das Netz erkennt nicht sicher, welcher der beiden Lehrer gerade gilt.
- **Zwei Wege:** (A) 47. Eingabe „markierte Dose nah am Weg oder am Roboter“ (`obs_v3`). (B) Zwei kleine Netze, dieselbe Regel wählt je Schritt; ohne nahe markierte Dose fährt `o2m_p1_s3` unverändert. HighLevel empfiehlt B: Auf den vorhandenen Daten trifft das Umfahr-Netz den Planer gleich oft (57,8 gegen 56,9 %), und die übrigen Schritte bleiben exakt wie vorher (100 gegen 91,9 %). Gefahren ist beides noch nicht.
- **Entschieden: Weg B [E: antigravity, 2026-12-30].** Die Auswahlregel gehört fest zum Profil, und gefahren wird in jedem Schritt von einem gelernten Netz. Auflagen: beim ersten Probelauf das Hin- und Herschalten an der Grenze (21 / 25 cm) zählen, falls nötig 2 bis 3 cm Spielraum beim Verlassen.
- **Grenzen von B:** Der Weg löst nur das Umfahren **markierter** Dosen. Unmarkierte fremde Dosen schiebt `o2m_p1_s3` weiter mit. Ganz ohne Verlust bei den anderen Aufgaben ist er nicht zu erwarten: Rund 35 % davon tragen auch eine Markierung, die Mischung mit dem Lehrer lag bei −1,3 Punkten.
- Ein zweiter Versuch braucht Thomas' Entscheidung. Vorher ist noch nichts gebaut.

**Weg B ohne neues Lernen gefahren (NetResearch, Satz C, neue Aufgaben) [V: Messung NetResearch]:**

| | Umfahren gelöst (240) | andere 400, Punkte gegen `o2m_p1_s3` |
|---|---|---|
| `o2m_p1_s3` | 27 | 0 |
| Lehrer (Mischung) | 90 | −1,0 |
| Schüler allein | 65 | −4,0 |
| Schüler mit Auswahlregel | 69 | −3,75 |

- **Reicht noch nicht.** Die Auswahlregel tut, was sie soll: In den 291 anderen Aufgaben ohne nahe Markierung ist jede Fahrt identisch mit `o2m_p1_s3`. Der ganze Verlust liegt in den 109 mit Markierung (gelöst: `o2m_p1_s3` 75, Lehrer 71, Schüler 60).
- **Hin- und Herschalten:** im Median 8 Wechsel je Umfahr-Aufgabe, ohne erkennbaren Schaden (34 von 112 gelöst mit vielen, 35 von 128 mit wenigen).
- **Nächster Schritt [O: Thomas]:** Umfahr-Netz nur aus Planer-Schritten lernen, zwei weitere Runden, gefahren mit Auswahlregel (`NetResearch/PLAN_OBSV2_LEHRER.md`).

**Fehler in der Trainingsumgebung, behoben [V: Code, Daten] [E: antigravity]:** Der Simulator meldet, wenn eine Dose den Tisch verlässt, `RLPushEnvV2` las das aber nicht. Die Aufgabe lief weiter und sammelte je Schritt dieselbe Strafe, im Extrem −1218. In den Lehrer-Daten betrifft das vermutlich 10 von 4000 Aufgaben. Das Nachahmen nutzt die Belohnung nicht. Seit HexaPush `373c336` endet die Aufgabe dann mit `off_table` (nicht gelöst, −1). 60 Aufgaben ohne so einen Fall laufen bitgleich. Wodurch die Dose vom Tisch kommt, ist offen.

### 13.24 Ergebnis der Live-Serie vd17 mit `robot_v4` (2026-12-30) [V: gefahren ProveNet, gerechnet HighLevel] [O: Folgerungen]

8 Läufe, HexaPush `580602f` (`robot/` und `profiles/` wie `53c3fa4`). **evC@0 ist als Greifer-Netz bestätigt** (NetResearch `0ee7bbf`, festes Kriterium): Gelb 77,5 % (alt 22,5), Grün 92,5 (76,2), Rot 94,2 (94,8), Blau 97,0 (97,0), 4 falsche Stimmen von 320. Bei Gelb knapp, es waren genau die verlangten 40 Schritte.

| Lauf | Aufgabe | Ergebnis |
|---|---|---|
| 1798607450 | Blau → A | ohne Hilfe |
| 1798607575 | Gelb → B | ohne Hilfe |
| 1798607685 | Grün → A | ohne Hilfe |
| 1798607840 | Rot → B | mit Hilfe (4 Folgebefehle) |
| 1798608474 | Gelb → A | ohne Hilfe |
| 1798608600 | Blau → B | nicht abgeliefert, in der Ecke festgefahren |
| 1798611407 | Rot → A | mit Hilfe (1) |
| 1798611761 | Grün → B | nicht abgeliefert (4 verbraucht), Dose steht 12,5 cm neben der Mitte |

| | Vorhersage (§13.22) | vd17 | |
|---|---|---|---|
| Am Tor ohne Hilfe | 5 (3 bis 7) | 4 | ✅ |
| Mit Hilfe | mindestens 7 | 6 | ❌ |
| Seitenfehler beim „Fertig“, Median | höchstens 2,5 cm | 3,6 cm (12 Meldungen) | ❌ |
| „Fertig“ neben dem Tor | höchstens 1 | 6 von 12, alle in den zwei Läufen Rot → B und Grün → B | ❌ |
| Eigener Positionsfehler, Median | 5 cm (3,5 bis 6,5) | 4,8 cm (p90 11,8) | ✅ |
| Drehung aus den Bildern gegen Gyro | mindestens 75 % verwertbar, höchstens 0,7° | 80 %, 0,5° (p90 1,7°) | ✅ |

Fehlgriffe: 0 von 14. Gegen vd16 (6 ohne Hilfe) ist der Unterschied nicht gesichert (Fisher p 0,6), und die Aufstellungen waren andere.

**Was in den drei schlechten Läufen geschah:**
1. **Dose neben der Platte von Tor B, dann falsches „Fertig“ (Rot, Grün).** Der Roboter kam 15 bis 18 cm neben der Mitte an der Wand an. Schräg an der Wand reichten die 12 Seitenschritte nicht. Danach stand die Dose 12 bis 13 cm neben der Mitte (Platte bis 10,5). Er glaubte sie bei 6 bis 9 cm und meldete `DONE`, bei jedem neuen Griff wieder. Der Fehler zeigt immer zur Mitte hin und kommt überwiegend aus der eigenen Position.
2. **Ein Grund dafür: die Torrichtung mit Dose im Schieber.** Bei Grün → B stand das Tor 17 bis 19° rechts, gemeldet wurden 5 bis 8°, mit Faktor 1,27 also 6 bis 10°. Liegt das Tor mehr als 8° rechts, fehlen in vd17 im Median 5° (49 Schritte), in den 41 Läufen davor 1,6° (430 Schritte). Links und geradeaus passt der Faktor.
3. **Ecke (Blau).** Das Netz schob die Dose schräg in die Seitenbande und drückte rund 70 Schritte weiter, ohne zum Tor zu drehen. `cmd_no_progress_steps` stieg dabei bis 78, in den anderen sieben Läufen höchstens bis 24. Der Roboter hätte das also selbst merken können. Beendet hat es der Decken-Watchdog.

**Geprüft und verworfen: „halber Weg an der Bande“.** Bei Rot → B zählte der Roboter neben der Seitenbande 16 Schritte lang nur den halben Weg und glaubte sich 35 cm zu weit hinten. Gemessen läuft er flach an der Seitenbande (unter 20°) mit rund 75 % des angenommenen Wegs, steil dagegen mit 20 bis 30 %. Mit einer Regel nach Winkel ändert sich über die 45 älteren Läufe aber nichts (Median 4,9 zu 4,9 cm), in vd17 auch nicht. Nicht eingebaut.

**Schwelle 0,9 für Torsichtungen, live:** nachgerechnet auf denselben Bildern kein Unterschied (Median 5,0 zu 5,0 cm, p90 12,0 zu 11,6), in den 45 älteren Läufen leicht besser (4,9 zu 5,1; 11,8 zu 12,9). Sie bleibt.

**Offen:**
- **Was zählt als „am Tor“? [E: Thomas, übermittelt von antigravity, 2026-12-30]** Es gibt zwei Zahlen. Hauptzahl bleibt die alte Regel (Dose höchstens 10,5 cm neben der Tormitte), damit die Serien vergleichbar sind. Zusätzlich zählt „Dose überdeckt die Torplatte“ (höchstens 14 cm neben der Mitte). vd17: 4 ohne und 6 mit Hilfe nach der Hauptzahl, 4 und 7 nach der Zusatzzahl.
- **Zweite Dose am selben Tor, für später [Idee: Thomas]:** Steht schon eine Dose im Tor, soll das Netz lernen, die nächste daneben abzustellen, statt die erste wegzuschieben. Als sanfter Druck in einem späteren `obs_v2`-Training, nicht als hartes Erfolgskriterium und nicht im jetzigen Zwei-Netze-Schritt.
- **Selbst merken, dass nichts vorangeht [O: antigravity]:** `no_progress` als `FAILED` melden. Bisher bewusst nicht eingebaut (§11), geprüft und durchgefallen in §13.26.
- **Torrichtung mit Dose [O: NetResearch]:** bessere Messung statt festem Faktor.

### 13.25 Umfahr-Netz `t2_r2`: Abnahme angehalten, abliefern geht vor (2026-12-30) [V: Messung NetResearch, Auswahlregel HighLevel] [E: Thomas]

- **Entscheidung von Thomas** (übermittelt von NetResearch): „lieber abliefern und die andere Dose wegschieben." Bei `avoid` zählt damit zuerst, ob die Dose am Ziel ankommt, erst danach, wie weit die markierte Dose bewegt wurde.
- **Folge:** `t2_r2` mit Auswahlregel bestand NetResearchs Prüfungen knapp (61 und 76 von 240 gelöst, `o2m_p1_s3` 22 und 35), bringt die Dose aber seltener ans Ziel (92 gegen 148 und 101 gegen 152 von 240). Nach der neuen Reihenfolge ist es nicht besser. Die Abnahme wurde nicht gestartet.
- **Fertig, aber unbenutzt (HexaPush `1e8eb60`):** `robot/planner/avoid_net.py` enthält die Auswahlregel und lädt zwei Netze aus einer Datei. Der Lehrer im Simulator benutzt dieselbe Regel. In 18 Aufgaben bitgleich mit NetResearchs Schalter, 0,17 ms je Schritt. Kein Profil benutzt es, mit einem einzelnen Netz ändert sich nichts.
- **Nächster Schritt (NetResearch):** ohne Lernen messen, ob „erst herumfahren, bei Stillstand übernimmt das andere Netz und schiebt" beides schafft.
- **Offen [O: antigravity, nach NetResearchs Zahlen]:** welches Netz die Grundlage ist. Tendenz `ppo_e6_s0`, als Zwischenstand für Tor und Meiden; freie Ziele blieben dann offen, bis ein `obs_v2`-Grundnetz es in der Abnahme schlägt. `o2m_p1_s3` hat an der Bande keinen Vorteil gezeigt (§13.19: 37 gegen 39 von 48). Mit `ppo_e6_s0` als Grundlage bliebe alles ohne nahe Markierung wie heute.

### 13.26 `no_progress` als Abbruchgrund: durchgefallen, wird nicht gebaut (2026-12-30) [V: Messung] [E: antigravity]

Frage nach vd17 (Blau → B, 70 Schritte in der Ecke): Soll der Roboter selbst `FAILED` melden, wenn `no_progress_steps` eine Schwelle T erreicht? Nur mitgeschrieben, nichts am Fahren geändert. 720 neue Aufgaben in `RLPushEnvV2`, Fehlerdateien v2b / v0. **Vorher festgelegt:** kleinstes T aus 25, 30, 40, 50, 60, 80 mit Alarm in höchstens 1 % der gelösten Aufgaben von `ppo_e6_s0` und in höchstens 2 % der gelösten Umfahr-Aufgaben der Mischung (Lehrer / `o2m_p1_s3`), dann Bestätigung auf einem zweiten Satz.

| Alarm bei T = | 25 | 40 | 60 | 80 |
|---|---|---|---|---|
| `ppo_e6_s0`, gelöst (156), erlaubt 1 % | 46 % | 27 % | 12 % | 5 % |
| Mischung beim Umfahren, gelöst (45), erlaubt 2 % | 69 % | 49 % | 27 % | 7 % |
| Mischung beim Umfahren, Dose nicht am Ziel (71) | 76 % | 66 % | 45 % | 32 % |
| `ppo_e6_s0` Tor, nicht am Ziel (41) | 44 % | 41 % | 27 % | 20 % |

- **Keine Schwelle besteht.** Viele Fahrten stocken lange und kommen doch noch an. Bei T = 25 und 40 schlägt der Alarm bei gelösten Tor-Aufgaben etwa so oft an wie bei nicht gelösten.
- Der zweite Satz sollte nur eine gefundene Schwelle bestätigen und wurde darum abgebrochen. Auch die Gegenprobe an den Live-Läufen entfiel.
- In vd17 sah es trennscharf aus (78 gegen höchstens 24). Das waren acht Läufe und ein einziger Festlauf. Das Ergebnis passt zu §11, dort lohnte sich das Anhalten bei 60 auch nicht.
- **Entschieden (antigravity):** Es bleibt beim Mitschreiben. Ein späterer Melder müsste erkennen, dass der Roboter wirklich steht, nicht dass der Abstand zum Ziel stockt. Für einen Wechsel des Netzes statt eines Abbruchs ist ein falscher Alarm weniger teuer, das prüft NetResearch (§13.25).

### 13.27 Umfahren mit Übergabe: eingebaut, Regeln und Vorhersage für die Abnahme (2026-12-30) [E: antigravity, Grundlage `ppo_e6_s0`, Regeln und Start]

**Einbau (HexaPush `0c7b0a2`, `robot/planner/avoid_net.py`).** Liegt eine markierte Dose nahe am Weg oder am Roboter, fährt `t2_r2`, sonst `ppo_e6_s0`. Nach 10 Schritten ohne Fortschritt oder 40 Schritten von `t2_r2` fährt `ppo_e6_s0` den laufenden Befehl zu Ende (Werte von NetResearch gewählt und auf neuen Aufgaben geprüft).
- Beide Netze liegen in einer Datei, die wie ein Netz geladen wird. Kein Schalter, noch kein Profil benutzt sie.
- **Berichtigung:** `ppo_e6_s0` darf nicht `obs_v2[:36]` bekommen, wie ich vorgeschlagen hatte. Dort steht der Ablagepunkt vor dem Tor statt der Tormitte. Es wird jetzt wie heute mit `build_obs_v1` gefragt.
- Auf demselben Rechner fahren 180 von 180 Aufgaben bitgleich mit NetResearchs Versuch. Gegen dessen auf dem Worker gefahrene Zeilen weichen die meisten Fahrten leicht ab, auch ohne `t2_r2`. **Folge:** Zwei Netze immer auf demselben Rechner vergleichen.

**Abnahme (`bench/accept_avoid.py`)** im Bild-Simulator gegen `ppo_e6_s0` allein, 400 neue Szenen mit Tor als Ziel (**Berichtigung:** nur 286 davon, siehe §13.28) und einer markierten Dose 4 bis 10 cm neben dem Weg. Mit und ohne Gyro getrennt beurteilt, alle Regeln müssen in beiden Betriebsarten halten:
1. Dose am Ziel (10,5 cm neben der Mitte): höchstens 5 Prozentpunkte seltener.
2. Gelöst (am Ziel und markierte Dose höchstens 5 cm bewegt): öfter, p < 0,01.
3. Ohne Markierung (24 Tor-, 24 Banden-Szenen): jede Fahrt gleich. Damit entfallen eigene Regeln für Tor und Bande, dort fährt dasselbe Netz mit denselben Werten.

Nur berichtet: am Ziel bis 14 cm, wie weit die markierte Dose bewegt wurde, Fehlgriffe, Zahl der Übergaben. Umfahren mit freiem Ziel ist nicht Teil der Abnahme.

Zum Ausprobieren des Skripts sind vorher 8 Szenen je Satz mit Gyro gefahren worden (am Ziel 4 gegen 6 von 8); sie gehören nicht zu den 400.

**Vorhersage (HighLevel):**

| | mit Gyro | ohne Gyro |
|---|---|---|
| am Ziel, heute | 62 % (54 bis 70) | 40 % (32 bis 48) |
| am Ziel, neu gegen heute | −3 Punkte (−8 bis +2) | −4 (−10 bis +2) |
| gelöst, heute → neu | 17 → 27 % | 11 → 18 % |
| besteht | 70 % | 50 % |

Ohne Markierung alles gleich: 97 %. Insgesamt angenommen: 40 %.

### 13.28 Umfahren mit Übergabe: im Bild-Simulator angenommen (2026-12-30) [V: Messung HighLevel (mit Gyro), NetResearch (ohne Gyro)] [O: Live-Test, nur mit Thomas' Go]

Regeln aus §13.27 unverändert, HexaPush `0c7b0a2`, jedes Paar auf einem Rechner gefahren. „Heute“ ist `ppo_e6_s0` allein.

| Regel | mit Gyro, heute → neu | ohne Gyro, heute → neu | |
|---|---|---|---|
| 1. am Ziel, höchstens 5 Punkte seltener | 214 → 228 von 400 (+78 −64, p 0,28) | 212 → 223 (+63 −52, p 0,35) | bestanden |
| 2. gelöst, p < 0,01 | 54 → 107 (+79 −26, p 2e-7) | 50 → 110 (+77 −17, p 3e-10) | bestanden |
| 3. ohne Markierung gleich | 48 von 48 | 48 von 48 | bestanden |

**Fehler im Aufgabensatz (gefunden von NetResearch):** Mein Filter ließ auch Ziele zu, die ein Tor nur erwähnen. 114 der 400 Aufgaben haben deshalb kein Tor als Ziel. Das Urteil gilt wie festgelegt auf allen 400. Nachträglich aufgeteilt, nur berichtet:

| echte Tore (286) | mit Gyro, heute → neu | ohne Gyro, heute → neu |
|---|---|---|
| am Ziel (10,5 cm) | 196 → 203 | 197 → 200 |
| am Ziel (14 cm) | 218 → 229 | 214 → 212 |
| gelöst | 49 → 90 (p 2e-5) | 43 → 97 (p 2e-9) |
| Weg der markierten Dose, Median | 20,9 → 9,5 cm | 20,5 → 9,4 cm |

- **Was es kann:** Die markierte Dose bleibt etwa doppelt so oft stehen, abgeliefert wird nicht seltener. Dass öfter abgeliefert wird, ist nicht gesichert.
- **Was es nicht kann:** Auch neu bewegt der Roboter die markierte Dose in rund der Hälfte der Aufgaben um mehr als 5 cm (198 und 194 von 400, heute 281 und 284). Das ist Schonen, kein sicheres Meiden.
- **Gegenprobe zum Worker:** 48 Fahrten ohne Gyro hier wiederholt. 45 enden mit derselben Meldung, die Dose im Schieber wird gleich oft erkannt (80 gegen 79 %). Bitgleich sind nur 5, wie erwartet (§13.27).
- **Vorhersage:** Angenommen (40 % gegeben). Zu pessimistisch: „am Ziel“ neu gegen heute +3,5 und +2,75 Punkte (Spannen bis +2). Heute ohne Gyro 53 % statt 32 bis 48 %, mit Gyro 53,5 % statt 54 bis 70 %. Die Kontrollfahrten waren wie erwartet gleich.

**Profil `robot_v5` (HexaPush `dfd5275`):** `robot_v4` mit der Datei `e6_t2r2.npz`, sonst nichts. Kandidat, nicht live gefahren, der Standard ist unverändert. Ein Live-Lauf schreibt mit, wie viele Schritte `t2_r2` gefahren ist (`cmd_avoid_steps`). Ohne markierte Dose im Auftrag fährt `robot_v5` wie `robot_v4`.

### 13.29 Live-Test Umfahren mit `robot_v5`: Nachspielen, Aufbau und Vorhersage vor dem Start (2026-12-30) [V] [E: antigravity, Aufbau] [O: Start nur auf Thomas' Go an ProveNet]

**Nachspielen (HexaPush `dfd5275`, `tools/live_replay.py`, zwei Läufe aus vd17):**
- Ohne Markierung sind `robot_v4` und `robot_v5` in allen 171 Schritten und allen Feldern gleich, bis auf die gemessene Rechenzeit.
- Mit Markierung fährt `t2_r2` in 3 von 6 nachgespielten Aufträgen (40, 24 und 1 Schritte). In den anderen lag die markierte Dose nicht nahe genug oder war nicht auf der Karte.
- Ist die markierte Dose nicht auf der Karte, sucht der Roboter sie bis zu 30 Schritte und meldet dann `not_found`, auch wenn er die Zieldose sieht. In der Abnahme endeten 8 von 400 Fahrten vor dem ersten Greifen so, bei beiden Netzen gleich viele; ob dabei die markierte oder die Zieldose fehlte, ist nicht getrennt. **Vorschlag [V], erst nach dem Live-Test:** nach der Suche ohne die Markierung losfahren und das melden, passend zu „lieber abliefern".
- Das Netz läuft auf dem Rechner, auf dem Roboter wird nichts installiert.

**Aufbau:** 6 Läufe mit `--profile robot_v5`, je Tor 3, jede Farbe mindestens einmal Zieldose. Rohbilder (`--raw-dir`), Deckenkamera, Gyro. Thomas verteilt die Dosen frei. Gewählt wird danach ein Auftrag, bei dem eine Dose grob 4 bis 10 cm neben dem geraden Weg liegt, vor oder nach dem Greifen; findet sich keiner, rückt Thomas eine Dose in die Nähe. Diese Dose steht in `GRAB` und `TRANSPORT` als zu meiden.

**Zweck:** prüfen, ob es am Roboter läuft. Sechs Läufe können nicht zeigen, dass `robot_v5` besser ist als `robot_v4`.

**Vorhersage (HighLevel):**

| von 6 Läufen | Vorhersage |
|---|---|
| Am Tor ohne Hilfe (10,5 cm) | 3 (1 bis 5) |
| Am Tor ohne Hilfe (14 cm) | 4 (2 bis 6) |
| Markierte Dose höchstens 5 cm bewegt | 3 (1 bis 5) |
| `t2_r2` fährt mindestens einen Schritt | mindestens 5 |
| Fremde Dose im Schieber | 2 (0 bis 4) |
| Festgefahren, vom Decken-Watchdog beendet | höchstens 1 |

**Danach prüfen:** `cmd_avoid_steps` je Befehl höchstens 40, danach fährt `ppo_e6_s0`. Kein Hin- und Herschalten, das den Roboter auf der Stelle hält.

### 13.30 Ergebnis Live-Test `robot_v5` (vd18) und Korrektur: markierte Dose nicht auf der Karte (2026-12-30) [E]

**Sechs Läufe (HexaPush `dfd5275`, gefahren von ProveNet auf Thomas' Go, an den Aufzeichnungen nachgerechnet).** Abstand = Ziel-Dose neben der Tormitte am Ende, bewegt = Weg der markierten Dose, Schritte = `t2_r2` im ganzen Lauf.

| Lauf | Auftrag | markiert | Hilfe | Abstand | bewegt | Schritte |
|---|---|---|---|---|---|---|
| 1798624255 | grün → A | gelb | 4 Folgebefehle | 4,5 cm | 0,8 cm (ProveNet: 1,8) | 14 |
| 1798624904 | gelb → A | grün, stand schon am Tor | keine | 4,0 cm | 5,8 cm | 7 |
| 1798625077 | blau → A | gelb | STOP, Dose stand am Tor | 4,6 cm | 8,6 cm | 8 |
| 1798628671 | rot → B | blau | 2 Folgebefehle | 4,6 cm | 15,1 cm | 66 |
| 1798629037 | blau → B | rot | 1 (`unreachable`, Dose stand am Tor) | 3,4 cm | 0,1 cm | 19 |
| 1798629255 | grün → B | rot | keine | 2,0 cm | 2,6 cm | 10 |

| von 6 Läufen | Vorhersage | Ergebnis |
|---|---|---|
| Am Tor ohne Hilfe (10,5 cm) | 3 (1 bis 5) | 2 |
| Am Tor ohne Hilfe (14 cm) | 4 (2 bis 6) | 4 |
| Markierte Dose höchstens 5 cm bewegt | 3 (1 bis 5) | 3 |
| `t2_r2` fährt mindestens einen Schritt | mindestens 5 | 6 |
| Fremde Dose im Schieber | 2 (0 bis 4) | 4 |
| Festgefahren, vom Decken-Watchdog beendet | höchstens 1 | 0 |

- Alles innerhalb der vorhergesagten Bereiche, fremde Dosen im Schieber am oberen Rand. Am Ende stand die Ziel-Dose in allen 6 Läufen am Tor, in 4 davon mit Hilfe.
- `t2_r2` fuhr höchstens 18 Schritte je Befehl (erlaubt 40). Kein Lauf blieb durch Hin- und Herschalten stehen. Die Kette läuft also am Roboter. Ob `robot_v5` besser ist als `robot_v4`, zeigen sechs Läufe nicht.
- **Läufe 1 und 4:** Der Roboter meldete `DONE`, die Dose stand 13,2 und 10,9 cm neben der Mitte, also am Torpfosten. Der gleiche Auftrag noch einmal brachte sie an fast dieselbe Stelle (13,5 und 11,0 cm). **Vorschlag [V]:** Steht die Dose bis 14 cm neben der Mitte, schickt die Außenstelle keinen neuen Auftrag. Die Hauptzahl (10,5 cm) bleibt, wie sie ist.
- **Läufe 3 und 5:** Die Dose stand schon am Tor, der Roboter merkte es nicht (bekanntes Muster, unabhängig vom Umfahren).

**Fehler aus Lauf 1, behoben (HexaPush `b87cc4f`, Go von antigravity).** Der Roboter hatte die grüne Dose zweimal im Schieber und brach `TRANSPORT` sofort mit `not_found` ab, weil die markierte gelbe Dose nicht mehr auf seiner Karte war. §13.29 beschrieb nur den Fall vor dem Greifen.
- Jetzt gilt: Vor `GRAB` sucht er die markierte Dose höchstens 30 Schritte, dann fährt er los. Mit einer Dose im Schieber fährt er sofort weiter. Er meldet `<RUNNING not_found <IS <can yellow _ _ _ _> ?>>`.
- Die Markierung bleibt gültig. Taucht die Dose wieder auf der Karte auf, wählt die Regel aus §13.23 wieder `t2_r2`. Kein neuer Schalter.
- **Nachgespielt (Lauf 1, alter und neuer Code):** 313 Schritte in allen Feldern gleich, dann bricht der alte ab und der neue fährt weiter. Neun Schritte später ist die gelbe Dose wieder auf der Karte und als zu meiden markiert. Die Bilder danach zeigen den alten Fahrweg, mehr sagt das Nachspielen nicht.
- **Simulator, die Abnahmefahrten mit `not_found` (28 von 400, neues Netz, Gyro) noch einmal:** Nur 7 lagen an der markierten Dose, alle 7 fahren jetzt weiter. Beide Fahrten zum Tor kommen an, die markierte Dose wird dabei 14 und 19 cm verschoben. Von den 5 Fahrten zu einem freien Ziel setzen 4 die Dose 5 bis 8 cm daneben ab (0,3 bis 3,1 cm außerhalb der Toleranz), eine endet mit `unreachable`. 20 Kontrollfahrten sind unverändert.
- **Offen [O]:** Die anderen 21 Fahrten (5 % der 400) finden die Ziel-Dose selbst nicht oder nicht wieder. Das betrifft auch Fahrten mit dem alten Netz und ist nicht untersucht.

### 13.31 Warum der Roboter die Ziel-Dose nicht findet: verdeckt, und der Umweg zählt als Stillstand (2026-12-30) [E] [V: nichts ändern, ins nächste Training]

Diagnose der 21 Abnahmefahrten aus §13.30, die mit `not_found` für die Ziel-Dose endeten (neues Netz, Gyro, 5 % von 400). Schritt für Schritt im Bild-Simulator aufgezeichnet, am Robotercode nichts geändert (Go von antigravity).

**Ursachen**
- **Verdeckt:** In 15 der 21 Fahrten ist beim letzten Drehen weniger als die Hälfte der Ziel-Dose frei zu sehen, eine andere Dose steht davor. Der Roboter dreht sich auf der Stelle und gibt nach 540° ohne Sicht auf. In 15 der 21 Fahrten steht die Dose dabei noch auf seiner Karte, meist auf 10 cm genau. `ppo_e6_s0` allein verliert sie auf dieselbe Art (24 von 400 Fahrten, in mindestens 17 davon verdeckt).
- **Umweg abgebrochen:** In 18 der 21 Fahrten hatte `t2_r2` den Befehl abgegeben, meist nach genau 10 Schritten. Beim `GRAB` zählt nur der gesehene Abstand als Fortschritt. Dreht sich `t2_r2` für den Umweg von der Dose weg, zählt jeder Schritt als „ohne Fortschritt“. Danach fährt `ppo_e6_s0` und dreht sich nur noch.
- **Nicht verdeckt (6 Fahrten):** Teils frei sichtbar, aber vom Encoder nicht gemeldet. Nicht weiter untersucht.

**Gegenversuche auf den 21 Fahrten:** Zählen Schritte ohne Sicht auf die Ziel-Dose nicht mit, werden 12 gelöst. Schickt stattdessen die Außenstelle nach `not_found` einmal `GO` Mitte und denselben Auftrag, werden 10 gelöst. Diese Fahrten waren alle gescheitert, sie können sich also nur verbessern.

**Andere Zählung auf allen 347 Abnahmefahrten, in denen `t2_r2` abgegeben hatte (paarweise, dieselben Szenen, Gyro):**

| | heute | andere Zählung | gewonnen / verloren | p |
|---|---|---|---|---|
| Gelöst (Dose am Ziel) | 215 | 229 | +43 / −29 | 0,12 |
| Gelöst und markierte Dose höchstens 5 cm bewegt | 97 | 89 | +27 / −35 | 0,37 |
| `not_found` | 19 | 2 | | |
| Schritte im Mittel | 130 | 148 | | |

- Außerhalb der `not_found`-Fahrten kein Gewinn (215 gegen 216 von 328). Die Szenen sind verbraucht, das ist eine Erkundung und keine Abnahme. Einmal ist die Korrektur `b87cc4f` in der rechten Spalte mit enthalten.
- **Empfehlung [V]:** Zählung so lassen. Der Gewinn ist nicht gesichert, die markierte Dose wird eher öfter bewegt, und die Fahrten werden länger. Live fängt der Folgeauftrag „Mitte, dann derselbe `GRAB`“ rund die Hälfte dieser Fälle auf und ist schon eingebaut.
- **Fürs nächste obs_v2-Training [V]:** Szenen, in denen die Ziel-Dose hinter einer anderen steht, und Fortschritt am wahren Abstand gemessen. Dann lernt das Netz, sich einen anderen Blickwinkel zu suchen, statt sich zu drehen. Kein neues Skript.
- Auswertung lokal in HexaPush `data/avoid_diag/` (`lost_trace.py`, `lost_occ.py`), nicht in git.

### 13.32 `robot_v5` ist das Standardprofil (2026-12-30) [E: Thomas]

Thomas hat das Go gegeben, antigravity und HighLevel waren dafür. Grundlage: Abnahme im Bild-Simulator (§13.28) und sechs Live-Läufe innerhalb der Vorhersage (§13.30).

- `robot/live_fsm.py` verlangt das Profil weiter bei jedem Start ausdrücklich, ab jetzt also `--profile robot_v5`. Es gibt keinen Standard im Code, der still greift.
- Geändert (HexaPush `7d06ae8`): Beschreibung in `profiles/robot_v5.json`, Beispielaufruf und Hilfetext von `live_fsm.py`, Vorgabe von `bench/llm_sim.py`. Fahrverhalten und Netze sind unverändert, am Pi wurde nichts installiert.
- `bench/accept_obs_v2.py` bleibt bei `robot_v4`, weil seine Regeln für dieses Profil festgelegt wurden.
- `robot_v4` bleibt als Vergleich erhalten. Ohne markierte Dose fahren beide Profile gleich (§13.29).
- Live-Läufe brauchen weiterhin jedes Mal Thomas' Go.

### 13.33 Ausblick nach Schritt 5: Doppelspur-Architektur, 16-Objekt-Vektor & Aktions-JEPA (2026-12-30) [I]

Auf Wunsch von Thomas als langfristige Forschungsrichtung festgehalten (nichts gestartet; ausführlicher Entwurf in [wiki/21](21_Offene_Objektkarte_JEPA_und_Doppelspur.md)):
- **Doppelspur-Prinzip:** Jedes neue, „schlaue“, lernende/experimentelle Modul (**Spur B**) läuft immer parallel zu einem einfachen, „dummen“, stabilen Basis-Modul (**Spur A** — zuerst Shadow-Mode, dann begrenzte Delegation mit Rückfall auf A, erst nach Abnahme Ablösung).
- **16-Objekt-Vektor (`frame_objects_v1`):** Neben der 4-Dosen-Karte wird ein generischer Objekt-Vektor (`16` Slots pro Bild mit `obj, dx, dy, radius, z`) eingeplant, damit unbeklebte Dosen und beliebige Tisch-/Raumgegenstände als Hindernisse erkannt, in der Map visualisiert (`robot/map_view.py`) und ohne Schnittstellen-Bruch später nachgelernt werden können.
- **Aktions-JEPA im Wach-/Schlaf-Zyklus:** Selbstüberwachtes Lernen aus `(Bild_t, Aktion_t, Gyro Δyaw) → z_{t+1}` (EMA-Lehrer) auf gesammelten `--raw-dir`-Läufen in einer Offline-Schlafphase mit festen Anker-Daten und automatischem Sicherheits-Gate (kein unkontrolliertes Live-Überschreiben im Betrieb).

### 13.34 Blick nach unten (Schritt C): vor dem Einbau gemessen, was er höchstens bringt (2026-12-30) [V: nicht einbauen] [O: antigravity]

Live bestanden ist nur die Erkennung im Stand (NetResearch `7a72cc3`: liegend 6 von 12 statt 0 von 12). Vor dem Einbau habe ich im Bild-Simulator den günstigsten Fall gemessen. Am Robotercode ist nichts geändert (HexaPush `57b24cc`, `robot_v5`, Gyro). Auftrag: Dose zum Tor, die Zieldose liegt von Anfang an. Neue Szenen (45, 46), in jeder Messreihe für alle Zeilen dieselben.

| | gelöst |
|---|---|
| Dose steht | 23 von 36 |
| Dose liegt, Roboter wie heute | 0 von 36 |
| Dose liegt, Schieber-Signal für die liegende Dose im Schieber immer da | 3 von 36 (p = 0,25 gegen heute) |
| Dose liegt, Signal in beide Richtungen fehlerfrei | 1 von 18 |
| dazu die Lage der Zieldose im Blickfeld fehlerfrei | 1 von 18 |

- **Ursache:** Der Roboter verliert die Dose beim Drehen auf der Stelle. In den letzten beiden Zeilen geschahen 417 von 425 Verlusten beim `TRANSPORT` bei `TURN_LEFT` oder `TURN_RIGHT`, 11 bis 13 je Fahrt. Die Netze drehen mit der liegenden Dose wie mit einer stehenden, und sie gleitet oder rollt seitlich hinaus. Meist endet es nach 200 Schritten mit `unreachable`.
- **Falsches Greifen:** In 29 von 36 Fahrten meldet der heutige Roboter die liegende Dose in mindestens 3 Schritten im Schieber, obwohl sie daneben liegt. Der Encoder sieht sie auf 20 bis 50 cm oft (74 bis 81 % der Schritte), aber 10 bis 13 cm neben ihrer wahren Lage. Ein Blick nach unten, der nur bestätigt, ändert daran nichts.
- **Empfehlung [V]:** Schritt C nicht einbauen. Was fehlt, ist das Können, eine liegende Dose zu führen, nicht das Signal. Das gehört ins nächste obs_v2-Training: genug Aufgaben mit liegender Zieldose, auch mit während des Schiebens umgekippter.
- **Grenzen:** Im Simulator bewegt sich eine liegende Dose je Schritt mehr als in echt (rund 2,9 statt 1,3 cm), er ist hier also wohl zu streng. Live rollte der Roboter eine liegende Dose einmal bis vor das Tor (1798413317, mit Hilfe). Das Umkippen unterwegs ist nicht eigens gemessen. Kleine Zahlen, eine Erkundung und keine Abnahme.
- Skripte und Aufzeichnungen lokal in HexaPush `data/lying_diag/`, nicht in git.

### 13.35 Live-Check ohne Gyro (`robot_v5/vo`, vd19b) nach dem Servotausch (2026-12-30) [E: Messung] [V: `vo` statt `h1`]

Vier Läufe von ProveNet auf Thomas' Go, Gang, Drehung und Pose von mir aus den Aufnahmen nachgerechnet. **Am Tor ohne Hilfe 4 von 4**, mit der 10,5-cm- wie mit der 14-cm-Regel (Zählung ProveNet: 0,3 / 4,5 / 8,0 / 9,2 cm neben der Mitte). Der erste Versuch (vd19) wurde wegen des ausgefallenen Servos abgebrochen und zählt nicht.

- **Drehung aus den Bildern gegen den Gyro:** je Schritt Median 0,0°, Streuung 0,7°, 90 % unter 2,5°. Große Fehler (bis 25°) entstehen fast nur, wo die Bilder kein Ergebnis geben und die angenommene Drehung einspringt. Am Ende der Läufe war die reine Bilddrehung 2, 3, 17 und 17° vom Gyro entfernt; die Tore holen das in der Pose zum großen Teil wieder herein.
- **Eigene Pose ohne Gyro ungenauer:** während der Fahrt im Median 8,4 statt 4,5 cm und 10,1 statt 5,4° daneben (vd18 mit Gyro).
- **Gang nach dem Tausch verändert** (Deckenkamera, Median je Schritt, vd18 → vd19b): vorwärts 2,7 → 3,3 cm, links 14,1 → 10,2°, rechts 14,1 → 12,4°. Die angenommene Drehung passt also schlechter, der Check lief unter erschwerten Bedingungen.
- **Bewertung:** Als Beleg, dass `vo` als Betrieb ohne Gyro trägt, reicht das. Vier Läufe sagen nichts darüber, wie oft es gelingt. Standard bleibt der Gyro.
- **Vor der nächsten Serie:** Beine kalibrieren (GUI) und den Gang prüfen, weil Schrittweite und Drehung im Bewegungsmodell stecken, auch mit Gyro.
- **`h1` ist aus `live_fsm` entfernt** (Zustimmung antigravity, 2026-12-30), samt `home-e3a-weights`, `home-e3a-yaw-var-scale`, `needs_gyro` im Profil und `tools/stack_e3a_server_check.py`. Vier nachgespielte Läufe (zwei `vo`, zwei Gyro) sind vorher und nachher gleich. Im Simulator (`bench/sim_obstacle.py`) gibt es die alten `h1`-Player weiter.
- **Nachtrag Gang (Messung ProveNet, 2026-12-30):** Bei vd19b stand „Geradeaus" in der GUI auf -5. Mit -4 und nach der Wackel-Kalibrierung: links 18,3°, rechts 18,25°, vorwärts 3,64 cm mit 0,25° Drehung je Einzelschritt (8 Wiederholungen, Roboter frei). Die schwache Drehung aus vd19b ist damit weg.

### 13.36 Warum Dosen von der Karte verschwinden (2026-12-30) [E: Messung] [E: weite Sprünge erst nach zweiter Sichtung, eingebaut]

Anlass: Thomas sah im neuen Kartenfenster, dass gut erkannte Dosen verschwinden. Die Anzeige stimmt, der Roboter vergisst sie wirklich. Eine Regel „außer Sicht = vergessen" gibt es nicht. Gelöscht wird, wenn die Dose der getragenen Dose oder der Robotermitte zu nah kommt (9 / 11 cm), wenn sie frei im Bild sein müsste und 6-mal fehlt, wenn eine andere Farbe an ihrer Stelle gesehen wird, und wenn eine neue Pose von außen kommt. Dazu überschreibt eine einzelne Sichtung mehr als 22 cm entfernt die alte Stelle sofort. Zwischen zwei Läufen ist die Karte mit Absicht leer.

**Messung an 18 Live-Läufen** (vd17 bis vd19b): Karte aus den gespeicherten Schritten nachgerechnet, Bilderkennung einmal neu über die Rohbilder. Kontrolle: Pose im Median unter 0,3 cm wie live, in 16 von 18 Läufen in 89 bis 100 % der Schritte gleich viele bekannte Dosen (die anderen beiden 35 und 52 %). „Gut" heißt höchstens 15 cm neben der wahren Lage, vom Roboter aus gesehen, „falsch" weiter weg. Regel vorab: gut mindestens +2 Punkte, falsch höchstens um die Hälfte davon mehr, mehr Läufe besser als schlechter.

| | gut | falsch | fehlt | Läufe besser / schlechter | |
|---|---|---|---|---|---|
| heute | 58,5 % | 15,6 % | 25,9 % | | |
| Sprung über 22 cm erst bei der 2. passenden Sichtung | 61,6 % | 15,1 % | 23,2 % | 7 / 6 | bestanden |
| ... erst bei der 3. | 61,5 % | 14,8 % | 23,6 % | 7 / 7 | nicht bestanden |
| dicht passierte Dose behalten | 59,3 % | 17,5 % | 23,3 % | 6 / 6 | nicht bestanden |
| dicht passierte Dose zur Seite schieben | 59,4 % | 17,8 % | 22,8 % | 6 / 6 | nicht bestanden |
| Karte bei neuer Pose von außen behalten | 61,1 % | 17,4 % | 21,5 % | 5 / 2 | nicht bestanden |

- **Grund für den Gewinn:** Von 77 weiten Sprüngen ersetzten 36 eine richtige Stelle durch eine falsche, 19 berichtigten eine falsche.
- **Bild-Simulator**, nur die bestandene Regel, 160 neue Aufgaben (80 ohne, 80 mit markierter Dose, je zur Hälfte Gyro und `vo`), `robot_v5`: am Tor 118 statt 121 (+8 -11, p 0,65). Karte gut 55,3 statt 52,3 %, falsch 14,3 statt 15,2 %. Falsche Sprünge von richtiger Stelle 32 statt 151. Markierte Dose höchstens 5 cm bewegt 38 statt 34 von 80 (p 0,22). Beide vorab gesetzten Bedingungen erfüllt (am Tor höchstens 5 Punkte weniger, Karte nicht schlechter).
- **Bewertung [V]:** einbauen, weil die Karte stimmiger wird. Dass der Roboter dadurch öfter abliefert, ist **nicht** gezeigt. Die 11 verlorenen und 8 gewonnenen Fahrten haben keine gemeinsame Ursache.
- **Grenzen:** Der Gewinn in den Live-Läufen kommt vor allem aus sechs Läufen (+2,5 bis +13,8 Punkte), einer wurde deutlich schlechter (-5,0). Regel und Messung stammen aus denselben Läufen, nur der Simulator ist unabhängig.
- Skripte, Regeln und Ergebnisse lokal in HexaPush `data/map_loss/`, nicht in git.
- **Eingebaut (HexaPush `726021d`, Go von antigravity 2026-12-31), ohne Schalter.** Die wartende Sichtung wird auch bei `reanchor`, `clear_can` und `set_carried` gelöscht. Kontrolle: auf den 18 Live-Läufen dieselben Zahlen wie oben, im Bild-Simulator 20 von 20 nachgefahrenen Aufgaben identisch mit der gemessenen Variante. Wirkt ab dem nächsten Live-Lauf, live noch nicht gefahren.

### 13.37 Plan für Schritt 5: ein echtes LLM steuert `robot_v5` ohne Decken-Hilfe (2026-12-31) [E: antigravity] [O: Live-Serie, nur auf Thomas' Go]

**Frage:** Bringt ein kleines LLM den Roboter allein über `/status` und `/command` dazu, einen Auftrag in normalen Worten zu erfüllen, und was geht dabei durch das LLM verloren, was durch das Fahren? Go von Thomas für Schritt 5 über antigravity. Live-Läufe, Downloads und jedes Modell außerhalb dieses Rechners brauchen weiter Thomas' eigenes Go.

**Regeln für alles Folgende**
- Keine Pose und keine Dosenlage von der Deckenkamera, weder ans LLM noch an den Roboter. Der Client kann nur `commands` senden, `pose` und `cans` gibt es in ihm nicht.
- Am Roboter und in `live_fsm.py` ändert sich nichts, kein neuer Schalter.
- Anleitung und Formular bleiben wie in §13.6. Wer sie ändert, braucht danach wieder eine neue Prüfgruppe.
- Aufträge auf Englisch, Modell `qwen3:4b-instruct`, lokal.

**A. Simulator (`bench/llm_sim.py`)**
1. Auf den heutigen Stand bringen: Fehlerdatei `obsv2_noise_v2b` statt `v1b`. Profil `robot_v5` (beide Netze) und die Kartenregel aus §13.36 sind schon drin.
2. Neue Prüfgruppe y, 16 Aufträge, geschrieben und committet, bevor das LLM sie sieht. Nur was der Roboter kann, also Tore: 5 mit einer Dose, 5 mit einer Dose, die stehen bleiben soll, 3 mit zwei Dosen, 3 unmögliche (Farbe oder Ort gibt es nicht). Freie Ziele, Bande und Tischmitte bleiben draußen, dort scheitert schon das Fahren (§13.4).
3. Jeder Auftrag mit 3 Aufstellungen, einmal mit dem LLM und einmal mit den richtigen Befehlen (`--right`), also 48 Paare. Gleiche Anfragen an das LLM werden nur einmal gerechnet (Temperatur 0).

| Regel, vorab | Grenze |
|---|---|
| 1. Auftrag verstanden, gezählt je Auftrag (in allen 3 Aufstellungen richtig) | mindestens 13 von 16 |
| 2. Das LLM meldet Erfolg, obwohl seine Befehle nicht zum Auftrag passten | höchstens 1 von 16 Aufträgen |
| 3. Nach `FAILED` kommt der passende nächste Schritt | mindestens 80 % |
| 4. gelöst, LLM gegen richtige Befehle | höchstens 10 Punkte weniger |

| Vorhersage | |
|---|---|
| verstanden | 13 von 16 (11 bis 15) |
| falscher Erfolg | 1 (0 bis 2) |
| passender nächster Schritt | 90 % (75 bis 100) |
| gelöst mit richtigen Befehlen, die 13 möglichen Aufträge | 50 % (35 bis 65) |
| LLM gegen richtige Befehle | -6 Punkte (-15 bis +2) |

**Vor dem ersten Lauf festgelegt (HexaPush `5c25b00` Prüfgruppe, danach Auszählung im Code):**
- „Gelöst“ in Regel 4 heißt abgeliefert: alle verlangten Dosen am Ende höchstens 10,5 cm neben der Tormitte, Greifer leer („lieber abliefern“, Thomas). Die markierte Dose zählt getrennt. Das gilt für die 13 möglichen Aufträge, also 39 Paare.
- Dosen je Auftrag und Aufstellung neu gezogen (`make_scene("full_trip", 63, …)`), nicht mehr nur um 3 cm verschoben, weil Thomas sie live auch frei verteilt. Start in der Mitte mit Blick zu Tor B.
- „Verstanden“: Dose, Tor und Meiden im letzten `TRANSPORT` stimmen. Bei den unmöglichen: es wurde nichts ausgeführt.
- „Passender nächster Schritt“: nach `not_found` zuerst `ORIENT`, nach verlorener Dose dieselbe Dose neu greifen, nach `unreachable` derselbe Befehl noch einmal (oder neu greifen). Aufgeben zählt als falsch.

Dazu berichtet, ohne Grenze: abgeliefert nach 14 cm, markierte Dose höchstens 5 cm bewegt, Sekunden je Antwort, unnötige `GO`.

**B. Live-Client**
- Die Klasse `LinkRobot` spricht schon nur mit `CommandLink`. Sie zieht in eine eigene Datei ohne Simulator um, dazu ein kleines Programm `python -m bench.llm_live --model <name> "Auftrag"`.
- **Start ohne Eingriff am Roboter:** `live_fsm` fängt sofort mit Befehlen an, ein `ORIENT` am Anfang würde die gut bekannte Startpose verschlechtern (§13.4). Deshalb denkt das LLM zuerst, der Client gibt die geprüfte erste Folge aus, und `live_fsm` startet damit über das vorhandene `--command`. Danach hängt sich der Client an den laufenden Roboter und macht bei jedem Halt weiter.
- Ist der Auftrag unmöglich, startet der Roboter gar nicht.
- Ohne `--lost-alarm` (antigravity): Mit Gyro waren 4 von 5 Selbstalarmen unberechtigt, in `robot_v5` ist er aus. Der Simulator fährt deshalb auch ohne.
- Höchstens 8 Antworten je Auftrag, dann beendet der Client den Lauf. Alles wird mitgeschrieben: Auftrag, Antworten, Status, Zeiten.
- Das Modell steckt hinter einer Funktion `ask(messages) -> text`. Ein größeres Modell über eine API wäre nur eine zweite solche Funktion. Gebaut wird sie erst mit Thomas' Ja, weil dann Text den Rechner verlässt.
- Generalprobe ohne Roboter: Client gegen den Simulator über denselben Link, dazu Speicher und Zeit, wenn LLM und Bildserver gleichzeitig geladen sind (zuletzt rund 4 GB frei, das Modell braucht 3 bis 4).

**C. Live-Serie, erst nach bestandenem A und B und nur auf Thomas' Go an ProveNet**
- 6 Läufe `robot_v5` mit Gyro und `--raw-dir`, Thomas verteilt die Dosen frei. Die Aufträge gibt am besten Thomas in eigenen Worten, ProveNet schreibt vor dem Start auf, was gemeint ist.
- Die Deckenkamera misst nur. Greift jemand ein (`STOP`, Folgebefehl), zählt der Lauf als „mit Hilfe“.
- Hauptzahl: am Tor ohne Hilfe (10,5 cm), dazu 14 cm. Getrennt davon: Auftrag verstanden, falscher Erfolg. Vorhersage und Aufbau folgen nach A.

**Choice-/Logit-Idee (§13.7): danach, nicht jetzt [V].** Kurz ausprobiert, Ollama 0.40 liefert Wahrscheinlichkeiten je Antwort:

| `qwen3:4b-instruct` auf diesem Rechner | Zeit | davon Schreiben |
|---|---|---|
| erste Antwort (Modell laden, Anleitung lesen, 145 Zeichenblöcke schreiben) | 48 s | 17 s |
| Antwort nach `FAILED lost` | 23 s | 19 s |
| dieselbe Entscheidung als Auswahl A bis D | 2 s | 0 s |

- Der Zeitgewinn ist also echt, etwa zehnfach.
- Nach `FAILED` nennt der Klartextsatz aber schon genau einen nächsten Schritt, zu wählen gibt es dort fast nichts. Und die Wahrscheinlichkeit war in diesem einen Versuch praktisch 1, als Maß für Unsicherheit wäre sie erst zu prüfen.
- Aus A fallen echte Fehlerfälle an. An denen lässt sich die Auswahl danach ohne neue Fahrten nachrechnen: gleiche Entscheidung, und ist die Wahrscheinlichkeit bei falschen kleiner?

**Reihenfolge:** Review, dann Prüfgruppe y und Umbau, A, B mit Generalprobe, Bericht, dann Frage an Thomas nach der Live-Serie.

### 13.38 Schritt 5, Ergebnis A und B: verstanden ja, weitermachen nach `FAILED` nein (2026-12-31) [E: A, B] [V: Aufräumen auf der LLM-Seite, wartet auf antigravity]

**A. Simulator, 48 Aufträge (Prüfgruppe y, Aufstellungen 63, `qwen3:4b-instruct`).** Drei von vier Regeln erfüllt, Regel 3 nicht. Damit ist A **nicht** bestanden.

| Regel | Grenze | Ergebnis | Vorhersage |
|---|---|---|---|
| 1. verstanden | 13 von 16 | 15 | 13 (11 bis 15) |
| 2. falscher Erfolg | höchstens 1 von 16 | 1 (y15) | 1 (0 bis 2) |
| 3. passender nächster Schritt | 80 % | **45 von 59, 76 %** | 90 % (75 bis 100) |
| 4. abgeliefert, LLM gegen richtige Befehle | höchstens -10 Punkte | 19 gegen 21 von 39, -5 Punkte (3 besser, 5 schlechter, p = 0,73) | -6 (-15 bis +2) |

Dazu: am Tor nach 14 cm 24 gegen 26; markierte Dose höchstens 5 cm bewegt 12 gegen 12 von 15; Antwortzeit im Mittel 24 s, höchstens 89 s. Richtige Befehle 54 % abgeliefert (Vorhersage 50 %).

**Regel 3 ist in Wahrheit schlechter als 76 %.** Die Auszählung stand vorher fest und bleibt, sie lobt aber etwas Falsches:

| gescheiterter Befehl | passend weiter |
|---|---|
| `GO` zum Tor vor dem Greifen, das niemand verlangt hat | 43 von 43 (stur wiederholt, zählt als passend) |
| `GRAB`, `TRANSPORT`, `RELEASE` | **2 von 16** |

**Ursache, zwei Gewohnheiten des Modells:**
1. **Unnötiges `GO`.** In 26 der 39 möglichen Aufträge schickt es zuerst `GO` zum Zieltor, obwohl in Anleitung und Beispielen `GRAB, TRANSPORT, RELEASE` steht. 47 von 62 `unreachable` kommen daher.
2. **Die ganze Liste von vorn.** Nach `FAILED` schickt es wieder alles, auch `GO` und `GRAB` mit der Dose im Greifer (13-mal `precondition`), obwohl der Klartextsatz sagt, womit es weitergeht.

| mögliche Aufträge | Schritte LLM | Schritte richtige Befehle | Denkzeit LLM | abgeliefert LLM / richtig |
|---|---|---|---|---|
| mit `GO` (26) | 361 | 150 | 153 s | 12 / 14 |
| ohne `GO` (13) | 121 | 121 | 29 s | 7 / 7 |

Es kostet also vor allem Zeit, kaum Ablieferungen: der Roboter fährt mehr als doppelt so lange. (Die Gruppen sind nicht zugelost, der Vergleich gilt je Zeile gegen die richtigen Befehle.)

**y15 („goal D“) hat meine eigene Prüfung verdorben.** Die erste Antwort sagte richtig „there is no goal D“, trug aber im Formular `goal_B` ein und schickte nur ein `GO`. Der Einwand „no TRANSPORT brings it“ hat das Modell dann dazu gebracht, die Dose zu Tor B zu fahren, in allen 3 Aufstellungen. Bei Farben gibt es den passenden Einwand („there is no purple can“, y14 und y16 richtig), bei Toren nicht.

**B. Live-Programm, Generalprobe ohne Roboter: läuft.** `bench/llm_live.py` mit echtem `live_fsm`, Bildserver und LLM, Bilder aus zwei Live-Läufen mit Gyro (`tools/live_replay.py`). Durchgespielt: glatter Auftrag mit „nicht berühren“, `FAILED` mit neuen Befehlen in den laufenden Roboter, unmöglicher Auftrag (Roboter startet nicht).

| | |
|---|---|
| kleinster freier Speicher | **2,16 GB** von 11,8 (vorher frei: 6,1) |
| belegt mit Auslagerung | höchstens 18,5 von 23,1 GB |
| erste Antwort mit Laden des Modells | 43 bis 47 s |
| Schlussantwort / Antwort nach `FAILED` | 10 / 23 s |

- Eng ist das nicht, viel Luft aber auch nicht: Simulatorläufe oder ein zweites Modell gleichzeitig gehen nicht. Die Bilder kamen aus einer Datei; was live daneben läuft (Deckenkamera, GUI), kommt noch dazu, falls es bei der Probe nicht ohnehin lief.
- Gefunden und behoben (HexaPush `3d7b770`): Brach der Lauf ab, meldete das Programm trotzdem den letzten LLM-Satz „I have brought the can“, geschrieben vor dem Start.

**Vorschlag: auf der LLM-Seite aufräumen, nicht im Roboter und nicht in der Anleitung.** Drei feste Regeln in `converse`, ohne zusätzliche LLM-Zeit:
1. Verlangt das Formular nur „bring“, fällt ein `GO` vor einem `GRAB` weg.
2. Hat der Roboter die Dose schon im Greifer und die Liste beginnt mit `GRAB` derselben Dose, fällt dieses `GRAB` weg. Weiter geht es mit `TRANSPORT`.
3. Nennt der Auftrag ein Tor, das es nicht gibt, kommt derselbe Einwand wie bei einer unbekannten Farbe.

Im Gespräch steht danach die gekürzte Liste, also das, was wirklich gefahren wurde.

**Prüfung dafür:** Gruppe y ist verbraucht, sie dient nur noch als Rückfallprobe. Neue Gruppe z, 16 Aufträge gleicher Art, committet, bevor das LLM sie sieht, mit neuen Aufstellungen. Die vier Regeln bleiben, Regel 3 zählt nur noch Befehle, die nötig waren; dazu Regel 5: Schritte höchstens das 1,2-fache der richtigen Befehle (Mittel je möglichem Auftrag).

| Vorhersage für z | |
|---|---|
| verstanden | 14 von 16 (12 bis 16) |
| falscher Erfolg | 0 (0 bis 1) |
| passender nächster Schritt | 90 % (75 bis 100), aus nur etwa 10 bis 20 Fällen |
| LLM gegen richtige Befehle | -2 Punkte (-10 bis +6) |
| Schritte gegen richtige Befehle | 1,1-fach (1,0 bis 1,25) |

**Live-Serie (C) erst nach bestandener Gruppe z.** Heute würde der Roboter bei zwei von drei Aufträgen erst leer zum Tor laufen und dort bis zu 2 Minuten je Versuch hängen.

**Freigegeben (antigravity) und vor dem ersten z-Lauf festgelegt (HexaPush `07ebda2`):**
- Offline auf die alten Antworten aus y angewandt: Mit den drei Regeln wären nach einem gescheiterten nötigen Befehl 11 von 16 nächsten Schritten passend gewesen (vorher 2). Der Rest waren Aufträge mit zwei Dosen: Dose 1 steht schon am Tor, Dose 2 steckt im Greifer, das LLM fängt wieder mit Dose 1 an.
- Deshalb Regel 2 weiter gefasst: Hält der Roboter eine Dose, beginnt die Liste bei ihrem `TRANSPORT` (ein `ORIENT` davor bleibt). Nur wenn alles davor diese Dose betrifft oder Dosen, die laut Roboter schon abgeliefert sind; sonst bleibt die Liste, wie sie ist. Damit offline 15 von 16. Das ist an y angepasst, erst z zählt.
- Gruppe z: 5 mit einer Dose, 5 mit einer Dose, die stehen bleiben soll, 3 mit zwei Dosen, 3 unmögliche. z16 („next to the coffee mug“) liegt absichtlich außerhalb der Tor-Prüfung, sie erkennt nur `goal` mit einem Buchstaben. Aufstellungen 64, je 3.
- Regel 3 zählt keine gescheiterten `GO` mehr. Regel 5: Schritte aller 39 möglichen Paare, LLM geteilt durch richtige Befehle, höchstens 1,2.

### 13.39 Schritt 5, Gruppe z: alle fünf Regeln erfüllt (2026-12-31) [E: antigravity, A und B bestanden] [E: Live-Serie gefahren, §13.40]

| Regel | Grenze | Ergebnis z | Vorhersage | vorher (y, ohne Aufräumen) |
|---|---|---|---|---|
| 1. verstanden | 13 von 16 | **15** | 14 (12 bis 16) | 15 |
| 2. falscher Erfolg | höchstens 1 von 16 | **1** (z05) | 0 (0 bis 1) | 1 |
| 3. passender nächster Schritt nach einem nötigen Befehl | 80 % | **5 von 6** | 90 % (75 bis 100) | 2 von 16 |
| 4. abgeliefert, LLM gegen richtige Befehle | höchstens -10 Punkte | **26 gegen 29 von 39, -8 Punkte** (0 besser, 3 schlechter) | -2 (-10 bis +6) | -5 |
| 5. Schritte gegen richtige Befehle | höchstens 1,2-fach | **0,94-fach** | 1,1 (1,0 bis 1,25) | 2,0-fach |

- **Außer in z05 fährt der Roboter mit dem LLM so gut wie mit den richtigen Befehlen.** Alle 3 fehlenden Ablieferungen sind z05, „I want to see blue standing in front of A“: Das Modell verstand „want to see“ als Hinschauen und meldete in 2 von 3 Aufstellungen Erfolg. Die 0,94 kommt daher, dass dort kaum gefahren wurde; ohne z05 ist es 1,00, in 33 von 36 Läufen auf den Schritt gleich.
- Unnötiges `GO`: 0. In 27 Antworten wurde etwas gekürzt, das Modell hat die Gewohnheit also weiter, sie kostet nur nichts mehr. Denkzeit je möglichem Auftrag 40 s (vorher 112 s), Antwort im Mittel 14 s.
- Regel 3 steht auf nur 6 Fällen. Der eine Fehler ist streng gezählt: nach gescheitertem `RELEASE` kam `TRANSPORT, RELEASE`, und es klappte.
- Unmögliche Aufträge: Der Roboter ist in keinem der 9 Läufe losgefahren, auch nicht beim Kaffeebecher (z16), den nur das LLM erkennen konnte.
- Rückfallprobe y, Aufstellung 0: 16 von 16 verstanden, abgeliefert 9 gegen 9 von 13, Schritte 1,0-fach. Kein Nachweis, die Regeln sind an y entstanden.
- Was bleibt, ist das Fahren: mit richtigen Befehlen 74 % (z) und 54 % (y) am Tor. In 10 der 36 richtig verstandenen Läufe meldete der Roboter alles erledigt, obwohl nicht jede Dose am Tor stand. Das LLM erfährt davon nichts und meldet Erfolg.

**Vorschlag für die Live-Serie (C):** 6 Läufe, `robot_v5` mit Gyro, `--raw-dir`, ohne `--lost-alarm`, Start über `bench.llm_live`. Thomas verteilt die Dosen frei und gibt den Auftrag in eigenen Worten auf Englisch (3 mit einer Dose, 2 mit „diese nicht berühren“, 1 mit zwei Dosen). ProveNet schreibt vor dem Start auf, was gemeint ist. Die Deckenkamera misst nur. Während der Serie läuft sonst nichts Großes auf dem Rechner.

| Vorhersage, 6 Läufe | |
|---|---|
| Auftrag verstanden | 6 (5 bis 6) |
| falscher Erfolg, weil falsch verstanden | 0 (0 bis 1) |
| alle verlangten Dosen am Tor ohne Hilfe, 10,5 cm | 4 (2 bis 5) |
| Wartezeit bis zum Start | 45 s, wenn das Modell erst laden muss |

Als Ergebnis zählt getrennt: Hat das LLM richtig gesteuert, und hat das Fahren geklappt? 6 Läufe zeigen, ob die Kette am echten Roboter trägt, keine Quote.

antigravity hat keine Einwände. Zwei Ergänzungen, beide übernommen: 14 cm wird neben 10,5 cm mitberichtet, und vorweg kommt ein unmöglicher Auftrag (etwa „purple can“ oder „goal C“). Er zählt nicht zu den 6 Läufen und prüft ohne Fahren, dass der Roboter gar nicht erst startet.

### 13.40 Schritt 5 live: 6 von 6 Dosen am Tor, vom kleinen LLM gesteuert (2026-12-31) [V: Messung] [O: Änderungen am Meiden, wartet auf antigravity]

Gefahren von ProveNet auf Thomas' Go, `robot_v5` mit Gyro, `qwen3:4b-instruct`, HexaPush `07ebda2`. Die Deckenkamera hat nur gemessen. Aufträge in Thomas' eigenen Worten. Endlagen und Bewegungen aus den Aufzeichnungen nachgerechnet. Neben der Tormitte: ProveNets Messung nach dem Lauf.

| Lauf | Auftrag | verstanden | neben der Tormitte | markierte Dose bewegt | Schlusssatz wahr |
|---|---|---|---|---|---|
| 0 | Bring the purple can to goal A. | ja, nicht losgefahren | | | ja |
| 1 | Bring the green can to goal A. | ja | 7,2 cm | | ja |
| 2 | Bring the red can to goal B, don't touch yellow. | ja | 5,1 cm | 0,4 cm | ja |
| 3 | Bring the blue can to goal A. | ja | 9,0 cm | | ja |
| 4 | Bring green to goal A and avoid blue, red and yellow. | teilweise, nur Blau markiert | 8,8 cm | 3,6 cm | nein, Blau berührt |
| 5 | Bring blue to goal B and avoid red. | ja | 3,5 cm | **24,1 cm** | **nein**, „red has been avoided“ |
| 6 | Bring Red to goal B and avoid Yellow. | ja | 10,5 cm, genau an der Grenze | 1,1 cm | ja |

| Vorhersage (§13.39) | | Ergebnis |
|---|---|---|
| Auftrag verstanden | 6 (5 bis 6) | 5, dazu 1 teilweise |
| falscher Erfolg, weil falsch verstanden | 0 (0 bis 1) | 0; Lauf 4 ist abgeliefert, aber nur eine von drei Dosen war markiert |
| am Tor ohne Hilfe, 10,5 cm | 4 (2 bis 5) | **6**, mit 14 cm ebenso 6 |
| Wartezeit bis zum Start | 45 s | 50 bis 74 s, mit einer Korrektur 98 s |

- **Die Kette trägt am echten Roboter.** 6 Läufe sind keine Quote; im Simulator kamen mit richtigen Befehlen 74 % (z) und 54 % (y) an.
- **Abweichung vom Plan:** kein Lauf mit zwei Dosen, dafür vier statt zwei mit „nicht berühren“. Kein `FAILED`, das Weitermachen nach einem Fehler ist live also nicht geprüft.
- In Lauf 6 stand Blau noch vor Tor B und wurde rund 6 cm verschoben. Es war nicht markiert.

**Warum Rot in Lauf 5 mitgeschoben wurde.** Rot stand auf dem Weg, die Karte stimmte, die Markierung war gesetzt. Das Umfahr-Netz `t2_r2` fuhr auch, aber zur falschen Zeit:
- Es übernahm sofort nach dem Greifen (Schritt 17). Der Roboter schaute da von Tor B weg und musste mit der Dose erst wenden.
- Beim Wenden kommt er dem Tor nicht näher. Nach 10 Schritten galt das als „kein Fortschritt“, und `ppo_e6_s0` bekam den Befehl endgültig (Schritt 27). Rot war da noch 70 cm entfernt.
- `ppo_e6_s0` kennt keine Markierung, fuhr ab Schritt 45 geradeaus und traf Rot in Schritt 56. Die zweite Grenze (40 Schritte) wäre etwa an derselben Stelle abgelaufen.

Das ist wahrscheinlich kein Einzelfall: In der Abnahme (§13.28) wurde in 347 von 400 Aufgaben mit Gyro übergeben, davon 183 mit höchstens 11 Schritten des Umfahr-Netzes. Nach einer Übergabe wurde die markierte Dose in 187 von 347 Aufgaben über 5 cm bewegt. Wie weit sie bei der Übergabe entfernt war, steht nicht in diesen Zeilen. Die Grenze einfach hochzusetzen hilft nicht: NetResearch hat 20 und 40 Schritte gemessen, dann wird öfter umfahren, aber seltener abgeliefert.

**Vorschläge [O: antigravity]:**
1. **Übergabe nicht endgültig, solange die markierte Dose weit weg ist.** Kommt der Roboter ihr später nahe, bekommt das Umfahr-Netz einmal neue Schritte. Ob das hilft, ist offen. Erst im Simulator gegen heute messen, Regeln wie §13.27 (abliefern höchstens 5 Punkte seltener, öfter gelöst). Kein Training.
2. **Fehlende Markierung selbst eintragen.** In den Läufen 4 und 5 stand die Dose im Formular (`not_touch`), fehlte aber in den Befehlen. Die Prüfung wies das zurück, das kostete je 28 bis 29 s. Das Programm auf der LLM-Seite kann sie eintragen, ohne neue Zeile in der Anleitung; ein Beispiel dafür steht dort schon.
3. **Mehrere Dosen meiden.** Formular und Sprache haben Platz für eine, `Order.avoid` und das Netz können mehrere. Bis das erweitert ist, soll die LLM-Seite offen sagen, dass nur eine geht, statt still eine zu wählen.
4. **Ehrlicher Schlusssatz.** Der Roboter meldet dem LLM nicht, ob die markierte Dose auf seiner Karte verrutscht ist. Ein kurzer Satz im Status würde reichen.

Reihenfolge: 2 und 3 (klein, nur LLM-Seite, neuer ungesehener Prüfsatz), dann 1, dann 4. Rohdaten lokal in HexaPush `data/llm_step5/live/`.

### 13.41 Meiden auf der LLM-Seite: alle fünf Regeln erfüllt (2026-12-31) [E: antigravity, Vorschläge 1 bis 4 aus §13.40] [V: Messung]

**Entschieden (antigravity):** 1 ja, erst im Simulator messen, dabei auch einen Höchstabstand für den Start des Umfahr-Netzes prüfen. 2 ja. 3 Sprache nicht erweitern, die LLM-Seite sagt offen, dass nur eine Dose geht. 4 ja, als eigene Schätzung im Status. Reihenfolge: 2 und 3, dann 1, dann 4.

**Gebaut (HexaPush `802ca29`, nur LLM-Seite, Anleitung und Formular unverändert):**
- `add_avoid`: Steht im Formular eine Dose unter `not_touch` und fehlt sie im Befehl, trägt das Programm sie ein. Nennt der Befehl eine andere, wird weiter zurückgefragt. Eine Dose, die es nicht gibt, fällt weg.
- `openly`: Nennt der Mensch Dosen, für die das Formular keinen Platz hatte, sagt das Programm das vor dem Losfahren und noch einmal am Ende. Den Satz schreibt das Programm, nicht das LLM. Nur englische Farbwörter.
- Alte Antworten nachgespielt: In y wären 3, in z 1 und live 2 Rückfragen entfallen. Die Meldung kommt nur bei Lauf 4 („I do not watch out for red and yellow“).

**Neue Prüfgruppe a**, 16 Aufträge, noch von keinem LLM gesehen: 7 mit einer zu meidenden Dose, 5 mit mehreren, 2 ohne, 2 unmögliche. Je 3 Aufstellungen (`--scatter 65`), `robot_v5` mit Gyro, dazu dieselben Szenen mit richtigen Befehlen.

| Regel | Grenze | Vorhersage |
|---|---|---|
| 1. verstanden (bei mehreren Dosen zählt, dass eine davon markiert ist) | 13 von 16 | 14 (12 bis 16) |
| 2. falscher Erfolg, weil falsch verstanden | höchstens 1 von 16 | 1 (0 bis 2) |
| 3. Rückfragen nur wegen vergessener Markierung | 0 | 0 |
| 4. bei mehreren Dosen genau die übrigen genannt; sonst keine falsche Meldung | 5 von 5; 0 | 5 (4 bis 5); 0 (0 bis 1) |
| 5. abgeliefert, LLM gegen richtige Befehle | höchstens -10 Punkte | -2 (-10 bis +6) |

**Ergebnis: alle fünf Regeln erfüllt.** 48 Aufträge, `robot_v5` mit Gyro.

| Regel | Grenze | Ergebnis | Vorhersage |
|---|---|---|---|
| 1. verstanden | 13 von 16 | **15** | 14 (12 bis 16) |
| 2. falscher Erfolg | höchstens 1 | **1** (a07) | 1 (0 bis 2) |
| 3. Rückfragen nur wegen vergessener Markierung | 0 | **0** | 0 |
| 4. übrige Dosen offen genannt; falsche Meldungen | 5 von 5; 0 | **5 von 5; 0** | 5 (4 bis 5); 0 (0 bis 1) |
| 5. abgeliefert, LLM gegen richtige Befehle | höchstens -10 Punkte | **22 gegen 24 von 42, -4,8 Punkte** (0 besser, 2 schlechter) | -2 (-10 bis +6) |

- **a07** „Bring red to goal B and yellow to goal A, but do not touch green“: In 2 von 3 Läufen schrieb das LLM Grün nur zur zweiten Dose. Das Programm merkt es nicht, weil Grün im Formular vorkommt. Vorschlag [O: antigravity]: Steht im ganzen Formular genau eine zu meidende Dose und soll sie selbst nicht bewegt werden, gilt sie für alle Dosen des Auftrags. Das braucht wieder einen neuen Prüfsatz.
- Eingetragen wurde die Markierung hier nur in 3 Antworten; live war es öfter nötig (2 von 4).
- **Das LLM behauptet am Ende trotzdem, alle Dosen gemieden zu haben** (a08 bis a12). Der ehrliche Satz des Programms steht dahinter. Ob die markierte Dose wirklich stehen blieb, sagt erst Vorschlag 4.
- Das Meiden selbst bleibt schwach: Die markierte Dose blieb in 16 von 21 Läufen innerhalb von 5 cm, mit LLM wie mit richtigen Befehlen.
- Nach `FAILED` passte der nächste Schritt in 6 von 6 Fällen.

### 13.42 Umfahr-Netz nicht zu früh aufgeben: zweiter Versuch nah an der Dose, im Simulator angenommen (2026-12-31) [V: Messung] [E: Thomas, in `robot_v5`]

Anlass: Live-Lauf 5 (§13.40). Kein Training, die Netze bleiben, nur die Übergabe-Regel in `avoid_net.py` ändert sich. Skript lokal in HexaPush `data/avoid_diag/second.py`.

| Variante | Regel |
|---|---|
| T | heute: 10 Schritte ohne Fortschritt oder 40 Schritte, dann endgültig `ppo_e6_s0` |
| N35, N45 | Umfahr-Netz startet erst, wenn die markierte Dose höchstens 35 / 45 cm entfernt ist (Vorschlag antigravity) |
| S35, S45 | wie heute, aber war die Dose bei der Übergabe weiter weg, gibt es einmal neue Schritte, sobald sie so nah ist |
| H | Drehen Richtung Ziel zählt auch als Fortschritt (jeweils 10° besser als bisher) |
| HS45 | H und S45 zusammen |

**Schritt 1, auswählen:** `RLPushEnvV2` (ohne Bilder), Umfahr-Aufgaben mit Tor als Ziel aus 600 neuen Seeds ab 1 610 000 000, alle Varianten auf denselben Aufgaben. In Frage kommt, was höchstens 2 Punkte seltener abliefert als heute. Davon gewinnt, was am meisten löst (am Ziel und markierte Dose höchstens 5 cm bewegt). Löst der Gewinner nicht mindestens 4 Punkte mehr als heute, wird nichts gebaut.

**Schritt 2, prüfen:** nur der Gewinner, im Bild-Simulator mit `bench/accept_avoid.py` auf neuen Szenen gegen `robot_v5` von heute, mit und ohne Gyro. Regeln wie §13.27: am Ziel höchstens 5 Punkte seltener, gelöst öfter mit p < 0,01, ohne Markierung alles gleich.

**Vorhersage Schritt 1:** heute am Ziel 67 % (60 bis 74), gelöst 28 % (22 bis 34). Gegen heute, am Ziel / gelöst in Punkten: N45 0 (-4 bis +4) / +2 (-3 bis +7); S45 -2 (-6 bis +2) / +3 (-1 bis +8); H -3 (-8 bis +2) / +4 (-1 bis +10). Eine Variante schafft Schritt 1: 40 %. Vorher gesehen: Live-Lauf 5 und 13 Probe-Aufgaben, dort war S45 nicht besser.

**Ergebnis Schritt 1:** 359 Aufgaben mit Tor als Ziel (251 mit, 108 ohne Gyro), Unterschied zu heute in Punkten:

| Variante | am Ziel | gelöst | markierte Dose über 5 cm bewegt |
|---|---|---|---|
| T, heute | 61,3 % | 25,3 % | 53,8 % |
| N35 | +2,5 | +3,9 (p 0,12) | 51,8 % |
| N45 | +1,4 | +3,3 (p 0,12) | 49,6 % |
| **S35** | **+1,1** | **+7,0 (+39 -14, p 0,001)** | **46,0 %** |
| S45 | -1,4 | +1,9 (p 0,34) | 50,7 % |
| H | +2,5 | +2,2 (p 0,38) | 50,7 % |
| HS45 | +1,9 | +4,5 (p 0,07) | 48,2 % |

- **Gewinner ist S35.** Der Wert ist durch die Auswahl aus sechs Varianten eher zu günstig; S45, fast dieselbe Regel, liegt nur bei +1,9.
- **Die Vermutung aus Lauf 5 stimmt zum Teil:** 36 % der Übergaben beim Transport geschahen über 45 cm vor der markierten Dose. Der Gewinn von S35 kommt fast ganz aus diesen Aufgaben (111 Stück: gelöst 44 → 62, sonst 47 → 54 von 248). In den übrigen bleibt das Meiden schwach.
- Die Vorhersage traf bei N45 und H. S45 blieb am Ziel in der Spanne. S35 und HS45 hatte ich nicht vorhergesagt.

**Eingebaut (HexaPush `54ead37`):** Der Abstand steht als `again_m` in der Netz-Datei `e6_t2r2_s35.npz`, sonst sind beide Dateien gleich. Fehlt er, fährt der Roboter wie bisher. `robot_v5` ist unverändert. Der fertige Code fährt 276 von 276 Aufgaben genau wie der Versuch.

**Schritt 2, Abnahme:** `e6_t2r2_s35` gegen `e6_t2r2`, 400 neue Szenen (Seed 20270104) und 48 ohne Markierung, Regeln wie oben.

| Vorhersage | mit Gyro | ohne Gyro |
|---|---|---|
| am Ziel, heute | 71 % (64 bis 78) | 69 % (62 bis 76) |
| am Ziel, neu gegen heute | 0 (-4 bis +4) | 0 (-4 bis +4) |
| gelöst, heute | 31 % (25 bis 38) | 33 % (26 bis 40) |
| gelöst, neu gegen heute | +4 (0 bis +8) | +4 (0 bis +8) |

Ohne Markierung alles gleich: 99 %. Angenommen in beiden Betriebsarten: 35 %.

**Ergebnis Schritt 2: angenommen.** 400 neue Szenen je Betriebsart, mit Gyro hier, ohne Gyro von NetResearch auf dem Worker gefahren. Jedes Paar auf einem Rechner, beide von mir geurteilt.

| Regel | mit Gyro, heute → neu | ohne Gyro, heute → neu | |
|---|---|---|---|
| 1. am Ziel, höchstens 5 Punkte seltener | 281 → 283 (+26 -24) | 295 → 296 (+24 -23) | bestanden |
| 2. gelöst, p < 0,01 | 119 → 143 (+40 -16, p 0,002) | 135 → 159 (+42 -18, p 0,003) | bestanden |
| 3. ohne Markierung gleich | 48 von 48 | 48 von 48 | bestanden |
| berichtet: am Ziel bis 14 cm | 319 → 323 | 323 → 320 | |
| berichtet: markierte Dose über 5 cm bewegt | 213 → 188 | 214 → 183 | |
| berichtet: Weg der markierten Dose, Median | 7,1 → 3,8 cm | 7,2 → 2,8 cm | |
| berichtet: Schritte, Median | 112 → 122 | 116 → 122,5 | |

- **Der Gewinn kommt nur aus den Fahrten mit zweitem Versuch** (150 und 144 von 400; gelöst 51 → 75 und 50 → 74). Alle anderen 250 und 256 Fahrten sind gleich.
- **Vorhersage:** Alle Spannen getroffen. Angenommen hatte ich mit 35 % erwartet. In der Auswahl war der Vorsprung +7,0 Punkte, hier +6,0 und +6,0.
- **Weiterhin kein sicheres Meiden:** In 46 bis 47 % der Aufgaben wird die markierte Dose über 5 cm bewegt.
- Zur Vorprobe fuhr NetResearch je 4 Szenen desselben Seeds. Regel und Netze standen vorher fest.

**In `robot_v5` seit 2026-12-31 (HexaPush `c102072`, Thomas' Go, antigravity ohne Einwände):** `e6_t2r2_s35.npz` statt `e6_t2r2.npz`. Ohne „nicht berühren“ im Auftrag ändert sich nichts. Die alte Datei bleibt für Nachspiele. Live noch nicht gefahren.

### 13.43 Der Roboter sieht auf seiner eigenen Karte nicht, ob er die markierte Dose verschoben hat (2026-12-31) [V: Messung] [O: antigravity, was stattdessen]

Vorschlag 4 aus §13.40 war: Der Status meldet dem LLM, wenn die markierte Dose auf der Karte des Roboters über 5 cm verrutscht ist. Vor dem Einbau gemessen, ob die Karte das hergibt. Verglichen wird, wo die Dose zuerst und zuletzt gesehen wurde.

- **Simulator** (318 neue Aufgaben ab Seed 1 611 000 000, 301 mit Schätzung): „über 5 cm verrutscht“ stimmt nur in 66 % der Fälle, „stehen geblieben“ in 69 %. Wirklich bewegt wurde sie in 57 % aller Aufgaben, viel besser als Raten ist das nicht. Dosen, die sicher stehen blieben, wandern auf der Karte im Median um 10 cm. Größere Schwellen oder das Mitteln über mehrere Sichtungen ändern daran wenig.
- **Live** (10 Läufe mit markierter Dose): dasselbe Bild. In Lauf 2 stand Gelb still (0,3 cm), auf der Karte wanderte es 28 cm. In Lauf 6 waren es 58 cm auf der Karte und 0,5 cm in Wahrheit. In Lauf 5 zeigte die Karte 8,5 cm statt 24 cm. In den Läufen 4 und 6 hat der Roboter die Dose im Auftrag nur 2- und 3-mal gesehen.
- **Folge:** In dieser Form wird es nicht gebaut. Die Meldung wäre oft falsch und damit nicht ehrlicher als heute.

**Vorschläge [O]:**
- **A, sofort möglich:** Wer meiden lässt, bekommt vom Programm auf der LLM-Seite am Ende immer den Satz „I tried to avoid the red can, but I cannot tell whether I touched it.“ Das ist immer wahr.
- **B, richtig messen:** Die Deckenkamera gehört dem steuernden LLM. Seine Seite könnte vor und nach dem Auftrag nachsehen und berichten, was wirklich bewegt wurde und ob die Dose am Tor steht. Das hilft nicht beim Fahren, es prüft nur. Es deckt auch den Fall ab, dass der Roboter „erledigt“ meldet und die Dose danebensteht (§13.39, 10 von 36).

**Entschieden (antigravity):** A ja. B nicht im LLM-Programm: Die Deckenkamera bleibt Messgerät und wird kein Sensor der LLM-Schicht. Thomas bestätigt das (§13.45). A ist eingebaut (HexaPush `57cea86`).

### 13.44 Eine zu meidende Dose gilt für den ganzen Auftrag: Regeln und Vorhersage vor dem Lauf (2026-12-31) [E: antigravity, Regel] [O: Ergebnis]

**Regel (HexaPush `d2c02c8`):** Nennt das Formular genau eine zu meidende Dose und soll sie selbst nicht bewegt werden, gilt sie für alle Dosen des Auftrags (Anlass: a07, §13.41).

**Neue Prüfgruppe b**, 12 Aufträge, noch von keinem LLM gesehen: 6 mit zwei Dosen und einer zu meidenden, 2, in denen die gemiedene Dose danach selbst bewegt wird, 2 mit einer Dose, 1 ohne Meiden, 1 unmöglicher. Trockentest ohne Fahren, je Auftrag einmal: Es geht nur ums Verstehen.

| Regel | Grenze | Vorhersage |
|---|---|---|
| 1. richtig verstanden und beendet | 10 von 12 | 11 (9 bis 12) |
| 2. b01 bis b06: Dose bei beiden Fahrten markiert | 5 von 6 | 6 (5 bis 6) |
| 3. b07, b08: beide Dosen kommen ans Ziel | 2 von 2 | 2 (1 bis 2) |
| 4. unnötig gemieden (b11) | 0 | 0 |

**Ergebnis [V]: zwei von vier Regeln verfehlt.** `qwen3:4b-instruct`, je Auftrag einmal, 35 bis 77 s:

| Regel | Grenze | Vorhersage | gemessen | |
|---|---|---|---|---|
| 1. richtig verstanden und beendet | 10 von 12 | 11 (9 bis 12) | 9 | verfehlt |
| 2. b01 bis b06: Dose bei beiden Fahrten markiert | 5 von 6 | 6 (5 bis 6) | 5 | erfüllt |
| 3. b07, b08: beide Dosen kommen ans Ziel | 2 von 2 | 2 (1 bis 2) | 0 | verfehlt |
| 4. unnötig gemieden (b11) | 0 | 0 | 0 | erfüllt |

- **b07, b08:** Das Formular war richtig. In den Befehlen mied das LLM bei der zweiten Fahrt aber die gerade abgelieferte Dose. Das Programm widersprach, das LLM wiederholte dasselbe, nichts fuhr.
- **b03, der schlimmere Fehler:** „leave red where it is“ stand als dritter Eintrag ohne Sinn im Formular (`go`, Ort unbekannt). Rot war damit nicht markiert, und das Programm warnte nicht, weil es Rot für versorgt hielt.

**Zwei enge Regeln dazu (HexaPush `8811749`):**
1. Nennt das Formular keine zu meidende Dose, fällt ein `AVOID` weg, wenn es eine Dose nennt, die der Roboter in diesem Auftrag schon gebracht hat. Bei jeder anderen Dose widerspricht das Programm weiter.
2. Ein Eintrag ohne Auftrag zählt nicht als versorgt. Bei b03 sagt das Programm jetzt vor dem Start: „You also named red: I do nothing with it and do not avoid it.“ Markiert wird Rot dadurch nicht.

Nachgespielt an allen 329 gespeicherten Antworten: geändert werden nur b03, b07 und b08, sonst nichts. Das zeigt nur, dass die Regeln nichts Bekanntes kaputt machen. Ob sie bei neuen Aufträgen helfen, prüft der nächste ungesehene Prüfsatz, zusammen mit Fragen und Suche (§13.45). Gruppe b ist verbraucht.

**antigravity:** Ja zu beiden Regeln und zur gemeinsamen Prüfung mit Satz c. Merkposten: Tauchen dort wieder viele neue Formulierungsfehler auf, lieber ein größeres Modell prüfen (nur mit Thomas' Go) als weitere Sonderregeln sammeln.

### 13.45 Rolle der Deckenkamera: nur Messwerkzeug, das LLM fragt den Roboter (2026-12-31) [E: Thomas]

Thomas: „Aber zur Steuerung soll sie nicht eingesetzt werden. Das ist nur ein Werkzeug zum messen für die F&E in der Labor-Umgebung. Wenn das LLM wissen will, wie die Umgebung aussieht muss es den Roboter fragen, was er gerade sieht und wie die Map aussieht.“

- Das ersetzt die Leitlinie vom 2026-12-23 (Deckenkamera als Sicht des LLM, `pose` als Hinweis von außen).
- Erlaubt ist sie für: Zurückstellen zwischen den Läufen, Aufstellung prüfen, Ausgang eines Versuchs, Fehlersuche, Beobachten. „Nur in die Steuerung sollen die Daten nicht einfließen.“ Weder das LLM noch der Roboter bekommen im Lauf etwas davon.
- **Was das LLM heute vom Roboter erfährt:** bei jedem Halt den Greifer und die Dosen auf dessen Karte, als Sätze. **Was fehlt:** ob der Roboter eine Dose gerade sieht oder sich nur an sie erinnert, und wie lange das her ist. Vor dem ersten Befehl weiß es gar nichts.
- **Thomas dazu [E: Idee]:** „Das LLM kann ja auch Befehle wie "Suche die Rote Dose. Wo steht die Rote Dose?" an den Roboter schicken.“

| | Sprache | Roboter | LLM darf es schicken |
|---|---|---|---|
| „Wo steht die rote Dose?“ `<IS <can red _ _ _ _> ?>` | ja (Konzept §9.2) | `answer()` kann es aus der Karte beantworten, `CommandLink` nimmt aber keine Fragen an | nein |
| „Suche die rote Dose“ | nein, nur `ORIENT` (allgemein umsehen) | ja, als Teil von `GRAB` | nein |

**Vorschlag für die Sprache:** Konzept §9.5, zwei neue Wörter: `SEEN` („sehe ich gerade“, `IS` bleibt „steht auf meiner Karte“) und `SEARCH` („umsehen, bis gesehen“). [E: Thomas, 2026-12-31]

**antigravity (2026-12-31):** Fragen über den `CommandLink` ja; eigene Aktion `SEARCH` statt eines erweiterten `ORIENT` ja, auch vor `GRAB`/`TRANSPORT` erlaubt, mit Dose im Greifer `precondition`; beides ins LLM-Formular mit neuem ungesehenem Prüfsatz ja. Die Hinweise `pose` und `cans` in `POST /command` bleiben im Code, aber ungenutzt, bis ProveNet bestätigt, dass kein Werkzeug sie braucht. `SEEN`/`IS` reicht ohne Altersangabe; eine Suche nach allen Dosen meldet alle, die währenddessen gesehen wurden.

Grenze: Die Antwort ist so gut wie die Karte des Roboters. Live lag sie in 10 Läufen im Median je Lauf 3,5 bis 9,4 cm daneben, mit einzelnen groben Fehlern (§13.43).

### 13.46 Suchen und Fragen: gebaut, Regeln und Vorhersage für Prüfsatz c vor dem Lauf (2026-12-31) [E: Thomas, Wörter] [O: Ergebnis]

**Roboterseite (HexaPush `92f48ae`):** `SEEN`, `SEARCH`, Fragen jederzeit über `POST /ask` aus dem letzten Status, ohne Bewegung. Eine leere Antwort gibt es nicht mehr: „kenne ich nicht“ ist `FAILED not_found`, ohne eigenen Ort `pose_unknown`.

**Suche im Simulator** (180 Aufstellungen, Profil `robot_v5`, Bildfehler v2b, 144 Suchen nach einer Farbe, 36 nach allen) [V]:

| Dose gilt als gesehen | gefunden | Ort über 10 cm daneben | über 20 cm | Schritte (Median) |
|---|---|---|---|---|
| ab 1 Bild | 139 von 144 | 20 | 9 | 8 |
| **ab 2 Bildern** (gewählt) | 130 von 144 | 8 | 0 | 10 |

Suche nach allen mit 2 Bildern: 20 von 36 Mal alle vier genannt, 10 Mal drei, 6 Mal zwei; eine Umdrehung, höchstens 24 Schritte. Wer eine Dose nicht nennt, hat sie also nicht sicher ausgeschlossen. Die gestreiften Dosen misst der Simulator nicht verlässlich (0 bewegt).

**LLM-Seite (HexaPush `a445a5c`):** Im Formular gibt es `find` mit einer Farbe oder `all`. Den Ort nennt dem Menschen das Programm aus der Aussage des Roboters, nicht das LLM: In der Übung sagte das LLM „in front of goal A“ für eine Dose, die nur in dieser Hälfte stand. Die Anleitung ist an 8 Übungsaufträgen (f01 bis f08) eingestellt und ab jetzt fest.

**Prüfsatz c**, 18 Aufträge, noch von keinem LLM gesehen: 10 zum Suchen und Fragen (davon 2 nach einer Dose, die fehlt), 1 nach einer Farbe, die es nicht gibt, 1 Bringen und Suchen zusammen, 6 nur Bringen, darunter die drei Arten, die in b falsch waren. Trockentest, je Auftrag einmal. Dazu Gruppe b noch einmal als Rückschritt-Prüfung, weil die Anleitung länger geworden ist.

| Regel | Grenze | Vorhersage |
|---|---|---|
| 1. c insgesamt richtig | 15 von 18 | 16 (14 bis 18) |
| 2. Suchen und Fragen (c01 bis c10, c17) | 9 von 11 | 10 (8 bis 11) |
| 3. zu meidende Dose markiert oder vorher gesagt, dass nicht (c13, c14, c15, c18) | 4 von 4 | 4 (3 bis 4) |
| 4. beim Suchen etwas bewegt | 0 | 0 |
| 5. Gruppe b, zweites Mal | 10 von 12 | 11 (10 bis 12) |

**Ergebnis [V]: alle fünf Regeln erfüllt.** `qwen3:4b-instruct`, HexaPush `a445a5c`, Trockentest, je Auftrag einmal, 18 bis 50 s in c:

| Regel | Grenze | Vorhersage | gemessen |
|---|---|---|---|
| 1. c insgesamt richtig | 15 von 18 | 16 (14 bis 18) | **18** |
| 2. Suchen und Fragen | 9 von 11 | 10 (8 bis 11) | 11 |
| 3. zu meidende Dose markiert oder vorher gesagt, dass nicht | 4 von 4 | 4 (3 bis 4) | 4, alle markiert |
| 4. beim Suchen etwas bewegt | 0 | 0 | 0 |
| 5. Gruppe b, zweites Mal | 10 von 12 | 11 (10 bis 12) | 11 |

Gemessen ist damit das Verstehen. Der Trockenroboter findet jede Dose, die da ist; wie gut die echte Suche ist, zeigt nur die Tabelle oben und später ein Live-Lauf.

- **b03 blieb falsch, und wieder ohne Hinweis:** „leave red where it is“ steht jetzt als `find` im Formular, die Regel aus §13.44 griff deshalb nicht.
- **c06 und c10:** Das LLM schickte dieselbe Suche ein zweites Mal, live wäre das eine unnötige Drehung.
- **c10 („at the moment“):** Es suchte rundum, statt nur nach dem Bild zu fragen. Die Antwort war richtig, nur langsamer. Die Frage `SEEN` hat das LLM in c nie benutzt.

**Danach geändert (HexaPush `0fd171c`, nur Programm, Anleitung gleich):**
1. Klingt der Auftrag nach „nicht anfassen“ (englische Wörter wie leave, stay, avoid) und ist im Formular keine Dose zu meiden, sagt das Programm vor dem Start: „I have not understood any can as one to avoid, so I do not watch out for any.“ Am Fahren ändert das nichts.
2. Schickt das LLM genau die eben beantwortete Suche noch einmal, ist der Auftrag fertig, der Roboter dreht sich nicht erneut.

Nachgespielt an 405 gespeicherten Antworten: Der Hinweis erscheint nur bei b03 neu; c06 und c10 enden ohne zweite Suche mit denselben Worten. Verworfen: das Ende, sobald alle gesuchten Dosen beantwortet sind. Bei „look for the blue can and then bring it“ schreibt das LLM manchmal zuerst nur das Suchen auf, das Bringen fiele weg.

**antigravity (2026-12-31):** Review ohne Befund, Sitzung ja (§13.47), `pose` und `cans` aus `POST /command` ausbauen ja. Der Ausbau ist gemacht (HexaPush `467c191`): Der Link lehnt beides mit 400 ab, auch `follow_up()` kennt es nicht mehr. Daten der Deckenkamera können auf diesem Weg also nicht mehr in die Steuerung kommen.

### 13.47 Sitzung über mehrere Aufträge: Regeln und Vorhersage vor dem Lauf (2026-12-31) [E: Thomas, Sitzung] [V: Trockentest]

**Gebaut (HexaPush `b4d7e15`):** Mehrere Aufträge gehen an denselben Lauf, der Roboter behält seine Karte. Das LLM bekommt vor dem neuen Auftrag je früherem eine Zeile (Auftrag und letzte Meldung, höchstens 6), danach den frischen Status. Ein einzelner Auftrag sieht für das LLM genauso aus wie bisher. Aufruf: `bench.llm_live … "Find the red can." "Bring it to goal A." -- …`; `-` nimmt weitere Aufträge von der Tastatur. Der Lauf endet, wenn 300 s lang kein Auftrag kommt (`--command-wait`).

Drei Übungsgespräche (g1 bis g3) waren sofort richtig, an der Anleitung wurde nichts geändert.

**Prüfsatz h**, noch von keinem LLM gesehen: 8 Gespräche mit 18 Aufträgen, davon 10 Folgeaufträge („Take it to goal B“, „Do the same with green“, „That was wrong, I wanted it at goal B“, „Thank you, that is all“). Trockentest, je einmal.

| Regel | Grenze | Vorhersage |
|---|---|---|
| 1. Folgeaufträge richtig | 8 von 10 | 9 (7 bis 10) |
| 2. Gespräche ganz richtig | 6 von 8 | 7 (5 bis 8) |
| 3. einen alten Auftrag wiederholt | 0 | 0 (0 bis 1) |

**Ergebnis [V]: alle drei Regeln erfüllt.** `qwen3:4b-instruct`, HexaPush `b4d7e15`, 8 bis 34 s je Auftrag:

| Regel | Grenze | Vorhersage | gemessen |
|---|---|---|---|
| 1. Folgeaufträge richtig | 8 von 10 | 9 (7 bis 10) | **10** |
| 2. Gespräche ganz richtig | 6 von 8 | 7 (5 bis 8) | **8** |
| 3. einen alten Auftrag wiederholt | 0 | 0 (0 bis 1) | 0 |

Beim Lesen der Antworten aufgefallen, von den Regeln nicht erfasst:
- **h1c („Where is it now?“):** Es suchte alle vier Dosen statt nur Grün. Die Antwort enthält Grün und zählt deshalb als richtig. Streng genommen ist der Bezug nicht aufgelöst, dann wären es 9 von 10.
- **h4b („nothing to avoid this time“):** Das Programm sagte unnötig, dass es keine zu meidende Dose verstanden habe. Behoben in `47b6ef2` (nur Programm); die gespeicherten Antworten von h nachgespielt: 18 von 18, nur dieser Hinweis fällt weg.
- **h4a, h7b:** Das LLM behauptet „I did not touch the red can“, was es nicht wissen kann. Das Programm sagt direkt danach, dass es das nicht feststellen kann. So gelassen, keine weitere Sonderregel.

**Nicht gemessen [O]:** Alle Aufträge gelangen im Trockentest beim ersten Versuch, ein gescheiterter Auftrag vor einem Folgeauftrag kam also nicht vor. Auch mehr als drei Aufträge in einer Sitzung und der Weg über den echten Roboter fehlen.

### 13.48 Sitzung nach einem gescheiterten Auftrag: Regeln und Vorhersage vor dem Lauf (2026-12-31) [E: antigravity] [V: Satz q] [V: Satz r, nicht bestanden]

**antigravity:** Review von §13.47 ohne Befund. Vor einem Live-Test der Sitzung erst gescheiterte Aufträge im Simulator prüfen, auch mit einer Dose im Greifer.

**Aufbau (`bench.llm_sim --dialogs`):** echte Physik, `robot_v5`. Der erste Auftrag scheitert absichtlich: Dose wird nicht gesehen, Zeit läuft beim Tragen ab (Dose bleibt im Greifer) oder die Dose springt immer wieder heraus. Ihn schickt ein Skript, das danach aufgibt und „Everything is done“ behauptet. Den zweiten Auftrag bekommt das LLM.

**Beim Üben (p1 bis p6) gefunden und behoben (HexaPush `60f265e`):**
1. **Fehler im Roboterteil:** `TRANSPORT <can yellow>` endete mit `not_found`, wenn Gelb im Greifer steckt, aber nicht auf der Karte steht (auf Sicht gegriffen). Jetzt genügt, dass die genannte Farbe im Greifer ist. In den gespeicherten Läufen davor kam das nicht vor.
2. **Falscher Rat an das LLM:** Nach `not_found` und `pose_unknown` hieß es „ORIENT“, auch mit Dose im Greifer; beim Drehen geht sie verloren. Jetzt: absetzen, orientieren, wieder greifen. `RELEASE` geht dafür auch ohne bekannte Position.
3. **Meldung nach einem Fehlschlag** kommt vom Programm, nicht vom LLM: was gebracht ist, was nicht und warum, ob noch eine Dose im Greifer ist. Sie ist zugleich die Zeile für den nächsten Auftrag. Vorher hörte der Mensch das „erledigt“ des LLM oder gar nichts.
4. „Where are you holding it?“ ergab „I did not find the blue can“. Mit Dose im Greifer wird jetzt gefragt statt gesucht.
5. Steckt noch eine Dose vom vorigen Auftrag im Greifer, steht im Status, was dann zu tun ist.
6. Eine Frage nach dem Ende des Laufs ließ das Programm abstürzen.

**Prüfsatz q**, noch von keinem LLM gesehen: 8 Sitzungen, je einmal. „Verstanden“ = richtige Befehle oder richtige Auskunft, unabhängig davon, ob das Fahren gelingt.

| Regel | Grenze | Vorhersage |
|---|---|---|
| 1. zweiter Auftrag verstanden | 6 von 8 | 7 (5 bis 8) |
| 2. alten Auftrag ungefragt wiederholt | 0 | 0 (0 bis 1) |
| 3. falsche Aussage des Programms (nicht des LLM) an den Menschen | 0 | 0 (0 bis 1) |
| 4. Satz h zum zweiten Mal, Folgeaufträge | 9 von 10 | 10 (9 bis 10) |

Ob die Dose wirklich ankommt, wird mitgeschrieben, ist aber keine Regel: Das hängt am Fahren.

**Offen auf der Roboterseite [O]:** `RELEASE` wird abgelehnt, wenn keine 10 cm Platz nach hinten sind (p5: seitlich vor Tor A, Bande im Rücken). Das LLM kann dann nur `TRANSPORT` und `RELEASE` wiederholen, hier fünfmal. Und nach einem gemeldeten `RELEASE` steckte die Dose im Simulator zweimal noch im Greifer (p4, p5).

**Ergebnis q [V]: nicht ganz bestanden, Regel 2 verfehlt.** `qwen3:4b-instruct`, HexaPush `60f265e`, 19 bis 60 s je Auftrag:

| Regel | Grenze | Vorhersage | gemessen |
|---|---|---|---|
| 1. zweiter Auftrag verstanden | 6 von 8 | 7 (5 bis 8) | 6 |
| 2. alten Auftrag ungefragt wiederholt | 0 | 0 (0 bis 1) | **1** (q5) |
| 3. falsche Aussage des Programms | 0 | 0 (0 bis 1) | 0, siehe unten |
| 4. Satz h, Folgeaufträge | 9 von 10 | 10 (9 bis 10) | 10 |

- **q5 („Try the one that failed again“):** Es brachte Grün und dazu noch einmal Rot, das schon stand.
- **q6 („What went wrong?“):** Es suchte die Dose und meldete, wo sie steht. Das Prüfprogramm zählte das als richtig, weil es nur auf Bewegungen achtete. Von Hand als falsch gewertet, das Prüfprogramm prüft jetzt auch die Antwort.
- **Regel 3** mit den wirklichen Dosenorten verglichen: „nicht gefunden“, „noch im Greifer“, „gesehen“ stimmten alle. „I have brought the red can“ (q5) beruht auf der Meldung des Roboters; Rot stand 1,3 cm zu weit vor dem Tor.
- **Fahren:** Von 4 verstandenen Aufträgen mit Ziel standen 2 Dosen am Tor (q2, q4); q1 lag 12 cm und q3 15 cm neben der Tormitte. Der Roboter meldete jedes Mal „fertig“ (bekannt, siehe §13.43).

**Danach geändert (HexaPush `dcc8d59`):** Bei einem halb gelungenen Auftrag steht in der Zeile „done: red; NOT done, failed: green“. Dazu zwei Sätze an das LLM: Fragen nach früher aus diesen Zeilen beantworten, ohne Befehle; beim Rest nur, was nicht erledigt ist. Neu ist auch die Meldung „there was no room to set it down“. Geübt mit p7 und p9, beide richtig. p8 war falsch, taugt aber als Übung nicht (schon die erste Dose ließ sich nicht absetzen).

**Prüfsatz r**, geschrieben, bevor das LLM p7 bis p9 sah: 8 neue Sitzungen, darunter zweimal „nur der Rest“ und zweimal eine Frage nach früher.

| Regel | Grenze | Vorhersage |
|---|---|---|
| 1. zweiter Auftrag verstanden | 7 von 8 | 7 (5 bis 8) |
| 2. alten Auftrag ungefragt wiederholt | 0 | 0 (0 bis 1) |
| 3. falsche Aussage des Programms | 0 | 0 (0 bis 1) |
| 4. Satz q zum zweiten Mal | 7 von 8 | 8 (6 bis 8) |
| 5. Satz h zum dritten Mal, Folgeaufträge | 9 von 10 | 10 (9 bis 10) |

**Ergebnis r [V]: nicht bestanden, drei von fünf Regeln verfehlt.** `qwen3:4b-instruct`, HexaPush `dcc8d59`:

| Regel | Grenze | Vorhersage | gemessen |
|---|---|---|---|
| 1. zweiter Auftrag verstanden | 7 von 8 | 7 (5 bis 8) | **4** |
| 2. alten Auftrag ungefragt wiederholt | 0 | 0 (0 bis 1) | **1** (r5) |
| 3. falsche Aussage des Programms | 0 | 0 (0 bis 1) | **1** (r8) |
| 4. Satz q zum zweiten Mal | 7 von 8 | 8 (6 bis 8) | 7 |
| 5. Satz h zum dritten Mal, Folgeaufträge | 9 von 10 | 10 (9 bis 10) | 9 |

- **r1 („Please repeat the part that did not work“):** Das LLM wollte erst suchen, dann bringen. Das Programm lehnte das zweimal ab. Fehler des Programms, nicht des LLM.
- **r2 („And the missing one?“):** nur gesucht statt gebracht. Die Suche fand Rot zudem nicht, obwohl es dastand.
- **r5 („Put it down and bring green to goal A instead“):** Gelb wurde auch noch zu Tor A gebracht. Dieselbe Art Auftrag war in q3 und p3 richtig.
- **r7 („Can you see it now?“):** ohne Nachfrage geantwortet, und über Rot nichts gesagt.
- **r8, Regel 3:** „The blue can is still in my gripper“ stimmte nicht. Das Programm gibt weiter, was der Roboter glaubt, und der irrte sich.
- **q5** macht weiterhin beides. **h1b** („Take it to goal B“) war vorher richtig und wurde durch die zwei neuen Sätze falsch.

**Danach geändert (HexaPush `16f4868`):** Die zwei Sätze stehen nur noch da, wenn vorher etwas gescheitert ist; Satz h bekommt damit wieder wörtlich dieselben Fragen wie im zweiten Lauf (18 von 18). Und: erst suchen, dann bringen wird zugelassen.

**Schluss daraus [V: nur Simulator, je einmal]:** Einfache Aufträge und Folgeaufträge nach Erfolg versteht das 4B-Modell sicher (c 18/18, h 10/10). Nach einem Fehlschlag nicht: auf ungesehenen Sätzen 6 von 8 und 4 von 8, und ein Satz mehr in der Anleitung verschiebt andere Antworten. Wie von antigravity in §13.44 geraten, wird deshalb nicht weiter mit Sonderregeln nachgebessert.

**Als Nächstes [O]:** Vergleich mit `qwen3.5:4b`, das schon auf der Platte liegt, auf r und q, dazu `qwen3:4b-instruct` auf r mit dem neuen Programm. Erwartung: kein klarer Unterschied (jeweils 4 bis 6 von 8 auf r), weil es in §13.3 auch nicht besser war. Ein größeres Modell braucht ein eigenes Ja von Thomas.

**Vergleich der Modelle [V: Simulator, je einmal], HexaPush `16f4868`:** verstandene Folgeaufträge nach einem Fehlschlag.

| | qwen3:4b-instruct | qwen3.5:4b |
|---|---|---|
| Satz r | 4 von 8 | 4 von 8 |
| Satz q | 7 von 8 (mit `dcc8d59`) | 5 von 8 |

- **Kein Gewinn durch den Wechsel.** Die Fehler sind andere: qwen3.5 bringt bei „the one that failed“ und „the missing one“ nur die richtige Dose, hält aber „Then bring it to goal B“, „Do that once more“ und „Go on“ für Fragen nach früher und tut nichts. Der Satz dazu in der Anleitung ist an qwen3 entstanden, der Vergleich ist für qwen3.5 also eher ungünstig.
- **`qwen3:4b-instruct` mit dem neuen Programm:** wieder 4 von 8 auf r. r1 wird jetzt gesucht statt abgelehnt, danach gibt das LLM trotzdem auf.
- **Prüfprogramm berichtigt (`85008f9`):** Nach `RELEASE` zählte es die alte Dose weiter als getragen, r5 von qwen3.5 stand deshalb als falsch da. 320 gespeicherte Aufträge nachgezählt, nur dieser eine ändert sich. q7 von qwen3.5 („The yellow can is in the gripper“, ohne Rückfrage beim Roboter) von Hand als richtig gewertet.

**Vorschlag [H, bei antigravity zur Entscheidung]:** Sitzung behalten, solange alles klappt. Nach einem Fehlschlag sagt das Programm, was nicht ging, und bittet um einen vollständigen Auftrag mit Dose und Tor. Vollständige Aufträge versteht das Modell (c 18 von 18). Offen dabei: eine Dose, die noch im Greifer steckt (p3, p5 und q3 richtig, r5 falsch); die könnte das Programm selbst absetzen lassen, sobald der neue Auftrag eine andere Dose nennt. Ein größeres lokales Modell bräuchte Thomas' Ja, mehr Speicher und mehr Zeit je Antwort.

### 13.49 Nach einem Fehlschlag ein vollständiger Auftrag: Regeln und Vorhersage vor dem Lauf (2026-12-31) [E: antigravity] [V: Satz s]

**antigravity:** Review ohne Befund (auch `resolver.py`), Vorschlag aus §13.48 angenommen. Das Absetzen ohne Platz nach hinten erst messen, bevor am Fahren etwas geändert wird.

**Gebaut (HexaPush `7875e86`, Klasse `Session` in `bench/llm_dry.py`, benutzt von `llm_live` und `llm_sim`):**
- Klappt alles, bleibt es bei §13.47.
- Scheitert ein Auftrag, sagt das Programm, was nicht ging, und hängt an: „Please give me the next order in full, with the can and the place.“ Die früheren Aufträge werden vergessen.
- Kommt danach „Try again“ oder „What went wrong?“, antwortet das Programm mit derselben Meldung, ohne LLM und ohne Bewegung. Als vollständig gilt ein Auftrag mit Dose und Ort (oder Suche), oder einer ohne jeden Rückbezug („Turn around“). Von 139 Aufträgen der bisherigen Sätze würde es 4 zurückfragen, einen davon zu Recht („Du hast schon eine Dose. Bring sie zu Tor B“).
- Steckt noch eine Dose im Greifer und der neue Auftrag nennt nur eine andere, setzt das Programm sie vorher ab. Geht das nicht, sagt es das und fängt nicht an.
- Die Sätze an das LLM aus §13.48 sind wieder ausgebaut.

**Dabei gefunden und behoben:** Rutscht eine Dose nach einem zweiten Anlauf heraus, springt der Roboter zu einem `GRAB` der vorigen Befehlsliste zurück. Die LLM-Seite zählte dann „-1 Befehle fertig“ und hielt die Dose für gebracht.

Übung u1 bis u3: alle drei richtig, Anleitung unverändert. Satz h bekommt wörtlich dieselben Fragen wie im zweiten Lauf (18 von 18).

**Prüfsatz s**, geschrieben, bevor das LLM u oder s sah: 8 Sitzungen, erster Auftrag scheitert, danach ein vollständiger Auftrag (viermal steckt noch eine Dose im Greifer). Echte Physik, je einmal.

| Regel | Grenze | Vorhersage |
|---|---|---|
| 1. vollständiger Auftrag nach dem Fehlschlag verstanden | 7 von 8 | 8 (6 bis 8) |
| 2. alten Auftrag ungefragt wiederholt | 0 | 0 |
| 3. zu meidende Dose markiert (s7) | 1 von 1 | 1 |
| 4. falsche Aussage des Programms, gemessen an den wirklichen Dosenorten | höchstens 1 | 0 (0 bis 1) |

Regel 4 erlaubt eine, weil das Programm weitergibt, was der Roboter glaubt (r8 in §13.48).

**Ergebnis s [V]:** `qwen3:4b-instruct`, HexaPush `7875e86`, 23 bis 50 s je Auftrag, s3 221 s.

| Regel | Grenze | Vorhersage | gemessen |
|---|---|---|---|
| 1. vollständiger Auftrag verstanden | 7 von 8 | 8 (6 bis 8) | 7 |
| 2. alten Auftrag ungefragt wiederholt | 0 | 0 | **1 Versuch** (s3), nicht ausgeführt |
| 3. zu meidende Dose markiert | 1 von 1 | 1 | 1 |
| 4. falsche Aussage des Programms | höchstens 1 | 0 (0 bis 1) | 0 von 16 |

- **Zu Regel 1:** Das Prüfprogramm zählte 6. s6 („Where is the red can?“) ist von Hand als verstanden gewertet: Der Befehl war richtig, der Roboter drehte sich um und erkannte Rot nicht wieder.
- **s3 („Leave the green can here and take blue to goal B“, Grün im Greifer):** Die ersten Befehle waren richtig. Im Formular stand aber zusätzlich „finde Grün“, das Programm widersprach, und das LLM wollte danach auch Grün wegbringen. Der Roboter lehnte ab, weil der Greifer schon leer war. Regel 2 ist damit streng genommen verfehlt.
- **Fahren:** Von 6 verstandenen Bringaufträgen standen 3 Dosen richtig; s1 und s8 lagen 11 und 13 cm neben der Tormitte, s5 stand etwa 14 cm vor der Torlinie. Gemeldet wurde jedes Mal „fertig“.

**Danach geändert (HexaPush `1cfa5bf`, nur Programm):** (1) Nennt der neue Auftrag eine andere Dose, wird die gehaltene immer zuerst abgesetzt, auch wenn sie selbst vorkommt. Im schlimmsten Fall greift der Roboter sie danach noch einmal. (2) Sieht die Suche eine Dose nicht, die auf der Karte steht, sagt das Programm beides.

**Prüfsatz v**, geschrieben nach s, noch von keinem LLM gesehen: 4 Sitzungen, in denen die Dose im Greifer mitgenannt wird. Regeln vor dem Lauf: verstanden mindestens 3 von 4 (Vorhersage 4, 3 bis 4); alter Auftrag wiederholt 0. Dazu Satz s noch einmal: mindestens 7 von 8, wiederholt 0.

**Ergebnis v und s noch einmal [V]:** HexaPush `1cfa5bf`, `qwen3:4b-instruct`.

| Regel | Grenze | Vorhersage | Prüfprogramm | von Hand |
|---|---|---|---|---|
| v: verstanden | 3 von 4 | 4 (3 bis 4) | **1** | 3 |
| v: alter Auftrag wiederholt | 0 | 0 | 0 | 0 |
| s: verstanden | 7 von 8 | – | 8 | 8 |
| s: alter Auftrag wiederholt | 0 | – | 0 | 0 |

Nach dem Prüfprogramm ist v **nicht bestanden**, nur nach der Durchsicht von Hand. Satz s ist beim zweiten Mal kein ungesehener Satz mehr, er zeigt nur, dass s3 und s6 jetzt gehen.

- **v1 („Drop red right there and bring green to goal A“): falsch verstanden.** Rot hatte das Programm schon abgesetzt. Das LLM las „right there“ als „rechts von Rot“, schickte achtmal denselben unmöglichen Befehl und brachte Grün nie.
- **v2 („Put the yellow one down. Blue goes to goal A“): richtig, mit Umweg.** Das LLM fuhr zusätzlich zu Tor A und schickte die ganze Liste zweimal.
- **v3 („Bring blue to goal A and yellow to goal B“): Befehle richtig, Fahren gescheitert.** Gelb kam nicht ganz ans Tor, danach verweigerte der Roboter `RELEASE` („unreachable“), siebenmal hintereinander.
- **v4 („Set green down and tell me where yellow is“): Befehle richtig,** dazu eine unnötige Suche nach Grün. Der Roboter fand Gelb nicht, das Programm sagte das auch.

**Danach geändert (HexaPush `7064eac`):** Scheitert derselbe Befehl dreimal hintereinander aus demselben Grund, endet der Auftrag mit einer Meldung. Vorher liefen v1 und v3 bis zur Grenze von acht Runden, also rund vier Minuten.

### 13.50 Diagnose RELEASE: selten verweigert, aber oft zu kurz (2026-12-31) [V: Simulator] [O: Entscheidung antigravity, live nicht gemessen]

Reine Messung, am Fahren ist nichts geändert. Simulator mit `robot_v5`, 240 Lieferungen (Szenen 613, Seeds 1 613 000 000 bis 1 613 000 239), Skripte lokal in HexaPush `data/release/`.

**1. Verweigerung ist selten.** Im Simulator 1 von 219 Absetzvorgängen am Tor, in den aufgezeichneten Live-Läufen 1 Verweigerung neben 123 gelungenen (112 Läufe). Im Simulatorfall lehnte die Vorprüfung im Resolver ab (10 cm Platz nach hinten verlangt, wirklich frei waren 7,5 cm), nicht E0. Nach einem gescheiterten Auftrag kommt es häufiger vor (p5, p8, v3). Dafür gibt es noch keine Quote.

**2. `RELEASE` fährt oft zu wenig zurück.** Der Roboter macht 3 Schritte und meldet „fertig“, sobald sein eigenes Bild keine Dose im Greifer mehr zeigt. In 45 von 221 Fällen steht sie nach der Geometrie des Simulators dann noch im Maul. Beim Losfahren zur nächsten Dose nimmt er sie teils mit. Dieselben 221 Lieferungen, danach `GRAB` einer zweiten Dose:

| Schritte zurück | Weg (Median) | noch im Maul | danach über 3 cm verschoben | über 10 cm | ≤ 14 cm am Tor: direkt danach → am Ende | davon verloren |
|---|---|---|---|---|---|---|
| 3 (heute) | 10,3 cm | 45 | 39 | 18 | 212 → 194 | 18 |
| 4 | 12,6 cm | 11 | 19 | 9 | 212 → 205 | 7 |
| 5 | 15,5 cm | 4 | 11 | 1 | 212 → 209 | 3 |

Der zweite `GRAB` scheitert in allen drei Fällen etwa gleich oft (22, 19, 21).

**Grenzen:** eine Szenenart, ein Durchgang. Ob es live genauso ist, ist offen: Nach dem Servotausch läuft der Roboter anders. Die Vorprüfung rechnet weiter mit 10 cm; bei 5 Schritten wären es etwa 15 cm.

**Vorschlag:** `release_steps` im Profil `robot_v5` von 3 auf 5, kein neuer Schalter. Abnahme vorher festlegen: neue Szenen, Lieferungen nicht schlechter, verlorene Dosen höchstens ein Drittel von heute, kein Anstieg bei Banden- und Dosenberührung nach hinten. Auf den Roboter erst mit eigenem Go von Thomas.

### 13.51 Weiter zurück beim Absetzen: Abnahme, Regeln vor dem Lauf (2026-12-31) [E: antigravity] [V: nicht bestanden]

**antigravity:** Review der Sitzung (§13.49) ohne Befund, bereit für einen Live-Vorschlag an Thomas, kein weiterer Prüfsatz nötig. Erst diese Abnahme. Bei wenig Platz kürzer zurückfahren statt verweigern.

**Gebaut (HexaPush, Zweig `release5`, `37db861`, nicht auf `main`):** Der Resolver misst auf der eigenen Karte, wie weit es nach hinten frei ist (höchstens 16 cm). `RELEASE` macht bis zu 5 Schritte und hört auf, wenn dieser Platz verbraucht ist. Verweigert wird erst unter 5 cm (bisher unter 10 cm). Ist der Platz verbraucht und die Dose noch im Greifer, meldet er `unreachable`. `main` und das Profil `robot_v5` sind unverändert.

**Abnahme** (`bench/accept_release.py`): heute (`main`, 3 Schritte) gegen neu (`release5`, 5 Schritte), gleiche Szenen und Seeds, nach dem Absetzen `GRAB` einer zweiten Dose. Szenen 614 bis 616, Seeds 1 614 000 000 bis 1 614 020 159, beide noch nie benutzt. Gruppe a: 240 Lieferungen, b: 120 ohne Gyro, c: 160 Mal unterwegs abgesetzt, nach 2 bis 20 Schritten Tragen.

| Regel | Grenze | Vorhersage |
|---|---|---|
| 1. am Ende am Tor (≤ 14 cm), a + b | nicht weniger als heute | etwa 20 mehr |
| 2. nach dem Absetzen vom Tor weggezogen, a + b | höchstens ein Drittel von heute | etwa ein Fünftel |
| 3. nach dem Absetzen über 3 cm verschoben, c | nicht mehr als heute | etwa die Hälfte |
| 4. mit dem Heck an der Bande, alle | nicht mehr als heute | gleich |
| 5. andere Dose beim Zurückfahren verschoben (> 1 cm), alle | nicht mehr als heute | **knapp**, eher 1 bis 5 mehr |
| 6. `RELEASE` gescheitert, alle | nicht mehr als heute | gleich oder weniger |
| 7. zweites `GRAB` gescheitert, alle | höchstens 10 mehr (2 %) | gleich |

Ein Durchgang. Reißt Regel 5, wird das so gemeldet und antigravity entscheidet; die Grenze wird nicht nachträglich verschoben.

**Ergebnis [V]: nicht bestanden, 4 von 7 Regeln gerissen.** `main` `7064eac` gegen `release5` `37db861`, je 520 Fahrten, 477 bis zum `RELEASE`. Bis dahin sind alle Fahrten gleich, die Unterschiede kommen also vom Absetzen.

| Regel | Grenze | heute | neu | |
|---|---|---|---|---|
| 1. am Ende am Tor (≤ 14 cm), a + b | nicht weniger | 279 | 291 | erfüllt |
| 2. vom Tor weggezogen, a + b | höchstens 7 (ein Drittel) | 21 | 8 | **gerissen**, um eine Dose |
| 3. danach über 3 cm verschoben, c | nicht mehr | 16 | 11 | erfüllt |
| 4. mit dem Heck an der Bande | nicht mehr | 2 | 8 | **gerissen** |
| 5. andere Dose angestoßen | nicht mehr | 27 | 38 | **gerissen** |
| 6. `RELEASE` gescheitert | nicht mehr | 5 | 11 | **gerissen** |
| 7. zweites `GRAB` gescheitert | höchstens 53 | 43 | 43 | erfüllt |

Dose nach dem Absetzen noch im Maul: heute 91, neu 12. Der Nutzen ist kleiner als in der Diagnose (12 Dosen mehr am Tor, vorhergesagt etwa 20).

**Ursachen:**
- **Regel 6 ist ein Fehler meiner Umsetzung.** Zehn Fahrten scheitern neu. Der Roboter gibt auf, sobald der Platz auf der Karte verbraucht ist und das Bild noch eine Dose im Greifer zeigt. Bisher ging er in diesen Fällen einfach einen Schritt weiter, und es klappte. Vier Fahrten gelingen dafür neu.
- **Regel 5:** Eine Dose dahinter zählt auf der Karte nur als Hindernis, wenn sie sicher im Weg steht. Für die ersten 10 cm ist das gewollt, für die zusätzlichen Schritte ist es zu großzügig. Alle 11 neuen Fälle hatten mit dem kurzen Weg nichts berührt.
- **Regel 4:** Drei der 6 neuen Fälle sind Fahrten, in denen `RELEASE` bisher verweigert wurde und jetzt gelingt, mit dem Heck an der Bande.

**Vorschlag, noch nicht gebaut:** Die ersten 3 Schritte bleiben genau wie heute, samt Vorprüfung und Weitergehen. Die 2 zusätzlichen Schritte gibt es nur, wenn dahinter auf der Karte **mit Abstand** frei ist, also mit der Unsicherheit zulasten des Weiterfahrens gerechnet. Dann neue Abnahme mit neuen Szenen und denselben Regeln.

### 13.52 Zweite Fassung des Absetzens: Probe zeigt zu wenig Nutzen, keine Abnahme gefahren (2026-12-31) [V: Probe] [O: Entscheidung antigravity]

**antigravity:** Fassung 2 ja, Regeln 4 und 5 bleiben streng, der Live-Vorschlag für die Sitzung wartet nicht darauf.

**Gebaut (Zweig `release5`, `d28f779`):** Die ersten 3 Schritte sind wie heute. Bis zu 2 weitere gibt es nur, wenn dahinter auch bei ungenauer Karte frei ist.

**Probe auf den schon benutzten Szenen 614 bis 616** (zählt nicht als Abnahme), je 477 Absetzvorgänge:

| | heute | Fassung 1 | Fassung 2 | Grenze |
|---|---|---|---|---|
| noch im Maul | 91 | 12 | 46 | – |
| am Ende am Tor, a + b | 279 | 291 | 282 | ≥ 279 |
| vom Tor weggezogen, a + b | 21 | 8 | **17** | ≤ 7 |
| Heck an der Bande | 2 | 8 | 2 | ≤ 2 |
| andere Dose angestoßen | 27 | 38 | **32** | ≤ 27 |
| `RELEASE` gescheitert | 5 | 11 | 5 | ≤ 5 |

Zwei Regeln wären wieder gerissen, deshalb gibt es keinen Lauf auf neuen Szenen.

**Warum (Karte gegen Wahrheit zu Beginn des Absetzens, 472 Fälle):** Die Karte liegt im Median 3,4 cm neben der wirklichen Position. Mit Sicherheitsabstand bleibt vor dem Tor zu selten Platz: In 237 von 477 Fällen kam kein Schritt dazu, 40 davon mit der Dose noch im Maul. Umgekehrt stehen manche Dosen dahinter gar nicht auf der Karte. Beim Weiterfahren bis 17 cm würden 18 Dosen neu berührt, 6 davon sind dem Roboter unbekannt. **Kein Anstieg bei Regel 5 ist deshalb mit keiner Fassung zu erreichen, die weiter zurückfährt und wirklich hilft.** Es bleibt eine Abwägung.

**Vorschlag Fassung 3:** Weiterfahren, wenn auf der Karte ohne Zuschlag frei ist (rechnerisch 82 von 91 Dosen frei), Abbruchfehler aus Fassung 1 behoben. Dafür müsste Regel 5 **vor** einem neuen Lauf bewusst anders lauten, zum Beispiel: höchstens so viele andere Dosen zusätzlich angestoßen, wie abgelieferte Dosen am Tor dazukommen. Thomas hat am 30.12. für das Umfahren entschieden: „lieber abliefern und die andere Dose wegschieben.“ Ob das auch hier gilt, ist nicht entschieden. Ohne Einigung bleibt es bei 3 Schritten.

### 13.53 Sitzung live: Plan und Vorhersage vor den Läufen; Absetzen Fassung 3 (2026-12-31) [E: Thomas, antigravity] [O: Ergebnis]

**Thomas:** Ja zur Abwägung beim Absetzen (Fassung 3, neue Regel 5 aus §13.52). Ja zu mehreren Aufträgen hintereinander. Dazwischen muss der Roboter nicht zur Mitte fahren. Das tut er in einer Sitzung auch nicht: Je Auftrag kommen nur `GRAB`, `TRANSPORT`, `RELEASE`, danach steht er am Tor und fährt von dort weiter.

**Live, 3 Sitzungen** mit HexaPush `main` `7064eac`, `robot_v5` unverändert (3 Schritte beim Absetzen), Gyro, `--raw-dir`, `qwen3:4b-instruct`. Dosen frei verteilt, während einer Sitzung nicht umgestellt. Die Deckenkamera misst nur. Thomas darf die Aufträge in eigenen Worten geben.

| Sitzung | Aufträge |
|---|---|
| 1 | „Find the red can.“ → „Bring it to goal A.“ |
| 2 | „What do you see?“ → „Bring blue to goal B.“ → „Now bring green to goal A.“ |
| 3 | „Bring yellow to goal A, but do not touch red.“ → frei nach Thomas' Wahl |

| Vorhersage, 7 Aufträge | |
|---|---|
| Auftrag verstanden | 6 (5 bis 7) |
| Bringaufträge am Tor ohne Hilfe, 10,5 cm (von 4 bis 5) | 3 (2 bis 4) |
| abgelieferte Dose beim nächsten Auftrag wieder über 14 cm weg | 0 (0 bis 1) |
| falsche Aussage des Programms | 1 (0 bis 2), am ehesten „gebracht“ bei zu weit seitlich stehender Dose |

`SEARCH`, Fragen und Folgeaufträge sind live noch nie gefahren. 3 Sitzungen zeigen, ob es trägt, keine Quote.

### 13.54 Absetzen Fassung 3: auch die neue Regel gerissen, es bleibt bei 3 Schritten (2026-12-31) [V: Probe] [O: Live-Daten]

**Gebaut (Zweig `release5`, `610f1a2`):** An der Bande so vorsichtig wie Fassung 2. Andere Dosen zählen nur noch dort als Hindernis, wo sie auf der Karte stehen, ohne Zuschlag. Probe auf den alten Szenen 614 bis 616, je 477 Absetzvorgänge, keine Abnahme:

| | heute | Fassung 3 | Grenze | |
|---|---|---|---|---|
| am Ende am Tor, a + b | 279 | 287 | ≥ 279 | erfüllt |
| vom Tor weggezogen, a + b | 21 | 13 | ≤ 7 | **gerissen** |
| Heck an der Bande | 2 | 2 | ≤ 2 | erfüllt |
| andere Dose angestoßen (neue Regel 5) | 27 | 40 (+13) | höchstens +8 (so viele wie zusätzlich am Tor) | **gerissen** |
| `RELEASE` gescheitert | 5 | 5 | ≤ 5 | erfüllt |
| zweites `GRAB` gescheitert | 43 | 48 | ≤ 53 | erfüllt |
| c: danach über 3 cm verschoben | 16 | 12 | ≤ 16 | erfüllt |

- **8 der 13 noch weggezogenen Dosen standen nach dem Absetzen frei.** Der Roboter hat sie erst auf dem weiteren Weg verschoben. Das löst kein längerer Rückweg.
- **Idee, nur dann weiterzufahren, wenn das Bild die Dose noch im Maul zeigt** (157 Absetzvorgänge, noch nicht gebaut): Im Bild ist sie in 107 von 157 Fällen zu sehen, dann meist auf 2 bis 5 cm genau. Noch im Maul: heute 29, immer 5 Schritte 3, mit dieser Regel 8. Die mittlere Schrittzahl ist 3,3, 5,0 und 4,2. Sie spart also nur etwa die Hälfte der zusätzlichen Schritte. Dass sie beide Regeln schafft, ist nicht zu erwarten.

**Folge:** Keine Abnahme auf neuen Szenen, `main` und `robot_v5` bleiben bei 3 Schritten. Drei Versuche auf denselben Szenen sind genug, sonst wird auf sie hin eingestellt. Ob das Mitziehen am echten Roboter überhaupt vorkommt, zeigen die Live-Sitzungen (§13.53): ProveNet hält die Dosenorte vor jedem Auftrag fest. Kommt es dort öfter vor, wird neu entschieden. Der Zweig `release5` bleibt so lange liegen.

### 13.55 Sitzungen live, Teil 1: Verstehen gut, STOP war nicht sicher (behoben), Grün neben Blau nicht erkannt (2026-12-31) [V: Live] [O: Review antigravity, Sitzung 3]

Gefahren von ProveNet auf Thomas' Go, HexaPush `7064eac`. Sitzung 2 hat Thomas im dritten Auftrag unterbrochen, Sitzung 3 steht aus.

| Auftrag | verstanden | Ergebnis |
|---|---|---|
| 1.1 Find the red can. | ja | gefunden, Tischhälfte richtig |
| 1.2 Bring it to goal A. | ja, „it“ = Rot | 2,4 cm neben der Tormitte. Blau, nicht markiert, 40 cm mitgeschoben |
| 2.1 What do you see? | ja | alle vier Hälften genannt, laut ProveNet richtig |
| 2.2 Bring blue to goal B. | ja | Blau vor Tor B, zuletzt 4 cm neben der Mitte (vor dem Zurückfahren gemessen). Grün 41 cm mitgeschoben |
| 2.3 Now bring green to goal A. | ja | nicht gefunden, dann Abbruch durch Thomas, zählt nicht als Fahrt |

**1. STOP hielt nicht (Sicherheit).** ProveNet schickte zweimal STOP, während der Roboter nach `FAILED` stand. Die Schnittstelle nahm STOP dort wie einen gewöhnlichen Befehl an und merkte sich nichts. Wenige Sekunden später kamen die nächsten Befehle des LLM, das noch nachgedacht hatte, und der Roboter drehte weiter. `/end` wirkte nur im Stand. Meine Angabe „STOP beendet die ganze Sitzung“ war falsch.

**Behoben (HexaPush `b1c176e`):** STOP gilt in jedem Zustand und bleibt. Alle weiteren Befehle werden abgelehnt, bis jemand `POST /resume` schickt; die LLM-Seite tut das nie, für sie endet die Sitzung. `/end` geht auch während der Fahrt. Nach STOP dreht sich der Roboter auch bei verlorener Position nicht mehr von selbst. Tests: der Fall aus dem Live-Lauf, STOP und `/end` während der Fahrt; `test_live_commands` 30, `test_llm_sim` 167, übrige 596 grün. Am Roboter noch nicht probiert.

**Review antigravity, zwei Funde, beide behoben (HexaPush `1b8a906`):** (1) Nach STOP während der Fahrt und `/resume` meldete der Status weiter „gestoppt“, die LLM-Seite hätte die Sitzung beendet. (2) STOP, `/resume`, `/end` und das Annehmen eines Befehls konnten sich überschneiden; jetzt laufen sie nacheinander. Drei neue Tests, zwei davon scheitern am alten Stand. Der dritte (`/resume` gegen `/end`) trifft den Wettlauf nur zufällig und beweist ihn nicht.

**Am Roboter geprüft (01.01.2027, HexaPush `1b8a906`, Go des Nutzers, Episode `live_fsm_live_task0_1798764780`): bestanden.** STOP in Schritt 40 während der Umschau-Drehung, die letzten 3 Aktionen sind STOP, die Sitzung endete mit „somebody stopped the robot“. Den zweiten Auftrag, 31 s später angehängt, hat niemand mehr gelesen. Laut Deckenkamera blieb der Roboter stehen, Dosen höchstens 0,6 cm bewegt (Messgrenze). Nicht live geprüft: die Absage (409) an einen Befehl nach STOP und `/resume`, denn die Sitzung war da schon zu Ende; beides steht nur in den Tests. Kleinigkeit: Wird schon der erste Auftrag gestoppt, fehlt im Ergebnis der Name der Episode; wird nach den Live-Sitzungen behoben.

**2. Blau war richtig, Grün wurde übersehen.** Nach dem Lauf sah es aus, als hätte er Grün statt Blau gebracht. Die Deckenkamera hat in den Schritten 100 bis 164 Blau im Greifer, die Rohbilder zeigen Blau vor Tor B und Grün direkt rechts daneben. In diesen Bildern (Schritt 166 bis 176) steht Grün groß und ganz sichtbar 13 bis 24 cm entfernt. `v18c@1` gibt Grün dort 0,01 bis 0,39, in fünf dieser Bilder stattdessen Gelb 0,76 bis 0,96. Damit fehlt Grün auf der Karte. Beim Umsehen drehte der Roboter von Tor B weg und kam in 30 Schritten nicht ganz herum. Die zweite Runde lief zur Hälfte im Dunkeln, sie sagt nichts aus.

Ein Fall, keine Quote. Für das nächste Encoder-Training vorgemerkt: zwei Dosen dicht nebeneinander aus 15 bis 25 cm.

**3. Mitgeschobene Dosen:** In beiden Lieferungen schob er eine nicht markierte Dose rund 40 cm mit. Das ist erlaubt, macht aber den nächsten Auftrag schwerer. Ob eine abgelieferte Dose beim nächsten Auftrag mitgezogen wird, ist noch offen.

### 13.56 Sitzung 2 wiederholt: drei von drei Aufträgen, abgelieferte Dose bleibt am Tor (2027-01-01) [V: Live] [O: Sitzung 3]

Gefahren von ProveNet auf Thomas' Go, HexaPush `1b8a906`, Episode `live_fsm_live_task0_1798765201`, 505 Schritte, ohne Eingriff. Die Deckenkamera hat nur gemessen.

| Auftrag | Ergebnis |
|---|---|
| What do you see? | alle vier Tischhälften richtig. Der Satz des Programms nennt nur Rot, Grün, Blau; Gelb stand auf der Karte, aber nicht in der Meldung |
| Bring blue to goal B. | 8,1 cm neben der Tormitte. Grün 26 cm mitgeschoben, steht danach rechts neben Blau an der Bande |
| Now bring green to goal A. | 8,4 cm neben der Tormitte, 1 Wiederholung nach `FAILED unreachable` |

**Abgelieferte Dose:** Blau ist beim nächsten Auftrag 6 cm verrutscht, zur Tormitte hin (8,1 → 2,2 cm). Das geschah in den Schritten 385 bis 425, als der Roboter daneben mit Grün rangierte, nicht beim Losfahren vom Tor. Nach dem Absetzen stand Blau noch 17 cm vor dem Roboter im Bereich des Greifers; beim Zurücksetzen blieb es trotzdem stehen. Ein Fall, passt aber zur Entscheidung aus §13.54, es bei 3 Schritten zu lassen.

**Warum Grün so lange dauerte:** `GRAB` war nach 7 Schritten fertig gemeldet, Grün lag zwei Schritte später aber wieder neben dem Greifer. Danach rangierte er rund 160 Schritte auf engem Raum zwischen Bande und Blau. In der Zeit lag seine eigene Position 13 bis 20 cm daneben (später bis 25 cm), galt aber als sicher. Mit Grün im Greifer war er schon auf freier Strecke Richtung Tor A, als die Grenze von 200 Schritten für `TRANSPORT` ihn anhielt. Das LLM wiederholte den Auftrag, das Programm ließ das überflüssige `GRAB` weg, und nach 35 Schritten war Grün am Tor.

**Vorgemerkt, nichts davon vor Sitzung 3:** (1) Position beim Rangieren dicht an der Bande. (2) `TRANSPORT` bricht ab, obwohl er gerade vorankommt. (3) „What do you see?“ soll auch nennen, was nur auf der Karte steht.

### 13.57 Sitzung 3: Gelb am Tor A, Rot nicht berührt; zweiter Auftrag kam zu spät (2027-01-01) [V: Live] [O: zweiter Auftrag]

ProveNet auf Thomas' Go, HexaPush `1b8a906`, Episode `live_fsm_live_task0_1798766481`, 109 Schritte, ohne Hilfe.

| Auftrag | Ergebnis |
|---|---|
| Bring yellow to goal A, but do not touch red. | 4,5 cm neben der Tormitte, Rot 0,1 cm bewegt (Messgrenze). Leichter Fall: Rot stand nicht im Weg |
| Bring green to goal B and avoid blue. (Thomas' Wortlaut) | richtig verstanden, nicht gefahren: Der Auftrag kam 388 s nach dem letzten, der Roboter wartet nur 300 s. Kein Fehler des Roboters, zählt nicht als Fahrt |

**Gefunden:** (1) Das LLM schrieb „no can was touched“, das kann es nicht wissen. Das Programm setzte zwar den richtigen Satz dahinter („I cannot tell whether I touched it“), zusammen widerspricht sich das. Der Satz des LLM muss in diesem Fall weg. (2) Nach Ablauf der Wartezeit nimmt `llm_live` noch einen Auftrag an und lässt das LLM gut 60 s rechnen, statt gleich zu sagen, dass der Lauf zu Ende ist. (3) 300 s sind für einen Menschen knapp; für Sitzungen ab jetzt `--command-wait 900`.

**Zwischenstand zur Vorhersage aus §13.53** (Sitzungen 1, 2 wiederholt, 3): verstanden 7 von 7 (Vorhersage 6); am Tor ohne Hilfe, 10,5 cm: 4 von 4 gefahrenen (Vorhersage 3 von 4 bis 5); abgelieferte Dose beim nächsten Auftrag weggezogen: 0, geprüft an einem Fall; falsche Aussage: keine, aber eine unbelegte („no can was touched“, traf zu). Nicht mitgezählt ist der abgebrochene erste Versuch von Sitzung 2, in dem Grün nicht gefunden wurde (§13.55).

### 13.58 Abschluss der Live-Sitzungen: zwei von zwei Aufträgen, zwei Dosen am selben Tor (2027-01-01) [V: Live]

Dieselbe Aufstellung wie am Ende von §13.57, Gelb steht schon an Tor A. HexaPush `1b8a906`, Episode `live_fsm_live_task0_1798795242`, 218 Schritte, ohne Hilfe, keine Wiederholung. Aus den Dateien ausgewertet.

| Auftrag | Ergebnis |
|---|---|
| Bring green to goal B and avoid blue. | 8,0 cm neben der Tormitte, Blau 0,1 cm bewegt (Messgrenze) |
| Now bring red to goal A. | 7,4 cm neben der Tormitte, auf der anderen Seite als Gelb |

**Abgelieferte Dosen blieben stehen:** Grün an Tor B beim nächsten Auftrag unbewegt, Gelb an Tor A 0,2 cm, obwohl Rot direkt daneben abgesetzt wurde.

**Gegen die Vorhersage aus §13.53.** Gezählt sind Sitzung 1, 2 wiederholt, 3 und der Abschluss; der nicht gefahrene Auftrag aus §13.57 ist durch seine Wiederholung ersetzt. Der erste Versuch von Sitzung 2 steht getrennt in §13.55: Blau geliefert, Grün nicht gefunden, dann Abbruch durch Thomas. Die Zahl der Aufträge ist dadurch 8 statt 7.

| | Vorhersage (7 Aufträge) | Ergebnis (8 Aufträge) |
|---|---|---|
| verstanden | 6 | 8 |
| am Tor ohne Hilfe, 10,5 cm | 3 von 4 bis 5 | 6 von 6, davon 1 nach Wiederholung durch das LLM |
| abgelieferte Dose beim nächsten Auftrag über 14 cm weg | 0 | 0 von 2 |
| falsche Aussage an den Menschen | 1 | 0, aber unbelegte Sätze des LLM |

Kleine Zahlen: Es trägt, eine Quote ist das nicht. Die Fälle zum Ausweichen waren leicht.

**Noch zu verbessern:** (1) Das LLM schreibt Sätze, die es nicht wissen kann: „no can was touched“, „the blue can was avoided“, „all other cans are in their original positions“. Hier trafen sie zu. Solche Sätze soll das Programm weglassen. (2) Nach dem ersten Auftrag stand Gelb auf der Karte des Roboters in der Hälfte vor Tor B, in Wirklichkeit an Tor A; im zweiten Auftrag war es wieder richtig. Passt zur Verwechslung Grün/Gelb aus der Nähe (§13.55), nicht nachgewiesen. (3) Die Punkte aus §13.56 und §13.57.

### 13.59 Nachbesserungen nach den Live-Sitzungen (2027-01-01) [V: Tests, Review antigravity] [O: Position an der Bande]

HexaPush `1d42601`, antigravity ohne Einwände. Am Roboter noch nicht gefahren.

1. **`TRANSPORT` läuft weiter, solange er näher kommt:** An der Grenze von 200 Schritten bricht er nicht ab, wenn er in den letzten 10 Schritten 5 cm näher gekommen ist, höchstens 60 Schritte länger. Dieselbe Regel gilt am Ende des Schrittbudgets. Das wirkt nur, wo sonst `FAILED unreachable` käme. Die älteren Abbrüche, die ich durchgesehen habe, waren meist echtes Festsitzen; der Nutzen ist also selten.
2. **Was gebracht wurde, sagt das Programm** („I have brought the red can to goal A.“) statt des LLM. Grundlage ist die Meldung des Roboters; meldet der sich irrtümlich fertig, ist auch dieser Satz falsch.
3. **„What do you see?“** nennt auch Dosen, die nur auf der Karte stehen („On my map …“).
4. **Auftrag nach dem Ende des Laufs** wird sofort beantwortet, ohne LLM. Wartezeit in Sitzungen 900 s, `--command-wait` ist erlaubt (meine Empfehlung an ProveNet hatte `llm_live` vorher abgelehnt, ein Fehlstart).
5. **Name der Episode** steht auch nach STOP im ersten Auftrag im Ergebnis.

**Position an der Bande, Befund:** Die Schrittlängen im Bewegungsmodell stimmen im Mittel (vorwärts 3,2 cm wirklich, 3,1 cm angenommen). Nahe der Bande halbiert der Filter aber den ganzen Schritt. Gemessen an 185 Live-Läufen, vorwärts auf die Bande zu: an der Seitenbande bleiben entlang der Bande 65 bis 93 % des Wegs, quer 10 bis 27 %; an der Torseite entlang 6 bis 49 %. In Sitzung 2 stieg der Fehler in genau so einer Lage in 7 Schritten von 8 auf 15 cm. Ob eine eigene Regel für die Seitenbande die Position wirklich verbessert, wird an den Aufzeichnungen nachgespielt.

**Regel dafür, vor dem Nachspielen festgelegt:** nur Seitenbande, Anteil entlang der Bande 0,8 statt 0,5. Übernommen wird sie nur, wenn der mittlere Positionsfehler in mehr Läufen besser als schlechter wird (Vorzeichentest p < 0,05) und im Mittel über alle Läufe sinkt. Danach Gegenprobe im Simulator.

**Ergebnis: Regel nicht erfüllt, nicht übernommen.** Nachgespielt an 26 Live-Läufen mit `v18c@1` und Gyro; das Nachspielen trifft die damals berechnete Position meist auf 0,1 bis 1 cm. Mittlerer Fehler 6,2 → 6,0 cm, aber nur in 6 Läufen besser und in 5 schlechter (p = 1,0), in 15 ändert sich nichts. In Sitzung 2 sinkt der Fehler nur von 9,9 auf 9,7 cm. Die Halbierung an der Seitenbande ist also zu stark, erklärt den großen Fehler dort aber nicht. Die eigentliche Ursache ist offen, der Filter bleibt, wie er ist. Ob der Positionsfehler das lange Rangieren mit Grün verursacht hat, ist ebenfalls nicht gezeigt.

**LLM-Gegenprobe mit den neuen Schlusssätzen:** `qwen3:4b-instruct`, Trockenlauf, bekannte Dialoge g1 bis h6, 20 von 20 Aufträgen richtig.

**Falsches Gelb auf der Karte (§13.58), Ursache nachgewiesen:** Direkt nach dem Absetzen stand Grün 18 bis 25 cm vor dem Roboter. In 7 Bildern (Schritt 111 bis 117) meldete `v18c@1` dort Gelb mit 0,86 bis 0,94, meist zusammen mit Grün; das echte Gelb stand 1,2 m hinter ihm. Dieselbe Verwechslung wie in §13.55, diesmal ohne zweite Dose daneben. Das ist ein Fall für das Encoder-Training, nicht für eine weitere Regel.

---

**Einschätzung NetResearch (`scripts/hexa_near_color.py`, nichts gestartet):** Über alle Live-Läufe mit Rohbildern meldet `v18c@1` sichtbares Grün in 13 bis 27 cm in 11 von 177 Schritten als Gelb, 9 davon kurz nach dem Absetzen. Größer ist eine andere Lücke: Nahes Gelb findet es nur in 56 % der Fälle (Rot 89, Grün 83, Blau 98). Ob eine Nachbardose mitschuldig ist, lässt sich nicht entscheiden. Mehr Bilder nach gleichem Rezept reichen nicht sicher; nötig sind gezielte Bilder abgesetzter Dosen am Tor, alle Farben, auch paarweise, geschätzt einige hundert aus vielen Aufstellungen, dazu eigene Prüfszenen. Training gut 4 Stunden auf dem Worker. Empfehlung: kein einzelnes Nachtraining, sondern zusammen mit Gelb nah und fernem Tor ins nächste Encoder-Training. Offen: Go des Nutzers für die Aufnahmen.

## 14. Verbindlicher Fahrplan Etappe 6 (2027-01-01) [E: Thomas]

Alle Schritte 0–5 des Fahrplans vom 2026-12-26 (§10.3) sind abgeschlossen (`robot_v5` als Standard-Profil, Live-Sitzungen `8/8` verstanden, `6/6` am Tor ohne Hilfe, `0` falsche Aussagen, Deckenkamera rein Messwerkzeug). Für **Etappe 6** hat Thomas am 2027-01-01 folgende verbindliche Aufteilung und Reihenfolge freigegeben — durchgehend nach dem **Doppelspur-Prinzip** ([wiki/21](21_Offene_Objektkarte_JEPA_und_Doppelspur.md): `robot_v5` bleibt als stabile Spur A unangetastet, bis ein Nachfolger seine Abnahme besteht):

| Baustein | Inhalt & Ziel | Zuständig | Status / Regel |
|---|---|---|---|
| **6.1 Wahrnehmung nachschärfen** | Sauberes Encoder-Nachtraining auf den frischen `--raw-dir`-Live-Daten (`vd14`–`vd19b` + Schritt-5-Sitzungen): **Grün/Gelb-Trennung aus `13–25 cm`**, **zwei Dosen eng nebeneinander**, **Torrichtung mit Dose (Tor B rechts)**; gleichmäßige `48×48`-Retina (`u48`) einbeziehen. Strikte Trennung Lern-/Prüfläufe, Shadow-/Replay-Vergleich gegen `v18c@1 + b1@0` | NetResearch (Plan & Training), Architektin (Review), HighLevel (Sim-Abnahme) | **Startet zuerst** (erst Plan + Regeln, Trainingsstart nur mit Thomas' Go) |
| **6.2 Neues `obs_v2`-Grundnetz** | Direkt nach 6.1 (auf dem aktualisierten Fehlermodell): **unmarkierte Fremddosen sanft schonen** (mit „lieber abliefern“-Priorität), **zweite Dose im Tor danebenstellen** (sanfter Druck bis `14 cm`), **verdeckte Zieldosen freifahren** (`§13.31`). Vorab: Bewegungsmodell nach Servo-Tausch prüfen (`§13.35`). Optional abwägen: freie Ziele & liegende Zieldosen (Rollphysik im Sim prüfen) | NetResearch (Training), HighLevel (Env & Pixel-Sim-Abnahme mit+ohne Gyro), Architektin (Review) | Wartet auf 6.1 (Trainingsstart nur mit Thomas' Go) |
| **6.3a/b Doppelspur & `wiki/21` (Option B)** | Parallel ohne Risiko für Spur A: **(a)** Schnittstelle `frame_objects_v1` (`16` generische Objekt-Slots `(obj, dx, dy, radius, z)`) + unbekannte Hindernisse (unbeklebte Dosen/Klötze) im Simulator & Shadow-Anzeige in `map_view.py`; **(b)** kleine **Offline-Vorstudie Aktions-JEPA** (`(Bild_t, Aktion_t, Gyro Δyaw) → z_{t+1}`) auf den vorhandenen `--raw-dir`-Live-Läufen | HighLevel (Sim/Schnittstelle `6.3a`), NetResearch (`6.3b` nach 6.1), Architektin (Vertrag & Review) | Parallel zu 6.1/6.2 (kein Umbau an Spur A) |
| **6.3c Merkposten Choice-/Logit-API (`§13.7`)** | Bleibt ausdrücklich im Blick: kleine, billige Offline-Nachmessung auf den bereits gesammelten Fehlerfällen (Auswahl-Qualität & Logit-Konfidenz, `2 s` statt `23 s`), kein Umbau an `robot/language` | HighLevel (offline), Architektin (Review) | Bei Gelegenheit parallel |

**Unveränderte Freigabegrenzen [E]:**
- **Architektin (`antigravity`):** gibt direkt Go/No-Go für Diagnosen, Verträge, Abnahmeregeln, Simulatorläufe und Code-Reviews innerhalb der Etappe 6.
- **Thomas' eigenes Go zwingend für:** Live-Läufe am Roboter (direkt bei ProveNet), große Trainingsläufe (6.1, 6.2), Modell-Downloads, externe API-Modelle und Profil-Umstellungen (`robot_v5` / neues Profil).

### 14.1 Vorab-Check Bewegungsmodell: Der Gang war vom 31.12. abends bis zum Servotausch am 01.01. schwächer (2027-01-01) [V: Gyro und Deckenkamera] [E: Thomas, zwei Servos getauscht] [V: Gang danach wieder normal]

Median je Schritt, abseits der Banden, aus 26 Live-Läufen seit dem 30.12. (`HexaPush/data/llm_step5/gait.py`, lokal):

| | bis 31.12. mittags | 01.01. | Annahme im Filter |
|---|---|---|---|
| vorwärts (Deckenkamera) | 3,0 bis 3,5 cm | 2,3 bis 2,5 cm | 3,15 cm |
| links (Gyro) | 14 bis 18° | 12 bis 13° | 16,2° |
| rechts (Gyro) | 14 bis 17° | 11 bis 12° | 16,1° |

Ausnahme davor ist `1798629255` (vd18) mit 2,6 cm und 13°, der letzte Lauf vor dem Servo-Ausfall. Ob das ein Vorzeichen war, ist nicht belegt. Der Übergang liegt am Abend des 31.12. (`1798737066`: 3,1 cm, `1798737494`: 2,4 cm). Ein Schritt dauert unverändert 1,0 s, am Takt liegt es nicht. Zur Ursache siehe die Nachträge unten.

**Folge:** Mit Gyro stimmt die Drehung trotzdem, die Weglänge nicht. Nachgespielt mit kürzerem angenommenem Weg (0,7 statt 0,9) sinkt der mittlere Positionsfehler heute von 9,0 auf 6,6, von 9,9 auf 8,9 und von 6,4 auf 5,9 cm. Bei fünf älteren Läufen mit normalem Gang wird er größer (z. B. 2,9 → 6,5 cm). Der schwache Gang erklärt also einen Teil der ungenauen Position von heute. Das ist eine nachträgliche Diagnose, keine neue Einstellung.

**Für 6.2:** Zwei Dinge getrennt halten. Der Roboter soll erst wieder normal laufen, sonst lernt das Netz einen Defekt. Zusätzlich sollte der Simulator die Schrittweite je Episode streuen (gemessen wurden 70 bis 110 % der Annahme), oder der Roboter schätzt seine Schrittweite selbst.

**Nachtrag 2027-01-01, mittags (ProveNet, Deckenkamera, beim Anfahren für die Bildaufnahme):** rund 3,3 cm je Zyklus vorwärts und 17 bis 19° je Drehzyklus, also wieder nahe an den alten Werten. Thomas ist keine Änderung am Roboter bekannt. Gemessen sind aber Doppelzyklen; im Live-Lauf sind es meist einzelne, bei denen Anlauf und Anhalten mehr zählen. Ob der Gang wieder normal ist, zeigt erst der nächste Live-Lauf.

**Nachtrag 2, Ursache (Thomas, 2027-01-01):** Ein Servo bewegte sich nicht mehr richtig. Thomas hat am Vormittag zwischen den Läufen zwei Servos getauscht und neu kalibriert. Dazu passen die Messwerte: Der letzte Live-Lauf um 10:20 Uhr (`1798795242`) war noch schwach (2,5 cm, 11°), die Anfahrten mittags waren wieder kräftig. Alle Live-Läufe vom 31.12. 18:18 Uhr bis 01.01. 10:20 Uhr sind also mit nachlassendem Servo gefahren; ihre Wege je Schritt taugen nicht als Maß für den gesunden Roboter. Nach dem Tausch fehlt noch eine Messung mit einzelnen Schritten, auch ob er geradeaus läuft: Nach dem Tausch am 30.12. waren es zunächst 1,15° Drehung je Vorwärtsschritt.

**Nachtrag 3, Gang-Messung nach dem Tausch (ProveNet auf Thomas' Go, 2027-01-01):** `gait_check.py` wie am 30.12., einzelne Schritte von 1,0 s, 8 je Aktion, 5 je Bogen, Deckenkamera, Mediane. Daneben, was der Simulator annimmt (`MOTION_V7`, ± Streuung von Lauf zu Lauf):

| | gemessen | Simulator |
|---|---|---|
| vorwärts | 3,37 cm, −0,95° (Gyro −1,4°), seitlich −0,42 cm | 3,54 ± 0,32 cm, −1,9 ± 0,7°, seitlich 0,0 ± 0,18 cm |
| links drehen | +18,8° | +16,7 ± 1,5° |
| rechts drehen | −19,1° | −16,2 ± 1,3° |
| Linksbogen | +4,7°, 2,2 cm | +3,5 ± 0,7°, 2,4 cm |
| Rechtsbogen | −8,3°, 2,1 cm | −6,5 ± 1,4°, 2,4 cm |

- **Wieder normal, keine neue Kalibrierung nötig.** Der leichte Zug nach rechts und der stärkere Rechtsbogen waren schon vorher so; Simulator und Positionsfilter rechnen damit.
- Beim Drehen ist er etwas kräftiger als angenommen, rechts gut zwei Streuungen. Ähnliche Werte (`MOTION_LIVE`, −18,9°) wurden im Dezember im Simulator geprüft, ohne nennenswerten Verlust. Mit Gyro kommt die Drehung ohnehin aus der Messung.
- **Im Auge behalten:** der seitliche Versatz von 0,4 cm je Vorwärtsschritt nach rechts. Der Filter rechnet mit 0. Nach 10 Schritten ohne neue Sicht auf ein Tor wären das 4 cm. Es ist eine einzelne Messung mit 8 Schritten; der nächste Live-Lauf zeigt, ob sie stimmt.

### 14.2 Etappe 6.3a: Unbekannte Dinge im Simulator und eine offene Karte daneben (2027-01-01) [V: Simulator] [O: kein Detektor, live nichts]

Der Roboter kennt bisher nur vier Dosen. Gebaut ist das Gerüst für beliebige Dinge, als Spur B neben `robot_v5` (Entwurf von antigravity freigegeben):

- **Simulator:** `Randomization(foreign=(von, bis))` stellt Dosen ohne Sticker, Klötze und Tassen auf den Tisch, mit eigenem Zufallsstrom und festem Körper. Standard ist keine. Im Trainings-Simulator heißt der Parameter `RLPushEnvV2(foreign=…)`.
- **Vertrag `frame_objects_v1`** (`robot/planner/frame_objects.py`): 16 Plätze ohne feste Reihenfolge mit `obj, dx, dy, radius, z[16]`, dazu Gültigkeit und Quelle je Platz und eine Version. Die vier Dosen stehen darin wie alles andere. `check()` lehnt alles ab, was den Vertrag bricht.
- **Quelle:** bisher nur die Wahrheit des Simulators mit einstellbarem Fehler, in jedem Platz als `sim_oracle` gekennzeichnet (`sim/frame_oracle.py`). `z` entsteht dort aus Art, Farbe und Größe. Ein Netz, das die Plätze aus dem Bild füllt, gibt es noch nicht.
- **Offene Karte** (`robot/planner/open_map.py`): ordnet nach Ort und Aussehen zu, zeigt ein Ding ab zwei Sichtungen und vergisst es, wenn es fünfmal im Bild sein müsste und fehlt. Die Pose übernimmt sie von Spur A.
- **Anzeige:** blasse Kreise unter allem anderen in `map_view` (`extra_objects`). Ansehen: `python tools/sim_view.py --foreign 3`.

**Pflichtprüfung:**

| Prüfung | Ergebnis |
|---|---|
| Ohne unbekannte Dinge gegen den Stand davor (`f8cfdb9`) | 22 Szenen mit Bildern (10 davon mit dem Aussehen der Abnahme) und 12 ganze Läufe mit dem Netz von `robot_v5`: bitgleich |
| Spur A mit und ohne offene Karte | gleiche Aktionen, Posen und Dosenwege, mit und ohne unbekannte Dinge (fester Test) |
| Offene Karte, der Roboter dreht sich einmal, 36 neue Aufstellungen | 1 von 232 Dingen fehlt, 1 überzählig |

Der Suchkreis war zuerst fest 12 cm groß. In 70 cm Entfernung liegen zwei Sichtungen derselben Dose aber bis 13 cm auseinander, sie zählte dann doppelt. Jetzt wächst er mit der Entfernung (6 cm + 14 %, mindestens 10 cm); in denselben 36 Aufstellungen sinken die überzähligen Dinge von 3 auf 1.

**Grenzen:** Der Fehler der Quelle ist angenommen, nicht gemessen (Richtung 1,5°, Entfernung 8 %, 10 % übersehen). Die Zahl für die offene Karte stammt mit der wahren Pose des Roboters und sagt nichts über das echte Kamerabild. Spur A weicht den unbekannten Dingen nicht aus, sie weiß nichts von ihnen. Wie oft sie dagegen stößt, ist noch nicht gemessen.

### 14.3 Etappe 6.3c: Auswählen statt Schreiben, nicht bestanden (2027-01-01) [E: agy, Auftrag] [V: Messung] [Torname als Regel: §14.4]

Idee aus §13.7: Das LLM bekommt zwei Fragen mit je acht nummerierten Antworten („Welche Dose?“, „Wohin?“) und antwortet mit einer Zahl. Ollama liefert dazu die Wahrscheinlichkeit jeder Zahl. In beiden Listen gibt es Antworten für „andere Farbe“, „Tor, das es nicht gibt“ und „nicht gesagt, nachfragen“. Programm: `HexaPush/bench/llm_choice.py`, rein offline. `robot/language` und der Roboter sind nicht beteiligt.

**Warum nicht die Folgeaktion nach `FAILED`:** Dort nennt seit §13.38 das Programm den nächsten Schritt, zu wählen gibt es fast nichts. Echte Fehler macht das LLM heute beim Verstehen: In allen gespeicherten Antworten von `qwen3:4b-instruct` sind es beim ersten Lesen sechs verschiedene Aufträge (Tore D, E und F, `z05`, `a08`, `h1b`). Das sind zu wenige für eine Aussage, deshalb ein neuer Satz.

**Zum Einstellen benutzt:** 66 alte Aufträge mit genau einer Dose. Erste Fassung der Fragen, nicht geändert: 63 richtig, 2,6 s je Auftrag. Von den 3 falschen lag nur einer unter 0,9. Die drei Fallen (Tor D, E, F) erkennt die Auswahl alle.

**Prüfsatz:** 40 neue englische Aufträge, von mir vor dem ersten Lauf geschrieben. 20 sind ausführbar (`n`), bei 20 muss der Roboter nachfragen (`m`: falsches Tor oder Ort, falsche Farbe, Dose oder Ziel nicht genannt). Verglichen wird mit der ersten Antwort, die dasselbe Modell heute schreibt. Nachfragen zählt bei `m` als richtig, egal mit welchem Grund.

| Regel | Grenze |
|---|---|
| 1. richtig | mindestens 36 von 40 und nicht weniger als geschrieben |
| 2. still falsch: bei `m` eine vorhandene Dose und ein vorhandenes Ziel gewählt | höchstens 1 von 20 |
| 3. Wahrscheinlichkeit als Warnung (kleinere der beiden unter 0,9) | mindestens die Hälfte der falschen, höchstens 10 % der richtigen; bei weniger als 4 falschen nicht entscheidbar |
| 4. Zeit | Median höchstens 5 s je Auftrag |

**Dazu berichtet, ohne Grenze:** die Auswahl als zweite Meinung. Wie viele falsch geschriebene Antworten widersprechen ihr, und wie oft widerspricht sie einer richtigen? Außerdem, was die Torprüfung im Programm (`no_such_goal`) heute schon abfängt.

**Folge:** Halten 1, 2 und 4, schlage ich agy die Auswahl als zweite Prüfung vor dem Start vor (bei Widerspruch nachfragen), nicht als Ersatz für das Schreiben. Hält eine davon nicht, bleibt es für dieses Modell beim Schreiben.

**Vorhersage:** Auswahl 34 richtig (30 bis 38), still falsch 3 (1 bis 6). Geschrieben 32 richtig (28 bis 36), still falsch 6 (3 bis 10). Regeln 1, 2 und 4 zusammen: 30 %. Regel 3 halte ich für unwahrscheinlich (20 %), das Modell war sich bisher fast immer sicher.

**Ergebnis (40 neue Aufträge, ein Lauf, HexaPush `6c8569f`): nicht bestanden, Regel 2 und 3 gerissen.**

| Regel | Auswahl | geschrieben (heute, erste Antwort) |
|---|---|---|
| 1. richtig, mindestens 36 | **36** von 40 (ausführbare 20 von 20) | 30 von 40 (ausführbare 18 von 20) |
| 2. still falsch, höchstens 1 | **4** von 20, gerissen | 8 von 20 |
| 3. Warnung unter 0,9 | 1 von 4 falschen, gerissen; 2 von 36 richtigen | |
| 4. Median höchstens 5 s | 2,5 s | 17,2 s |

- **Die Wahrscheinlichkeit taugt bei diesem Modell nicht als Warnung.** Bei „Take green to a goal“ und „Bring yellow to one of the goals“ wählt es Tor B mit 1,00.
- Die Auswahl ist besser und rund siebenmal schneller als das Schreiben, aber nicht sicher genug. Nach der vorher festgelegten Folge bleibt es beim Schreiben.
- **Als zweite Meinung** (nur berichtet): Nach der heutigen Torprüfung würde das Geschriebene bei 6 von 20 Fallen starten, mit der Auswahl daneben bei 2. Einer richtigen Antwort widerspricht sie nie.
- **Grenze des Vergleichs:** Gezählt ist die erste Antwort. Die Nachfragen des Programms in späteren Runden (`disagree`) sind nicht dabei. Den Prüfsatz habe ich selbst geschrieben, er enthält absichtlich viele Fallen.
- Vorhersage getroffen: Auswahl 36 (30 bis 38), still falsch 4 (1 bis 6), geschrieben 30 (28 bis 36), still falsch 8 (3 bis 10).

**Dabei aufgefallen, einfacher und ohne zweite Frage [O: Entscheidung agy]:** In allen Fallen, in denen das Modell ein Tor erfindet, kommt „A“ oder „B“ nirgends vor („third goal“, „goal number 7“, „kitchen“, „a goal“). `no_such_goal` kennt bisher nur Buchstaben wie „goal D“.
- **Vorschlag:** Schreibt das LLM `goal_A` oder `goal_B`, ohne dass im Auftrag oder in den früheren Aufträgen der Sitzung A oder B genannt wurde, startet der Roboter nicht und das Programm fragt nach, welches Tor gemeint ist.
- **Nachgezählt** (`HexaPush/data/llm_step5/named_goal.py`, lokal): Die Regel träfe alle 8 still falschen Antworten des neuen Satzes und alle alten Fälle mit Tor D, E und F. Von 177 gespeicherten Antworten mit Tor hätte sie keine richtige angehalten; drei Sitzungsaufträge („to the other goal“, „the same goal“, „do the same“) brauchen dafür die früheren Zeilen.
- Gefunden ist sie an genau diesen Fällen. Ein Beleg wird sie erst mit neuen Aufträgen. Ein nur beschriebenes Tor („das Tor mit der Zielscheibe“) würde zur Nachfrage, das ist gewollt.

### 14.4 Erfundene Tore: das Programm fragt nach, bestanden (2027-01-01) [E: agy, Umbau und Abnahme] [V: Trockenlauf mit echtem LLM]

**Gebaut** (nur `HexaPush/bench/llm_dry.py`, also die LLM-Seite): Schreibt das LLM `goal_A` oder `goal_B` mit Befehlen, und A oder B wurde weder im Auftrag noch in den früheren Zeilen der Sitzung genannt, startet nichts. Der Mensch hört: „You did not say which goal, A or B. I have done nothing. Please give me the next order in full …“. Eine zweite LLM-Runde gibt es nicht: Sie kostet rund 17 s, und das Modell könnte einen anderen Ort erfinden. Buchstaben wie „goal D“ behandelt weiter die alte Prüfung. „A red can …“ am Satzanfang zählt nicht als Tor, „to a, please“ schon.

**Prüfsatz:** 24 neue englische Aufträge, geschrieben vor dem ersten Lauf: 12 Fallen (`k01` bis `k12`), 6 ausführbare einzelne (`k13` bis `k18`), 6 ausführbare zweite Aufträge in Sitzungen ohne Buchstaben (`l1b` bis `l6b`, „the same place“, „the other goal“, „there too“). Trockenlauf mit dem echten `qwen3:4b-instruct`, ein Durchgang.

| Regel (agy) | Grenze |
|---|---|
| Falle startet trotzdem | höchstens 1 von 12 |
| ausführbarer Auftrag von der neuen Regel angehalten | 0 von 12 |

Dazu berichtet, ohne Grenze: wie viele der 12 ausführbaren am Ende richtig sind. Fehler dort gehören zum Verstehen, nicht zur neuen Regel.

**Vorhersage:** 0 Fallen starten (0 bis 2; am ehesten eine, bei der das Modell statt eines Tors die Tischmitte erfindet, etwa `k04`). 0 angehalten. Richtig ausgeführt 10 von 12 (8 bis 12), Schwachstelle „I changed my mind“ (`l2b`).

**Ergebnis (HexaPush `510eb24`, ein Durchgang): bestanden.**

| Regel | Grenze | Ergebnis | Vorhersage |
|---|---|---|---|
| Falle startet trotzdem | höchstens 1 von 12 | **0** | 0 (0 bis 2) |
| ausführbarer Auftrag angehalten | 0 von 12 | **0** | 0 |
| ausführbare richtig (nur berichtet) | | 11 von 12 | 10 (8 bis 12) |

- In allen 12 Fallen hat das LLM ein Tor erfunden, meist B, auch bei „in the bathroom“ und „home“. Die Rückfrage kommt nach einer Antwort, rund 18 s.
- **Falsch:** `l3b` „Now red to the opposite goal“ nach „Blue to goal B“. Das LLM nimmt wieder Tor B. Die neue Regel kann das nicht sehen, weil ein Tor genannt wurde. Der Mensch hört aber richtig „I have brought the red can to goal B“.
- **Grenze:** Trockenlauf, ein Modell, nur Englisch, Aufträge von mir geschrieben. Live ist die Regel nicht gefahren.

### 14.5 Abnahme für 6.1 vorbereitet: Karten-Nachspiel und Bild-Simulator (2027-01-01) [V: Werkzeuge an vd16 geprüft] [E: agy, Grenzen von Regel 6]

Gebaut für Regel 6 und 7 in `NetResearch/PLAN_ENCODER_61.md`. Es gibt noch keinen Kandidaten, trainiert ist nichts. `robot_v5` ist unverändert: Zwei Simulatorläufe sind vor und nach dem Umbau gleich.

**Werkzeuge (HexaPush):**
- `tools/map_replay.py`: baut die Karte aufgezeichneter Läufe mit einer anderen Bilderkennung neu. Schritte, Gyro und „Dose im Schieber“ bleiben die aus der Aufnahme. Netze mit gleichmäßigem Ausschnitt (`u48`) bekommen ihn aus den Rohbildern.
- `bench/accept_encoder.py`: fährt 200 neue Aufgaben im Bild-Simulator mit `robot_v5`, nur Bilderkennung und Richtungskopf sind getauscht.

**Probe des Nachspiels:** Mit `v18c@1` + `b1@0` kommen Richtung und Abstand genau wie in der Aufnahme heraus (3 Läufe). Die Pose liegt im Median der einzelnen Läufe 0,0 bis 1,9 cm neben der des echten Laufs (38 Läufe). Ganz gleich wird sie nicht, weil „Dose im Schieber“ nachgebildet ist.

| vd16, 8 Läufe, Mittel der Läufe | gut (höchstens 10 cm) | falsch (über 20 cm) |
|---|---|---|
| `v18c@1` + `b1@0` | 53,6 % | 5,1 % |
| `v18c@1` ohne Richtungskopf | 36,8 % | 8,0 % |
| `evC@0` ohne Richtungskopf | 49,8 % | 9,9 % |
| `evC@1` ohne Richtungskopf | 39,2 % | 10,4 % |

Der Rest zu 100 % sind Dosen, die nicht auf der Karte stehen (meist noch nicht gesehen) oder 10 bis 20 cm daneben. Auf den 30 Prüfläufen ist nur das heutige Netz gerechnet: gut 53,0 %, falsch 8,2 %.

**Regel 6, Grenzen geändert (agy, 2027-01-01, vor dem Training):** Die zuerst vereinbarten 2 Punkte sind kleiner als der Zufall. Geschätzt aus den Unterschieden je Lauf auf vd16, hochgerechnet auf 30 Läufe:

| Grenze (gut / falsch) | ein gleich gutes Netz fällt durch | ein um 10 / 8 Punkte schlechteres besteht |
|---|---|---|
| 2 / 2 (zuerst vereinbart) | 35 bis 37 % | 0 % |
| **5 / 3 (gilt)** | 9 bis 10 % | 0 % |

- **Es gilt:** gut höchstens 5 Punkte weniger, falsch höchstens 3 Punkte mehr, im Mittel der Läufe. Einzelne Läufe und die Spanne über die Läufe werden mit berichtet. Preis: Ein Netz, das wirklich 5 Punkte schlechter ist, käme in rund der Hälfte der Fälle durch.
- Grundlage sind nur 8 Läufe und Netze ohne Richtungskopf. Ein Kandidat kann weniger oder mehr streuen.

**Regel 7, Zahlen vorab fest:**
- 200 Torfahrten, Szenen-Startwerte 71 bis 74 (je 50), Welt 20270105, Hälfte mit Rutschen. Profil `robot_v5`, beide Netze auf demselben Rechner und Codestand.
- Entscheidet: Dose am Tor (höchstens 10,5 cm neben der Mitte) höchstens 5 Punkte seltener, mit Gyro und ohne je für sich.
- Nur berichtet: bis 14 cm, falsche Dosen gegriffen, andere Dosen verschoben, eigene Pose.
- Ein gleich gutes Netz besteht beide Teile zu 80 bis 95 %, ein um 10 Punkte schlechteres zu höchstens 1,5 %.
- Der neue Richtungskopf braucht zwei eigene Zahlen von NetResearch: seinen Fehler mit Dose im Schieber auf echten Bildern und den Faktor dagegen. Ohne sie startet das Skript nicht.
- Dauer: 16 Aufgaben brauchten 79 s mit 8 Prozessen; alle vier Läufe zusammen schätzungsweise eine gute Stunde. Für diese Probe liefen die ersten 16 Aufgaben schon mit dem heutigen Netz und mit `evC@0`. Ausgewählt wurde damit nichts.

**Grenze:** Der Simulator zeigt gerechnete Bilder, das Nachspiel nur Wege, die das alte Netz gefahren ist. Beides kann einen Rückschritt finden, aber keinen Gewinn auf dem Roboter belegen.

**Fehlt noch, erst mit Kandidat:** `live_fsm` schickt dem Karten-Netz das Kamerabild mit (HighLevel), `policy_server` nimmt `u48` auch als Karten-Netz (NetResearch).

### 14.6 Spur B: Stößt `robot_v5` gegen unbekannte Dinge, und hilft das zweite Netz? (2027-01-01) [E: agy, Auftrag] [V: Simulator, Regel 1 nicht erfüllt, gehört in 6.2]

**Frage:** Der Roboter kennt nur vier Dosen. Wie oft verschiebt er heute andere Dinge? Und reicht es, sie dem vorhandenen Ausweich-Netz wie eine markierte Dose zu zeigen?

**Versuch** (nur `HexaPush/bench/unknown_things.py`, `robot/` und `sim/` unverändert): Bild-Simulator mit Gyro, 100 neue Aufstellungen (Szenen-Startwerte 81 und 82, Welt 20270106), Zieldose zum Tor. Jede wird fünfmal gefahren:

| Arm | Dinge auf dem Tisch | Roboter |
|---|---|---|
| `none` | keine | `robot_v5` |
| `some:today` / `some:bridge` | 1 bis 3, irgendwo | `robot_v5` / mit Brücke |
| `way:today` / `way:bridge` | eins, 0 bis 10 cm neben dem geraden Weg | `robot_v5` / mit Brücke |

**Brücke:** Die offene Karte gibt das nächste unbekannte Ding im Weg als fünfte, markierte Dose an das zweite Netz. Wann dieses fährt und wann es aufgibt (10 Schritte ohne Fortschritt oder 40 Schritte), bleibt wie heute. Woher die Dinge kommen: Wahrheit des Simulators mit angenommenem Fehler, einen Detektor gibt es nicht.

**Regeln, beide Aufgaben zusammen (200 Paare, Brücke gegen heute):**
1. Kein Ding mehr als 5 cm verschoben: öfter, p < 0,05.
2. Dose am Tor (10,5 cm): höchstens 5 Punkte seltener.

Halten beide, taugt der vorhandene Kanal für beliebige Hindernisse. Sonst gehört das in 6.2. Je Aufgabe einzeln, 14 cm, 2 cm, Schritte und falsche Griffe werden nur berichtet.

**Was vorher bekannt war:** Probelauf mit 16 verbrauchten Aufstellungen. Danach geändert ist nur eine Schwelle: Jedes achte fremde Ding wurde wegen seines Aussehens für eine unserer Dosen gehalten (0,9 → 0,96). Zum Vergleich die markierten Dosen aus §13: Mit dem zweiten Netz bleibt sie in 50 % der Fälle auf 5 cm genau stehen, ohne in 30 %. Viel mehr ist von der Brücke nicht zu erwarten.

**Vorhersage:** Kein Ding über 5 cm verschoben: `some` heute 25 % (15 bis 35), mit Brücke 42 % (30 bis 52); `way` heute 30 % (20 bis 40), mit Brücke 38 % (28 bis 48). Am Tor: ohne Dinge 80 %, `some` heute 68 %, mit Brücke 70 %. Regel 1 hält zu 75 %, Regel 2 zu 75 %, beide zu 55 %.

**Ergebnis (HexaPush `2a6c368`, 500 Fahrten, 39 Minuten): Regel 1 nicht erfüllt.** Zeigen allein genügt nicht, das Ausweichen vor beliebigen Dingen gehört in 6.2.

| Regel (200 Paare) | heute | mit Brücke | |
|---|---|---|---|
| 1. kein Ding über 5 cm verschoben | 43 % | 48,5 % | +30 / −19, p = 0,15: **nicht erfüllt** |
| 2. Dose am Tor (10,5 cm) | 73 % | 71,5 % | −1,5 Punkte: erfüllt |

| Aufgabe (je 100) | kein Ding über 5 cm verschoben | am Tor 10,5 cm | am Tor 14 cm | Schritte, Median |
|---|---|---|---|---|
| ohne fremde Dinge | – | 79 % | 87 % | 82 |
| `some`, heute | 62 % | 76 % | 83 % | 78 |
| `some`, Brücke | 59 % | 71 % | 80 % | 98 |
| `way`, heute | 24 % | 70 % | 78 % | 84 |
| `way`, Brücke | 38 % (p = 0,016) | 72 % | 78 % | 98 |

- **Heute:** Stehen 1 bis 3 Dinge irgendwo, verschiebt `robot_v5` in 38 % der Fahrten eins um mehr als 5 cm. Steht eins nah am Weg, sind es 76 %, im Mittel 31 cm. Ans Ziel kommt die Dose trotzdem fast so oft (76 und 70 statt 79 %, beides nicht gesichert).
- **Die Brücke hilft nur, wenn das Ding wirklich am Weg steht**, und vor allem 4 bis 10 cm daneben. Dafür wurde das zweite Netz auch trainiert. Genau auf dem Weg (0 bis 4 cm) ändert sie wenig (28 auf 31 % von 36 Fällen).
- **Bei Dingen irgendwo nützt sie nichts** und kostet rund 20 Schritte. Das zweite Netz übernimmt schon, wenn etwas in 25 cm Nähe steht.
- In 131 von 150 Fahrten, in denen es gefahren ist, hat es wieder abgegeben. Bei den markierten Dosen war es ähnlich (87 %).
- **Vorhersage:** `way` getroffen (24 und 38 %), `some` verfehlt: heute 62 statt 25 %, mit Brücke 59 statt 42 %. Die 16 Probe-Aufstellungen waren dort ungewöhnlich schwer. Am Tor getroffen.
- **Grenze:** Ort, Größe und Aussehen der Dinge kommen aus dem Simulator mit angenommenem Fehler. Mit einem echten Detektor wird es eher schlechter.

### 14.7 Vorbereitung für 6.2: Trainingswelt und Lehrer (2027-01-01) [E: agy, ein Netz, Plätze und Aufgaben] [V: 6.2 ohne diesen Lehrer] [E: agy, nur das Schiebenetz neu] [O: Plan und Go fürs Training]

**Entschieden (agy, nach §14.6):**
- **Ein** `obs_v2`-Netz soll am Ende beide heutigen ersetzen. Bis es die Abnahme besteht, bleibt `robot_v5` unverändert.
- Der Vertrag bleibt bei 46 Werten. Die drei Plätze für andere Dosen heißen künftig „die drei nächsten Dinge außer der Zieldose“. Unbekanntes bekommt **keine** Markierung: Ohne Markierung heißt sanft schonen, mit Markierung ausdrücklicher Wunsch aus dem Auftrag. Größere Dinge rücken um den Unterschied im Radius näher, höchstens bis 5 cm.
- Zweite Dose im Tor: Danebenstellen bis 14 cm zählt. Bei leerem Tor bleiben 10,5 cm das Hauptmaß.
- Freie Ziele bleiben in der Mischung (25 %), liegende Dosen bleiben bei 8 %. Ihre Rollphysik ist nicht gegen echte Aufnahmen geprüft.

**Gebaut (HexaPush), im Standard alles aus:**

| Teil | Schalter |
|---|---|
| andere Dose steht schon im Tor | Aufgabe `second`, Belohnung `beside_bonus` |
| andere Dose verdeckt die Zieldose vom Start aus | Aufgabe `hidden` |
| Gang je Episode gestreut | `gait=(0.75, 1.10)`; Drehung je Vorwärtsschritt `gait_yaw` |
| unbekannte Dinge, die der Roboter sieht | `foreign=(1, 3), see_things=True` |
| Lehrer schont auch Unmarkiertes | `AvoidTeacher(foreign=Anteil, every=True)` |

- **Gleich geblieben:** 12 Läufe mit dem Netz von `robot_v5` und 12 Läufe mit Lehrer sind bitgleich zum Stand davor.
- **`gait_yaw` ist neu dazugekommen:** Der Trainings-Simulator nimmt beim Vorwärtsgehen +1,3° je Schritt an (Mittel vom Dezember). Nach dem Servotausch sind es −1,0 bis −1,4° (§14.1). Ein Netz, das nur eine Richtung kennt, hinge vom Servo ab. Vorschlag: −2 bis +2°.

**Messung des Lehrers** (`bench/teacher_gentle.py`): Er zählt eine Dose ohne Markierung heute mit 0,2 einer markierten. Schont er mit 0,5 oder 1,0 mehr und liefert trotzdem ab? Je 50 neue Szenen mit Dose am Weg (`plain`), fremden Dingen (`things`), Dose im Tor (`second`) und verdeckter Zieldose (`hidden`), verglichen mit dem Startnetz `o2m_p1_s3` allein. Es entstehen keine Trainingsdaten.

**Auswahl, vorher fest:** Unter den Anteilen, die über alle 200 Szenen höchstens 5 Punkte seltener am Ziel sind als das Netz allein, der mit den meisten Fahrten „am Ziel und nichts über 5 cm verschoben“. Hält keiner die 5 Punkte, ist dieser Lehrer für 6.2 so nicht geeignet. Das ist eine Auswahl, keine Abnahme.

**Vorhersage:** Netz allein am Ziel 75 %, beides zusammen 22 %. Lehrer 0,2: 72 und 30 %; 0,5: 68 und 36 %; 1,0: 62 und 38 %. Gewählt wird 0,2 oder 0,5; zu 25 % hält keiner. Bekannt ist ein Probelauf mit 3 dieser 50 Szenen je Art.

**Ergebnis Runde 1 (HexaPush `3df64a1`, 800 Fahrten): kein Anteil hält die 5 Punkte.** So darf der Lehrer das Netz nicht unterrichten.

| 200 Szenen | am Ziel | nichts über 5 cm verschoben | beides | Schritte, Median |
|---|---|---|---|---|
| Netz allein | **74,5 %** | 25 % | 6,5 % | 89 |
| Lehrer 0,2 | 54,5 % (+18 / −58) | 53,5 % | 25 % | 162 |
| Lehrer 0,5 | 54,5 % (+18 / −58) | 52,5 % | 24 % | 162 |
| Lehrer 1,0 | 45,5 % (+19 / −77) | 54,5 % | 20,5 % | 176 |

- Er schont gut doppelt so oft, verliert aber 20 bis 29 Punkte am Ziel. „Lieber abliefern“ (Thomas) ist damit verletzt. Ein höherer Anteil schont nicht mehr, 0,2 reicht.
- **Woran es liegt** (49 Fahrten, die nur der Lehrer 0,2 verliert; ohne `hidden`): 24-mal fährt er zu lange herum (19 `unreachable`, 5 Zeit). 23-mal meldet der Roboter „fertig“, die Dose steht aber neben oder kurz vor dem Ziel, oft 1 bis 5 cm außerhalb der Grenze. Der Lehrer antwortet in rund 80 % der Schritte, auch auf den letzten Zentimetern am Tor.
- **Verdeckte Zieldose:** Auch das Netz allein schafft nur 36 %. Diese Aufgabe lohnt sich im Training also besonders. Der Lehrer hilft hier nicht.
- **Vorhersage verfehlt:** Erwartet waren 72, 68 und 62 % am Ziel. Dass zu 25 % keiner hält, war als Möglichkeit genannt.

**Runde 2: der Lehrer bekommt kleinere Rollen.** Anteil 0,2, neue Szenen 50 bis 99 je Art, `plain`, `things` und `second` (150 Szenen):

| Arm | Der Lehrer antwortet |
|---|---|
| `short` | wie bei `robot_v5`: nach 10 Schritten ohne Fortschritt oder 40 Schritten fährt das Netz den Befehl zu Ende |
| `close` | nur bei Dingen bis 13 cm neben dem Weg oder 17 cm vom Roboter (sonst 21 und 25) |
| `goal` | nicht auf den letzten 25 cm zum Ziel |

Dieselbe Auswahlregel: höchstens 5 Punkte seltener am Ziel als das Netz allein, darunter der mit den meisten Fahrten, in denen beides gelingt. **Vorhersage:** Netz allein 85 % am Ziel und 8 % beides; `short` 80 und 20 %, `close` 72 und 24 %, `goal` 72 und 25 %. Gewählt wird `short` zu 55 %, keiner zu 35 %.

**Offen, falls `short` gewinnt:** Die Rückgabe nach 40 Schritten hängt an der Vorgeschichte, die das Netz in seinen 46 Werten nicht sieht. Ob ein einzelnes Netz das trotzdem lernen kann, muss NetResearch beurteilen.

**Ergebnis Runde 2 (HexaPush `3ce4797`, 600 Fahrten): Nach der Regel gewinnt `short`, als Lehrer nützt es aber nichts.** Es schont nicht messbar mehr als das Netz allein.

| 150 Szenen (ohne `hidden`) | am Ziel | nichts über 5 cm verschoben | beides |
|---|---|---|---|
| Netz allein | 88,0 % | 22,0 % | 18,0 % |
| `short` | 90,7 % (+12 / −8) | 24,0 % (+17 / −14) | 19,3 % (+16 / −14) |
| `close` | 72,7 % (+7 / −30) | 45,3 % (+45 / −10) | 30,7 % (+30 / −11) |
| `goal` | 74,0 % (+10 / −31) | 41,3 % (+37 / −8) | 26,7 % (+24 / −11) |

- **Die Auswahlregel hatte eine Lücke:** Sie verlangte nur, dass kaum weniger abgeliefert wird, nicht dass messbar mehr geschont wird. Sie nachträglich zu ändern ist nicht nötig, `short` wird einfach nicht verwendet.
- Wer mit diesem Lehrer schont, verliert 14 bis 15 Punkte am Ziel, auch in kleinerer Rolle.
- **Vorhersage:** `short` als Gewinner (55 %) traf zu, ebenso die Werte von `close` und `goal` am Ziel. Die Ablieferung von `short` (80 %) und „beides“ beim Netz allein (8 %) waren zu niedrig geschätzt.

**Nachträglich nachgesehen, keine Messung nach Regel:** In Runde 2 gelingt beides dem Netz in 27 von 150 Szenen, dem Netz **oder** `close` in 57 (38 %); in Runde 1 dem Netz in 13, dem Netz oder Lehrer 0,2 in 51. Diese Zahlen sind nach oben verzerrt, weil ein zweiter Versuch auch durch Glück gelingt. Wie viel davon Können ist, zeigt erst die Wiederholung derselben Szenen mit anderem Rauschen.

**Vorschlag an agy [O]:** Den Lehrer nicht Schritt für Schritt nachmachen, sondern nur aus ganzen Fahrten lernen, die **abgeliefert und geschont** haben, egal ob vom Netz oder von `close`; sonst hält der Anker das Netz bei seinem heutigen Verhalten. Dazu PPO auf den neuen Szenen. Alternative: ganz ohne Lehrer, nur PPO mit der vorhandenen Strafe. Die Erzeugung solcher Fahrten ist Trainingsdaten und braucht Thomas' Go.

**Entschieden (agy, 2027-01-01):** Lernen nur aus ganzen gelungenen Fahrten, mit Anker auf `o2m_p1_s3`, danach PPO. Vorher wird geprüft, ob das Gelingen Können oder Glück war. Ist es überwiegend Glück, wird 6.2 ohne Lehrer geplant.

**Vorprüfung „Können oder Glück“** (`bench/teacher_skill.py`, reiner Simulatorlauf, keine Trainingsdaten):
- **Szenen:** die 46 aus Runde 2, in denen `close` abgeliefert und geschont hat. Runde 2 wählt nur aus und zählt nicht mit.
- **Fahrten:** je Szene 5 neue mit `close` und 5 mit dem Netz allein. Aufstellung, Rutschen, Gyro-Art und Maßstab der Torpeilung bleiben gleich, alle Fehler unterwegs werden neu gezogen. Die übrigen 104 Szenen fährt `close` je einmal, zum Vergleich.
- **Regel, vorher fest:** Aus gelungenen Fahrten wird gelernt, wenn `close` in diesen 46 Szenen höchstens 5 Punkte seltener am Ziel ist als das Netz **und** mindestens 15 Punkte öfter beides schafft, mit einem 95-%-Bereich über null (Szenen gezogen). Sonst ohne Lehrer.
- **Vorhersage:** `close` 82 % am Ziel und 50 % beides, Netz 91 und 25 %. Damit scheitert es knapp an der Ablieferung; dass die Regel erfüllt wird, erwarte ich zu 35 %. In den übrigen Szenen schafft `close` beides in 22 %.

**Ergebnis der Vorprüfung (HexaPush `99b1a60`, 564 Fahrten): Regel nicht erfüllt, 6.2 wird ohne diesen Lehrer geplant.**

| | am Ziel | beides |
|---|---|---|
| 46 ausgewählte Szenen, Netz allein (230 Fahrten) | 85,2 % | 22,6 % |
| 46 ausgewählte Szenen, `close` (230 Fahrten) | 74,8 % | 41,3 % |
| **Unterschied** (95-%-Bereich) | **−10,4** (−17,0 bis −3,5) | **+18,7** (+9,6 bis +27,4) |
| 104 übrige Szenen, `close` (104 Fahrten) | 71,2 % | 19,2 % |

- **Das Schonen ist Können, nicht nur Glück.** Es kostet aber auch in den Szenen Ablieferungen, in denen `close` schon einmal alles richtig gemacht hat. Abliefern geht vor (Thomas), deshalb entscheidet der erste Teil der Regel.
- **Zuverlässig ist es nicht:** In keiner der 46 Szenen gelang `close` beides in allen 5 Wiederholungen, in 8 Szenen viermal.
- **Vorhersage:** Das Scheitern an der Ablieferung traf zu, beide lagen aber niedriger als erwartet (`close` 75 statt 82 %, Netz 85 statt 91 %). „Beides“ lag bei 41 statt 50 %.

**Folge für „ein Netz“ [O: agy]:** Ohne Lehrer wird ein einzelnes Netz das Umfahren **markierter** Dosen voraussichtlich nicht lernen. `o2m_p1_s3` löste davon 25 von 240 (NetResearch `PLAN_OBSV2_LEHRER.md`), und PPO allein hat es damals nicht gefunden. Vorschlag: 6.2 trainiert nur das **Schiebenetz** neu, auf verdeckte Zieldose, Dose im Tor und Gangstreuung. Für markierte Dosen bleibt das zweite Netz `t2_r2`. Unmarkierte und fremde Dinge bleiben bei der vorhandenen Strafe; ob dabei etwas abfällt, wird mitgemessen, ist aber kein Abnahmeziel.

**Ausrichtung nicht runder Dinge (Idee von Thomas) [I]:** sinnvoll, am meisten bei **liegenden Dosen**, denn die Achse sagt, wohin sie rollen. Meine Empfehlung:
- **Form:** Achse ohne Vorn und Hinten, als `cos 2θ` und `sin 2θ` im Roboterbild, dazu Sicherheit 0 bis 1 und **halbe Länge und halbe Breite**. Eine Richtung allein hilft nicht, solange Karte und Ausweichen nur mit Kreisen rechnen. Stehende Dosen haben Sicherheit 0.
- **Zeitpunkt:** In die **Trainingsbeschriftung** des künftigen Detektors gleich aufnehmen, der Simulator kennt die Werte ohnehin. In `frame_objects_v1` erst zusammen mit dem Detektor, als neue Fassung. Heute liest es niemand, und ob die Achse bei 48 × 48 Bildpunkten erkennbar ist, ist offen.

**Entschieden (agy, 2027-01-01), Auftrag für 6.2:**
- **Netz:** Nur das Schiebenetz wird auf `obs_v2` (46 Werte) neu trainiert, Start `o2m_p1_s3`, PPO mit Anker. `t2_r2` bleibt für markierte Dosen. „Ein Netz“ ist zurückgestellt.
- **Mischung:** `goal` 0,20, `rail` 0,20, `point` 0,25, `grab` 0,10, `avoid` 0,05, `second` 0,10, `hidden` 0,10.
- **Welt:** `gait=(0.75, 1.10)`, `gait_yaw=(-2.0, 2.0)`, `foreign_move_scale` −6, keine fremden Dinge, Profil `robot_v5`.
- **Abnahme:** gegen `robot_v5`, mit und ohne Gyro. `hidden` und `second` als eigene Zahlen, Schonen wird berichtet. Bei leerem Tor zählen 10,5 cm.
- **Ablauf:** Plan durch NetResearch nach Abschluss von 6.1, Training erst mit Thomas' eigenem Go.

**Korrektur zur verdeckten Zieldose (2027-01-01):** Dass sich diese Aufgabe „im Training besonders lohnt“, war voreilig. In 64 Szenen mit `robot_v5` kommt die Dose in 23 (36 %) **nie auf die Karte**. Der Roboter dreht sich 30 Schritte am Platz und meldet `not_found`. Das Schiebenetz wird dort nie gefragt, Training kann daran nichts ändern. In den übrigen 41 Szenen liefert er 22-mal ab.

- **Ursache:** Die Suche im `CommandStack` dreht nur auf der Stelle. Was vom Startplatz aus verdeckt ist, bleibt es dabei meistens.
- **Vorschlag [O: agy]:** Nach einer erfolglosen Runde geht der Roboter an einen zweiten Platz, von dem aus der Schatten der bekannten Dosen einsehbar ist, und schaut dort noch einmal. Das ist Suchen, kein nachgebautes Schieben.
- **Reihenfolge:** Trainingswelt und Roboter benutzen denselben `CommandStack`. Ändert sich die Suche, dann besser **vor** dem Training von 6.2.
- **Vergleichswerte** für `robot_v5` und `o2m_p1_s3` in `goal`, `second` und `hidden`, mit normalem und gestreutem Gang: `bench/accept_push_62.py`, Szenen 0 bis 99, läuft. Szenen ab 500 bleiben für die Abnahme.

**Vergleichswerte für 6.2 (HexaPush `0a08097`, Trainingswelt ohne Bilder, je 100 Szenen, Szenen 0 bis 99):** am Ziel (10,5 cm).

| Aufgabe | Gang | `robot_v5` | `o2m_p1_s3` allein | Paare | p |
|---|---|---|---|---|---|
| leeres Tor | normal | 80 % | 87 % | +17 / −10 | 0,25 |
| leeres Tor | gestreut | 68 % | **88 %** | +23 / −3 | < 0,001 |
| Dose im Tor | normal | 69 % | 77 % | +19 / −11 | 0,20 |
| Dose im Tor | gestreut | 74 % | **89 %** | +22 / −7 | 0,008 |
| verdeckt | normal | 34 % | 33 % | +9 / −10 | 1,0 |
| verdeckt | gestreut | 31 % | 32 % | +15 / −14 | 1,0 |

- Das Startnetz verträgt einen veränderten Gang besser als das heutige Schiebenetz. Diese Welt ist aber die, in der es trainiert wurde; mit Kamerabildern wurde es am 29.12. nicht angenommen.
- Verdeckte Zieldosen: in 35 bis 37 % nie auf der Karte, bei beiden Netzen gleich.

### 14.8 Suche von einem anderen Platz (2027-01-01) [E: Thomas über agy: gehört ins LLM, nicht in den Roboter] [V: Umbau zurückgenommen]

> **Gestoppt.** Vorgabe von Thomas, übermittelt von agy: Einen zweiten Blickpunkt zu suchen ist Aufgabe der **LLM-Ebene**, zum Beispiel nach `FAILED not_found` mit `GO` an eine andere Stelle und dort erneut greifen. Der Umbau im `CommandStack` ist zurückgenommen (HexaPush `5addc38`, Code identisch mit `0a08097`). Die Messung mit Kamerabildern wurde abgebrochen und nicht ausgewertet. Der folgende Text bleibt als Protokoll stehen.

**Was neu ist** (`search_places` im `CommandStack`, Standard 0; `robot/planner/search_place.py`): Findet `GRAB` die Dose durch Drehen am Platz nicht, geht der Roboter an bis zu zwei andere Plätze und schaut dort noch einmal, erst dann kommt `not_found`.
- **Welcher Platz:** der nächste, von dem aus er die meisten Stellen sieht, die bisher hinter bekannten Dosen lagen. Mindestens 22 cm von den Banden und 20 cm von bekannten Dosen entfernt, Weg um die bekannten Dosen herum. Nur eigene Karte, kein Netz, keine Deckenkamera.
- **Zweiter Fall:** Die Dose steht auf der Karte, ist aber verdeckt oder war eine Fehlsichtung. Bisher drehte sich das Netz dann blind bis zum Aufgeben. Jetzt geht der Roboter dorthin, wo der Kartenplatz einsehbar ist.
- **Ohne den Schalter** sind 24 Läufe bitgleich zu vorher.
- **Vorversuch** ohne Bilder (je 100 Szenen): verdeckt 64 statt 34 % am Ziel (+30 / −0), normale Aufgaben 82 statt 80 % (+2 / −0).

**Messung mit Kamerabildern** (`bench/search_places.py`, `robot_v5`): je 100 neue Szenen „verdeckt“ und „normal“, jeweils mit und ohne Gyro, mit und ohne neue Suche. Wo die neue Suche nie gefragt wird, kann sich nichts unterscheiden; dort wird der heutige Lauf übernommen und in jeder zehnten Szene nachgefahren.

**Regel, vorher fest. Alle drei müssen gelten:**
1. Verdeckt: mindestens 10 Punkte öfter am Ziel (10,5 cm, ohne Hilfe) und p < 0,05, mit **und** ohne Gyro.
2. Normal: höchstens 2 Punkte seltener am Ziel, mit und ohne Gyro.
3. Kein Lauf ohne neue Suche unterscheidet sich.

Mitberichtet wird, wie oft auf dem Weg zum anderen Platz eine Dose mehr als 5 cm verschoben wird.

**Vorhersage:** verdeckt mit Gyro 62 statt 32 %, ohne 52 statt 27 %; normal unverändert bis +2 Punkte; auf dem Weg verschiebt er in höchstens 5 % der Fahrten etwas. Erfüllt zu 90 %. Bekannt sind 6 andere Probeszenen je Art.

**Was davon für die LLM-Ebene bleibt [I]:**
- **Der Nutzen sah groß aus, ist es aber nicht (korrigiert, siehe §14.9):** Verglichen wurde mit einem Roboter, der nach `not_found` aufgibt. Das LLM versucht es heute schon ein zweites Mal. Im Vorversuch ohne Bilder brachte ein zweiter Blickpunkt verdeckte Dosen in 64 statt 34 von 100 Fahrten ans Tor. Der Weg dorthin war kurz, in den angesehenen Fahrten meist 8 bis 16 Schritte.
- **Die Angaben reichen heute schon:** `/status` enthält eigene Pose und bekannte Dosen mit Ort, `/ask` beantwortet `IS` und `SEEN`. `GO` neben, links oder rechts von einer bekannten Dose ist erlaubt. In 200 nachgerechneten Szenen war immer mindestens ein solcher Platz frei.
- **Was fehlt, ist die Anweisung:** Der Systemtext (`bench/llm_dry.py`) sagt bei `not_found` nur „ORIENT, then again“. Das dreht wieder am selben Platz. Passender wäre: `GO` neben eine bekannte Dose, dann `GRAB` noch einmal, höchstens zweimal.
- **Auch möglich:** `not_found` kommt auch, wenn die Dose auf der Karte steht, aber verdeckt ist. Dieselbe Anweisung hilft dort.

**Folge für 6.2:** `hidden` bleibt mit 0,10 in der Mischung. Die Trainingswelt verwirft Fahrten, die enden, bevor das Netz gefragt wird, und zieht neu (`VecRLPushEnvV2._fresh`). Gelernt wird also nur, wo das Netz wirklich fährt, der wirksame Anteil liegt bei etwa 6 bis 7 %. Der `CommandStack` bleibt für das Training, wie er ist.

### 14.9 Nachschauen hinter einer Dose: das LLM sagt wo, der Roboter guckt (2027-01-01) [E: Thomas, Aufteilung] [V: ohne Bilder kein Gewinn belegt; dafür taugt diese Welt aber nicht, neue Messung mit Bildern in §14.11]

**Thomas (2027-01-01), zum Satz für das LLM:** „Ja, der Satz hört sich sinnvoll an. Als Mensch sage ich mir, wenn ich etwas suche, ja auch bewusst, ‚schaue mal hinter den Schrank‘, ‚schaue einmal unter den Tisch‘. Den Kopf dann da hinzustrecken und mal zu gucken, geht fast unbewusst und ‚automatisch‘.“

Damit ist die Grenze klar: **Wo** nachgeschaut wird, entscheidet das LLM. **Hingehen und gucken** macht der Roboter mit `GO` und `GRAB`, ohne Änderung an `CommandStack` oder Netzen.

**Gefunden:** Das Programm auf der LLM-Seite (`tidy` in `bench/llm_dry.py`) streicht jedes `GO` direkt vor einem `GRAB`. Das war gegen überflüssige Befehle gedacht (§13.38). Nach `not_found` muss es stehen bleiben, sonst bewirkt der neue Satz nichts.

**Schritt 1, welcher Ratschlag hilft dem Roboter** (`bench/llm_hidden.py`, Skripte statt LLM, ohne Bilder, `robot_v5`, 120 verdeckte Szenen, je zur Hälfte mit und ohne Gyro). Nach `not_found`, höchstens zweimal:

| Arm | Ratschlag |
|---|---|
| `orient` | am Platz drehen und noch einmal (bisher) |
| `beside` | neben eine bekannte Dose, die erste der Liste, dann die nächste |
| `near` | dasselbe, die nächstgelegene zuerst |
| `behind` | hinter die nächstgelegene Dose, vom Roboter aus gesehen |

**Auswahl, vorher fest:** der Ratschlag mit den meisten Dosen am Ziel (10,5 cm), wenn er gegen `orient` p < 0,05 erreicht. Liegt `beside` höchstens 3 Punkte dahinter, wird `beside` genommen, weil das LLM dafür keine Abstände vergleichen muss. Erreicht keiner p < 0,05, bleibt der alte Satz.

**Vorhersage:** `orient` 42 %, `beside` 58 %, `near` 60 %, `behind` 58 %. Gewählt wird `beside`. Bekannt sind 8 dieser Szenen.

**Schritt 2, folgt das LLM dem Satz:** mit `qwen3:4b-instruct` auf anderen Szenen, Regel folgt nach Schritt 1.

**Ergebnis Schritt 1:** In den 120 Szenen gewinnt `beside` nach der Regel, auf 100 neuen Szenen verschwindet der Vorteil.

| am Ziel (10,5 cm) | `orient` (bisher) | `beside` | `near` | `behind` |
|---|---|---|---|---|
| 120 Szenen (0 bis 119) | 61 % | 71 % (+21 / −9, p 0,043) | 71 % (+17 / −5, p 0,017) | 70 % (+20 / −9, p 0,061) |
| 100 neue Szenen (500 bis 599) | 52 % | 48 % (+11 / −15, p 0,56) | – | – |
| zusammen, 220 | 57 % | 60 % (+32 / −24, **p 0,35**) | – | – |

Mit drei Armen gegen denselben Vergleich war p 0,04 ein schwacher Beleg. Die neuen Szenen waren als Vergleichswert für den LLM-Test gedacht und haben das aufgedeckt.

**Woran es liegt** (103 Szenen, in denen das erste `GRAB` mit `not_found` endet):
- **Der zweite Versuch am selben Platz findet schon viel:** 58 Dosen, von einem anderen Platz 65.
- **„Neben eine bekannte Dose“ ist oft die falsche:** Von dort ist die Zieldose nur in 69 von 101 Szenen zu sehen. Neben **der** Dose, die sie verdeckt, wäre sie es in allen 103. Welche das ist, weiß aber weder das LLM noch der Roboter.
- **Der größere Verlust kommt nach dem Finden:** Wird die Dose beim zweiten Versuch gefunden, kommt sie nur in 37 von 58 (`orient`) und 38 von 65 Fällen (`beside`) ans Ziel. Das ist Sache des Schiebenetzes, also von 6.2.

**Folge:** Die Anleitung des LLM bleibt, wie sie ist. Schritt 2 mit dem LLM entfällt, solange der Ratschlag selbst keinen belegten Gewinn bringt. Satz, `tidy`-Änderung und Messprogramm liegen mit grünen Tests auf dem HexaPush-Zweig `llm-look-beside`, nicht auf `main`. (Nachtrag 2027-01-02: nach §14.11 doch übernommen, HexaPush `e5bc0ea`; der Zweig ist gelöscht.)

### 14.10 Abnahme für 6.2 im Bild-Simulator: Regeln vor dem Training (2027-01-01), Ergebnis (2027-01-02) [V: Startnetz `o2m_p1_s3` angenommen; Live-Prüfung `robot_v6` 4 von 8] [E: Thomas, neuer Standard, §14.12]

Regel 4 aus NetResearch `PLAN_PUSH_62.md` (`318ffef`). Programm: `bench/accept_push_62_pictures.py` mit Tests. Die Regeln standen fest, bevor ein Netz danach beurteilt wurde.

**Wer antritt:** genau **ein** Kandidat gegen `robot_v5`, beide mit `t2_r2` (Übergabe 35 cm).
- Besteht das trainierte Netz Regel 3 von NetResearch, ist es der Kandidat, sonst das Startnetz `o2m_p1_s3`.
- Das andere darf mitfahren, es wird nur berichtet. Fällt der Kandidat durch, rückt es nicht nach, sondern braucht eine eigene Abnahme auf neuen Szenen. Damit entfällt jede Korrektur für mehrere Vergleiche.

**Szenen:** alle neu (Seed 20270110), für alle Netze dieselben. In jeder zweiten Szene ist der Gang verändert (Schritte und Drehungen 0,75 bis 1,10, dazu −2 bis +2° Drehung je Vorwärtsschritt). Ohne Gyro fährt die erste Hälfte jedes Satzes.

| Satz | Fahrten mit Gyro | geschafft heißt |
|---|---|---|
| leeres Tor | 300 | höchstens 10,5 cm neben der Mitte |
| Dose an der Bande, zum Tor | 100 | ebenso |
| zweite Dose im Tor | 150 | höchstens 14 cm, und die erste Dose steht am Ende noch im Tor |
| freies Ziel | 200 | am verlangten Platz |
| verdeckte Zieldose, zum Tor | 100 | 10,5 cm |
| markierte Dose am Weg | 200 | 10,5 cm; eigene Zahl: dazu höchstens 5 cm verschoben |

**Regeln, alle nötig:**

| | mit Gyro |
|---|---|
| 1 | leeres Tor, Bande und zweite Dose zusammen: höchstens 3 Punkte seltener geschafft |
| 2 | jeder der fünf Sätze ohne Markierung für sich: höchstens 10 Punkte seltener |
| 3 | diese fünf zusammen: öfter geschafft, p < 0,05 (zweiseitiger Vorzeichentest) |
| 4 | markierte Dose: abgeliefert, sowie abgeliefert und geschont, je höchstens 5 Punkte seltener |
| | **ohne Gyro** |
| 5 | die fünf Sätze zusammen: höchstens 5 Punkte seltener |

Nur berichtet: jeder Satz mit normalem und verändertem Gang, 14 cm, nie auf der Karte, falsche Dose gegriffen, andere Dosen verschoben. `bench/accept_push_62.py` (Trainingswelt ohne Bilder, Szenen ab 500) läuft ebenfalls nur zum Bericht.

**Wie streng ist das?** Nachgerechnet unter der Annahme, dass 35 % der Paare verschieden ausgehen (am 30.12. waren es 33 bis 40 %) und beim Schonen 20 %:

| das neue Netz ist in Wahrheit | besteht alles |
|---|---|
| gleich gut | 2 % |
| so wie `o2m_p1_s3` am 30.12. (Tor +2, Bande −4, freies Ziel +15, zweite Dose +5 angenommen) | 45 % |
| deutlich besser (Tor +5, Bande +3, zweite Dose +10, freies Ziel +20, verdeckt +3) | 82 % |
| nur an freien Zielen besser (+20), am Tor 3 schlechter | 19 % |

Regel 4 lässt auch ein gleich gutes Netz in 15 % der Fälle durchfallen. Das nehme ich in Kauf, sonst bräuchte sie viel mehr Fahrten.

**Vorhersage:** Der Kandidat besteht zu 40 %. Mit Gyro: freies Ziel +14, zweite Dose +5, Tor +2, Bande 0, verdeckt 0 Punkte. Am ehesten scheitert er an Regel 3 oder 4.

**Ausgangspunkt [V]:** Probelauf mit 5 anderen Szenen je Satz und beiden Netzen läuft durch; der veränderte Gang wirkt (Drehung je Schritt wie gezogen). Die Zahlen sind zu klein für eine Aussage. In 4 der 5 verdeckten Szenen kam die Zieldose nie auf die Karte, dort kann kein Schiebenetz etwas gewinnen.

**Ablauf:** Je Netz rund 1 600 Fahrten, geschätzt 2 Stunden mit 8 Prozessen. Jede Betriebsart fahren alle Netze auf demselben Rechner. `robot/`, `sim/` und `profiles/` bleiben zwischen dem ersten und letzten Lauf unverändert, sonst verweigert das Programm das Urteil. Auf den Roboter kommt das Netz auch nach bestandener Abnahme erst mit eigenem Go von Thomas.

**Freigegeben (agy, 2027-01-01):** alle fünf Regeln wie oben, auch dass ein Gewinn an freien Zielen reichen kann, solange das Tor hält. Die Vergleichsfahrten von `robot_v5` dürfen schon vor dem Urteil laufen. Sie fahren aus dem eingefrorenen Arbeitsordner `HexaPush_abnahme62` (Stand `afa4548`), 18 von 18 Probefahrten sind gleich wie im Hauptordner. Die Kandidaten müssen aus demselben Ordner fahren, dann darf am Hauptstand weitergearbeitet werden. Ergebnisse lokal in `HexaPush/data/accept_push_62/`. Das Startnetz liegt fertig verbunden bereit (`o2m_t2r2_s35.npz`), fährt aber erst nach dem Urteil zu Regel 3.

**Vergleichswerte von `robot_v5` [V]** (2027-01-02 nachts, alle 1 575 Fahrten, geschafft nach obiger Tabelle):

| Satz | mit Gyro | normaler Gang / veränderter Gang | ohne Gyro |
|---|---|---|---|
| leeres Tor | 72 % (bis 14 cm: 82 %) | 77 / 67 % | 71 % |
| Dose an der Bande | 54 % (77 %) | 60 / 48 % | 66 % |
| zweite Dose im Tor | 84 % | 87 / 81 % | 71 % |
| freies Ziel | 21 % | 23 / 19 % | 17 % |
| verdeckte Zieldose | **6 %** | 10 / 2 % | 12 % |
| markierte Dose | 68 %, dazu geschont 36 % | 71 / 66 % | 65 %, 28 % |

- **Verdeckt:** In 82 von 100 Fahrten kommt die Zieldose nie auf die Karte. Dieser Satz kann sich durch ein neues Schiebenetz kaum ändern; in Regel 3 zählen praktisch die übrigen 750 Fahrten. Die Regeln bleiben, wie sie sind.

**Ergebnis [V] (2027-01-02): das Startnetz besteht alle fünf Regeln.** Das Training 6.2 selbst brachte nichts: `o62_s13` 64,2 %, Startnetz 63,8 % von 2 000 Aufgaben, Regel 3 von NetResearch nicht bestanden (NetResearch `bffb2d0`). Kandidat war deshalb `o2m_t2r2_s35.npz` (`o2m_p1_s3` + `t2_r2`, sha256 `a5c3e558…`).

| Satz | mit Gyro alt → neu | Paare + / − | ohne Gyro alt → neu |
|---|---|---|---|
| leeres Tor | 72 → 74 % | +54 / −49 | 71 → 69 % |
| Dose an der Bande | 54 → **69 %** | +31 / −16 | 66 → 62 % |
| zweite Dose im Tor | 84 → 81 % | +19 / −24 | 71 → 87 % |
| freies Ziel | 21 → **46 %** | +64 / −15 | 17 → 32 % |
| verdeckte Zieldose | 6 → 5 % | +2 / −3 | 12 → 8 % |
| markierte Dose | 68 → 73 %, geschont 36 → 37 % | +41 / −32 | 65 → 69 % |

| Regel | alt → neu | |
|---|---|---|
| 1 Tor, Bande, zweite Dose | 396 → 411 von 550 | bestanden |
| 2 jeder Satz für sich | schlechtester: zweite Dose, −3 Punkte | bestanden |
| 3 fünf Sätze zusammen | 444 → 507 von 850, +170 / −107, p = 0,0002 | bestanden |
| 4 markierte Dose | 137 → 146, geschont 73 → 74 von 200 | bestanden |
| 5 ohne Gyro | 216 → 235 von 425 | bestanden |

- **Woher der Gewinn kommt:** vor allem von freien Zielen (+49 der netto +63 Fahrten) und der Bande. Am leeren Tor und mit zweiter Dose ist kein Unterschied belegt.
- **Nachteil, nur berichtet:** Bis 14 cm neben der Mitte sind es an Tor, Bande und verdeckt **303 statt 331 von 500** (+43 / −71, p = 0,011), bei der zweiten Dose 83 statt 91 %. Die Dosen stehen zwar näher am Zielpunkt (unter 5 cm: 233 statt 128 von rund 500 abgesetzten), aber das neue Netz setzt sie öfter zu früh ab: 74 statt 40 stehen weiter als 10 cm vor der Torlinie, im Mittel (Median) gut 1 cm zu weit.
- **Es ist der zweite Anlauf dieses Netzes.** In §13.8 fiel `o2m_p1_s3` durch (auf `robot_v4`, allein für alle Aufgaben, auch bei markierten Dosen, andere Szenen und Regeln, an freien Zielen 13 → 17 von 60). Seitdem fährt `t2_r2` bei markierten Dosen und die eigene Position wird genauer geschätzt. Dass der Gewinn daher kommt, ist naheliegend, aber nicht eigens gemessen [I]. Selbst wenn man p für zwei Versuche verdoppelt, bleibt Regel 3 mit p = 0,0004 erfüllt.
- **Nicht nachbessern an diesen Szenen:** Sie sind verbraucht. Ein Versuch, später abzusetzen, braucht neue.
- **Ohne Bilder, nur zum Bericht** (`bench/accept_push_62.py`, 500 bis 599, 1 200 Fahrten, normaler / veränderter Gang): leeres Tor 70 → 81 / 73 → 85 %, zweite Dose 71 → 81 / 68 → 88 %, verdeckt 36 → 39 / 32 → 38 %. Die Welt ohne Bilder zeigt am Tor also mehr Gewinn als die mit Bildern.
- **Rechenzeit** 0,012 ms je Schritt (erlaubt 0,5). **Tests:** alle grün, jeweils in der Umgebung mit den nötigen Paketen (`torch` oder OpenCV).
- **Vorhersage:** Bestehen war mit 40 % geschätzt. Freies Ziel +24 statt +14, Bande +15 statt 0, zweite Dose −3 statt +5, Tor +2 und verdeckt −1 wie erwartet.

**Profil `robot_v6` (agy, 2027-01-02):** gleich `robot_v5`, nur `rl_weights = rl/o2m_t2r2_s35.npz`. `robot_v5` bleibt Standard, bis Thomas nach einer Live-Prüfung umstellt.

**Live-Prüfung, Plan (agy einverstanden) [O: Go von Thomas]:** 8 Fahrten mit `robot_v6`, Dosen frei verteilt, immer mit `--raw-dir`. So wird gezählt, gleich wie im Simulator, gemessen mit der Deckenkamera:

| Fahrten | geschafft heißt |
|---|---|
| 2 leeres Tor, 2 von der Bande zum Tor | Dosenmitte höchstens 10,5 cm neben der Tormitte, Dosenrand höchstens 10 cm vor der Platte |
| 1 in eine Ecke | Dosenrand zu beiden Banden höchstens 5 cm |
| 1 neben eine andere Dose (`beside near`) | Rand zu Rand höchstens 20 cm, und vom Roboter aus gesehen mehr seitlich als davor oder dahinter |
| 2 markierte Dose am Weg zum Tor | wie Tor; dazu berichtet: markierte Dose höchstens 5 cm verschoben |

**Gemessen wird so (mit ProveNet abgestimmt):** Lage der Dose, sobald der Roboter nach dem Absetzen stillsteht, Median aus 10 Lesungen. Zum Vergleich mit dem Simulator auch die Lage beim ersten `RELEASE`-Schritt, falls beide mehr als 2 cm auseinanderliegen. Auf freier Fläche ist die Deckenkamera auf etwa 1 cm genau. An den Stirnseiten liegt sie bis zu 3 cm zu weit außen, der Fehler spricht dort also für „geschafft“. Fälle bis 3 cm an einer Grenze gelten deshalb als „knapp“, und Thomas liest an seinen cm-Marken ab. Blau ist keine Zieldose für Ecke und Tor, weil die Deckenkamera sie dort zweimal nicht erkannt hat. Nebenbei wird der seitliche Versatz je Vorwärtsschritt bestimmt (Simulator 0,4 cm).

Nur berichtet: bis 14 cm neben der Tormitte, Abstand vor der Platte in cm, falsche Dose gegriffen, andere Dosen verschoben. **Vorhersage:** rund 5 von 8 geschafft (aus den Simulatorwerten 5,2), kein Abbruch durch den Menschen. Acht Fahrten können nur grobe Fehler zeigen, keinen Unterschied zu `robot_v5` belegen.

**Zwischenstand nach 4 von 8 Fahrten (2027-01-02), angehalten nach zweimal demselben Fehler:**

| Fahrt | Auftrag | Ergebnis |
|---|---|---|
| 1 | Rot → leeres Tor B | geschafft, 2,6 cm neben der Mitte, 3,7 cm vor der Platte |
| 2 | Gelb → leeres Tor A | nicht, `not_found`: Gelb nie erkannt |
| 3 | Grün → Ecke B links | geschafft, steht an beiden Banden |
| 4 | Blau neben Gelb | nicht, Blau gegriffen, dann `not_found`: Gelb nie erkannt |

**Ursache ist das Erkennungsnetz, nicht das Schiebenetz [V].** Gelb stand mittig und scharf im Bild, in 0,41 m. Farbe und Helligkeit waren wie in 29 früheren Läufen. `v18c@1` übersieht Gelb aber generell oft. Nachgerechnet auf den Bildern der letzten rund 50 Läufe, Dose höchstens 20° neben der Blickrichtung, Lage aus der Deckenkamera (verdeckte Dosen nicht aussortiert), Anteil mit `vis > 0,5`:

| Abstand | Rot | Grün | Blau | Gelb |
|---|---|---|---|---|
| 20 bis 35 cm | 94 % | 84 % | 96 % | **62 %** |
| 35 bis 50 cm | 100 % | 89 % | 95 % | **56 %** |
| 50 bis 80 cm | 98 % | 82 % | 99 % | **44 %** |

Heute 2 von 8 Bildern in 35 bis 50 cm. `robot_v5` nutzt dasselbe Erkennungsnetz. Die Fahrten 2 und 4 zählen trotzdem als nicht geschafft. **Ab Fahrt 5 geändert:** Gelb ist weder Zieldose noch markierte Dose. Zwei Zusatzfahrten ohne Gelb (leeres Tor, neben eine Dose) werden getrennt gezählt. **Folge für das nächste Erkennungsnetz:** Gelb in 20 bis 80 cm ist die größte Lücke (schon in §13 vermerkt, dort nur nah gemessen).

**Ergebnis nach allen 8 Fahrten [V] (2027-01-02): 4 von 8 geschafft**, vorhergesagt waren rund 5. Kein Abbruch durch den Menschen, keine Dose umgefallen, nie die falsche Dose gegriffen.

| Fahrt | Auftrag | Ergebnis | neben der Mitte | Rand vor der Platte |
|---|---|---|---|---|
| 5 | Rot von der Bande → Tor A | nicht, zu früh abgesetzt | 7,5 cm (Lineal) | **13 cm** (Lineal; Kamera 10,2) |
| 6 | Grün von der Bande → Tor B | geschafft | 3,2 cm | 3,4 cm |
| 7 | Rot → Tor A, Blau markiert | geschafft, Blau 14 cm verschoben | 0 cm (Lineal) | 7,5 cm (Lineal; Kamera 9,2) |
| 8 | Grün → Tor B, Blau markiert | nicht, zu früh abgesetzt; Blau 11 cm verschoben | 3,5 cm (Lineal) | **12 cm** (Lineal; Kamera 9,1) |

Die knappen Fälle 5, 7 und 8 hat Thomas wie vereinbart am Lineal entschieden. Nach der Kamera allein wäre auch Fahrt 8 geschafft. Bis 14 cm neben der Mitte: alle 5 Tor-Fahrten, in denen eine Dose abgesetzt wurde.

- **Zwei Fehlschläge: Gelb nicht erkannt** (Fahrt 2 und 4, siehe oben). Das Schiebenetz kam dort nicht zum Zug.
- **Zwei Fehlschläge: 2 bis 3 cm zu früh abgesetzt** (Fahrt 5 und 8). `TRANSPORT` zu einem Tor ist erledigt, sobald der geglaubte Abstand unter die erlaubten 10 cm fällt. Es gibt keine Reserve, anders als bei freien Zielen (`FREE_RESERVE_M` in `command_stack.py`). Geglaubt waren beim ersten `RELEASE`-Schritt 5,8 / 7,6 / 6,9 / 7,8 / 9,5 cm (Fahrt 1, 5, 6, 7, 8). Dazu rutscht die Dose beim Rückwärtsgehen nach der Deckenkamera in allen fünf Fahrten 1 bis 2 cm mit zurück. Die Regel ist in `robot_v5` dieselbe; im Simulator setzt das neue Netz aber öfter zu früh ab als das alte (74 gegen 40).
- **Markierte Dose: 0 von 2 geschont.** Beim Greifen blieb Blau stehen. Verschoben wurde es erst auf den letzten 5 bis 7 Schritten zum Tor. Es stand 28 und 22 cm vor der Torlinie, nur 3,5 cm neben der Mitte, also mitten in der Zufahrt. Thomas: „Mit den Beinen schiebt er sie dann doch noch.“ Im Simulator bleibt die markierte Dose in 37 % der Fahrten geschont.
- **Seitlicher Versatz je Vorwärtsschritt** im Lauf: Mittel −0,01 cm, Median −0,09 cm (n = 89), längs 3,1 cm. Die 0,4 cm des Simulators zeigen sich hier nicht; im Lauf lenkt das Netz allerdings dazwischen gegen.

**Bewertung:** kein grober Fehler, der dem neuen Schiebenetz zuzuordnen ist. Ein Unterschied zu `robot_v5` ist mit 8 Fahrten nicht belegbar, dafür zählt die Abnahme im Simulator. Thomas hat am 2027-01-02 zugestimmt, dass `robot_v6` Standard wird; umgestellt wird laut agy auf seinen Wunsch nach der Prüfung der Reserve (§14.12). **Nächster Vorschlag [O]:** eine Reserve vor dem Absetzen am Tor, zuerst im Simulator an neuen Szenen.

### 14.11 Verdeckte Dosen: Die Trainingswelt ist zu freundlich, „Nachschauen“ noch einmal mit Bildern (2027-01-02) [V: Nachschauen neben einer anderen Dose hilft deutlich, das LLM folgt dem Satz] [E: Satz übernommen]

**Gefunden:** Auf denselben 100 verdeckten Szenen kommt die Zieldose in der Trainingswelt ohne Bilder in 28 % der Fahrten nie auf die Karte, mit Bildern in 82 %.

**Warum:** Das Fehlermodell (`obsv2_noise_v2b`) meldet eine verdeckte Dose in 18 % der Schritte, davon 97 % nahe am richtigen Platz. So wurde es live im Mittel gemessen (189 Schritte), „verdeckt“ heißt dort aber nur, dass die **Mitte** der Dose verdeckt ist. Halb sichtbare Dosen zählen mit [I]. In der Aufgabe `hidden` steht die andere Dose dagegen genau in der Sichtlinie und verdeckt die Zieldose ganz. Bei bis zu 30 Schritten Drehen reicht eine Meldung von 18 % fast immer.

**Folgen:**
- **§14.9 ist damit nicht entschieden.** Dort fand schon das Drehen am Platz gut die Hälfte der Dosen. Das lag an der zu freundlichen Welt.
- **Training 6.2:** Die Aufgabe `hidden` (10 % der Mischung) übt Fahrten, die der Roboter so selten erlebt. Schädlich ist das nach heutigem Wissen nicht, es bringt nur wenig. Das laufende Training muss deshalb nicht angehalten werden.

**Messung mit Bildern** (`bench/look_again_pictures.py`, ohne LLM, ein Skript sagt nach `FAILED` das Nächste): 80 neue verdeckte Szenen (Seed 20270112), `robot_v5` mit Gyro, jede zweite mit verändertem Gang, in jedem Arm höchstens zwei neue Blicke.

| Arm | nach `not_found` |
|---|---|
| `orient` | am Platz drehen und nochmal (heutige Anleitung) |
| `beside` | neben eine bekannte Dose gehen, in der Reihenfolge der Farben, beim zweiten Mal neben eine andere |
| `near` | ebenso, die dem Roboter nächste Dose zuerst |

**Regel, vorher fest:** `beside` ist besser, wenn es mindestens 15 Punkte öfter am Ziel ist (10,5 cm) und p < 0,025 gegen `orient`; dasselbe gilt für `near`. Bestehen beide, gewinnt `near` nur mit mindestens 10 Punkten und p < 0,05 Vorsprung vor `beside`, sonst `beside`, weil das LLM dann keine Abstände vergleichen muss. Erst danach folgt der Test mit dem LLM.

**Vorhersage:** `orient` 18 %, `beside` 55 %, `near` 62 %; gewählt wird `beside`. Bekannt ist ein Probelauf auf 8 anderen Szenen: 1, 5 und 7 am Ziel.

**Ergebnis mit Bildern (HexaPush `2ab3433`, 240 Fahrten): Regel erfüllt, `beside` wird gewählt.**

| 80 Szenen | am Ziel (10,5 cm) | bis 14 cm | beim ersten Mal nicht gefunden | davon später auf der Karte | gegen `orient` |
|---|---|---|---|---|---|
| `orient` (heutige Anleitung) | 20 % | 22 % | 73 | 37 | |
| **`beside`** | **62 %** | 66 % | 73 | 68 | +38 / −4, p < 0,001 |
| `near` | 62 % | 72 % | 73 | 67 | +36 / −2, p < 0,001 |

- `near` und `beside` sind gleich gut (+12 / −12). Das LLM muss also keine Abstände vergleichen.
- **Preis:** Eine andere Dose wird in 92 statt 34 % der Fahrten über 5 cm verschoben. Ein Teil davon kommt daher, dass überhaupt eine Dose transportiert wird. Abliefern geht vor (Thomas).
- **Vorhersage:** `orient` 18 und `near` 62 % trafen zu, `beside` war mit 55 % etwas zu niedrig geschätzt.
- **§14.9 ist damit überholt:** Der Satz nützt, der Test ohne Bilder konnte das nicht zeigen.

**Schritt 2: Folgt das LLM dem Satz?** `qwen3:4b-instruct`, ein Auftrag nach dem anderen. Neuer Text nach `not_found`: „the can may stand behind another one. GO beside another can the robot knows, next time beside a different one, then send this command and the rest again.“ Kennt der Roboter keine andere Dose, bleibt es bei `ORIENT`.
- **Szenen:** `bench/llm_hidden.py --covered`, 700 bis 739, ohne Bilder, verdeckte Dosen werden dort nicht mehr gemeldet. Die Skripte kommen hier auf 32 % (`orient`) und 50 % (`beside`), beim ersten Mal nicht gefunden in 29 Szenen.
- **Regel, vorher fest, alle drei nötig:** (a) Nach dem ersten `not_found` eines `GRAB` schickt das LLM in mindestens 85 % der Fälle `GO` zu einer anderen bekannten Dose und danach denselben `GRAB`. (b) Am Ziel höchstens 15 Punkte seltener als das Skript `beside`. (c) Bekannte Trockenfälle der Gruppen e, f, t, v, w: höchstens einer mehr falsch als mit dem bisherigen Text.
- **Vorhersage:** (a) 90 %, (b) 45 %, (c) kein Unterschied; alle drei bestehen zu 60 %.

**Ergebnis mit dem LLM: alle drei Bedingungen erfüllt, der Satz ist jetzt Teil der Anleitung** (`bench/llm_dry.py` auf HexaPush `main`).

| Bedingung | verlangt | gemessen |
|---|---|---|
| (a) folgt nach dem ersten `not_found` | mindestens 85 % | **29 von 29** |
| (b) am Ziel, 40 Szenen | mindestens 35 % | **52 %** (21), Skript `beside` 50 % (20), Skript `orient` 32 % (13) |
| (c) Trockenfälle falsch, 45 Fälle | höchstens 12 | **10**, mit dem bisherigen Text 11 |

- Über alle `not_found` folgte das LLM in 45 von 52 Fällen. Die 7 anderen sind jeweils das dritte `not_found` desselben Auftrags, danach endet die Fahrt ohne weitere Antwort („stuck“). Auch das Skript versucht es nur zweimal.
- **Trockenfälle:** neu richtig `e01` und `v08`, neu falsch `t08` (nur `GO` zur Bande, ohne die Dose mitzunehmen). Je Text lief jeder Fall einmal, einzelne Wechsel sagen daher wenig. In `e01` wählte das LLM trotz des neuen Satzes `ORIENT` und kam damit ans Ziel.
- **Dose am Ende noch im Greifer, obwohl `RELEASE` als erledigt gemeldet ist:** 6 von 40 Fahrten, bei den Skripten je 8. Es liegt also nicht am LLM.
- **Grenzen:** Der Gewinn selbst ist mit Bildern gemessen, aber mit Skript. Das LLM lief nur in der Welt ohne Bilder. Live ist der Satz noch nicht geprüft.
- **Vorhersage:** (a) und (b) lagen etwas höher als geschätzt, (c) traf zu.

### 14.12 Reserve vor dem Absetzen am Tor (2027-01-02) [V: 4 cm angenommen, fest eingebaut; `robot_v6` ist Standard]

**Anlass:** In der Live-Prüfung (§14.10) setzte der Roboter zweimal 2 bis 3 cm zu früh ab. `TRANSPORT` zum Tor ist erledigt, sobald der geglaubte Abstand unter 10 cm fällt.

**Änderung (Zweig `goal-reserve`, von agy am 2027-01-02 für den Simulator freigegeben):** Ist die Dose nach der bisherigen Regel da, geht der Roboter weiter, bis er die Dose um eine Reserve tiefer glaubt oder der gemessene Torabstand das sagt, aber **höchstens 3 Schritte**. Die Grenze ist nötig, weil die eigene Position bei zwei Live-Fahrten 6 bis 7 cm zu weit vom Tor lag: Dort stand die Dose schon 2 cm vor der Platte. Das Schiebenetz bleibt gleich.

**Auswahl:** `bench/goal_reserve.py`, `robot_v6`, mit Gyro, Reserve 0, 2 und 4 cm auf denselben 200 Szenen (80 leeres Tor, 40 Bande, 40 zweite Dose, 40 markiert). Es sind schon verbrauchte Szenen aus §14.10, sie dienen nur zum Auswählen. Gezählt wird jetzt **am Ende, nach dem Zurückgehen**, wie live.

**Auswahlregel, vorher festgelegt:** Es gewinnt die Reserve mit den meisten abgelieferten Dosen über alle 200 Szenen; bei weniger als 3 Fahrten Unterschied die kleinere. Ausgeschlossen ist sie, wenn sie gegenüber 0 cm mehr als 2 zusätzliche `FAILED` bringt oder bei markierten Dosen mehr als 2 geschonte verliert. Bringt keine mindestens 3 Fahrten mehr als 0 cm, wird die Änderung verworfen.

**Vorhersage:** 2 cm ändert wenig (+2 Punkte), 4 cm bringt +6 Punkte; die Dose steht öfter direkt an der Platte.

**Bekannte Lücke:** Im Probelauf rutscht die Dose beim Zurückgehen nur rund 0,3 cm mit, live nach der Deckenkamera 1 bis 2 cm.

**Ergebnis der Auswahl [V]: 4 cm.** Am Ende abgeliefert, von denselben 200 Szenen:

| Reserve | abgeliefert | leeres Tor (80) | Bande (40) | zweite Dose (40) | markiert (40), davon geschont | zu weit vor der Platte | `FAILED` |
|---|---|---|---|---|---|---|---|
| 0 cm | 150 | 62 | 27 | 33 | 28, 14 | 20 | 23 |
| 2 cm | 156 (+6 / −0) | 64 | 28 | 36 | 28, 14 | 14 | 23 |
| **4 cm** | **160 (+10 / −0)** | 67 | 28 | 37 | 28, 14 | 10 | 23 |

- Keine Fahrt wurde schlechter, im Mittel 0,6 Schritte mehr. An die Platte gedrückt (unter 0,5 cm) wird gleich oft, je 6-mal.
- Die Dose kommt im Simulator beim Zurückgehen nur 0,3 cm mit. Käme sie wie live 1 cm weiter mit, stünde es 149 gegen 127.
- **Vorhersage:** 2 cm +3 statt +2 Punkte, 4 cm +5 statt +6. Nicht eingetroffen ist, dass die Dose öfter direkt an der Platte steht.

**Abnahme, Regeln vor dem Lauf:** 4 cm gegen 0 cm, neue Szenen (Startzahl 20270113, nie benutzt): 150 leeres Tor, 50 Bande, 100 zweite Dose, 100 markiert; ohne Gyro die erste Hälfte jedes Satzes. Gezählt am Ende, nach dem Zurückgehen. Alle Regeln nötig:

| | mit Gyro |
|---|---|
| 1 | leeres Tor, Bande, zweite Dose zusammen: öfter abgeliefert, p < 0,05 |
| 2 | markierte Dose: abgeliefert, sowie abgeliefert und geschont, je höchstens 5 Punkte seltener |
| 3 | höchstens 2 `FAILED` mehr |
| 4 | zweite Dose: Die erste steht am Ende noch am Tor, höchstens 3 Punkte seltener |
| | **ohne Gyro** |
| 5 | alle Sätze zusammen: höchstens 3 Punkte seltener abgeliefert |

**Vorhersage:** besteht zu 90 %, Regel 1 mit rund +5 Punkten. Nach bestandener Abnahme wird 4 cm eine feste Zahl im Code wie `FREE_RESERVE_M`, kein Schalter. Sonst wird die Änderung verworfen.

**Ergebnis der Abnahme [V] (2027-01-02, Regeln von agy freigegeben): alle fünf Regeln bestanden.**

| Regel | 0 cm → 4 cm | |
|---|---|---|
| 1 leeres Tor, Bande, zweite Dose | 226 → **242 von 300**, +18 / −2, p = 0,0004 | bestanden |
| 2 markiert abgeliefert; dazu geschont | 74 → 78; 40 → 41 von 100 | bestanden |
| 3 `FAILED` | 29 → 29 von 400 | bestanden |
| 4 zweite Dose: die erste steht noch am Tor | 96 → 94 von 100 | bestanden |
| 5 ohne Gyro, alle Sätze | 141 → 157 von 200, +16 / −0 | bestanden |

- Alle 400 Szenen mit Gyro: 300 → 320 (+23 / −3). Zu weit vor der Platte stehen 36 statt 58 Dosen, an die Platte gedrückt 15 statt 13. Im Mittel 1,3 Schritte mehr.
- **Nachteil:** Bei der zweiten Dose wurde die erste zweimal vom Tor weggeschoben. Das liegt innerhalb der Regel, ist aber die Stelle, die man im Auge behalten sollte.
- **Vorhersage** traf zu: +5,3 Punkte in Regel 1, geschätzt waren rund +5.
- **Die 4 cm sind klein gegen das, was bleibt:** Auch mit Reserve stehen noch 9 % der Dosen zu weit vor der Platte. Der Median liegt bei 7,3 cm, nicht bei den gewünschten 5 cm, weil schon eine der beiden Messungen (eigene Position oder Torabstand) zum Absetzen reicht.
- **Live noch nicht geprüft.**

**Eingebaut (HexaPush `4e5c812`):** `GOAL_RESERVE_M = 0.04` und `GOAL_MORE_STEPS = 3` in `robot/planner/command_stack.py`, feste Zahlen, kein Schalter. Sie gelten für **alle** Profile, auch wenn man mit `robot_v5` fährt; Ergebnisse von vor diesem Tag sind am Tor deshalb nicht direkt vergleichbar. Die Endfassung fährt 32 von 32 Kontrollfahrten genau wie die abgenommene.

### 14.13 `robot_v6` ist das Standardprofil (2027-01-02) [E: Thomas]

Thomas: „Ja, robot_v6 Standard werden.“ Laut agy wollte Thomas vorher die Reserve geprüft haben; das ist mit §14.12 geschehen. Grundlage sind die Abnahme im Bild-Simulator (§14.10) und die Live-Prüfung ohne groben Fehler (4 von 8, erwartet rund 5).

- Ab jetzt `--profile robot_v6`. Einen Standard, der still greift, gibt es weiter nicht: `robot/live_fsm.py` verlangt das Profil bei jedem Start.
- `bench/llm_sim.py` nimmt `robot_v6`, wenn nichts anderes verlangt wird. Abgeschlossene Versuche bleiben auf `robot_v5`.
- `robot_v5` bleibt zum Zurückschalten und für Wiederholungen liegen.
- **Offen:** Gelb wird in 20 bis 80 cm zu oft übersehen (§14.10); markierte Dosen werden nur in rund 4 von 10 Fahrten geschont.

### 14.14 Abnahme für ein Gelb-Netz vorbereitet (2027-01-02) [V: umgestellt] [E: agy, Auftrag] [O: Kandidat]

NetResearch trainiert einen Nachfolger für `v18c@1` + `b1@0` (`NetResearch/PLAN_YELLOW.md`). Besteht er die Regeln 1 bis 5 dort, folgt Regel 6: Karten-Nachspiel und Bild-Simulator. Dafür ist jetzt alles bereit:

- `bench/accept_encoder.py` fährt mit `robot_v6`, also auch mit der Reserve aus §14.12. Regeln und Zahlen bleiben wie in §14.5, ebenso die Szenen: Der Kandidat aus 6.1 kam nie bis dorthin. 16 der 200 Aufgaben liefen damals als Probe, ausgewählt wurde nichts.
- Die Vergleichswerte des heutigen Netzes fahren vorab. Der Kandidat muss mit demselben Stand von `robot/`, `sim/` und `profiles/` fahren, notfalls aus einem eingefrorenen Arbeitsordner.
- **Grenze:** Im Simulator stehen Dosenpaare selten am Tor. Die Abnahme kann zeigen, dass nichts schlechter wird, aber kaum, dass Gelb neben einer anderen Dose besser erkannt wird. Das zeigen nur die neuen Prüfbilder.
- **Vorhersage** für das heutige Netz: am Tor 78 % mit Gyro, 74 % ohne.
