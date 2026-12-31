# Roboter-Sprache: Konzept für Befehle und Rückmeldungen

Stand: 22.12.2026 · Projektinhaber: Thomas · Leser: Agent im Roboter-Projekt

## 0. Lesehilfe für den Agenten

Dieses Dokument beschreibt eine kleine, feste Sprache, mit der ein Mensch, eine LLM oder ein Planer-Netz einem Roboter Aufgaben gibt und von ihm Rückmeldung bekommt. Es ist ein **Konzept**, keine fertige Spezifikation. Das Modul aus Anhang A setzt Form und Geometrie um (lesen, prüfen, auflösen, Meldungen). Bewegung und Anbindung an den Roboter fehlen noch.

Jede wichtige Aussage trägt einen Status:

| Zeichen | Bedeutung | Was du damit tust |
|---|---|---|
| **[E]** | Von Thomas entschieden oder vorgegeben | Nicht ändern, ohne ihn zu fragen |
| **[V]** | Vorschlag aus der Konzeptphase, nicht ausdrücklich bestätigt | Als Standard verwenden, bei guten Gründen eine Änderung vorschlagen |
| **[O]** | Offen | Nicht selbst entscheiden, Thomas fragen (Liste in Abschnitt 14) |

**Sprache der Wörter [E, 2026-12-22]:** Text-Schnittstelle und Code sind englisch, der Erklärtext hier bleibt deutsch. Die Übersetzung steht in Abschnitt 5.

Dieses Dokument entstand ohne Kenntnis des Projektcodes. Der Abgleich mit dem Code und der Umsetzungsplan stehen in [Notiz 20](20_Roboter_Sprache_und_Auftragsebene.md). Prüfe trotzdem zuerst, was es dort schon gibt (Netze, Wahrnehmung, Verwaltung von Objekten und Positionen), und verwende es weiter, statt es neu zu bauen.

---

## 1. Ziel und Abgrenzung

**Ziel [E]:** gemeinsame „Wörter“ und eine möglichst starre Syntax, auf deren Ebene ein Mensch oder eine LLM noch sinnvoll und mit erträglichem Aufwand mit dem Roboter kommunizieren kann. Der Roboter soll damit Aufgaben und kleine Spiele erledigen, zum Beispiel:

- Rote Dose zum Tor A
- Grüne und gelbe Dose zum Tor B
- Blaue Dose in die Ecke links vom Tor A

**Anforderungen [E]:**

1. Die Sprache ist allgemein. Sie muss auch für einen Laufroboter in einem Raum mit Türen, Tischen und Stühlen oder für einen Roboterarm auf einer Werkbank passen.
2. Jeder Baustein hat einen festen Platz in der Grammatik, damit die Werte direkt als Eingänge eines kleinen Planer-Netzes dienen können.
3. Für „egal“ gibt es einen Platzhalter.
4. Jeder Platz wird als Vektor mit n Werten in einem Zustandsraum dargestellt. Neue Wörter werden dazutrainiert, ohne dass sich die Eingänge verschieben.
5. Aktionen werden nicht verknüpft. Sie laufen nacheinander.
6. Die Rückmeldung ist von den Befehlen getrennt.

**Nicht Teil der Sprache:**

- Der Übertragungsweg ist offen **[O]**: gesprochene Sprache, gezielte Eingabewerte oder direkte Vektoren eines gemeinsamen Latent-Space. Die Sprache muss mit allen dreien funktionieren.
- „alle“, „und“, „wenn“, „nicht“ gibt es nicht **[V]**. Wer den Befehl gibt (Mensch, LLM, Planer), zerlegt so etwas vorher in Einzelbefehle.
- Hindernissen weicht der Roboter selbst aus **[E]**. Das muss kein Befehl sagen.

---

## 2. Ausgangslage

**Tisch [E]:** Ein Tisch mit einer Bande ringsum. In der Mitte der beiden kurzen Banden liegt je ein Tor, Tor A und Tor B. Die Tore sind A5-Holzplatten mit aufgeklebtem Muster, sie haben kein Inneres. Auf dem Tisch stehen farbige Dosen (rot, grün, gelb, blau).

```
              kurze Bande
     Ecke ┌──────[ Tor A ]──────┐ Ecke
          │                     │
   lange  │                     │  lange
   Bande  │        Feld         │  Bande
          │                     │
          │                     │
     Ecke └──────[ Tor B ]──────┘ Ecke
              kurze Bande
```

**Roboter [E]:** Ein kleiner Hexapod-Laufroboter, der sich frei auf dem Tisch bewegt.

- Ein Schieber nimmt die Dose links und rechts auf und nimmt sie bei einer Drehung mit.
- Losgelassen wird die Dose durch Rückwärtsgehen.
- Eine Kamera sitzt auf einem Kopf, der links/rechts und hoch/runter schwenkt.
- Kleine Netze steuern ihn. Verbunden mit der Kamera-Wahrnehmung führen sie Aktionen aus und weichen Hindernissen selbständig aus.

**Folgen aus der Mechanik [V]:**

- Mit einer Dose im Greifer darf der Roboter nicht rückwärts gehen, sonst verliert er sie. Das muss die Bewegungsebene sicherstellen, nicht die Sprache.
- `RELEASE` heißt bei diesem Roboter: rückwärts gehen. Hinter ihm muss dafür Platz sein, sonst meldet er `unreachable`.

---

## 3. Grundidee

Es gibt zwei Bausteine:

- **Ding:** *Welcher* Gegenstand ist gemeint? (Klasse, Farbe, Merkmal, Teil, Auswahl)
- **Lage:** *Wo* ist etwas? (Beziehung, Distanz, Perspektive, Anker)

Dieselbe Lage-Struktur erfüllt drei Aufgaben:

| Aufgabe | Beispiel | Der Roboter … |
|---|---|---|
| Filter | die Dose **links neben der roten** | sucht ein vorhandenes Objekt |
| Ziel | bringe sie **links neben die rote** | berechnet einen Ort |
| Rückmeldung | sie steht **links neben der roten** | beschreibt, was er sieht |

Damit gilt auch: Ein Befehl ist erfüllt, wenn die Aussage wahr ist, die er herstellen soll. `TRANSPORT` der roten Dose zum Tor A ist fertig, wenn „rote Dose ist nah vor Tor A“ stimmt.

Die ursprüngliche Wortgruppe „Kontext“ entfällt dadurch **[V]**:

- „im Greifer“ ist eine normale Lage: `in` + `gripper`
- „Transport“ ist die Aktion `TRANSPORT`
- „Umfahre/Vermeide“ ist der eigene Platz-Block `Meide`

---

## 4. Grammatik

### 4.1 Aufbau in Spitzklammern

```
<Ding>    = < <Klasse> <Farbe> <Merkmal> <Teil> <Auswahl> >                  5 Plätze
<Lage>    = < <Beziehung> <Distanz> <Perspektive> <Ding> >                   8
<Objekt>  = < <Klasse> <Farbe> <Merkmal> <Teil> <Auswahl> <Lage> >          13
<Ziel>    = < <Beziehung> <Distanz> <Perspektive> <Objekt> <Ding> >         21

<Befehl>  = < <Aktion> <Objekt> <Ziel> <Meide> >                            40
<Aussage> = < <Prädikat> <Objekt> <Ziel> >                                  35
<Meldung> = < <Status> <Grund> <Aussage> >                                  37
```

- `<Meide>` ist ein `<Ding>`.
- Das `<Ding>` in der Lage und das `<Objekt>` im Ziel heißen **Anker**: Darauf bezieht sich die Beziehung.
- Das letzte `<Ding>` im Ziel ist der **zweite Anker**. Er wird nur für `between` gebraucht.

### 4.2 Schreibregeln

1. Jeder Platz wird immer geschrieben und enthält genau einen Wert.
2. `_` heißt „egal“ oder „keine Angabe“.
3. Ist ein ganzer Block egal, steht dafür ein einziges `_`. Es füllt alle Plätze des Blocks mit `_`.
4. `?` heißt „Roboter soll ausfüllen“ und ist nur in Aussagen erlaubt. Eine Aussage mit `?` ist eine Frage.
5. Beziehung und Anker stehen immer zusammen. Der Anker braucht mindestens eine Klasse.
6. `between` braucht zwei Anker und geht nur im Ziel, nicht im Filter.
7. Die Verschachtelung endet fest: Ein Objekt darf eine Lage haben, deren Anker aber keine weitere.

**Häufiger Fehler:** Der Anker im Ziel ist ein `<Objekt>` mit 6 Einträgen, der Anker in einer Lage ein `<Ding>` mit 5.

```
im Ziel:      <in_front_of near _ <goal _ A _ _ _> _>          Objekt: goal, Farbe, A, Teil, Auswahl, Lage
in der Lage:  <left_of _ _ <goal _ A _ _>>           Ding:   goal, Farbe, A, Teil, Auswahl
```

### 4.3 Formale Fassung (EBNF)

```ebnf
satz     = befehl | aussage | meldung ;
befehl   = "<" AKTION objekt ziel ding ">" ;
aussage  = "<" PRAEDIKAT objekt ziel ">" ;
meldung  = "<" STATUS GRUND (aussage | "_") ">" ;

objekt   = "_" | "?" | "<" KLASSE FARBE MERKMAL TEIL AUSWAHL lage ">" ;
ziel     = "_" | "?" | "<" BEZIEHUNG DISTANZ PERSPEKTIVE objekt ding ">" ;
lage     = "_" | "?" | "<" BEZIEHUNG DISTANZ PERSPEKTIVE ding ">" ;
ding     = "_" | "?" | "<" KLASSE FARBE MERKMAL TEIL AUSWAHL ">" ;

(* Jeder Platz in Großbuchstaben: ein Wort seines Typs, "_" oder "?".
   AKTION, PRAEDIKAT und STATUS müssen ein Wort sein.
   DISTANZ darf auch ein Maß sein: Zahl + "mm" | "cm" | "m". *)
```

Die Grammatik hat keine offene Rekursion. Jeder Satz lässt sich deshalb auf eine feste Zahl von Plätzen ausrollen.

### 4.4 Die 40 Plätze eines Befehls

| Block | Beziehung | Distanz | Perspektive | Klasse | Farbe | Merkmal | Teil | Auswahl |
|---|---|---|---|---|---|---|---|---|
| **Aktion** (Platz 1) | | | | | | | | |
| **Objekt** | | | | 2 | 3 | 4 | 5 | 6 |
| … liegt relativ zu | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
| **Ziel** | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 |
| … dessen Anker liegt relativ zu | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 |
| … zweiter Anker (`between`) | | | | 31 | 32 | 33 | 34 | 35 |
| **Meide** | | | | 36 | 37 | 38 | 39 | 40 |

Eine Aussage belegt Platz 1 mit dem Prädikat und Platz 2 bis 35 genau wie ein Befehl. In einer Meldung ist alles um zwei Plätze verschoben (1 = Status, 2 = Grund, ab 3 die Aussage).

---

## 5. Wortschatz

Die Wörter teilen sich in einen **Kern**, der für jedes Setup gilt, und ein **Profil**, das man austauscht. Die Grammatik bleibt dabei gleich.

### 5.1 Kern

| Typ | Wörter | Deutsch / Anmerkung |
|---|---|---|
| Aktion | `GO` `FACE` `LOOK` `GRAB` `TRANSPORT` `RELEASE` `STOP` `ORIENT` | laufen, ausrichten, schauen, greifen, transportieren, ablegen, stopp, orientieren (Abschnitt 7) |
| Klasse | `robot` `gripper` `nothing` | `robot` = Körpermittelpunkt, in Befehlen `you`, in Meldungen `me`; `gripper` = Mitte des Schiebers, auch `pusher`; `nothing` nur in Aussagen |
| Farbe | `red` `green` `yellow` `blue` | rot, grün, gelb, blau |
| Teil | `middle` `left_end` `right_end` `top` `bottom` | Mitte, linkes / rechtes Ende, oben, unten |
| Auswahl | `nearest` `farthest` | nächste, fernste; ohne Angabe muss es genau einen Treffer geben |
| Beziehung | `at` `in` `on` `under` `left_of` `right_of` `beside` `in_front_of` `behind` `between` | bei, in, auf, unter, links, rechts, neben, vor, hinter, zwischen |
| Distanz | `contact` `near` oder ein Maß wie `30cm` | Kontakt, nah (siehe 6.3) |
| Perspektive | `robot` `frontal` `map` | Roboter, frontal, Karte (siehe 6.1) |
| Prädikat | `IS` `LOOKS` `FACES` | ist (Ort), blickt (Kamera), zeigt (Körper) |
| Status | `DONE` `RUNNING` `FAILED` | fertig, läuft, Fehler |
| Grund | `not_found` `ambiguous` `unreachable` `precondition` `lost` `not_allowed` `pose_unknown` | nicht gefunden, mehrdeutig, unerreichbar, Vorbedingung, verloren, nicht erlaubt, eigene Position unbekannt |

### 5.2 Profile

| Profil | Klasse | Merkmal | Teil (zusätzlich) |
|---|---|---|---|
| `table` | can, goal, rail, corner, half, field (Dose, Tor, Bande, Ecke, Hälfte, Feld) | A, B, short, long | – |
| `room` | door, table, chair, wall, corner, room | open, closed, big, small | – |
| `workbench` | screw, hammer, box, table | M5, M6 | handle, head |

`room` und `workbench` sind Beispiele, die zeigen, dass die Grammatik übertragbar ist.

**Kurze und lange Banden [E]:** `short` und `long` unterscheiden die Banden. Ohne diese Angabe wäre „die Bande rechts von Tor B“ zweideutig: das kurze Stück direkt neben dem Tor oder die lange Seitenbande.

**Bandenstücke [V]:** Die Tore teilen jede kurze Bande in zwei Stücke. Es gibt also sechs: zwei lange und vier kurze. `middle` meint die Mitte des jeweiligen Stücks.

---

## 6. Bedeutung

Dieser Abschnitt ist für das Profil `table` umgesetzt, im **Auflöser** (siehe Abschnitt 12), der aus Wörtern konkrete Objekte und Koordinaten macht.

### 6.1 Perspektive: Wer schaut?

„Links“ und „rechts“ haben ohne Betrachter keine Bedeutung.

| Wort | Betrachter |
|---|---|
| `frontal` | steht vor dem Anker und schaut ihn an |
| `robot` | der Roboter an seiner Position beim Empfang des Befehls |
| `map` | feste Tischachsen: Blick von Tor B nach Tor A |

**Standard bei `_` [V]:**

- Anker mit Vorderseite (Tor, Tür, Bande): `frontal`
- Anker ohne Vorderseite (Dose, Tisch, Kiste): `robot`
- Anker `me` / `you` und `gripper`: die eigenen Achsen des Roboters

Ob eine Klasse eine Vorderseite hat, gehört als Eigenschaft ins Profil.

**Berechnung [V]:** Sei `f` der Einheitsvektor vom Betrachter zum Anker, in einem Koordinatensystem mit Drehsinn gegen den Uhrzeiger.

```
behind =  f
in_front_of    = -f                    (zwischen Betrachter und Anker)
left_of  =  f um +90° gedreht    (x, y) -> (-y,  x)
right_of =  f um -90° gedreht    (x, y) -> ( y, -x)

frontal: f = Richtung vom Feld senkrecht auf den Anker
map:   f = Richtung von Tor B nach Tor A

Sonderfall Anker "robot" und "gripper": h = Laufrichtung des Körpers
in_front_of = h,  behind = -h,  left_of = h um +90°,  right_of = h um -90°
```

**Prüffall:** Mit Tor A oben und Tor B unten wie in der Skizze ist „die lange Bande links von Tor A“ **dieselbe** Bande wie „die lange Bande rechts von Tor B“, nämlich die linke in der Skizze. Wer auf Tor B schaut, blickt nach unten, sein Rechts liegt also links im Bild. Dieser Fall ist ein automatischer Test.

### 6.2 Beziehungen

| Wort | Als Filter: wahr, wenn … | Als Ziel: Ort … |
|---|---|---|
| `at` | im Bereich der Distanz, Richtung egal | in dieser Distanz, Richtung frei wählbar |
| `left_of` `right_of` | auf dieser Seite der Blickachse | auf der Querachse durch den Anker |
| `beside` | eher seitlich als vor oder hinter dem Anker | die besser erreichbare der beiden Seiten |
| `in_front_of` `behind` | auf dieser Seite der Querachse | auf der Blickachse |
| `in` | innerhalb des Ankers | innerhalb des Ankers |
| `on` `under` | darüber mit Kontakt, darunter | entsprechend |
| `between` | nicht als Filter erlaubt | Mittelpunkt zwischen beiden Ankern |

Links/rechts und vor/hinter sind als **Seiten** definiert, nicht als enge Winkelbereiche **[V]**. Grund: Die Mitte einer langen Bande liegt von Tor B aus gesehen eher vorne als seitlich. Mit einem 45°-Bereich würde sie nicht als „rechts“ gelten. Bei Dosen begrenzt der Standard `near` die Treffer (6.3), den Rest löst 6.4 auf.

Für `in` braucht jede passende Klasse einen Bereich im Profil: `corner`, `half`, `field`, `gripper`, `box`. **In der Ecke [E]** heißt zwischen den beiden Banden: Zielpunkt ist die Dose an beiden Banden, erfüllt bis 5 cm Abstand zu jeder Bande **[V]**. Das Tor hat keinen Bereich: `in` + `goal` lehnt der Auflöser ab, richtig ist `in_front_of near` **[E]**.

### 6.3 Distanz

| Wort | Zielpunkt | Gilt bis | |
|---|---|---|---|
| `contact` | 0 cm | 3 cm | berührt |
| `near` | 10 cm | 20 cm | |
| `near` am Tor **[E]** | 5 cm | 10 cm | |
| Maß, z. B. `30cm` | 30 cm | ± 5 cm | |

`mittel` und `fern` sind gestrichen **[E, 2026-12-22]**: Sie lassen sich nicht sinnvoll festlegen, wer mehr Abstand braucht, nennt ein Maß. Die Werte ohne [E] sind Vorschläge **[V]**.

Regeln **[V]**:

- Gemessen wird von Rand zu Rand, damit `contact` 0 ergibt.
- Filter, Zielprüfung und Rückmeldung benutzen dieselbe Regel.
- Ohne Angabe gilt `near` **[E, 2026-12-22]**: „links von der roten Dose“ heißt „nah links von der roten Dose“. Ausnahme **[V]**: Bei festen Orten gibt es keine Grenze, dort zählt der Ort, der dem Anker am nächsten liegt („Ecke links von Tor A“, „Mitte der Bande links von Tor B“).
- „Direkt“ im Sinn von „berührt“ heißt `contact`. Ein eigenes Wort `direct` gibt es nicht, weil es leicht mit `near` verwechselt wird.
- Mit Anker `me` / `you` ist die Distanz ein Weg: `in_front_of 30cm you` heißt „30 cm vorwärts“.

### 6.4 Mehrere Treffer: nachfragen [E, 2026-12-22]

Passen mehrere Dinge, handelt der Roboter nicht. Er schickt **eine Meldung je Kandidat**, und der Absender wiederholt den Befehl genauer:

```
→ <GRAB <can _ _ _ _ _> _ _>
← <FAILED ambiguous <IS <can red _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _>>>
← <FAILED ambiguous <IS <can blue _ _ _ _> <in _ _ <corner _ _ _ _ <left_of _ _ <goal _ B _ _>>> _>>>
→ <GRAB <can blue _ _ _ _> _ _>
```

Der Roboter muss sich dafür kein Gespräch merken, jeder Befehl ist vollständig.

| Auswahl | Verhalten |
|---|---|
| `_` | genau ein Treffer, sonst nachfragen |
| `nearest` / `farthest` | nächster / fernster vom Roboter aus; bei Gleichstand nachfragen |

- **Knappe Fälle zählen als möglicher Treffer.** Liegt eine Dose innerhalb der Kartengenauigkeit an der Grenze, fragt der Roboter lieber nach.
- **Feste Orte mit Lage sind eindeutig [V]:** Gemeint ist der Ort, der dem Anker am nächsten liegt. „Ecke links von Tor A“ ist die Ecke am Tor A, „Hälfte vor Tor B“ die Hälfte am Tor B. Ohne Lage („in die Ecke“) fragt der Roboter nach.
- `eindeutig` entfällt als Wort, weil es jetzt der Normalfall ist.

### 6.5 Referenzen genau einmal auflösen [V]

Alle Beschreibungen werden **beim Empfang** des Befehls in konkrete Objekte und Orte übersetzt. Danach verfolgt der Roboter diese Objekte weiter und wertet die Wörter nicht neu aus.

Sonst passiert Folgendes: „Die Dose links neben der roten“ gilt aus Sicht des Roboters. Läuft er um die rote Dose herum, liegt plötzlich eine andere Dose links, und er wechselt mitten in der Aktion das Ziel.

### 6.6 Meide

Hindernissen weicht der Roboter ohnehin aus. `Meide` ist für Dinge, von denen er zusätzlich Abstand halten soll, zum Beispiel eine Dose, die nicht verschoben werden darf. Der Block hat bewusst keine eigene Lage, damit es bei 40 Plätzen bleibt **[V]**.

---

## 7. Aktionen

`GRAB`, `TRANSPORT` und `RELEASE` sind getrennte Aktionen **[E]**. `FACE`, `LOOK` und `STOP` kamen als Vorschlag dazu **[V]**, weil sich Körper und Kopf getrennt bewegen und ein Abbruch möglich sein muss.

| Aktion | Objekt | Ziel | Vorbedingung | Danach wahr |
|---|---|---|---|---|
| `GO` | nur `you` oder `gripper` | Pflicht | Greifer leer, sonst `precondition` | Roboter (oder Greifer) ist am Ziel |
| `FACE` | verboten | Pflicht | – | Körper zeigt zum Ziel |
| `LOOK` | verboten | Pflicht | – | Kamera blickt zum Ziel |
| `GRAB` | Pflicht | verboten | Greifer leer | Objekt ist im Greifer |
| `TRANSPORT` | optional | Pflicht | Objekt im Greifer | Objekt ist am Ziel und noch im Greifer |
| `RELEASE` | optional | verboten | Objekt im Greifer | Greifer ist leer |
| `STOP` | verboten | verboten | – | Roboter steht |
| `ORIENT` | verboten | verboten | – | Roboter kennt seinen Ort und seine Richtung und meldet beides |

- **Wessen Ort beschreibt das Ziel?** Bei `GO` den des Roboters (`_` = Körpermittelpunkt, `gripper` = Schieber), bei `TRANSPORT` den des Objekts.
- **Objekt bei `TRANSPORT` und `RELEASE`:** `_` heißt „was im Greifer ist“. Ist es angegeben, dient es als Kontrolle. Hält der Roboter etwas anderes, meldet er `FAILED precondition`.
- **Laufen mit Dose** heißt `TRANSPORT` **[E]**. `FACE` ist mit Dose erlaubt **[V]**.
- **`GRAB` darf das Ziel des nächsten Befehls als Hinweis kennen [E]**, um die Dose passend anzufahren. Der Hinweis steht außerhalb der 40 Plätze und darf fehlen.
- **Kleinbefehle** (`FACE`, `LOOK`, Wege relativ zu `you`) dürfen Greifen und Transportieren nicht nachbauen. Davor gibt sie nur ein Mensch, danach sind sie frei **[E]**. Regeln in [Notiz 20, Abschnitt 5](20_Roboter_Sprache_und_Auftragsebene.md).
- **`STOP`** wirkt sofort und bricht die laufende Aktion ab. Alle anderen Befehle warten, bis die laufende Aktion beendet ist.

### Erfolgskontrolle

Aus jedem Befehl folgt eine Aussage, die am Ende wahr sein muss:

| Befehl | Prüfaussage |
|---|---|
| `GRAB` X | X `IS` in gripper |
| `TRANSPORT` X Z | X `IS` Z |
| `RELEASE` | nothing `IS` in gripper |
| `GO` Z | me `IS` Z (mit Objekt `gripper`: gripper `IS` Z) |
| `LOOK` Z | me `LOOKS` Z |
| `FACE` Z | me `FACES` Z |

Der Auflöser prüft diese Aussage **geometrisch**. Ein reiner Wortvergleich mit einer frei formulierten Rückmeldung reicht nicht, weil sich derselbe Ort verschieden beschreiben lässt. Ein Vergleich Platz für Platz ist nur sinnvoll, wenn der Roboter in denselben Worten antwortet, in denen gefragt wurde.

---

## 8. Beispiele

Alle Beispiele in diesem Dokument wurden mit dem Parser aus Anhang A geprüft.

### 8.1 Befehle, Profil `table`

**Greife die Dose nahe links neben der roten Dose.**
```
<GRAB <can _ _ _ _ <left_of near _ <can red _ _ _>>> _ _>
```
1=GRAB, 2=can, 7=left_of, 8=near, 10=can, 11=red

**Transportiere die rote Dose in die Mitte der langen Bande rechts von Tor B.**
```
<TRANSPORT <can red _ _ _ _> <at contact _ <rail _ long middle _ <right_of _ _ <goal _ B _ _>>> _> _>
```
1=TRANSPORT, 2=can, 3=red, 15=at, 16=contact, 18=rail, 20=long, 21=middle, 23=right_of, 26=goal, 28=B

**Transportiere die blaue Dose in die Ecke links vom Tor A.**
```
<TRANSPORT <can blue _ _ _ _> <in _ _ <corner _ _ _ _ <left_of _ _ <goal _ A _ _>>> _> _>
```
1=TRANSPORT, 2=can, 3=blue, 15=in, 18=corner, 23=left_of, 26=goal, 28=A

**Laufe zwischen die grüne und die rote Dose und meide die blaue.**
```
<GO _ <between _ _ <can green _ _ _ _> <can red _ _ _>> <can blue _ _ _>>
```
1=GO, 15=between, 18=can, 19=green, 31=can, 32=red, 36=can, 37=blue

**Laufe 30 cm vorwärts.**
```
<GO _ <in_front_of 30cm _ <you _ _ _ _ _> _> _>
```
1=GO, 15=in_front_of, 16=30cm, 18=me (`you` wird intern closed `me`)

**Laufe so, dass der Greifer 5 cm vor der blauen Dose ist.**
```
<GO <gripper _ _ _ _ _> <in_front_of 5cm _ <can blue _ _ _ _> _> _>
```
1=GO, 2=gripper, 15=in_front_of, 16=5cm, 18=can, 19=blue

**Schaue zu Tor B.**
```
<LOOK _ <at _ _ <goal _ B _ _ _> _> _>
```
1=LOOK, 15=at, 18=goal, 20=B

**Drehe dich zur Mitte der kurzen Bande links von Tor A.**
```
<FACE _ <at _ _ <rail _ short middle _ <left_of _ _ <goal _ A _ _>>> _> _>
```
1=FACE, 15=at, 18=rail, 20=short, 21=middle, 23=left_of, 26=goal, 28=A

**Halt.**
```
<STOP _ _ _>
```

### 8.2 Andere Setups

**Raum: Laufe vor die offene Tür hinter dem Tisch.**
```
<GO _ <in_front_of near _ <door _ open _ _ <behind _ _ <table _ _ _ _>>> _> _>
```

**Raum: Laufe zwischen den großen Tisch und den roten Stuhl, meide den blauen Stuhl.**
```
<GO _ <between _ _ <table _ big _ _ _> <chair red _ _ _>> <chair blue _ _ _>>
```

**Werkbank: Greife den Hammer neben der roten Kiste am Griff.**
```
<GRAB <hammer _ _ handle _ <beside _ _ <box red _ _ _>>> _ _>
```

**Werkbank: Transportiere die M6-Schraube in die blaue Kiste.**
```
<TRANSPORT <screw _ M6 _ _ _> <in _ _ <box blue _ _ _ _> _> _>
```

### 8.3 Spiel als Abfolge: „Rote Dose zum Tor A“

`→` ist der Befehl, `←` die Meldung des Roboters.

```
→ <GRAB <can red _ _ _ _> _ _>
← <DONE _ <IS <can red _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>>

→ <TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>
← <DONE _ <IS <can red _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _>>>

→ <RELEASE _ _ _>
← <DONE _ <IS <nothing _ _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>>
```

„Grüne und gelbe Dose zum Tor B“ wird zu zwei solchen Abfolgen, also sechs Befehlen.

### 8.4 Fehlerfall

```
→ <TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>
← <FAILED lost <IS <can red _ _ _ _> <behind near _ <me _ _ _ _ _> _>>>
→ <GRAB <can red _ _ _ _> _ _>
```

Der Roboter meldet, was passiert ist und wo die Dose jetzt steht. Was daraus folgt, entscheidet der Auftraggeber (Mensch, LLM oder Planer).

### 8.5 Ungültige Sätze

| Satz | Warum abgelehnt |
|---|---|
| `<GRAB _ _ _>` | Objekt fehlt |
| `<GRAB <can red> _ _>` | Plätze fehlen |
| `<GRAB <can long _ _ _ _> _ _>` | `long` ist ein Merkmal und steht auf dem Farb-Platz |
| `<GO <can red _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _> _>` | `GO` erlaubt als Objekt nur `you` oder `gripper` |
| `<GO _ <between _ _ <can red _ _ _ _> _> _>` | zweiter Anker fehlt |
| `<GRAB <can ? _ _ _ _> _ _>` | `?` nur in Aussagen |
| `<GRAB <nothing _ _ _ _ _> _ _>` | `nothing` nur in Aussagen |
| `<GRAB <can _ _ _ _ <left_of near _ _>> _ _>` | Beziehung ohne Anker |

---

## 9. Rückmeldung

Die Rückmeldung ist ein eigener Satztyp **[E]**, nutzt aber dieselben Bausteine **[V]**.

### 9.1 Aussagen

| Bedeutung | Satz |
|---|---|
| Dose im Greifer | `<IS <can _ _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>` |
| Greifer ist leer | `<IS <nothing _ _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>` |
| Ich schaue Richtung Mitte der langen Bande links von Tor A | `<LOOKS <me _ _ _ _ _> <at _ _ <rail _ long middle _ <left_of _ _ <goal _ A _ _>>> _>>` |
| Ich bin in der Mitte der Raumhälfte vor Tor B | `<IS <me _ _ _ _ _> <at _ _ <half _ _ middle _ <in_front_of _ _ <goal _ B _ _>>> _>>` |
| Ich stehe zwischen grüner und roter Dose | `<IS <me _ _ _ _ _> <between _ _ <can green _ _ _ _> <can red _ _ _>>>` |
| Mein Körper zeigt zu Tor B | `<FACES <me _ _ _ _ _> <at _ _ <goal _ B _ _ _> _>>` |

### 9.2 Fragen

| Frage | Satz |
|---|---|
| Wo bist du? | `<IS <me _ _ _ _ _> ?>` |
| Wohin schaust du? | `<LOOKS <me _ _ _ _ _> ?>` |
| Was hast du im Greifer? | `<IS ? <in _ _ <gripper _ _ _ _ _> _>>` |
| Welche Farbe hat die Dose im Greifer? | `<IS <can ? _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>` |
| Wo ist die rote Dose? | `<IS <can red _ _ _ _> ?>` |

Die Antwort ist dieselbe Aussage mit ausgefüllten Plätzen.

### 9.3 Meldungen zu Aktionen

| Status | Wann |
|---|---|
| `RUNNING` | Befehl angenommen, Objekt aufgelöst. Die Aussage nennt das gewählte Objekt. |
| `DONE` | Prüfaussage aus Abschnitt 7 ist wahr |
| `FAILED` | Aktion nicht möglich oder abgebrochen, mit Grund |

| Grund | Bedeutung |
|---|---|
| `not_found` | kein Objekt passt zur Beschreibung |
| `ambiguous` | mehrere passen, eine Meldung je Kandidat (siehe 6.4) |
| `unreachable` | Ziel oder Objekt nicht zugänglich |
| `precondition` | zum Beispiel `RELEASE` ohne Dose im Greifer |
| `lost` | Objekt ging unterwegs verloren |
| `not_allowed` | Kleinbefehl von LLM oder Planer, obwohl noch gegriffen oder transportiert wird |
| `pose_unknown` | Der Roboter weiß nicht mehr, wo er ist. Von außen hilft eine `pose`, sonst `ORIENT` |

Meldungen kommen nach jeder Aktion von selbst und außerdem auf Anfrage **[E, 2026-12-31]**.

### 9.4 Eine gute Beschreibung wählen [V]

Für „Wo bist du?“ gibt es viele richtige Antworten. Vorschlag für die Reihenfolge:

1. In einem benannten Bereich (`in` ecke) oder `in_front_of near` am Tor
2. `between` zwei nahen Objekten
3. Relativ zum nächsten festen Anker (tor, bande, ecke)
4. Relativ zur nächsten Dose
5. Sonst: die Hälfte des Felds

Feste Anker sind besser als Dosen, weil sich Dosen bewegen.

### 9.5 Den Roboter fragen und suchen lassen [E: Thomas, 2026-12-31]

**Vorgabe [E, Thomas]:** Will das LLM wissen, wie die Umgebung aussieht, fragt es den Roboter, was er gerade sieht und wie seine Karte aussieht. Die Deckenkamera ist nur Messwerkzeug. Erweiterungen der Sprache sind dafür erlaubt.

**Zwei neue Wörter, keine neuen Plätze:**

| Wort | Raum | Bedeutung |
|---|---|---|
| `SEEN` | Prädikat | „sehe ich gerade“. `IS` heißt weiter „steht so auf meiner Karte“ und kann veraltet sein |
| `SEARCH` | Aktion | sich umsehen, bis das Objekt gesehen wurde. Braucht ein Objekt, hat kein Ziel |

**Fragen.** Der Roboter antwortet sofort. Er bewegt sich dafür nicht, und die Befehlsfolge bleibt, wie sie ist.

| Frage | Satz | heute |
|---|---|---|
| Wo steht die rote Dose? (Karte) | `<IS <can red _ _ _ _> ?>` | wird beantwortet |
| Siehst du die rote Dose gerade, und wo? | `<SEEN <can red _ _ _ _> ?>` | neu |
| Was siehst du gerade? | `<SEEN <can ? _ _ _ _> ?>` | neu |
| Welche Dosen kennst du, und wo stehen sie? | `<IS <can ? _ _ _ _> ?>` | Satz gültig, Antwort fehlt |
| Welche Dose steht an Tor A? | `<IS <can ? _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _>>` | Satz gültig, Antwort fehlt |
| Wie weit bist du von der roten Dose weg? | `<IS <me _ _ _ _ _> <at ? _ <can red _ _ _ _> _>>` | Satz gültig, Antwort fehlt |

**Antworten:**
- Je Treffer eine Aussage, in der die `?` ausgefüllt sind.
- Kein Treffer ist auch eine Antwort, nie eine leere: `<FAILED not_found <IS <can green _ _ _ _> _>>`, also „kenne ich nicht“.
- Kennt der Roboter seinen eigenen Ort nicht, antwortet er auf Ortsfragen mit `pose_unknown` statt mit einer geratenen Stelle.

**Suchen:**

| Befehl | Satz | fertig, wenn |
|---|---|---|
| Suche die rote Dose | `<SEARCH <can red _ _ _ _> _ _>` | Rot gesehen: `<DONE _ <SEEN <can red _ _ _ _> <…>>>`, die Meldung sagt gleich, wo |
| Suche alle Dosen | `<SEARCH <can _ _ _ _ _> _ _>` | einmal ganz umgesehen, je gesehener Dose eine Aussage |
| Suche eine Dose vor Tor A (später) | `<SEARCH <can _ _ _ _ <in_front_of _ _ <goal _ A _ _>>> _ _>` | wie oben, nur dort |

- Nicht gefunden: `FAILED not_found`. Mit Dose im Greifer: `precondition`, weil sie beim Drehen verloren gehen könnte.
- Gemeldet werden alle Dosen, die er **während dieser Suche** gesehen hat, nicht nur die im letzten Bild (Hinweis von antigravity). In der Antwort auf eine Frage heißt `SEEN` dagegen: jetzt im Bild.
- `SEARCH` ist kein Kleinbefehl. Es ist die Umschau, die `GRAB` schon benutzt: auf der Stelle drehen, höchstens eine ganze Umdrehung (nach dem Gyro) oder 45 Schritte. Eine Dose gilt erst als gesehen, wenn sie in zwei Bildern war. Es greift nichts, kann beim Drehen aber eine sehr nahe Dose streifen.
- `ORIENT` bleibt daneben: `ORIENT` klärt „wo bin ich“, `SEARCH` klärt „wo ist die Dose“.
- Zum Suchen durch den Raum fahren gehört nicht dazu. Das wäre ein eigener, späterer Schritt.

**Beispiel:**

```
Mensch:   Is the red can already at goal A? If not, bring it there.
LLM:      <SEARCH <can red _ _ _ _> _ _>
Roboter:  <DONE _ <SEEN <can red _ _ _ _> <in _ _ <half _ _ _ _ <in_front_of _ _ <goal _ B _ _>>> _>>>
LLM:      <GRAB <can red _ _ _ _> _ _>
          <TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>
```

**Weggelassen:** Zeitangaben wie „vor 40 Schritten gesehen“. Dafür bräuchte es einen neuen Platz in jeder Aussage. `SEEN` und `IS` trennen das Wichtigste: gerade gesehen oder nur erinnert.

**Geprüft (antigravity, 2026-12-31):** einverstanden, auch ohne Altersangabe und mit `precondition` bei Dose im Greifer.

**Entschieden [E: Thomas, 2026-12-31]:** beide Wörter. Der Roboter meldet sich nach jeder Aktion von selbst und antwortet außerdem auf Fragen. Annahme dabei: Das LLM hat eine Sitzung und kann den Verlauf verfolgen.

---

## 10. Darstellung als Vektoren

### 10.1 Aufbau

Jeder Platz ist ein Vektor mit n Werten **[E]**. Ein Befehl hat damit immer 40 × n Werte, bei n = 8 also 320 Eingänge, egal wie groß der Wortschatz ist.

```
Platz 1   Aktion    GRAB     → [ 0.21 -0.44 ... ]    Raum "Aktion"
Platz 2   Klasse    can      → [ ...            ]    Raum "Klasse"
Platz 3   Farbe     red      → [ ...            ]    Raum "Farbe"
Platz 4   Merkmal   _        → [ 0 0 0 0 0 0 0 0 ]   egal
...
Platz 11  Farbe     red      → derselbe Vektor wie auf Platz 3
```

### 10.2 Ein Raum je Typ [V]

Thomas' Idee war ein eigener Zustandsraum je Position. Der Vorschlag ist, Positionen gleichen Typs denselben Raum teilen zu lassen. „orange“ muss dann einmal gelernt werden statt sechsmal. Welche Rolle ein Wort spielt, erkennt das Netz am Platz.

| Raum | Plätze im Befehl |
|---|---|
| Aktion | 1 |
| Klasse | 2, 10, 18, 26, 31, 36 |
| Farbe | 3, 11, 19, 27, 32, 37 |
| Merkmal | 4, 12, 20, 28, 33, 38 |
| Teil | 5, 13, 21, 29, 34, 39 |
| Auswahl | 6, 14, 22, 30, 35, 40 |
| Beziehung | 7, 15, 23 |
| Distanz | 8, 16, 24 |
| Perspektive | 9, 17, 25 |

Für Rückmeldungen kommen die Räume Prädikat, Status und Grund dazu.

### 10.3 Regeln [V]

- **Egal ist der Nullvektor.** Alle Wörter haben Länge 1. So trägt „egal“ in Ähnlichkeitsvergleichen (Skalarprodukt) nichts bei.
- **`?` ist ein eigener Vektor** in jedem Raum, damit auch Fragen kodierbar sind.
- **Distanz ist eine stetige Skala.** Wörter und Maße liegen im selben Raum. `11cm` ist fast dasselbe wie `near`. Es braucht keinen eigenen Zahlen-Eingang.
- **Zurück zu Wörtern:** je Platz das Wort mit dem größten Skalarprodukt. Ist der Vektor kürzer als 0,5, gilt er als „egal“. Ein Maß wird dabei zum nächstliegenden Distanz-Wort, die genaue Zahl geht verloren.
- **Startwerte:** Der Code verteilt die Vektoren nur gut im Raum. Bedeutung bekommen sie erst durch das Training.

### 10.4 Drei gleichwertige Formen

```
Text      <GRAB <can red _ _ _ _> _ _>                Mensch, LLM, Protokoll
Plätze    {"action": "GRAB", "object.class": "can", "object.color": "red", ...}
Matrix    40 × n                                      Netz
```

Damit bleibt der Übertragungsweg offen, wie gefordert. Ein Netz kann auch direkt eine 40 × n Matrix liefern. `Codebook.decode()` macht sie für Menschen lesbar.

---

## 11. Neue Wörter

### 11.1 Ablauf

1. Wort im passenden Raum anlegen: `codebook.add("color", "orange")`. Größe der Eingabe und alle alten Vektoren bleiben gleich.
2. Netz und alle alten Vektoren einfrieren. Nur den neuen Vektor trainieren und dabei auf Länge 1 halten.
3. **Alte Wörter erneut testen**, und zwar in Szenen, in denen auch die neuen Dinge vorkommen.
4. Reicht das nicht, das Netz mit alten und neuen Beispielen gemischt weitertrainieren.

Die Vektoren gehören zum trainierten Netz. Sie müssen zusammen mit seinen Gewichten gespeichert und versioniert werden. Eine Speicherfunktion fehlt im Code.

### 11.2 Was der Kurztest ergab

Es gab einen kleinen simulierten Test mit je 6 Läufen. Das Netz war eingefroren, gelernt wurde nur der Vektor des neuen Worts.

| Neues Wort | Ergebnis bei n = 8 | Ergebnis bei n = 16 |
|---|---|---|
| Farbe | 99,9 % richtige Dose | 99,9 % |
| Beziehung (`behind`, bekannt waren drei andere Richtungen) | Zielpunkt im Mittel 3 % der Tischbreite daneben | 1,4 % |
| Aktion mit neuem Bewegungsmuster | klappt nicht: Fehler 0,54 bei Tischbreite 2 | 0,53 |

Zum Vergleich: Hatte das Netz die neue Aktion von Anfang an mitgelernt, lag der Fehler bei 0,01.

**Folgerung:** Neue Wörter für Dinge und Orte lassen sich dazulernen. Eine neue Aktion mit neuem Verhalten braucht weiteres Training des Netzes.

**Wahl von n**, Trefferquote für neue Farben (Zufall wären 25 %):

| n | mit 4 Farben vortrainiert | mit 8 | mit 24 |
|---|---|---|---|
| 2 | 81,4 % | 84,7 % | 67,4 % |
| 4 | 99,0 % | 92,3 % | 96,3 % |
| 8 | 99,9 % | 99,4 % | 100 % |
| 16 | 99,9 % | 99,9 % | 100 % |

Empfehlung **[V]**: n = 8 als Untergrenze, n = 16, wenn die Eingangsgröße nicht stört.

Die alten Farbwörter blieben bei n = 8 im Mittel zwischen 95,7 % und 99,9 %, im schlechtesten Lauf bei 87,3 %. Vorher waren es 100 %. Deshalb Schritt 3 oben.

**Aufbau der Farbaufgabe:** 4 Dosen je Szene. Ein Netz mit zwei verdeckten Schichten zu je 32 Neuronen (ReLU) bewertet jede Dose einzeln mit denselben Gewichten. Eingang sind der Wortvektor und der gemessene Farbton als (cos, sin) mit Rauschen 0,08. Die Dose mit der höchsten Bewertung gewinnt. Neue Farben waren Orange, Türkis und Violett.

**Aufbau von Beziehung und Aktion:** Ein Netz mit zwei verdeckten Schichten zu je 64 Neuronen bekommt den Wortvektor und die relative Position des Ziels und gibt einen Punkt oder eine Bewegung aus.

**Grenzen:** Das waren Spielzeugaufgaben mit fast idealen Messwerten, ohne Kamera und ohne Roboter. **Nicht getestet** sind verschachtelte Angaben wie „links neben der roten Dose“, mehrere belegte Blöcke zugleich und das Zusammenspiel aller 40 Plätze.

---

## 12. Einbau in das Projekt [V]

### 12.1 Ablauf

```
 Mensch / LLM / Planer
        │  Text, Plätze oder Matrix
        ▼
 ┌──────────────┐
 │ Parser       │  Form prüfen (Anhang A)
 └──────┬───────┘
        ▼
 ┌──────────────┐      ┌───────────────────────────┐
 │ Auflöser     │◄─────│ Wahrnehmung / Karte       │
 │              │      │ Objekte, Farben, Positionen│
 └──────┬───────┘      └───────────────────────────┘
        │  Aktion + konkrete Objekte und Orte (einmal festgelegt)
        ▼
 ┌──────────────┐
 │ kleine Netze │  Bewegung, Ausweichen
 └──────┬───────┘
        ▼
 ┌──────────────┐
 │ Prüfer       │  Prüfaussage wahr?  →  Meldung
 └──────────────┘
```

### 12.2 Ablauf eines Befehls

1. Satz lesen. Formfehler gehen sofort an den Absender zurück.
2. Vorbedingung prüfen, sonst `FAILED precondition`.
3. Objekt, Ziel und Meide auflösen, sonst `not_found`, `ambiguous` oder `unreachable`.
4. `RUNNING` mit dem gewählten Objekt melden.
5. Ausführen und die gewählten Objekte weiter verfolgen.
6. Prüfaussage auswerten, dann `DONE` oder `FAILED` melden.

### 12.3 Zwei Wege zum Planer-Netz

| | A: Netz bekommt die 40 × n Werte | B: Auflöser rechnet vorher |
|---|---|---|
| Eingang des Netzes | Befehl und wahrgenommene Objekte | Aktion, Abstand und Winkel zu Objekt, Ziel, Meide |
| Vorteil | passt zur Idee des gemeinsamen Latent-Space, unscharfe Begriffe möglich | nachvollziehbar, wenig Training |
| Nachteil | verschachtelte Angaben sind ungetestet | Bedeutung steckt in fest programmierten Regeln |

Thomas' Ziel ist Weg A **[E]**: Die Werte sollen als feste Eingänge ins Planer-Netz gehen. Der Auflöser lohnt sich trotzdem als erster Schritt **[V]**. Er liefert die richtigen Antworten für das Training von Weg A und einen Vergleichswert, an dem sich das Netz messen lässt.

Für Weg A bietet sich an, jedes wahrgenommene Objekt einzeln mit denselben Gewichten zu bewerten. So spielt die Anzahl der Dosen keine Rolle.

### 12.4 Baustein für die Anweisung an eine LLM

Nicht mit einer LLM erprobt, als Startpunkt gedacht:

```
You control a robot. Answer with one command per line only:
< action object target avoid >
object = < class color mark part selection place >
place  = < relation distance perspective < class color mark part selection > >
target = < relation distance perspective object anchor2 >
anchor2 and avoid = < class color mark part selection >
Write every slot. _ means any, also for a whole block.
Split tasks into single commands. Wait for the report after each command.
GRAB has an object only. GO has a target only.
FACE, LOOK and paths relative to "you" are not allowed for you.
TRANSPORT needs the object in the gripper and keeps it there. RELEASE lets go.
If the report is FAILED ambiguous, repeat the command more precisely.

Words: [insert the lists of the active profile]

Example "red can to goal A":
<GRAB <can red _ _ _ _> _ _>
<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>
<RELEASE _ _ _>
```

Fehlermeldungen des Parsers nennen den betroffenen Platz. Man kann sie der LLM direkt zurückgeben, damit sie den Satz korrigiert.

---

## 13. Vorschlag für die Umsetzung

| Schritt | Inhalt | Fertig, wenn |
|---|---|---|
| 1. Bestand | Was gibt es an Netzen, Wahrnehmung, Objekt- und Positionsverwaltung? Noch nichts ändern. | Zuordnung „Baustein der Sprache → vorhandenes Modul“ liegt Thomas vor, offene Fragen sind gestellt |
| 2. Sprache | Modul aus Anhang A übernehmen, Profil `table` anpassen | alle Beispiele aus Abschnitt 8 und 9 laufen als Tests, die ungültigen werden abgelehnt |
| 3. Auflöser | Abschnitt 6 auf simulierten Tischszenen, ohne Roboter | Prüffall aus 6.1 und die Fälle aus 6.4 bestehen |
| 4. Ausführung | Aktionen an vorhandene Netze anbinden, Meldungen erzeugen | „Rote Dose zum Tor A“ läuft samt Fehlerfall `lost` |
| 5. Vektoren | Räume im Trainings-Framework anlegen, Planer-Netz nach Weg A | Netz erreicht auf denselben Szenen annähernd die Trefferquote des Auflösers |
| 6. Übertragung | zweites Profil | neues Setup ohne Änderung an der Grammatik |

Hinweise:

- Das Modul aus Anhang A hat keine Abhängigkeiten. Das soll so bleiben, damit es auch auf dem Roboter läuft. Die Anbindung an ein Trainings-Framework gehört in ein eigenes Modul.
- Wörter, Platzanzahl und Reihenfolge sind die Schnittstelle. Änderungen daran machen trainierte Netze unbrauchbar und müssen mit Thomas abgesprochen werden.

---

## 14. Offene Fragen an Thomas

1. **Übertragungsweg:** entschieden 2026-12-22 **[E]**: zuerst Text.
2. **Zeitpunkt der Rückmeldung:** entschieden 2026-12-31 **[E]**: beides, nach jeder Aktion von selbst und auf Anfrage.
3. **`GO` mit Dose im Greifer:** entschieden **[E]**: Das ist `TRANSPORT`. `GO` meldet dann `precondition`.
4. **„Zum Tor“:** entschieden **[E]**: `in_front_of near`, Zielpunkt 5 cm, erfüllt bis 10 cm.
5. **Distanzen:** entschieden **[E]**: nur `near` und Maße, `mittel` und `fern` entfallen. `near` ist der Standard ohne Angabe. `contact` steht für „direkt“, also berührt.
6. **Mehrdeutigkeit:** entschieden **[E]**: nachfragen (Abschnitt 6.4).
7. **Kandidaten:** eine Meldung je Kandidat **[V]**.
8. **Wortsprache:** entschieden **[E]**: englisch, im Code und im Text.

---

## 15. Verworfene Varianten

Damit sie nicht erneut vorgeschlagen werden:

| Variante | Warum verworfen |
|---|---|
| Ein Eingang pro Wort (One-Hot) | Jedes neue Wort verschiebt oder vergrößert die Eingänge |
| 64 Plätze: Meide und zweiter Anker mit eigener Lage, `between` auch als Filter | Zu groß für den Nutzen. Folge: „Greife die Dose zwischen …“ ist nicht möglich |
| Farbe und Merkmal als eine Liste auf einem Platz | Widerspricht „genau ein Wert je Platz“ |
| `_` am Ende weglassen | Die Position eines Werts wäre nicht mehr eindeutig sichtbar |
| Verknüpfte Aktionen in einem Befehl | Nicht nötig, Fehler wären schwer zuzuordnen |
| Eigene Wortgruppe „Kontext“ | Aufgeteilt in Lage, Aktion und Meide |
| `TRANSPORT` schließt Greifen und Ablegen ein | Getrennt, damit ein Fehler klar einer Aktion gehört |

---

## Anhang A: Code

Der Code liegt seit 2026-12-22 als Modul in HexaPush: `robot/language/`, Tests in `tests/test_language.py`. Er ist die verbindliche Fassung von Wortschatz und Grammatik; bei Abweichungen gilt das Modul.

```python
from robot.language.grammar import parse, render
from robot.language.describe import receive

values = parse("<GRAB <can red _ _ _ _> _ _>")       # {"action": "GRAB", "object.class": "can", ...}, 40 Plätze
order, reports = receive("<GRAB <can red _ _ _ _> _ _>", world, origin="llm")
```
