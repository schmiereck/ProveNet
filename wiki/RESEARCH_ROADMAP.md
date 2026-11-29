# RESEARCH_ROADMAP.md – Forschungsrichtungen, Korrekturen & Prioritäten

Dieses Dokument entflechtet die verschiedenen Ideen aus dem Projektstart in **drei klar getrennte Forschungsrichtungen**, dokumentiert wichtige architektonische Fallstricke und legt eine priorisierte Experiment-Reihe fest, die zu den gemessenen Hardware-Grenzen dieses Rechners (~2,5 Mio. Zellen/s single-threaded, ~223 Bytes/Zelle) passt.

---

## 1. Saubere Trennung der drei Forschungsrichtungen

Im ursprünglichen Entwurf liefen mehrere Paradigmen ineinander. Auf derselben 12-Bit-ISA-Plattform sind **alle drei** sinnvoll, erfordern aber sauber getrennte Spielregeln:

### Richtung A – Zell-Gehirn (Embodied Agent / Aufgaben-Optimierung)
* **Idee:** Ein Zellnetz dient als Gehirn eines Agenten in einer externen Aufgabe (z. B. Labyrinth, Hindernis-Vermeidung, Chemotaxis, Signal-Klassifikation).
* **Schnittstelle:** Feste **Sensor-Zellen** erhalten externe Reize über `i_down` (z. B. Sichtstrahlen/Abstände); feste **Aktor-Zellen** liefern über `o` die Steuerbefehle (z. B. Bewegung/Drehung).
* **Selektion:** Äußere evolutionäre Schleife über ganze Agenten (Population von Gehirnen tritt gegeneinander an).
* **Wichtige Korrektur gegenüber dem aktuellen Kern:**
  1. **Keine horizontale ROM-Übernahme innerhalb eines Gehirns (`r_starve = 0`):** Wenn Sensor- oder Zwischenzellen ihre Nachbarn per Hunger überschreiben dürften, würden aktive Regionen spezialisierte Motor-Zellen zerstören.
  2. **Zwei spannende Varianten zum Vergleichen:**
     * *Heterogenes Gehirn* (`Memory[x]` pro Zelle -> jede Zelle kann ein anderes Unterprogramm lernen, ähnlich räumlich spezialisierten Kernen), vs.
     * *Homogenes Entwicklungs-Gehirn* (ein gemeinsames `Memory` für alle Zellen -> Spezialisierung entsteht rein durch Lage, Sensor-Input und Zustand).
  3. **Rolle von `R(x)` & Energy-Clocking:** Hier nicht als Verhungern, sondern als dynamische **Rechenzeit-Allokation („Attention“)** – aktive/wichtige Signalpfade ziehen Energie an und takten häufiger.

### Richtung B – Emergente Physik & Universen-Suche (Homogenes ROM)
* **Idee:** Alle Zellen einer Welt teilen sich **exakt dasselbe ROM** (`4 × 16` Befehle = `128 Bytes` „Naturgesetz“). Viele verschiedene Welten („Universen“) treten gegeneinander an, um herauszufinden, welche Regeln aus einer homogenen/verrauschten Energieverteilung stabile Strukturen, Wellen, Solitonen oder „Teilchen“ hervorbringen.
* **Wichtige Korrektur zur Energieerhaltung:**
  * Energieerhaltung sollte **nicht** durch Bestrafung/Tod bei Regelverletzung erzwungen werden – eine äußere Strafe auf beliebigen Outputs selektiert sofort triviale `NOP`-Universen, die gar nichts tun.
  * Stattdessen ist es genau richtig wie in `src/env.py`: Das physikalische Gesetz der **Massenerhaltung ist konstruktiv garantiert** (Outputs steuern Austausch-Flüsse, erzeugen oder vernichten aber keine Energie).
* **Wie misst man „interessante Universen“ (statt Urknall-Tod oder weißes Rauschen)?**
  Eine Kombination aus 4 automatisch messbaren **Edge-of-Chaos-Metriken**:
  1. **Räumliche Struktur (gegen Gleichverteilung / Wärmetod):** $\text{var}(R)$ bzw. $1 - H(R)/H_{\max}$ (es bilden sich lokale Energie-Konzentrationen/Peaks).
  2. **Zeitliche Aktivität (gegen Einfrieren / Kristallisation):** $\text{mean}_t(\lvert R(t) - R(t-1) \rvert) > \varepsilon$ und nicht-triviale Zustandswechsel in `L0`/`L1` (die Struktur lebt und bewegt sich).
  3. **Komplexität statt Chaos (gegen weißes Rauschen):** Komprimierbarkeit (`zlib`) der Raum-Zeit-Historie – periodische/tote Felder komprimieren extrem stark, reines Rauschen kaum; **emergente Teilchen und komplexe Dynamik liegen genau dazwischen** (mittlere Kompressionsrate / hohe strukturelle Entropie).
  4. **Perturbations-Empfindlichkeit („Damage Spreading“):** Eine winzige Störung an 1 Zelle breitet sich weder sofort ins Chaos aus noch stirbt sie sofort ab, sondern erzeugt lokalisierte Wechselwirkungen (kritisches Regime).

### Richtung C – Offenes Zell-Ökosystem (aktuell implementierter Modus)
* **Idee:** Eine einzige große Welt (`Tri 64x64` bis `256x256`), in der jede Zelle ein individuelles `Memory[x]` besitzt, Zellen um Energie konkurrieren, bei Hunger vom Nachbarn überschrieben werden (`r_starve > 0`) und mutieren (`mutation_rate`, `copy_mutation_rate`).
* **Korrektur der Erwartung:** In diesem Modus entsteht *kein* global kooperativer Computer (egoistische Energie-Sauger verdrängen Altruisten), sondern ein **künstliches Ökosystem** mit Wettrüsten, räumlichen Nischen, Parasitismus und zyklischer Verdrängung (Schere-Stein-Papier-Dynamiken).

---

## 2. Architektur-Hinweis für die 3D-FCC-Zukunft

* Die aktuelle 12-Bit-ISA adressiert Quellen über 3 Bit (`0 = o`, `1 = down`, `2..7 = N0..N5`), also maximal **6 Nachbarn**.
* Ein 3D-FCC-Gitter (kubisch-flächenzentriert) hat **12 direkte Nachbarn** (`N0..N11`).
* **Konsequenz für später:** Für natives 3D-FCC wird die ISA gezielt erweitert (z. B. 4-Bit-Quellfelder → 14-Bit-Befehlswort, oder 2×6-Nachbar-Ebenen-Routing), während alle 2D-Vorarbeiten auf dem aktuellen Odd-r-Dreiecksgitter direkt einer 3D-FCC-(111)-Schicht entsprechen.

---

## 3. Priorisierte Experiment-Roadmap (schnell spannend & messbar)

### Priorität 1 – Universen-Suche nach Solitonen & Teilchen (Richtung B)
* **Warum zuerst?** Extrem schnell und ressourcenschonend (~`128 Bytes` Genom, kleine Welten), liefert innerhalb von 1–2 Minuten messbare Ranglisten und visuell sofort faszinierende Muster in der GUI.
* **Experiment-Aufbau (`experiments/evolve_physics.py`):**
  * Population von `24–32` Welten auf `Ring1D(32)` und `Tri 8x8` über je `400–600` Takte.
  * Evaluierung über Edge-of-Chaos-Fitness (Lokalisierung + zeitliche Dynamik + `zlib`-Komplexität + Damage Spreading).
  * Evolutionäre Suche (Turnierselektion + Bit-Flip-/Punkt-Mutation auf dem gemeinsamen `128-Byte`-ROM) über `30–50` Generationen.
  * Export der Top-Genome als JSON und Direkt-Laden in `src/gui.py` (Ansicht auf `Tri 64x64` oder `Ring 64`-Kymograph).
* **Ressourcen:** `< 2 MiB` RAM, ca. `1–2 min` Laufzeit auf diesem PC.

### Priorität 2 – Mini-Labyrinth- / Chemotaxis-Agent mit Zell-Gehirn (Richtung A)
* **Warum als Zweites?** Direkter Nachweis, dass dieselbe 12-Bit-Zell-Architektur als lernfähiger Controller eine echte Umweltaufgabe lösen kann.
* **Experiment-Aufbau (`experiments/evolve_agent.py`):**
  * Kleine 2D-Arena (z. B. `16×16` mit Hindernissen + Ziel/Energiequelle).
  * Gehirn: `Tri 8x8` (`64` Zellen), `r_starve = 0` (kein Überschreiben von Neuronen), Sensor-Randzellen erhalten Ziel-/Wand-Abstände auf `i_down`, Aktor-Zellen steuern Vorwärts/Links/Rechts.
  * **Kontrollierter A/B-Vergleich:**
    1. Heterogenes `Memory[x]` vs. homogenes `Memory`,
    2. Mit Energy-Clocking (`Attention`) vs. ohne Energy-Clocking (`thresh -> 0` bzw. gleichmäßiger Takt).
* **Ressourcen:** `< 5 MiB` RAM, ca. `2–3 min` pro Evolutionslauf.

### Priorität 3 – Langzeit-Ökosystem & echte genetische Diversität (Richtung C)
* **Warum als Drittes?** Das Ökosystem läuft bereits; es fehlt die Messung, *was* nach `10.000–50.000` Takten auf `Tri 64x64` evolutionär wirklich passiert.
* **Erweiterung:**
  * Zählung **genetisch eindeutiger ROMs** (Hash über `Memory[x]`, nicht nur Abstammungs-Linie) und durchschnittliche Hamming-Distanz.
  * Separater Zähler für Hintergrund- vs. Kopier-Mutationen in `LayerStack` und `src/gui.py`.
* **Ressourcen:** `< 2 MiB` RAM, `15–80 s` auf `Tri 64x64`.

### Priorität 4 – 3D-FCC-Topologie & ISA-Erweiterung
* **Wann?** Erst nachdem in Prio 1 (2D-Teilchen) oder Prio 2 (2D-Zell-Gehirn) klare Design-Erkenntnisse vorliegen, damit die 12-Nachbar-ISA auf echten Befunden aufbaut.
