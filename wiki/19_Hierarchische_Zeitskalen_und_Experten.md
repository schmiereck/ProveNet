# Architektur-Notiz 19 — Hierarchische Zeitskalen & Austauschbare Auftrags-Experten

**Perspektivische System-Architektur für `ProveNet` × `NetResearch` × `HexaPush` (Stand: 2026-12-07): Kritische Einordnung von *Hierarchical JEPA* (`arXiv:2610.06805`), Entkopplung unabhängiger Planungs-Zeitskalen über explizite Port-Verträge und Hot-Swapping von Auftrags-Experten ohne Nachtraining der unteren Schichten.**

---

## 1. Motivation & Kritische Einordnung von H-JEPA (`arXiv:2610.06805`)

Aktuelle Arbeiten zu hierarchischen Weltmodellen — insbesondere *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning* (Zhang, Terver, Rabbat, LeCun & Balestriero, `arXiv:2610.06805`) — adressieren ein Grundproblem flacher Weltmodelle, das wir auch in unseren eigenen Läufen (`hexa_world.py` / `hexa_search.py` in `NetResearch`) beobachtet haben:

1. **Der Zeitskalen-Konflikt in flachen Modellen:** Ein einzelner Latent-Raum mit festem `1`-Schritt-Takt kann nicht gleichzeitig schnelle, kontaktkritische Mikro-Geometrie (Beinphase, Schieber-Kante, `10 cm`-Maul vs. `22 cm`-Vorderbeine) und langsame Makro-Orientierung (*„Wo auf dem Tisch stehe ich relativ zu Tor B und den vier Dosen?“*) glatt abbilden.
2. **Was aus dem Hierarchie-Gedanken trägt:** Die Aufteilung in Ebenen mit **abnehmendem Zeithorizont und wachsender räumlicher Auflösung**, bei der höhere Ebenen keine Motorbefehle, sondern **Zwischenziele (Subgoals)** an die Ebene darunter übergeben. Das deckt sich direkt mit dem empirischen Befund aus `NetResearch` (`STAND.md`): *„Die langen Plateaus sind fehlende Zwischenziele. Verlangt eine Hilfsaufgabe die Zwischengröße als Ausgabe, verschwinden sie bei allen Architekturen.“*

### Vier Punkte, in denen wir bewusst *anders* bauen als H-JEPA

| Aspekt | H-JEPA (`arXiv:2610.06805`) | Unser Entwurf (`ProveNet` × `NetResearch` × `HexaPush`) | Warum entscheidend? |
| :--- | :--- | :--- | :--- |
| **Schicht-Kopplung & Training** | **End-to-End-Training** aller Ebenen gemeinsam (mit `SIGReg` + *Inverse Dynamics* gegen Slow-Feature-Collapse); opake Zwischen-Latents. | **Unabhängig trainierte Schichten** mit expliziten, geometrisch verankerten **Port-Verträgen** (Vorbild: Hoare-Verträge in [Exp. 28](15_Modulares_CEGIS_Synthese.md)). | Bei uns lässt sich jede Ebene einzeln trainieren, einfrieren, formal prüfen und oben ein **Experte austauschen**, ohne unten neu zu trainieren. |
| **Lokale Hindernisse („Subgoal im Baum“)** | Rein **Top-Down**: Grobe obere Ebene mittelt Kleindetails weg und kann Subgoals mitten in lokale Hindernisse legen (auf *Push-T* kaum Gewinn tiefer Hierarchien). | **Asymmetrisch (`Kompass - Veto`)**: Oben gibt nur einen breiten **Richtungskorridor** vor; unten hat $V_{\text{Nicht}}$ ([Notiz 18](18_Kompass_und_Veto_Architektur.md)) **Bottom-Up-Veto-Recht**. | Ein grober Fern-Planer muss lokale Bein-/Fremddosen-Kanten gar nicht kennen — das schnelle Veto hält die Spur lokal frei. |
| **Laufzeit-Kosten (Inference)** | Online-Trajektoriensuche (CEM / MPC-Sampling) auf mehreren Ebenen zur Laufzeit. | Weltmodell/Kontrafaktik (`mj_copyData`, `dream_value`) **offline beim Lernen**; zur Laufzeit **kompilierte Netze & bewiesene Multi-ROMs** (`L2_mod`/`L3_mod`) in Mikrosekunden. | Volle Echtzeitfähigkeit auf kleinem CPU-/Embedded-Budget (`RaspClaws`, Bare-Metal C99) ohne Suchbaum-Plateau. |
| **Wahrnehmung** | Passives Kamerabild wird als hinreichend angenommen. | **Active Vision**: Enges `~41°`-Sichtfeld auf schwenkbarem Kopf — *„Wo bin ich?“* steuert aktiv Blick-Aktionen (`LOOK_LEFT/RIGHT/HOME`). | Erst das Zusammenspiel aus aktivem Umschauen und egozentrischem Gedächtnis überbrückt Verdeckung. |

---

## 2. Vier-Ebenen-Architektur mit unabhängigen Zeitskalen (`E3 → E0`)

Entscheidend für die Austauschbarkeit ist, dass selbst die oberste Ebene noch einmal sauber zwischen **aufgabenunabhängigem Raumgedächtnis (`E3a`: *„Wo bin ich & wo stehen die Dinge?“*)** und **austauschbarem Auftrags-Experten (`E3b`: *„Was soll wohin?“*)** getrennt wird:

```mermaid
flowchart TD
    E3A["E3a: Raumgedaechtnis (10-60 s, aufgabenunabhaengig) - Egozentrische Karte aller Dosen, Tore & Ecken"]
    E3B["E3b: Austauschbarer Auftrags-Experte (10-60 s) - Waehlt aktuelles Objekt, Anfahrtsseite & Zielpunkt"]
    E2["E2: Annäherungs- & Blick-Planer (2-8 s, 3-8 Schritte) - Weicher Kompass L_Kompass(a) + aktive Kopfsteuerung"]
    E1["E1: Kurzhorizont-Veto V_Nicht (0.5-2 s, 1-3 Schritte) - Klassen- & aufgabeninvarianter Bein-/Freiraumschutz"]
    E0["E0: Reflex-Schild & Hardware-Adaption (0.2-1.0 s) - safety_v2.2 (PROVED) + FastLibrary Drift-Korrektur"]

    E3A -->|"Objektliste im Koerperrahmen (dx, dy, sigma)"| E3B
    E3B -->|"Subgoal-Vertrag: (dx_ziel, dy_ziel, modus, maul_freigabe)"| E2
    E2 -->|"Breite Kompass-Praeferenz L_Kompass[13]"| E1
    E1 -->|"- beta * V_Nicht[13] streicht Kollisionsspuren"| E0
    E1 -.->|"Bottom-Up: Korridor blockiert (Stuck)"| E2
    E2 -.->|"Aktiver Blick aktualisiert Landmarken"| E3A
```

### Die Ebenen und ihre unabhängigen Trainingsquellen

| Ebene | Zeithorizont | Aufgabe der Schicht | Unabhängiges Training & Verifikation |
| :--- | :--- | :--- | :--- |
| **`E3a` Raumgedächtnis** (*„Wo bin ich?“*) | `10–60 s` (über ganze Episode) | Schreibt aus seltenen `41°`-Blicken auf Tor A, Tor B und Dosen sowie den ausgeführten Gangschritten kontinuierlich die egozentrischen Koordinaten `(dx, dy, Unsicherheit)` aller Tischobjekte fort (`NetResearch` `layer_s_sp4` / `am4`). | **Aufgabenunabhängig** auf beliebigen Fahrspuren trainierbar — in Sim gegen MuJoCo-`gt_*`, auf echter Hardware direkt gegen das **Deckenkamera-Orakel (`overhead_v1`)**! |
| **`E3b` Auftrags-Experte** (*„Wo will ich hin?“*) | `10–60 s` (Phasen-/Objektwahl) | Liest nur die kompakte geometrische Karte aus `E3a` und setzt das nächste **Subgoal** (Zielvektor im Körperrahmen, gewünschter Anfahrtswinkel + Phasenmodus). | Winziger Zustandsraum → als kompakter **ProveNet-Multi-ROM-Automat (`L3_mod`)** beweisbar oder als Slot in der **`FastLibrary`** zur Laufzeit umschaltbar. |
| **`E2` Mittelhorizont & Blick** (*„Wie fahre/schaue ich das Subgoal an?“*) | `2–8 s` (`3–8` Schritte) | Übersetzt ein beliebiges geometrisches Subgoal `(dx_ziel, dy_ziel, unsicherheit, modus)` in aktive Blickschwenks (bei hoher Unsicherheit) bzw. einen breiten **Kompass-Fächer** $L_{\text{Kompass}}(a)$ (Fern-Kompass vs. Einfädeln vor das `10 cm`-Maul). | Einmal universell für *„erreiche/schiebe entlang Subgoal-Vektor“* trainiert und in `L2_mod` destilliert — **kennt keine spezifischen Spielregeln**. |
| **`E1` Kurzhorizont-Veto** (*„Nicht rammen!“*) | `0,5–2 s` (`1–3` Schritte) | Bewertet klassen- und aufgabenunabhängig, welche der `13` Aktionen in `1–3` Schritten zu Vorderbein- („Knöchel“), Rumpf-, Fremdobjekt- oder Bandenkollision führt ($V_{\text{Nicht}}[13]$). | Komplett ohne Auftragsbezug per kontrafaktischem `mj_copyData` + realen `overhead_v1`-Kollisions-Events gelernt; als `Ring1D(4)`-Verbotsmaske formal `PROVED`. |
| **`E0` Reflex-Schild & Gang-Kalibrierung** | `0,2–1,0 s` (`1` Schritt) | Harter Sicherheits-Schild (`safety_v2.2`: `wall_near`, `camera_stale`, `servo_limit`, `never_strafes`) + schnelle Motor-/Untergrund-Adaption (`FastLibrary` / `Residual Reuse`). | `100 %` formal bewiesen über alle Ports; Online-Adaption ohne Backprop und ohne Vergessen. |

---

## 3. Austauschbare Experten (`E3b`) ohne Nachtraining von `E0..E3a`

Weil `E0` (Schild), `E1` ($V_{\text{Nicht}}$), `E2` (Subgoal-Anfahrt & aktiver Blick) und `E3a` (Raumkarte) **keinerlei Wissen über das Spielziel** eingebaut haben, reduziert sich ein kompletter Aufgabenwechsel auf das **Umschalten des leichtgewichtigen `E3b`-Experten**:

1. **Experte A — *HexaPush-Standard („Zieldose `k` in Zieltor `g` + Heimkehr“)*:**
   - Wählt Dose `k` aus `E3a` → setzt Anfahrts-Subgoal hinter Dose `k` auf der Linie `Tor g ← Dose k` (`maul_freigabe = 1`) → schiebt auf `(±0.75, 0.0)` → `BACKWARD`-Freigabe → setzt Heimkehr-Subgoal `(0.0, 0.0)` (`maul_freigabe = 0`, sodass auch die abgelegte Zieldose von `E1` umfahren wird!).
2. **Experte B — *Aufräumen („Schiebe alle Dosen in die Ecken“)*:**
   - Sucht in `E3a` die nächste Dose `i`, die noch nicht nahe einer freien Ecke `(±0.65, ±0.32)` steht → setzt Anfahrts-Subgoal von innen nach außen hinter Dose `i` (`maul_freigabe = 1`) → schiebt bis in die Ecke → Rückzug (`maul_freigabe = 0`) → nächste Dose.
3. **Experte C — *Sammeln („Schiebe alle Dosen in die Tischmitte“)*:**
   - Sucht in `E3a` die Dose `i` mit dem größten Abstand zum Zentrum `(0, 0)` → setzt zuerst ein **Umfahrungs-Subgoal** auf die *Außenseite* von Dose `i` mit **`maul_freigabe = 0`** (damit der Roboter auf dem Weg nach außen keine anderen Dosen anstößt!) → sobald radial außen ausgerichtet, schaltet auf **`maul_freigabe = 1`** mit Schiebe-Subgoal Richtung `(0, 0)` bis Radius `< 20 cm` → löst mit `BACKWARD` und holt die nächste Außendose, ohne den bereits gesammelten Haufen in der Mitte umzuwerfen.

> [!IMPORTANT]
> **Die entscheidende Schnittstellen-Feinheit (`maul_freigabe` + `wand_schieben_ok`):**  
> Damit `E1` ($V_{\text{Nicht}}$) beim Experten-Wechsel **wirklich unverändert** bleiben kann, muss `E1` zwei Kontakte sauber trennen:
> - **Immer verboten (`maul_freigabe` egal):** Jeder Kontakt mit den **`22 cm`-Vorderbeinen („Knöcheln“)**, den Seiten, dem Heck oder einer freien Bande ohne Dose.
> - **Vom Experten schaltbar (`1–2` Steuerbits im Subgoal-Vertrag `E3b → E2/E1`):**
>   1. `maul_freigabe ∈ {0, 1}`: Darf aktuell ein Objekt mittig in den **`10 cm`-Schieber-Trichter** einlaufen (`1` beim gezielten Einfädeln/Schieben, `0` beim Umfahren und Heimkehren)?
>   2. `wand_schieben_ok ∈ {0, 1}`: Darf mit gefangener Dose (`can_in_pusher == 1`) bis an Bande/Tor/Ecke gedrückt werden (`1` bei Tor/Ecke, `0` beim Sammeln in der Tischmitte)?
>
> Mit genau diesen zwei Bits im Vertrag muss `E1` nicht einmal wissen, *welche* Dosenfarbe gerade Ziel oder Hindernis ist: Beim Umfahren (`maul_freigabe = 0`) hält `E1` Abstand zu **allen** Dosen; beim Zugreifen (`maul_freigabe = 1`) fädelt `E2` das gewünschte Objekt mittig ein, während `E1` weiterhin die Bein-Knöchel links/rechts schützt!

---

## 4. Einbettung in unseren bestehenden Fahrplan (`0 → A → B → C → D → E`)

Dieser Zielbauplan erfordert **keinen Richtungswechsel**, sondern wächst streng modular aus dem laufenden Plan ([SPEC v0.2.0 §6](file:///C:/Users/thomas/Projekte/HexaPush/spec/SPEC.md#L164-L173) und [Notiz 18](18_Kompass_und_Veto_Architektur.md)) heraus:

1. **Stufen `0 → A → B → C` *(aktuell aktiv)*:** Bauen und beweisen die unteren beiden tragenden Schichten **`E0 + E1` ($V_{\text{Nicht}}[13]$ inkl. Knöchelschutz)** und den weichen **`E2`-Kompass** über den versionierten Port `code_v1` / `h1` auf `sim_obstacle`.
2. **Stufe `D` *(Raumgedächtnis `E3a`)*:** Setzt über `code_v1` ein aufgabenunabhängiges egozentrisches Gedächtnismodul (`NetResearch` `layer_s_sp4`/`am4`), trainiert an MuJoCo-Trajektorien und echten `overhead_v1`-Episoden, das *gemerkte* statt nur *momentan sichtbare* Objektvektoren + Unsicherheit liefert.
3. **Stufe `E` *(Austauschbare Auftrags-Experten `E3b`)*:** Eingefrorene Schichten `E0 + E1 + E2 + E3a`; Demonstration des reinen Experten-Tauschs (`E3b`: *Dose-ins-Tor* $\leftrightarrow$ *Alle-in-die-Ecken* $\leftrightarrow$ *Alle-in-die-Mitte*) ohne jedes Nachtraining der Wahrnehmungs-, Veto- oder Motor-Schichten.
