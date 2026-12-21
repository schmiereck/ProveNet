# Architektur-Notiz 19 — Hierarchische Zeitskalen & Austauschbare Auftrags-Experten

**Perspektivische & aktive System-Architektur für `ProveNet` × `NetResearch` × `HexaPush` (Stand: 2026-12-17, `SPEC v0.3.0`): Kritische Einordnung von *Hierarchical JEPA* (`arXiv:2610.06805`), Entkopplung unabhängiger Planungs-Zeitskalen über explizite Port-Verträge (`e3a_v1`, `subgoal_v1`) und Hot-Swapping von Auftrags-Experten ohne Nachtraining der unteren Schichten.**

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
    E3A["E3a: Raumgedaechtnis e3a_v1 (10-60 s, aufgabenunabhaengig) - Tischpose (3x3 Cov) & 4 Dosen (2x2 Cov)"]
    E3B["E3b: Austauschbarer Auftrags-Experte (10-60 s) - Liest E3aState + CaptureState, waehlt Subgoal"]
    E2["E2: Annaeherungs- & Blick-Planer (2-8 s, 3-8 Schritte) - Wegpunkt-Kompass + aktive Kopfsteuerung"]
    E1["E1: Kurzhorizont-Veto V_Nicht (0.5-2 s, 1-3 Schritte) - 22-cm-Bein-, Sweep- & Freiraumschutz"]
    E0["E0: Reflex-Schild & Hardware-Adaption (0.2-1.0 s) - safety_v2.8 (PROVED) + FastLibrary Drift-Korrektur"]

    E3A -->|"E3aState: pose_xy_yaw, cov_pose, cans_xy, cov_cans"| E3B
    E3B -->|"Subgoal subgoal_v1: (dx, dy, yaw, look, maul_freigabe, wand_ok)"| E2
    E2 -->|"Breite Kompass-Praeferenz L_Kompass[13]"| E1
    E1 -->|"Geometrisches / gelerntes V_Nicht[13] streicht Kollisionsspuren"| E0
    E1 -.->|"Bottom-Up: Korridor blockiert (stalled)"| E3B
    E2 -.->|"Aktiver Blick aktualisiert Tor- & Dosen-Landmarken"| E3A
```

### Die Ebenen und ihre unabhängigen Trainingsquellen

| Ebene | Zeithorizont | Aufgabe der Schicht | Unabhängiges Training & Verifikation |
| :--- | :--- | :--- | :--- |
| **`E3a` Raumgedächtnis** (*„Wo bin ich?“*) | `10–60 s` (über ganze Episode) | Schreibt aus `v17*`-Percepts (`pos`, `vis_logit`, `NDB=20` `dist_probs`), `MOTION_LIVE`-Odometrie und bekannten Tor-Orten `(-0.75, 0)` / `(+0.75, 0)` kontinuierlich Tischpose `(x, y, yaw, cov_pose[3,3])` sowie alle `4` Dosen `(x, y, cov[2,2], conf, age)` fort. | **Aufgabenunabhängig** im A/B zwischen explizitem Bayes-/Pose-Filter und rekurrentem `NetResearch`-Speicher auf zurückgehaltenen echten `overhead_v1`-Serien (`vh12–vh14`, `vt01–vt04`, `> 50.000` Frames gesamt) evaluiert! |
| **`E3b` Auftrags-Experte** (*„Wo will ich hin?“*) | `10–60 s` (Phasen-/Objektwahl) | Liest nur `E3aState` + `CaptureState` (inkl. Stimmenfenster, Creep & geometrischem Bandenabstand `front_rail_dist_m`) und setzt das nächste **`Subgoal`** (`subgoal_v1`). | Winziger Zustandsraum → modularer Python-/Multi-ROM-Automat (`L3_mod`) oder Slot in der **`FastLibrary`**, zur Laufzeit ohne Pixelbezug umschaltbar. |
| **`E2` Mittelhorizont & Blick** (*„Wie fahre/schaue ich das Subgoal an?“*) | `2–8 s` (`3–8` Schritte) | Übersetzt ein beliebiges `Subgoal` `(subgoal_body_xy, target_yaw_body_rad, look_target)` in aktive Blickschwenks (bei hoher Kovarianz) bzw. Gang-Präferenzen $L_{\text{Kompass}}(a)$. | Universell für *„blicke Landmarke an / fahre Subgoal-Vektor an“* ausgelegt — **kennt keine spezifischen Spielregeln oder `phase_tag`-Verzweigungen**. |
| **`E1` Kurzhorizont-Veto** (*„Nicht rammen!“*) | `0,5–2 s` (`1–3` Schritte) | Bewertet aufgabenunabhängig, welche der Bewegungsaktionen `1..6` mit `22 cm`-Vorderbeinen (`leg`), Dreh-Fegern (`sweep`) oder gesperrtem Schieber (`k != maul_freigabe`) kollidiert. | Geometrisches Freiraum-Veto aus `E3aState` im A/B gegen kontrafaktisches `V_Nicht[13]` (`mj_copyData` auf Encoder-Latent) in `sim_obstacle.py`; als `Ring1D`-Maske formal `PROVED`. |
| **`E0` Reflex-Schild & Gang-Kalibrierung** | `0,2–1,0 s` (`1` Schritt) | Harter Sicherheits-Schild (`safety_v2.8`: `wall_near`, `camera_stale`, zielfarbgeprüftes `can_in_pusher`, `servo_limit`, `never_strafes`). | `100 %` formal bewiesen über alle Ports; live in `vt1–vt4` mit `v17t` (`16/16` Einzelläufe) bewährt. |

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

## 4. Konkreter Schnittstellen-Vertrag (`SPEC v0.3.0`) & Aktiver Stufenplan (Stand 2026-12-17)

Nach dem stabilen Live-Durchbruch auf dem Einzel-Fang (`v17t` + `--range-head` + `safety_v2.8`: **`16/16` in `vt1–vt4`**) und dem fertigen Hindernis-Prüfstand [HexaPush/bench/sim_obstacle.py](file:///C:/Users/thomas/Projekte/HexaPush/bench/sim_obstacle.py) (`corridor`, `leg`, `rail`, `home_b`, `home_own`, `home_scatter`) ist der Vertrag in [HexaPush/spec/SPEC.md §7 (`SPEC v0.3.0`)](file:///C:/Users/thomas/Projekte/HexaPush/spec/SPEC.md#L180-L290) verbindlich ausformuliert:

1. **Stufe `D1` *(aktuell aktiv — `E3a` Onboard-Raumgedächtnis zuerst)*:**
   - **Warum `E3a` vor neuem Port-Zuschnitt kommt:** Mit über `50.000` echten `overhead_v1`-Schritten lässt sich `E3a` sofort ehrlich auf zurückgehaltenen Live-Serien (`vh12–vh14`, `vt01–vt04`, mit einheitlicher Maskierung von `NaN`-Verdeckungen und `GT_BAD_FROM`-Farbsprüngen) prüfen.
   - **Wichtige Modellierungs-Invarianten (`e3a_v1`):**
     - Anisotrope **`3×3`-Pose-Kovarianz** `(x, y, yaw)` und **`2×2`-Dosen-Kovarianz** mit kalibriertem farbabhängigem Peilungsrauschen (Gelb `8–10°`, R/G/B `6–8°`) sowie **starker Peilungs-Aufweitung im Nahfeld `r < 0.22 m`**, wo Einzelbild-Peilungen vor dem Schieber einbrechen und `MOTION_LIVE`-Odometrie führen muss.
     - **Strikte Ortsinvarianz:** Keine hart codierten Abwertungen bestimmter Tischkoordinaten (wie z. B. einer hellen Ecke), sondern ausschließlich physikalische Arena-Geometrie (Tore bei `(±0.75, 0.0)`, Tischrand `|x| <= 0.75 m, |y| <= 0.40 m` inkl. Parallaxe/Kovarianz, Mindestabstand zweier Dosen).
   - **Ehrlicher A/B-Vergleich:** Expliziter geometrischer Bayes-/Pose-Filter (`HexaPush`: `target_memory.py` + `tools/e3a_eval.py`) gegen gelerntes rekurrentes Raumgedächtnis (`NetResearch` Paket `N2` auf `E3aInput` inkl. `128-d`-Latent).
2. **Stufe `D2 / E` *(`E3b`-Subgoal-Experte + `E2/E1` ohne `--home-overhead`)*:**
   - `E3b` liest `E3aState` + `CaptureState` (inkl. Fensterstimmen, Creep und geometrischem Bandenabstand `front_rail_dist_m`) und steuert über `Subgoal` (`subgoal_v1`: `maul_freigabe ∈ {-1, 0..3}`, `wand_schieben_ok`) sowohl das Hinterfahren der Zieldose auf `Tor → Dose` als auch die **reine Onboard-Heimkehr nach `(0, 0)` ohne Deckenkamera** — gefolgt vom Experten-Wechsel (*Tor* $\leftrightarrow$ *Ecken* $\leftrightarrow$ *Mitte*).
3. **Stufen `B → C` *(Kontrafaktisches `V_Nicht[13]` & formale `Ring1D`-Kompilation)*:**
   - `NetResearch` Paket `N1` prüft in `sim_obstacle` (`corridor`, `leg`), wie viel bildbasiertes `V_Nicht[13]` auf dem Encoder-Latent über das geometrische `E3a`-Nahfeld-Veto hinaus im Bein-Totwinkel gewinnt; wirksame Signale werden als `Ring1D`-Verbotsmaske (`code_v1` / `h1`) in ProveNet formal bewiesen.

---

## 5. Ausbaustufe `F` (Stand 2026-12-21): Skripte → Trainierbare Planer-Skills (`E3a → RL-Push-Skill → E0`)

Nach erfolgreicher Umsetzung der Stufen `D1/D2` (live `vh8`/`vh9s` mit `v18c@1` + `H8all-s1`: **`4–10 cm`** Onboard-Lokalisierung, `2/4` Quer-Tisch-Lieferungen am Stück ohne Nutzereingriff, **69** saubere Live-Episoden auf dem Share; Details in [HexaPush/STAND.md](file:///C:/Users/thomas/Projekte/HexaPush/STAND.md)) zeigt sich, dass die handgetunten Planer-Skripte (`E3b/E2/E1`) unter realem Schlupf ein Plateau bei ~`35–45 %` (`push_cross` Sim) erreichen.

**Architektur-Entscheidung gegen Skript-Konflikte:** Damit ein trainiertes Netz nicht durch feste Nachbar-Skripte (`E3b`-Phasenwechsel oben oder `E1`-Sweep-Vetoes unten) ausgebremst wird, ersetzt der erste gelernte Baustein die gesamte **Fang-und-Schiebe-Schicht (`E3b_push + E2 + E1`) als zusammenhängender `RL-Push-Skill`** direkt zwischen **`E3a`** (`obs_v1`-Geometrievektor) und dem formal bewiesenen **`E0`-Schild (`safety_v2.8`)**:
- **Kein Pixel-RL-Engpass:** Training läuft schnell auf `HexaPushSim(render=False, contact_slip=True)` mit realistischem `E3a`-Rauschen und aktivem `E0`-Schild (**BC-Warmstart** vom `9c89abd`-Lehrer-Skript → **Lehrer abschalten** → **PPO-Feintuning**).
- **Austauschbarkeit bleibt erhalten:** Der Skill nimmt nur `(Zieldose k, Zielpunkt (gx, gy))` entgegen und lässt sich oben beliebig von Multi-Can- oder Spiel-Experten aufrufen.
- **Harte Abnahme:** Vor jedem Live-Einsatz geschlossener Pixel-A/B-Vergleich (`v18c@1` + `H8all-s1`, `n=120` in `sim_obstacle.py`) gegen die Skript-Baseline.

