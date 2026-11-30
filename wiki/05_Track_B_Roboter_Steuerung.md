# 05 — Track B: Formal zertifizierte Roboter-Steuerung (CartPole vs. Neuronale Netze)

[<- Zurück zur Wiki-Startseite](Home.md) | [RESEARCH_LOG.md (Exp. 18)](RESEARCH_LOG.md#21-experiment-18--track-b-formal-zertifizierte-mini-roboter-steuerung-cartpole-vs-neuronale-netze--tier-25-robdd)

> **Hauptergebnis:** Eine **6-Befehl (`9.0 B` aktiv / `24 B` ROM)** ProveNet-Regel (`L1_hom_cert`) überlebt **96 %** schwerer Out-of-Distribution-Störungen (`2.2×` Pendelmasse, `1.5×` Stablänge, `±12 N` Windböen, Sollwertsprünge) gegenüber **41 %** beim **555× größeren** Deep-MLP `4-32-32-1` (`4996 B`) — und ist für alle $2^{40} \approx 1.1 \times 10^{12}$ Eingangskombinationen formal bewiesen (`PROVED`).

---

## 1. Live-Duell & Interaktive Simulation

![CartPole OOD-Duell: ProveNet L1_hom_cert vs. Std-MLP](images/exp18_cartpole_duel.gif)

Interaktive Tkinter-GUI mit ID/OOD-Stresstest, manuellen `±12 N`-Windstößen, Sollwert-Slider und Side-by-Side-Duellmodus ([src/control_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/control_gui.py)):
```powershell
.\.venv\Scripts\python.exe src/control_gui.py
```

---

## 2. Quantitativer Benchmark (`100` ID- + `100` OOD-Episoden à `400` Schritte)

### Aufgabe 1: `cartpole_full` (4 Sensoren $e_x, \dot{x}, \theta, \dot{\theta}$ auf `HexGrid2D(4, 2)`)

| Modell | Größe (aktiv / ROM) | ID-Score (Full Surv) | OOD-Score (Full Surv) | Verifikation (`src/prove.py`) |
| :--- | ---: | ---: | ---: | :--- |
| **`ProveNet L1_hom_cert` (6W)** | **9.0 B** *(24 B ROM)* | `0.9781` (`100%`) | **`0.9005` (`96%`)** | **`PROVED` Thm 1–3 (`tier2_5_robdd`, `0.16 s`)** |
| `ProveNet L1_hom` (5W, evo) | 7.5 B *(24 B ROM)* | `0.9872` (`100%`) | `0.8427` (`63%`) | `REFUTED` Thm 1–2 (`0.0014 s`, `int16` Bug) |
| `ProveNet L1_het` (7W) | 10.5 B *(192 B ROM)* | `0.5905` (`33%`) | `0.1945` (`0%`) | — |
| `ProveNet L2_hom` (3W) | 4.5 B | `0.0581` (`0%`) | `0.0598` (`0%`) | — |
| `LQR (linear)` | 16 B | `0.9681` (`100%`) | `0.1501` (`0%`) | nicht im ISA |
| `Tiny-MLP 4-4-1` | 100 B | `0.9904` (`100%`) | `0.1704` (`0%`) | Black-Box |
| `Std-MLP 4-16-1` | 388 B | `0.9903` (`100%`) | `0.4191` (`13%`) | Black-Box |
| `Deep-MLP 4-32-32-1` | 4996 B | `0.9899` (`100%`) | `0.6755` (`41%`) | Black-Box |

![Pareto-Effizienz: Modellgröße vs. OOD-Score & Überlebensrate](images/exp18_pareto_efficiency.png)

### Aufgabe 2: `cartpole_blind_vel` (Nur 2 Positionssensoren $e_x, \theta$, Zustandsgedächtnis)

| Modell | Größe | ID-Score (Full Surv) | OOD-Score (Full Surv) | Ehrlicher Befund |
| :--- | ---: | ---: | ---: | :--- |
| `Elman-RNN 2-8-1` | 388 B | **`0.9500` (`92%`)** | **`0.4992` (`6%`)** | Glatte Rekurrenz integriert $d\theta/dt$ & $dx/dt$ |
| `FF-MLP 2-16-1 (blind)` | 260 B | `0.7300` (`68%`) | `0.2628` (`3%`) | Gedächtnislos (kann Geschwindigkeit nicht schätzen) |
| `ProveNet L1_hom_state` (12W) | 18.0 B | `0.5715` (`31%`) | `0.1662` (`0%`) | Diskrete `int16`-ISA ohne gebrochene IIR-Koeffizienten im Nachteil |
| `ProveNet L1_het_state` (46W) | 69.0 B | `0.5394` (`28%`) | `0.1459` (`1%`) | ValScore Peak `0.6766` |

---

## 3. Evolution -> Formaler Bug-Fund (`0.0014 s`) -> Zertifizierte Reparatur

![OOD-Trajektorienduell: Eliminierung des t=5.5s-Überlaufs](images/exp18_trajectory_duel.png)

![Sicherheits-Phasenporträt: Evolution, Overflow-Bug und ROBDD-Zertifikat](images/exp18_safety_phase_portrait.png)

1. **Bug-Fund in `0.0014 s`:** Das frei evolvierte `L1_hom` (`5W = 7.5 B`) nutzte `ROL(down, ~N3)` (`×16`), wodurch bei großen Kippwinkeln `int16`-Wraparound entstand (`cex(511, 511, 1279, 1279) -> -15.00 N`, Crash bei `t = 5.5 s` in der Stressepisode!).
2. **Überlaufsichere Reparatur `L1_hom_cert` (`6W = 9.0 B` aktiv):** `mod0: pc0=ADD(down, N0), pc1=ADD(o, N3), pc2=ADD(o, N0), pc3=ADD(o, down), pc4=ADD(o, o), pc5=ADD(o, N0)` berechnet exakt $o_2^{(6)} = 2 e_x + 2 \dot{x} + 8 \theta + 8 \dot{\theta}$ (Worst Case `29,564 < 32,767`, `MAE_OOD = 0.967`) und wird durch den **Tier-2.5 ROBDD-Solver** in **`0.16 s`** auf Theorem 1–3 formal **`PROVED`**.
