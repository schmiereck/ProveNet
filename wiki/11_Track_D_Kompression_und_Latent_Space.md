# 11 — Track D: Algorithmische MDL-Kompression & Visueller Latent Space für Robotik (Exp. 24)

> **Vom Bitstrom-Prädiktor zum semantischen Kamera-Latent-Code:** Inspiriert durch die Äquivalenz von Next-Token-Vorhersage und Kompression untersucht **Experiment 24** ProveNet als **algorithmischen Kolmogorov-/MDL-Kompressor** (`Model_Bytes + zlib(Residuen)`) — sowohl auf 1D-Signalen als auch zur **semantischen Kompression ganzer Robotik-Kamerabilder (`64`–`144` Pixel $\to$ `16-Bit` Pose `(r, c)` + Orientierung)** in [src/compression_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/src/compression_tasks.py).

![Exp 24 Track D Kompression & Latent Space](images/exp24_compression_and_latent.png)

---

## 1. Teil 1: Algorithmische MDL-Kompression (Kolmogorov vs. Statistische Packer)

Verlustfreie Bewertung nach **Minimum Description Length** auf je `1024` ungesehenen Test-Samples (`seed=99`, vorhergesagt ab `t=2`, `Raw = 2044 B`):

| Methode | Modellgröße | `arx_chaotic` MDL | Faktor vs. Raw | `exact_match` | `pendulum_traj` MDL | `signed_mae` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw` (unkomprimiert) | `0 B` | `2044.0 B` | `1.0×` | — | `2044.0 B` | — |
| `zlib -9` | `0 B` | `2055.0 B` | `0.99×` | — | `1877.0 B` | — |
| `LZMA` | `0 B` | `2104.0 B` | `0.97×` | — | `1852.0 B` | — |
| `Delta + zlib` | `0 B` | `2055.0 B` | `0.99×` | — | **`1416.0 B`** | — |
| `MLP Predictor` (`FP32`) | `3200 B` / `260 B` | `5255.0 B` | `0.39×` | `0.000` | `1704.0 B` | `116.5` |
| `ProveNet-Evo` (`Ring1D(2)`) | `4.5 B` / `6.0 B` | `1710.5 B` | `1.19×` | `0.027` | `1477.0 B` | **`109.7`** |
| **`ProveNet-Cert` (`5W ARX`)** | **`7.5 B`** | **`30.5 B`** (`7.5+23.0`) | **`67.0×`** | **`1.000`** | — | **`0.0`** |

- Auf dem deterministischen nichtlinearen **ARX-Strom** ($x_{t+1} = (\text{rol}_{16}(x_t, 1) + x_t) \oplus x_{t-1}$) scheitern sowohl statistische Entropie-Packer (`zlib = 2055 B`, `LZMA = 2104 B`) als auch ein `3200 B`-MLP (`5255 B` MDL). Das **`7.5 B`-ROM** (`build_xorshift_cert_genome`) wird per `src/prove.py` (`tier1_aig_const`, `0.0000 s`) über alle $2^{32}$ Eingabepaare als bit-identisch **`PROVED`** und erreicht **`30.5 B` MDL (`67.0×`)**.
- Auf der glatten **Pendel-Trajektorie** schlägt ein frei evolviertes **`6.0 B`-ROM** (`1477.0 B`, `MAE = 109.7` LSBs) das `MLP` (`1704.0 B`), `zlib` und `LZMA` und liegt nur knapp hinter reinem `Delta+zlib` (`1416.0 B`). *(Ohne CEGIS fand reine Evolution auf dem ARX-Strom mit `160` Generationen nur eine Teil-Näherung `1710.5 B`.)*

---

## 2. Teil 2: Visuelle Semantik-Kompression für Robotik (`64`/`144 px` $\to$ `16-Bit` Latent Pose)

Aufgabe: Ein Hex-Kamerabild (`8×8 = 64 px` in Training, `12×12 = 144 px` Zero-Shot) zeigt ein Roboter-Zielobjekt einer von 4 Klassen (`Hor_0`, `Diag_60`, `Diag_120`, `Hex_Hub`) an beliebiger Koordinate `(r, c)` unter Störpixeln. Ziel ist die **Kompression in einen exakten 16-Bit-Latent-Code `(r, c, Orientierungsklasse)`** — getestet auf **ungesehenen Quadranten `Q1/Q2` (`OOD`)** und **`12×12` Zero-Shot** (Training nur auf sauberen `8×8` Frames in `Q0/Q3`!):

![Exp 24 Animierte Latent-Welle](images/exp24_latent_wave_demo.gif)

| Modell | Speicher | `ID Clean` (`Q0/Q3`) | `3-px Iso-Noise` | `3-px Raw-Noise` | **`Unseen Q1/Q2` (OOD)** | **`12×12` Zero-Shot** | Formale Sicherheit |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ProveNet L2_mod_latent_cert`** | **`133.5 B`** (`89W`) | **`1.0000`** | **`1.0000`** | **`0.7950`** | **`1.0000`** | **`0.9900`** | **`PROVED`** (`Thm-Lat-1..2`) |
| `VisionPoseCNN` (`Conv+Flat`) | `12.632 B` (`3158p`) | **`1.0000`** | `0.0100` | `0.0300` | `0.0000` | `N/A` (fix `8×8`) | Black-Box |
| `VisionPoseMLP` (`64->64->6`) | `18.200 B` (`4550p`) | **`1.0000`** | `0.1250` | `0.1100` | `0.0100` | `N/A` (fix `8×8`) | Black-Box |
| `ProveNet L1_hom_evo` *(nur Klasse)* | `24.0 B` (`16W`) | `0.4150` | `0.3950` | `0.4400` | `0.2350` | `0.2600` | Unzertifiziert |

### Wie das `133.5 B`-Multi-ROM die Szene in 32 Takten semantisch komprimiert
1. **`L0` (`pc 0..14`): Lokale 3-Achsen-Symmetrie-Detektion:** Prüft pro Zelle die 3 Hex-Gegenpaare `(N0,N3)`, `(N1,N4)`, `(N2,N5)`. Einzelne Rauschpixel und Balkenenden fallen sofort auf `0`.
2. **`L1` (`pc 5..19`): Modulative Attention (`SELECT(~o, o)`):** Sammelt die 3 Achs-Bits zu `orient << 1` (`EVEN`) und kippt **genau im Objektzentrum `(r, c)`** das Bit `0` auf `1` (`ODD`), um bei `t=19` exklusiv dort `L0 mod1 = OR(down, down)` zu triggern — alle `63`/`143` übrigen Zellen bleiben in `L0 mod0 = XOR(o, o)` und werden auf `0` gelöscht!
3. **Wellen-Flut (`pc 20..43`):** Die bereinigte Pose `(1<<15)|(r<<8)|(c<<4)|1` in `L0` und der Klassencode `orient << 1` in `L1` fluten lokal zur Readout-Zelle `(0, 0)`.
4. **Formale Beweise ([src/prove.py](file:///C:/Users/thomas/Projekte/ProveNet/src/prove.py)):** Über alle `2^8 = 256` Koordinaten `(r, c)` sind sowohl **`Thm-Lat-1` (Rauschunterdrückung = `PROVED`)** als auch **`Thm-Lat-2` für alle 4 Orientierungsklassen (`Hor_0`, `Diag_60`, `Diag_120`, `Hex_Hub` = `PROVED`)** in `0.0000 s` (`tier1_aig_const`) universell bewiesen.

---
*Reproduktion:* `.\.venv\Scripts\python.exe -u experiments/run_compression_and_latent.py` & `.\.venv\Scripts\python.exe experiments/plot_compression_and_latent.py` · *Tests:* [tests/test_compression_tasks.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_compression_tasks.py)
