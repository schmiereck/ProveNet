# 10 — Bare-Metal Hardware- & Code-Export: Freestanding C99 & Verilog-2001 (Exp. 23)

> **Vom formalen Beweis direkt auf Silizium & Mikrocontroller:** Da alle zertifizierten ProveNet-Gehirne ausschließlich mit totaler **16-Bit-Integer-Arithmetik** (ohne Fließkommazahlen, ohne dynamischen Speicher, ohne Multiplikation) auf **`3.0 B` bis `21.0 B`** aktivem ROM arbeiten, kompiliert [src/export.py](file:///C:/Users/thomas/Projekte/ProveNet/src/export.py) sowohl Single-Top-ROM (`opcode`) als auch Modulative Multi-ROM-Hierarchien (`modulative`) in **abhängigkeitsfreies C99** (`.c`) und **synthetisierbares Verilog-2001** (`.v` + selbstprüfende `_tb.v` Testbench).

![Exp 23 Hardware Export Benchmark](images/exp23_hw_export_benchmark.png)

---

## 1. Gesamtergebnisse: Bare-Metal C99 (`gcc -Os` / `-O2`) & FPGA-Ressourcen

Alle 4 formal bewiesenen (`PROVED`) ProveNet-Kernels wurden mit `C:\Strawberry\c\bin\gcc.exe` unter `-std=c99 -Wall -Wextra -Werror` warnungsfrei kompiliert, gegen Python `LayerStack` über **jeweils `1.000` Testvektoren** geprüft (`0/1000` Abweichungen) und per `size -A` (`gcc -Os`) sowie `QueryPerformanceCounter` (`200.000` Aufrufe bei `-O2`) direkt gegen zwei Bare-Metal C99 `FP32 tanh`-MLPs gemessen:

| Target (`exports/`) | Aktives ROM / Gewichte | Objekt-Flash (`-Os` `.text + .rdata`) | Aktive Opcodes / Mathe | x86-64 Latenz (`-O2`) | FPGA `FFs` / `~LUT4` | Verifikation |
| :--- | ---: | ---: | :--- | ---: | :---: | :--- |
| **`mis_16way_cegis`** | **`3.0 B`** (`2W`) | **`608 B`** (`400 + 208 B`) | `AND`, `OR` (0 DSP/FPU) | **`132.1 ns`** *(16 Lanes!)* | `76` / `~384` | **`0/1000` · `PROVED`** |
| **`cartpole_l2_mod_cegis`** | **`4.5 B`** (`3W [2,1]`) | **`880 B`** (`640 + 240 B`) | `SHR`, `ROR`, `SET_ONE` | `456.9 ns` | `328` / `~3136` | **`0/1000` · `PROVED`** |
| **`cartpole_l1_cert`** | **`9.0 B`** (`6W`) | **`592 B`** (`384 + 208 B`) | **nur `ADD`** (0 DSP/FPU) | `260.8 ns` *(3.8× < Deep-MLP)* | `168` / `~768` | **`0/1000` · `PROVED`** |
| **`topo_wave_cert` (`6×6`)** | **`21.0 B`** (`14W`) | **`1056 B`** (`496 + 560 B`) | `OR`, `COND_NZ`, `SELECT` | `3178.9 ns` *(36 Zellen)* | `756` / `~3672` | **`0/1000` · `PROVED`** |
| `Std-MLP 4-16-1` (FP32) | `388 B` (`97 params`) | `672 B` (`176 + 496 B` *+ `libm`*) | `float` MAC + `tanhf` | `120.0 ns` | — *(FPU/DSP)* | Black-Box |
| `Deep-MLP 4-32-32-1` | `4996 B` (`1249 params`) | **`5392 B`** (`288 + 5104 B` *+ `libm`*) | `float` MAC + `tanhf` | `986.7 ns` | — *(FPU/DSP)* | Black-Box |

---

## 2. Konkrete Einblicke in den generierten Code (`cartpole_l1_cert`)

Weil `export_to_c99` und `export_to_verilog` automatisch auf die tatsächlich genutzte Opcode-Teilmenge spezialisieren, enthält `exports/cartpole_l1_cert` ausschließlich eine einzelne **16-Bit-Addition (`ADD`)**:

### C99-Auszug ([`exports/cartpole_l1_cert.c`](file:///C:/Users/thomas/Projekte/ProveNet/exports/cartpole_l1_cert.c))
```c
#include <stdint.h>

static const uint16_t cartpole_l1_cert_rom[2][8] = {
    {0x214u, 0x504u, 0x204u, 0x104u, 0x004u, 0x204u, 0x000u, 0x000u},
    {0x000u, 0x000u, 0x000u, 0x000u, 0x000u, 0x000u, 0x000u, 0x000u}
};
```
In `<name>_exec_cell` wird per `switch (op)` genau ein einziger Zweig erzeugt (`case 4u: out_o = (uint16_t)((uint32_t)a + (uint32_t)b); break;`) — weder `libm` noch Hardware-Multiplizierer noch `malloc`.

### Verilog-2001-Auszug ([`exports/cartpole_l1_cert.v`](file:///C:/Users/thomas/Projekte/ProveNet/exports/cartpole_l1_cert.v))
```verilog
case (v_op)
    4'd4:  v_out_o = v_a + v_b;
    default: ;
endcase
```
Alle 8 (`cartpole_l1_cert`), 16 (`cartpole_l2_mod_cegis`) bzw. 36 Zellen (`topo_wave_cert`) arbeiten im FPGA **echt parallel in jedem Takt (`always @(posedge clk)`)** — bei `0` DSP-Blöcken und `0` Gleitkomma-Einheiten.

---

## 3. Ehrliche Einordnung: MCU/FPGA vs. x86-Desktop-FPU

1. **Flash & Abhängigkeiten:** `cartpole_l1_cert` braucht als komplettes Objekt nur **`592 B`** (`0.58 KiB`) inklusive aller Nachbartabellen und Schrittlogik — **kleiner als ein winziges `4-16-1`-MLP (`672 B` Objekt + mehrkilobyte-großes `libm`/`tanhf` auf FPU-losen Mikrocontrollern)** und **`9.1×` kleiner** als das robuste `Deep-MLP` (`5392 B`).
2. **CPU vs. Silizium:** Auf einer modernen x86-CPU mit harter FPU schlägt ein reines `4-16-1`-Matrix-MLP die sequenziell in Software durchlaufene `8`-Zellen-Schleife bei der Latenz (`120.0 ns` vs. `260.8 ns`), während `cartpole_l1_cert` gegenüber `Deep-MLP` (`986.7 ns`) **`3.8×` schneller** ist und **`mis_16way_cegis`** `16` parallele Graphen-Lanes in nur **`132.1 ns`** erledigt. Im **Verilog-FPGA** kehrt sich das Zell-Overhead-Verhältnis zusätzlich komplett um, weil alle Zellen parallel takten (`5–16` Takte gesamt).

---
*Export-Verzeichnis:* [`exports/`](file:///C:/Users/thomas/Projekte/ProveNet/exports) · *Reproduktion:* `.\.venv\Scripts\python.exe -u experiments/export_and_benchmark_hw.py` & `.\.venv\Scripts\python.exe experiments/plot_hw_export.py` · *Tests:* [tests/test_export.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_export.py)
