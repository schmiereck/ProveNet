# ProveNet

Minimale, Turing-vollständige und **100 % totale** (absturzfreie) hierarchische Zellular-Architektur in Python/NumPy mit thermodynamischer Selektion.

## Projektstruktur

```text
ProveNet/
├── wiki/
│   ├── SPEC.md             # Architekturspezifikation
│   ├── DECISIONS.md        # Verbindliche Implementierungsentscheidungen
│   ├── LAB_LOG.md          # Labor-Logbuch & Messergebnisse
│   ├── RESEARCH_LOG.md     # Reproduzierbares Forschungs-Log (Paper-Grundlage)
│   └── RESEARCH_ROADMAP.md # Forschungsrichtungen (A/B/C) & Prioritäten
├── src/
│   ├── topology.py      # Gitter-Geometrien (Ring1D, HexGrid2D)
│   ├── isa.py           # 12-Bit-Befehlssatz, Decoder, vektorisierte ALU
│   ├── stack.py         # Vertikale Kopplung L0..Lk, autonomer PC/MOD-Modus
│   └── env.py           # Konservative Realitäts-Ebene (Diffusion, Pumpen, Energy-Clocking)
├── tests/
│   ├── test_topology.py # Topologie-, Symmetrie- & Modulo-Tests
│   ├── test_isa.py      # Totalitäts-, Determinismus- & ALU-Tests
│   └── test_env.py      # Erhaltungssatz-, Clocking- & Kopplungs-Tests
└── experiments/
    └── baseline.py      # 2-Ebenen-Experiment (Ring1D(64) & HexGrid2D(16, 16))
```

## Setup & Ausführung

```powershell
# Virtuelle Umgebung (mit vorhandenem System-NumPy) anlegen & pytest installieren
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Tests ausführen
.\.venv\Scripts\python.exe -m pytest -v

# Baseline-Experiment starten
.\.venv\Scripts\python.exe experiments/baseline.py --epochs 10 --steps-per-epoch 100

# Kleine Beobachtungsexperimente starten
.\.venv\Scripts\python.exe experiments/observe_small.py

# Prio 1: Universen-Suche (homogenes ROM, Edge-of-Chaos)
.\.venv\Scripts\python.exe experiments/evolve_physics.py

# Prio 2 (Stufe 1): Zelluläre Rechenaufgaben (Parität, Kompression, Vorhersage, Subset-Sum)
.\.venv\Scripts\python.exe experiments/evolve_compute.py

# Leichtgewichtige Observer-GUI (Tkinter) starten
.\.venv\Scripts\python.exe -m src.gui
```
