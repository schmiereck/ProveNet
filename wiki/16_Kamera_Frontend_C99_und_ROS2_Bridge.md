# 16 — Real-Pixel Kamera-Frontend, Bare-Metal C99 Live-DLL, Laptop-Webcam Demo & ROS2 Hexapod-Bridge (Experiment 29)

> **Kernfrage:** Funktioniert unser in Experiment 28 rein durch CEGIS synthetisiertes, formal bewiesenes `2D`-Gehirn (`5/5 PROVED` Vision + `6.0 B` `2^30 PROVED` Motor-Servo) direkt auf **echten Pixel-Kamerabildern** (mit Blur, Rauschen, Helligkeitsgradienten und Störpixeln), läuft in **Echtzeit als kompilierte C99-DLL** auf der CPU und lässt sich sowohl mit der **Laptop-Webcam** als auch als **ROS2-Node** für einen Hexapod-Laufroboter betreiben?

![Experiment 29 Übersicht: Real-Pixel Frontend, C99 Live-DLL & ROS2 Hexapod](images/exp29_camera_servo.png)

---

## 1. Architektur: Vom echten Kamerapixel in das zertifizierte 16-Bit ProveNet

```text
[Laptop-Webcam / ROS2 sensor_msgs/Image (RGB/BGR/Mono)]
   │
   ▼  src/camera_frontend.py  (HexRetinaFrontend)
      1. Saliency-Extraktion (motion / bright / color_red / color_blue / color_green)
      2. Odd-r Hex-Voronoi-Retina (beliebige Bildauflösung -> 12x12 Zellen)
      3. Peak-Skeleton + erhaltene isolierte Ausreißer -> uint16 Sensorwörter
   │
   ▼  src/realtime_c99.py  (exports/hexapod_visual_servo_rt.c -> C99 DLL)
      • cegis_vis2d (67 Ticks auf 12x12 HexGrid2D, 5/5 PROVED)
      • Isolierte Störpixel werden durch den formal bewiesenen Filter ausgelöscht
      • Dead-Man-Safety: ohne gültigen Pose-Lock (bit15=0 oder ori<0) -> cmd = (0,0,0)
      • cegis_motor (4 Ticks, 6.0 B CEGIS-Servo, 2^30 PROVED)
   │
   ├──▶ src/webcam_servo_gui.py   (Live Laptop-Webcam + Virtueller 6-Bein Hexapod)
   └──▶ src/ros2_bridge.py        (ROS2 /camera/image_raw -> /hexapod/head_cmd Twist)
```

### Live-Tracking Animation (OOD Dark+Noise & Clutter, C99 DLL Echtzeit)

![Hexapod Real-Pixel Live-Tracking Demo](images/exp29_camera_servo_demo.gif)

---

## 2. Benchmark: 5 Real-Pixel Stör-Regimes (`160×120` RGB, `30` Episoden/Regime)

Wir vergleichen unsere **ProveNet CEGIS C99-Pipeline (`Peak-Skeleton`)** gegen eine **naive Schwellwert-Ablation (`Raw-Threshold`)** und ein auf `clean_rgb` ID-Quadranten `(0, 3)` auf der `12×12` Hex-Retina trainiertes **`VisionServoCNN` (`10.484` Parameter = `41.936 B`)**:

| Real-Pixel Regime | `ProveNet Peak-Skeleton` Capture (Final L1) | `ProveNet Raw-Threshold` Capture (Final L1) | `VisionServoCNN` (`41.9 KB`) Capture (Final L1) |
| :--- | :---: | :---: | :---: |
| **`clean_rgb` (ID Q0/Q3)** | **`100.0 %` (`0.00`, `Ori 100 %`)** | `60.0 %` (`1.61`) | `3.3 %` (`2.62`) |
| **`gauss_noise_blur` (`5×5`, $\sigma=24$)** | **`100.0 %` (`0.00`, `Ori 100 %`)** | `63.3 %` (`1.33`) | `3.3 %` (`3.41`) |
| **`low_contrast_grad` (`+65` Grad, `0.55×`)** | **`100.0 %` (`0.00`, `Ori 100 %`)** | `90.0 %` (`0.36`) | `0.0 %` (`3.83`) |
| **`clutter_distractors` (`5` Hotpixel, $\sigma=14$)** | **`100.0 %` (`0.00`, `Ori 100 %`)** | `80.0 %` (`0.42`) | `0.0 %` (`3.68`) |
| **`ood_quad_dark_noise` (OOD Q1/Q2, `0.45×`, Blur + `4` Hotpx)** | **`100.0 %` (`0.00`, `Ori 100 %`)** | `73.3 %` (`1.23`) | `0.0 %` (`6.57`) |

**Warum bricht `Raw-Threshold` bei `clean_rgb` ein, während `Peak-Skeleton` `100 %` hält?**
Ein bloßer Schwellwert auf Anti-Aliasing-Pixeln aktiviert oft dicke `2×N`-Blöcke oder zerreißt dünne Linien auf Nachbarknoten — der formal bewiesene `Hor_0/Diag/Hub`-Filter erfordert jedoch saubere `1`-Zell-dünne Achs-Skelette oder geschlossene `6`-Nachbar-Hubs. Das `Peak-Skeleton`-Frontend extrahiert genau diese topologischen Primitive, belässt isolierte Stör-Ausreißer im Bild und überlässt die formale Rauschauslöschung + Posen-/Motorberechnung dem bewiesenen ProveNet-C99-Kernel.

---

## 3. Bare-Metal C99 Live-DLL & ROS2-Bridge Ergebnisse

- **Kompilierte Echtzeit-DLL (`exports/hexapod_visual_servo_rt.c` via `gcc -O2 -shared -Werror`):**
  - **Bit-Exaktheit vs. NumPy `LayerStack`:** **`0 / 64` Abweichungen**
  - **Inferenz-Latenz (`12×12` Vision `67` Ticks + `3`-Achs Motor `4` Ticks):** **`172.8 µs / Frame`** (**`~5.788 FPS`** auf einem einzelnen CPU-Kern) gegenüber **`18.343,9 µs`** in Python/NumPy (**`106.2×` Speedup**).
  - **Flash/ROM-Größe (`gcc -Os`, `size -A`):** **`4.384 B` Gesamt-Flash** (`.text = 1.808 B`, `.rodata = 2.576 B`, `0 B` `.data`/`.bss`) — **`9.6×` kompakter** als die Parameter des CNN.
- **ROS2 Offline-Loopback & Dead-Man Safety (`src/ros2_bridge.py`):**
  - **`20 / 20`** korrekte Target-Locks & aktive `Twist`-Ausgabe (`angular_y`, `angular_z`) bei verrauschten Clutter-Frames.
  - **`10 / 10`** deterministische **`Dead-Man Safe-Stops`** (`Twist = 0.0`) bei reinen Rausch-/Leerbildern.

---

## 4. Schnellstart: Laptop-Webcam Live-Demo & ROS2

```powershell
# Interaktive Laptop-Webcam Demo (Motion / Lampe / Rot / Blau / Grün / Sim-Ziel)
.\.venv\Scripts\python.exe src\webcam_servo_gui.py

# Headless-Smoke oder simuliertes Ziel ohne Webcam
.\.venv\Scripts\python.exe src\webcam_servo_gui.py --demo-sim
```

Für den Hexapod-Roboter unter ROS2 stellt [src/ros2_bridge.py](file:///C:/Users/thomas/Projekte/ProveNet/src/ros2_bridge.py) `run_ros2_node(Ros2HexapodConfig(...))` bereit (Topics `/camera/image_raw` $\to$ `/hexapod/head_cmd` & `/provenet/latent_debug`).

---

## 5. Direkter Adeept RaspClaws Client (`TCP 10223` + `ZMQ 5555` ohne ROS2)

Für den echten Hexapod-Roboter unter Windows ist kein ROS2-Stack erforderlich: [src/raspclaws_client.py](file:///C:/Users/thomas/Projekte/ProveNet/src/raspclaws_client.py) spricht direkt den auf dem Raspberry Pi laufenden `GUIServer` über **TCP Port `10223`** (Steuerbefehle ohne abschließendes `\n` mit Pacing) und **ZMQ `PUB` Port `5555`** (Base64-kodierte JPEG-Bilder) an:

```python
from src.raspclaws_client import RaspClaws, RaspClawsServoController

with RaspClaws("192.168.2.126") as robot:
    robot.wakeup()
    robot.camera_resume()
    frame_bgr = robot.capture_bgr()
```

- **Eye-in-Hand Tracking (`RaspClawsServoController`):** Vergleicht die von `cegis_vis2d` dekodierte Ziel-Position `(target_r, target_c)` gegen das optische Kamera-Zentrum `(6, 6)` mittels des CEGIS `6.0 B` Motor-Servos und erzeugt ratenbegrenzte Schwenkbefehle (`lookUp`, `lookDown`, `lookLeft`, `lookRight`).
- **Dreistufige Sicherheit:** Startet standardmäßig im **`Dry-Run`** (`Servos ARMED` in der GUI explizit schaltbar), stoppt bei fehlender Ziel-Sperre per **Dead-Man Safe-Stop**, bietet einen **NOT-AUS (`DS`, `TS`, `servo_standby`)** und legt beim Schließen geweckte Servos automatisch wieder in `servo_standby`.
- **Live-GUI direkt am RaspClaws starten:**

```powershell
.\.venv\Scripts\python.exe src\webcam_servo_gui.py --raspclaws 192.168.2.126
```

---

## 6. Artefakte & Code-Referenzen

- [src/camera_frontend.py](file:///C:/Users/thomas/Projekte/ProveNet/src/camera_frontend.py) — `HexRetinaFrontend` (Voronoi Odd-r Retina, 5 Detektions-Modi, Real-Pixel Renderer)
- [src/realtime_c99.py](file:///C:/Users/thomas/Projekte/ProveNet/src/realtime_c99.py) & [exports/hexapod_visual_servo_rt.c](file:///C:/Users/thomas/Projekte/ProveNet/exports/hexapod_visual_servo_rt.c) — Echtzeit Bare-Metal C99 Shared Library (`provenet_servo_step`)
- [src/raspclaws_client.py](file:///C:/Users/thomas/Projekte/ProveNet/src/raspclaws_client.py) — Direkter `RaspClaws` TCP-10223/ZMQ-5555 Client & `RaspClawsServoController`
- [src/ros2_bridge.py](file:///C:/Users/thomas/Projekte/ProveNet/src/ros2_bridge.py) — `HexapodServoBridge` & `run_ros2_node` mit Dead-Man-Safety
- [src/webcam_servo_gui.py](file:///C:/Users/thomas/Projekte/ProveNet/src/webcam_servo_gui.py) — Laptop-Webcam & RaspClaws Live-GUI mit virtuellem 6-Bein Hexapod-Chassis
- [tests/test_camera_servo.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_camera_servo.py) (`5 passed`) & [tests/test_raspclaws_client.py](file:///C:/Users/thomas/Projekte/ProveNet/tests/test_raspclaws_client.py) (`4 passed`) — Automatisierte Tests
- [experiments/run_camera_servo.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/run_camera_servo.py) & [experiments/brains/exp29_camera_servo.json](file:///C:/Users/thomas/Projekte/ProveNet/experiments/brains/exp29_camera_servo.json) — Benchmark-Suite & Messdaten
- [experiments/plot_camera_servo.py](file:///C:/Users/thomas/Projekte/ProveNet/experiments/plot_camera_servo.py) — 4-Panel Grafik & Tracking-GIF
