"""Direkter TCP/ZMQ-Client für den Adeept RaspClaws Hexapod (ohne ROS2) + Eye-in-Hand ProveNet-Controller."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import socket
import threading
import time
from typing import Any

import cv2
import numpy as np
import zmq

from src.camera_frontend import HexRetinaConfig, HexRetinaFrontend
from src.realtime_c99 import RealtimeProveNetEngine


# ---------------------------------------------------------------------------
# Exakte Protokoll-Konstanten aus Adeept_RaspClaws/protocol.py
# (GUIServer prüft exakt auf diese Strings OHNE abschließendes '\n'!)
# ---------------------------------------------------------------------------
CMD_FORWARD = "forward"
CMD_BACKWARD = "backward"
CMD_DIRECTION_STOP = "DS"
CMD_LEFT = "left"
CMD_RIGHT = "right"
CMD_TURN_STOP = "TS"
CMD_STRAFE_LEFT = "strafeLeft"
CMD_STRAFE_RIGHT = "strafeRight"
CMD_SET_SPEED = "setSpeed:"

CMD_LOOK_UP = "lookUp"
CMD_LOOK_DOWN = "lookDown"
CMD_LOOK_LEFT = "lookLeft"
CMD_LOOK_RIGHT = "lookRight"
CMD_LOOK_HOME = "lookHome"
CMD_LR_STOP = "LRstop"
CMD_UD_STOP = "UDstop"
CMD_STEADY_CAMERA = "steadyCamera"
CMD_STEADY_CAMERA_OFF = "steadyCameraOff"
CMD_SMOOTH_CAM = "smoothCam"
CMD_SMOOTH_CAM_OFF = "smoothCamOff"

CMD_SERVO_STANDBY = "servo_standby"
CMD_SERVO_WAKEUP = "servo_wakeup"
CMD_CAMERA_PAUSE = "camera_pause"
CMD_CAMERA_RESUME = "camera_resume"

STATUS_SERVO_STANDBY = "servoStandby"
STATUS_SERVO_WAKEUP = "servoWakeup"
STATUS_CAMERA_PAUSED = "cameraPaused"
STATUS_CAMERA_RESUMED = "cameraResumed"
STATUS_VIDEO_READY = "VIDEO_READY"
STATUS_INFO_PREFIX = "INFO:"


@dataclass
class RaspClawsConfig:
    """Verbindungs- und Sicherheitskonfiguration für `RaspClaws`."""

    host: str = "192.168.2.126"
    tcp_port: int = 10223
    zmq_port: int = 5555
    timeout_sec: float = 3.0
    min_cmd_interval_sec: float = 0.05
    standby_on_close: bool = True
    auto_connect: bool = True


class RaspClaws:
    """Leichtgewichtiger Client für den Adeept RaspClaws GUIServer (`TCP 10223` + `ZMQ PUB 5555`).

    Beispiel:
        with RaspClaws("192.168.2.126") as robot:
            robot.wakeup()
            robot.camera_resume()
            jpg = robot.capture()
    """

    def __init__(
        self,
        host: str = "192.168.2.126",
        tcp_port: int = 10223,
        zmq_port: int = 5555,
        timeout_sec: float = 3.0,
        min_cmd_interval_sec: float = 0.05,
        standby_on_close: bool = True,
        auto_connect: bool = True,
    ) -> None:
        self.host = str(host)
        self.tcp_port = int(tcp_port)
        self.zmq_port = int(zmq_port)
        self.timeout_sec = float(timeout_sec)
        self.min_cmd_interval_sec = float(min_cmd_interval_sec)
        self.standby_on_close = bool(standby_on_close)

        self._sock: socket.socket | None = None
        self._zmq_ctx: zmq.Context | None = None
        self._zmq_sub: zmq.Socket | None = None
        self._connected = False
        self._awake = False

        self._send_lock = threading.Lock()
        self._last_send_t = 0.0

        self._status_cond = threading.Condition()
        self._status_lines: deque[str] = deque(maxlen=64)
        self._stop_evt = threading.Event()
        self._reader_thread: threading.Thread | None = None

        if auto_connect:
            self.connect()

    def connect(self) -> None:
        """Öffnet TCP-Steuerkanal (`10223`) und ZMQ-JPEG-Stream (`5555`)."""
        if self._connected:
            return

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_sec)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            sock.connect((self.host, self.tcp_port))
        except Exception:
            sock.close()
            raise
        sock.settimeout(0.25)

        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.RCVHWM, 1)
        if hasattr(zmq, "CONFLATE"):
            try:
                sub.setsockopt(zmq.CONFLATE, 1)
            except Exception:
                pass
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(f"tcp://{self.host}:{self.zmq_port}")

        self._sock = sock
        self._zmq_ctx = ctx
        self._zmq_sub = sub
        self._stop_evt.clear()
        self._connected = True

        self._reader_thread = threading.Thread(target=self._tcp_reader_loop, daemon=True)
        self._reader_thread.start()

    def _tcp_reader_loop(self) -> None:
        buf = ""
        while not self._stop_evt.is_set() and self._sock is not None:
            try:
                chunk = self._sock.recv(1024)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                clean = line.strip()
                if not clean:
                    continue
                with self._status_cond:
                    self._status_lines.append(clean)
                    if clean == STATUS_SERVO_WAKEUP:
                        self._awake = True
                    elif clean == STATUS_SERVO_STANDBY:
                        self._awake = False
                    self._status_cond.notify_all()
        self._connected = False

    def is_connected(self) -> bool:
        return bool(self._connected and self._sock is not None)

    def last_status(self) -> str:
        with self._status_cond:
            return self._status_lines[-1] if self._status_lines else ""

    def send_command(
        self,
        cmd: str,
        wait_status: str | None = None,
        wait_timeout: float = 1.0,
    ) -> str | None:
        """Sendet einen exakten Protokoll-Befehl (ohne '\n') mit Pacing und optionaler Status-Quittung."""
        if not self.is_connected() or self._sock is None:
            raise RuntimeError("RaspClaws client is not connected")

        payload = str(cmd).encode("utf-8")
        with self._send_lock:
            now = time.monotonic()
            dt = now - self._last_send_t
            if dt < self.min_cmd_interval_sec:
                time.sleep(self.min_cmd_interval_sec - dt)
            with self._status_cond:
                seen_before = len(self._status_lines)
            self._sock.sendall(payload)
            self._last_send_t = time.monotonic()

        if wait_status is None:
            return self.last_status() or None

        deadline = time.monotonic() + float(wait_timeout)
        with self._status_cond:
            while True:
                lines = list(self._status_lines)
                for ln in reversed(lines[max(0, seen_before - 1) :]):
                    if wait_status in ln:
                        return ln
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return lines[-1] if lines else None
                self._status_cond.wait(timeout=rem)

    # --- Power & Kamera Stream ---

    def wakeup(self, wait_timeout: float = 1.5) -> str | None:
        res = self.send_command(CMD_SERVO_WAKEUP, wait_status=STATUS_SERVO_WAKEUP, wait_timeout=wait_timeout)
        self._awake = True
        return res

    def standby(self, wait_timeout: float = 1.5) -> str | None:
        res = self.send_command(CMD_SERVO_STANDBY, wait_status=STATUS_SERVO_STANDBY, wait_timeout=wait_timeout)
        self._awake = False
        return res

    def camera_resume(self, wait_timeout: float = 1.5) -> str | None:
        return self.send_command(CMD_CAMERA_RESUME, wait_status=STATUS_CAMERA_RESUMED, wait_timeout=wait_timeout)

    def camera_pause(self, wait_timeout: float = 1.5) -> str | None:
        return self.send_command(CMD_CAMERA_PAUSE, wait_status=STATUS_CAMERA_PAUSED, wait_timeout=wait_timeout)

    # --- Kopf / Kamera Pan-Tilt ---

    def look_up(self) -> None:
        self.send_command(CMD_LOOK_UP)

    def look_down(self) -> None:
        self.send_command(CMD_LOOK_DOWN)

    def look_left(self) -> None:
        self.send_command(CMD_LOOK_LEFT)

    def look_right(self) -> None:
        self.send_command(CMD_LOOK_RIGHT)

    def look_home(self) -> None:
        self.send_command(CMD_LOOK_HOME)

    # --- Laufen / Fahren ---

    def forward(self) -> None:
        self.send_command(CMD_FORWARD)

    def backward(self) -> None:
        self.send_command(CMD_BACKWARD)

    def left(self) -> None:
        self.send_command(CMD_LEFT)

    def right(self) -> None:
        self.send_command(CMD_RIGHT)

    def stop_move(self) -> None:
        self.send_command(CMD_DIRECTION_STOP)

    def stop_turn(self) -> None:
        self.send_command(CMD_TURN_STOP)

    def stop_all(self) -> None:
        self.send_command(CMD_DIRECTION_STOP)
        self.send_command(CMD_TURN_STOP)

    def set_speed(self, speed: int) -> None:
        sp = max(0, min(100, int(speed)))
        self.send_command(f"{CMD_SET_SPEED}{sp}")

    # --- ZMQ Bildempfang ---

    def capture(self, timeout_ms: int = 1000) -> bytes | None:
        """Holt das aktuellste Base64-JPEG aus dem ZMQ-5555-Stream und dekodiert es zu JPEG-Bytes."""
        if self._zmq_sub is None:
            raise RuntimeError("RaspClaws ZMQ socket is not connected")
        if self._zmq_sub.poll(timeout=int(timeout_ms), flags=zmq.POLLIN) == 0:
            return None

        raw_msg: bytes | None = None
        while True:
            try:
                raw_msg = self._zmq_sub.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
        if raw_msg is None:
            return None
        return base64.b64decode(raw_msg)

    def capture_bgr(self, timeout_ms: int = 1000) -> np.ndarray | None:
        """Holt das aktuellste Kamerabild direkt als BGR-`np.ndarray`."""
        jpg = self.capture(timeout_ms=timeout_ms)
        if jpg is None:
            return None
        arr = np.frombuffer(jpg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame

    def close(self) -> None:
        """Stoppt Laufbefehle sicher, legt Servos ggf. in Standby und schließt TCP + ZMQ."""
        if self._connected and self._sock is not None:
            try:
                self.send_command(CMD_DIRECTION_STOP)
                self.send_command(CMD_TURN_STOP)
                if self.standby_on_close and self._awake:
                    self.send_command(CMD_SERVO_STANDBY)
                    self._awake = False
            except Exception:
                pass

        self._stop_evt.set()
        self._connected = False
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=0.5)
        self._reader_thread = None

        if self._zmq_sub is not None:
            try:
                self._zmq_sub.close(linger=0)
            except Exception:
                pass
            self._zmq_sub = None

        if self._zmq_ctx is not None:
            try:
                self._zmq_ctx.term()
            except Exception:
                pass
            self._zmq_ctx = None

    def __enter__(self) -> RaspClaws:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class RaspClawsServoController:
    """Eye-in-Hand Visual-Servoing mit CEGIS C99-Gehirn (`HexRetinaFrontend` -> `RaspClaws`)."""

    def __init__(
        self,
        robot: RaspClaws | None = None,
        detector_mode: str = "color_red",
        extraction: str = "peak_skeleton",
        sensitivity: float = 0.55,
        dry_run: bool = True,
        cmd_interval_sec: float = 0.12,
        invert_pan: bool = False,
        invert_tilt: bool = False,
        prefer_c99: bool = True,
    ) -> None:
        self.robot = robot
        self.frontend = HexRetinaFrontend(
            HexRetinaConfig(
                height=12,
                width=12,
                mode=detector_mode,
                extraction=extraction,
                sensitivity=sensitivity,
            )
        )
        self.engine = RealtimeProveNetEngine(height=12, width=12, prefer_c99=prefer_c99)
        self.dry_run = bool(dry_run)
        self.cmd_interval_sec = float(cmd_interval_sec)
        self.invert_pan = bool(invert_pan)
        self.invert_tilt = bool(invert_tilt)
        self.center_r = 6
        self.center_c = 6
        self._last_cmd_t = 0.0

    def step_from_frame(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        """Berechnet Eye-in-Hand Kameraschritte gegen optische Bildmitte `(6, 6)` und sendet optional via TCP."""
        fe = self.frontend.process_frame(frame_bgr, color_order="bgr")
        res = self.engine.step(fe["sensor_words"], self.center_r, self.center_c, 3)

        valid = bool(res["valid"] and res["target_ori"] >= 0)
        planned: list[str] = []
        if valid:
            cr = int(res["cmd_r"])
            cc = int(res["cmd_c"])
            if cr < 0:
                planned.append(CMD_LOOK_DOWN if self.invert_tilt else CMD_LOOK_UP)
            elif cr > 0:
                planned.append(CMD_LOOK_UP if self.invert_tilt else CMD_LOOK_DOWN)
            if cc < 0:
                planned.append(CMD_LOOK_RIGHT if self.invert_pan else CMD_LOOK_LEFT)
            elif cc > 0:
                planned.append(CMD_LOOK_LEFT if self.invert_pan else CMD_LOOK_RIGHT)

        sent: list[str] = []
        now = time.monotonic()
        if (
            (not self.dry_run)
            and planned
            and self.robot is not None
            and self.robot.is_connected()
            and (now - self._last_cmd_t >= self.cmd_interval_sec)
        ):
            for c_str in planned:
                self.robot.send_command(c_str)
                sent.append(c_str)
            self._last_cmd_t = time.monotonic()

        return {
            "frontend": fe,
            "engine": res,
            "active_lock": valid,
            "planned_cmds": planned,
            "sent_cmds": sent,
            "dry_run": self.dry_run,
        }

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> RaspClawsServoController:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
