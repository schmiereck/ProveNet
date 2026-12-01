"""Direkter TCP/ZMQ-Client für den Adeept RaspClaws Hexapod (ohne ROS2) + Eye-in-Hand ProveNet-Controller."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import math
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
CMD_FORWARD_LEFT_ARC = "forwardLeftArc"
CMD_FORWARD_RIGHT_ARC = "forwardRightArc"
CMD_SET_ARC_FACTOR = "setArcFactor:"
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
    min_cmd_interval_sec: float = 0.08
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
        min_cmd_interval_sec: float = 0.08,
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
        self.head_pan_steps = 0
        self.head_tilt_steps = 0

        self._send_lock = threading.Lock()
        self._last_send_t = 0.0

        self._status_cond = threading.Condition()
        self._status_lines: deque[str] = deque(maxlen=64)
        self._status_seq = 0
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
                    self._status_seq += 1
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
                seq_before = self._status_seq
            self._sock.sendall(payload)
            self._last_send_t = time.monotonic()

        if cmd == CMD_LOOK_LEFT:
            self.head_pan_steps = max(-13, self.head_pan_steps - 1)
        elif cmd == CMD_LOOK_RIGHT:
            self.head_pan_steps = min(13, self.head_pan_steps + 1)
        elif cmd == CMD_LOOK_UP:
            self.head_tilt_steps = min(13, self.head_tilt_steps + 1)
        elif cmd == CMD_LOOK_DOWN:
            self.head_tilt_steps = max(-13, self.head_tilt_steps - 1)
        elif cmd == CMD_LOOK_HOME:
            self.head_pan_steps = 0
            self.head_tilt_steps = 0

        if wait_status is None:
            return self.last_status() or None

        deadline = time.monotonic() + float(wait_timeout)
        with self._status_cond:
            while True:
                n_new = self._status_seq - seq_before
                if n_new > 0:
                    lines = list(self._status_lines)
                    fresh = lines[-min(n_new, len(lines)) :]
                    for ln in reversed(fresh):
                        if wait_status in ln:
                            return ln
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return self._status_lines[-1] if self._status_lines else None
                self._status_cond.wait(timeout=rem)

    # --- Power & Kamera Stream ---

    def wakeup(self, wait_timeout: float = 1.5) -> str | None:
        res = self.send_command(CMD_SERVO_WAKEUP, wait_status=STATUS_SERVO_WAKEUP, wait_timeout=wait_timeout)
        self._awake = True
        return res

    def standby(self, wait_timeout: float = 1.2, retries: int = 3) -> str | None:
        """Schaltet Bein- und Kopf-PWM zuverlässig aus (Beine weich), ohne TCP-Paketverschmelzung."""
        time.sleep(0.06)
        last_res: str | None = None
        for attempt in range(max(1, int(retries))):
            res = self.send_command(CMD_SERVO_STANDBY, wait_status=STATUS_SERVO_STANDBY, wait_timeout=wait_timeout)
            last_res = res
            if res is not None and STATUS_SERVO_STANDBY in res:
                self._awake = False
                return res
            if attempt + 1 < retries:
                time.sleep(0.12)
        return last_res

    def legs_off(self, wait_timeout: float = 1.2, retries: int = 3) -> str | None:
        """Alias für `standby()`: macht alle Beinservos sofort weich."""
        return self.standby(wait_timeout=wait_timeout, retries=retries)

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

    def forward_left_arc(self) -> None:
        self.send_command(CMD_FORWARD_LEFT_ARC)

    def forward_right_arc(self) -> None:
        self.send_command(CMD_FORWARD_RIGHT_ARC)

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

    def restore_head_pose(self, pan_steps: int, tilt_steps: int) -> None:
        """Stellt gespeicherte Kopf-Pan/Tilt-Schritte direkt nach einem `wakeup()` wieder her."""
        for _ in range(abs(int(pan_steps))):
            self.send_command(CMD_LOOK_RIGHT if pan_steps > 0 else CMD_LOOK_LEFT)
        for _ in range(abs(int(tilt_steps))):
            self.send_command(CMD_LOOK_UP if tilt_steps > 0 else CMD_LOOK_DOWN)

    def set_speed(self, speed: int) -> None:
        sp = max(0, min(100, int(speed)))
        self.send_command(f"{CMD_SET_SPEED}{sp}")

    def set_arc_factor(self, factor: float) -> None:
        """Setzt den Kurvenfaktor (`0.0` = geradeaus, `1.0` = Pivot auf innerem Bein)."""
        val = max(0.0, min(1.0, float(factor)))
        self.send_command(f"{CMD_SET_ARC_FACTOR}{val:.2f}")

    def turn_pulse(
        self,
        direction: str = "left",
        duration_sec: float = 1.8,
        wakeup_settle_sec: float = 0.65,
        standby_after: bool = True,
        stop_settle_sec: float = 0.85,
    ) -> None:
        """Weckt Beine ggf. erst voll auf, dreht dann `duration_sec` lang und wartet das Bein-Absenken ab."""
        if not self._awake:
            self.wakeup(wait_timeout=1.5)
            settle = max(0.0, float(wakeup_settle_sec))
            if settle > 0.0:
                time.sleep(settle)
        cmd = CMD_LEFT if direction == "left" else CMD_RIGHT
        self.send_command(cmd)
        time.sleep(max(0.05, float(duration_sec)))
        self.send_command(CMD_TURN_STOP)
        settle_stop = max(0.0, float(stop_settle_sec))
        if settle_stop > 0.0:
            time.sleep(settle_stop)
        if standby_after:
            time.sleep(0.15)
            self.standby(wait_timeout=1.2, retries=3)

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
        """Stoppt Laufbefehle sicher, legt Servos ggf. zuverlässig in Standby und schließt TCP + ZMQ."""
        if self._connected and self._sock is not None:
            try:
                self.send_command(CMD_DIRECTION_STOP)
                self.send_command(CMD_TURN_STOP)
                if self.standby_on_close:
                    self.standby(wait_timeout=1.0, retries=2)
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
        deadband_r: int = 1,
        deadband_c: int = 1,
        enable_search: bool = False,
        allow_body_turn: bool = False,
        search_after_lost_frames: int = 4,
        search_head_span: int = 5,
        body_turn_sec: float = 1.8,
        wakeup_settle_sec: float = 0.65,
        align_body_to_head: bool = False,
        align_delay_sec: float = 2.0,
        align_deadband_steps: int = 2,
        align_cooldown_sec: float = 5.0,
        align_sec_per_step: float = 0.30,
        align_stop_steps: int = 1,
        max_align_turn_sec: float = 5.0,
        min_align_turn_sec: float = 0.40,
        align_reverse_delay_sec: float = 0.50,
        restore_head_on_wakeup: bool = False,
        enable_approach: bool = False,
        approach_delay_sec: float = 1.5,
        approach_stop_fill: float = 0.50,
        max_approach_sec: float = 10.0,
        approach_lost_stop_sec: float = 0.8,
        stop_settle_sec: float = 0.85,
        idle_standby_sec: float = 4.0,
        approach_arc_steps: int = 2,
        approach_hard_align_steps: int = 4,
        approach_arc_factor: float = 0.70,
        gait_switch_min_sec: float = 0.35,
        walk_speed_mps: float = 0.08,
        turn_rate_dps: float = 28.0,
        arc_turn_rate_dps: float = 14.0,
        min_response: float | None = None,
        prefer_c99: bool = True,
    ) -> None:
        self.robot = robot
        eff_min_resp = (
            float(min_response)
            if min_response is not None
            else (55.0 if detector_mode == "color_red" else 18.0)
        )
        self.frontend = HexRetinaFrontend(
            HexRetinaConfig(
                height=12,
                width=12,
                mode=detector_mode,
                extraction=extraction,
                sensitivity=sensitivity,
                min_response=eff_min_resp,
            )
        )
        self.engine = RealtimeProveNetEngine(height=12, width=12, prefer_c99=prefer_c99)
        self.dry_run = bool(dry_run)
        self.cmd_interval_sec = float(cmd_interval_sec)
        self.invert_pan = bool(invert_pan)
        self.invert_tilt = bool(invert_tilt)
        self.deadband_r = max(0, int(deadband_r))
        self.deadband_c = max(0, int(deadband_c))
        self.enable_search = bool(enable_search)
        self.allow_body_turn = bool(allow_body_turn)
        self.search_after_lost_frames = max(1, int(search_after_lost_frames))
        self.search_head_span = max(1, int(search_head_span))
        self.body_turn_sec = float(body_turn_sec)
        self.wakeup_settle_sec = float(wakeup_settle_sec)
        self.align_body_to_head = bool(align_body_to_head)
        self.align_delay_sec = max(0.0, float(align_delay_sec))
        self.align_deadband_steps = max(1, int(align_deadband_steps))
        self.align_cooldown_sec = max(0.0, float(align_cooldown_sec))
        self.align_sec_per_step = max(0.05, float(align_sec_per_step))
        self.align_stop_steps = max(0, int(align_stop_steps))
        self.max_align_turn_sec = max(0.2, float(max_align_turn_sec))
        self.min_align_turn_sec = max(0.0, float(min_align_turn_sec))
        self.align_reverse_delay_sec = max(0.0, float(align_reverse_delay_sec))
        self.restore_head_on_wakeup = bool(restore_head_on_wakeup)
        self.enable_approach = bool(enable_approach)
        self.approach_delay_sec = max(0.0, float(approach_delay_sec))
        self.approach_stop_fill = float(np.clip(approach_stop_fill, 0.05, 0.95))
        self.max_approach_sec = max(0.2, float(max_approach_sec))
        self.approach_lost_stop_sec = max(0.05, float(approach_lost_stop_sec))
        self.stop_settle_sec = max(0.0, float(stop_settle_sec))
        self.idle_standby_sec = max(0.0, float(idle_standby_sec))
        self.approach_arc_steps = max(1, int(approach_arc_steps))
        self.approach_hard_align_steps = max(self.approach_arc_steps + 1, int(approach_hard_align_steps))
        self.approach_arc_factor = float(np.clip(approach_arc_factor, 0.0, 1.0))
        self.gait_switch_min_sec = max(0.05, float(gait_switch_min_sec))
        self.walk_speed_mps = max(0.0, float(walk_speed_mps))
        self.turn_rate_dps = max(0.0, float(turn_rate_dps))
        self.arc_turn_rate_dps = max(0.0, float(arc_turn_rate_dps))
        self.pose_x = 0.0
        self.pose_y = 0.0
        self.pose_heading_deg = 0.0
        self._last_odom_t = time.monotonic()
        self.center_r = 6
        self.center_c = 6
        self._last_cmd_t = 0.0
        self._lost_streak = 0
        self._scan_idx = 0
        self._lock_since: float | None = None
        self._last_align_t = -1e9
        self._align_phase = "IDLE"
        self._align_dir = ""
        self._align_turn_start = 0.0
        self._align_lost_since: float | None = None
        self._align_rev_since: float | None = None
        self._approach_phase = "IDLE"
        self._approach_start = 0.0
        self._approach_lost_since: float | None = None
        self._last_approach_t = -1e9
        self._approach_gait: str = ""
        self._last_gait_switch_t: float = 0.0
        self._idle_since: float | None = None
        self._last_seen_pan: int = 0
        self._scan_pattern = self._build_scan_pattern(self.search_head_span)

    @staticmethod
    def _build_scan_pattern(span: int) -> list[str]:
        s = max(1, int(span))
        return (
            [CMD_LOOK_RIGHT] * s
            + [CMD_LOOK_LEFT] * (2 * s)
            + [CMD_LOOK_DOWN]
            + [CMD_LOOK_RIGHT] * (2 * s)
            + [CMD_LOOK_UP, CMD_LOOK_UP]
            + [CMD_LOOK_LEFT] * (2 * s)
            + [CMD_LOOK_HOME]
        )

    def reset_search(self) -> None:
        self._lost_streak = 0
        self._scan_idx = 0

    def set_pose(self, x: float, y: float, heading_deg: float) -> None:
        """Setzt die geschätzte 2D-Odometrie-Pose (z. B. nach Relokalisation)."""
        self.pose_x = float(x)
        self.pose_y = float(y)
        a = (float(heading_deg) + 180.0) % 360.0 - 180.0
        self.pose_heading_deg = 180.0 if a <= -180.0 else a
        self._last_odom_t = time.monotonic()

    def abort_alignment(self, standby: bool = False) -> None:
        """Stoppt eine laufende nicht-blockierende Körperdrehung sicher und wartet das Bein-Absenken ab."""
        if self._align_phase == "TURNING" and self.robot is not None and self.robot.is_connected():
            try:
                self.robot.stop_turn()
                # GUIServer führt lower_legs_smoothly() synchron aus (~0.72 s), bevor nächste Befehle sicher greifen.
                if self.stop_settle_sec > 0.0:
                    time.sleep(self.stop_settle_sec)
                if standby:
                    self.robot.standby(wait_timeout=1.2, retries=3)
            except Exception:
                pass
        self._align_phase = "IDLE"
        self._align_dir = ""
        self._align_lost_since = None
        self._align_rev_since = None

    def abort_approach(self, standby: bool = False) -> None:
        """Stoppt aktives Vorwärtslaufen sicher (`DS`) und wartet das Bein-Absenken ab."""
        if self._approach_phase == "WALKING" and self.robot is not None and self.robot.is_connected():
            try:
                self.robot.stop_move()
                if self.stop_settle_sec > 0.0:
                    time.sleep(self.stop_settle_sec)
                if standby:
                    self.robot.standby(wait_timeout=1.2, retries=3)
            except Exception:
                pass
        self._approach_phase = "IDLE"
        self._approach_gait = ""
        self._approach_lost_since = None

    def _compute_head_cmds(self, dr: int, dc: int) -> list[str]:
        planned: list[str] = []
        if abs(dr) > self.deadband_r:
            if dr < 0:
                planned.append(CMD_LOOK_DOWN if self.invert_tilt else CMD_LOOK_UP)
            else:
                planned.append(CMD_LOOK_UP if self.invert_tilt else CMD_LOOK_DOWN)
        if abs(dc) > self.deadband_c:
            if dc < 0:
                planned.append(CMD_LOOK_RIGHT if self.invert_pan else CMD_LOOK_LEFT)
            else:
                planned.append(CMD_LOOK_LEFT if self.invert_pan else CMD_LOOK_RIGHT)
        return planned

    def _finish_step(
        self,
        fe: dict[str, Any],
        res: dict[str, Any],
        valid: bool,
        state: str,
        target_fill: float,
        align_countdown_sec: float | None,
        planned: list[str],
        sent: list[str],
        *,
        just_stopped: bool = False,
    ) -> dict[str, Any]:
        """Finalisiert einen Kontrollschritt inkl. Odometrie, ruhigem Auto-Standby und Status-Feldern."""
        now_odom = time.monotonic()
        dt_odom = min(0.5, max(0.0, now_odom - self._last_odom_t))
        self._last_odom_t = now_odom
        if not self.dry_run and dt_odom > 0.0:
            if self._approach_phase == "WALKING":
                if self._approach_gait == "right_arc":
                    self.pose_heading_deg += self.arc_turn_rate_dps * dt_odom
                elif self._approach_gait == "left_arc":
                    self.pose_heading_deg -= self.arc_turn_rate_dps * dt_odom
                rad = math.radians(self.pose_heading_deg)
                self.pose_x += self.walk_speed_mps * dt_odom * math.cos(rad)
                self.pose_y += self.walk_speed_mps * dt_odom * math.sin(rad)
            elif self._align_phase == "TURNING":
                sign = 1.0 if self._align_dir == "right" else -1.0
                self.pose_heading_deg += sign * self.turn_rate_dps * dt_odom
            a = (self.pose_heading_deg + 180.0) % 360.0 - 180.0
            self.pose_heading_deg = 180.0 if a <= -180.0 else a

        calm_rest = (
            (state in ("ARRIVED", "IDLE_NO_TARGET", "LOCKED"))
            and (align_countdown_sec is None)
            and (not just_stopped)
        )
        if not calm_rest:
            self._idle_since = None
        elif (
            (not self.dry_run)
            and self.robot is not None
            and self.robot.is_connected()
            and self.robot._awake
            and self.idle_standby_sec > 0.0
        ):
            now_mono = time.monotonic()
            if self._idle_since is None:
                self._idle_since = now_mono
            elif (now_mono - self._idle_since) >= self.idle_standby_sec:
                self.robot.standby(wait_timeout=1.2, retries=3)
                sent.append(CMD_SERVO_STANDBY)
                self._idle_since = None

        return {
            "frontend": fe,
            "engine": res,
            "active_lock": valid,
            "state": state,
            "target_fill": target_fill,
            "head_pan_steps": self.robot.head_pan_steps if self.robot is not None else 0,
            "align_countdown_sec": align_countdown_sec,
            "planned_cmds": planned,
            "sent_cmds": sent,
            "dry_run": self.dry_run,
            "approach_gait": self._approach_gait,
            "legs_awake": bool(self.robot._awake) if self.robot is not None else False,
            "pose": (self.pose_x, self.pose_y, self.pose_heading_deg),
        }

    def step_from_frame(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        """Berechnet Eye-in-Hand Kameraschritte (inkl. kontinuierlicher VOR-Verfolgung während Körperdrehung)."""
        fe = self.frontend.process_frame(frame_bgr, color_order="bgr")
        res = self.engine.step(fe["sensor_words"], self.center_r, self.center_c, 3)

        valid = bool(res["valid"])
        target_fill = float(np.mean(fe["hex_vals"] >= self.frontend.cfg.min_response))
        planned: list[str] = []
        sent: list[str] = []
        now = time.monotonic()
        pan_steps = self.robot.head_pan_steps if self.robot is not None else 0
        if valid:
            self._last_seen_pan = pan_steps
        align_countdown_sec: float | None = None
        just_stopped = False

        # --- Aktives Vorwärts-Hinlaufen zum Ziel (inkl. Live-Kurvenlenkung & Größen-Stopp) ---
        if self._approach_phase == "WALKING":
            if (not self.enable_approach) or self.dry_run:
                self.abort_approach(standby=False)
                state = "LOCKED" if valid else "IDLE_NO_TARGET"
                just_stopped = True
            else:
                dc = int(res["target_c"]) - self.center_c if valid else 0
                dr = int(res["target_r"]) - self.center_r if valid else 0
                if valid:
                    self._approach_lost_since = None
                    planned = self._compute_head_cmds(dr, dc)
                    if (
                        planned
                        and self.robot is not None
                        and self.robot.is_connected()
                        and (now - self._last_cmd_t >= self.cmd_interval_sec)
                    ):
                        for c_str in planned:
                            self.robot.send_command(c_str)
                            sent.append(c_str)
                        self._last_cmd_t = time.monotonic()
                elif self._approach_lost_since is None:
                    self._approach_lost_since = now

                pan_steps = self.robot.head_pan_steps if self.robot is not None else 0
                elapsed = time.monotonic() - self._approach_start
                # Auch ohne valid-Lock stoppen, wenn eine einfarbige Nahaufnahme den gesamten Frame füllt.
                if target_fill >= self.approach_stop_fill:
                    self.abort_approach(standby=False)
                    planned = [CMD_DIRECTION_STOP]
                    sent = [CMD_DIRECTION_STOP]
                    self._last_approach_t = time.monotonic()
                    self._lock_since = None
                    self._last_cmd_t = time.monotonic()
                    just_stopped = True
                    state = "ARRIVED"
                elif valid and abs(pan_steps) >= self.approach_hard_align_steps:
                    # Starke seitliche Abweichung -> Vorwärtsgang sauber beenden & auf der Stelle ausrichten
                    self.abort_approach(standby=False)
                    direction = "right" if pan_steps > 0 else "left"
                    turn_cmd = CMD_RIGHT if direction == "right" else CMD_LEFT
                    if self.robot is not None and self.robot.is_connected():
                        self.robot.send_command(turn_cmd)
                    self._align_phase = "TURNING"
                    self._align_dir = direction
                    self._align_turn_start = time.monotonic()
                    self._align_lost_since = None
                    self._align_rev_since = None
                    planned = [CMD_DIRECTION_STOP, turn_cmd]
                    sent.extend(planned)
                    state = "ALIGN_BODY"
                elif (elapsed >= self.max_approach_sec) or (
                    (not valid)
                    and self._approach_lost_since is not None
                    and (time.monotonic() - self._approach_lost_since >= self.approach_lost_stop_sec)
                ):
                    self.abort_approach(standby=False)
                    planned = [CMD_DIRECTION_STOP]
                    sent = [CMD_DIRECTION_STOP]
                    self._last_approach_t = time.monotonic()
                    self._lock_since = None
                    self._last_cmd_t = time.monotonic()
                    just_stopped = True
                    state = "APPROACH_STOP"
                else:
                    # Kontinuierliche Kurvenkorrektur ohne DS/Beinabsenken zwischen Gangwechseln
                    if valid:
                        if pan_steps >= self.approach_arc_steps:
                            desired_gait, desired_cmd = "right_arc", CMD_FORWARD_RIGHT_ARC
                        elif pan_steps <= -self.approach_arc_steps:
                            desired_gait, desired_cmd = "left_arc", CMD_FORWARD_LEFT_ARC
                        elif abs(pan_steps) <= self.align_stop_steps:
                            desired_gait, desired_cmd = "forward", CMD_FORWARD
                        else:
                            desired_gait, desired_cmd = self._approach_gait, ""

                        if (
                            desired_cmd
                            and desired_gait != self._approach_gait
                            and (time.monotonic() - self._last_gait_switch_t) >= self.gait_switch_min_sec
                            and self.robot is not None
                            and self.robot.is_connected()
                        ):
                            self.robot.send_command(desired_cmd)
                            self._approach_gait = desired_gait
                            self._last_gait_switch_t = time.monotonic()
                            planned.append(desired_cmd)
                            sent.append(desired_cmd)
                    state = "APPROACH_WALK"

            if self._approach_phase == "WALKING" or state in ("ARRIVED", "APPROACH_STOP", "ALIGN_BODY"):
                return self._finish_step(
                    fe,
                    res,
                    valid,
                    state,
                    target_fill,
                    None,
                    planned,
                    sent,
                    just_stopped=just_stopped,
                )

        # --- Aktive nicht-blockierende Körper-Ausrichtung mit Live-Kopfverfolgung ---
        if self._align_phase == "TURNING":
            if (not (self.align_body_to_head or self.enable_approach)) or self.dry_run:
                self.abort_alignment(standby=False)
                state = "LOCKED" if valid else "IDLE_NO_TARGET"
                just_stopped = True
            else:
                dc = int(res["target_c"]) - self.center_c if valid else 0
                dr = int(res["target_r"]) - self.center_r if valid else 0
                if valid:
                    self._align_lost_since = None
                    planned = self._compute_head_cmds(dr, dc)
                    if (
                        planned
                        and self.robot is not None
                        and self.robot.is_connected()
                        and (now - self._last_cmd_t >= self.cmd_interval_sec)
                    ):
                        for c_str in planned:
                            self.robot.send_command(c_str)
                            sent.append(c_str)
                        self._last_cmd_t = time.monotonic()
                elif self._align_lost_since is None:
                    self._align_lost_since = now

                pan_steps = self.robot.head_pan_steps if self.robot is not None else 0
                elapsed = time.monotonic() - self._align_turn_start
                opp_side = (
                    valid
                    and (
                        (self._align_dir == "left" and pan_steps >= self.align_deadband_steps)
                        or (self._align_dir == "right" and pan_steps <= -self.align_deadband_steps)
                    )
                )
                if opp_side:
                    if self._align_rev_since is None:
                        self._align_rev_since = time.monotonic()
                else:
                    self._align_rev_since = None

                if (
                    valid
                    and elapsed >= self.min_align_turn_sec
                    and abs(pan_steps) <= self.align_stop_steps
                    and abs(dc) <= self.deadband_c
                ):
                    self.abort_alignment(standby=False)
                    planned = [CMD_TURN_STOP]
                    sent = [CMD_TURN_STOP]
                    self._last_align_t = time.monotonic()
                    if self.enable_approach:
                        self._last_approach_t = 0.0
                    self._lock_since = None
                    self._last_cmd_t = time.monotonic()
                    just_stopped = True
                    state = "ALIGN_DONE"
                elif (
                    opp_side
                    and self._align_rev_since is not None
                    and (time.monotonic() - self._align_rev_since >= self.align_reverse_delay_sec)
                ):
                    new_dir = "right" if pan_steps > 0 else "left"
                    new_cmd = CMD_RIGHT if new_dir == "right" else CMD_LEFT
                    if self.robot is not None and self.robot.is_connected():
                        self.robot.stop_turn()
                        if self.stop_settle_sec > 0.0:
                            time.sleep(self.stop_settle_sec)
                        self.robot.send_command(new_cmd)
                    self._align_dir = new_dir
                    self._align_turn_start = time.monotonic()
                    self._align_rev_since = None
                    sent.extend([CMD_TURN_STOP, new_cmd])
                    state = "ALIGN_BODY"
                elif (elapsed >= self.max_align_turn_sec) or (
                    (not valid) and self._align_lost_since is not None and (time.monotonic() - self._align_lost_since >= 1.5)
                ):
                    self.abort_alignment(standby=False)
                    planned = [CMD_TURN_STOP]
                    sent = [CMD_TURN_STOP]
                    self._last_align_t = time.monotonic()
                    self._lock_since = None
                    self._last_cmd_t = time.monotonic()
                    just_stopped = True
                    state = "ALIGN_STOP"
                else:
                    state = "ALIGN_BODY"

            return self._finish_step(
                fe,
                res,
                valid,
                state,
                target_fill,
                None,
                planned,
                sent,
                just_stopped=just_stopped,
            )

        if self.enable_approach and target_fill >= self.approach_stop_fill:
            self.reset_search()
            self._lock_since = None
            state = "ARRIVED"
        elif valid:
            self.reset_search()
            dr = int(res["target_r"]) - self.center_r
            dc = int(res["target_c"]) - self.center_c
            planned = self._compute_head_cmds(dr, dc)

            if planned:
                self._lock_since = None
                state = "TRACKING"
                if (
                    (not self.dry_run)
                    and self.robot is not None
                    and self.robot.is_connected()
                    and (now - self._last_cmd_t >= self.cmd_interval_sec)
                ):
                    for c_str in planned:
                        self.robot.send_command(c_str)
                        sent.append(c_str)
                    self._last_cmd_t = time.monotonic()
            else:
                state = "LOCKED"
                if self._lock_since is None:
                    self._lock_since = now
                locked_for = now - self._lock_since
                since_align = now - self._last_align_t
                if (
                    (self.align_body_to_head or self.enable_approach)
                    and abs(pan_steps) >= self.align_deadband_steps
                    and since_align >= self.align_cooldown_sec
                ):
                    if locked_for >= self.align_delay_sec:
                        saved_pan = pan_steps
                        saved_tilt = self.robot.head_tilt_steps if self.robot is not None else 0
                        direction = "right" if saved_pan > 0 else "left"
                        turn_cmd = CMD_RIGHT if direction == "right" else CMD_LEFT
                        was_awake = bool(self.robot._awake) if self.robot is not None else False
                        state = "ALIGN_BODY"
                        planned = [turn_cmd] if was_awake else [CMD_SERVO_WAKEUP, turn_cmd]
                        if (not self.dry_run) and self.robot is not None and self.robot.is_connected():
                            if not was_awake:
                                self.robot.wakeup(wait_timeout=1.5)
                                t_wake = time.monotonic()
                                if self.restore_head_on_wakeup:
                                    self.robot.restore_head_pose(saved_pan, saved_tilt)
                                rem_settle = self.wakeup_settle_sec - (time.monotonic() - t_wake)
                                if rem_settle > 0.0:
                                    time.sleep(rem_settle)
                            self.robot.send_command(turn_cmd)
                            sent = list(planned)
                            self._align_phase = "TURNING"
                            self._align_dir = direction
                            self._align_turn_start = time.monotonic()
                            self._align_lost_since = None
                            self._align_rev_since = None
                            self._lock_since = None
                            self._last_cmd_t = time.monotonic()
                        else:
                            self._last_align_t = now
                            self._lock_since = None
                    else:
                        align_countdown_sec = max(0.0, self.align_delay_sec - locked_for)
                elif self.enable_approach and abs(pan_steps) <= self.align_stop_steps:
                    if (now - self._last_approach_t) >= self.align_cooldown_sec:
                        if locked_for >= self.approach_delay_sec:
                            saved_pan = pan_steps
                            saved_tilt = self.robot.head_tilt_steps if self.robot is not None else 0
                            was_awake = bool(self.robot._awake) if self.robot is not None else False
                            arc_cmd = f"{CMD_SET_ARC_FACTOR}{self.approach_arc_factor:.2f}"
                            state = "APPROACH_WALK"
                            planned = ([CMD_SERVO_WAKEUP] if not was_awake else []) + [arc_cmd, CMD_FORWARD]
                            if (not self.dry_run) and self.robot is not None and self.robot.is_connected():
                                if not was_awake:
                                    self.robot.wakeup(wait_timeout=1.5)
                                    t_wake = time.monotonic()
                                    if self.restore_head_on_wakeup:
                                        self.robot.restore_head_pose(saved_pan, saved_tilt)
                                    rem_settle = self.wakeup_settle_sec - (time.monotonic() - t_wake)
                                    if rem_settle > 0.0:
                                        time.sleep(rem_settle)
                                self.robot.set_arc_factor(self.approach_arc_factor)
                                self.robot.send_command(CMD_FORWARD)
                                sent = list(planned)
                                self._approach_phase = "WALKING"
                                self._approach_gait = "forward"
                                self._last_gait_switch_t = time.monotonic()
                                self._approach_start = time.monotonic()
                                self._approach_lost_since = None
                                self._lock_since = None
                                self._last_cmd_t = time.monotonic()
                            else:
                                self._last_approach_t = now
                                self._lock_since = None
                        else:
                            align_countdown_sec = max(0.0, self.approach_delay_sec - locked_for)
        else:
            self._lock_since = None
            self._lost_streak += 1
            if self.enable_search and self._lost_streak >= self.search_after_lost_frames:
                if self._scan_idx >= len(self._scan_pattern):
                    if self.allow_body_turn:
                        scan_dir = "right" if self._last_seen_pan > 0 else "left"
                        turn_cmd = CMD_RIGHT if scan_dir == "right" else CMD_LEFT
                        state = "SCAN_BODY"
                        planned = [turn_cmd, CMD_TURN_STOP]
                        if (
                            (not self.dry_run)
                            and self.robot is not None
                            and self.robot.is_connected()
                            and (now - self._last_cmd_t >= self.cmd_interval_sec)
                        ):
                            self.robot.turn_pulse(
                                scan_dir,
                                duration_sec=self.body_turn_sec,
                                wakeup_settle_sec=self.wakeup_settle_sec,
                                standby_after=False,
                                stop_settle_sec=self.stop_settle_sec,
                            )
                            sent = list(planned)
                            self._last_cmd_t = time.monotonic()
                            self._scan_idx = 0
                            just_stopped = True
                    else:
                        self._scan_idx = 0
                        cmd = self._scan_pattern[self._scan_idx]
                        state = "SCAN_HEAD"
                        planned = [cmd]
                else:
                    cmd = self._scan_pattern[self._scan_idx]
                    state = "SCAN_HEAD"
                    planned = [cmd]

                if state == "SCAN_HEAD":
                    if (
                        (not self.dry_run)
                        and self.robot is not None
                        and self.robot.is_connected()
                        and (now - self._last_cmd_t >= self.cmd_interval_sec)
                    ):
                        self.robot.send_command(planned[0])
                        sent = [planned[0]]
                        self._scan_idx += 1
                        self._last_cmd_t = time.monotonic()
                    elif self.dry_run:
                        self._scan_idx = (self._scan_idx + 1) % len(self._scan_pattern)
            else:
                state = "IDLE_NO_TARGET"

        return self._finish_step(
            fe,
            res,
            valid,
            state,
            target_fill,
            align_countdown_sec,
            planned,
            sent,
            just_stopped=just_stopped,
        )

    def close(self) -> None:
        self.abort_approach(standby=False)
        self.abort_alignment(standby=False)
        self.engine.close()

    def __enter__(self) -> RaspClawsServoController:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
