"""Tests für den direkten Adeept RaspClaws TCP/ZMQ-Client (`src/raspclaws_client.py`)."""

from __future__ import annotations

import base64
import socket
import threading
import time

import cv2
import numpy as np
import zmq

from src.camera_frontend import render_real_pixel_camera_frame
from src.raspclaws_client import (
    CMD_CAMERA_RESUME,
    CMD_DIRECTION_STOP,
    CMD_LOOK_DOWN,
    CMD_LOOK_HOME,
    CMD_LOOK_LEFT,
    CMD_LOOK_RIGHT,
    CMD_SERVO_STANDBY,
    CMD_SERVO_WAKEUP,
    CMD_TURN_STOP,
    RaspClaws,
    RaspClawsServoController,
    STATUS_CAMERA_RESUMED,
    STATUS_SERVO_STANDBY,
    STATUS_SERVO_WAKEUP,
)


class _MockRaspClawsServer:
    """In-Process Mock des Adeept RaspClaws GUIServer (`TCP` + `ZMQ PUB`)."""

    def __init__(self, initial_bgr: np.ndarray | None = None) -> None:
        self.received_raw: list[bytes] = []
        self.received_cmds: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()

        if initial_bgr is None:
            rgb, _ = render_real_pixel_camera_frame(6, 6, 3, 12, 12, 120, 160, regime="clean_rgb")
            initial_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self._frame_bgr = initial_bgr

        self._tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tcp_srv.bind(("127.0.0.1", 0))
        self._tcp_srv.listen(2)
        self._tcp_srv.settimeout(0.1)
        self.tcp_port = int(self._tcp_srv.getsockname()[1])

        self._zmq_ctx = zmq.Context()
        self._zmq_pub = self._zmq_ctx.socket(zmq.PUB)
        self._zmq_pub.setsockopt(zmq.LINGER, 0)
        self.zmq_port = int(self._zmq_pub.bind_to_random_port("tcp://127.0.0.1"))

        self._tcp_thread = threading.Thread(target=self._tcp_loop, daemon=True)
        self._zmq_thread = threading.Thread(target=self._zmq_loop, daemon=True)
        self._tcp_thread.start()
        self._zmq_thread.start()

    def set_frame(self, bgr: np.ndarray) -> None:
        with self._lock:
            self._frame_bgr = bgr.copy()

    def _tcp_loop(self) -> None:
        while not self._stop.is_set():
            try:
                cli, _ = self._tcp_srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            cli.settimeout(0.1)
            with cli:
                while not self._stop.is_set():
                    try:
                        data = cli.recv(1024)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if not data:
                        break
                    cmd = data.decode("utf-8", errors="replace")
                    with self._lock:
                        self.received_raw.append(data)
                        self.received_cmds.append(cmd)
                    if cmd == CMD_SERVO_WAKEUP:
                        cli.sendall(f"{STATUS_SERVO_WAKEUP}\n".encode("utf-8"))
                    elif cmd == CMD_SERVO_STANDBY:
                        cli.sendall(f"{STATUS_SERVO_STANDBY}\n".encode("utf-8"))
                    elif cmd == CMD_CAMERA_RESUME:
                        cli.sendall(f"{STATUS_CAMERA_RESUMED}\n".encode("utf-8"))

    def _zmq_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                bgr = self._frame_bgr.copy()
            ok, enc = cv2.imencode(".jpg", bgr)
            if ok:
                b64 = base64.b64encode(enc.tobytes())
                try:
                    self._zmq_pub.send(b64)
                except zmq.ZMQError:
                    break
            time.sleep(0.02)

    def close(self) -> None:
        self._stop.set()
        try:
            self._tcp_srv.close()
        except OSError:
            pass
        self._tcp_thread.join(timeout=1.0)
        self._zmq_thread.join(timeout=1.0)
        self._zmq_pub.close(linger=0)
        self._zmq_ctx.term()


def test_raspclaws_tcp_protocol_exact_no_newline_and_status() -> None:
    srv = _MockRaspClawsServer()
    try:
        robot = RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.02)
        st_w = robot.wakeup()
        st_c = robot.camera_resume()
        robot.look_left()
        robot.look_home()
        st_s = robot.standby()
        robot.close()

        assert st_w == STATUS_SERVO_WAKEUP
        assert st_c == STATUS_CAMERA_RESUMED
        assert st_s == STATUS_SERVO_STANDBY
        assert srv.received_cmds[:5] == [
            CMD_SERVO_WAKEUP,
            CMD_CAMERA_RESUME,
            CMD_LOOK_LEFT,
            CMD_LOOK_HOME,
            CMD_SERVO_STANDBY,
        ]
        # Strikte Protokoll-Prüfung: GUIServer erwartet exakt Befehlsstrings OHNE '\n'
        assert all(b"\n" not in raw and b"\r" not in raw for raw in srv.received_raw)
    finally:
        srv.close()


def test_raspclaws_zmq_capture_jpeg_and_bgr() -> None:
    rgb, _ = render_real_pixel_camera_frame(8, 4, 0, 12, 12, 120, 160, regime="clean_rgb")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    srv = _MockRaspClawsServer(initial_bgr=bgr)
    try:
        with RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, standby_on_close=False) as robot:
            time.sleep(0.12)  # ZMQ SUB Slow-Joiner Aufwärmzeit
            jpg = robot.capture(timeout_ms=1500)
            assert jpg is not None and jpg[:2] == b"\xff\xd8"
            decoded = robot.capture_bgr(timeout_ms=1500)
            assert decoded is not None and decoded.shape == (120, 160, 3)
    finally:
        srv.close()


def test_raspclaws_eye_in_hand_provenet_c99_dry_run_and_armed() -> None:
    rgb_target, _ = render_real_pixel_camera_frame(9, 9, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_target = cv2.cvtColor(rgb_target, cv2.COLOR_RGB2BGR)
    srv = _MockRaspClawsServer(initial_bgr=bgr_target)
    try:
        with (
            RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot,
            RaspClawsServoController(robot=robot, detector_mode="color_red", dry_run=True, cmd_interval_sec=0.0) as ctrl,
        ):
            robot.wakeup()
            time.sleep(0.12)
            fr = robot.capture_bgr(timeout_ms=1500)
            assert fr is not None

            # 1) Dry-Run: plant Down+Right relativ zu (6, 6), sendet aber noch nichts!
            out_dry = ctrl.step_from_frame(fr)
            assert out_dry["active_lock"] is True
            assert out_dry["planned_cmds"] == [CMD_LOOK_DOWN, CMD_LOOK_RIGHT]
            assert out_dry["sent_cmds"] == []

            # 2) ARMED: sendet echte TCP-Kameraschwenk-Befehle
            ctrl.dry_run = False
            out_live = ctrl.step_from_frame(fr)
            assert out_live["sent_cmds"] == [CMD_LOOK_DOWN, CMD_LOOK_RIGHT]
            time.sleep(0.06)
            assert CMD_LOOK_DOWN in srv.received_cmds and CMD_LOOK_RIGHT in srv.received_cmds

            # 3) Dead-Man Stop bei reinem Rauschbild
            blank = np.full((120, 160, 3), 24, dtype=np.uint8)
            out_stop = ctrl.step_from_frame(blank)
            assert out_stop["active_lock"] is False
            assert out_stop["planned_cmds"] == []
            assert out_stop["sent_cmds"] == []
    finally:
        srv.close()


def test_raspclaws_standby_on_close_safety() -> None:
    srv = _MockRaspClawsServer()
    try:
        with RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01, standby_on_close=True) as robot:
            robot.wakeup()
        time.sleep(0.08)
        assert srv.received_cmds[-3:] == [CMD_DIRECTION_STOP, CMD_TURN_STOP, CMD_SERVO_STANDBY]
    finally:
        srv.close()
