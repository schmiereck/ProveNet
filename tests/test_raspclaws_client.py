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
    CMD_FORWARD,
    CMD_FORWARD_LEFT_ARC,
    CMD_FORWARD_RIGHT_ARC,
    CMD_LEFT,
    CMD_LOOK_DOWN,
    CMD_LOOK_HOME,
    CMD_LOOK_LEFT,
    CMD_LOOK_RIGHT,
    CMD_LOOK_UP,
    CMD_RIGHT,
    CMD_SERVO_STANDBY,
    CMD_SERVO_WAKEUP,
    CMD_SET_ARC_FACTOR,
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


def test_raspclaws_standby_filters_stale_status_and_avoids_coalescing() -> None:
    srv = _MockRaspClawsServer()
    try:
        with RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.08, standby_on_close=True) as robot:
            st0 = robot.standby()
            robot.wakeup()
            robot.forward()
            st1 = robot.standby(wait_timeout=0.8, retries=2)
            assert st0 == STATUS_SERVO_STANDBY
            assert st1 == STATUS_SERVO_STANDBY
            assert srv.received_cmds[-1] == CMD_SERVO_STANDBY
            assert all(c in (CMD_SERVO_STANDBY, CMD_SERVO_WAKEUP, "forward") for c in srv.received_cmds)
    finally:
        srv.close()


def test_raspclaws_controller_deadband_eliminates_vertical_jitter() -> None:
    ctrl = RaspClawsServoController(
        robot=None, detector_mode="color_red", dry_run=True, deadband_r=1, deadband_c=1
    )
    try:
        for rr, cc, exp_cmds, exp_state in (
            (5, 6, [], "LOCKED"),
            (6, 6, [], "LOCKED"),
            (7, 6, [], "LOCKED"),
            (6, 7, [], "LOCKED"),
            (4, 6, [CMD_LOOK_UP], "TRACKING"),
            (6, 8, [CMD_LOOK_RIGHT], "TRACKING"),
        ):
            rgb, _ = render_real_pixel_camera_frame(rr, cc, 2, 12, 12, 120, 160, regime="clean_rgb")
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            out = ctrl.step_from_frame(bgr)
            assert out["active_lock"] is True
            assert out["planned_cmds"] == exp_cmds
            assert out["state"] == exp_state

        # Warmes Holz ohne rotes Objekt (BGR=(30,50,75), red_excess=25 < min_response 55) wird abgewiesen
        wood = np.full((120, 160, 3), (30, 50, 75), dtype=np.uint8)
        wood[:40, :40, :] = (20, 35, 65)
        out_wood = ctrl.step_from_frame(wood)
        assert out_wood["active_lock"] is False
    finally:
        ctrl.close()


def test_raspclaws_autonomous_head_search_and_body_turn_pulse() -> None:
    srv = _MockRaspClawsServer()
    try:
        with (
            RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot,
            RaspClawsServoController(
                robot=robot,
                detector_mode="color_red",
                dry_run=False,
                cmd_interval_sec=0.0,
                enable_search=True,
                allow_body_turn=True,
                search_after_lost_frames=2,
                search_head_span=1,
                body_turn_sec=0.06,
                wakeup_settle_sec=0.02,
                stop_settle_sec=0.02,
                idle_standby_sec=0.0,
            ) as ctrl,
        ):
            blank = np.full((120, 160, 3), 24, dtype=np.uint8)
            states: list[str] = []
            for _ in range(18):
                st = ctrl.step_from_frame(blank)
                states.append(st["state"])
            assert "IDLE_NO_TARGET" in states
            assert "SCAN_HEAD" in states
            assert "SCAN_BODY" in states
            # Nach weichem Start muss erst wakeup, dann left und TS kommen; in kurzen Suchpausen kein vorschnelles standby!
            i_wake = srv.received_cmds.index(CMD_SERVO_WAKEUP)
            i_left = srv.received_cmds.index(CMD_LEFT)
            i_ts = srv.received_cmds.index(CMD_TURN_STOP)
            assert i_wake < i_left < i_ts
            assert CMD_SERVO_STANDBY not in srv.received_cmds[i_wake:]
    finally:
        srv.close()


def test_raspclaws_head_pan_tracking_and_gaze_to_body_alignment() -> None:
    rgb, _ = render_real_pixel_camera_frame(6, 6, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    srv = _MockRaspClawsServer(initial_bgr=bgr)
    try:
        with (
            RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot,
            RaspClawsServoController(
                robot=robot,
                detector_mode="color_red",
                dry_run=False,
                cmd_interval_sec=0.0,
                deadband_r=1,
                deadband_c=1,
                align_body_to_head=True,
                align_delay_sec=0.15,
                align_deadband_steps=2,
                align_cooldown_sec=0.60,
                align_stop_steps=1,
                min_align_turn_sec=0.04,
                max_align_turn_sec=0.25,
                wakeup_settle_sec=0.02,
                stop_settle_sec=0.02,
                idle_standby_sec=0.0,
            ) as ctrl,
        ):
            for _ in range(3):
                robot.look_right()
            assert robot.head_pan_steps == 3

            # 1) Sofort beim Lock: nur Countdown, noch kein Bein-Wakeup (kein Zappeln!)
            st0 = ctrl.step_from_frame(bgr)
            assert st0["state"] == "LOCKED"
            assert st0["align_countdown_sec"] is not None and st0["align_countdown_sec"] > 0.0
            assert CMD_SERVO_WAKEUP not in srv.received_cmds

            # 2) Nach Verzögerung: startet nicht-blockierend ALIGN_BODY und hält pan=+3 über wakeup ohne lookRight-Twitch!
            time.sleep(0.18)
            n_before_wake = len(srv.received_cmds)
            st1 = ctrl.step_from_frame(bgr)
            assert st1["state"] == "ALIGN_BODY"
            assert CMD_RIGHT in st1["sent_cmds"]
            assert robot.head_pan_steps == 3
            # Pi behält Kopf in Move.wakeup() selbstständig -> kein extra lookRight-Restore nach wakeup!
            assert CMD_LOOK_RIGHT not in srv.received_cmds[n_before_wake:]

            # 3) Sicherheits-Timeout / Stop beendet Turn sicher (TS), Beine bleiben zunächst steif auf 6 Füßen
            time.sleep(0.28)
            st2 = ctrl.step_from_frame(bgr)
            assert st2["state"] == "ALIGN_STOP"
            assert srv.received_cmds[-1] == CMD_TURN_STOP
            assert robot._awake is True

            # 4) look_home() setzt head_pan_steps sauber auf 0 zurück; innerhalb Cooldown kein Nachzappeln
            robot.look_home()
            assert robot.head_pan_steps == 0
            for _ in range(3):
                robot.look_right()
            st3 = ctrl.step_from_frame(bgr)
            assert st3["state"] == "LOCKED"
            assert st3["align_countdown_sec"] is None
    finally:
        srv.close()


def test_raspclaws_nonblocking_align_tracks_head_during_turn_and_reverses() -> None:
    rgb_c, _ = render_real_pixel_camera_frame(6, 6, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_c = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2BGR)
    rgb_l, _ = render_real_pixel_camera_frame(6, 3, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_l = cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR)
    rgb_r, _ = render_real_pixel_camera_frame(6, 9, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_r = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)

    srv = _MockRaspClawsServer(initial_bgr=bgr_c)
    try:
        with (
            RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot,
            RaspClawsServoController(
                robot=robot,
                detector_mode="color_red",
                dry_run=False,
                cmd_interval_sec=0.0,
                deadband_r=1,
                deadband_c=1,
                align_body_to_head=True,
                align_delay_sec=0.05,
                align_deadband_steps=2,
                align_cooldown_sec=0.50,
                align_stop_steps=1,
                min_align_turn_sec=0.04,
                max_align_turn_sec=2.0,
                align_reverse_delay_sec=0.05,
                wakeup_settle_sec=0.02,
                stop_settle_sec=0.02,
                idle_standby_sec=0.0,
            ) as ctrl,
        ):
            # Ausgangslage: Ziel rechts (pan = +3) -> startet ALIGN_BODY nach rechts
            for _ in range(3):
                robot.look_right()
            _ = ctrl.step_from_frame(bgr_c)
            time.sleep(0.07)
            st_go = ctrl.step_from_frame(bgr_c)
            assert st_go["state"] == "ALIGN_BODY"
            assert CMD_RIGHT in st_go["sent_cmds"]

            # Während Körper dreht: Ziel wandert relativ nach links -> Kopf verfolgt nach links (+3 -> +2 -> +1)!
            st_t1 = ctrl.step_from_frame(bgr_l)
            assert st_t1["state"] == "ALIGN_BODY"
            assert CMD_LOOK_LEFT in st_t1["sent_cmds"]
            assert robot.head_pan_steps == 2

            st_t2 = ctrl.step_from_frame(bgr_l)
            assert robot.head_pan_steps == 1

            # Jetzt ist Kamera bei pan=+1 wieder gerade auf Ziel (6,6) -> automatisches ALIGN_DONE (ohne Bein-Einknicken)!
            time.sleep(0.05)
            st_done = ctrl.step_from_frame(bgr_c)
            assert st_done["state"] == "ALIGN_DONE"
            assert srv.received_cmds[-1] == CMD_TURN_STOP
            assert robot._awake is True

            # Richtungswechsel-Test: bei pan=+3 nach rechts losdrehen, dann Ziel auf linke Seite ziehen (pan <= -2)
            time.sleep(0.55)
            for _ in range(2):
                robot.look_right()  # pan +1 -> +3
            _ = ctrl.step_from_frame(bgr_c)
            time.sleep(0.07)
            st_r = ctrl.step_from_frame(bgr_c)
            assert st_r["state"] == "ALIGN_BODY"
            # Kopf folgt massiv nach links bis pan = -2
            for _ in range(5):
                ctrl.step_from_frame(bgr_l)
            assert robot.head_pan_steps == -2
            time.sleep(0.07)
            st_rev = ctrl.step_from_frame(bgr_c)
            assert st_rev["state"] == "ALIGN_BODY"
            assert CMD_LEFT in st_rev["sent_cmds"]
            ctrl.abort_alignment(standby=True)
            _ = bgr_r
    finally:
        srv.close()


def test_raspclaws_nonblocking_approach_walks_and_stops_on_arrival_or_lost() -> None:
    # Kleines Ziel in (6,6): fill < 0.30; grosses nahes Ziel: fill >= 0.30 mit Peak in der Mitte
    rgb_far, _ = render_real_pixel_camera_frame(6, 6, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_far = cv2.cvtColor(rgb_far, cv2.COLOR_RGB2BGR)

    bgr_near = np.full((120, 160, 3), (18, 18, 18), dtype=np.uint8)
    bgr_near[20:100, 35:125] = (10, 10, 95)   # grosses nahes Objekt (~38 % Flaeche -> hex >= 55)
    bgr_near[52:68, 70:90] = (5, 5, 250)      # klarer Zentral-Peak für Peak-Skeleton Lock
    blank = np.full((120, 160, 3), 24, dtype=np.uint8)

    srv = _MockRaspClawsServer(initial_bgr=bgr_far)
    try:
        with (
            RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot,
            RaspClawsServoController(
                robot=robot,
                detector_mode="color_red",
                sensitivity=0.35,
                dry_run=False,
                cmd_interval_sec=0.0,
                deadband_r=1,
                deadband_c=1,
                enable_approach=True,
                approach_delay_sec=0.05,
                approach_stop_fill=0.30,
                max_approach_sec=1.5,
                approach_lost_stop_sec=0.06,
                align_cooldown_sec=0.15,
                wakeup_settle_sec=0.02,
                stop_settle_sec=0.02,
                idle_standby_sec=0.0,
            ) as ctrl,
        ):
            # 1) Kleines Ziel mittig -> nach approach_delay startet Vorwärtslauf
            st0 = ctrl.step_from_frame(bgr_far)
            assert st0["state"] == "LOCKED"
            assert st0["target_fill"] < 0.30
            time.sleep(0.07)
            st_walk = ctrl.step_from_frame(bgr_far)
            assert st_walk["state"] == "APPROACH_WALK"
            assert CMD_FORWARD in st_walk["sent_cmds"]

            # 2) Ziel kommt nah (fill >= 0.30) -> ARRIVED + DS (Beine bleiben zunächst stabil stehen!)
            st_arr = ctrl.step_from_frame(bgr_near)
            assert st_arr["target_fill"] >= 0.30
            assert st_arr["state"] == "ARRIVED"
            assert srv.received_cmds[-1] == CMD_DIRECTION_STOP
            assert robot._awake is True

            # 3) Nach Cooldown erneut loslaufen, dann Ziel verlieren -> Dead-Man Stopp APPROACH_STOP
            time.sleep(0.18)
            _ = ctrl.step_from_frame(bgr_far)
            time.sleep(0.07)
            st_walk2 = ctrl.step_from_frame(bgr_far)
            assert st_walk2["state"] == "APPROACH_WALK"
            _ = ctrl.step_from_frame(blank)
            time.sleep(0.08)
            st_lost = ctrl.step_from_frame(blank)
            assert st_lost["state"] == "APPROACH_STOP"
            assert srv.received_cmds[-1] == CMD_DIRECTION_STOP
            assert robot._awake is True
    finally:
        srv.close()


def test_raspclaws_approach_arrives_even_when_target_fills_entire_frame() -> None:
    """Wenn rote Nahaufnahme fast das ganze Bild füllt (geringer Innenkontrast -> active_lock False),
    muss der Controller anhand target_fill >= approach_stop_fill trotzdem ARRIVED auslösen statt weiterzulaufen/wegzuscannen."""
    rgb_far, _ = render_real_pixel_camera_frame(6, 6, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_far = cv2.cvtColor(rgb_far, cv2.COLOR_RGB2BGR)
    bgr_solid = np.full((120, 160, 3), (5, 5, 220), dtype=np.uint8)

    srv = _MockRaspClawsServer(initial_bgr=bgr_far)
    try:
        with (
            RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot,
            RaspClawsServoController(
                robot=robot,
                detector_mode="color_red",
                sensitivity=0.35,
                dry_run=False,
                cmd_interval_sec=0.0,
                deadband_r=1,
                deadband_c=1,
                enable_search=True,
                enable_approach=True,
                approach_delay_sec=0.05,
                approach_stop_fill=0.50,
                max_approach_sec=2.0,
                approach_lost_stop_sec=0.06,
                align_cooldown_sec=0.15,
                wakeup_settle_sec=0.02,
                stop_settle_sec=0.02,
                idle_standby_sec=0.0,
            ) as ctrl,
        ):
            _ = ctrl.step_from_frame(bgr_far)
            time.sleep(0.07)
            st_walk = ctrl.step_from_frame(bgr_far)
            assert st_walk["state"] == "APPROACH_WALK"

            st_arr = ctrl.step_from_frame(bgr_solid)
            assert st_arr["target_fill"] >= 0.50
            assert st_arr["state"] == "ARRIVED"
            assert srv.received_cmds[-1] == CMD_DIRECTION_STOP
            assert robot._awake is True

            # Auch im Ruhezustand direkt vor der einfarbig roten Wand darf kein SCAN_HEAD starten
            st_idle_arr = ctrl.step_from_frame(bgr_solid)
            assert st_idle_arr["state"] == "ARRIVED"
    finally:
        srv.close()


def test_raspclaws_approach_steers_with_forward_arcs_and_hard_align() -> None:
    """Beim Hinlaufen muss leichte Abweichung nahtlos via forwardRightArc/forwardLeftArc korrigiert werden
    (ohne DS/standby), während große Abweichung (>= approach_hard_align_steps) auf ALIGN_BODY schaltet."""
    rgb_c, _ = render_real_pixel_camera_frame(6, 6, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_c = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2BGR)
    rgb_r, _ = render_real_pixel_camera_frame(6, 9, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_r = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)
    rgb_l, _ = render_real_pixel_camera_frame(6, 3, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_l = cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR)

    srv = _MockRaspClawsServer(initial_bgr=bgr_c)
    try:
        with (
            RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot,
            RaspClawsServoController(
                robot=robot,
                detector_mode="color_red",
                sensitivity=0.35,
                dry_run=False,
                cmd_interval_sec=0.0,
                deadband_r=1,
                deadband_c=1,
                align_body_to_head=False,
                enable_approach=True,
                approach_delay_sec=0.05,
                approach_stop_fill=0.50,
                max_approach_sec=4.0,
                approach_lost_stop_sec=0.5,
                align_cooldown_sec=0.10,
                wakeup_settle_sec=0.02,
                stop_settle_sec=0.02,
                idle_standby_sec=0.0,
                approach_arc_steps=2,
                approach_hard_align_steps=4,
                approach_arc_factor=0.70,
                gait_switch_min_sec=0.05,
            ) as ctrl,
        ):
            _ = ctrl.step_from_frame(bgr_c)
            time.sleep(0.075)
            st_walk = ctrl.step_from_frame(bgr_c)
            assert st_walk["state"] == "APPROACH_WALK"
            assert st_walk["approach_gait"] == "forward"
            time.sleep(0.03)
            assert f"{CMD_SET_ARC_FACTOR}0.70" in srv.received_cmds
            assert CMD_FORWARD in srv.received_cmds

            # Ziel driftet nach rechts -> pan=+2 -> Rechtsbogen (ohne DS/standby)
            time.sleep(0.06)
            _ = ctrl.step_from_frame(bgr_r)
            st_r_arc = ctrl.step_from_frame(bgr_r)
            assert robot.head_pan_steps == 2
            assert st_r_arc["state"] == "APPROACH_WALK"
            assert st_r_arc["approach_gait"] == "right_arc"
            assert CMD_FORWARD_RIGHT_ARC in st_r_arc["sent_cmds"]
            assert CMD_DIRECTION_STOP not in srv.received_cmds
            assert CMD_SERVO_STANDBY not in srv.received_cmds

            # Zurück zur Mitte (pan: +2 -> +1 -> 0) -> wieder geradeaus forward
            time.sleep(0.06)
            st_fwd1 = ctrl.step_from_frame(bgr_l)
            st_fwd2 = ctrl.step_from_frame(bgr_l)
            assert robot.head_pan_steps == 0
            assert st_fwd2["approach_gait"] == "forward"
            assert CMD_FORWARD in (st_fwd1["sent_cmds"] + st_fwd2["sent_cmds"])

            # Drift nach links -> pan=-2 -> Linksbogen
            time.sleep(0.06)
            _ = ctrl.step_from_frame(bgr_l)
            st_l_arc = ctrl.step_from_frame(bgr_l)
            assert robot.head_pan_steps == -2
            assert st_l_arc["approach_gait"] == "left_arc"
            assert CMD_FORWARD_LEFT_ARC in st_l_arc["sent_cmds"]
            assert CMD_DIRECTION_STOP not in srv.received_cmds

            # Massiver Drift nach rechts -> pan >= +4 -> DS + right (ALIGN_BODY), weiterhin kein standby!
            st_align: dict[str, object] = {}
            for _ in range(6):
                st_align = ctrl.step_from_frame(bgr_r)
            assert robot.head_pan_steps >= 4
            assert st_align["state"] == "ALIGN_BODY"
            time.sleep(0.03)
            assert srv.received_cmds[-2:] == [CMD_DIRECTION_STOP, CMD_RIGHT]
            assert CMD_SERVO_STANDBY not in srv.received_cmds
    finally:
        srv.close()


def test_raspclaws_idle_standby_waits_for_calm_rest_never_in_short_pauses() -> None:
    """In kurzen Übergängen (ALIGN_DONE, ARRIVED) bleiben Beine steif auf 6 Füßen;
    erst nach idle_standby_sec ruhigem Stand wird servo_standby gesendet."""
    rgb_c, _ = render_real_pixel_camera_frame(6, 6, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_c = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2BGR)
    rgb_l, _ = render_real_pixel_camera_frame(6, 3, 2, 12, 12, 120, 160, regime="clean_rgb")
    bgr_l = cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR)

    bgr_near = np.full((120, 160, 3), (18, 18, 18), dtype=np.uint8)
    bgr_near[20:100, 35:125] = (10, 10, 95)
    bgr_near[52:68, 70:90] = (5, 5, 250)

    srv = _MockRaspClawsServer(initial_bgr=bgr_c)
    try:
        with (
            RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot,
            RaspClawsServoController(
                robot=robot,
                detector_mode="color_red",
                sensitivity=0.35,
                dry_run=False,
                cmd_interval_sec=0.0,
                deadband_r=1,
                deadband_c=1,
                align_body_to_head=True,
                align_delay_sec=0.04,
                align_deadband_steps=2,
                align_stop_steps=1,
                min_align_turn_sec=0.03,
                max_align_turn_sec=2.0,
                align_cooldown_sec=0.05,
                enable_approach=True,
                approach_delay_sec=0.04,
                approach_stop_fill=0.30,
                wakeup_settle_sec=0.02,
                stop_settle_sec=0.02,
                idle_standby_sec=0.15,
            ) as ctrl,
        ):
            for _ in range(3):
                robot.look_right()
            _ = ctrl.step_from_frame(bgr_c)
            time.sleep(0.05)
            st_turn = ctrl.step_from_frame(bgr_c)
            assert st_turn["state"] == "ALIGN_BODY"

            # Körper dreht zum Ziel -> Kopf geht auf pan=+1 zurück -> ALIGN_DONE ohne Standby!
            _ = ctrl.step_from_frame(bgr_l)
            _ = ctrl.step_from_frame(bgr_l)
            time.sleep(0.04)
            st_done = ctrl.step_from_frame(bgr_c)
            assert st_done["state"] == "ALIGN_DONE"
            assert robot._awake is True
            assert CMD_SERVO_STANDBY not in srv.received_cmds

            # Danach sofort Hinlaufen bis ARRIVED -> weiterhin kein vorzeitiges standby
            st_relock = ctrl.step_from_frame(bgr_c)
            assert st_relock["state"] == "LOCKED"
            time.sleep(0.05)
            st_walk = ctrl.step_from_frame(bgr_c)
            assert st_walk["state"] == "APPROACH_WALK"
            st_arr = ctrl.step_from_frame(bgr_near)
            assert st_arr["state"] == "ARRIVED"
            assert robot._awake is True
            assert CMD_SERVO_STANDBY not in srv.received_cmds

            # Erster ruhiger Stand startet Idle-Timer (noch wach); nach >= 0.15s folgt servo_standby
            st_rest1 = ctrl.step_from_frame(bgr_near)
            assert st_rest1["state"] == "ARRIVED"
            assert st_rest1["legs_awake"] is True
            time.sleep(0.18)
            st_rest2 = ctrl.step_from_frame(bgr_near)
            assert st_rest2["state"] == "ARRIVED"
            assert CMD_SERVO_STANDBY in st_rest2["sent_cmds"]
            assert st_rest2["legs_awake"] is False
            assert robot._awake is False
    finally:
        srv.close()
