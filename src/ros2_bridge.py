"""ROS2-Bridge (und Offline-Loopback) für Hexapod Kamera-Visual-Servoing mit ProveNet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.camera_frontend import HexRetinaConfig, HexRetinaFrontend
from src.realtime_c99 import RealtimeProveNetEngine


@dataclass
class Ros2HexapodConfig:
    """Konfiguration der ROS2 Hexapod Kamera->Kopf-Servo Bridge."""

    image_topic: str = "/camera/image_raw"
    cmd_topic: str = "/hexapod/head_cmd"
    latent_topic: str = "/provenet/latent_debug"
    grid_height: int = 12
    grid_width: int = 12
    detector_mode: str = "color_red"
    extraction: str = "peak_skeleton"
    sensitivity: float = 0.55
    yaw_gain: float = 0.35
    pitch_gain: float = 0.25
    deadman_stop: bool = True


@dataclass
class MockRos2Image:
    """Leichtgewichtiger `sensor_msgs/Image` kompatibler Container für Offline-Tests."""

    height: int
    width: int
    encoding: str
    data: bytes


@dataclass
class MockRos2Twist:
    """Leichtgewichtiger `geometry_msgs/Twist` kompatibler Steuerbefehl."""

    linear_x: float = 0.0
    linear_y: float = 0.0
    linear_z: float = 0.0
    angular_x: float = 0.0
    angular_y: float = 0.0
    angular_z: float = 0.0


def decode_ros2_image(msg: Any) -> tuple[np.ndarray, str]:
    """Dekodiert ein ROS2 `sensor_msgs/Image` oder `MockRos2Image` nach `(array, color_order)`."""
    h = int(msg.height)
    w = int(msg.width)
    enc = str(msg.encoding).lower()
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)

    if enc == "rgb8":
        return buf.reshape(h, w, 3), "rgb"
    if enc == "bgr8":
        return buf.reshape(h, w, 3), "bgr"
    if enc == "mono8":
        return buf.reshape(h, w), "bgr"
    raise ValueError(f"Unsupported ROS2 image encoding: {msg.encoding!r}")


class HexapodServoBridge:
    """Verbindet `HexRetinaFrontend` + `RealtimeProveNetEngine` (C99) mit ROS2-Nachrichten."""

    def __init__(self, config: Ros2HexapodConfig | None = None, prefer_c99: bool = True) -> None:
        self.cfg = Ros2HexapodConfig() if config is None else config
        self.frontend = HexRetinaFrontend(
            HexRetinaConfig(
                height=self.cfg.grid_height,
                width=self.cfg.grid_width,
                mode=self.cfg.detector_mode,
                extraction=self.cfg.extraction,
                sensitivity=self.cfg.sensitivity,
            )
        )
        self.engine = RealtimeProveNetEngine(
            height=self.cfg.grid_height,
            width=self.cfg.grid_width,
            prefer_c99=prefer_c99,
        )
        self.robot_r = self.cfg.grid_height // 2
        self.robot_c = self.cfg.grid_width // 2
        self.robot_ori = 3

    def process_image_msg(self, msg: Any, integrate_head_pose: bool = False) -> dict[str, Any]:
        """Verarbeitet ein eingehendes Kamerabild zu einem zertifizierten `Twist`-Befehl."""
        frame, color_order = decode_ros2_image(msg)
        fe = self.frontend.process_frame(frame, color_order=color_order)
        res = self.engine.step(fe["sensor_words"], self.robot_r, self.robot_c, self.robot_ori)

        active = bool(res["valid"] and res["target_ori"] >= 0)
        if self.cfg.deadman_stop and not active:
            cmd_r, cmd_c, cmd_ori = 0, 0, 0
        else:
            cmd_r = int(res["cmd_r"])
            cmd_c = int(res["cmd_c"])
            cmd_ori = int(res["cmd_ori"])

        if integrate_head_pose and active:
            self.robot_r = int(np.clip(self.robot_r + cmd_r, 1, self.cfg.grid_height - 2))
            self.robot_c = int(np.clip(self.robot_c + cmd_c, 1, self.cfg.grid_width - 2))
            self.robot_ori = int(np.clip(self.robot_ori + cmd_ori, 0, 3))

        twist = MockRos2Twist(
            angular_y=float(cmd_r) * float(self.cfg.pitch_gain),
            angular_z=-float(cmd_c) * float(self.cfg.yaw_gain),
        )
        packed_latent = ((int(res["l0_word"]) & 0xFFFF) << 16) | (int(res["l1_word"]) & 0xFFFF)
        return {
            "twist": twist,
            "packed_latent": packed_latent,
            "frontend": fe,
            "engine": res,
            "active_lock": active,
        }

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> HexapodServoBridge:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def run_ros2_node(cfg: Ros2HexapodConfig | None = None) -> None:
    """Startet den echten ROS2-Node (lädt `rclpy` erst zur Laufzeit)."""
    active_cfg = Ros2HexapodConfig() if cfg is None else cfg
    try:
        import rclpy  # type: ignore[import-not-found]
        from geometry_msgs.msg import Twist  # type: ignore[import-not-found]
        from rclpy.node import Node  # type: ignore[import-not-found]
        from sensor_msgs.msg import Image  # type: ignore[import-not-found]
        from std_msgs.msg import UInt32  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ROS2 (`rclpy`, `sensor_msgs`, `geometry_msgs`, `std_msgs`) ist in dieser Python-Umgebung "
            "nicht installiert. Für lokale Tests ohne ROS2 nutze `HexapodServoBridge` direkt mit `MockRos2Image`."
        ) from exc

    class _ProveNetHexapodNode(Node):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__("provenet_hexapod_servo")
            self.bridge = HexapodServoBridge(active_cfg)
            self.pub_cmd = self.create_publisher(Twist, active_cfg.cmd_topic, 10)
            self.pub_lat = self.create_publisher(UInt32, active_cfg.latent_topic, 10)
            self.sub_img = self.create_subscription(Image, active_cfg.image_topic, self._on_img, 10)

        def _on_img(self, msg: Any) -> None:
            out = self.bridge.process_image_msg(msg, integrate_head_pose=True)
            tw = Twist()
            tw.angular.y = out["twist"].angular_y
            tw.angular.z = out["twist"].angular_z
            self.pub_cmd.publish(tw)
            u = UInt32()
            u.data = int(out["packed_latent"])
            self.pub_lat.publish(u)

    rclpy.init()
    node = _ProveNetHexapodNode()
    try:
        rclpy.spin(node)
    finally:
        node.bridge.close()
        node.destroy_node()
        rclpy.shutdown()
