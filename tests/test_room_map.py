"""Tests für Ziele 3 & 4: Latent-Space Raumkarte, Persistenz, Relokalisation & ProveNet-Wellenplanung."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from src.room_map import (
    NumpySpecialistAdapter,
    RoomMap,
    ShapeColorLatentEncoder,
    draw_room_map_panel,
    sample_warped_fovea_rgb,
)


def _make_object_frame(
    shape: str,
    bgr_color: tuple[int, int, int],
    bg_color: tuple[int, int, int] = (34, 38, 42),
    shift: tuple[int, int] = (0, 0),
    scale: float = 1.0,
) -> np.ndarray:
    img = np.full((180, 240, 3), bg_color, dtype=np.uint8)
    cx = 120 + int(shift[0])
    cy = 90 + int(shift[1])
    if shape == "circle":
        cv2.circle(img, (cx, cy), max(8, int(round(24 * scale))), bgr_color, -1)
    elif shape == "tall_bar":
        hw = max(4, int(round(9 * scale)))
        hh = max(10, int(round(34 * scale)))
        cv2.rectangle(img, (cx - hw, cy - hh), (cx + hw, cy + hh), bgr_color, -1)
    elif shape == "wide_bar":
        hw = max(10, int(round(34 * scale)))
        hh = max(4, int(round(9 * scale)))
        cv2.rectangle(img, (cx - hw, cy - hh), (cx + hw, cy + hh), bgr_color, -1)
    elif shape == "l_shape":
        t = max(5, int(round(10 * scale)))
        h_arm = max(14, int(round(34 * scale)))
        w_arm = max(14, int(round(32 * scale)))
        cv2.rectangle(img, (cx - w_arm // 2, cy - h_arm // 2), (cx - w_arm // 2 + t, cy + h_arm // 2), bgr_color, -1)
        cv2.rectangle(img, (cx - w_arm // 2, cy + h_arm // 2 - t), (cx + w_arm // 2, cy + h_arm // 2), bgr_color, -1)
    else:
        raise ValueError(f"Unknown shape: {shape}")
    return img


def _make_pano_view(hue_offset_deg: float, pattern_id: int) -> np.ndarray:
    img = np.full((120, 160, 3), (28, 30, 34), dtype=np.uint8)
    hsv_px = np.uint8([[[int((hue_offset_deg / 2.0) % 180), 210, 220]]])
    bgr = tuple(int(c) for c in cv2.cvtColor(hsv_px, cv2.COLOR_HSV2BGR)[0, 0])
    if pattern_id == 0:
        cv2.rectangle(img, (15, 25), (60, 95), bgr, -1)
        cv2.line(img, (75, 20), (145, 100), (220, 220, 220), 3)
    elif pattern_id == 1:
        cv2.circle(img, (115, 45), 22, bgr, -1)
        cv2.rectangle(img, (20, 75), (90, 105), (200, 190, 120), -1)
    elif pattern_id == 2:
        cv2.rectangle(img, (55, 15), (105, 100), bgr, -1)
        cv2.circle(img, (30, 40), 14, (140, 220, 220), -1)
    elif pattern_id == 3:
        cv2.rectangle(img, (20, 20), (140, 48), bgr, -1)
    else:
        cv2.circle(img, (40, 80), 18, bgr, -1)
        cv2.rectangle(img, (100, 50), (145, 105), (180, 140, 230), -1)
    return img


def test_warped_fovea_32x32_and_shape_color_latent_distinguishes_objects() -> None:
    enc = ShapeColorLatentEncoder(fovea_size=32)

    red_circle = _make_object_frame("circle", (15, 15, 230))
    red_circle_shifted = _make_object_frame("circle", (18, 18, 225), shift=(6, -4), scale=0.88)
    blue_circle = _make_object_frame("circle", (230, 20, 15))
    red_tall = _make_object_frame("tall_bar", (15, 15, 230))
    red_l = _make_object_frame("l_shape", (15, 15, 230))

    fovea = sample_warped_fovea_rgb(red_circle, size=32)
    assert fovea.shape == (3, 32, 32)
    assert fovea.dtype == np.uint8

    e_rc = enc.encode_object(red_circle)
    e_rc2 = enc.encode_object(red_circle_shifted)
    e_bc = enc.encode_object(blue_circle)
    e_rt = enc.encode_object(red_tall)
    e_rl = enc.encode_object(red_l)

    assert e_rc["latent"].shape == (20,)
    assert e_rc["view_latent"].shape == (32,)
    assert abs(float(np.linalg.norm(e_rc["latent"])) - 1.0) < 1e-5
    assert e_rc["shape_hint"] == "rund"
    assert e_rt["shape_hint"] == "hoch"
    assert e_rl["shape_hint"] == "konkav"

    sim_same = float(np.dot(e_rc["latent"], e_rc2["latent"]))
    sim_diff_color = float(np.dot(e_rc["latent"], e_bc["latent"]))
    sim_diff_shape_tall = float(np.dot(e_rc["latent"], e_rt["latent"]))
    sim_diff_shape_l = float(np.dot(e_rc["latent"], e_rl["latent"]))

    assert sim_same > 0.94
    assert sim_same - sim_diff_color > 0.25
    assert sim_same - sim_diff_shape_tall > 0.08
    assert sim_same - sim_diff_shape_l > 0.08

    # NetResearch-kompatibler Spezialist-Adapter (.npz Weights -> L2-Latent)
    rng = np.random.default_rng(123)
    w0 = rng.normal(0.0, 0.05, size=(3 * 32 * 32, 16)).astype(np.float32)
    b0 = np.zeros(16, dtype=np.float32)
    adapter = NumpySpecialistAdapter(layers=[(w0, b0)], fovea_size=32)
    res_ad = adapter.encode_object(red_circle)
    assert res_ad["latent"].shape == (16,)
    assert abs(float(np.linalg.norm(res_ad["latent"])) - 1.0) < 1e-5


def test_room_map_create_update_and_json_persistence(tmp_path: Path) -> None:
    rm = RoomMap(grid_h=12, grid_w=12, cell_size_m=0.25)

    red_circle = _make_object_frame("circle", (10, 10, 235))
    blue_tall = _make_object_frame("tall_bar", (235, 25, 15))
    green_wide = _make_object_frame("wide_bar", (20, 220, 20))

    rm.set_pose(0.0, 0.0, 0.0)
    n1, new1, _ = rm.observe_frame_object(red_circle, pan_steps=0, target_fill=0.16)
    n2, new2, _ = rm.observe_frame_object(blue_tall, pan_steps=6, target_fill=0.22)
    rm.update_pose_odometry(dx_forward_m=0.35, d_heading_deg=-35.0)
    n3, new3, _ = rm.observe_frame_object(green_wide, pan_steps=-4, target_fill=0.25)
    assert new1 and new2 and new3
    assert len(rm.landmarks) == 3

    # Wiederbeobachtung derselben Landmarke aus leicht anderem Winkel -> Update statt Duplikat
    rm.set_pose(0.05, 0.0, 4.0)
    red_circle_2 = _make_object_frame("circle", (14, 14, 230), shift=(4, 2))
    n1_up, new1_up, sim_up = rm.observe_frame_object(red_circle_2, pan_steps=-1, target_fill=0.18)
    assert not new1_up
    assert n1_up.landmark_id == n1.landmark_id
    assert n1_up.observations == 2
    assert sim_up >= 0.84
    assert len(rm.landmarks) == 3

    rm.record_place({-6: _make_pano_view(0, 0), 0: _make_pano_view(60, 1), 6: _make_pano_view(120, 2)})
    rm.set_pose(0.50, 0.25, 90.0)
    rm.record_place({-6: _make_pano_view(180, 3), 0: _make_pano_view(240, 4), 6: _make_pano_view(300, 0)})
    assert len(rm.places) == 2

    map_path = tmp_path / "room_map.json"
    rm.save(map_path)
    loaded = RoomMap.load(map_path)
    assert loaded.grid_h == 12 and loaded.grid_w == 12
    assert len(loaded.landmarks) == 3
    assert len(loaded.places) == 2
    assert np.array_equal(loaded.occupancy, rm.occupancy)
    assert np.allclose(loaded.landmarks[n2.landmark_id].latent, rm.landmarks[n2.landmark_id].latent, atol=1e-5)


def test_room_map_relocalization_landmark_constellation_and_panorama() -> None:
    rm = RoomMap(grid_h=12, grid_w=12, cell_size_m=0.25)

    # Drei klar verschiedene Objekte in bekannter Roboter-Startpose (0, 0, 0) merken
    obj_a = _make_object_frame("circle", (10, 10, 235))
    obj_b = _make_object_frame("tall_bar", (235, 20, 15))
    obj_c = _make_object_frame("wide_bar", (20, 215, 25))
    rm.set_pose(0.0, 0.0, 0.0)
    lm_a, _, _ = rm.observe_frame_object(obj_a, pan_steps=-6, target_fill=0.12)  # -42 deg
    lm_b, _, _ = rm.observe_frame_object(obj_b, pan_steps=0, target_fill=0.15)   # 0 deg
    lm_c, _, _ = rm.observe_frame_object(obj_c, pan_steps=6, target_fill=0.12)   # +42 deg

    # Zusätzlich Panorama-Ortsring bei (0.4, 0.2, 30 deg) mit Pan-Winkeln -84..+84 deg
    rm.set_pose(0.40, 0.20, 30.0)
    place_views = {
        -12: _make_pano_view(0, 0),
        -6: _make_pano_view(60, 1),
        0: _make_pano_view(120, 2),
        6: _make_pano_view(180, 3),
        12: _make_pano_view(240, 4),
    }
    place = rm.record_place(place_views)

    # --- Test 4a: Entführter Roboter an (0.20, -0.15, heading=90 deg), ohne Vorwissen ---
    true_pose = (0.20, -0.15, 90.0)
    obs_kidnapped = []
    for lm, frame in ((lm_a, obj_a), (lm_b, obj_b), (lm_c, obj_c)):
        dx = lm.pos_xy[0] - true_pose[0]
        dy = lm.pos_xy[1] - true_pose[1]
        dist = math.hypot(dx, dy)
        world_deg = math.degrees(math.atan2(dy, dx))
        rel_deg = (world_deg - true_pose[2] + 180.0) % 360.0 - 180.0
        obs_kidnapped.append({"frame_bgr": frame, "rel_bearing_deg": rel_deg, "est_dist_m": dist})

    rm.set_pose(-1.0, 1.0, -140.0)  # komplett falsche Odometrie!
    loc_lm = rm.localize(observed_objects=obs_kidnapped, update_robot_pose=True)
    assert loc_lm.method in ("landmark_constellation", "fused")
    assert loc_lm.confidence >= 0.80
    assert len(loc_lm.matched_landmarks) == 3
    assert math.hypot(loc_lm.pos_xy[0] - true_pose[0], loc_lm.pos_xy[1] - true_pose[1]) < 0.08
    err_h = abs((loc_lm.heading_deg - true_pose[2] + 180.0) % 360.0 - 180.0)
    assert err_h < 6.0

    # --- Test 4b: Reine rotationsinvariante Panorama-Relokalisation (+42 deg verdreht) ---
    rm.set_pose(-0.9, -0.9, -110.0)  # wieder falsche Odometrie
    # Roboter blickt um +6 Pan-Schritte (+42 deg) weiter rechts -> Blick bei -6 entspricht Stored 0!
    rotated_views = {-12: _make_pano_view(60, 1), -6: _make_pano_view(120, 2), 0: _make_pano_view(180, 3)}
    loc_pano = rm.localize(pan_frames=rotated_views, observed_objects=None, update_robot_pose=True)
    assert loc_pano.method == "panorama_place"
    assert loc_pano.best_place_id == place.place_id
    assert loc_pano.confidence >= 0.85
    assert math.hypot(loc_pano.pos_xy[0] - 0.40, loc_pano.pos_xy[1] - 0.20) < 0.05
    # Geschätztes Heading nahe 30 + 42 = 72 deg (Quantisierung 15 deg -> <= 12 deg Fehler)
    err_pano_h = abs((loc_pano.heading_deg - 72.0 + 180.0) % 360.0 - 180.0)
    assert err_pano_h <= 12.0


def test_room_map_provenet_wave_path_planning_and_renderer() -> None:
    rm = RoomMap(grid_h=12, grid_w=12, cell_size_m=0.25)
    # Vertikale Hinderniswand in Spalte 6 von Zeile 2..8 (lässt Umweg über Zeile 1 oder 9 offen)
    for r in range(2, 9):
        rm.set_cell_occupancy(r, 6, 0)

    plan = rm.plan_path_provenet(src_rc=(5, 3), dst_rc=(5, 9))
    assert plan["reachable"] is True
    path = plan["path_rc"]
    assert path[0] == (5, 3) and path[-1] == (5, 9)
    assert len(path) >= 8
    for r, c in path:
        assert rm.occupancy[r, c] != 0

    # Komplett geschlossene Wand in Spalte 6 von Rand 1..10 -> ProveNet muss unerreichbar melden
    rm.set_cell_occupancy(1, 6, 0)
    rm.set_cell_occupancy(9, 6, 0)
    rm.set_cell_occupancy(10, 6, 0)
    blocked_plan = rm.plan_path_provenet(src_rc=(5, 3), dst_rc=(5, 9))
    assert blocked_plan["reachable"] is False
    assert blocked_plan["path_rc"] == []

    # Renderer-Smoke
    img = draw_room_map_panel(rm, planned_path=path, width=340, height=250)
    assert img.shape == (250, 340, 3)
    assert img.dtype == np.uint8
