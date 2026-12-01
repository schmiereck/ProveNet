"""Tests für farbunabhängige Objekt-Entdeckung (24B ProveNet-CC), unüberwachte Klassenbildung & 360°-Scan."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path

import cv2
import numpy as np

from src.object_discovery import (
    LatentClassMemory,
    build_provenet_cc_segmenter_genome,
    discover_frame_proposals,
    segment_objects_provenet,
)
from src.raspclaws_client import (
    CMD_RIGHT,
    CMD_SERVO_STANDBY,
    CMD_SERVO_WAKEUP,
    CMD_TURN_STOP,
    RaspClaws,
)
from src.room_map import RoomMap, ShapeColorLatentEncoder, capture_360_room_scan, estimate_yaw_step_deg
from src.topology import HexGrid2D
from tests.test_raspclaws_client import _MockRaspClawsServer
from tests.test_room_map import _make_object_frame, _make_pano_view


def _bfs_connected_components_interior(mask: np.ndarray, topo: HexGrid2D) -> list[frozenset[int]]:
    h, w = mask.shape
    interior = mask.copy()
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False
    flat = interior.ravel()
    visited = np.zeros(topo.num_cells, dtype=bool)
    comps: list[frozenset[int]] = []
    for cid in range(topo.num_cells):
        if not flat[cid] or visited[cid]:
            continue
        q = deque([cid])
        visited[cid] = True
        cur_set = {cid}
        while q:
            u = q.popleft()
            for nb in topo.neighbors[u]:
                ni = int(nb)
                if flat[ni] and not visited[ni]:
                    visited[ni] = True
                    cur_set.add(ni)
                    q.append(ni)
        comps.append(frozenset(cur_set))
    return comps


def test_provenet_24byte_cc_segmenter_matches_exact_bfs_with_1cell_gaps() -> None:
    genome = build_provenet_cc_segmenter_genome(mod_len=16)
    assert genome.shape == (2, 16)
    active_cmds = int(np.sum(genome[0] != 0) + np.sum(genome[1] != 0))
    assert active_cmds == 16  # 16 × 12-Bit Befehle = 24.0 Bytes

    topo = HexGrid2D(12, 12)
    # 1) Gezielter 1-Zellen-Lückentest: zwei 2×2-Blöcke getrennt durch 1 Hintergrundzelle dürfen nie verschmelzen!
    gap_mask = np.zeros((12, 12), dtype=bool)
    gap_mask[3:5, 2:4] = True
    gap_mask[3:5, 5:7] = True  # Spalte 4 dazwischen ist komplett 0!
    labels_gap, props_gap = segment_objects_provenet(gap_mask, topo=topo, min_cells=2)
    assert len(props_gap) == 2
    assert int(np.sum(labels_gap[~gap_mask])) == 0  # Null-Leck garantiert

    # 2) 15 zufällige Multi-Objekt-Masken: bit-exakte Übereinstimmung mit HexGrid2D-BFS
    rng = np.random.default_rng(77)
    for _ in range(15):
        rand_mask = np.zeros((12, 12), dtype=bool)
        rand_mask[1:11, 1:11] = rng.random((10, 10)) < 0.34
        labels, props = segment_objects_provenet(rand_mask, topo=topo, min_cells=1)
        assert int(np.sum(labels[~rand_mask])) == 0  # Hintergrundzelle darf nie > 0 annehmen

        prov_sets = {frozenset(r * 12 + c for r, c in p.cells_rc) for p in props}
        bfs_sets = set(_bfs_connected_components_interior(rand_mask, topo))
        assert prov_sets == bfs_sets


def test_auto_salient_discovers_multicolor_objects_without_color_mode() -> None:
    """Ein einziges Kamerabild mit Rot, Blau und Grün muss komplett ohne Farbauswahl 3 Objekte liefern."""
    img = np.full((240, 320, 3), (38, 42, 46), dtype=np.uint8)
    # Links: roter Kreis
    cv2.circle(img, (68, 120), 24, (15, 15, 230), -1)
    # Mitte: blauer hoher Balken
    cv2.rectangle(img, (148, 74), (174, 166), (235, 30, 15), -1)
    # Rechts: grünes L
    cv2.rectangle(img, (226, 86), (242, 154), (20, 215, 25), -1)
    cv2.rectangle(img, (226, 138), (274, 154), (20, 215, 25), -1)

    labels, props = discover_frame_proposals(img, min_cells=2)
    assert labels.shape == (12, 12)
    assert len(props) >= 3

    xs = sorted(p.centroid_xy[0] for p in props[:3])
    assert xs[0] < 120.0
    assert 120.0 <= xs[1] <= 205.0
    assert xs[2] > 205.0


def test_unsupervised_class_memory_vigilance_merge_split_and_room_instances(tmp_path: Path) -> None:
    enc = ShapeColorLatentEncoder()
    rm = RoomMap(grid_h=12, grid_w=12, cell_size_m=0.25, encoder=enc)

    red_a = _make_object_frame("circle", (12, 12, 232))
    red_b = _make_object_frame("circle", (18, 16, 224), shift=(5, -3), scale=0.92)
    blue_t = _make_object_frame("tall_bar", (230, 25, 15))

    # Zwei gleich aussehende rote Kreise an unterschiedlichen Orten -> 2 Instanzen (obj_00, obj_01), 1 Klasse (class_00)
    rm.set_pose(-0.6, 0.0, 0.0)
    lm0, _, _ = rm.observe_frame_object(red_a, pan_steps=0, target_fill=0.35)
    rm.set_pose(0.6, 0.5, 90.0)
    lm1, _, _ = rm.observe_frame_object(red_b, pan_steps=0, target_fill=0.35)
    assert lm0.landmark_id != lm1.landmark_id
    assert lm0.class_id == lm1.class_id == "class_00"
    assert len(rm.class_memory.classes) == 1

    # Neuer blauer Balken -> eigene Klasse class_01
    rm.set_pose(0.0, -0.5, -90.0)
    lm2, _, _ = rm.observe_frame_object(blue_t, pan_steps=0, target_fill=0.35)
    assert lm2.class_id == "class_01"
    assert len(rm.class_memory.classes) == 2

    # Export von 32×32-Fovea-Trainingsdaten für NetResearch-Spezialist
    npz_path = rm.class_memory.export_fovea_dataset(tmp_path / "fovea_classes.npz")
    loaded_npz = np.load(npz_path)
    assert loaded_npz["foveas"].shape[0] == 3
    assert loaded_npz["foveas"].shape[1:] == (3, 32, 32)
    assert loaded_npz["class_ids"].tolist() == ["class_00", "class_00", "class_01"]

    # Persistenz inkl. class_memory & class_id
    map_file = tmp_path / "room_map_classes.json"
    rm.save(map_file)
    rm_loaded = RoomMap.load(map_file)
    assert len(rm_loaded.class_memory.classes) == 2
    assert rm_loaded.landmarks[lm1.landmark_id].class_id == "class_00"
    assert rm_loaded.landmarks[lm2.landmark_id].class_id == "class_01"

    # Schlaf-Konsolidierung: Merge + Split direkt prüfen
    mem = LatentClassMemory(vigilance=0.05, merge_threshold=0.92, split_threshold=0.80)
    v_red = enc.encode_object(red_a)["latent"]
    v_blue = enc.encode_object(blue_t)["latent"]
    # Mit niedriger Vigilanz (0.50) landen rot & blau erst fälschlich in EINER breiten Klasse
    for _ in range(3):
        mem.observe(v_red, (230, 15, 15), "rund")
        mem.observe(v_blue, (15, 25, 230), "hoch")
    assert len(mem.classes) == 1
    res_split = mem.consolidate()
    assert len(res_split["split"]) == 1
    assert len(mem.classes) == 2

    # Überlappende Klassen werden beim Consolidate wieder verschmolzen
    mem2 = LatentClassMemory(vigilance=0.9999, merge_threshold=0.92, split_threshold=0.75)
    mem2.observe(v_red, (230, 15, 15), "rund")
    v_red2 = enc.encode_object(red_b)["latent"]
    mem2.observe(v_red2, (224, 16, 18), "rund")
    assert len(mem2.classes) == 2
    res_merge = mem2.consolidate()
    assert len(res_merge["merged"]) == 1
    assert len(mem2.classes) == 1


def test_capture_360_room_scan_keeps_legs_stiff_between_sectors_and_relocalizes() -> None:
    """360°-Scan muss Beine zwischen den 4 Dreh-Sektoren steif halten, danach sauber standby schalten
    und eine verdrehte 360°-Relokalisation präzise ermöglichen."""
    frames_by_angle = {
        0: _make_pano_view(0, 0),
        90: _make_pano_view(90, 1),
        180: _make_pano_view(180, 2),
        -90: _make_pano_view(270, 3),
    }

    srv = _MockRaspClawsServer(initial_bgr=frames_by_angle[0])
    try:
        with RaspClaws("127.0.0.1", tcp_port=srv.tcp_port, zmq_port=srv.zmq_port, min_cmd_interval_sec=0.01) as robot:
            angles = capture_360_room_scan(
                robot,
                n_sectors=4,
                turn_sec=0.05,
                wakeup_settle_sec=0.02,
                stop_settle_sec=0.02,
                head_pans=(0,),
                step_delay_sec=0.03,
                sector_turn_deg=90.0,
                standby_after=True,
            )
            assert set(angles.keys()) == {0, 90, 180, -90}
            cmds = list(srv.received_cmds)
            assert cmds.count(CMD_SERVO_WAKEUP) == 1
            assert cmds.count(CMD_RIGHT) == 3
            assert cmds.count(CMD_TURN_STOP) == 3
            # Während der 3 Sektor-Drehungen darf kein Zwischen-standby gefeuert worden sein; genau 1 am Ende!
            i_wake = cmds.index(CMD_SERVO_WAKEUP)
            last_ts = len(cmds) - 1 - cmds[::-1].index(CMD_TURN_STOP)
            assert CMD_SERVO_STANDBY not in cmds[i_wake:last_ts]
            assert cmds[-1] == CMD_SERVO_STANDBY

            rm = RoomMap()
            rm.set_pose(0.30, 0.15, 0.0)
            place = rm.record_place(angle_frames=frames_by_angle)
            assert len(place.pan_views) == 4

            # Entführter Test mit um +180 deg gedrehten Blicken (0 -> 180, 90 -> -90, ...)
            rotated = {
                0: frames_by_angle[180],
                90: frames_by_angle[-90],
                180: frames_by_angle[0],
                -90: frames_by_angle[90],
            }
            rm.set_pose(-0.9, -0.9, -30.0)
            loc = rm.localize(angle_frames=rotated, update_robot_pose=True)
            assert loc.method == "panorama_place"
            assert loc.confidence >= 0.85
            assert math.hypot(loc.pos_xy[0] - 0.30, loc.pos_xy[1] - 0.15) < 0.05
            err_h = abs((loc.heading_deg - 180.0 + 180.0) % 360.0 - 180.0)
            assert err_h < 5.0
    finally:
        srv.close()


def test_visual_yaw_phase_correlate_and_360_scan_stops_at_target_angle() -> None:
    """Visuelles Yaw-Feedback via Phasenkorrelation stoppt jeden Sektor präzise bei ~90° und reagiert auf Stop-Signal."""
    rng = np.random.default_rng(19)
    hfov = 58.0
    view_w = 160
    px_per_deg = float(view_w) / hfov
    pano_w = int(round(360.0 * px_per_deg))
    pano_h = 120
    # Texturierter 360°-Streifen für eindeutige Phasenkorrelation
    pano = rng.integers(30, 220, size=(pano_h, pano_w, 3), dtype=np.uint8)
    pano = cv2.GaussianBlur(pano, (7, 7), 1.4)
    cv2.rectangle(pano, (90, 20), (140, 100), (20, 20, 230), -1)
    cv2.circle(pano, (310, 60), 28, (230, 40, 20), -1)
    cv2.rectangle(pano, (540, 30), (600, 95), (25, 220, 40), -1)

    def _render_yaw(yaw_deg: float) -> np.ndarray:
        x0 = int(round((yaw_deg % 360.0) * px_per_deg)) % pano_w
        if x0 + view_w <= pano_w:
            return pano[:, x0 : x0 + view_w].copy()
        part1 = pano[:, x0:]
        part2 = pano[:, : view_w - part1.shape[1]]
        return np.concatenate([part1, part2], axis=1)

    # 1) Direktprüfung estimate_yaw_step_deg bei exakter +15°-Drehung
    f0 = _render_yaw(10.0)
    f1 = _render_yaw(25.0)
    dyaw, resp = estimate_yaw_step_deg(f0, f1, hfov_deg=hfov)
    assert resp > 0.35
    assert abs(dyaw - 15.0) <= 2.5

    # 2) Mock-Roboter dreht pro capture_bgr während right() um +18° weiter -> stoppt bei ~90° deutlich vor turn_sec=6.0!
    class _RotatingYawRobot:
        def __init__(self) -> None:
            self._awake = False
            self.head_pan_steps = 0
            self.yaw_deg = 0.0
            self.turning = False
            self.cmds: list[str] = []

        def is_connected(self) -> bool:
            return True

        def wakeup(self, wait_timeout: float = 1.5) -> str:
            self._awake = True
            self.cmds.append("servo_wakeup")
            return "servoWakeup"

        def standby(self, wait_timeout: float = 1.2, retries: int = 3) -> str:
            self._awake = False
            self.cmds.append("servo_standby")
            return "servoStandby"

        def look_left(self) -> None:
            self.head_pan_steps -= 1

        def look_right(self) -> None:
            self.head_pan_steps += 1

        def right(self) -> None:
            self.turning = True
            self.cmds.append("right")

        def stop_turn(self) -> None:
            self.turning = False
            self.cmds.append("TS")

        def capture_bgr(self, timeout_ms: int = 600) -> np.ndarray:
            if self.turning:
                self.yaw_deg += 9.0
            return _render_yaw(self.yaw_deg + self.head_pan_steps * 7.0)

    r_yaw = _RotatingYawRobot()
    progress_msgs: list[str] = []
    angles = capture_360_room_scan(
        r_yaw,
        n_sectors=4,
        turn_sec=6.0,
        wakeup_settle_sec=0.0,
        stop_settle_sec=0.0,
        head_pans=(0,),
        step_delay_sec=0.01,
        sector_turn_deg=90.0,
        standby_after=True,
        use_visual_yaw=True,
        hfov_deg=hfov,
        max_sector_turn_sec=10.0,
        flow_sample_sec=0.01,
        progress_cb=progress_msgs.append,
    )
    assert len(angles) == 4
    assert r_yaw.cmds.count("right") == 3
    assert r_yaw.cmds.count("TS") == 3
    assert r_yaw.cmds[-1] == "servo_standby"
    # Jede Drehung liefert ~90° (mit Fensterdämpfung <= 1 Schritt Überlauf) -> ~270..297° statt nur 30°!
    assert 250.0 <= r_yaw.yaw_deg <= 305.0
    assert any("90°" in m for m in progress_msgs)

    # 3) Sofortiger Abbruch über stop_check (z. B. NOT-AUS)
    r_abort = _RotatingYawRobot()
    abort_flag = [False]

    def _progress_abort(msg: str) -> None:
        if "Sektor 1/4" in msg:
            abort_flag[0] = True

    _ = capture_360_room_scan(
        r_abort,
        n_sectors=4,
        turn_sec=6.0,
        wakeup_settle_sec=0.0,
        stop_settle_sec=0.0,
        head_pans=(0,),
        step_delay_sec=0.01,
        flow_sample_sec=0.01,
        standby_after=True,
        progress_cb=_progress_abort,
        stop_check=lambda: abort_flag[0],
    )
    assert r_abort.cmds.count("right") == 1
    assert "TS" in r_abort.cmds
    assert r_abort.cmds[-1] == "servo_standby"
