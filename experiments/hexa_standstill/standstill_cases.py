"""Does the picture tell that the robot stands still although it walks? (ProveNet wiki/20, step 2b)

Reads the live episodes of HexaPush, steers nothing, writes no pictures.

  python standstill_cases.py EPISODE_DIR [--csv cases.csv]

One case = a window of K = 3 steps from picture t to picture t + K (picture t is taken before action t):
  - actions t .. t+K-1 are all FORWARD or one of the two arcs (ids 1, 5, 6; may be mixed)
  - the head does not move: spread of head_pan_deg over pictures t .. t+K at most 0.1 deg
  - the overhead camera is valid at all K+1 pictures
Runs: number (unix time in the file name) from 1798000000 on, not a dry run, with overhead truth and gyro angle.

Truth, from the overhead camera only: way = straight distance of the robot between t and t+K, divided by K.
  stands: way < 0.5 cm per step     walks: way > 1.8 cm per step     between: neither, left out of the separation
Measure, from the picture only: fovea_rgb rows 16..31 of 48, all columns and colours, mean |F[t+K] - F[t]|
in grey levels (0..255). Small = stands. Threshold tried in replay: 14.
gap = distance from the true robot position to the nearest rail line (|x| = 0.75, |y| = 0.40), for splitting only.
A robot that stands still on the ground but turns counts as "stands"; gyro_turn is in the CSV to split that off.
"""
import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np

K, WALK, FIRST_RUN, VD12 = 3, (1, 5, 6), 1798000000, 1798267000
STAND_CM, WALK_CM, TH, NEAR_M = 0.5, 1.8, 14.0, 0.26


def cases(folder, last_run=None):
    rows = []
    for f in sorted(Path(folder).glob("*.npz")):
        m = re.search(r"_(\d{10})$", f.stem)
        if not m or int(m[1]) < FIRST_RUN or (last_run and int(m[1]) > last_run):
            continue
        with np.load(f, allow_pickle=True) as d:
            if "gt_robot_xy_yaw" not in d.files or bool(d["dry_run"]) or "gyro_angle" not in d.files:
                continue
            g, v = d["gt_robot_xy_yaw"].astype(float), d["gt_valid"].astype(bool)
            a, pan, gy = d["action_id"].astype(int), d["head_pan_deg"], d["gyro_angle"].astype(float)
            mid = d["fovea_rgb"][:, :, 16:32].astype(np.float32)          # (T, 3, 48, 48)
        for t in range(len(a) - K):
            if not v[t:t + K + 1].all() or not np.isin(a[t:t + K], WALK).all() or np.ptp(pan[t:t + K + 1]) > 0.1:
                continue
            way = 100 * math.hypot(*(g[t + K, :2] - g[t, :2])) / K
            rows.append(dict(run=int(m[1]), t=t, way_cm=way, picture=float(np.abs(mid[t + K] - mid[t]).mean()),
                             gap_m=min(0.75 - abs(g[t, 0]), 0.40 - abs(g[t, 1])), gyro_turn=abs(gy[t + K] - gy[t]),
                             truth="stands" if way < STAND_CM else "walks" if way > WALK_CM else "between"))
    return rows


def separation(still, walk):
    """chance that a standing window changes less than a walking one (0.5 none, 1 perfect), ties count half"""
    return float((np.sum(still[:, None] < walk[None]) + 0.5 * np.sum(still[:, None] == walk[None])) / (len(still) * len(walk)))


def report(rows):
    print(len(rows), "windows from", len({r["run"] for r in rows}), "runs")
    for name, sel in (("older runs", lambda r: r["run"] < VD12), ("vd12 + vd13", lambda r: r["run"] >= VD12)):
        for where, near in (("all", None), ("rail < 26 cm", True), ("rail further", False)):
            q = [r for r in rows if sel(r) and (near is None or (r["gap_m"] < NEAR_M) == near)]
            s, w, b = ([r for r in q if r["truth"] == x] for x in ("stands", "walks", "between"))
            line = f"{name:12s} {where:13s} stands {len(s):4d} ({len({r['run'] for r in s}):2d} runs)  walks {len(w):4d} ({len({r['run'] for r in w}):2d} runs)  between {len(b):4d}"
            if min(len(s), len(w)) > 5:
                ps, pw, pb = (np.array([r["picture"] for r in x]) for x in (s, w, b))
                line += f" | separation {separation(ps, pw):.2f} | below {TH:.0f}: stands {100 * (ps < TH).mean():.0f} %, walks {100 * (pw < TH).mean():.0f} %"
                line += f", between {100 * (pb < TH).mean():.0f} %" if len(pb) else ""
            print(line)
    print("\nper run, near the rail only (all standing windows lie there):")
    near = [r for r in rows if r["gap_m"] < NEAR_M]
    count = {n: sum(r["run"] == n and r["truth"] == "stands" for r in near) for n in {r["run"] for r in near}}
    for n in sorted(n for n in count if count[n]):
        s, w = (np.array([r["picture"] for r in near if r["run"] == n and r["truth"] == x]) for x in ("stands", "walks"))
        print(f"  {n} stands {len(s):4d} found {100 * (s < TH).mean():3.0f} %"
              + (f"  walks {len(w):3d} false {100 * (w < TH).mean():3.0f} %  separation {separation(s, w):.2f}" if len(w) else ""))
    big = max(count, key=count.get, default=None)
    for name, q in (("all runs", near), (f"without {big}", [r for r in near if r["run"] != big])):
        s, w = (np.array([r["picture"] for r in q if r["truth"] == x]) for x in ("stands", "walks"))
        if min(len(s), len(w)) > 5:
            print(f"  {name:20s} stands {len(s):4d}  walks {len(w):4d}  separation {separation(s, w):.2f}  below {TH:.0f}: {100 * (s < TH).mean():.0f} % / {100 * (w < TH).mean():.0f} %")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--csv")
    ap.add_argument("--last-run", type=int, default=None, help="leave out later runs, e.g. 1798269768 (vd13)")
    a = ap.parse_args()
    R = cases(a.folder, a.last_run)
    report(R)
    if a.csv and R:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, R[0].keys())
            w.writeheader()
            w.writerows(R)
