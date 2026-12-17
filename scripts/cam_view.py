"""Live view of the wrist camera while scripts/record_demo.py runs: for lining up the end pose the same way every time. 2026-12-10

    /usr/bin/python3 -s scripts/cam_view.py [--target 0.20] [--line-x 0.5]

Run with the system Python (needs OpenCV with a GUI; the teleop venv has none). record_demo.py writes its newest camera frame
to /dev/shm about 10 times a second; this only reads those files, so it cannot slow the teleop loop.

Shown: the colour image, a vertical guide line (put the weld bead = the foot of the upright plate on it), a centre box, and
the distance at the centre from the depth image. The numbers turn green when the distance is within --tol of --target.
q or Esc quits.
"""
import argparse
import sys
import json
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=float, default=0.15, help="wanted distance at the centre [m]")
ap.add_argument("--tol", type=float, default=0.015)
ap.add_argument("--line-x", type=float, default=0.5, help="guide line position, fraction of the image width")
ap.add_argument("--depth-unit", type=float, default=0.001)
ap.add_argument("--angle-target", type=float, default=45.0, help="wanted angle between the optical axis and the base plate [deg]")
ap.add_argument("--angle-tol", type=float, default=3.0)
ap.add_argument("--base-side", default="right", choices=["left", "right"], help="which side of the weld bead in the image is the (horizontal) base plate")
a = ap.parse_args()
J, D = "/dev/shm/d1_cam.jpg", "/dev/shm/d1_cam_depth.png"
META = "/dev/shm/d1_cam_meta.json"
ang_ema = {}


def plane_angle(d, unit, intr, xr, yr):
    """Angle [deg] between the optical axis and the plane fitted to the depth pixels in the box (fractions of the image), or None."""
    fx, fy, cx, cy = intr
    h, w = d.shape
    x0, x1, y0, y1 = int(xr[0] * w), int(xr[1] * w), int(yr[0] * h), int(yr[1] * h)
    v, u = np.mgrid[y0:y1, x0:x1]
    z = d[y0:y1, x0:x1].astype(np.float64) * unit
    m = (z > 0.05) & (z < 0.6)
    if m.sum() < 300:
        return None
    z, u, v = z[m], u[m].astype(np.float64), v[m].astype(np.float64)
    k = np.abs(z - np.median(z)) < 0.06
    z, u, v = z[k], u[k], v[k]
    if len(z) < 300:
        return None
    P = np.c_[(u - cx) * z / fx, (v - cy) * z / fy, z]
    n = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]
    return float(np.degrees(np.arcsin(min(1.0, abs(n[2])))))
cv2.namedWindow("wrist camera", cv2.WINDOW_NORMAL)
cv2.resizeWindow("wrist camera", 960, 720)
while True:
    img = cv2.imread(J) if os.path.exists(J) else None
    if img is None:
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(img, "waiting for record_demo.py ...", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    else:
        h, w = img.shape[:2]
        age = time.time() - os.path.getmtime(J)
        dist = None
        dep = cv2.imread(D, cv2.IMREAD_UNCHANGED) if os.path.exists(D) else None
        if dep is not None:
            dh, dw = dep.shape
            c = dep[dh // 2 - 12:dh // 2 + 12, dw // 2 - 12:dw // 2 + 12]   # the depth image's centre ~ the colour centre
            v = c[c > 0]
            if len(v) > 50:
                dist = float(np.median(v)) * a.depth_unit
        ok = dist is not None and abs(dist - a.target) <= a.tol
        col = (0, 220, 0) if ok else (0, 200, 255)
        x = int(w * a.line_x)
        cv2.line(img, (x, 0), (x, h), col, 1)
        cv2.rectangle(img, (w // 2 - 40, h // 2 - 40), (w // 2 + 40, h // 2 + 40), col, 2)
        txt = "dist --" if dist is None else f"dist {dist:.3f} m  ({(dist - a.target) * 100:+.1f} cm)"
        cv2.putText(img, txt, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(img, txt, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
        cv2.putText(img, f"target {a.target:.2f} m", (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        G = "/dev/shm/d1_guide.json"   # written by record_demo.py --target-pose: current pose vs the reference
        try:
            g = json.load(open(G)) if os.path.exists(G) and time.time() - os.path.getmtime(G) < 1.0 else None
        except (OSError, ValueError):
            g = None
        if g is not None:
            allok = True
            for i in range(6):
                dd = g["state"][i] - g["target"][i]
                okj = abs(dd) <= g["tol"]
                allok &= okj
                cj = (0, 220, 0) if okj else (0, 120, 255)
                t2 = f"J{i} {g['state'][i]:6.1f}  ({dd:+5.1f})"
                cv2.putText(img, t2, (w - 270, 40 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(img, t2, (w - 270, 40 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cj, 2)
            if allok and ok:
                cv2.putText(img, "OK: stop here", (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
                cv2.putText(img, "OK: stop here", (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 0), 3)
        # angle between the camera axis and the two plates (depth plane fits on both sides of the bead); 45/45 = looking at the corner head-on
        try:
            meta = json.load(open(META)) if os.path.exists(META) else None
        except (OSError, ValueError):
            meta = None
        if dep is not None and meta is not None:
            Ls, Rs = plane_angle(dep, meta["depth_unit"], meta["depth_intrinsics"], (0.03, 0.30), (0.1, 0.9)), \
                plane_angle(dep, meta["depth_unit"], meta["depth_intrinsics"], (0.62, 0.95), (0.1, 0.9))
            for key, val in (("L", Ls), ("R", Rs)):
                if val is not None:
                    ang_ema[key] = val if key not in ang_ema else 0.8 * ang_ema[key] + 0.2 * val
            if "L" in ang_ema and "R" in ang_ema:
                base, up = (ang_ema["R"], ang_ema["L"]) if a.base_side == "right" else (ang_ema["L"], ang_ema["R"])
                okA = abs(base - a.angle_target) <= a.angle_tol
                cA = (0, 220, 0) if okA else (0, 200, 255)
                try:
                    from d1t_teleop.features import measure as _measure
                    mm = _measure(open(J, "rb").read(), open(D, "rb").read(), meta["depth_unit"], meta["depth_intrinsics"], a.base_side)
                except Exception:  # noqa: BLE001
                    mm = None
                if mm is not None and mm["tilt_deg"] is not None:
                    okT = abs(mm["tilt_deg"]) <= 0.8 and abs(mm["x"] - 0.5) <= 0.015
                    tt = f"bead tilt {mm['tilt_deg']:+.1f} deg   bead x {mm['x']:.3f} (0.5 = centre)"
                    cv2.putText(img, tt, (12, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                    cv2.putText(img, tt, (12, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0) if okT else (0, 200, 255), 2)
                for i, (t3, c3) in enumerate(((f"angle to base plate {base:4.1f} deg  (target {a.angle_target:.0f}, {base - a.angle_target:+.1f})", cA),
                                               (f"angle to upright plate {up:4.1f} deg", (255, 255, 255)))):
                    cv2.putText(img, t3, (12, 112 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                    cv2.putText(img, t3, (12, 112 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c3, 2)
        if age > 1.0:
            cv2.putText(img, f"STALE {age:.0f} s (record_demo.py stopped?)", (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow("wrist camera", img)
    if cv2.waitKey(60) & 0xFF in (ord("q"), 27):
        break
