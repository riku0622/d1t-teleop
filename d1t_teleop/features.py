"""Four numbers read from one wrist-camera frame, for the closed-loop fine alignment (no kinematic model needed). 2026-12-17

  x          left/right position of the bead (weld line) in the image, fraction of the width (0.5 = centre)
  dist       distance [m] to the crease itself (median depth in a narrow band at the bead column)
  base_deg   angle [deg] between the optical axis and the base plate (plane fit on the base-plate side of the bead; 45 wanted)
  tilt_deg   tilt of the bead line in the image [deg] (0 = parallel to the vertical guide line; + = top leans right)
All from the colour edge (fine.bead_x_frac) and the depth image; ~10 ms.
"""
from typing import Optional

import cv2
import numpy as np

from .fine import bead_x_frac, corner_dist, depth_image


def _edge_cols(gray: np.ndarray, x0: float, bands: int = 6, win: float = 0.12):
    """Column of the strongest brightness edge in each horizontal band, searched within +-win of the global edge x0."""
    h, w = gray.shape
    xs, ys = [], []
    lo, hi = int(max(0.05, x0 - win) * w), int(min(0.95, x0 + win) * w)
    for k in range(bands):
        y0, y1 = int((0.12 + 0.76 * k / bands) * h), int((0.12 + 0.76 * (k + 1) / bands) * h)
        p = cv2.GaussianBlur(np.median(gray[y0:y1], axis=0).reshape(1, -1).astype(np.float32), (0, 0), sigmaX=3).ravel()
        g = np.abs(np.gradient(p))[lo:hi]
        j = int(np.argmax(g))
        if g[j] > 0.8:
            xs.append((j + lo) / w)
            ys.append((y0 + y1) / 2 / h)
    return np.array(xs), np.array(ys)


def _plane_angle(d, unit, intr, x_lo, x_hi):
    fx, fy, cx, cy = intr
    h, w = d.shape
    a, b = int(max(0.0, x_lo) * w), int(min(1.0, x_hi) * w)
    if b - a < 20:
        return None
    v, u = np.mgrid[int(.1 * h):int(.9 * h), a:b]
    z = d[int(.1 * h):int(.9 * h), a:b]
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


def measure(jpeg: bytes, png: bytes, depth_unit: float, depth_intr, base_side: str = "right") -> Optional[dict]:
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    d = depth_image(png, depth_unit)
    x = bead_x_frac(bgr, d)
    if x is None:
        return None
    dist = corner_dist(d, x)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    xs, ys = _edge_cols(gray, x)
    tilt = None
    if len(xs) >= 4:
        h, w = gray.shape
        slope = np.polyfit(ys * h, xs * w, 1)[0]          # px of x per px of y
        tilt = float(np.degrees(np.arctan(-slope)))      # + = top leans right
    left = _plane_angle(d, depth_unit, depth_intr, x - 0.30, x - 0.06)
    right = _plane_angle(d, depth_unit, depth_intr, x + 0.06, x + 0.30)
    base, up = (right, left) if base_side == "right" else (left, right)
    return {"x": x, "dist": dist, "base_deg": base, "up_deg": up, "tilt_deg": tilt}
