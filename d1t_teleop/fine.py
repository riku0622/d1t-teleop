"""Measurements for the fine correction after the policy has stopped (distance and the bead's left/right position). 2026-12-16

The weld bead lies in the crease between the two plates, so in the depth image the row-median depth profile is a "V":
two straight segments meeting at the crease. crease_x_frac() fits a line to each side and returns where they meet
(fraction of the image width, 0.5 = centre), or None when the fit is not trustworthy.
"""
from typing import Optional, Tuple

import cv2
import numpy as np


def depth_image(png: bytes, unit: float) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) * unit


def center_dist(d: np.ndarray) -> Optional[float]:
    h, w = d.shape
    c = d[h // 2 - 12:h // 2 + 12, w // 2 - 12:w // 2 + 12]
    c = c[c > 0]
    return float(np.median(c)) if len(c) > 50 else None


def crease_x_frac(d: np.ndarray, rows: Tuple[float, float] = (0.1, 0.9)) -> Optional[float]:
    h, w = d.shape
    sub = d[int(rows[0] * h):int(rows[1] * h)].copy()
    sub[(sub < 0.05) | (sub > 0.30)] = np.nan  # the crease is within ~0.30 m; far outliers at the border spoil the fit
    prof = np.nanmedian(sub, axis=0) if np.isfinite(sub).any() else None
    if prof is None:
        return None
    x = np.arange(w)
    best = None
    for k in range(int(0.15 * w), int(0.85 * w), 2):  # candidate crease column: two-segment fit, smallest residual
        L, R = np.arange(0, k - 6), np.arange(k + 6, w)
        mL, mR = np.isfinite(prof[L]), np.isfinite(prof[R])
        if mL.sum() < 30 or mR.sum() < 30:
            continue
        pl, pr = np.polyfit(L[mL], prof[L][mL], 1), np.polyfit(R[mR], prof[R][mR], 1)
        err = np.sum((np.polyval(pl, L[mL]) - prof[L][mL]) ** 2) + np.sum((np.polyval(pr, R[mR]) - prof[R][mR]) ** 2)
        if best is None or err < best[0]:
            best = (err, k, pl, pr)
    if best is None:
        return None
    _, k, pl, pr = best
    if abs(pl[0] - pr[0]) < 1e-5:  # no kink: the two slopes are the same
        return None
    xi = (pr[1] - pl[1]) / (pl[0] - pr[0])  # intersection of the two lines
    return float(xi / w) if 0.0 < xi < w else None


def bead_x_frac(bgr: np.ndarray, depth: Optional[np.ndarray] = None) -> Optional[float]:
    """Left/right position of the bead as a fraction of the image width (0.5 = centre), from the colour image: the strongest
    vertical brightness edge between the dark upright plate and the lighter base plate. Std 0.03-0.04 over the 12/16 demos.

    A bright object at the border of the image (12/17 run_004: a white edge at x=0.2) gives a stronger edge than the bead, so
    several candidate edges are taken and, when a depth image is given, the one where the depth profile bends the most (the
    crease between the two plates) wins. None when nothing is convincing."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    p = np.median(g[int(.25 * h):int(.8 * h)], axis=0)
    p = cv2.GaussianBlur(p.reshape(1, -1), (0, 0), sigmaX=4).ravel()
    gr = np.maximum(np.gradient(p), 0.0)   # only edges that get BRIGHTER towards the right (dark upright plate -> lighter base plate);
    # a bright object at the left border (bright -> dark) is therefore not taken for the bead
    lo, hi = int(.15 * w), int(.85 * w)
    cand = []
    gg = gr.copy()
    for _ in range(4):  # up to 4 strongest edges, at least 8% of the width apart
        k = int(np.argmax(gg[lo:hi])) + lo
        if gg[k] <= 0.8:
            break
        cand.append((float(gr[k]), k))
        gg[max(0, k - int(.08 * w)):k + int(.08 * w)] = 0
    if not cand:
        return None
    if depth is None or len(cand) == 1:
        return float(cand[0][1] / w)
    dh, dw = depth.shape
    sub = depth[int(.2 * dh):int(.8 * dh)].copy()
    sub[(sub < 0.05) | (sub > 0.30)] = np.nan
    if not np.isfinite(sub).any():
        return float(cand[0][1] / w)
    with np.errstate(all='ignore'):
        dp = np.nanmedian(sub, axis=0)
    scored = []
    for g_, k0 in cand:                     # kink of the depth profile at the candidate: slope change over +-0.1 w
        k = int(round(k0 / w * dw))         # colour and depth images differ in size
        a, b = k - int(.1 * dw), k + int(.1 * dw)
        if a < 0 or b > dw:
            continue
        xl, xr = np.arange(a, k - 2), np.arange(k + 2, b)
        L, R = dp[xl], dp[xr]
        ml, mr = np.isfinite(L), np.isfinite(R)
        if ml.sum() < 8 or mr.sum() < 8:
            continue
        sl, sr = np.polyfit(xl[ml], L[ml], 1)[0], np.polyfit(xr[mr], R[mr], 1)[0]
        scored.append((abs(sl - sr), g_, k0))
    if not scored:
        return float(cand[0][1] / w)
    kmax = max(sc[0] for sc in scored)
    keep = [sc for sc in scored if sc[0] >= 0.5 * kmax]   # candidates with a real crease in the depth; of those the strongest edge
    return float(max(keep, key=lambda sc: sc[1])[2] / w)


def corner_dist(d: np.ndarray, x_frac: float) -> Optional[float]:
    """Distance [m] to the crease (bead) itself: median depth in a narrow band around the bead column. At the common viewing
    pose this separates the part positions (std +-1 mm within a position), unlike the centre distance (the view is oblique)."""
    h, w = d.shape
    c = int(x_frac * w)
    band = d[int(.3 * h):int(.7 * h), max(c - 4, 0):c + 5]
    band = band[(band > 0.05) & (band < 0.6)]
    return float(np.median(band)) if len(band) >= 30 else None
