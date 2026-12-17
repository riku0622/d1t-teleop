"""Side-by-side video of the wrist camera: colour on the left, depth (distance-coded colours) on the right, with the distance
at the image centre and a time stamp burnt in. For progress reports. 2026-12-16

Depth colours: TURBO, near (LO m) = warm/bright ... far (HI m) = cool/dark, black = no measurement. The distance at the centre
is the median of the central box, same as run_policy.py / cam_view.py.
"""
import shutil
import subprocess
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

LO, HI = 0.08, 0.35
Frame = Tuple[bytes, bytes, float, float]  # (colour jpeg, depth png, depth unit [m], time since start [s])


def _depth(png: bytes, unit: float):
    d = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) * unit
    h, w = d.shape
    c = d[h // 2 - 12:h // 2 + 12, w // 2 - 12:w // 2 + 12]
    c = c[c > 0]
    dist = float(np.median(c)) if len(c) > 50 else None
    ok = (d >= LO) & (d <= HI)
    g = np.zeros(d.shape, np.uint8)
    g[ok] = np.round(255 - (d[ok] - LO) / (HI - LO) * 254).astype(np.uint8)
    col = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
    col[~ok] = 0
    return col, dist


def _text(img, s, org, color, scale=0.8, th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def write_video(path: str, frames: Sequence[Frame], fps: float = 30.0, target: float = 0.15, tol: float = 0.015,
                title: Optional[str] = None) -> str:
    """Write frames to path (.mp4, H.264 when ffmpeg is available). Returns the path."""
    W, H = 640, 480
    tmp = path + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * W, H))
    for jpeg, png, unit, t in frames:
        rgb = cv2.resize(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), (W, H))
        dep, dist = _depth(png, unit)
        dep = cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
        cv2.line(rgb, (W // 2, 0), (W // 2, H), (255, 255, 255), 1)
        cv2.rectangle(dep, (W // 2 - 40, H // 2 - 40), (W // 2 + 40, H // 2 + 40), (255, 255, 255), 2)
        ok = dist is not None and abs(dist - target) <= tol
        col = (0, 220, 0) if ok else (0, 200, 255)
        _text(rgb, f"t = {t:4.1f} s", (12, 34), (255, 255, 255))
        _text(dep, "distance " + ("--" if dist is None else f"{dist * 100:.1f} cm") + f"  (target {target * 100:.0f} cm)", (12, 34), col)
        _text(dep, f"{LO * 100:.0f} cm", (12, H - 14), (255, 255, 255), 0.6, 1)
        _text(dep, f"{HI * 100:.0f} cm", (W - 90, H - 14), (255, 255, 255), 0.6, 1)
        for i in range(120):  # colour bar: near (left) -> far (right)
            v = int(round(255 - i / 119 * 254))
            c = cv2.applyColorMap(np.array([[v]], np.uint8), cv2.COLORMAP_TURBO)[0, 0].tolist()
            cv2.line(dep, (W // 2 - 60 + i, H - 34), (W // 2 - 60 + i, H - 20), c, 1)
        if title:
            _text(rgb, title, (12, H - 14), (255, 255, 255), 0.6, 1)
        vw.write(np.hstack([rgb, dep]))
    vw.release()
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                            "-movflags", "+faststart", path], capture_output=True)
        if r.returncode == 0:
            import os
            os.remove(tmp)
            return path
    import os
    os.replace(tmp, path)
    return path
