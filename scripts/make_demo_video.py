"""Make a colour+depth video from a recorded demonstration episode (record_demo.py output). 2026-12-16

    uv run python scripts/make_demo_video.py ~/d1_demos/unfold_v4_ng/ep_0005 [out.mp4] [--target 0.15]
"""
import json
import sys
from pathlib import Path

import numpy as np

from d1t_teleop.video import write_video

args = [a for a in sys.argv[1:] if not a.startswith("--")]
ep = Path(args[0]).expanduser()
out = args[1] if len(args) > 1 else str(ep / "video.mp4")
target = float(sys.argv[sys.argv.index("--target") + 1]) if "--target" in sys.argv else 0.15
unit = json.loads((ep / "meta.json").read_text())["camera"]["depth_unit_m"]
d = np.load(ep / "data.npz")
ct = d["cam_t"]
frames = [((ep / "color" / f"{i:06d}.jpg").read_bytes(), (ep / "depth" / f"{i:06d}.png").read_bytes(), unit, float(ct[i] - ct[0]))
          for i in range(len(ct))]
fps = 1.0 / float(np.median(np.diff(ct)))
print(f"{len(frames)} frames, {fps:.1f} fps ->", write_video(out, frames, fps=fps, target=target, title=ep.parent.name + "/" + ep.name))
