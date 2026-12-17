"""Two-stage run without the learned policy: stage 1 (scripted) -> measure -> predict the stage-2 pose -> go there -> fine alignment. 2026-12-17

  1. stow -> the common viewing pose (scripted smooth path, same as the stage-1 of the demonstrations)
  2. measure the distance to the crease (and the bead position) there
  3. predict the pose where the bead is aligned from that distance (a straight line per joint, fitted by scripts/fit_stage2_target.py on
     the aligned runs: leave-one-out error about 1 deg per joint)
  4. move to the predicted pose, then the closed-loop fine alignment (d1t_teleop/servo.py) finishes the job in a few iterations

    uv run python scripts/run_two_stage.py --nic enp2s0 --camera-host 192.168.123.18 --name two_near --live

With --shoot (take the picture at the aligned pose) and --stow (go back to the stow pose at the end) it is the whole arm part of the inspection:
unfold -> measure -> align -> shoot -> stow. Exit code: 0 done, 1 could not start the alignment (nothing aligned; stowed if --stow), 2 stopped
by the operator / too close (the arm HOLDS, never stows by itself), 3 alignment not within tolerance (no picture; stowed if --stow).
Start from the STOWED pose. Without --live it only measures (the arm does not move; the viewing-pose step is skipped).
Enter or Ctrl-C stops (the D1 holds its last target). Refuses to move to a predicted pose when the measured distance is outside the range of the
fitted data (+- --margin-m), and stops when the image centre gets closer than --stop-dist-m.
"""
import json
import os
import select
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import tyro

from d1t_teleop.camera_client import CameraClient
from d1t_teleop.config import D1TConfig
from d1t_teleop.d1t_robot import D1TRobot
from d1t_teleop.fine import bead_x_frac, corner_dist, depth_image
from d1t_teleop.servo import Aligner, Opts, pick_matrix
from d1t_teleop.video import write_video
from record_demo import make_traj


@dataclass
class Args:
    nic: str = "eth0"
    camera_host: str = "192.168.123.18"
    live: bool = False
    name: str = "two_stage"
    out: str = "~/d1_policy_runs"
    predict_file: str = "~/d1_policy_runs/stage2_predict.json"
    view_pose: Tuple[float, ...] = (91.0, 7.0, 65.0, 3.0, -16.0, 8.0)
    stow_pose: Tuple[float, ...] = (0.0, -89.0, 90.0, -3.0, 3.0, 10.0)
    start_tol_deg: float = 20.0
    """Refuse to start when the arm is farther than this from the stow pose."""
    margin_m: float = 0.02
    """Accept a measured crease distance this far outside the range of the fitted data."""
    stop_dist_m: float = 0.08
    """Stop moving when the image centre gets closer than this."""
    video: bool = True
    shoot: bool = False
    """Take the picture (colour + depth, saved as shot.jpg / shot_depth.png in the run folder) once the alignment is within tolerance."""
    photo_dir: str = ""
    """Also copy the picture here as <name>_<time>.jpg / .png (for the inspection run)."""
    stow: bool = False
    """At the end go back (aligned pose -> viewing pose -> stow pose)."""
    o: Opts = field(default_factory=Opts)


def key_hit() -> bool:
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        return True
    return False


def main(args: Args) -> int:
    base = Path(args.out).expanduser() / args.name
    base.mkdir(parents=True, exist_ok=True)
    out = base / f"run_{len(list(base.glob('run_*'))) + 1:03d}"
    out.mkdir()
    pred = json.loads(Path(args.predict_file).expanduser().read_text())
    slope, icpt = np.array(pred["slope"]), np.array(pred["intercept"])
    c_lo, c_hi = pred["corner_range_m"]

    last_fb = [0.0]
    cfg = D1TConfig(nic=args.nic, max_joint_speed_deg=100.0)
    robot = D1TRobot(cfg, dry_run=not args.live, on_state=lambda t, deg: last_fb.__setitem__(0, t))
    if not args.live:
        robot.send_deg = lambda deg: None
    cam = CameraClient(args.camera_host)
    t0 = time.time()
    while not robot.has_state():
        if time.time() - t0 > 3.0:
            raise RuntimeError("No D1 state received.")
        time.sleep(0.05)
    while cam.latest() is None:
        time.sleep(0.05)
    state = robot.get_state_deg()
    print("start pose:", np.round(state[:6], 1), "" if args.live else "  [dry run: nothing is sent]")
    if np.abs(state[:6] - np.array(args.stow_pose)).max() > args.start_tol_deg:
        print(f"the arm is not in the stow pose (more than {args.start_tol_deg:.0f} deg away): put it there first (scripts/return_to_stow.py)")
        return
    hold_deg = float(np.clip(state[6] - 3.0, cfg.gripper_lower_deg, cfg.gripper_upper_deg))
    grip = robot._gripper_deg_to_normalized(hold_deg)
    robot.reset_command_history()
    robot._last_cmd = np.append(np.deg2rad(state[:6]), grip)

    vframes, too_close, ignore_close = [], [False], [False]
    t_start = time.time()

    def on_frame(f) -> None:
        if args.video:
            vframes.append((f.jpeg, f.png, f.depth_unit, time.time() - t_start))
        for name, data in (("d1_cam.jpg", f.jpeg), ("d1_cam_depth.png", f.png)):   # for scripts/cam_view.py
            with open(f"/dev/shm/{name}.tmp", "wb") as fh:
                fh.write(data)
            os.replace(f"/dev/shm/{name}.tmp", f"/dev/shm/{name}")
        d = cv2.imdecode(np.frombuffer(f.png, np.uint8), cv2.IMREAD_UNCHANGED)
        h, w = d.shape
        cc = d[h // 2 - 12:h // 2 + 12, w // 2 - 12:w // 2 + 12]
        vv = cc[cc > 0]
        if not ignore_close[0] and len(vv) > 50 and float(np.median(vv)) * f.depth_unit < args.stop_dist_m:
            too_close[0] = True

    al = Aligner(robot, cam, cfg, last_fb, grip, args.o, make_traj, lambda: key_hit() or too_close[0], on_frame=on_frame)
    res = {"name": args.name, "live": args.live, "ended": "", "timing_s": {}}

    def stow_arm() -> bool:
        """aligned pose -> viewing pose -> stow pose (the stage-1 path is the known safe one). Closeness no longer stops the move: it is a retreat."""
        ignore_close[0] = True
        print("stowing: -> the viewing pose -> the stow pose")
        ok = al.go(view) and al.go(np.array(args.stow_pose, dtype=float))
        res["stowed"] = bool(ok)
        return ok

    def finish(why: str, code: int = 0) -> int:
        """code: 0 done / 1 could not align / 2 operator stop or too close (hold, no stow) / 3 not within tolerance"""
        res["ended"], res["exit_code"] = why, code
        if args.stow and args.live and code in (0, 1, 3):
            stow_arm()
        res["timing_s"]["total"] = round(time.time() - t_start, 2)
        print("\nended:", why, f"(exit code {code})")
        if args.video and vframes:
            print(f"encoding video ({len(vframes)} frames) ...")
            write_video(str(out / "video.mp4"), vframes, fps=30.0, title=f"{args.name} {out.name}")
        (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print("saved to", out)
        return code

    view = np.array(args.view_pose, dtype=float)
    # ---- stage 1: scripted path to the viewing pose
    if args.live:
        print("stage 1: to the viewing pose (Enter stops)")
        if not al.go(view):
            return finish("stopped in stage 1" + (" (too close)" if too_close[0] else ""), 2)
    res["timing_s"]["stage1"] = round(time.time() - t_start, 2)
    # ---- measure there
    for _ in range(25):          # settle 0.5 s while the frames are handed to the video
        al._tick(0)
        time.sleep(0.02)
    vals, seq, t_stop = [], -1, time.time() + 4.0
    while len(vals) < 8 and time.time() < t_stop:
        f = cam.latest()
        if f is not None and f.seq != seq:
            seq = f.seq
            al._tick(0)
            cx = bead_x_frac(cv2.imdecode(np.frombuffer(f.jpeg, np.uint8), cv2.IMREAD_COLOR))
            cd = None if cx is None else corner_dist(depth_image(f.png, f.depth_unit), cx)
            if cd is not None:
                vals.append((cd, cx))
        time.sleep(0.005)
    if len(vals) < 5:
        return finish(f"the crease distance could not be measured at the viewing pose ({len(vals)} of 8 frames)", 1)
    c = float(np.median([v[0] for v in vals]))
    res.update(view_corner_m=round(c, 4), view_bead_x=round(float(np.median([v[1] for v in vals])), 3), view_corner_spread_m=round(float(np.std([v[0] for v in vals])), 4))
    res["timing_s"]["measure"] = round(time.time() - t_start, 2)
    print(f"measured at the viewing pose: crease distance {c:.3f} m (spread {res['view_corner_spread_m'] * 1000:.1f} mm), bead x {res['view_bead_x']}")
    if not (c_lo - args.margin_m <= c <= c_hi + args.margin_m):
        return finish(f"crease distance {c:.3f} m is outside the fitted range {c_lo:.3f}-{c_hi:.3f} m (+-{args.margin_m}): not moving", 1)
    # ---- stage 2: predicted pose
    q = view.copy()
    for jn, k in zip(pred["outputs"], range(5)):
        q[int(jn[1:])] = slope[k] * c + icpt[k]
    res["predicted_pose_deg"] = [round(float(v), 1) for v in q]
    print("predicted pose:", np.round(q, 1))
    if not args.live:
        return finish("dry run: measured and predicted, nothing moved", 0)
    if not al.go(q):
        return finish("stopped while moving to the predicted pose" + (" (too close)" if too_close[0] else ""), 2)
    res["timing_s"]["stage2"] = round(time.time() - t_start, 2)
    # ---- fine alignment
    pm = pick_matrix(args.o.jac_file, robot.get_state_deg())
    if pm is None:
        return finish("no response matrix saved (run scripts/fine_servo.py --calibrate --live once)", 1)
    print(f"[servo] response matrix: {pm[0].name} (measured {pm[2]:.0f} deg from here at most)")
    try:
        sres = al.run(pm[1])
    except Exception as e:  # noqa: BLE001
        sres = {"ok": False, "reason": repr(e)}
    sres.pop("J", None)
    res["servo"] = sres
    res["final_state_deg"] = [round(float(v), 1) for v in robot.get_state_deg()[:6]]
    print(f"[servo] {'OK' if sres.get('ok') else 'NOT within tolerance (' + str(sres.get('reason')) + ')'}: {sres.get('n_iter')} iterations, {sres.get('elapsed_s')} s")
    if sres.get("reason") in ("stopped",) or too_close[0]:
        return finish("stopped during the alignment" + (" (too close)" if too_close[0] else ""), 2)
    if not sres.get("ok"):
        return finish("alignment not within tolerance: no picture", 3)
    if args.shoot:
        t_end = time.time() + 0.5                    # settle, then the picture
        while time.time() < t_end:
            al._tick(0)
            time.sleep(0.02)
        f = cam.latest()
        (out / "shot.jpg").write_bytes(f.jpeg)
        (out / "shot_depth.png").write_bytes(f.png)
        res["shot"] = {"file": str(out / "shot.jpg"), "depth_unit": f.depth_unit, "pose_deg": res["final_state_deg"], "features": sres.get("f")}
        if args.photo_dir:
            pd = Path(args.photo_dir).expanduser()
            pd.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            (pd / f"{args.name}_{stamp}.jpg").write_bytes(f.jpeg)
            (pd / f"{args.name}_{stamp}_depth.png").write_bytes(f.png)
        print("picture taken:", out / "shot.jpg")
    return finish("two-stage done + servo ok" + (" + picture" if args.shoot else ""), 0)


if __name__ == "__main__":
    try:
        sys.exit(main(tyro.cli(Args)))
    except KeyboardInterrupt:
        print("\ninterrupted: the D1 holds its last target (no stow)")
        sys.exit(2)
