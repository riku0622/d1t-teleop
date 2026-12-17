"""Run a trained policy (ACT on the GPU machine) on the D1-T. Dry run by default. 2026-12-10

    # GPU machine:  cd ~/d1_act && .venv/bin/python policy_server.py outputs/v1_rgb/checkpoints/last/pretrained_model
    # onboard PC :  ~/riku_rs/rs_stream
    # dry run (reads the D1 and the camera, asks the policy, sends nothing, logs what it would send)
    uv run python scripts/run_policy.py --nic enp2s0 --camera-host 192.168.123.18 --policy-host 192.168.11.10 --name v1_rgb
    # live
    ... --live

Type Enter (or Ctrl-C) at any time to stop: commands stop and the D1 holds its last target.

How it moves
  - Same send timing as record_demo.py: one command right after each D1 feedback (30 Hz), nothing while the feedback is stalled.
  - The policy returns a chunk of future targets (100 steps). A new chunk is requested every --replan steps in a background
    thread; when it arrives, the steps that have already passed are skipped.
  - Safety limits on every command:
      * joint speed <= --max-speed-deg (the target moves toward the policy's output at most this fast; default = the teleop's)
      * D1 joint limits (D1TRobot)
      * stop if the policy's target is more than --max-jump-deg from where the D1 is (a wild output)
      * stop after --max-time seconds
      * stop if the wrist camera's distance at the image centre drops below --min-dist-m
      * refuse to start unless the D1 is within --start-tol-deg of --start-pose (the stowed pose the demos start from)
  - The gripper is held where it is (minus --gripper-squeeze-deg), as in record_demo.py.
  - Finishes by itself when the D1 has moved and then stayed within 1.5 deg for --done-still-s.

Output: <out>/<name>/run_NNN/{log.csv, result.json, final.jpg, final_depth.png}
    result.json: time from start to arrival, final joint angles, distance at the image centre (for comparing with the
    angle-specified unfold).
"""

import json
import os
import select
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import tyro

from d1t_teleop.camera_client import CameraClient
from d1t_teleop.config import D1TConfig
from d1t_teleop.d1t_robot import D1TRobot
from d1t_teleop.features import measure as measure_features
from d1t_teleop.servo import Aligner, Opts as ServoOpts, NAMES as SERVO_NAMES
from d1t_teleop.video import write_video
from d1t_teleop.fine import bead_x_frac, center_dist, corner_dist, depth_image
from record_demo import make_traj

REQ = struct.Struct("<4s6ff4f4fII")


@dataclass
class Args:
    camera_host: str
    policy_host: str
    name: str
    """Label for the output folder (e.g. the policy name)."""

    nic: str = "eth0"
    live: bool = False
    policy_port: int = 5406
    out: str = "~/d1_policy_runs"
    replan: int = 15
    """Ask for a new chunk every this many steps (30 steps = 1 s)."""

    arrive_max_dist_m: float = 0.22
    """Arrival also needs the distance at the image centre to be at most this. 2026-12-15: standing still at the viewing
    pose (0.32 m) for 2 s counted as arrived and ended the run."""

    hold_dist_min_m: float = 0.135
    hold_dist_max_m: float = 0.17
    hold_steps: int = 10
    """Freeze the target at the D1's current pose once the distance at the image centre has stayed within
    [hold_dist_min_m, hold_dist_max_m] for this many steps (checked every 3 steps). 0 = off. 2026-12-15: near the goal the
    policy repeats the same fine-adjustment wiggle every chunk (period = --replan) and never stops, so the policy does the
    coarse approach and this rule does the stop."""

    fine_correct: bool = False
    """After the target is frozen, correct the distance at the image centre towards --fine-target-m by moving J2 a little at a
    time (dist ~ +4.4 mm per degree of J2, from 25 end poses of the 12/16 data). Also widens the hold band to
    [--fine-band-min-m, --fine-band-max-m] so the correction also runs when the policy stops short of the old band. 2026-12-16"""
    fine_servo: bool = False
    """When the policy has frozen its target (or arrived), align on the bead with servo.Aligner in this same process (no restart,
    no 2 s wait): x, distance, base-plate angle and bead tilt, using the response matrix saved by scripts/fine_servo.py --calibrate
    (--servo.jac-file). Replaces --fine-correct/--fine-lateral. 2026-12-17"""
    servo: ServoOpts = field(default_factory=ServoOpts)
    fine_target_m: float = 0.15
    fine_tol_m: float = 0.004
    fine_gain: float = 0.7
    fine_mm_per_deg: float = 4.4
    fine_step_max_deg: float = 3.0
    fine_total_max_deg: float = 10.0
    fine_period_steps: int = 15
    fine_lateral: bool = False
    """With --fine-correct: also move J0 so that the bead (colour edge, fine.bead_x_frac) goes to --fine-x-target of the image
    width. J0 deg per unit of x is --fine-j0-per-x (-64.5 from the 12/16 demos, weak correlation: the SIGN IS CHECKED on the first
    move - if the error grew by > 0.03 the move is undone and the sign flipped)."""
    fine_x_target: float = 0.50
    fine_x_tol: float = 0.02
    fine_j0_per_x: float = -64.5
    fine_lat_gain: float = 0.5
    fine_lat_step_max_deg: float = 3.0
    fine_lat_total_max_deg: float = 10.0
    fine_band_min_m: float = 0.115
    fine_band_max_m: float = 0.185

    view_pose_deg: str = "91,7,65,3,-16,8"
    """The common viewing pose of the two-stage demos. The run only RECORDS (dist.csv, result.json view_pose_*) the centre distance
    when the arm is closest to it, to study whether the distance seen there predicts the final pose. It controls nothing. 2026-12-17"""

    video: bool = True
    """Save <run>/video.mp4: colour + depth side by side with the centre distance (for reports). Frames are kept in memory
    during the run and encoded after it ends (a few seconds)."""

    blend_steps: int = 10
    """When a new chunk arrives, cross-fade from the old chunk's current target to the new chunk over this many steps.
    2026-12-15: a new chunk starts about 4 deg behind the old one's target, so every replan (0.5 s) jerked the D1 back."""

    first_replan: int = 60
    """No new chunk before this many steps from the start. From the stowed pose every observation is the same, so a new
    chunk keeps predicting the start of the motion again (2026-12-15 dry run: target stuck at the J1 limit); the first chunk
    has to carry the D1 away from the stow first (30 steps = 1 s)."""

    max_speed_deg: float = 100.0
    """Same as the teleop the demos were recorded with (D1TConfig). Slower than that and the D1 falls behind the policy."""

    max_jump_deg: float = 90.0
    """In the demos the leader was up to 68 deg ahead of the D1 (12/10, unfold_v1), so the policy's target normally is too."""

    max_time: float = 20.0
    start_pose: Tuple[float, float, float, float, float, float] = (0.0, -88.0, 90.0, 5.0, 3.0, -5.0)
    start_tol_deg: float = 20.0
    gripper_squeeze_deg: float = 3.0
    done_still_s: float = 2.0
    min_dist_m: float = 0.13
    """Stop if the wrist camera sees the surface at the image centre closer than this (12/10: a policy trained on
    three part positions went to the 'far' pose with the part 'near' and ended 0.07 m from the plate)."""

    max_send_lag_ms: float = 8.0


class PolicyClient:
    """Asks the policy server for chunks in a background thread."""

    def __init__(self, host: str, port: int):
        self._sock = socket.create_connection((host, port), timeout=5.0)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._lock = threading.Lock()
        self._req = None                # (step, state_deg, frame)
        self._res = None                # (step the observation was taken at, chunk [n,6] deg, round trip ms, inference ms)
        self._wake = threading.Event()
        self.error: Optional[str] = None
        self.busy = False
        threading.Thread(target=self._run, daemon=True).start()

    def request(self, step: int, state_deg: np.ndarray, frame) -> None:
        with self._lock:
            self._req = (step, state_deg.copy(), frame)
            self.busy = True
        self._wake.set()

    def take(self):
        with self._lock:
            r, self._res = self._res, None
            return r

    def _read(self, n: int) -> bytes:
        b = bytearray()
        while len(b) < n:
            k = self._sock.recv(n - len(b))
            if not k:
                raise ConnectionError("policy server closed the connection")
            b += k
        return bytes(b)

    def _run(self) -> None:
        try:
            while True:
                self._wake.wait()
                self._wake.clear()
                with self._lock:
                    req, self._req = self._req, None
                if req is None:
                    continue
                step, state, f = req
                t0 = time.perf_counter()
                self._sock.sendall(REQ.pack(b"REQ1", *map(float, state), f.depth_unit, *f.intrinsics, *f.depth_intrinsics,
                                            len(f.jpeg), len(f.png)) + f.jpeg + f.png)
                n, ms = struct.unpack("<If", self._read(8))
                chunk = np.frombuffer(self._read(n * 6 * 4), "<f4").reshape(n, 6).astype(float)
                with self._lock:
                    self._res = (step, chunk, (time.perf_counter() - t0) * 1000, ms)
                    self.busy = False
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)


def key_pressed() -> bool:
    if select.select([sys.stdin], [], [], 0)[0]:
        return bool(sys.stdin.readline())
    return False


def main(args: Args) -> None:
    base = Path(args.out).expanduser() / args.name
    base.mkdir(parents=True, exist_ok=True)
    out = base / f"run_{len(list(base.glob('run_*'))) + 1:03d}"

    cam = CameraClient(args.camera_host)
    t0 = time.time()
    while cam.latest() is None:
        if time.time() - t0 > 3.0:
            raise RuntimeError(f"No camera frame from {args.camera_host} ({cam.error}). Is rs_stream running there?")
        time.sleep(0.05)
    pol = PolicyClient(args.policy_host, args.policy_port)

    last_fb = [0.0]
    cfg = D1TConfig(nic=args.nic, max_joint_speed_deg=args.max_speed_deg)
    fbd = [0.0, 0.0, 0]   # diagnostics: longest gap between D1 feedback callbacks since the last log row [ms], previous gap, callbacks

    def on_state(t, deg):
        if last_fb[0]:
            fbd[1] = (t - last_fb[0]) * 1000.0
            fbd[0] = max(fbd[0], fbd[1])
        last_fb[0] = t
        fbd[2] += 1
    robot = D1TRobot(cfg, dry_run=not args.live, on_state=on_state)
    if not args.live:
        robot.send_deg = lambda deg: None
    t0 = time.time()
    while not robot.has_state():
        if time.time() - t0 > 3.0:
            raise RuntimeError("No D1 state received. Run scripts/probe_d1.py first.")
        time.sleep(0.05)
    state = robot.get_state_deg()
    start = np.array(args.start_pose)
    off = np.abs(state[:6] - start).max()
    print("D1 now  [deg]:", np.round(state[:6], 1), " gripper", round(float(state[6]), 1))
    if off > args.start_tol_deg:
        raise SystemExit(f"Not starting: the D1 is {off:.0f} deg from the start pose {start} (limit {args.start_tol_deg:.0f}). "
                         "Bring it to the stowed pose first.")
    hold_deg = float(np.clip(state[6] - args.gripper_squeeze_deg, cfg.gripper_lower_deg, cfg.gripper_upper_deg))
    grip = robot._gripper_deg_to_normalized(hold_deg)
    print(f"gripper held at {hold_deg:.1f} deg.  " + ("LIVE: commands will be sent." if args.live else "dry run: nothing is sent."))
    print("Enter or Ctrl-C = stop")

    out.mkdir()
    log = open(out / "log.csv", "w")
    log.write("t,step," + ",".join(f"s{i}" for i in range(6)) + "," + ",".join(f"a{i}" for i in range(6)) + ","
              + ",".join(f"c{i}" for i in range(6)) + ",sent,chunk_age_steps,rt_ms,infer_ms,wait_ms,fb_gap_max_ms,fb_callbacks,loop_other_ms\n")
    robot.reset_command_history()
    # the speed limit in D1TRobot works from the last command: start it at the current pose
    robot._last_cmd = np.append(np.deg2rad(state[:6]), grip)

    chunk, chunk_step, step, rt_ms, inf_ms = None, 0, 0, 0.0, 0.0
    prev_chunk, prev_step, new_since = None, 0, 0   # for the cross-fade at a chunk switch
    last_dist = None  # distance at the image centre [m], updated every 3 steps
    meta_written = False
    in_band, frozen, frozen_at = 0, None, None   # distance-hold rule
    band_lo, band_hi = (args.fine_band_min_m, args.fine_band_max_m) if (args.fine_correct or args.fine_servo) else (args.hold_dist_min_m, args.hold_dist_max_m)
    blk_t0, blk_state = None, None               # "arm blocked" guard: commanded far from the state while the state does not move
    t_req, n_req = time.time(), 0                # time of the last request to the policy server, and how many were sent after the first
    vp = np.array([float(v) for v in args.view_pose_deg.split(",")])
    dist_rows, vp_best = [], None                 # (t, dist, J0..J5) every 3rd step; closest approach to the viewing pose
    j2_corr, n_corr, dist_hist = 0.0, 0, []
    j0_corr, lat_prev, lat_sign, lat_n, x_now = 0.0, None, 1.0, 0, None   # lateral fine correction      # fine correction: total J2 offset applied, number of corrections
    vframes, vseq = [], -1                       # video: (jpeg, png, depth unit, t) of every new camera frame
    hist, why, t_start, t_arrive = [], "", time.time(), None
    f0 = cam.latest()
    pol.request(0, state[:6], f0)
    try:
        while True:
            t_w0 = time.perf_counter()
            fresh = robot.wait_for_state()
            wait_ms = (time.perf_counter() - t_w0) * 1000.0
            state = robot.get_state_deg()
            now = time.time()
            fb_age = (time.perf_counter() - last_fb[0]) * 1000
            if key_pressed():
                why = "stopped by the operator"
                break
            if now - t_start > args.max_time:
                why = f"time limit {args.max_time:.0f} s"
                break
            if pol.error or cam.error:
                why = f"lost the policy server or the camera ({pol.error or cam.error})"
                break
            if cam.age() > 0.3:
                why = f"camera frame {cam.age():.1f} s old"
                break
            if step % 3 == 0:
                fr = cam.latest()
                if not meta_written:  # depth intrinsics for cam_view's plate-angle readout
                    with open("/dev/shm/d1_cam_meta.json", "w") as fh:
                        json.dump({"depth_unit": fr.depth_unit, "depth_intrinsics": list(map(float, fr.depth_intrinsics))}, fh)
                    meta_written = True
                for name, data in (("d1_cam.jpg", fr.jpeg), ("d1_cam_depth.png", fr.png)):  # for scripts/cam_view.py
                    with open(f"/dev/shm/{name}.tmp", "wb") as fh:
                        fh.write(data)
                    os.replace(f"/dev/shm/{name}.tmp", f"/dev/shm/{name}")
                dm = cv2.imdecode(np.frombuffer(fr.png, np.uint8), cv2.IMREAD_UNCHANGED)
                hh, ww = dm.shape
                cc = dm[hh // 2 - 12:hh // 2 + 12, ww // 2 - 12:ww // 2 + 12]
                vv = cc[cc > 0]
                last_dist = float(np.median(vv)) * fr.depth_unit if len(vv) > 50 else None
                if args.hold_steps > 0 and frozen is None:
                    if last_dist is not None and band_lo <= last_dist <= band_hi:
                        in_band += 3
                    else:
                        in_band = 0
                    if in_band >= args.hold_steps:
                        frozen, frozen_at = state[:6].copy(), now - t_start
                        print(f"\n[hold] distance {last_dist:.3f} m stayed in {args.hold_dist_min_m}-{args.hold_dist_max_m} m for "
                              f"{args.hold_steps} steps: target frozen at {np.round(frozen, 1)} ({frozen_at:.1f} s)")
                        if args.fine_servo:
                            why = "held (fine servo follows)"
                            break
                dist_hist.append(last_dist)
                dist_rows.append((now - t_start, last_dist, *state[:6]))
                dev = float(np.abs(state[:6] - vp).max())
                if len(dist_hist) >= 3 and None not in dist_hist[-3:] and (vp_best is None or dev < vp_best[0]):
                    # only keep the frame here: measuring it takes ~0.3 s and stalled the whole control loop on 12/17 (done after the loop)
                    vp_best = (dev, float(np.median(dist_hist[-3:])), now - t_start, None, None, None, state[:6].copy(),
                               (fr.jpeg, fr.png, fr.depth_unit, fr.depth_intrinsics))
                if (args.fine_correct and frozen is not None and step % args.fine_period_steps < 3 and len(dist_hist) >= 3
                        and None not in dist_hist[-3:] and np.abs(state[:6] - frozen).max() <= 1.5):
                    e = float(np.median(dist_hist[-3:])) - args.fine_target_m   # + = too far
                    if abs(e) > args.fine_tol_m:
                        d = float(np.clip(-args.fine_gain * e * 1000 / args.fine_mm_per_deg, -args.fine_step_max_deg, args.fine_step_max_deg))
                        d = float(np.clip(j2_corr + d, -args.fine_total_max_deg, args.fine_total_max_deg)) - j2_corr
                        if abs(d) >= 0.2:
                            frozen = frozen.copy(); frozen[2] += d; j2_corr += d; n_corr += 1
                            print(f"\n[fine] distance {np.median(dist_hist[-3:]):.3f} m (target {args.fine_target_m}): J2 {d:+.1f} deg (total {j2_corr:+.1f})")
                if args.fine_correct and args.fine_lateral and frozen is not None and step % args.fine_period_steps < 3:
                    xs = bead_x_frac(cv2.imdecode(np.frombuffer(fr.jpeg, np.uint8), cv2.IMREAD_COLOR))
                    if xs is not None and np.abs(state[:6] - frozen).max() <= 1.5:
                        x_now = xs
                        err = args.fine_x_target - xs
                        if lat_prev is not None and abs(err) > abs(lat_prev[0]) + 0.03:   # the last move made it worse: undo, flip the sign
                            frozen = frozen.copy(); frozen[0] -= lat_prev[1]; j0_corr -= lat_prev[1]; lat_sign = -lat_sign
                            print(f"\n[fine] bead x {xs:.3f}: the last J0 move made it worse -> undone {-lat_prev[1]:+.1f} deg, sign flipped")
                            lat_prev = None
                        elif abs(err) > args.fine_x_tol:
                            d = float(np.clip(lat_sign * args.fine_lat_gain * args.fine_j0_per_x * err, -args.fine_lat_step_max_deg, args.fine_lat_step_max_deg))
                            d = float(np.clip(j0_corr + d, -args.fine_lat_total_max_deg, args.fine_lat_total_max_deg)) - j0_corr
                            if abs(d) >= 0.2:
                                frozen = frozen.copy(); frozen[0] += d; j0_corr += d; lat_n += 1; lat_prev = (err, d)
                                print(f"\n[fine] bead x {xs:.3f} (target {args.fine_x_target}): J0 {d:+.1f} deg (total {j0_corr:+.1f})")
                        else:
                            lat_prev = None
                if len(vv) > 50 and float(np.median(vv)) * fr.depth_unit < args.min_dist_m:
                    why = f"too close: {float(np.median(vv)) * fr.depth_unit:.3f} m at the image centre (limit {args.min_dist_m:.2f})"
                    break
            if args.video:
                fv = cam.latest()
                if fv is not None and fv.seq != vseq:
                    vseq = fv.seq
                    vframes.append((fv.jpeg, fv.png, fv.depth_unit, now - t_start))
            r = pol.take()
            if r is not None:
                if chunk is not None:
                    prev_chunk, prev_step = chunk, chunk_step
                new_since = step
                chunk_step, chunk, rt_ms, inf_ms = r
            if not fresh:
                continue  # feedback stalled: send nothing (see record_demo.py)
            if chunk is None:
                continue  # waiting for the first chunk; the D1 holds
            i = step - chunk_step
            a = chunk[min(i, len(chunk) - 1)]
            j = step - new_since
            if prev_chunk is not None and j < args.blend_steps:
                old = prev_chunk[min(step - prev_step, len(prev_chunk) - 1)]
                w = (j + 1) / (args.blend_steps + 1)
                a = (1.0 - w) * old + w * a
            if frozen is not None:
                a = frozen
            jump = np.abs(a - state[:6]).max()
            if jump > args.max_jump_deg:
                why = f"policy target {jump:.0f} deg away from the D1 (limit {args.max_jump_deg:.0f}): {np.round(a, 0)}"
                break
            sent = fb_age <= args.max_send_lag_ms
            if sent:
                robot.command_joint_state(np.append(np.deg2rad(a), grip))
            c = np.rad2deg(robot._last_cmd[:6])
            log.write(f"{now:.3f},{step}," + ",".join(f"{v:.2f}" for v in state[:6]) + "," + ",".join(f"{v:.2f}" for v in a) + ","
                      + ",".join(f"{v:.2f}" for v in c) + f",{int(sent)},{i},{rt_ms:.0f},{inf_ms:.0f},{wait_ms:.1f},{fbd[0]:.1f},{fbd[2]},{(time.perf_counter() - t_w0) * 1000.0 - wait_ms:.1f}\n")
            fbd[0] = 0.0
            if args.live and sent:
                moved = blk_state is None or np.abs(state[:6] - blk_state).max() > 0.3
                if np.abs(c - state[:6]).max() > 8.0 and not moved:
                    blk_t0 = blk_t0 or now
                    if now - blk_t0 > 0.8:
                        why = (f"arm blocked: commanded {np.abs(c - state[:6]).max():.0f} deg away but not moving for {now - blk_t0:.1f} s "
                               f"at {np.round(state[:6], 0)} - something may be in the way (cable? part? the robot's body?)")
                        break
                else:
                    blk_t0 = None
                blk_state = state[:6].copy() if moved else blk_state
            step += 1
            # re-plan by TIME, not by step count (12/17: with the loop at ~4 Hz 60 steps took 15 s and the policy sat at the viewing pose)
            need_s = (args.first_replan if n_req == 0 else args.replan) / cfg.feedback_hz
            if now - t_req >= need_s and not pol.busy:
                pol.request(step, state[:6], cam.latest())
                t_req, n_req = now, n_req + 1
            # arrival: moved away from the start, then still. In a dry run the D1 never moves, so look at the target instead.
            hist.append(state[:6].copy() if args.live else c.copy())
            m = int(args.done_still_s * cfg.feedback_hz)
            if len(hist) > m:
                w = np.array(hist[-m:])
                if (np.abs(hist[-1] - hist[0]).max() >= 20.0 and (w.max(0) - w.min(0)).max() <= 1.5
                        and last_dist is not None and last_dist <= args.arrive_max_dist_m):
                    t_arrive = now - args.done_still_s
                    why = "arrived (still for %.0f s)" % args.done_still_s
                    break
    except KeyboardInterrupt:
        why = "stopped by the operator (Ctrl-C)"
    log.close()
    servo_res = None
    too_close = why.startswith("too close")
    if args.live and (too_close or why.startswith("arm blocked")):   # the D1 keeps going to the last target after the loop ends: hold where it is now instead
        st_now = robot.get_state_deg()
        robot._last_cmd = np.append(np.deg2rad(st_now[:6]), grip)
        robot.command_joint_state(robot._last_cmd)
    recover = too_close and last_dist is not None and last_dist >= 0.075   # 7.5 cm or more: the servo can back off to 0.15 m
    if args.fine_servo and (why.startswith("held") or why.startswith("arrived") or recover):
        jf = Path(args.servo.jac_file).expanduser()
        if not jf.exists():
            print(f"[servo] no response matrix at {jf}: run scripts/fine_servo.py --calibrate --live once first")
        else:
            try:
                print("\n[servo] aligning on the bead (Enter stops) ...")
                def on_servo_frame(fv):   # the run's video and scripts/cam_view.py (12/17: cam_view showed a 20 s old frame during the alignment)
                    if args.video:
                        vframes.append((fv.jpeg, fv.png, fv.depth_unit, time.time() - t_start))
                    for name, data in (("d1_cam.jpg", fv.jpeg), ("d1_cam_depth.png", fv.png)):
                        with open(f"/dev/shm/{name}.tmp", "wb") as fh:
                            fh.write(data)
                        os.replace(f"/dev/shm/{name}.tmp", f"/dev/shm/{name}")
                # the response matrix depends on the pose: take the saved one measured closest to where the arm is now
                st_j, best_j = robot.get_state_deg()[:6], None
                for cand in sorted(jf.parent.glob(jf.stem + "*.json")):
                    try:
                        cj = json.loads(cand.read_text())
                        dd = float(np.abs(np.array(cj["pose"])[:6] - st_j).max()) if "pose" in cj else 1e9
                    except Exception:  # noqa: BLE001
                        continue
                    if best_j is None or dd < best_j[0]:
                        best_j = (dd, cand, cj)
                if best_j is not None:
                    print(f"[servo] response matrix: {best_j[1].name} (measured {best_j[0]:.0f} deg from here at most)")
                    jf = best_j[1]
                al = Aligner(robot, cam, cfg, last_fb, grip, replace(args.servo, min_dist_m=0.07) if recover else args.servo, make_traj, lambda: key_pressed(), on_frame=on_servo_frame)
                servo_res = al.run(np.array(json.loads(jf.read_text())["J"]))
                servo_res.pop("J", None)
                print(f"[servo] {'OK' if servo_res['ok'] else 'NOT within tolerance (' + servo_res['reason'] + ')'}: "
                      f"{servo_res['n_iter']} iterations, {servo_res.get('elapsed_s')} s; final "
                      + str({n: round(v, 3) for n, v in zip(SERVO_NAMES, servo_res.get('f', []))}))
                why += " + servo " + ("ok" if servo_res["ok"] else "not ok: " + servo_res["reason"])
            except KeyboardInterrupt:
                why += " + servo stopped"
    f = cam.latest()
    (out / "start.jpg").write_bytes(f0.jpeg)
    (out / "final.jpg").write_bytes(f.jpeg)
    (out / "final_depth.png").write_bytes(f.png)
    if args.video and vframes:
        print(f"encoding video ({len(vframes)} frames) ...")
        write_video(str(out / "video.mp4"), vframes, fps=30.0, title=f"{args.name} {out.name}")
        print("video:", out / "video.mp4")
    with open(out / "dist.csv", "w") as fh:
        fh.write("t,center_dist_m,J0,J1,J2,J3,J4,J5\n")
        for r_ in dist_rows:
            fh.write(f"{r_[0]:.2f}," + ("" if r_[1] is None else f"{r_[1]:.3f}") + "," + ",".join(f"{v:.1f}" for v in r_[2:]) + "\n")
    if servo_res is not None:
        last_dist = center_dist(depth_image(f.png, f.depth_unit))
    if vp_best is not None:
        jp_, pn_, du_, di_ = vp_best[7]
        cx_ = bead_x_frac(cv2.imdecode(np.frombuffer(jp_, np.uint8), cv2.IMREAD_COLOR))
        cd_ = None if cx_ is None else corner_dist(depth_image(pn_, du_), cx_)
        mf_ = measure_features(jp_, pn_, du_, di_, args.servo.base_side)
        vp_best = (*vp_best[:3], cd_, cx_, mf_, vp_best[6])
    res = {"view_pose_features": None if vp_best is None or vp_best[5] is None else {k: (None if v is None else round(float(v), 4)) for k, v in vp_best[5].items()},
           "view_pose_q_deg": None if vp_best is None else [round(float(v), 1) for v in vp_best[6]],
           "servo": servo_res, "view_pose_dev_deg": None if vp_best is None else round(vp_best[0], 1),
           "view_pose_dist_m": None if vp_best is None else round(vp_best[1], 3),
           "view_pose_corner_m": None if vp_best is None or vp_best[3] is None else round(vp_best[3], 3),
           "view_pose_bead_x": None if vp_best is None or vp_best[4] is None else round(vp_best[4], 3),
           "view_pose_t_s": None if vp_best is None else round(vp_best[2], 2), "name": args.name, "live": args.live, "ended": why, "steps": step,
           "time_to_arrive_s": None if t_arrive is None else round(t_arrive - t_start, 2),
           "final_state_deg": [round(float(v), 1) for v in robot.get_state_deg()[:6]],
           "final_target_deg": [round(float(v), 1) for v in np.rad2deg(robot._last_cmd[:6])],
           "last_round_trip_ms": round(rt_ms), "last_inference_ms": round(inf_ms), "max_speed_deg": args.max_speed_deg,
           "depth_unit_m": f.depth_unit, "frozen_at_s": None if frozen_at is None else round(frozen_at, 2),
           "frozen_target_deg": None if frozen is None else [round(float(v), 1) for v in frozen],
           "final_center_dist_m": None if last_dist is None else round(last_dist, 3),
           "fine_correct": args.fine_correct, "fine_j0_total_deg": round(j0_corr, 1), "fine_lat_n": lat_n, "final_bead_x": x_now, "fine_j2_total_deg": round(j2_corr, 1), "fine_n": n_corr}
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"\nended: {why}")
    print(json.dumps(res, ensure_ascii=False))
    print(f"saved to {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
