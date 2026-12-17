"""GELLO -> D1-T teleoperation that also records demonstrations (for imitation learning). 2026-12-08

Same control path as scripts/teleop.py (one command per D1 feedback, 30 Hz), plus:
  - records, per feedback: time, leader joints (action), D1 joints (state), the command actually sent
  - J6 is held at --gripper-deg (default -12) and the leader's gripper is ignored
    (the gripper holds the camera during inspection; plain teleop would drop it)

    # dry run (reads the leader and the D1, sends nothing), still records
    uv run python scripts/record_demo.py --gello-port /dev/ttyUSB0 --nic enp2s0 --task unfold_to_bead
    # live
    uv run python scripts/record_demo.py --gello-port /dev/ttyUSB0 --nic enp2s0 --task unfold_to_bead --camera-host 192.168.123.18 --live

Keys (type, then Enter):
    Enter   start an episode / stop it and save
            (it also stops and saves by itself when the leader has moved and then stayed still for --auto-stop-s, 2 s)
    x       stop the episode and discard it
    Ctrl-C  quit (an episode in progress is discarded)

Two-stage mode (--view-pose "91,7,65,3,-16,8"; 2026-12-15):
    stage 1  Enter -> the D1 goes from the stowed pose to the shared "viewing pose" along the same scripted joint path
             every time (the recorded action is the scripted command), then waits for the leader to match it
    stage 2  the leader takes over (teleop) and you close in on the bead; stops by itself when the leader stays still
    after saving/discarding the D1 goes back to the stowed pose by itself (not recorded), then waits for the next Enter.
    The D1 waits at the viewing pose until the leader is within --view-tol-deg of it on every joint (the wait is not
    recorded; the diff is printed every second). Start with the D1 stowed.
    npz gets `stage` [N]: 0 = scripted/hold, 1 = leader.

Output: <out>/<task>/ep_NNNN/data.npz and meta.json
    t            [N]    unix time of the D1 feedback the row belongs to
    leader       [N,7]  leader pose: J0..J5 [rad], gripper 0..1 (after --gripper-deg override) = action
    state_deg    [N,7]  D1 feedback J0..J6 [deg], read right before the command of this row = observation
    sent         [N]    False = this cycle's command was skipped because it would have left too late after the feedback
    cmd          [N,7]  what was sent after limits and the speed limit: J0..J5 [rad], gripper 0..1 (NaN in dry run before any command)
    state_age    [N]    age of the D1 feedback when the row was taken [s] (large = feedback stalled)
While running with a camera, `/usr/bin/python3 -s scripts/cam_view.py` (another terminal) shows the live image with a
centre mark and the distance at the centre, for lining up the end pose.

With --camera-host (wrist camera stream, ~/riku_rs/rs_stream on the Go2's onboard PC):
    cam_idx      [N]    index of the camera frame that was the newest when the row was taken (-1 = none)
    cam_age      [N]    how old that frame was [s]
    cam_t        [M]    receive time of each saved frame; color/NNNNNN.jpg, depth/NNNNNN.png (16-bit, see meta.json for the unit)
    Colour and depth are NOT pixel-aligned (different intrinsics, same viewpoint); both intrinsics are in meta.json.
"""

import json
import os
import select
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tyro
from gello.agents.gello_agent import GelloAgent

from d1t_teleop.camera_client import CameraClient
from d1t_teleop.config import LEADER_CONFIG, D1TConfig
from d1t_teleop.d1t_robot import D1TRobot


@dataclass
class Args:
    gello_port: str
    task: str
    """Task name; episodes go to <out>/<task>/."""

    nic: str = "eth0"
    live: bool = False
    """Actually publish commands. Without it the D1 is only read."""

    out: str = "~/d1_demos"
    gripper_deg: Optional[float] = None
    """Hold J6 at this angle [deg]. Default: the angle the gripper is at on startup minus --gripper-squeeze-deg, i.e.
    keep holding whatever it holds (the wrist camera: about 32 deg). The leader's gripper is ignored either way."""

    gripper_squeeze_deg: float = 3.0
    """How far past the current angle the default gripper target is [deg] (keeps a light grip on the camera).
    2026-12-08: commanding -12 against the camera body (stops at 32-33 deg, 45 deg short) was followed, on the 2nd live
    run, by the D1 feedback stalling 0.5 s at a time right after startup. Not proven to be the cause."""

    follow_gripper: bool = False
    """Follow the leader's gripper instead of holding (drops the camera if the gripper is holding it)."""

    camera_host: Optional[str] = None
    """Record the wrist camera stream from this host (e.g. 192.168.123.18). Start rs_stream there first."""

    max_send_lag_ms: float = 8.0
    """Skip a cycle's command if it would leave later than this after the D1 feedback (see the main loop)."""

    auto_stop_s: float = 2.0
    """Stop and save by itself once the leader has moved (>= 20 deg on some joint since the start) and then stayed
    still (every joint within 1.5 deg) for this long. For when both hands are on the leader at the end pose.
    0 = off (stop with Enter only)."""

    view_pose: Optional[str] = None
    """Two-stage mode: the shared viewing pose J0..J5 [deg], comma separated (e.g. "91,7,65,3,-16,8")."""

    script_speed_deg: float = 40.0
    """Peak joint speed of the scripted stage 1 / return to stow [deg/s]."""

    takeover: str = "relative"
    """Two-stage hand-over. "relative": while the D1 waits at the viewing pose, press Enter with the leader held still; from
    then on the D1 command is leader + (viewing pose - leader at that moment), so the leader never has to be matched.
    "absolute": the leader must be within --view-tol-deg of the viewing pose (it then takes over by itself)."""

    view_tol_deg: float = 10.0
    """Two-stage mode: the leader must be within this of the viewing pose on every joint for it to take over."""

    target_pose: Optional[str] = None
    """The reference end pose J0..J5 [deg], comma separated (e.g. "89,65,46,2,-69,12" = standard-position ep_0003 of unfold_v3).
    With it: scripts/cam_view.py shows the difference to it live, and an episode whose end pose is farther than --pose-tol-deg
    on any joint, or whose centre distance is off --target-dist-m by more than --dist-tol-m, is discarded when it is saved
    (2026-12-15: end poses that differ between demos along the redundant joints J1/J2/J4 averaged out into an imprecise policy)."""

    pose_tol_deg: float = 4.0

    keep_ng: bool = True
    """An episode that fails the --target-pose check is saved under <out>/<task>_ng/ instead of being thrown away
    (2026-12-15: 20 episodes were discarded and lost). Train only on <task>/ unless you decide otherwise."""

    target_dist_m: float = 0.15
    dist_tol_m: float = 0.015

    sync_speed_deg: float = 20.0
    max_episode_s: float = 120.0


def key_pressed() -> Optional[str]:
    """A line typed on stdin since the last call ('' for a bare Enter), or None."""
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        return line.strip().lower() if line else None  # '' = stdin closed
    return None


def make_traj(a: np.ndarray, b: np.ndarray, speed_deg: float, hz: float, grip: Optional[float]) -> np.ndarray:
    """Smoothstep joint-space path a -> b (7-vectors, rad), peak speed speed_deg. The path depends only on a and b."""
    d = float(np.abs(np.rad2deg(b[:6] - a[:6])).max())
    n = max(2, int(d / speed_deg * hz * 1.5) + 1)
    u = np.linspace(0.0, 1.0, n)
    u = u * u * (3 - 2 * u)
    out = a[None, :] + (b - a)[None, :] * u[:, None]
    out[:, 6] = a[6] if grip is None else grip
    return out


def main(args: Args) -> None:
    out = Path(args.out).expanduser() / args.task
    out.mkdir(parents=True, exist_ok=True)
    n_done = len(list(out.glob("ep_*")))

    agent = GelloAgent(port=args.gello_port, dynamixel_config=LEADER_CONFIG)
    if getattr(agent._robot._driver, "_is_fake", False):
        raise RuntimeError(f"Could not open the GELLO on {args.gello_port} (fake driver in use).")

    cam = None
    if args.camera_host:
        cam = CameraClient(args.camera_host)
        t0 = time.time()
        while cam.latest() is None:
            if time.time() - t0 > 3.0:
                raise RuntimeError(f"No camera frame from {args.camera_host} ({cam.error}). Is rs_stream running there?")
            time.sleep(0.05)
        f = cam.latest()
        print(f"camera: {f.width}x{f.height}, depth unit {f.depth_unit:.4g} m")

    cfg = D1TConfig(nic=args.nic)
    last_fb = [0.0]  # perf_counter time of the newest D1 feedback (set in the DDS callback)

    def on_state(t: float, deg: np.ndarray) -> None:
        last_fb[0] = t

    robot = D1TRobot(cfg, dry_run=not args.live, on_state=on_state)
    if not args.live:
        robot.send_deg = lambda deg: None  # dry run: keep the limits/rate-limit bookkeeping, print nothing
    t0 = time.time()
    while not robot.has_state():
        if time.time() - t0 > 3.0:
            raise RuntimeError("No D1 state received. Run scripts/probe_d1.py first.")
        time.sleep(0.05)
    grip = None
    if not args.follow_gripper:
        now_deg = float(robot.get_state_deg()[6])
        hold_deg = args.gripper_deg if args.gripper_deg is not None else now_deg - args.gripper_squeeze_deg
        hold_deg = float(np.clip(hold_deg, cfg.gripper_lower_deg, cfg.gripper_upper_deg))
        grip = robot._gripper_deg_to_normalized(hold_deg)
        print(f"gripper: held at {hold_deg:.1f} deg (now {now_deg:.1f} deg); the leader's gripper is ignored")
    args.gripper_deg = None if grip is None else hold_deg  # what goes into meta.json

    def read_leader() -> np.ndarray:
        q = np.asarray(agent.act({}), dtype=float)
        if grip is not None:
            q[6] = grip
        return q

    leader, follower = read_leader(), robot.get_joint_state()
    print("leader   [deg]:", np.round(np.rad2deg(leader[:6]), 1), "gripper:", round(leader[6], 2))
    print("follower [deg]:", np.round(np.rad2deg(follower[:6]), 1), "gripper:", round(follower[6], 2))
    delta = np.abs(leader[:6] - follower[:6]).max()
    # the gripper is part of the sync too (teleop.py lets it jump: ~70 deg in 0.3 s); move it at the same speed limit
    grip_deg = abs(leader[6] - follower[6]) * abs(cfg.gripper_closed_deg - cfg.gripper_open_deg)
    steps = max(1, int(max(np.rad2deg(delta), grip_deg) / args.sync_speed_deg * cfg.feedback_hz))
    print(f"syncing: max diff {np.rad2deg(delta):.1f} deg (gripper {grip_deg:.0f} deg) over {steps / cfg.feedback_hz:.1f} s" + ("" if args.live else "  [dry run: nothing is sent]"))
    robot.reset_command_history()
    view = view_full = stow = None
    mode, traj, ti, follow_start = "follow", None, 0, 0
    offset = np.zeros(7)  # relative takeover: D1 command = leader + offset
    POSITIONS = {"s": "standard", "f": "far", "n": "near", "m": "mid"}
    position = None  # label of the part position for the next episode (two-stage mode; reset after each episode)
    if args.view_pose:
        view = np.deg2rad(np.array([float(x) for x in args.view_pose.split(",")]))
        if view.shape != (6,):
            raise ValueError("--view-pose needs 6 comma separated angles")
        stow = robot.get_joint_state().copy()
        if np.rad2deg(stow[1]) > -60:
            raise RuntimeError(f"Two-stage mode: start with the D1 stowed (J1 is {np.rad2deg(stow[1]):.0f} deg, expected about -87)")
        view_full = np.append(view, stow[6] if grip is None else grip)
        mode = "idle"
        print("two-stage mode: stow", np.round(np.rad2deg(stow[:6]), 1), "-> view", np.round(np.rad2deg(view), 1),
              "; hold the leader at the viewing pose, then Enter")
    else:
        for q in np.linspace(follower, leader, steps):
            if robot.wait_for_state() and time.perf_counter() - last_fb[0] <= args.max_send_lag_ms / 1000.0:
                robot.command_joint_state(q)  # like the main loop: only right after a feedback

    print(f"teleop running. {n_done} episode(s) already in {out}")
    print("Enter = start / stop+save, x = discard, Ctrl-C = quit")
    rows, ep_t0 = None, 0.0
    frames, cam_warned = {}, 0.0  # frames: seq -> Frame, for the episode in progress
    stall_warned, n_stall, n_late, hold_warned = 0.0, 0, 0, 0.0
    # every cycle, recording or not, for diagnosing feedback stalls (2026-12-08)
    log = open(out / f"_loop_{time.strftime('%m%d_%H%M%S')}.csv", "w")
    log.write("t,fresh,fb_age_ms,leader_read_ms,sent,recording,leader_step_deg,state_step_deg,cam_age_ms\n")
    prev_q, prev_state, prev_seq = None, None, -1
    target = None if args.target_pose is None else np.array([float(x) for x in args.target_pose.split(",")])
    step_i = 0
    meta_written = False
    try:
        while True:
            if view is not None and rows is None and mode in ("fwd", "hold", "follow"):
                traj = make_traj(robot.get_joint_state().copy(), stow, args.script_speed_deg, cfg.feedback_hz, grip)
                ti, mode, position = 0, "back", None
                print("  returning to stow ...")
            t_r = time.perf_counter()
            q = lq = read_leader()
            read_ms = (time.perf_counter() - t_r) * 1000
            fresh = robot.wait_for_state()
            age = robot.state_age()
            state = robot.get_state_deg()
            now = time.time()
            fb_age = (time.perf_counter() - last_fb[0]) * 1000
            will_send = fresh and fb_age <= args.max_send_lag_ms
            log.write(f"{now:.3f},{int(fresh)},{fb_age:.1f},{read_ms:.1f},{int(will_send)},{int(rows is not None)},"
                      f"{0 if prev_q is None else np.rad2deg(np.abs(q[:6] - prev_q[:6]).max()):.2f},"
                      f"{0 if prev_state is None else np.abs(state[:6] - prev_state[:6]).max():.2f},"
                      f"{-1 if cam is None else cam.age() * 1000:.0f}\n")
            prev_q, prev_state = q, state
            if not fresh:
                # No feedback within 0.1 s. Do NOT send: a write that lands while marm_controller_node is reading the
                # servos makes its reads time out and stalls the feedback further (see d1t_robot.py). teleop.py sends
                # anyway; on 2026-12-08 that came with stalls repeating every 0.5 s. The D1 holds its last target.
                n_stall += 1
                if now - stall_warned > 1.0:
                    stall_warned = now
                    print(f"[warn] D1 feedback stalled ({age:.2f} s old, {n_stall} misses so far): not sending until it resumes")
                if rows is not None:
                    print("  episode discarded (D1 feedback stalled)")
                    rows = None
                continue
            # Send only right after a feedback. marm_controller_node's serial bus is idle for ~22 ms after it publishes;
            # a command that leaves later than that can land in its next read (-> the stall above). This happens when the
            # feedback came in while we were still reading the leader. 2026-12-08: measured 0.4 ms median but up to 33 ms.
            if view is not None:
                if mode in ("fwd", "back"):
                    q = traj[min(ti, len(traj) - 1)].copy()
                    ti += 1
                elif mode == "hold":
                    q = view_full.copy()
                    if now - hold_warned > 1.0:
                        hold_warned = now
                        if args.takeover == "relative":
                            print("  D1 is at the viewing pose. Hold the leader still and press Enter to take over")
                        else:
                            print("  waiting: move the leader to the viewing pose; leader-view [deg]:", np.round(np.rad2deg(lq[:6] - view), 0).tolist())
                elif mode == "idle":
                    q = None
                elif mode == "follow":
                    q = lq + offset
                    q[6] = lq[6]
            sent = will_send and q is not None
            if sent:
                robot.command_joint_state(q)
            elif q is not None:
                n_late += 1  # the D1 keeps its last target for this cycle
            f = cam.latest() if cam is not None else None
            if f is not None and f.seq != prev_seq and f.seq % 3 == 0:
                # newest frame for scripts/cam_view.py (a separate process, so drawing never delays this loop)
                prev_seq = f.seq
                if not meta_written:  # depth intrinsics for cam_view's plate-angle readout
                    with open("/dev/shm/d1_cam_meta.json", "w") as fh:
                        json.dump({"depth_unit": f.depth_unit, "depth_intrinsics": list(map(float, f.depth_intrinsics))}, fh)
                    meta_written = True
                for name, data in (("d1_cam.jpg", f.jpeg), ("d1_cam_depth.png", f.png)):
                    with open(f"/dev/shm/{name}.tmp", "wb") as fh:
                        fh.write(data)
                    os.replace(f"/dev/shm/{name}.tmp", f"/dev/shm/{name}")
            if target is not None and step_i % 3 == 0:
                with open("/dev/shm/d1_guide.json.tmp", "w") as fh:
                    json.dump({"t": now, "state": [round(float(v), 1) for v in state[:6]], "target": target.tolist(), "tol": args.pose_tol_deg}, fh)
                os.replace("/dev/shm/d1_guide.json.tmp", "/dev/shm/d1_guide.json")
            step_i += 1
            if cam is not None and now - f.t_rx > 0.2 and now - cam_warned > 2.0:
                cam_warned = now
                print(f"[warn] camera frame is {now - f.t_rx:.2f} s old ({cam.error or 'stream stalled'})")
            if rows is not None and mode != "hold":  # frames while waiting for the leader to match are not recorded
                cmd = robot._last_cmd if robot._last_cmd is not None else np.full(7, np.nan)
                rows.append((now - age, q.copy(), state, cmd.copy(), age, -1 if f is None else f.seq, np.nan if f is None else now - f.t_rx, sent, 1 if mode == "follow" else 0))
                if f is not None:
                    frames[f.seq] = f
                if now - ep_t0 > args.max_episode_s:
                    print(f"[warn] episode longer than {args.max_episode_s:.0f} s: discarded")
                    rows = None
            if view is not None:
                if mode == "fwd" and ti >= len(traj):
                    mode = "hold"
                elif mode == "back" and ti >= len(traj):
                    mode = "idle"
                    print("  stowed. move the part, type its position (s/f/n/m) + Enter, then Enter to start")
                elif mode == "hold" and args.takeover == "absolute" and np.rad2deg(np.abs(lq[:6] - view)).max() <= args.view_tol_deg:
                    mode, follow_start = "follow", (len(rows) if rows is not None else 0)
                    print("  leader takes over")
            k = key_pressed()
            if k is None and rows is not None and args.auto_stop_s > 0 and (view is None or mode == "follow"):
                m = int(args.auto_stop_s * cfg.feedback_hz)
                seg = rows[follow_start:] if view is not None else rows
                if len(seg) > m:
                    lead = np.rad2deg(np.array([r[1][:6] for r in seg[-m:]]))
                    moved = np.abs(np.rad2deg(seg[-1][1][:6] - seg[0][1][:6])).max() >= 20.0
                    if moved and (lead.max(0) - lead.min(0)).max() <= 1.5:
                        print("\a  leader still: stopping by itself")
                        k = ""
            if k is None:
                continue
            if k in POSITIONS and view is not None and rows is None and mode == "idle":
                position = POSITIONS[k]
                print(f"  part position for the next episode: {position}  (Enter to start)")
            elif k == "p":
                # print the D1's current pose (for choosing the shared "viewing pose" of the two-stage demos)
                print("  pose [deg] J0..J6:", np.round(state, 1).tolist())
            elif rows is None and k == "" and view is not None and mode != "idle":
                print("  busy (returning to stow); wait")
            elif rows is None and k == "" and view is not None and position is None:
                print("  set the part position first: s = standard, f = far (+5 cm), n = near (-5 cm), m = in between, then Enter")
            elif rows is None and k == "":
                if view is not None:
                    traj = make_traj(robot.get_joint_state().copy(), view_full, args.script_speed_deg, cfg.feedback_hz, grip)
                    ti, mode = 0, "fwd"
                rows, ep_t0 = [], now
                frames = {}
                print(f"  ● recording ep_{n_done + 1:04d} ... (Enter = stop+save, x = discard)")
            elif rows is not None and k == "x":
                rows = None
                print("  discarded")
            elif rows is not None and k == "" and view is not None and mode == "hold" and args.takeover == "relative":
                offset = np.zeros(7)
                offset[:6] = view - lq[:6]
                mode, follow_start = "follow", len(rows)
                print("  leader takes over (relative); offset [deg]:", np.round(np.rad2deg(offset[:6]), 0).tolist())
            elif rows is not None and k == "" and view is not None and mode != "follow":
                print("  not saved: the leader has not taken over yet (match the leader to the viewing pose, or x = discard)")
            elif rows is not None and k == "":
                if len(rows) < 15:
                    print("  too short (< 0.5 s): discarded")
                    rows = None
                    continue
                if cam is not None and np.nanmax([r[6] for r in rows]) > 0.5:
                    print(f"  camera stalled during the episode (frame up to {np.nanmax([r[6] for r in rows]):.1f} s old): discarded")
                    rows = None
                    continue
                if target is not None:
                    end = np.median(np.array([r[2][:6] for r in rows[-15:]]), axis=0)
                    diff = end - target
                    problems = [f"J{i} {diff[i]:+.1f}" for i in range(6) if abs(diff[i]) > args.pose_tol_deg]
                    ff = frames[max(frames)] if frames else None
                    dist = None
                    if ff is not None:
                        dm = cv2.imdecode(np.frombuffer(ff.png, np.uint8), cv2.IMREAD_UNCHANGED)
                        hh, ww = dm.shape
                        cc = dm[hh // 2 - 12:hh // 2 + 12, ww // 2 - 12:ww // 2 + 12]
                        vv = cc[cc > 0]
                        dist = float(np.median(vv)) * ff.depth_unit if len(vv) > 50 else None
                    if dist is None or abs(dist - args.target_dist_m) > args.dist_tol_m:
                        problems.append("distance " + ("--" if dist is None else f"{dist:.3f} m"))
                    with open(out / "_qc_log.csv", "a") as qf:  # every attempt, OK or NG (so tolerances can be tuned from real data)
                        qf.write(f"{time.strftime('%m%d_%H%M%S')},{'NG' if problems else 'OK'},"
                                 + ",".join(f"{v:.1f}" for v in end) + "," + ",".join(f"{v:.1f}" for v in diff) + ","
                                 + ("" if dist is None else f"{dist:.3f}") + f",{len(rows)}\n")
                    if problems and not args.keep_ng:
                        print("  NG, discarded:", ", ".join(problems), f"(limits: {args.pose_tol_deg:.0f} deg, {args.target_dist_m}±{args.dist_tol_m} m)")
                        rows = None
                        continue
                    if problems:
                        print("  NG (kept in the _ng folder, not for training as is):", ", ".join(problems), f"(limits: {args.pose_tol_deg:.0f} deg, {args.target_dist_m}±{args.dist_tol_m} m)")
                    else:
                        print(f"  OK: end pose within {args.pose_tol_deg:.0f} deg of the reference, distance {dist:.3f} m")
                if target is not None and problems:
                    ng_root = out.parent / (args.task + "_ng")
                    ng_root.mkdir(exist_ok=True)
                    d = ng_root / f"ep_{len(list(ng_root.glob('ep_*'))) + 1:04d}"
                else:
                    n_done += 1
                    d = out / f"ep_{n_done:04d}"
                d.mkdir()
                t = np.array([r[0] for r in rows])
                seqs = sorted(frames)
                idx = {s_: i for i, s_ in enumerate(seqs)}
                np.savez_compressed(
                    d / "data.npz", t=t, leader=np.array([r[1] for r in rows]), state_deg=np.array([r[2] for r in rows]),
                    cmd=np.array([r[3] for r in rows]), state_age=np.array([r[4] for r in rows]),
                    cam_idx=np.array([idx.get(r[5], -1) for r in rows]), cam_age=np.array([r[6] for r in rows]), stage=np.array([r[8] for r in rows]),
                    cam_t=np.array([frames[s_].t_rx for s_ in seqs]), sent=np.array([r[7] for r in rows]))
                if seqs:
                    (d / "color").mkdir()
                    (d / "depth").mkdir()
                    for i, s_ in enumerate(seqs):
                        (d / "color" / f"{i:06d}.jpg").write_bytes(frames[s_].jpeg)
                        (d / "depth" / f"{i:06d}.png").write_bytes(frames[s_].png)
                dt = np.diff(t)
                meta = {"task": args.task, "live": args.live, "gripper_deg": args.gripper_deg, "view_pose_deg": args.view_pose, "takeover": args.takeover if args.view_pose else None, "position": position, "stage1_frames": int(sum(r[8] == 0 for r in rows)), "frames": len(rows),
                        "duration_s": round(float(t[-1] - t[0]), 2), "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ep_t0)),
                        "dt_median_ms": round(float(np.median(dt)) * 1000, 1), "dt_max_ms": round(float(dt.max()) * 1000, 1),
                        "stalls_over_100ms": int((dt > 0.1).sum()), "commands_skipped_late": int(sum(not r[7] for r in rows))}
                if seqs:
                    f0 = frames[seqs[0]]
                    meta["camera"] = {"frames": len(seqs), "skipped": int(seqs[-1] - seqs[0] + 1 - len(seqs)), "width": f0.width, "height": f0.height,
                                      "depth_unit_m": f0.depth_unit, "color_fx_fy_cx_cy": list(map(float, f0.intrinsics)),
                                      "depth_fx_fy_cx_cy": list(map(float, f0.depth_intrinsics)),
                                      "age_max_ms": round(float(np.nanmax([r[6] for r in rows])) * 1000, 1)}
                frames = {}
                (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
                print(f"  saved {d.name}: {meta['frames']} frames, {meta['duration_s']} s, dt median {meta['dt_median_ms']} ms, "
                      f"max {meta['dt_max_ms']} ms, stalls {meta['stalls_over_100ms']}, late-skipped {meta['commands_skipped_late']}"
                      + (f", camera {meta['camera']['frames']} frames (skipped {meta['camera']['skipped']})" if seqs else ""))
                rows = None
    except KeyboardInterrupt:
        log.close()
        print("stopped" + (" (episode in progress discarded)" if rows is not None else ""))


if __name__ == "__main__":
    main(tyro.cli(Args))
