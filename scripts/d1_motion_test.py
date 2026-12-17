"""Move the D1 stow -> viewing pose -> stow with nothing else running (no policy, no GPU) and report how steadily the D1 feedback
arrives while it is being commanded. 2026-12-17

Why: run_policy.py runs on 12/17 afternoon lost the D1 feedback (3 Hz instead of 30 Hz) about 2 s after the start, so the arm
stuttered. This isolates the D1 + network from the policy/camera code:
    stalls here too            -> the D1 / its link (not our software)
    no stalls without camera   -> then add --camera-host to see whether the camera stream triggers it
    no stalls with the camera  -> something in run_policy.py (policy client thread, video, ...)

    uv run python scripts/d1_motion_test.py --nic enp2s0 --live
    uv run python scripts/d1_motion_test.py --nic enp2s0 --camera-host 192.168.123.18 --live

Start from the STOWED pose. Enter or Ctrl-C stops (the D1 holds its last target).
"""
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import tyro

from d1t_teleop.config import D1TConfig
from d1t_teleop.d1t_robot import D1TRobot
from record_demo import key_pressed, make_traj


@dataclass
class Args:
    nic: str = "eth0"
    live: bool = False
    camera_host: Optional[str] = None
    policy_host: Optional[str] = None
    """With --camera-host: also ask the policy server for a chunk every --policy-every-s seconds (the chunk is thrown away)."""
    policy_every_s: float = 2.0
    speed_deg: float = 40.0
    hold_s: float = 4.0
    view_pose: Tuple[float, ...] = (91.0, 7.0, 65.0, 3.0, -16.0, 8.0)
    stow_pose: Tuple[float, ...] = (0.0, -89.0, 90.0, -3.0, 3.0, 10.0)
    max_send_lag_ms: float = 8.0


def main(args: Args) -> None:
    last_fb = [0.0]
    gaps = []

    def on_state(t, deg):
        if last_fb[0]:
            gaps.append((t, (t - last_fb[0]) * 1000.0))
        last_fb[0] = t

    cfg = D1TConfig(nic=args.nic, max_joint_speed_deg=100.0)
    robot = D1TRobot(cfg, dry_run=not args.live, on_state=on_state)
    if not args.live:
        robot.send_deg = lambda deg: None
    cam = None
    if args.camera_host:
        from d1t_teleop.camera_client import CameraClient
        cam = CameraClient(args.camera_host)
        print("camera stream running in this process")
    pol = None
    if args.policy_host:
        assert cam is not None, "--policy-host needs --camera-host"
        from run_policy import PolicyClient
        pol = PolicyClient(args.policy_host, 5406)
        print("policy client running: a request every", args.policy_every_s, "s")
    t_req = time.time()
    n_resp = [0]
    t0 = time.time()
    while not robot.has_state():
        if time.time() - t0 > 3.0:
            raise RuntimeError("No D1 state received.")
        time.sleep(0.05)
    state = robot.get_state_deg()
    hold_deg = float(np.clip(state[6] - 3.0, cfg.gripper_lower_deg, cfg.gripper_upper_deg))
    grip = robot._gripper_deg_to_normalized(hold_deg)
    a = np.append(np.deg2rad(state[:6]), grip)
    view = np.append(np.deg2rad(np.array(args.view_pose)), grip)
    stow = np.append(np.deg2rad(np.array(args.stow_pose)), grip)
    robot.reset_command_history()
    robot._last_cmd = a
    phases = [("to the viewing pose", make_traj(a, view, args.speed_deg, cfg.feedback_hz, grip)),
              ("hold", np.repeat(view[None, :], int(args.hold_s * cfg.feedback_hz), axis=0)),
              ("back to stow", make_traj(view, stow, args.speed_deg, cfg.feedback_hz, grip))]
    print("start pose:", np.round(state[:6], 1), "" if args.live else "  [dry run: nothing is sent]", "\nEnter or Ctrl-C = stop")
    rows = []   # (phase, t, loop dt ms, state speed deg/s)
    prev_state, prev_t = state[:6].copy(), time.perf_counter()
    try:
        for name, traj in phases:
            for q in traj:
                while True:
                    if key_pressed() is not None:
                        print("stopped")
                        return
                    if robot.wait_for_state() and time.perf_counter() - last_fb[0] <= args.max_send_lag_ms / 1000.0:
                        break
                robot.command_joint_state(q)
                if pol is not None:
                    if pol.take() is not None:
                        n_resp[0] += 1
                    if time.time() - t_req >= args.policy_every_s and not pol.busy:
                        pol.request(0, robot.get_state_deg()[:6], cam.latest())
                        t_req = time.time()
                now = time.perf_counter()
                st = robot.get_state_deg()[:6]
                rows.append((name, now, (now - prev_t) * 1000.0, np.abs(st - prev_state).max() / max(now - prev_t, 1e-3)))
                prev_state, prev_t = st.copy(), now
    except KeyboardInterrupt:
        print("stopped")
    print("\nphase                 steps  steps/s  loop>100ms  longest feedback gap  moved")
    for name, _ in phases:
        r = [x for x in rows if x[0] == name]
        if not r:
            continue
        dur = r[-1][1] - r[0][1] + 1e-3
        ts = {x[1] for x in r}
        fg = [g for t, g in gaps if r[0][1] <= t <= r[-1][1]]
        print(f"{name:20s} {len(r):6d} {len(r) / dur:8.1f} {sum(1 for x in r if x[2] > 100):10d} {max(fg) if fg else 0:14.0f} ms    {max(x[3] for x in r):5.0f} deg/s peak")
    if pol is not None:
        print(f"policy answers received: {n_resp[0]}  (error: {pol.error})")
    print("\nVerdict: steps/s near 30 and no loop>100ms = the D1 link is fine.")
    time.sleep(0.5)
    print("final pose:", np.round(robot.get_state_deg()[:6], 1))


if __name__ == "__main__":
    main(tyro.cli(Args))
