"""Bring the D1 back to the stowed pose along a smooth joint-space path (no leader, no camera needed). 2026-12-15

    # dry run (reads the D1, sends nothing)
    uv run python scripts/return_to_stow.py --nic enp2s0
    # live
    uv run python scripts/return_to_stow.py --nic enp2s0 --live

Same path shape as the automatic return in record_demo.py (smoothstep, peak --speed-deg). Enter or Ctrl-C stops it:
the D1 then holds its last target. J6 (the gripper holding the camera) is held where it is, minus 3 deg like run_policy.py.
"""
import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import tyro

from d1t_teleop.config import D1TConfig
from d1t_teleop.d1t_robot import D1TRobot
from record_demo import key_pressed, make_traj


@dataclass
class Args:
    nic: str = "eth0"
    live: bool = False
    speed_deg: float = 40.0
    """Peak joint speed [deg/s]."""
    stow_pose: Tuple[float, ...] = (0.0, -89.0, 90.0, -3.0, 3.0, 10.0)
    """J0..J5 [deg] of the stowed pose (what the D1 shows at power-on / the start of every run so far)."""
    max_send_lag_ms: float = 8.0


def main(args: Args) -> None:
    last_fb = [0.0]
    cfg = D1TConfig(nic=args.nic, max_joint_speed_deg=100.0)
    robot = D1TRobot(cfg, dry_run=not args.live, on_state=lambda t, deg: last_fb.__setitem__(0, t))
    if not args.live:
        robot.send_deg = lambda deg: None
    t0 = time.time()
    while not robot.has_state():
        if time.time() - t0 > 3.0:
            raise RuntimeError("No D1 state received. Run scripts/probe_d1.py first.")
        time.sleep(0.05)
    state = robot.get_state_deg()
    print("D1 now  [deg]:", np.round(state[:6], 1), " gripper", round(float(state[6]), 1))
    hold_deg = float(np.clip(state[6] - 3.0, cfg.gripper_lower_deg, cfg.gripper_upper_deg))
    grip = robot._gripper_deg_to_normalized(hold_deg)
    a = np.append(np.deg2rad(state[:6]), grip)
    b = np.append(np.deg2rad(np.array(args.stow_pose)), grip)
    traj = make_traj(a, b, args.speed_deg, cfg.feedback_hz, grip)
    print(f"going to {np.round(args.stow_pose, 1)} in {len(traj) / cfg.feedback_hz:.1f} s" + ("" if args.live else "  [dry run: nothing is sent]"))
    print("Enter or Ctrl-C = stop")
    robot.reset_command_history()
    robot._last_cmd = a
    try:
        for q in traj:
            while True:  # wait for a fresh feedback; send only right after it (see record_demo.py)
                if key_pressed() is not None:
                    print("stopped")
                    return
                if robot.wait_for_state() and time.perf_counter() - last_fb[0] <= args.max_send_lag_ms / 1000.0:
                    break
            robot.command_joint_state(q)
    except KeyboardInterrupt:
        print("stopped")
        return
    time.sleep(1.0)
    print("D1 now  [deg]:", np.round(robot.get_state_deg()[:6], 1))


if __name__ == "__main__":
    main(tyro.cli(Args))
