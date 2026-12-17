"""Closed-loop fine alignment of the wrist camera on the weld bead, using only what the camera sees (no kinematic model). 2026-12-17

Four things are brought to their targets together: bead left/right in the image (x), distance to the crease (dist), angle
between the optical axis and the base plate (base_deg, 45 wanted) and tilt of the bead line in the image (tilt_deg, 0 = parallel to
the guide line). Joints J0, J1, J2, J4, J5 are moved; J3 and the gripper stay.

How: (1) CALIBRATE - jog each joint by +-probe_deg and measure how the four numbers respond (a 4x5 matrix, saved to --jac-file;
the response depends on the pose, so redo it when the pose is far from the one it was measured at). (2) SERVO - repeat: measure,
damped least-squares step (<= max_step_deg per joint), move, measure, Broyden-update the matrix. Stops when all four are inside
their tolerances. The sign of every joint's effect is measured, not assumed.

    # dry run: reads the D1 and the camera, sends nothing (the calibration then sees no response)
    uv run python scripts/fine_servo.py --nic enp2s0 --camera-host 192.168.123.18
    # live: calibrate, then servo (start from the pose where run_policy.py stopped, bead in view)
    uv run python scripts/fine_servo.py --nic enp2s0 --camera-host 192.168.123.18 --calibrate --live
    # live: servo with a saved matrix
    uv run python scripts/fine_servo.py --nic enp2s0 --camera-host 192.168.123.18 --jac-file jac.json --live

Enter or Ctrl-C stops (the D1 holds its last target). Aborts when the crease is closer than --min-dist-m or the camera stalls.
"""
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tyro

from d1t_teleop.camera_client import CameraClient
from d1t_teleop.config import D1TConfig
from d1t_teleop.d1t_robot import D1TRobot
from d1t_teleop.servo import NAMES, Aligner, Opts
from record_demo import key_pressed, make_traj

warnings.filterwarnings("ignore", message="All-NaN slice")


@dataclass
class Args:
    nic: str = "eth0"
    camera_host: str = "192.168.123.18"
    live: bool = False
    calibrate: bool = False
    out: str = "~/d1_policy_runs/fine_servo_log"
    o: Opts = field(default_factory=Opts)
    """All alignment settings (targets, tolerances, speed ...), e.g. --o.target-base-deg 45 --o.gain 0.8."""


def main(args: Args) -> None:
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
    state = robot.get_state_deg()
    hold_deg = float(np.clip(state[6] - 3.0, cfg.gripper_lower_deg, cfg.gripper_upper_deg))
    grip = robot._gripper_deg_to_normalized(hold_deg)
    q0 = state[:6].copy()
    robot.reset_command_history()
    robot._last_cmd = np.append(np.deg2rad(q0), grip)
    al = Aligner(robot, cam, cfg, last_fb, grip, args.o, make_traj, lambda: key_pressed() is not None)
    print("start pose [deg]:", np.round(q0, 1), "\ntargets:", dict(zip(NAMES, np.round(al.target, 3))),
          "\ntolerances:", dict(zip(NAMES, al.tol)), "\nEnter or Ctrl-C = stop")
    f0 = al.look(8, 0.3)
    if f0 is None:
        print("the bead is not measurable from here (colour edge / depth). Put the camera where the bead is in view.")
        return
    print("measured:", dict(zip(NAMES, np.round(f0, 3))))
    if f0[1] < args.o.min_dist_m:
        print(f"too close ({f0[1]:.3f} m): not moving")
        return
    if not args.live:
        print("dry run: the measurement works; nothing is calibrated or moved. Add --live to calibrate and align.")
        return
    Path(args.out).expanduser().mkdir(parents=True, exist_ok=True)
    jf = Path(args.o.jac_file).expanduser()
    if args.calibrate or not jf.exists():
        J = al.calibrate(q0)
        if J is None:
            return
    else:
        J = np.array(json.loads(jf.read_text())["J"])
        print("loaded", jf)
    res = al.run(J)
    Path(args.out).expanduser().joinpath(f"servo_{time.strftime('%m%d_%H%M%S')}.json").write_text(json.dumps(res, indent=1))
    print("final pose [deg]:", np.round(res.get("q", q0), 1), "\nfinal:", dict(zip(NAMES, np.round(res.get("f", f0), 3))),
          f"\n{'OK' if res['ok'] else 'NOT within tolerance (' + res['reason'] + ')'}  elapsed {res.get('elapsed_s')} s, {res['n_iter']} iterations")


if __name__ == "__main__":
    import traceback
    try:
        main(tyro.cli(Args))
    except KeyboardInterrupt:
        print("\nstopped (Ctrl-C): the D1 holds its last target")
    except Exception:  # noqa: BLE001  (print why it ended: 12/17 a run ended without any record)
        print("\nENDED WITH AN ERROR (the D1 holds its last target):")
        traceback.print_exc()
        raise SystemExit(1)
