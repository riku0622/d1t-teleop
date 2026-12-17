"""Closed-loop alignment of the wrist camera on the weld bead (shared by scripts/fine_servo.py and run_policy.py --fine-servo). 2026-12-17

Four numbers from one frame (features.measure): bead x in the image, distance to the crease, angle to the base plate and tilt of
the bead line. J0, J1, J2, J4, J5 are moved with a damped least-squares step from a measured 4x5 response matrix J (jog each joint
+-probe deg: calibrate()), Broyden-updated after every move. See scripts/fine_servo.py for the story.
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .features import measure
from .video import write_video  # noqa: F401  (kept importable for callers)

NAMES = ("x", "dist", "base_deg", "tilt_deg")
JOINTS = (0, 1, 2, 4, 5)


@dataclass
class Opts:
    base_side: str = "right"
    target_x: float = 0.50
    target_dist_m: float = 0.15
    target_base_deg: float = 45.0
    target_tilt_deg: float = 0.0
    tol_x: float = 0.015
    tol_dist_m: float = 0.004
    tol_base_deg: float = 1.5
    tilt_slack: float = 1.5      # done also when x / distance / angle are within tolerance and |tilt error| <= tilt_slack * tol_tilt (the tilt is noise-limited)
    tol_tilt_deg: float = 1.2     # was 0.8: the tilt measurement scatters by about 1 deg, so 0.8 kept the loop oscillating (12/17)
    probe_deg: float = 2.0
    speed_deg: float = 40.0
    settle_s: float = 0.2
    n_frames: int = 5     # was 3: the tilt measurement scatters by about 1 deg, the median of 5 frames scatters less (12/17)
    max_iter: int = 16
    max_step_deg: float = 4.0
    max_total_deg: float = 45.0     # was 30: at the near position J4 has to move about -32 deg from where the policy stops (12/17)
    gain: float = 1.0
    damping: float = 0.15
    min_dist_m: float = 0.09
    max_send_lag_ms: float = 8.0
    max_time_s: float = 12.0
    """Give up after this long (the alignment must stay short to be worth it)."""
    jac_file: str = "~/d1_policy_runs/fine_servo_jac.json"


def solve_step(J: np.ndarray, e: np.ndarray, w: np.ndarray, damping: float) -> np.ndarray:
    A = J * w[:, None]
    return np.linalg.solve(A.T @ A + damping ** 2 * np.eye(A.shape[1]), A.T @ (e * w))


class Aligner:
    def __init__(self, robot, cam, cfg, last_fb, grip: float, o: Opts, make_traj, stopped: Callable[[], bool],
                 on_frame: Optional[Callable] = None, log=print):
        self.robot, self.cam, self.cfg, self.last_fb, self.grip, self.o = robot, cam, cfg, last_fb, grip, o
        self.make_traj, self.stopped, self.on_frame, self.log = make_traj, stopped, on_frame, log
        self.cur = np.array(robot._last_cmd, dtype=float)   # last command sent (rad, 7)
        self.target = np.array([o.target_x, o.target_dist_m, o.target_base_deg, o.target_tilt_deg])
        self.tol = np.array([o.tol_x, o.tol_dist_m, o.tol_base_deg, o.tol_tilt_deg])
        self._seq_cb = -1

    def _tick(self, t0: float) -> None:
        """Hand every new camera frame to on_frame (the run's video)."""
        if self.on_frame is None:
            return
        f = self.cam.latest()
        if f is not None and f.seq != self._seq_cb:
            self._seq_cb = f.seq
            self.on_frame(f)

    def go(self, q_deg: np.ndarray) -> bool:
        b = np.append(np.deg2rad(q_deg), self.grip)
        for q in self.make_traj(self.cur, b, self.o.speed_deg, self.cfg.feedback_hz, self.grip):
            while True:
                if self.stopped():
                    return False
                if self.robot.wait_for_state() and time.perf_counter() - self.last_fb[0] <= self.o.max_send_lag_ms / 1000.0:
                    break
            self.robot.command_joint_state(q)
            self._tick(0)
        self.cur = b
        return True

    def look(self, n: Optional[int] = None, settle: Optional[float] = None):
        n = self.o.n_frames if n is None else n
        t_end = time.time() + (self.o.settle_s if settle is None else settle)
        while time.time() < t_end:
            self._tick(0)
            time.sleep(0.01)
        got, seq, t_stop = [], -1, time.time() + 2.0
        while len(got) < n and time.time() < t_stop:
            f = self.cam.latest()
            if f is None or self.cam.age() > 0.5:
                if self.cam.age() > 1.5:
                    raise RuntimeError("camera stalled")
                time.sleep(0.02)
                continue
            if f.seq != seq:
                seq = f.seq
                self._tick(0)
                r = measure(f.jpeg, f.png, f.depth_unit, f.depth_intrinsics, self.o.base_side)
                if r is not None and None not in r.values():
                    got.append([r[k] for k in NAMES])
            time.sleep(0.005)
        return np.median(np.array(got), axis=0) if len(got) >= max(2, n // 2) else None

    def calibrate(self, q0: np.ndarray):
        o = self.o
        J = np.zeros((4, len(JOINTS)))
        self.log(f"calibrating: each joint +-{o.probe_deg} deg")
        for c, j in enumerate(JOINTS):
            fs = []
            for sgn in (+1, -1):
                q = q0.copy()
                q[j] += sgn * o.probe_deg
                if not self.go(q):
                    return None
                fv = self.look()
                if fv is None:
                    self.log(f"  J{j}: lost the bead at {sgn * o.probe_deg:+.0f} deg; column left at 0")
                    break
                if fv[1] < o.min_dist_m:
                    self.log(f"  J{j}: too close during the probe; stopping")
                    self.go(q0)
                    return None
                fs.append(fv)
            self.go(q0)
            if len(fs) == 2:
                J[:, c] = (fs[0] - fs[1]) / (2 * o.probe_deg)
            self.log(f"  J{j}: " + "  ".join(f"d{n}={J[i, c]:+.4f}" for i, n in enumerate(NAMES)) + "  per deg")
        Path(o.jac_file).expanduser().write_text(json.dumps({"joints": JOINTS, "names": NAMES, "J": J.tolist(), "pose": q0.tolist()}, indent=1))
        self.log("saved " + o.jac_file)
        return J

    def run(self, J: np.ndarray) -> dict:
        """Align from the current pose. Returns a dict: ok, n_iter, elapsed_s, f (final features), q (final pose), reason."""
        o, t_begin = self.o, time.time()
        q = self.robot.get_state_deg()[:6].copy()
        q0 = q.copy()
        w = 1.0 / self.tol
        f = self.look()
        res = {"ok": False, "n_iter": 0, "reason": "", "q0": q0.tolist()}
        if f is None:
            res["reason"] = "bead not measurable"
            return res
        for it in range(o.max_iter):
            e = self.target - f
            within = np.abs(e) <= self.tol
            relaxed = bool(np.all(within[:3]) and abs(e[3]) <= o.tilt_slack * self.tol[3])
            done = bool(np.all(within)) or relaxed
            self.log(f"[fine {it}] t={time.time() - t_begin:4.1f}s " + "  ".join(f"{n}={f[i]:.3f}({e[i]:+.3f})" for i, n in enumerate(NAMES))
                     + ("  -> within tolerance" if done and not relaxed else "  -> good enough (tilt slightly off)" if done else ""))
            res.update(n_iter=it, f=f.tolist(), q=q.tolist())
            if done:
                res["ok"] = True
                break
            if time.time() - t_begin > o.max_time_s:
                res["reason"] = f"time limit {o.max_time_s:.0f} s"
                break
            dq = np.clip(o.gain * solve_step(J, e, w, o.damping), -o.max_step_deg, o.max_step_deg)
            qn = q.copy()
            for c, j in enumerate(JOINTS):
                qn[j] = np.clip(q[j] + dq[c], q0[j] - o.max_total_deg, q0[j] + o.max_total_deg)
            step = qn - q
            if np.abs(step).max() < 0.15:
                res["reason"] = "steps below 0.15 deg"
                break
            if not self.go(qn):
                res["reason"] = "stopped"
                break
            fn = self.look()
            if fn is None:
                res["reason"] = "lost the bead after a move"
                self.go(q)
                break
            if fn[1] < o.min_dist_m:
                res["reason"] = f"too close ({fn[1]:.3f} m)"
                self.go(q)
                break
            ds, df = step[list(JOINTS)], fn - f
            if ds @ ds > 1e-6:
                J = J + 0.5 * np.outer(df - J @ ds, ds) / (ds @ ds)
            q, f = qn, fn
        else:
            res["reason"] = "max_iter"
        res.update(elapsed_s=round(time.time() - t_begin, 2), f=f.tolist(), q=q.tolist(), J=J.tolist())
        return res


def pick_matrix(jac_file: str, q_deg: np.ndarray):
    """The saved response matrix (fine_servo_jac*.json next to jac_file) measured closest to the pose q_deg. Returns (path, J, distance in deg) or None."""
    jf, best = Path(jac_file).expanduser(), None
    for cand in sorted(jf.parent.glob(jf.stem + "*.json")):
        try:
            cj = json.loads(cand.read_text())
            dd = float(np.abs(np.array(cj["pose"])[:6] - q_deg[:6]).max()) if "pose" in cj else 1e9
        except Exception:  # noqa: BLE001
            continue
        if best is None or dd < best[2]:
            best = (cand, np.array(cj["J"]), dd)
    return best
