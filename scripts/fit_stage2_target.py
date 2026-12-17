"""Fit: what the camera sees at the viewing pose (end of stage 1) -> the pose where the servo aligned the bead. 2026-12-17

Every run_policy.py --fine-servo run that ended within tolerance gives one pair:
  input  : view_pose_corner_m (distance to the crease at the viewing pose), view_pose_bead_x (bead left/right there)
  output : the final pose J0,J1,J2,J4,J5 (servo.q) where x, distance, base angle and tilt are all on target.
A linear (ridge) fit with leave-one-out error says whether stage 2 can be replaced by "measure, compute the target pose, go there".

    python3 scripts/fit_stage2_target.py [runs_glob]      (default: ~/d1_policy_runs/*servo*/run_*)
"""
import glob
import json
import os
import sys

import numpy as np

pats = [os.path.expanduser(a) for a in (sys.argv[1:] or ["~/d1_policy_runs/*servo*/run_*"])]
X, Y, names = [], [], []
for r in sorted(r for pat in pats for r in glob.glob(pat)):
    try:
        j = json.load(open(r + "/result.json"))
    except Exception:  # noqa: BLE001
        continue
    s = j.get("servo")
    corner, bx = j.get("view_pose_corner_m", j.get("view_corner_m")), j.get("view_pose_bead_x", j.get("view_bead_x"))   # run_policy / run_two_stage results
    if not s or not s.get("q") or not s.get("f") or corner is None or bx is None:
        continue
    f_ = s["f"]   # aligned: x, distance, base angle within tolerance, tilt within 1.5 x its tolerance
    if not (abs(f_[0] - 0.5) <= 0.015 and abs(f_[1] - 0.15) <= 0.004 and abs(f_[2] - 45) <= 1.5 and abs(f_[3]) <= 1.8):
        continue
    X.append([corner, bx])
    Y.append([s["q"][i] for i in (0, 1, 2, 4, 5)])
    names.append(r.split("/")[-2] + "/" + r.split("/")[-1])
X, Y = np.array(X), np.array(Y)
print(f"{len(X)} runs usable (servo ok + view-pose measurement)")
if len(X) < 4:
    print("too few for a fit (need >= 4, better 6+ spread over positions)")
    for n, x, y in zip(names, X, Y):
        print(f"  {n}: corner {x[0]:.3f} m, bead x {x[1]:.3f} -> J0,1,2,4,5 = {np.round(y, 1)}")
    raise SystemExit
mu, sd = X.mean(0), X.std(0) + 1e-9
Z = np.c_[(X - mu) / sd, np.ones(len(X))]
lam = 0.1


def fit(Z, Y):
    A = Z.T @ Z + lam * np.diag([1, 1, 0])
    return np.linalg.solve(A, Z.T @ Y)


W = fit(Z, Y)
loo = np.zeros_like(Y)
for i in range(len(X)):
    m = np.arange(len(X)) != i
    loo[i] = Z[i] @ fit(Z[m], Y[m])
print("joint     spread(std)  fit residual  leave-one-out error")
for k, jn in enumerate(("J0", "J1", "J2", "J4", "J5")):
    print(f"  {jn}     {Y[:, k].std():6.1f} deg   {np.std(Y[:, k] - Z @ W[:, k]):6.1f} deg   {np.sqrt(np.mean((Y[:, k] - loo[:, k]) ** 2)):6.1f} deg")
print("\nIf the leave-one-out error is a few degrees, the servo can start from the predicted pose (fewer iterations) or replace the policy.")
json.dump({"mu": mu.tolist(), "sd": sd.tolist(), "W": W.tolist(), "inputs": ["view_pose_corner_m", "view_pose_bead_x"],
           "outputs": ["J0", "J1", "J2", "J4", "J5"], "n": len(X)}, open(os.path.expanduser("~/d1_policy_runs/stage2_target_fit.json"), "w"), indent=1)

# --- corner-distance-only straight line: what scripts/run_two_stage.py uses (12/17: 16 runs, leave-one-out error about 1 deg per joint) ---
c = X[:, 0]
A = np.c_[c, np.ones(len(c))]
Wc = np.linalg.lstsq(A, Y, rcond=None)[0]
loo1 = np.zeros_like(Y)
for i in range(len(c)):
    m = np.arange(len(c)) != i
    loo1[i] = np.r_[c[i], 1.0] @ np.linalg.lstsq(A[m], Y[m], rcond=None)[0]
print("\ncorner distance only (straight line)  leave-one-out error:",
      {jn: round(float(np.sqrt(np.mean((Y[:, k] - loo1[:, k]) ** 2))), 1) for k, jn in enumerate(("J0", "J1", "J2", "J4", "J5"))})
json.dump({"outputs": ["J0", "J1", "J2", "J4", "J5"], "slope": Wc[0].tolist(), "intercept": Wc[1].tolist(),
           "corner_range_m": [float(c.min()), float(c.max())], "n": len(c)},
          open(os.path.expanduser("~/d1_policy_runs/stage2_predict.json"), "w"), indent=1)
print("saved ~/d1_policy_runs/stage2_predict.json")
