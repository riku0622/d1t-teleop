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

pat = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/d1_policy_runs/*servo*/run_*")
X, Y, names = [], [], []
for r in sorted(glob.glob(pat)):
    try:
        j = json.load(open(r + "/result.json"))
    except Exception:  # noqa: BLE001
        continue
    s = j.get("servo")
    if not s or not s.get("ok") or j.get("view_pose_corner_m") is None or j.get("view_pose_bead_x") is None:
        continue
    X.append([j["view_pose_corner_m"], j["view_pose_bead_x"]])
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
