"""Reach map strictness: relaxed 5-DOF IK (0.3 rad) vs strict fingers-down IK, per yaw."""

import numpy as np

import batchplan as bp
from icl_taskgen.robot import load
from icl_taskgen.scenes import Table, down_quat

arm = load("configs/ob15_right_arm.yaml", lift_mm=25)
device = arm.device()
table = Table(0.625)
worlds = device.upload([bp.World([table.obstacle()])])
xs, ys = np.arange(0.16, 0.30, 0.02), np.arange(-0.40, 0.08, 0.02)
yaws = np.linspace(-np.pi / 2, np.pi / 2, 8, endpoint=False)
for name, ik in [
    ("relaxed 0.3 rad", arm.ik),
    ("strict 0.05 rad", arm.ik.replace(rotation_weight=0.5, rotation_tolerance=0.05)),
    ("strict 0.01 rad", arm.ik.replace(rotation_weight=0.5, rotation_tolerance=0.01)),
]:
    for h in (0.015, 0.06, 0.10):
        probs = [bp.IkProblem(0, bp.Pose((float(x), float(y), table.top_z + h), down_quat(float(a))))
                 for x in xs for y in ys for a in yaws]
        ok = np.asarray(bp.solve_ik(device, worlds, probs, ik).success).any(axis=1).reshape(len(xs), len(ys), len(yaws))
        cells = ok.any(axis=2).sum()
        per = ok.sum(axis=2)[ok.any(axis=2)]
        print(f"{name:16s} h={h:.3f}: {cells:3d} cells reachable; yaws per reachable cell "
              f"{per.min() if len(per) else 0}-{per.max() if len(per) else 0} of {len(yaws)}")
