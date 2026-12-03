"""Does tilting the fingers away from vertical enlarge the OB15 arm's reach over the table?

For each cell, the hand's fingers point down and outward, away from the arm's base (azimuth from
the shoulder), pitched `p` from vertical; checked at the grasp height and 6 and 10 cm above it.
"""

import numpy as np

import batchplan as bp
from icl_taskgen.robot import load
from icl_taskgen.scenes import Table
from icl_taskgen.templates import TOPDOWN_IK  # noqa: F401  (OB15_MOTION.goal_ik)


def hand_quat(yaw: float, pitch: float):
    """Fingers (hand z) pointing down, tilted `pitch` toward world heading `yaw`; hand y level."""
    z = np.array([np.sin(pitch) * np.cos(yaw), np.sin(pitch) * np.sin(yaw), -np.cos(pitch)])
    y = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    x = np.cross(y, z)
    m = np.stack([x, y, z], axis=1)
    t = np.trace(m)
    if t > 0:
        s = 2 * np.sqrt(1 + t)
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4)
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        v = [0.0, 0.0, 0.0]
        v[i] = s / 4
        v[j] = (m[j, i] + m[i, j]) / s
        v[k] = (m[k, i] + m[i, k]) / s
        q = (*v, (m[k, j] - m[j, k]) / s)
    q = np.asarray(q, dtype=np.float64)
    return tuple(float(c) for c in q / np.linalg.norm(q))


arm = load("configs/ob15_right_arm.yaml", lift_mm=25)
device = arm.device()
base = np.asarray(arm.base_pose().position)
for top in (0.64, 0.55, 0.45):
    table = Table(top)
    worlds = device.upload([bp.World([table.obstacle()])])
    xs, ys = np.arange(0.16, 0.60, 0.02), np.arange(-0.45, 0.15, 0.02)
    print(f"table top z={top:.2f} (arm base z={base[2]:.2f})")
    for deg in (0, 30, 45, 60):
        ok = np.ones((len(xs), len(ys)), dtype=bool)
        for h in (0.02, 0.06, 0.10):
            probs = []
            for x in xs:
                for y in ys:
                    yaw = float(np.arctan2(y - base[1], x - base[0]))
                    probs.append(bp.IkProblem(0, bp.Pose((float(x), float(y), top + h), hand_quat(yaw, np.radians(deg)))))
            r = bp.solve_ik(device, worlds, probs, TOPDOWN_IK)
            ok &= np.asarray(r.success).any(axis=1).reshape(len(xs), len(ys))
        print(f"  pitch {deg:2d} deg: {ok.sum() * 0.02**2:.3f} m² reachable at 2, 6 and 10 cm above the table")
