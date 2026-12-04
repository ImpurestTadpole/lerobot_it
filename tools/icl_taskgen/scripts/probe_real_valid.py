"""Does the model accept the configurations the real arm actually reached near the table?

    uv run python scripts/probe_real_valid.py [dataset_root]

For frames within 2 cm of each episode's lowest hand point: the share outside the joint limits,
the share the model calls self-colliding (and which link pairs), and the share whose fingers are
within the configured tilt. Anything the model rejects here is the model being stricter than the
robot.
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import batchplan as bp
from icl_taskgen.robot import load

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / ".cache/huggingface/lerobot/Odog16/keys_into_bowl_ob15_depth_rgb")
frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
state = np.stack(frames["observation.state"].to_numpy())
names = json.loads((root / "meta/info.json").read_text())["features"]["observation.state"]["names"]
col = {n: k for k, n in enumerate(names)}
arm_cols = [col[f"right_arm_{j}.pos"] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]

arm = load("configs/ob15_right_arm.yaml")
r = arm.robot
q = arm.lerobot_to_urdf(state[:, arm_cols]).astype(np.float32)
z = np.array([r.ee_pose(qq, 0).position[2] for qq in q])
ep = frames["episode_index"].to_numpy()
near = np.zeros(len(q), dtype=bool)
for e in np.unique(ep):
    idx = np.flatnonzero(ep == e)
    near[idx] = z[idx] < z[idx].min() + 0.02
qn = q[near]
lo, hi = np.asarray(r.lower), np.asarray(r.upper)
outside = np.any((qn < lo - 1e-4) | (qn > hi + 1e-4), axis=1)
device = arm.device()
worlds = device.upload([bp.World()])
inside = np.clip(qn, lo, hi)
hits = device.contacts(worlds, [0] * len(inside), inside, 0.0)
colliding = np.array([len(h) > 0 for h in hits])
pairs = collections.Counter()
for h in hits:
    for c in h[:1]:
        pairs[str(c)[:90]] += 1
tilt_max = arm.cfg["motion"]["tilt_deg"]
fz = np.array([np.asarray(p.mul_pose(type(p)((0, 0, 1), (0, 0, 0, 1))).position)[2] - np.asarray(p.position)[2]
               for p in (r.ee_pose(qq, 0) for qq in inside)])
tilt = np.degrees(np.arccos(np.clip(-fz, -1, 1)))
print(f"{root.name}: {len(qn)} near-table frames")
print(f"  outside the joint limits: {outside.mean():.1%}")
print(f"  self-colliding in the model: {colliding.mean():.1%}")
for pair, n in pairs.most_common(5):
    print(f"    {n:5d}  {pair}")
print(f"  fingers within {tilt_max} deg of vertical: {(tilt <= tilt_max).mean():.1%}")
print(f"  accepted (inside, free, within tilt): {(~outside & ~colliding & (tilt <= tilt_max)).mean():.1%}")
