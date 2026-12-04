"""Are the real poses the spheres reject really colliding? Exact meshes, and qualify(pair_meshes).

    uv run python scripts/probe_mesh_clearance.py [dataset_root]

For the near-table frames the collision spheres call self-colliding (scripts/probe_real_valid.py),
MeshModel measures self clearance on the links' meshes: clear meshes mean sphere padding (fix: tighter
spheres), meshes that interpenetrate mean the URDF's geometry differs from the robot (check it before
ignoring the pair). Then qualify(pair_meshes=True): every pair the model ignores, and whether its
meshes can meet within the joint limits.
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
qn = np.clip(q[near], np.asarray(r.lower), np.asarray(r.upper))
device = arm.device()
worlds = device.upload([bp.World()])
hits = device.contacts(worlds, [0] * len(qn), qn, 0.0)
rejected = np.flatnonzero([len(h) > 0 for h in hits])
print(f"{root.name}: {len(qn)} near-table frames, spheres reject {len(rejected)} ({len(rejected) / len(qn):.1%})")

meshes = bp.MeshModel(r)
sub = qn[rejected]
clear = meshes.clearance(device.upload([bp.World()]), [0] * len(sub), sub)
print("Clearance fields:", [a for a in dir(clear[0]) if not a.startswith("_")])
by_pair = collections.defaultdict(list)
mesh_hits = 0
for h, c in zip([hits[i] for i in rejected], clear):
    pair = tuple(sorted(h[0].links)) if hasattr(h[0], "links") else str(h[0])[:60]
    s = float(c.self_collision)  # 0 where meshes touch or overlap
    by_pair[pair].append(s)
    mesh_hits += s <= 1e-4
print(f"exact meshes: {mesh_hits}/{len(rejected)} of the rejected frames touch or interpenetrate; the rest are sphere padding")
for pair, v in sorted(by_pair.items(), key=lambda kv: -len(kv[1])):
    v = np.asarray(v)
    print(f"  {pair}: {len(v)} frames; mesh self clearance median {1000 * np.median(v):+.1f} mm, "
          f"min {1000 * v.min():+.1f} mm, {np.mean(v <= 1e-4):.0%} touching or interpenetrating")
# Which link pair the meshes give for the deepest ones, if the Clearance says.
worst = int(np.argmin([float(c.self_collision) for c in clear]))
print("smallest mesh self clearance:", clear[worst], "at joints", np.round(sub[worst], 3).tolist())

qual = r.qualify(pair_meshes=True)
meet = [p for p in qual.ignored if p.meshes is not None and "Meet" in type(p.meshes).__name__]
print(f"\nqualify(pair_meshes): {len(qual.ignored)} ignored pairs; {len(meet)} of them can meet within the limits:")
for p in meet[:15]:
    print(f"  {p.links} ({p.reason}): {p.meshes}")
