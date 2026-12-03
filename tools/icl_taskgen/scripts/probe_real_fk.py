"""Check the OB15 model against real recordings: where does FK put the right hand?

    uv run python scripts/probe_real_fk.py [dataset_root]

Runs every frame's right-arm state through FK (config mapping; lift from gantry.height_mm, the
gantry being a pure vertical slide) and reports, per episode, the hand's lowest point. In a
tabletop task that is where it meets the table: if the model and joint directions are right,
those points lie on one plane (the table) with the fingers pointing down-ish.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from icl_taskgen.robot import load

_args = [a for a in sys.argv[1:] if not a.startswith("--")]
root = Path(_args[0] if _args else Path.home() / ".cache/huggingface/lerobot/Odog16/keys_into_bowl_ob15_depth_rgb")
frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
state = np.stack(frames["observation.state"].to_numpy())
names = __import__("json").loads((root / "meta/info.json").read_text())["features"]["observation.state"]["names"]
col = {n: k for k, n in enumerate(names)}
SIDE = "left" if "--left" in sys.argv else "right"
arm_cols = [col[f"{SIDE}_arm_{j}.pos"] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]
lift = state[:, col["gantry.height_mm"]]
grip = state[:, col["right_arm_gripper.pos"]]
print(f"{root.name}: {len(state)} frames, {frames['episode_index'].nunique()} episodes")
print(f"  hold pose in the data: lift {np.percentile(lift, [5, 50, 95]).round(1)} mm (5/50/95%), "
      f"head pan {np.median(state[:, col['head_pan.pos']]):.1f}, tilt {np.median(state[:, col['head_tilt.pos']]):.1f}")

from icl_taskgen.robot import load_config
_cfg = load_config("configs/ob15_right_arm.yaml")
_cfg["robot"]["arm"] = SIDE
arm = load(_cfg, lift_mm=0)
BASE_DIRS = np.asarray(_cfg["mapping"][SIDE]["directions"], dtype=np.float64)
if "--signs" in sys.argv:
    # Which unverified directions fit the data? Joints 3 and 4 set the hand's height and pitch.
    lo, hi = np.asarray(arm.robot.lower), np.asarray(arm.robot.upper)
    ep = frames["episode_index"].to_numpy()
    for d3 in (1, -1):
        for d4 in (1, -1):
            dirs = BASE_DIRS * np.array([1, 1, d3, d4, 1])  # flips relative to the config
            qv = np.clip(np.radians(state[:, arm_cols]) * dirs, lo, hi).astype(np.float32)
            ps = [arm.robot.ee_pose(qq, 0) for qq in qv]
            z = np.array([np.asarray(pp.position)[2] for pp in ps]) - lift / 1000.0
            fz = np.array([np.asarray(pp.mul_pose(type(pp)((0, 0, 1), (0, 0, 0, 1))).position)[2] - np.asarray(pp.position)[2] for pp in ps])
            lows, tilts = [], []
            for e in np.unique(ep):
                idx = np.flatnonzero(ep == e)
                k = idx[np.argmin(z[idx])]
                lows.append(z[k])
                tilts.append(np.degrees(np.arccos(np.clip(-fz[k], -1, 1))))
            lows = np.array(lows)
            print(f"  {SIDE} dirs {dirs.astype(int).tolist()}: lowest z median {np.median(lows):.3f} IQR "
                  f"{np.subtract(*np.percentile(lows, [75, 25])):.3f} m; finger tilt median {np.median(tilts):.0f} deg")
    sys.exit()
q = arm.lerobot_to_urdf(state[:, arm_cols]).astype(np.float32)
lo, hi = np.asarray(arm.robot.lower), np.asarray(arm.robot.upper)
q = np.clip(q, lo, hi)  # the URDF limits are tighter than the real ranges (see report)
poses = [arm.robot.ee_pose(qq, 0) for qq in q]
p = np.array([np.asarray(pp.position) for pp in poses])
p[:, 2] -= lift / 1000.0  # gantry_axis is along -z: mm down from the top
fingers = np.array([np.asarray(pp.mul_pose(type(pp)((0, 0, 1), (0, 0, 0, 1))).position) for pp in poses]) - np.array(
    [np.asarray(pp.position) for pp in poses])
tilt = np.degrees(np.arccos(np.clip(-fingers[:, 2], -1, 1)))  # 0 = fingers straight down

ep = frames["episode_index"].to_numpy()
low = []
for e in np.unique(ep):
    idx = np.flatnonzero(ep == e)
    k = idx[np.argmin(p[idx, 2])]
    low.append((e, *p[k], tilt[k], grip[k], grip[idx].min(), grip[idx].max()))
low = np.array(low)
print(f"  lowest hand point per episode (base_link, m): z median {np.median(low[:, 3]):.3f}, "
      f"spread (IQR) {np.subtract(*np.percentile(low[:, 3], [75, 25])):.3f}; x {np.median(low[:, 1]):.2f}, y {np.median(low[:, 2]):.2f}")
print(f"  finger tilt from vertical there: median {np.median(low[:, 4]):.0f} deg (IQR {np.percentile(low[:, 4], 25):.0f}-{np.percentile(low[:, 4], 75):.0f})")
print(f"  gripper.pos there: median {np.median(low[:, 5]):.0f} (episode range {np.median(low[:, 6]):.0f}..{np.median(low[:, 7]):.0f})")
print(f"  frames outside the URDF limits (clipped): {np.mean(np.any((arm.lerobot_to_urdf(state[:, arm_cols]) < lo) | (arm.lerobot_to_urdf(state[:, arm_cols]) > hi), axis=1)):.1%}")
print("  first episodes (ep, x, y, z, tilt deg, gripper):")
for row in low[:8]:
    print("   ", np.round(row[:6], 3).tolist())
