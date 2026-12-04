"""Which signs of the unverified joints 1 and 5 leave the real poses collision-free?

    uv run python scripts/probe_j1j5.py [dataset_root ...]

The real robot never collides with itself, so of the four sign choices for joints 1 and 5 (joints
2-4 confirmed), the right one should leave the fewest of its recorded poses in self-collision.
Counts sphere self-contacts on every recorded frame (not only near the table), per choice.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import batchplan as bp
from icl_taskgen.robot import load

roots = [Path(a) for a in sys.argv[1:]] or [Path.home() / ".cache/huggingface/lerobot/Odog16" / n
                                           for n in ("keys_into_bowl_ob15_depth_rgb", "block_passing_gv", "cleaning_up_brackets")]
arm = load("configs/ob15_right_arm.yaml")
r = arm.robot
device = arm.device()
worlds = device.upload([bp.World()])
lo, hi = np.asarray(r.lower), np.asarray(r.upper)
base = np.asarray(arm.cfg["mapping"]["right"]["directions"], dtype=np.float64)
for root in roots:
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    state = np.stack(frames["observation.state"].to_numpy())[::3]  # every 3rd frame
    names = json.loads((root / "meta/info.json").read_text())["features"]["observation.state"]["names"]
    cols = [names.index(f"right_arm_{j}.pos") for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]
    deg = state[:, cols]
    print(f"{root.name}: {len(deg)} frames")
    for d1 in (1, -1):
        for d5 in (1, -1):
            dirs = base * np.array([d1, 1, 1, 1, d5])
            q = np.clip(np.radians(deg * arm.deg_per_unit) * dirs, lo, hi).astype(np.float32)
            hits = device.contacts(worlds, [0] * len(q), q, 0.0)
            bad = np.mean([len(h) > 0 for h in hits])
            print(f"   j1 {d1:+d}, j5 {d5:+d}: {bad:.1%} of real frames self-colliding")
