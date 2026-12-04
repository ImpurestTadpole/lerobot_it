"""Real joint ranges of an OB15 arm over the local recordings (LeRobot degrees, from stats.json).

    uv run python scripts/real_ranges.py [right|left] [--margin DEG]

Reads every dataset under ~/.cache/huggingface/lerobot whose robot_type is ob15 or ob15_arms and
whose features hold the arm's keys, and prints each joint's min/max over the state and action of
all of them, plus the margin: the values for the config's mapping.<arm>.limits_deg.
"""

import json
import sys
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
side = next((a for a in sys.argv[1:] if a in ("right", "left")), "right")
margin = float(sys.argv[sys.argv.index("--margin") + 1]) if "--margin" in sys.argv else 5.0

lo, hi, used, skipped = np.full(5, np.inf), np.full(5, -np.inf), [], []
for info_path in sorted((Path.home() / ".cache/huggingface/lerobot").rglob("meta/info.json")):
    info = json.loads(info_path.read_text())
    stats_path = info_path.with_name("stats.json")
    names = info["features"].get("observation.state", {}).get("names") or []
    keys = [f"{side}_arm_{j}.pos" for j in JOINTS]
    if not all(k in names for k in keys) or not stats_path.exists():
        continue
    name = info_path.parent.parent.name
    if info.get("robot_type") not in ("ob15", "ob15_arms"):
        skipped.append(f"{name} ({info.get('robot_type')})")
        continue
    stats = json.loads(stats_path.read_text())
    for feature in ("observation.state", "action"):
        if feature not in stats:
            continue
        fnames = info["features"][feature]["names"]
        idx = [fnames.index(k) for k in keys]
        lo = np.minimum(lo, np.asarray(stats[feature]["min"])[idx])
        hi = np.maximum(hi, np.asarray(stats[feature]["max"])[idx])
    used.append(f"{name} ({info['total_episodes']} eps)")

print(f"{side} arm: {len(used)} OB15 datasets: {', '.join(used)}")
if skipped:
    print(f"  skipped (another robot type, so maybe another calibration): {', '.join(skipped)}")
for j, a, b in zip(JOINTS, lo, hi):
    print(f"  {j:14s} {a:8.1f} .. {b:8.1f} deg")
print(f"limits_deg with {margin:g} deg margin:")
print("  " + str([[round(float(a) - margin, 1), round(float(b) + margin, 1)] for a, b in zip(lo, hi)]))
