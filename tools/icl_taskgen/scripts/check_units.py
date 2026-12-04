"""Were the OB15 recordings made in degrees or in normalized units (-100..100)?

    uv run python scripts/check_units.py

LeRobot's OB15 records body joints in degrees only with use_degrees=True; otherwise in -100..100
across each joint's calibrated range (config_ob15.py: use_degrees defaults to False). A normalized
value never exceeds 100 in magnitude, so a state beyond that means degrees. Also prints the info.json
keys of each dataset's state and action, for the Step 7 schema.
"""

import json
from pathlib import Path

for info_path in sorted((Path.home() / ".cache/huggingface/lerobot").rglob("meta/info.json")):
    info = json.loads(info_path.read_text())
    if info.get("robot_type") not in ("ob15", "ob15_arms"):
        continue
    st = info_path.with_name("stats.json")
    if not st.exists():
        continue
    names = info["features"]["observation.state"]["names"]
    s = json.loads(st.read_text())["observation.state"]
    joints = [k for k in names if k.endswith(".pos") and "gripper" not in k]
    mag = {k: max(abs(s["min"][names.index(k)]), abs(s["max"][names.index(k)])) for k in joints}
    over = {k: round(v, 1) for k, v in mag.items() if v > 100.5}
    print(f"{info_path.parent.parent.name[:36]:36s} {info['robot_type']:9s} |state| > 100: {over or 'none'}; "
          f"max |state| {round(max(mag.values()), 1)}")
