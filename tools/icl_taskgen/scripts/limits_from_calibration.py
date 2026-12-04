"""Joint limits (LeRobot degrees) from a LeRobot calibration JSON, for the config's limits_deg.

    uv run python scripts/limits_from_calibration.py CALIBRATION.json [right|left]

LeRobot's use_degrees reads (raw - mid) * 360 / 4095 with mid the middle of the calibrated range
(motors_bus.py), so a joint spans +-(range_max - range_min) / 2 * 360 / 4095 degrees, symmetric
about its calibrated middle. Prints each arm joint's limits and the limits_deg line.
"""

import json
import sys

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
cal = {k: v for k, v in json.loads(open(sys.argv[1]).read()).items() if not k.startswith("_")}
side = sys.argv[2] if len(sys.argv) > 2 else "right"
rows = []
for j in JOINTS:
    key = next((k for k in cal if k in (f"{side}_arm_{j}", f"{side}_{j}")), None)
    if key is None:
        sys.exit(f"no {side}_arm_{j} in {sorted(cal)}")
    c = cal[key]
    half = (c["range_max"] - c["range_min"]) / 2 * 360.0 / 4095.0
    rows.append((j, c["range_min"], c["range_max"], c.get("drive_mode"), half))
    print(f"{j:14s} ticks {c['range_min']:5d}..{c['range_max']:5d} (drive_mode {c.get('drive_mode')}): +-{half:.1f} deg")
print("limits_deg: " + str([[round(-h, 1), round(h, 1)] for *_, h in rows]))
