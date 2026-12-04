"""Reach area against lift height at a fixed table (the recordings' top, z 0.59 in base_link).

    uv run python scripts/lift_sweep.py [table_z] [lift_mm ...]

The lift moves the arms down (gantry_axis along -z); base_link and the table do not move. Uses
the config's directions, calibration limits and tilt; reach maps are cached (data/cache).
"""

import sys
import time

from icl_taskgen.robot import load
from icl_taskgen.scenes import Table, cached_reach_map

table_z = float(sys.argv[1]) if len(sys.argv) > 1 else 0.59
lifts = [float(a) for a in sys.argv[2:]] or [0, 25, 50, 75, 100, 150, 200, 300]
print(f"table top z {table_z:.2f} m in base_link; reach = cells some yaw reaches at 1.5 and 5 cm above it")
best = None
for lift in lifts:
    t = time.perf_counter()
    arm = load("configs/ob15_right_arm.yaml", lift_mm=lift)
    m = cached_reach_map(arm, Table(table_z, x=(0.0, 0.45), y=(-0.40, 0.10)), cell=0.02, heights=(0.015, 0.05),
                         yaws=12, ik=arm.motion.goal_ik, device=arm.device())
    area = m.area_m2()
    print(f"lift {lift:5.0f} mm: {area:.3f} m2  ({time.perf_counter() - t:.0f} s)", flush=True)
    if best is None or area > best[1]:
        best = (lift, area)
print(f"best: lift {best[0]:.0f} mm, {best[1]:.3f} m2")
