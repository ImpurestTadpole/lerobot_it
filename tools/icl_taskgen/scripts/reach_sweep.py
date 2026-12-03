"""How much table the OB15's arm reaches top-down, over lift heights and table heights.

    uv run python scripts/reach_sweep.py [config] [--map LIFT_MM TABLE_Z]

Prints reachable table area (m²) per lift height (rows) and table-top height in base_link
(columns), to choose the hold pose; `--map` prints one map cell by cell.
"""

import sys
import time

import numpy as np

from icl_taskgen.robot import load
from icl_taskgen.scenes import Table, reach_map

config = next((a for a in sys.argv[1:] if a.endswith(".yaml")), "configs/ob15_right_arm.yaml")
if "--map" in sys.argv:
    k = sys.argv.index("--map")
    lift_mm, top_z = float(sys.argv[k + 1]), float(sys.argv[k + 2])
    arm = load(config, lift_mm=lift_mm)
    m = reach_map(arm, Table(top_z))
    print(f"lift {lift_mm:.0f} mm, table top z={top_z:.2f} m: {m.area_m2():.3f} m² reachable\n{m.ascii()}")
    sys.exit()

lifts = [0, 100, 200, 300, 400]
tops = np.arange(0.30, 0.71, 0.05)
print("reachable table area, m² (rows: lift mm; columns: table top z in base_link, m)")
print("lift   " + "  ".join(f"{z:5.2f}" for z in tops))
for lift in lifts:
    t = time.perf_counter()
    arm = load(config, lift_mm=lift)
    device = arm.device()
    row = [reach_map(arm, Table(float(z)), heights=(0.015, 0.05, 0.06), device=device).area_m2() for z in tops]
    print(f"{lift:4d}   " + "  ".join(f"{a:5.3f}" for a in row) + f"   ({time.perf_counter() - t:.0f} s)")
