#!/usr/bin/env bash
# Lift sweep counting only cells reachable at the approach height too (8 cm above the table, where a
# pick's straight move in starts), then template yields at that sweep's best lift. Measures only.
set -eo pipefail
unset PYTHONPATH
cd "$(dirname "$(readlink -f "$0")")/.."
uv run python -u - > data/lift_sweep_approach.log 2>&1 <<'EOF'
import time
from icl_taskgen.robot import load
from icl_taskgen.scenes import Table, cached_reach_map
best = None
print("table z 0.59; reach = cells some yaw and pitch reaches at 1.5, 5 and 8 cm above the table")
for lift in (0, 15, 25, 35, 45, 55):
    t = time.perf_counter()
    arm = load("configs/ob15_right_arm.yaml", lift_mm=lift)
    m = cached_reach_map(arm, Table(0.59, x=(0.0, 0.45), y=(-0.40, 0.10)), cell=0.02, heights=(0.015, 0.05, 0.08),
                         yaws=8, ik=arm.motion.goal_ik, pitches=arm.motion.grasp_pitches, device=arm.device())
    a = m.area_m2()
    print(f"lift {lift:3d} mm: {a:.3f} m2 ({time.perf_counter() - t:.0f} s)", flush=True)
    if best is None or a > best[1]:
        best = (lift, a)
print(f"best: lift {best[0]} mm, {best[1]:.3f} m2")
EOF
best=$(grep '^best:' data/lift_sweep_approach.log | sed -E 's/best: lift ([0-9.]+) mm.*/\1/')
sed -i 's/^REACH_HEIGHTS = (0.015, 0.05)$/REACH_HEIGHTS = (0.015, 0.05, 0.08)/' scripts/run_ob15_templates.py
uv run python -u scripts/run_ob15_templates.py 40 --no-export --lift-mm "$best" > data/templates_liftbest_approach.log 2>&1
uv run python -u scripts/run_ob15_templates.py 40 --no-export > data/templates_lift3_approach.log 2>&1
