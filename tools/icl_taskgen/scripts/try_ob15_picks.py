"""Pick-and-lift on the OB15's right arm, on scenes from the reachability-guided sampler.

    uv run python scripts/try_ob15_picks.py [n] [lift_mm] [table_top_z]

The PincOpen's pad gaps are not measured yet: LOADED_GAP is a stand-in until the config's
gripper.open_mm / closed_mm are filled in.
"""

import collections
import sys
import time

import numpy as np

import batchplan as bp
from icl_taskgen.robot import load
from icl_taskgen.scenes import SceneOptions, Table, reach_map, sample_scene
from icl_taskgen.templates import PickSpec, pick_lift

LOADED_GAP = 0.06  # stand-in for the measured open gap (m)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
lift_mm = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
top_z = float(sys.argv[3]) if len(sys.argv) > 3 else 0.625
approach = float(sys.argv[4]) if len(sys.argv) > 4 else 0.10

arm = load("configs/ob15_right_arm.yaml", lift_mm=lift_mm)
device = arm.device()
cfg = arm.cfg["gripper"]
gap = LOADED_GAP if cfg["open_mm"] is None else cfg["open_mm"] / 1000
closed = 0.0 if cfg["closed_mm"] is None else cfg["closed_mm"] / 1000
hand = arm.robot.gripper(0, bp.GripperCalibration(gap, closed, {f"{arm.arm}_pinc_open_gripper": cfg["urdf_closed"]}))

t = time.perf_counter()
reach = reach_map(arm, Table(top_z), heights=(0.015, 0.05, max(0.05, approach)), device=device, ik=arm.motion.goal_ik)
print(f"reach map: {reach.area_m2():.3f} m² in {time.perf_counter() - t:.1f} s")
rng = np.random.default_rng(0)
scenes = [sample_scene(rng, reach, SceneOptions(edge=0.01)) for _ in range(n)]
worlds = [s.world() for s in scenes]
specs = [
    PickSpec(world=i, box=s.index(next(o.name for o in s.objects if o.role == "task")), support=0,
             start=arm.robot.default_q, approach=approach, lift=min(0.08, approach), speed_scale=float(rng.uniform(0.6, 1.0)))
    for i, s in enumerate(scenes)
]
shapes = collections.Counter(scenes[i].objects[specs[i].box - 1].shape for i in range(n))
t = time.perf_counter()
results = pick_lift(device, arm.robot, worlds, specs, hand, motion=arm.motion)
done = [r for r in results if r.demo is not None]
print(f"pick_lift: {len(done)}/{n} in {time.perf_counter() - t:.2f} s (task objects: {dict(shapes)}; "
      f"{np.mean([len(s.objects) for s in scenes]):.1f} objects a scene)")
print("  failures:", dict(collections.Counter(r.stage for r in results if r.demo is None)))
for r in [r for r in results if r.demo is None][:4]:
    print(f"  world {r.spec.world}: {r.stage}: {r.reason[:160]}")
if done:
    d = done[0].demo
    deg = arm.urdf_to_lerobot(np.asarray(d.trajectory.positions))
    print(f"  e.g. {d.trajectory.duration:.1f} s; LeRobot degrees range per joint "
          f"{np.round(deg.min(axis=0)).astype(int).tolist()} .. {np.round(deg.max(axis=0)).astype(int).tolist()}")
