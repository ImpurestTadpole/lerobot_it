"""Pick-and-lift on the SO-101 from `plan` + `follow` (icl_taskgen.templates.pick_lift).

    uv run python scripts/try_pick_so101.py [n_worlds] [out_dir]

Prints how far each failure got, exports the episodes as LeRobot v3.0 and loads them; then
    uv run python third_party/batchplan/scripts/validate_lerobot.py <out_dir>
"""

import collections
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import batchplan as bp
from icl_taskgen.templates import PickSpec, pick_lift
from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_so101 import FINGERS, GRIPPER_OPEN, HAND, HERE, URDF, scene  # noqa: E402

# The SO-101's jaw gap with the gripper joint locked at GRIPPER_OPEN is not measured here: 5 cm is
# a stand-in, and boxes stay narrower (2.4-4 cm). The OB15 gets its measured widths in Step 2.
LOADED_GAP = 0.05
CLOSED = {"gripper": -0.17}


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    out = Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "data/pick_so101")
    robot = bp.Robot.load(
        str(URDF), bp.RobotOptions(ee_links=[HAND], finger_links={HAND: FINGERS}, lock_joints={"gripper": GRIPPER_OPEN})
    )
    device = bp.Device.cpu(robot)
    hand = robot.gripper(0, bp.GripperCalibration(LOADED_GAP, 0.0, CLOSED))
    rng = np.random.default_rng(0)
    worlds = [scene(rng)[0] for _ in range(n)]
    specs = [
        PickSpec(world=i, box=1, support=0, start=robot.default_q, speed_scale=float(rng.uniform(0.6, 1.0)))
        for i in range(n)
    ]
    t = time.perf_counter()
    results = pick_lift(device, robot, worlds, specs, hand)
    took = time.perf_counter() - t
    done = [r for r in results if r.demo is not None]
    print(f"pick_lift: {len(done)}/{n} in {took:.2f} s")
    stages = collections.Counter(r.stage for r in results if r.demo is None)
    print("  failures by stage:", dict(stages))
    for r in [r for r in results if r.demo is None][:4]:
        print(f"  world {r.spec.world}: {r.stage}: {r.reason[:200]}")
    if not done:
        sys.exit("no episodes")
    d = done[0].demo
    g = np.asarray(d.gripper)[:, 0]
    print(f"  e.g. world {d.world}: {len(g)} samples, {d.trajectory.duration:.2f} s, gripper 1→0 at sample "
          f"{int(np.argmax(g < 0.5))}, box rises {np.asarray(d.carried.poses[-1].position)[2] - np.asarray(d.carried.poses[0].position)[2]:.3f} m")

    if out.exists():
        shutil.rmtree(out)
    bp.lerobot.export(str(out), robot, worlds, [r.demo for r in done], bp.lerobot.ExportOptions(robot_type="so101"))
    ds = LeRobotDataset("local/pick_so101", root=out)
    print(f"exported {ds.num_episodes} episodes / {ds.num_frames} frames at {ds.fps} fps to {out}")


if __name__ == "__main__":
    main()
