"""Step 1 smoke test: batchplan's SO-101 → pick-and-place episodes → LeRobot export → validation.

    uv run python scripts/smoke_so101.py [out_dir] [episodes]

Loads the SO-101 from batchplan's assets, qualifies it, plans pick-and-place on random tabletops,
exports a LeRobot v3.0 dataset and loads it with this repository's LeRobotDataset. Then run
batchplan's own checker on it:

    uv run python third_party/batchplan/scripts/validate_lerobot.py <out_dir>
"""

import shutil
import sys
import time
from pathlib import Path

import numpy as np

import batchplan as bp
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = Path(__file__).resolve().parents[1]
URDF = HERE / "third_party/batchplan/assets/so101/so101_new_calib.urdf"
HAND = "gripper_frame_link"
# The fixed jaw is part of gripper_link, so the fingers are named (batchplan tests/touch.rs).
FINGERS = ["gripper_link", "moving_jaw_so101_v1_link"]
GRIPPER_OPEN = 1.2  # rad: the gripper joint is locked open; episodes record open/closed apart

# A 5-DOF arm can't hold an arbitrary hand orientation: position to 1 mm, orientation best effort.
# (Measured on the OB15's 5-DOF arms: the default weight 0.5 splits the error and misses both.)
IK5 = bp.IkOptions(seeds=256, iterations=60, rotation_weight=0.02, rotation_tolerance=0.3)


def scene(rng: np.random.Generator) -> tuple[bp.World, bp.datagen.PickPlace]:
    """A table under the arm's base, one box in front, a place pose elsewhere in front."""
    table = bp.Obstacle.cuboid((0.2, 0.0, -0.02), (0.4, 0.4, 0.02))
    half = rng.uniform(0.012, 0.02, size=3)
    half[2] = rng.uniform(0.015, 0.025)

    def spot() -> tuple[float, float]:
        r, a = rng.uniform(0.17, 0.26), rng.uniform(-0.6, 0.6)
        return r * np.cos(a), r * np.sin(a)

    (x0, y0), (x1, y1) = spot(), spot()
    while np.hypot(x1 - x0, y1 - y0) < 0.08:
        x1, y1 = spot()
    yaw0, yaw1 = rng.uniform(-np.pi, np.pi, size=2)
    box = bp.Obstacle.cuboid((0.0, 0.0, 0.0), tuple(half)).placed(
        bp.Pose((x0, y0, half[2]), (0.0, 0.0, np.sin(yaw0 / 2), np.cos(yaw0 / 2)))
    )
    place = bp.Pose((x1, y1, half[2]), (0.0, 0.0, np.sin(yaw1 / 2), np.cos(yaw1 / 2)))
    return bp.World([table, box]), bp.datagen.PickPlace(0, 1, place, support=[0])


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "data/smoke_so101")
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    options = bp.RobotOptions(
        ee_links=[HAND],
        finger_links={HAND: FINGERS},
        lock_joints={"gripper": GRIPPER_OPEN},
    )
    t = time.perf_counter()
    robot = bp.Robot.load(str(URDF), options)
    print(f"SO-101: {robot.dof} DOF {list(robot.joint_names)}, loaded in {time.perf_counter() - t:.1f} s")
    q = robot.qualify()
    print(f"  qualify: {q.budget}; tip {q.tips[0] * 1e3:.1f} mm; fingers point {np.round(q.finger_directions[0], 2)}")
    print(f"  overhang max {max(link.overhang for link in q.links) * 1e3:.1f} mm; {len(q.ignored)} ignored pairs")

    device = bp.Device.cpu(robot)
    rng = np.random.default_rng(0)
    # Draw more scenes than needed: some tasks fail (reach, yaw), and that rate is a result too.
    scenes = [scene(rng) for _ in range(4 * episodes)]
    worlds = [w for w, _ in scenes]
    tasks = [bp.datagen.PickPlace(i, 1, s.place, support=[0]) for i, (_, s) in enumerate(scenes)]
    pp = bp.datagen.PickPlaceOptions(dt=1 / 30)
    pp = pp.replace(task=pp.task.replace(ik=IK5, plan=pp.task.plan.replace(goal_ik=IK5)))
    t = time.perf_counter()
    demos = bp.datagen.pick_and_place(device, worlds, tasks, pp)
    print(f"pick_and_place: {len(demos)}/{len(tasks)} tasks done in {time.perf_counter() - t:.2f} s")
    if not demos:
        # Known 0.16.0 issue on this 5-DOF arm: `pick` calls every grasp out of reach, though IK
        # solves the top-down grasp poses alone (scripts/diag_so101.py). Prove the export path
        # with reaches and their recoveries instead: top-down goals over the table.
        print("  no pick-and-place episodes (see scripts/diag_so101.py); exporting reaches instead")
        goals = [
            bp.IkProblem(i, bp.Pose((s.place.position[0], s.place.position[1], 0.06), (1.0, 0.0, 0.0, 0.0)))
            for i, (_, s) in enumerate(scenes)
        ]
        dopts = bp.datagen.DemoOptions(dt=1 / 30, ik=IK5)
        dopts = dopts.replace(plan=dopts.plan.replace(goal_ik=IK5))
        t = time.perf_counter()
        demos = bp.datagen.demonstrations(device, device.upload(worlds), goals, dopts)
        recov = sum(isinstance(d.origin, bp.datagen.Origin.Recovery) for d in demos)
        print(f"demonstrations: {len(demos) - recov} reaches + {recov} recoveries from {len(goals)} goals "
              f"in {time.perf_counter() - t:.2f} s")
    if not demos:
        sys.exit("no episodes: nothing to export")
    demos = demos[:episodes]
    print(f"  e.g. '{demos[0].task}', {demos[0].trajectory.duration:.1f} s")

    if out.exists():
        shutil.rmtree(out)
    bp.lerobot.export(str(out), robot, worlds, demos, bp.lerobot.ExportOptions(robot_type="so101"))
    ds = LeRobotDataset("local/smoke_so101", root=out)
    frame = ds[0]
    print(f"exported {ds.num_episodes} episodes, {ds.num_frames} frames at {ds.fps} fps to {out}")
    print(f"  features: { {k: tuple(v['shape']) for k, v in ds.features.items()} }")
    print(f"  frame 0 state {np.round(frame['observation.state'].numpy(), 3)} task '{frame['task']}'")


if __name__ == "__main__":
    main()
