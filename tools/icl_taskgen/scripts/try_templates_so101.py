"""Place and push templates on the SO-101, on random tabletops.

    uv run python scripts/try_templates_so101.py [place|push|both] [n_worlds]

Prints the success rate and failure stages per template, and exports each as a LeRobot dataset
under data/<template>_so101 (validate with third_party/batchplan/scripts/validate_lerobot.py).
"""

import collections
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import batchplan as bp
from icl_taskgen.templates import PickSpec, PlaceSpec, PushSpec, pick_place, push
from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_so101 import FINGERS, GRIPPER_OPEN, HAND, HERE, URDF  # noqa: E402
from try_pick_so101 import CLOSED, LOADED_GAP  # noqa: E402

TABLE = bp.Obstacle.cuboid((0.2, 0.0, -0.02), (0.4, 0.4, 0.02))


def yaw_quat(yaw: float):
    return (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))


def spot(rng, r=(0.17, 0.26), a=(-0.6, 0.6)):
    rr, aa = rng.uniform(*r), rng.uniform(*a)
    return np.array([rr * np.cos(aa), rr * np.sin(aa)])


def box_world(rng):
    half = np.array([rng.uniform(0.012, 0.02), rng.uniform(0.012, 0.02), rng.uniform(0.015, 0.025)])
    xy = spot(rng)
    box = bp.Obstacle.cuboid((0, 0, 0), tuple(half)).placed(
        bp.Pose((xy[0], xy[1], half[2]), yaw_quat(rng.uniform(-np.pi, np.pi)))
    )
    return bp.World([TABLE, box]), half, xy


def report(name, results, took, robot, worlds, out_root):
    done = [r for r in results if r.demo is not None]
    print(f"{name}: {len(done)}/{len(results)} in {took:.2f} s; failures {dict(collections.Counter(r.stage for r in results if r.demo is None))}")
    for r in [r for r in results if r.demo is None][:3]:
        print(f"  world {r.spec.world}: {r.stage}: {r.reason[:160]}")
    if not done:
        return
    d = done[0].demo
    p0, p1 = (np.asarray(d.carried.poses[k].position) for k in (0, -1))
    print(f"  e.g. world {d.world}: {d.trajectory.duration:.2f} s, box moved {np.round(p1 - p0, 3)}")
    out = out_root / f"{name}_so101"
    if out.exists():
        shutil.rmtree(out)
    bp.lerobot.export(str(out), robot, worlds, [r.demo for r in done], bp.lerobot.ExportOptions(robot_type="so101"))
    ds = LeRobotDataset(f"local/{name}_so101", root=out)
    print(f"  exported {ds.num_episodes} episodes / {ds.num_frames} frames to {out}")


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    robot = bp.Robot.load(
        str(URDF), bp.RobotOptions(ee_links=[HAND], finger_links={HAND: FINGERS}, lock_joints={"gripper": GRIPPER_OPEN})
    )
    device = bp.Device.cpu(robot)
    hand = robot.gripper(0, bp.GripperCalibration(LOADED_GAP, 0.0, CLOSED))
    out_root = HERE / "data"

    if which in ("place", "both"):
        rng = np.random.default_rng(1)
        worlds, specs = [], []
        for i in range(n):
            w, half, xy = box_world(rng)
            target = spot(rng)
            while np.linalg.norm(target - xy) < 0.08:
                target = spot(rng)
            place = bp.Pose((target[0], target[1], half[2]), yaw_quat(rng.uniform(-np.pi, np.pi)))
            speed = float(rng.uniform(0.6, 1.0))
            worlds.append(w)
            specs.append(PlaceSpec(PickSpec(i, 1, 0, robot.default_q, speed_scale=speed), place))
        t = time.perf_counter()
        results = pick_place(device, robot, worlds, specs, hand)
        report("place", results, time.perf_counter() - t, robot, worlds, out_root)

    if which in ("push", "both"):
        rng = np.random.default_rng(2)
        worlds, specs = [], []
        for i in range(n):
            w, half, xy = box_world(rng)
            # Push roughly across or away from the base, within reach: heading around the box's azimuth.
            heading = float(np.arctan2(xy[1], xy[0]) + rng.choice([0.0, np.pi / 2, -np.pi / 2]) + rng.uniform(-0.4, 0.4))
            worlds.append(w)
            specs.append(PushSpec(i, 1, robot.default_q, half, heading, float(rng.uniform(0.03, 0.07)),
                                  speed_scale=float(rng.uniform(0.6, 1.0))))
        t = time.perf_counter()
        results = push(device, robot, worlds, specs)
        report("push", results, time.perf_counter() - t, robot, worlds, out_root)


if __name__ == "__main__":
    main()
