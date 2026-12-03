"""Templates on batchplan's SO-101 (needs `bash fetch_batchplan.sh` for its assets)."""

from pathlib import Path

import numpy as np
import pytest

import batchplan as bp
from icl_taskgen.templates import PickSpec, pick_lift

URDF = Path(__file__).resolve().parents[1] / "third_party/batchplan/assets/so101/so101_new_calib.urdf"
HAND = "gripper_frame_link"
pytestmark = pytest.mark.skipif(not URDF.exists(), reason="run fetch_batchplan.sh for batchplan's assets")


def _robot():
    options = bp.RobotOptions(
        ee_links=[HAND], finger_links={HAND: ["gripper_link", "moving_jaw_so101_v1_link"]}, lock_joints={"gripper": 1.2}
    )
    robot = bp.Robot.load(str(URDF), options)
    return robot, bp.Device.cpu(robot), robot.gripper(0, bp.GripperCalibration(0.05, 0.0, {"gripper": -0.17}))


def _world(x: float, y: float, yaw: float) -> bp.World:
    table = bp.Obstacle.cuboid((0.2, 0.0, -0.02), (0.4, 0.4, 0.02))
    box = bp.Obstacle.cuboid((0, 0, 0), (0.015, 0.015, 0.02)).placed(
        bp.Pose((x, y, 0.02), (0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)))
    )
    return bp.World([table, box])


def test_pick_lift_closes_then_lifts_the_box():
    robot, device, hand = _robot()
    worlds = [_world(0.2, 0.05, 0.3), _world(0.22, -0.06, -0.8)]
    specs = [PickSpec(world=i, box=1, support=0, start=robot.default_q) for i in range(2)]
    results = pick_lift(device, robot, worlds, specs, hand)
    for r in results:
        assert r.demo is not None, f"world {r.spec.world}: {r.stage}: {r.reason}"
        grip = np.asarray(r.demo.gripper)[:, 0]
        closes = int(np.argmax(grip < 1.0))
        assert grip[0] == 1.0 and grip[-1] == 0.0 and 0 < closes < len(grip) - 1
        z = np.array([np.asarray(p.position)[2] for p in r.demo.carried.poses])
        assert np.allclose(z[:closes], z[0]), "the box stays put until the gripper closes"
        assert z[-1] - z[0] == pytest.approx(r.spec.lift, abs=0.005)
        assert len(z) == len(grip) == len(np.asarray(r.demo.trajectory.positions))
