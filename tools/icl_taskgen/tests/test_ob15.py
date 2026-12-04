"""OB15 model (Step 2) and scene sampler (Step 3). Needs ROS 2 Humble's xacro and ~/ros2_ws."""

from pathlib import Path

import numpy as np
import pytest

from icl_taskgen.robot import load, load_config
from icl_taskgen.scenes import SceneOptions, Table, reach_map, sample_scene

CONFIG = Path(__file__).resolve().parents[1] / "configs/ob15_right_arm.yaml"
pytestmark = pytest.mark.skipif(
    not Path(load_config(CONFIG)["robot"]["xacro"]).exists(), reason="needs ~/ros2_ws's ob15_description"
)


@pytest.fixture(scope="module")
def arm():
    return load(CONFIG, lift_mm=load_config(CONFIG)["hold"]["lift_mm"] or 25)


@pytest.fixture(scope="module")
def reach(arm):
    return reach_map(arm, Table(top_z=0.60), cell=0.03, yaws=6)


def test_only_the_arm_moves_and_its_hand_frame_keeps_batchplans_convention(arm):
    assert arm.joint_names == [f"right_arm_joint_{k}" for k in range(1, 6)]
    q = arm.robot.qualify()
    assert abs(q.tips[0]) < 0.002, "TCP at the fingertips"
    assert q.finger_directions[0][2] > 0.99, "fingers along z"
    # Closing direction along y: the two fingers sit either side of the TCP along y.
    r, q0 = arm.robot, arm.robot.default_q
    inv = r.ee_pose(q0, 0).inverse()
    a, b = (np.asarray(inv.mul_pose(r.link_pose(q0, f"right_pinc_open_{s}_finger")).position) for s in ("left", "right"))
    gap = a - b
    assert abs(gap[1]) > 0.05 and abs(gap[0]) < 0.005 and abs(gap[2]) < 0.005


def test_lerobot_degrees_round_trip(arm):
    rng = np.random.default_rng(0)
    deg = rng.uniform(-90, 90, size=(20, 5))
    assert np.allclose(arm.urdf_to_lerobot(arm.lerobot_to_urdf(deg)), deg)


def test_fk_matches_the_real_robot(arm):
    entries = arm.cfg["fk_check"]
    if not entries:
        pytest.skip("fk_check: no recorded real poses in the config yet (Step 2 gate)")
    for e in entries:
        err = np.linalg.norm(arm.fingertips(np.asarray(e["pos_deg"])) - np.asarray(e["fingertips_m"]))
        assert err < 0.01, f"FK {err * 1e3:.0f} mm from the measured fingertips at {e['pos_deg']}"


@pytest.mark.xfail(
    reason="With the provisional j3+j4 flip and the recordings' joint limits (wrist_roll -36..50 deg) the "
    "modelled arm reaches ~no table top-down; open until the head-camera overlay test confirms the "
    "directions (scripts/overlay_check.py)",
    strict=False,
)
def test_scenes_are_reachable_apart_and_repeatable(reach):
    assert reach.reachable().any(), "the arm reaches some of this table"
    scenes = [sample_scene(np.random.default_rng(s), reach, SceneOptions()) for s in range(30)]
    again = [sample_scene(np.random.default_rng(s), reach, SceneOptions()) for s in range(30)]
    assert [s.meta() for s in scenes] == [s.meta() for s in again], "same seed, same scene"
    for s in scenes:
        objs = s.objects
        assert any(o.role == "task" for o in objs)
        for o in objs:
            x, y, z = o.pose.position
            assert z == pytest.approx(s.table.top_z + o.size[-1]), "resting on the table"
            if o.role == "task":
                assert len(reach.reachable_yaws(x, y)) > 0 or _near_reachable(reach, x, y)
        for i, a in enumerate(objs):
            for b in objs[i + 1:]:
                gap = np.hypot(*(np.asarray(a.pose.position[:2]) - np.asarray(b.pose.position[:2])))
                assert gap >= a.footprint() + b.footprint(), f"{a.name} overlaps {b.name}"


def _near_reachable(reach, x, y) -> bool:
    """Task objects are jittered within their cell, so they may round to a neighbour."""
    r = reach.reachable()
    i = int(np.round((x - reach.xs[0]) / reach.cell))
    j = int(np.round((y - reach.ys[0]) / reach.cell))
    return bool(r[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].any())
