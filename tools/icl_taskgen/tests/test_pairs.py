"""Steps 5-6 on the OB15 placeholders: kept instances pair by task; recoveries and flips build."""

from pathlib import Path

import numpy as np
import pytest

import batchplan as bp
from icl_taskgen.augment import gripper_flip, recoveries
from icl_taskgen.pairs import run_template
from icl_taskgen.robot import load, load_config
from icl_taskgen.sampling import LOADED_GAP, REACH_HEIGHTS, TABLE
from icl_taskgen.scenes import cached_reach_map

CONFIG = Path(__file__).resolve().parents[1] / "configs/ob15_right_arm.yaml"
pytestmark = pytest.mark.skipif(
    not Path(load_config(CONFIG)["robot"]["xacro"]).exists(), reason="needs the OB15 description"
)


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(CONFIG)
    arm = load(cfg, lift_mm=cfg["hold"]["task_lifts_mm"]["mix"])
    device, motion = arm.device(), arm.motion
    hand = arm.robot.gripper(0, bp.GripperCalibration(LOADED_GAP, 0.0, {"right_pinc_open_gripper": 0.0}))
    reach = cached_reach_map(arm, TABLE, heights=REACH_HEIGHTS, yaws=8, ik=motion.goal_ik, device=device,
                             pitches=motion.grasp_pitches)
    return arm, device, motion, hand, reach


@pytest.mark.parametrize("template", ["pick_lift", "reach_above"])
def test_kept_instances_pair_by_task_and_augment(setup, template):
    arm, device, motion, hand, reach = setup
    rng = np.random.default_rng(3)
    pairs, worlds, _, _ = run_template(template, 3, 3, arm, device, motion, hand, reach, rng)
    kept = [p for p in pairs if p.successes >= 2]
    assert kept, "at least one instance succeeds in two worlds"
    tasks = {p.instance.task for p in pairs}
    assert len(tasks) == len(pairs), "task strings are unique per instance"
    items = []
    for p in kept:
        demos = [r.demo for r in p.results if r.demo is not None]
        assert len(demos) >= 2 and {d.task for d in demos} == {p.instance.task}
        for w, r in zip(p.world_indices, p.results):
            if r.demo is not None:
                box = getattr(r.spec, "box", None)
                items.append((len(items), w, r, r.spec, box, worlds[w].obstacles[box].pose if box is not None else None))
    # Recoveries: from perturbed states, toward the same end, marked with their parent.
    rec = recoveries(device, arm.robot, device.upload(worlds), items, 1.0, rng, motion)
    for parent, d in rec:
        assert isinstance(d.origin, bp.datagen.Origin.Recovery) and d.task == items[parent][2].demo.task
    # A flip inserts a brief wrong gripper move and comes back: the episode gets longer, same ends.
    _, w, r, spec, box, rest = items[0]
    f = gripper_flip(r, spec, w, 1 / 30, rng, box, rest)
    assert f is not None
    g0, g1 = np.asarray(r.demo.gripper)[:, 0], np.asarray(f.gripper)[:, 0]
    assert len(g1) > len(g0) and g1[0] == g0[0] and g1[-1] == g0[-1]
