"""Step 7 without rendering: values in the reference's order and units, the hold from the reference."""

import json
from pathlib import Path

import numpy as np
import pytest

from icl_taskgen.export import ob15_values, reference_hold
from icl_taskgen.robot import load, load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs/ob15_right_arm.yaml"
REF = Path.home() / ".cache/huggingface/lerobot/Odog16/block_passing_gv"
pytestmark = pytest.mark.skipif(not REF.exists() or not Path(load_config(CONFIG)["robot"]["xacro"]).exists(),
                                reason="needs a local ob15_arms recording and the OB15 description")


@pytest.fixture(scope="module")
def arm():
    return load(CONFIG)


def test_state_matches_the_reference_order_units_and_hold(arm):
    info = json.loads((REF / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    hold = reference_hold(REF)
    assert hold["lift_mm"] == pytest.approx(23.2, abs=1.0) and hold["head_tilt_pos"] == pytest.approx(60, abs=1.5)
    rng = np.random.default_rng(0)
    q = rng.uniform(np.asarray(arm.robot.lower), np.asarray(arm.robot.upper), size=(20, 5)).astype(np.float32)
    grip = np.r_[np.ones(10), np.zeros(10)]
    state = ob15_values(arm, q, grip, hold["lift_mm"], hold)
    assert state.shape == (20, len(names)) == (20, 15) and state.dtype == np.float32
    col = {n: k for k, n in enumerate(names)}
    right = state[:, [col[f"right_arm_{j}.pos"] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]]
    assert np.allclose(arm.lerobot_to_urdf(right), q, atol=1e-5), "units round trip to URDF radians"
    assert np.all(np.abs(right) <= 100.0 + 1e-3), "normalized units stay within the calibrated range"
    g = arm.cfg["gripper"]
    assert np.allclose(state[:10, col["right_arm_gripper.pos"]], g["open_pos"])
    assert np.allclose(state[10:, col["right_arm_gripper.pos"]], g["closed_pos"])
    assert np.allclose(state[:, col["gantry.height_mm"]], hold["lift_mm"])
    assert np.allclose(state[:, col["head_tilt.pos"]], hold["head_tilt_pos"])
    left = state[:, [col[f"left_arm_{j}.pos"] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]]
    assert np.allclose(left, left[0]), "the other arm holds its rest pose"
