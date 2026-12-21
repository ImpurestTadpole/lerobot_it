#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fingertip (eFlesh) sensing on both OB15 grippers, without hardware.

The real robot, parser and contact-stop code run against fake motor buses and fake serial boards that
stream the firmware's 162-byte records.
"""

import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import draccus
import numpy as np
import pytest

pytest.importorskip("zmq")
pytest.importorskip("serial")
import serial

from lerobot.motors import MotorCalibration
from lerobot.robots.config import RobotConfig
from lerobot.robots.ob15 import OB15, OB15Config
from lerobot.robots.ob15.config_ob15 import OB15ClientConfig
from lerobot.robots.ob15.gripper_tactile import (
    CloseSpeedCap,
    ContactStop,
    LeftGripperTactileConfig,
    OB15Tactile,
    OB15TactileConfig,
    SlowClose,
    ob15_tactile_features,
    raw_feature_names,
    raw_sync_names,
)
from lerobot.robots.ob15.ob15_client import OB15Client
from lerobot.robots.ob15_arms import OB15Arms, OB15ArmsClient, OB15ArmsClientConfig, OB15ArmsConfig
from lerobot.robots.ob15_arms.arms_only import ARM_KEYS

LEFT, RIGHT = "left_arm_gripper", "right_arm_gripper"
# As calibrated on the robot (robots/ob15/None.json).
CAL = {
    LEFT: MotorCalibration(id=6, drive_mode=0, homing_offset=477, range_min=916, range_max=2435),
    RIGHT: MotorCalibration(id=6, drive_mode=0, homing_offset=-1307, range_min=1011, range_max=2644),
}
MAGNET_Z = {"left": [-3200.0] * 5 + [3400.0] * 5, "right": [3500.0] * 10}
CROSSTALK = 600.0  # at the closed end of the fake tables


class FakeBus:
    """Motor bus with memory; a Goal_Position is reached at once. Records how it was closed."""

    def __init__(self, port, motors, calibration=None):
        self.port, self.motors, self.calibration = port, motors, calibration or {}
        self.is_connected, self.is_calibrated = False, True
        self.pos, self.vel, self.events = {}, {}, []

    def connect(self, *a, **k):
        self.is_connected = True
        self.events.append("connect")

    def disconnect(self, disable_torque=True):
        self.is_connected = False
        self.events.append(("disconnect", disable_torque))

    def __getattr__(self, name):
        mock = MagicMock(name=name)
        setattr(self, name, mock)
        return mock

    def read(self, item, motor, **k):
        return self.pos.get(motor, 0.0) if item == "Present_Position" else self.vel.get(motor, 0.0)

    def sync_read(self, item, motors=None, **k):
        src = self.pos if item == "Present_Position" else self.vel
        return {m: src.get(m, 0.0) for m in (motors or self.motors)}

    def write(self, item, motor, value, **k):
        self.sync_write(item, {motor: value})

    def sync_write(self, item, values, **k):
        self.events.append((item, dict(values)))
        if item == "Goal_Position":
            self.pos.update(values)
        elif item == "Goal_Velocity":
            self.vel.update(values)
            if "gantry" in values:  # the lift moves with its velocity
                self.pos["gantry"] = (self.pos.get("gantry", 0.0) + values["gantry"] * 0.1) % 4096


class Board:
    """What one QT Py sees: magnets + crosstalk for the gripper position + touch (z of chip 0 / 5)."""

    def __init__(self, arm):
        self.arm, self.norm, self.touch = arm, 0.0, [0.0, 0.0]
        self.missing = self.dead = self.silent = False
        self.undetected_finger = None
        self.open_ports = 0

    def record(self, n):
        v = np.zeros((10, 4), dtype="<f4")
        v[:, 3] = np.array(MAGNET_Z[self.arm]) + CROSSTALK * self.norm / 100
        v[0, 3] += self.touch[0]
        v[5, 3] += self.touch[1]
        v[:, 1:] += (n % 7) * 0.25  # live data is never byte-identical
        if self.undetected_finger is not None:
            v[self.undetected_finger * 5 : self.undetected_finger * 5 + 5] = 0
        return v.tobytes() + b"\r\n"


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """Tables, fake boards and a config factory for the robot's two grippers."""
    boards, tactile = {"left": Board("left"), "right": Board("right")}, {}
    for arm, motor in (("left", LEFT), ("right", RIGHT)):
        pos = np.linspace(CAL[motor].range_min, CAL[motor].range_max, 50)
        table = np.zeros((50, 10, 3))
        table[:, :, 2] = np.array(MAGNET_Z[arm]) + np.linspace(0, CROSSTALK, 50)[:, None]
        np.savez(tmp_path / f"{arm}.npz", pos=pos, B=table, homing_offset=CAL[motor].homing_offset)
        tactile[arm] = str(tmp_path / f"{arm}.npz")

    class FakeSerial:
        def __init__(self, port, *a, **k):
            self.board = boards[port.removeprefix("fake-")]
            if self.board.missing:
                raise serial.SerialException(f"could not open port {port}")
            self.board.open_ports += 1
            self.n, self.in_waiting = 0, 0

        def reset_input_buffer(self):
            pass

        def read(self, size):
            time.sleep(0.002)
            if self.board.dead:
                raise serial.SerialException("device disconnected")
            self.n += 1
            return b"" if self.board.silent else self.board.record(self.n)

        def close(self):
            self.board.open_ports -= 1

    monkeypatch.setattr(serial, "Serial", FakeSerial)

    def config(enabled=True, **kw):
        cfg = OB15TactileConfig(enabled=enabled, **kw)
        for arm in ("left", "right"):
            c = getattr(cfg, arm)
            c.port, c.table_path, c.stale_timeout_s = f"fake-{arm}", tactile[arm], 0.1
            c.baseline_dir = str(tmp_path / "baselines")
            c.close_speed_max = 0.0  # has its own tests; elsewhere a command arrives at once
        return cfg

    boards["config"] = config
    return boards


@pytest.fixture
def make_robot(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.robots.ob15_arms.ob15_arms.HOLD_POLL_S", 0.0)
    robots = []

    def factory(kind, tactile, connect=True, **cfg):
        cls, cfg_cls = {"ob15": (OB15, OB15Config), "ob15_arms": (OB15Arms, OB15ArmsConfig)}[kind]
        config = cfg_cls(cameras={}, calibration_dir=tmp_path / "calib", tactile=tactile, **cfg)
        with patch("lerobot.robots.ob15.ob15.FeetechMotorsBus", side_effect=FakeBus):
            robot = cls(config)
        robot.calibration = dict(CAL)
        robot.lift_axis._homed = True
        robots.append(robot)
        if connect:
            do_connect(robot)
        return robot

    yield factory
    for robot in robots:
        if robot.is_connected:
            robot.disconnect()


def do_connect(robot):
    with patch.object(OB15, "calibrate", lambda self: None):
        robot.connect()


def see(robot, rig, left=None, right=None, touch_left=None, touch_right=None):
    """Put the grippers / fingertips in a state, let new records arrive, and observe."""
    for arm, motor, norm, touch in (("left", LEFT, left, touch_left), ("right", RIGHT, right, touch_right)):
        if norm is not None:
            rig[arm].norm = norm
            robot._group_bus[f"{arm}_arm"].pos[motor] = norm
        if touch is not None:
            rig[arm].touch = list(touch)
    time.sleep(0.05)
    return robot.get_observation()


def close_both(robot, value=90.0):
    sent = robot.send_action({f"{LEFT}.pos": value, f"{RIGHT}.pos": value})
    return sent[f"{LEFT}.pos"], sent[f"{RIGHT}.pos"]


KINDS = ("ob15", "ob15_arms")


def returned(robot):
    """Keys of an observation, minus gantry.vel, which the lift adds without declaring it, and the raw
    fingertip readings, which go into their own dataset columns (see extra_dataset_features)."""
    return [k for k in robot.get_observation() if k != "gantry.vel" and "_raw" not in k]


# --- disabled ----------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_disabled_is_the_default_and_changes_nothing(make_robot, rig, kind):
    rig["left"].missing = rig["right"].missing = True  # must not even be opened
    robot = make_robot(kind, OB15TactileConfig())
    assert robot.tactile is None
    assert list(robot.observation_features) == returned(robot)
    assert not any("tactile" in k for k in (*robot.observation_features, *robot.action_features))
    assert len(robot.observation_features) == {"ob15": 18, "ob15_arms": 15}[kind]
    assert len(robot.action_features) == {"ob15": 18, "ob15_arms": 12}[kind]
    assert close_both(robot) == (90.0, 90.0)


# --- enabled: features ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_declared_features_are_exactly_the_returned_keys(make_robot, rig, kind):
    off, on = make_robot(kind, OB15TactileConfig(), connect=False), make_robot(kind, rig["config"]())
    obs = on.get_observation()
    assert set(returned(on)) == set(on.observation_features)
    tactile = [k for k in on.observation_features if k not in off.observation_features]
    assert len(tactile) == len(set(tactile)) == 68
    assert sum(k.startswith("left_tactile_") for k in tactile) == 34
    assert list(on.observation_features)[: len(off.observation_features)] == list(off.observation_features)
    assert on.action_features == off.action_features
    assert all(isinstance(obs[k], float) for k in tactile)


@pytest.mark.parametrize("kind", KINDS)
def test_force_only_features(make_robot, rig, kind):
    """features="force": 8 values in total, and the contact stop still works."""
    off = make_robot(kind, OB15TactileConfig(), connect=False)
    robot = make_robot(kind, rig["config"](features="force"))
    tactile = [k for k in robot.observation_features if k not in off.observation_features]
    assert tactile == [
        f"{arm}_tactile_{f}.{what}"
        for arm in ("left", "right")
        for what in ("force", "touch")
        for f in ("f1", "f2")
    ]
    assert (
        list(robot.observation_features)
        == list(robot._state_ft if kind == "ob15" else off.observation_features) + tactile
    )
    assert set(returned(robot)) == set(robot.observation_features)
    obs = see(robot, rig, left=40.0, right=40.0, touch_left=(1500.0, 0.0), touch_right=(0.0, 130.0))
    assert (obs["left_tactile_f1.touch"], obs["left_tactile_f2.touch"]) == (1.0, 0.0)
    assert obs["right_tactile_f2.force"] == pytest.approx(130, abs=15)
    assert close_both(robot) == (40.0, 90.0)
    rig["left"].dead = True
    time.sleep(0.2)
    assert set(returned(robot)) == set(robot.observation_features)  # same size with a board lost


def test_force_only_client_and_host_combinations(make_robot, rig):
    """A force-only client can use an "all" host; an "all" client refuses a force-only host."""
    sent = {f: make_robot("ob15", rig["config"](features=f)).get_observation() for f in ("all", "force")}
    for client_f, host_f, ok in (("force", "force", True), ("force", "all", True), ("all", "force", False)):
        client = OB15ArmsClient(
            OB15ArmsClientConfig(remote_ip="127.0.0.1", cameras={}, tactile=rig["config"](features=client_f))
        )
        client._is_connected = True
        with patch.object(client, "_poll_and_get_latest_message", return_value=json.dumps(sent[host_f])):
            if ok:
                assert client.get_observation()["observation.state"].shape == (15 + 8,)
            else:
                with pytest.raises(ValueError, match="same tactile settings"):
                    client.get_observation()


def test_invalid_feature_settings_are_refused():
    with pytest.raises(ValueError, match="'all' or 'force'"):
        OB15TactileConfig(features="touch")
    cfg = draccus.decode(
        RobotConfig, {"type": "ob15_arms", "tactile": {"enabled": True, "features": "force"}}
    )
    assert len(ob15_tactile_features(cfg.tactile)) == 8
    with pytest.raises(ValueError, match="add_force"):
        OB15TactileConfig(enabled=True, features="force", left=LeftGripperTactileConfig(add_force=False))


def test_one_gripper_can_be_left_out(make_robot, rig):
    cfg = rig["config"]()
    cfg.left.enabled = False
    rig["left"].missing = True
    robot = make_robot("ob15_arms", cfg)
    assert set(returned(robot)) == set(robot.observation_features)
    assert not any(k.startswith("left_tactile_") for k in robot.observation_features)
    assert "right_tactile_f1.force" in robot.observation_features


@pytest.mark.parametrize(
    "host,client,client_cfg",
    [("ob15", OB15Client, OB15ClientConfig), ("ob15_arms", OB15ArmsClient, OB15ArmsClientConfig)],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_client_declares_the_same_features_as_the_robot(make_robot, rig, host, client, client_cfg, enabled):
    tactile = rig["config"](enabled=enabled)
    robot = make_robot(host, tactile, connect=False)
    c = client(client_cfg(remote_ip="127.0.0.1", cameras={}, tactile=tactile))
    assert list(c.observation_features) == list(robot.observation_features)
    assert list(c.action_features) == list(robot.action_features)
    assert list(c._state_order) == list(c.observation_features)


def test_client_action_vector_has_no_tactile_values(rig):
    client = OB15Client(OB15ClientConfig(remote_ip="127.0.0.1", cameras={}, tactile=rig["config"]()))
    client._is_connected, client.zmq_cmd_socket = True, MagicMock()
    sent = client.send_action({f"{LEFT}.pos": 5.0})
    assert sent["action"].shape == (18,)
    assert set(sent) == {*client.action_features, "action"}


def test_client_passes_host_values_through_and_refuses_a_host_without_them(make_robot, rig):
    tactile = rig["config"]()
    obs = make_robot("ob15", tactile).get_observation()  # what an ob15 host sends
    client = OB15ArmsClient(OB15ArmsClientConfig(remote_ip="127.0.0.1", cameras={}, tactile=tactile))
    client._is_connected = True
    with patch.object(client, "_poll_and_get_latest_message", return_value=json.dumps(obs)):
        got = client.get_observation()
    assert got["right_tactile_f2.force"] == pytest.approx(obs["right_tactile_f2.force"])
    assert got["observation.state"].shape == (15 + 68,)
    without = {k: v for k, v in obs.items() if "tactile" not in k}
    with (
        patch.object(client, "_poll_and_get_latest_message", return_value=json.dumps(without)),
        pytest.raises(ValueError, match="same tactile settings"),
    ):
        client.get_observation()


def test_cli_overrides_keep_each_arms_own_defaults():
    cfg = draccus.decode(
        RobotConfig,
        {"type": "ob15_arms", "tactile": {"enabled": True, "right": {"contact_stop_limit": 900.0}}},
    )
    assert cfg.tactile.right.contact_stop_limit == 900.0
    assert cfg.tactile.right.gripper_motor == RIGHT and "442D" in cfg.tactile.right.port
    assert cfg.tactile.right.table_path.endswith("_gripper2.npz")
    assert cfg.tactile.left.gripper_motor == LEFT and "0F2B" in cfg.tactile.left.port
    assert cfg.tactile.left.table_path.endswith("_new_tips.npz")
    assert len(ob15_tactile_features(cfg.tactile)) == 68


def test_rollout_keeps_tactile_state_only_when_declared(make_robot, rig):
    context = pytest.importorskip("lerobot.rollout.context")
    on = make_robot("ob15_arms", rig["config"](), connect=False)
    off = make_robot("ob15_arms", OB15TactileConfig(), connect=False)
    assert list(context._select_state_features(on.observation_features)) == list(on.observation_features)
    assert len(context._select_state_features(off.observation_features)) == 15


# --- enabled: readings and contact stop --------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_each_arm_uses_its_own_table_position_and_zero(make_robot, rig, kind):
    robot = make_robot(kind, rig["config"]())
    obs = see(robot, rig, left=100.0, right=20.0, touch_right=(0.0, 300.0))
    assert obs["left_tactile_f1.force"] < 15 and obs["left_tactile_f2.force"] < 15  # crosstalk removed
    assert obs["right_tactile_f1.force"] < 15
    assert obs["right_tactile_f2.force"] == pytest.approx(300, abs=15)
    assert (obs["left_tactile_f2.touch"], obs["right_tactile_f2.touch"]) == (0.0, 1.0)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("arm", ["left", "right"])
def test_contact_stop_only_affects_its_own_gripper(make_robot, rig, kind, arm):
    robot = make_robot(kind, rig["config"]())
    see(robot, rig, left=40.0, right=40.0, **{f"touch_{arm}": (1500.0, 0.0)})  # one pad: limit 1200
    action = {**dict.fromkeys(ARM_KEYS, 7.0), f"{LEFT}.pos": 90.0, f"{RIGHT}.pos": 90.0}
    given = dict(action)
    sent = robot.send_action(action)
    assert action == given  # the caller's dict is not modified
    held, free = (LEFT, RIGHT) if arm == "left" else (RIGHT, LEFT)
    assert sent[f"{held}.pos"] == 40.0 and sent[f"{free}.pos"] == 90.0
    assert robot._group_bus[f"{arm}_arm"].pos[held] == 40.0  # what the motor was told
    assert all(sent[k] == 7.0 for k in ARM_KEYS if "gripper" not in k)


def test_contact_stop_band_hold_release_and_opening(make_robot, rig):
    robot = make_robot("ob15_arms", rig["config"]())
    # One pad pressed: limit 1200, release 900 (250 / 187.5 scaled to the one-pad limit)
    see(robot, rig, left=40.0, touch_left=(1500.0, 0.0))
    assert close_both(robot)[0] == 40.0
    see(robot, rig, left=39.0, touch_left=(1100.0, 0.0))  # inside the band: the hold point stays
    assert close_both(robot)[0] == 40.0
    assert close_both(robot, 10.0)[0] == 10.0  # opening always passes
    see(robot, rig, left=39.0, touch_left=(1100.0, 0.0))
    close_both(robot)  # held again
    see(robot, rig, left=39.0, touch_left=(700.0, 0.0))
    assert 39.0 < close_both(robot)[0] < 43.0  # released, closing slowly (700 is no collapse below 125)
    see(robot, rig, left=39.0, touch_left=(0.0, 0.0))
    assert close_both(robot, 10.0)[0] == 10.0  # opened and let go: full speed again
    assert close_both(robot)[0] == 90.0


def test_contact_stop_can_be_turned_off_per_arm(make_robot, rig):
    cfg = rig["config"]()
    cfg.left.contact_stop = False
    robot = make_robot("ob15_arms", cfg)
    see(robot, rig, left=40.0, right=40.0, touch_left=(1500.0, 0.0), touch_right=(1500.0, 0.0))
    assert close_both(robot) == (90.0, 40.0)


def test_inverted_gripper_is_held_in_the_right_direction():
    stop = ContactStop(1000, 800, closed_is_high=False)
    assert stop.update(500, 700, 1100) == (700, True)
    assert stop.update(900, 700, 1100) == (900, False)


def test_arms_connect_sends_no_gripper_command_even_under_force(make_robot, rig):
    """OB15Arms calls OB15.get_observation/send_action while taking its hold pose."""
    robot = make_robot("ob15_arms", rig["config"](), connect=False)
    robot._group_bus["left_arm"].pos[LEFT] = rig["left"].norm = 60.0  # already part-closed
    do_connect(robot)
    goals = [v for b in robot._buses.values() for e in b.events if e[0] == "Goal_Position" for v in e[1]]
    assert goals and not {LEFT, RIGHT} & set(goals)
    assert see(robot, rig, left=100.0)["left_tactile_f1.force"] < 15


def test_zeroing_while_closed_warns_and_recovers_once_open(make_robot, rig, caplog):
    robot = make_robot("ob15_arms", rig["config"](), connect=False)
    robot._group_bus["left_arm"].pos[LEFT] = rig["left"].norm = 60.0
    rig["left"].touch = [500.0, 0.0]  # holding something at connect: wrongly taken as zero
    do_connect(robot)
    assert "zeroed with the gripper not open" in caplog.text
    cfg = robot.config.tactile.left
    cfg.steady_s, cfg.rezero_rate = 0.05, 0.5
    for _ in range(80):
        obs = see(robot, rig, left=0.0, touch_left=(0.0, 0.0))
    assert obs["left_tactile_f1.force"] < 15


# --- failures --------------------------------------------------------------------------------------------


def _assert_clean_failure(robot, rig):
    """Ports and buses closed, torque left as found, lift velocity zeroed, nothing configured or moved."""
    assert rig["left"].open_ports == rig["right"].open_ports == 0
    for bus in robot._buses.values():
        assert not bus.is_connected
        assert bus.events[-1] == ("disconnect", False)
        assert not [e for e in bus.events if e[0] == "Goal_Position"]
        bus.enable_torque.assert_not_called()
        bus.disable_torque.assert_not_called()
    lift_bus = robot._group_bus["lift"]
    assert lift_bus.vel["gantry"] == 0
    assert not robot._lift_failsafe_active
    assert not robot.is_connected


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize(
    "fault,match",
    [
        ("missing", "not available on fake-{arm}"),
        ("silent", "no eFlesh records on fake-{arm}"),
        ("undetected", "finger 2 on fake-{arm} .* was not detected"),
    ],
)
def test_bad_board_fails_clearly_and_leaves_nothing_running(make_robot, rig, kind, arm, fault, match):
    robot = make_robot(kind, rig["config"](), connect=False)
    robot._group_bus["lift"].vel["gantry"] = 300.0  # still running from a session that died
    if fault == "undetected":
        rig[arm].undetected_finger = 1
    else:
        setattr(rig[arm], fault, True)
    with pytest.raises(ConnectionError, match=match.format(arm=arm)):
        do_connect(robot)
    _assert_clean_failure(robot, rig)
    rig[arm].missing = rig[arm].silent = False
    rig[arm].undetected_finger = None
    do_connect(robot)  # and it can be retried
    assert set(returned(robot)) == set(robot.observation_features)


def test_swapped_boards_are_refused(make_robot, rig):
    cfg = rig["config"]()
    cfg.left.port, cfg.right.port = cfg.right.port, cfg.left.port
    robot = make_robot("ob15_arms", cfg, connect=False)
    with pytest.raises(ValueError, match="magnets facing the other way"):
        do_connect(robot)
    _assert_clean_failure(robot, rig)


def test_swapped_tables_are_refused(make_robot, rig):
    cfg = rig["config"]()
    cfg.left.table_path, cfg.right.table_path = cfg.right.table_path, cfg.left.table_path
    robot = make_robot("ob15_arms", cfg, connect=False)
    with pytest.raises(ValueError, match="does not fit left_arm_gripper"):
        do_connect(robot)
    _assert_clean_failure(robot, rig)


def test_same_port_for_both_arms_is_refused(make_robot, rig):
    cfg = rig["config"]()
    cfg.right.port = cfg.left.port
    with pytest.raises(ValueError, match="same port"):
        make_robot("ob15", cfg, connect=False)


def test_missing_table_file_is_refused_before_anything_opens(make_robot, rig):
    cfg = rig["config"]()
    cfg.right.table_path = "/nonexistent/table.npz"
    with pytest.raises(FileNotFoundError, match="/nonexistent/table.npz"):
        make_robot("ob15", cfg, connect=False)


def test_configure_failure_closes_the_boards(make_robot, rig):
    robot = make_robot("ob15", rig["config"](), connect=False)
    with patch.object(OB15, "configure", side_effect=RuntimeError("boom")), pytest.raises(RuntimeError):
        do_connect(robot)
    assert rig["left"].open_ports == rig["right"].open_ports == 0


def test_board_lost_mid_session_gives_zeros_one_error_and_keeps_the_hold(make_robot, rig, caplog):
    robot = make_robot("ob15_arms", rig["config"]())
    see(
        robot, rig, left=40.0, right=40.0, touch_left=(1500.0, 0.0), touch_right=(120.0, 0.0)
    )  # one pad: 1200
    assert close_both(robot) == (40.0, 90.0)
    rig["left"].dead = True
    time.sleep(0.2)
    caplog.clear()
    for _ in range(3):
        obs = see(robot, rig, left=40.0, right=40.0)
    assert set(returned(robot)) == set(robot.observation_features)
    assert all(v == 0.0 for k, v in obs.items() if k.startswith("left_tactile_"))
    assert obs["right_tactile_f1.force"] == pytest.approx(120, abs=15)
    assert caplog.text.count("tactile.left: no readings") == 1
    assert close_both(robot) == (40.0, 90.0)  # still held closed no further, the other arm is free
    assert close_both(robot, 5.0) == (5.0, 5.0)  # opening works blind


@pytest.mark.parametrize("kind", KINDS)
def test_disconnect_closes_the_boards_and_reconnect_rezeroes(make_robot, rig, kind):
    robot = make_robot(kind, rig["config"]())
    robot.get_observation()
    robot.disconnect()
    assert rig["left"].open_ports == rig["right"].open_ports == 0
    for arm in robot.tactile._arms:
        arm.sensor.connect()
        assert arm.sensor.baseline is None
    robot.tactile.disconnect()


# --- slow closing --------------------------------------------------------------------------------------------

# First motor run, 2026-12-20, limit 600 / release 450: (gripper position, command sent, strongest force)
# per frame. The sent command shows the trigger only where the stop was not holding.
LEFT_226_245 = [
    (35.5, 92.0, 13), (42.5, 94.4, 8), (49.4, 96.0, 39), (55.9, 97.2, 189), (61.8, 98.0, 435), (67.1, 67.1, 673),
    (70.8, 67.1, 749), (73.9, 67.1, 715), (77.2, 67.1, 581), (82.6, 99.7, 237), (86.4, 99.8, 249), (88.5, 99.8, 276),
    (90.7, 99.9, 292), (93.2, 99.9, 299), (94.4, 99.9, 315), (95.3, 100.0, 329), (95.9, 99.9, 343), (96.3, 99.9, 348),
    (96.6, 99.9, 356), (96.8, 100.0, 360),
]  # fmt: skip
RIGHT_318_340 = [
    (32.1, 65.7, 12), (38.5, 69.1, 8), (44.8, 72.6, 12), (51.2, 75.6, 13), (56.8, 77.6, 128), (61.2, 78.8, 271),
    (64.4, 79.2, 428), (66.4, 79.4, 587), (67.7, 67.7, 696), (68.2, 67.7, 773), (68.2, 67.7, 796), (68.2, 67.7, 800),
    (67.1, 67.1, 779), (66.0, 66.0, 720), (65.2, 65.2, 674), (64.8, 64.8, 637), (63.9, 64.8, 592), (63.6, 64.8, 557),
    (63.5, 64.8, 548), (63.5, 64.8, 544), (63.5, 64.8, 540), (63.5, 64.8, 544), (63.5, 64.8, 540),
]  # fmt: skip
FRAME_S = 1 / 25.8  # the loop rate of that run


def make_step(cfg, legacy=True, then=None):
    """step(arm, position, goal, force) -> command sent, without any sensor thread. ``legacy``: the settings
    the 2026-12-20/21 runs used (a fixed 600 / 450 stop, contact at 150, re-grip 450 / 450 at 125 %/s)."""
    if legacy:
        for c in (cfg.left, cfg.right):
            c.contact_stop_limit, c.contact_stop_release, c.contact_stop_limit_max = 600.0, 450.0, 600.0
            c.contact_rise, c.contact_regrip_speed = 0.0, 125.0
            c.contact_regrip_below = c.contact_regrip_firm = 450.0
    if then is not None:  # changes on top of those
        then(cfg)
    tactile = OB15Tactile(cfg)
    now = [100.0]
    tactile._clock = lambda: now[0]

    def step(name, position, goal, force, dt=FRAME_S):  # force: both pads, or (finger 1, finger 2)
        now[0] += dt
        arm = next(a for a in tactile._arms if a.name == name)
        arm.norm_last = position
        pads = None if force is None else np.broadcast_to(np.asarray(force, dtype=float), (2,))
        arm.sensor.peek_fingers = MagicMock(
            **({"side_effect": TimeoutError()} if force is None else {"return_value": pads})
        )
        arm.sensor.peek_no_touch = lambda raw, homing: (pads < arm.sensor.touch_threshold(raw, homing)).all()
        return tactile.limit_action({arm.key: goal}, CAL)[arm.key]

    step.arm = lambda name: next(a for a in tactile._arms if a.name == name)
    return step


@pytest.fixture
def stop_only(rig):
    """Contact stop and slow closing, without the closing speed cap."""
    return make_step(rig["config"]())


@pytest.fixture
def capped(rig):
    """Everything, with the default closing speed cap."""
    cfg = rig["config"]()
    cfg.left.close_speed_max = cfg.right.close_speed_max = 125.0
    return make_step(cfg)


def test_replay_left_slip_no_longer_slams_shut(stop_only):
    sent = [stop_only("left", pos, 100.0 if pos > 60 else cmd, f) for pos, cmd, f in LEFT_226_245]
    assert sent[:3] == [92.0, 94.4, 96.0]  # full speed until contact
    assert sent[3] < 57.0  # 189 at position 55.9: braked two frames before the stop
    assert sent[5:9] == [67.1] * 4  # the stop itself is unchanged
    # Frame 235, the object gave way: 99.7 was sent then. Now it creeps on from where the jaws are.
    assert 82.6 <= sent[9] < 83.5
    # The recorded jaws moved on at full speed; the command never asks for that.
    for (pos, _, _), cmd in zip(LEFT_226_245[9:], sent[9:], strict=True):
        assert cmd <= pos + 2.0


def test_replay_right_hold_is_kept(stop_only):
    sent = [stop_only("right", pos, 100.0 if pos > 60 else cmd, f) for pos, cmd, f in RIGHT_318_340]
    assert sent[:5] == [65.7, 69.1, 72.6, 75.6, 77.6]
    assert sent[5] < 62.0
    assert sent[8:] == [cmd for _, cmd, _ in RIGHT_318_340[8:]]  # held exactly as recorded


@pytest.mark.parametrize("arm", ["left", "right"])
def test_opening_is_never_limited_and_the_trigger_resets_slow_mode(stop_only, arm):
    stop_only(arm, 50.0, 90.0, 300.0)
    for goal in (49.0, 30.0, 0.0):
        assert stop_only(arm, 50.0, goal, 300.0) == goal  # even while still in contact
    assert stop_only(arm, 48.0, 0.0, 20.0) == 0.0
    assert stop_only(arm, 50.0, 90.0, 20.0) == 90.0  # opened and no contact: free again


def test_slow_mode_stays_while_anything_is_felt(stop_only):
    stop_only("left", 50.0, 90.0, 300.0)
    for _ in range(20):
        assert stop_only("left", 50.0, 90.0, 100.0) <= 65.0  # weak contact for 0.8 s, trigger still pulled
    assert stop_only("left", 50.0, 47.0, 100.0) == 47.0  # a small wobble passes...
    assert stop_only("left", 47.0, 90.0, 100.0) < 52.0  # ...but does not reset it
    pos = 50.0
    while pos > 40.0:  # released slowly, with the jaws following closely
        pos -= 1.0
        stop_only("left", pos, pos - 0.5, 100.0)
    assert stop_only("left", pos, 90.0, 100.0) == 90.0


# 2026-12-20 09:02, left, every second frame from 1270: strongest force with the gripper fully open and the
# trigger released, as the two grippers passed close to each other or touched.
OPEN_SPIKE = [85, 81, 102, 118, 225, 301, 203, 123, 116, 99, 92, 86, 90, 89, 84, 80, 75]


def test_spike_while_open_does_not_slow_the_next_close(stop_only):
    for force in OPEN_SPIKE:
        for _ in range(2):
            assert stop_only("left", 0.3, 0.0, force) == 0.0
    assert stop_only("left", 0.3, 90.0, 75.0) == 90.0
    assert stop_only("left", 10.0, 90.0, 200.0) == pytest.approx(10.0)  # contact while closing still brakes


# Every time a gripper's force first went above 150 in the four motor runs on 2026-12-20:
# (run, arm, frame, gripper position, closing, pads (finger 1, finger 2) for the first four frames).
FIRST_CONTACTS = [
    ("063446", "left", 118, 57, True, [(132, 161), (163, 204), (187, 229), (226, 275)]),
    ("063446", "left", 229, 56, True, [(189, 160), (435, 336), (673, 545), (749, 667)]),
    ("063446", "right", 323, 61, True, [(271, 245), (428, 390), (587, 511), (696, 574)]),
    ("073056", "left", 142, 75, True, [(110, 175), (118, 191), (127, 211), (138, 216)]),
    ("073056", "right", 339, 59, True, [(150, 136), (196, 179), (228, 208), (224, 207)]),
    ("081610", "left", 135, 55, True, [(192, 156), (41, 90), (46, 39), (58, 15)]),  # the brush that froze it
    ("081610", "left", 140, 74, True, [(152, 30), (124, 24), (66, 11), (33, 13)]),
    ("081610", "left", 211, 77, True, [(150, 207), (395, 546), (542, 809), (644, 934)]),
    ("081610", "right", 286, 64, True, [(427, 368), (847, 656), (1230, 915), (1405, 1039)]),
    ("090245", "left", 119, 73, True, [(165, 210), (195, 295), (294, 473), (393, 660)]),
    ("090245", "left", 1278, 0, False, [(15, 225), (15, 289), (14, 301), (17, 265)]),  # grippers close
    ("090245", "right", 236, 60, True, [(174, 142), (334, 289), (423, 357), (502, 407)]),
    ("090245", "right", 438, 60, True, [(183, 168), (305, 297), (418, 400), (487, 461)]),
    ("090245", "right", 1005, 0, False, [(164, 19), (201, 18), (258, 16), (241, 18)]),
    ("090245", "right", 1278, 0, False, [(240, 7), (334, 6), (357, 9), (312, 7)]),  # grippers close
]


def _first(event, step):
    _, arm, _, pos, closing, pads = event
    step(arm, pos, pos, 10.0)  # just before: no contact
    return [step(arm, float(pos), 100.0 if closing else 0.0, p) for p in pads]


@pytest.mark.parametrize("event", FIRST_CONTACTS, ids=lambda e: f"{e[0]}-{e[1]}-{e[2]}")
def test_first_contacts(stop_only, event):
    _, arm, _, pos, closing, pads = event
    sent = _first(event, stop_only)
    if not closing:  # open spikes: nothing limited, and the next close is at full speed
        assert sent == [0.0] * 4
        assert stop_only(arm, float(pos), 90.0, 10.0) == 90.0
    elif min(pads[0]) > 60:  # real grips: both pads at once, so it brakes as soon as one passes 150
        assert sent[0 if max(pads[0]) > 150 else 1] <= pos + 0.01
    else:  # one-sided while closing: no slow phase
        assert sent == [100.0] * 4


def test_one_pad_stops_only_at_its_own_limit(stop_only):
    """Only one pad pressed: the arm pushes one finger against the object, and the jaws must close on to
    reach it with the other. The stop acts at 1200 there, letting go below 900 (600 / 450 scaled)."""
    assert stop_only("left", 60.0, 100.0, (300.0, 10.0)) == 100.0
    assert stop_only("left", 61.0, 100.0, (900.0, 10.0)) == 100.0
    assert stop_only("left", 62.0, 100.0, (1250.0, 10.0)) == 62.0
    assert stop_only("left", 62.0, 100.0, (950.0, 10.0)) == 62.0  # held inside the band
    assert stop_only("left", 62.0, 100.0, (850.0, 10.0)) > 62.0  # let go
    # the other pad lightly touched but far weaker (below a quarter) still counts as one pad
    assert stop_only("left", 63.0, 100.0, (900.0, 150.0)) > 63.0
    # both pads: the 600 stop on the strongest pad, as before
    assert stop_only("left", 64.0, 100.0, (650.0, 200.0)) == 64.0


def test_one_pad_limit_is_a_setting(rig):
    assert LeftGripperTactileConfig().contact_stop_one_pad_limit == 1200.0
    assert LeftGripperTactileConfig().contact_two_pad_ratio == 0.25
    cfg = rig["config"]()
    cfg.left.contact_stop_one_pad_limit = 0.0  # never below the stop's own limit: as before
    step = make_step(cfg)
    assert step("left", 60.0, 100.0, (650.0, 10.0)) == 60.0
    assert step("right", 60.0, 100.0, (650.0, 10.0)) == 100.0


def test_handover_closing_past_the_other_gripper(stop_only):
    """Closing while the other gripper's magnets load one pad, then gripping the block for real."""
    pos = 20.0
    for spike in (90.0, 200.0, 357.0, 450.0, 300.0, 120.0):
        sent = stop_only("left", pos, 100.0, (10.0, spike))
        assert sent == 100.0
        pos += 5.0
    sent = stop_only("left", pos, 100.0, (180.0, 160.0))  # the block, both pads
    assert sent <= pos + 0.01


def test_the_second_pad_level_is_a_setting(rig):
    cfg = rig["config"]()
    cfg.left.contact_slow_other_pad = 0.0  # either pad, as before
    assert LeftGripperTactileConfig().contact_slow_other_pad == 60.0
    step = make_step(cfg)
    step("left", 50.0, 50.0, 10.0)
    assert step("left", 50.0, 100.0, (200.0, 10.0)) <= 50.01
    step("right", 50.0, 50.0, 10.0)
    assert step("right", 50.0, 100.0, (200.0, 10.0)) == 100.0


def test_slow_mode_ends_when_only_one_pad_still_feels_it(stop_only):
    """A pad pressed by the arm kept slow closing on to 82 % with nothing between the jaws (2026-12-21)."""
    stop_only("left", 50.0, 50.0, 10.0)
    stop_only("left", 50.0, 100.0, (300.0, 200.0))
    sent = [stop_only("left", 50.0, 100.0, (300.0, 10.0)) for _ in range(8)]
    assert max(sent[:5]) < 55.0 and sent[6:] == [100.0, 100.0]  # 0.2 s at 25.8 Hz, then free


def test_spike_while_open_inverted():
    slow = SlowClose(150.0, 15.0, 5.0, sign=-1)  # 100 is open
    slow.update(100.0, 99.7, 300.0, None, 1.0)
    slow.update(100.0, 99.7, 80.0, None, 1.04)
    assert slow.update(10.0, 99.7, 80.0, None, 1.08) == 10.0


def test_slow_mode_ends_after_a_moment_without_touch(stop_only):
    stop_only("left", 50.0, 90.0, 300.0)
    sent = [stop_only("left", 50.0, 90.0, 5.0) for _ in range(8)]
    assert max(sent[:5]) < 55.0 and sent[6:] == [90.0, 90.0]  # 0.2 s at 25.8 Hz
    assert stop_only("left", 60.0, 90.0, 300.0) < 61.0  # the next contact brakes again

    for lone in (100.0, None):  # one touch or one missing reading restarts the wait
        for force in (5.0, 5.0, 5.0, 5.0, lone, 5.0, 5.0, 5.0, 5.0):
            assert stop_only("left", 60.0, 90.0, force) < 70.0
        for _ in range(6):
            last = stop_only("left", 60.0, 90.0, 5.0)
        assert last == 90.0
        stop_only("left", 60.0, 90.0, 300.0)


def test_slow_mode_while_the_sensor_is_lost(stop_only):
    assert stop_only("left", 50.0, 90.0, None) == 90.0  # blind: no new limit
    stop_only("left", 50.0, 90.0, 300.0)
    for _ in range(20):  # an existing one stays: no reading is not the same as no touch
        assert stop_only("left", 50.0, 90.0, None) <= 65.0
    assert stop_only("left", 50.0, 10.0, None) == 10.0


def test_slow_close_speed_lead_and_stalled_loop():
    slow = SlowClose(150.0, 15.0, 5.0)
    slow.update(100.0, 50.0, 300.0, None, 1.0)
    sent = [slow.update(100.0, 50.0, 300.0, None, 1.0 + 0.04 * k) for k in range(1, 21)]
    assert sent[-1] - sent[0] == pytest.approx(15.0 * 0.04 * 19, abs=0.1)  # 15 % per second
    assert slow.update(100.0, 50.0, 300.0, None, 60.0) <= 65.0  # a long pause is no big step, lead is capped
    inverted = SlowClose(150.0, 15.0, 5.0, sign=-1)
    inverted.update(0.0, 50.0, 300.0, None, 1.0)
    assert inverted.update(0.0, 50.0, 300.0, None, 1.04) == pytest.approx(49.4)
    assert inverted.update(80.0, 50.0, 300.0, None, 1.08) == 80.0
    assert SlowClose(150.0, 0.0, 5.0).update(90.0, 50.0, 300.0, None, 1.0) == 90.0  # switched off


def simulate(step, gives_way_at=None, left_over=0.0, seconds=6.0):
    """Jaws (first-order lag, limited speed) closing on a springy object at 55; trigger fully pulled.
    Above ``gives_way_at`` the object collapses to 85, pressing with ``left_over`` until then. Returns positions, forces, frame it gave way."""
    pos, face, gone, out = 0.0, 55.0, None, []
    for k in range(int(seconds / FRAME_S)):
        force = max(0.0, pos - face) * 55.0
        if gives_way_at and force > gives_way_at and gone is None:
            face, gone = 85.0, k
        if gone is not None:
            force = max(left_over, (pos - face) * 55.0)
        out.append((pos, force))
        cmd = step("left", pos, 100.0, force)
        pos += float(np.clip(0.35 * (cmd - pos), -7.0, 7.0))
    return np.array(out), gone


def test_simulated_grip_holds_near_the_limit(stop_only):
    out, _ = simulate(stop_only)
    assert out[:, 1].max() < 900
    assert out[-50:, 1].min() > 400 and out[-50:, 1].max() < 700


def test_simulated_object_that_gives_way_is_followed_slowly(stop_only):
    out, gone = simulate(stop_only, gives_way_at=500.0, left_over=200.0)
    after = out[gone + 3 :, 0]
    assert np.diff(after).max() / FRAME_S < 20.0  # % per second; it was about 150 in the recording
    assert out[gone:, 1].max() < 750


def test_simulated_object_that_is_gone_lets_the_gripper_close(stop_only):
    out, gone = simulate(stop_only, gives_way_at=500.0)
    reached = gone + int(np.argmax(out[gone:, 0] > 80.0))
    assert 0.2 < (reached - gone) * FRAME_S < 0.8  # about 1.5 s before this change, or never at all


# 2026-12-20 08:16, left: a light contact, then nothing, trigger still pulled. Frames 130-179.
LEFT_130_179 = [
    (21.1, 6), (28.0, 6), (34.4, 9), (41.3, 11), (48.3, 108), (54.6, 192), (61.3, 90), (66.9, 46), (71.2, 58),
    (73.5, 146), (74.1, 152), (73.1, 124), (71.1, 66), (67.5, 33), (62.5, 18), (58.7, 18), (55.9, 13), (54.7, 12),
    (54.9, 17), (55.0, 15), (55.0, 9), (55.1, 12), (55.3, 10), (55.8, 10), (56.4, 9), (56.8, 12), (57.3, 11),
    (57.8, 11), (58.3, 9), (58.9, 8), (59.2, 9), (59.7, 12), (60.2, 13), (60.8, 8), (61.2, 12), (61.8, 9), (62.2, 9),
    (62.7, 12), (63.2, 10), (63.7, 10), (64.2, 8), (64.8, 9), (65.2, 10), (65.8, 13), (66.2, 13), (66.8, 11),
    (67.2, 13), (67.7, 15), (68.3, 7), (68.7, 10),
]  # fmt: skip


def test_replay_left_light_contact_does_not_freeze_the_gripper(stop_only):
    sent = [stop_only("left", pos, 98.0, f) for pos, f in LEFT_130_179]
    assert sent[:5] == [98.0] * 5
    assert sent[5] == pytest.approx(54.6)  # frame 135: contact, brake
    # Jaws moving on by momentum are not pulled back (the command stayed at 48-52 while they reached 74).
    assert all(cmd >= pos - 0.01 for (pos, _), cmd in zip(LEFT_130_179, sent, strict=True))
    assert max(sent[5:18]) < 80.0
    # Nothing felt from frame 143 on: free within 0.3 s. It took until frame 180 and a second pull.
    assert sent[21:] == [98.0] * len(sent[21:])


def test_no_touch_needs_every_chip_and_a_position(make_robot, rig):
    robot = make_robot("ob15_arms", rig["config"]())
    see(robot, rig, left=50.0)
    sensor = robot.tactile._arms[0].sensor
    raw, homing = OB15Tactile._raw_position(robot.tactile._arms[0], 50.0, CAL)
    assert sensor.peek_no_touch(raw, homing) is True
    assert sensor.peek_no_touch(None, homing) is False
    sensor.frozen[7] = True
    assert sensor.peek_no_touch(raw, homing) is False
    sensor.frozen[:] = False
    see(robot, rig, left=50.0, touch_left=(0.0, 90.0))
    sensor.zero_verified[:] = False  # 90 is not flagged as touch now, but it is not "nothing" either
    assert sensor.peek_no_touch(raw, homing) is False
    rig["left"].dead = True
    time.sleep(0.2)
    with pytest.raises(TimeoutError):
        sensor.peek_no_touch(raw, homing)


# --- closing speed cap ---------------------------------------------------------------------------------------


def test_full_close_takes_1_1_s_and_opening_is_instant(rig):
    assert LeftGripperTactileConfig().close_speed_max == 90.0
    cfg = rig["config"]()
    cfg.left.close_speed_max = cfg.right.close_speed_max = LeftGripperTactileConfig().close_speed_max
    capped = make_step(cfg, legacy=False)
    for arm in ("left", "right"):
        cmd, ticks = capped(arm, 0.0, 0.0, 5.0), 0
        while cmd < 100.0:
            before, cmd = cmd, capped(arm, cmd, 100.0, 5.0)
            assert cmd - before <= 90.0 * FRAME_S + 1e-6
            ticks += 1
        assert ticks * FRAME_S == pytest.approx(1.11, abs=FRAME_S)
        assert capped(arm, 100.0, 0.0, 5.0) == 0.0


def test_cap_never_pulls_the_jaws_back(capped):
    capped("left", 10.0, 10.0, 5.0)
    assert capped("left", 40.0, 100.0, 5.0) == pytest.approx(
        40.0 + 125.0 * FRAME_S
    )  # jaws ahead of the command
    assert capped("left", 60.0, 70.0, 5.0) >= 60.0


def test_cap_on_the_first_command_and_after_a_stalled_tick(capped):
    assert capped("left", 30.0, 100.0, 5.0) == 30.0  # nothing to measure time from yet: start at the jaws
    assert capped("left", 30.0, 100.0, 5.0) == pytest.approx(30.0 + 125.0 * FRAME_S)
    before = 30.0 + 125.0 * FRAME_S
    assert capped("left", before, 100.0, 5.0, dt=5.0) == pytest.approx(before + 12.5)  # at most 0.1 s worth
    assert capped("right", 30.0, 12.0, 5.0) == 12.0  # a first command that opens is not limited


def test_cap_follows_slower_commands_exactly(capped):
    capped("left", 0.0, 0.0, 5.0)
    for k in range(1, 30):
        assert capped("left", 2.0 * k - 2.0, 2.0 * k, 5.0) == 2.0 * k


def test_cap_works_without_contact_stop_and_can_be_switched_off(rig):
    cfg = rig["config"]()
    cfg.left.contact_stop = cfg.right.contact_stop = False
    cfg.left.close_speed_max = 125.0  # the right one stays at 0 = off
    step = make_step(cfg)
    assert step("left", 0.0, 0.0, 5.0) == 0.0
    assert step("left", 0.0, 100.0, 900.0) == pytest.approx(125.0 * FRAME_S)
    assert step("right", 0.0, 100.0, 900.0) == 100.0


def test_cap_direction_for_an_inverted_gripper():
    cap = CloseSpeedCap(125.0, sign=-1)  # 0 is closed
    assert cap.update(0.0, 100.0, 1.0) == 100.0
    assert cap.update(0.0, 100.0, 1.04) == pytest.approx(95.0)
    assert cap.update(100.0, 95.0, 1.08) == 100.0


def test_cap_is_on_in_the_robot_class(make_robot, rig):
    cfg = rig["config"]()
    cfg.left.close_speed_max = 125.0
    robot = make_robot("ob15_arms", cfg)
    left, right = close_both(robot)
    assert left <= 12.5 and right == 90.0


# 2026-12-20 08:16, right, full trigger: (position, trigger, strongest force), frames 275-295. The trigger
# is not in the data once the stop held; it was fully pulled.
RIGHT_275_295 = [
    (2.3, 62.3, 10), (4.8, 73.6, 11), (9.2, 81.5, 13), (14.5, 87.1, 8), (20.2, 90.9, 8), (26.6, 93.7, 8), (32.6, 95.6, 9),
    (39.0, 96.9, 7), (46.2, 97.8, 11), (51.9, 98.5, 11), (58.3, 98.9, 111), (63.6, 99.0, 427), (68.1, 99.0, 847),
    (71.0, 99.0, 1230), (72.6, 99.0, 1405), (73.6, 99.0, 1525), (74.2, 99.0, 1609), (74.3, 99.0, 1661),
    (74.3, 99.0, 1681), (74.1, 99.0, 1687), (71.9, 99.0, 1593),
]  # fmt: skip


def test_replay_right_fast_close(stop_only, capped):
    """The commands for the recorded positions. With the cap the jaws would have been slower, so this
    shows what is asked of the servo, not the force that would result."""
    for step in (stop_only, capped):
        step("right", 0.5, 0.5, 8.0)
    free = [stop_only("right", *frame) for frame in RIGHT_275_295]
    cap = [capped("right", *frame) for frame in RIGHT_275_295]
    assert free[10] == 98.9 and free[11] == 63.6 and free[12:] == [68.1] * 9  # as recorded
    # Already well below the trigger before contact, so there is less speed to brake from...
    assert cap[5] < 35.0 and cap[9] < 60.0
    assert all(c <= f for c, f in zip(cap, free, strict=True))
    # ...never behind the jaws while closing, and the brake and the stop are untouched.
    assert all(c >= pos for c, (pos, _, _) in zip(cap[:13], RIGHT_275_295, strict=False))
    assert cap[11:] == free[11:]


# --- saved zero ----------------------------------------------------------------------------------------------


@pytest.fixture
def saved(rig, monkeypatch):
    """Give the fake boards an identity, and return the setup script."""
    monkeypatch.setattr("lerobot.robots.ob15.gripper_tactile.board_id", lambda port: port)
    path = Path(__file__).parents[2] / "tools/tactile/save_baseline.py"
    spec = importlib.util.spec_from_file_location("save_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return lambda *args, config=None: module.main(
        ["--yes", "--seconds", "0.3", *args], config or rig["config"]()
    )


def start_at(make_robot, rig, cfg, norm, touch):
    robot = make_robot("ob15_arms", cfg, connect=False)
    robot._group_bus["left_arm"].pos[LEFT] = rig["left"].norm = norm
    rig["left"].touch = list(touch)
    do_connect(robot)
    return robot


def test_setup_then_closed_start_reads_the_real_force(make_robot, rig, saved, caplog):
    assert saved() == 0
    robot = start_at(make_robot, rig, rig["config"](), 60.0, (500.0, 0.0))  # holding something at connect
    obs = see(robot, rig, left=60.0)
    assert obs["left_tactile_f1.force"] == pytest.approx(500, abs=15)
    assert obs["left_tactile_f1.touch"] == 1.0
    assert "left_arm_gripper: started at position" in caplog.text
    assert "right_arm_gripper: started at position" not in caplog.text  # that one started open


def test_light_touch_is_not_reported_until_zeroed_open(make_robot, rig, saved):
    saved()
    cfg = rig["config"]()
    cfg.left.steady_s = 0.2
    robot = start_at(make_robot, rig, cfg, 60.0, (100.0, 0.0))  # drift or a light touch: can't tell
    obs = see(robot, rig, left=60.0)
    assert obs["left_tactile_f1.force"] == pytest.approx(100, abs=15)  # the value itself is passed on
    assert obs["left_tactile_f1.touch"] == 0.0
    for _ in range(60):  # fully open, still: that offset becomes the zero
        obs = see(robot, rig, left=0.0)
    assert obs["left_tactile_f1.force"] < 15
    obs = see(robot, rig, left=60.0, touch_left=(200.0, 0.0))  # light touches count again
    assert obs["left_tactile_f1.force"] == pytest.approx(100, abs=15)
    assert obs["left_tactile_f1.touch"] == 1.0


def test_open_start_uses_the_fresh_reading(make_robot, rig, saved, caplog):
    saved()
    robot = start_at(make_robot, rig, rig["config"](), 0.0, (100.0, 0.0))  # drifted since the setup
    assert see(robot, rig)["left_tactile_f1.force"] < 15
    assert "started at position" not in caplog.text


def test_far_from_the_saved_zero_asks_for_a_new_setup(make_robot, rig, saved, caplog):
    saved()
    cfg = rig["config"]()
    cfg.left.steady_s = 0.2
    robot = start_at(make_robot, rig, cfg, 0.0, (400.0, 0.0))
    assert "redo the setup" in caplog.text
    caplog.clear()
    for _ in range(12):
        obs = see(robot, rig, left=0.0)
    assert "That is a lot: redo the setup" in caplog.text
    assert obs["left_tactile_f1.force"] < 15


def test_no_saved_zero_behaves_as_before_and_says_so(make_robot, rig, saved, caplog):
    robot = start_at(make_robot, rig, rig["config"](), 60.0, (500.0, 0.0))
    assert see(robot, rig, left=60.0)["left_tactile_f1.force"] < 15
    assert "no saved zero" in caplog.text and "save_baseline.py" in caplog.text
    assert "zeroed with the gripper not open" in caplog.text


@pytest.mark.parametrize("damage", ["table", "json", "shape"])
def test_unusable_saved_zero_is_ignored_with_the_reason(make_robot, rig, saved, caplog, tmp_path, damage):
    saved()
    path = tmp_path / "baselines" / "fake-left.json"
    data = json.loads(path.read_text())
    if damage == "table":
        data["table_sha256"] = "0" * 64
    elif damage == "shape":
        data["baseline"] = data["baseline"][:5]
    path.write_text("{" if damage == "json" else json.dumps(data))
    robot = start_at(make_robot, rig, rig["config"](), 60.0, (500.0, 0.0))
    assert see(robot, rig, left=60.0)["left_tactile_f1.force"] < 15  # as without a file
    assert ("another interference table" if damage == "table" else "is damaged") in caplog.text


def test_held_object_is_not_zeroed_away_while_half_open(make_robot, rig, saved):
    saved()
    cfg = rig["config"]()
    cfg.left.steady_s = 0.1
    robot = start_at(make_robot, rig, cfg, 25.0, (400.0, 0.0))  # a wide object, inside the re-zero region
    for _ in range(12):
        obs = see(robot, rig, left=25.0)
    assert obs["left_tactile_f1.force"] == pytest.approx(400, abs=15)


def test_setup_refuses_bad_conditions_and_saves_nothing(rig, saved, tmp_path, capsys):
    folder = tmp_path / "baselines"
    rig["left"].norm = 100.0
    assert saved() == 1
    assert "not fully open" in capsys.readouterr().out
    rig["left"].norm, rig["right"].missing = 0.0, True
    assert saved() == 1
    assert "not available" in capsys.readouterr().out
    assert not folder.exists()
    assert rig["left"].open_ports == rig["right"].open_ports == 0
    assert saved("--side", "left") == 0
    assert saved("--side", "left") == 0
    assert sorted(p.name for p in folder.iterdir()) == ["fake-left.json", "fake-left.prev"]


def test_board_id_from_the_port_name():
    from lerobot.robots.ob15.gripper_tactile import board_id

    assert board_id(OB15TactileConfig().left.port) == "DF63B83123410F2B"
    assert board_id(OB15TactileConfig().right.port) == "DF63B831239D442D"
    assert board_id("/dev/does-not-exist") is None


# --- raw readings ---------------------------------------------------------------------------------------------
RAW_KEYS = {
    "observation.tactile.left": 40, "observation.tactile.left_sync": 4,
    "observation.tactile.right": 40, "observation.tactile.right_sync": 4,
}  # fmt: skip


def _sent(board, count):
    """The record a fake board sent as number ``count``, as float32 (t, x, y, z) per chip."""
    return np.frombuffer(board.record(count)[:-2], dtype="<f4").astype(float)


@pytest.mark.parametrize("kind", KINDS)
def test_raw_readings_are_exactly_what_the_board_sent(make_robot, rig, kind):
    robot = make_robot(kind, rig["config"]())
    obs = see(robot, rig, left=30.0, right=60.0, touch_left=(400.0, 0.0))
    for arm, pos in (("left", 30.0), ("right", 60.0)):
        valid, age_ms, count, ticks = (obs[k] for k in raw_sync_names(f"{arm}_"))
        assert valid == 1.0 and 0.0 <= age_ms < 100.0 and count >= 1
        raw = np.array([obs[k] for k in raw_feature_names(10, f"{arm}_")])
        assert np.array_equal(raw, _sent(rig[arm], int(count)))  # no zero, no table, no rounding
        cal = CAL[f"{arm}_arm_gripper"]
        assert ticks == pytest.approx(cal.range_min + pos / 100 * (cal.range_max - cal.range_min))
    # the record the corrected values were computed from: chip 0 z of the left = magnet + crosstalk + touch
    assert obs["left_raw_f1c0.z"] - obs["left_tactile_f1c0.z"] == pytest.approx(
        robot.tactile._arms[0].sensor.baseline[0, 2]
        + robot.tactile._arms[0].sensor.expected_crosstalk(
            robot.tactile._arms[0].sensor.table_pos(obs["left_raw.gripper_ticks"], CAL[LEFT].homing_offset)
        )[0, 2]
    )


@pytest.mark.parametrize("kind", KINDS)
def test_raw_readings_leave_the_state_and_action_unchanged(make_robot, rig, kind):
    with_raw = make_robot(kind, rig["config"]())
    without = make_robot(kind, rig["config"](record_raw=False))
    off = make_robot(kind, OB15TactileConfig(), connect=False)
    assert with_raw.observation_features == without.observation_features
    assert with_raw.action_features == without.action_features == off.action_features
    assert {k: v["shape"][0] for k, v in with_raw.extra_dataset_features().items()} == RAW_KEYS
    assert without.extra_dataset_features() == off.extra_dataset_features() == {}
    assert not any("_raw" in k for k in without.get_observation())
    assert sum("_raw" in k for k in with_raw.get_observation()) == sum(RAW_KEYS.values())


def test_raw_metadata_has_what_reprocessing_needs(make_robot, rig, monkeypatch):
    monkeypatch.setattr("lerobot.robots.ob15.gripper_tactile.board_id", lambda port: f"SERIAL-{port}")
    robot = make_robot("ob15_arms", rig["config"]())
    sensor = robot.tactile._arms[1].sensor
    see(robot, rig, left=0.0, right=0.0)
    sensor.save_baseline(np.full((10, 3), 7.0))
    info = robot.extra_dataset_features()["observation.tactile.right"]["info"]
    assert info["gripper_calibration"] == {
        "homing_offset": -1307,
        "drive_mode": 0,
        "range_min": 1011,
        "range_max": 2644,
    }
    assert info["crosstalk_table"]["sha256"] == sensor.table.sha256
    assert info["crosstalk_table"]["table_homing_offset"] == -1307
    assert (
        info["saved_zero"]["baseline"] == [[7.0] * 3] * 10
        and info["saved_zero"]["table_sha256"] == sensor.table.sha256
    )
    assert (
        info["gripper_motor"] == RIGHT
        and info["port"] == "fake-right"
        and info["board_serial"] == "SERIAL-fake-right"
    )
    assert json.loads(json.dumps(info)) == info  # goes into meta/info.json as it is


def test_lost_board_gives_zero_raw_readings_marked_invalid(make_robot, rig):
    robot = make_robot("ob15_arms", rig["config"]())
    see(robot, rig, left=0.0)
    rig["left"].silent = True
    time.sleep(0.15)  # past stale_timeout_s
    obs = robot.get_observation()
    assert obs["left_raw.valid"] == 0.0 and obs["left_raw.age_ms"] > 100.0
    assert all(obs[k] == 0.0 for k in raw_feature_names(10, "left_"))
    assert obs["right_raw.valid"] == 1.0


@pytest.mark.dataset
def test_record_stores_raw_readings_that_read_back(rig, tmp_path, monkeypatch, caplog):
    """LeRobot's own record(), with fake buses, cameras, boards and teleop; then LeRobotDataset reads it."""
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts.lerobot_record import RecordConfig, record
    from lerobot.utils.feature_utils import dataset_to_policy_features

    # The module pytest already loaded, if it collected that file too: importing it again under another
    # name would register its teleop config twice.
    bus = sys.modules.get("test_ob15_arms_bus") or importlib.import_module("tests.robots.test_ob15_arms_bus")

    monkeypatch.setattr("lerobot.robots.ob15_arms.ob15_arms.HOLD_POLL_S", 0.0)
    real_init = OB15Arms.__init__

    def init(self, config):
        real_init(self, config)
        self.calibration = {**self.calibration, **CAL}
        self.lift_axis._homed = True
        self.lift_axis._z0_deg = 100.0 / self.lift_axis._mm_per_deg

    cfg = RecordConfig(
        robot=OB15ArmsConfig(
            cameras={"cam0": OpenCVCameraConfig(index_or_path=0, fps=30, width=64, height=48)},
            calibration_dir=tmp_path / "cal", head_pan=0.0, head_tilt=-35.0, lift_height_mm=220.0,
            camera_read_mode="latest", tactile=rig["config"](),
        ),
        teleop=bus._VRLikeTeleopConfig(),
        dataset=DatasetRecordConfig(
            repo_id="local/raw", single_task="t", root=tmp_path / "ds", fps=30, episode_time_s=2, reset_time_s=0,
            num_episodes=1, push_to_hub=False, video=False, no_stamp=True, num_image_writer_threads_per_camera=1,
        ),
        play_sounds=False,
    )  # fmt: skip
    rig["left"].touch = [300.0, 250.0]
    with (
        patch(bus._FB, side_effect=lambda **kw: bus.FakeBus(**kw)),
        patch.object(OB15Arms, "__init__", init),
        patch.object(OB15, "calibrate", lambda self: None),
        patch(
            "lerobot.robots.ob15.ob15.make_cameras_from_configs", lambda c: {k: bus.FakeCamera() for k in c}
        ),
        patch("lerobot.scripts.lerobot_record.make_teleoperator_from_config", bus._VRLikeTeleop),
        patch("lerobot.scripts.lerobot_record.init_logging", lambda: None),
    ):
        record(cfg)

    ds = LeRobotDataset("local/raw", root=tmp_path / "ds")
    assert ds.num_frames >= 50
    assert ds.features["observation.state"]["shape"] == (83,) and ds.features["action"]["shape"] == (12,)
    assert {k: ds.features[k]["shape"][0] for k in RAW_KEYS} == RAW_KEYS
    meta = json.loads((tmp_path / "ds" / "meta" / "info.json").read_text())["features"]
    assert meta["observation.tactile.left"]["info"]["gripper_calibration"]["homing_offset"] == 477
    frame = ds[ds.num_frames // 2]
    names = ds.features["observation.tactile.left"]["names"]
    sync = dict(
        zip(
            ds.features["observation.tactile.left_sync"]["names"],
            frame["observation.tactile.left_sync"].tolist(),
            strict=True,
        )
    )
    assert sync["left_raw.valid"] == 1.0 and 0 <= sync["left_raw.age_ms"] < 100
    raw = frame["observation.tactile.left"].numpy().astype(float)
    assert np.array_equal(raw, _sent(rig["left"], int(sync["left_raw.count"])))  # float32 round trip is exact
    assert raw[names.index("left_raw_f1c0.z")] == pytest.approx(MAGNET_Z["left"][0] + 300.0, abs=2)
    counts = [ds[i]["observation.tactile.left_sync"][2].item() for i in range(ds.num_frames)]
    assert all(b > a for a, b in zip(counts, counts[1:], strict=False))  # one newer record per frame
    # Policies see them as extra state inputs; observation.state is still the one they are built on.
    pf = dataset_to_policy_features(ds.features)
    assert pf["observation.state"].shape == (83,) and pf["observation.tactile.left"].shape == (40,)


# --- re-grip after a contact stop lets go -------------------------------------------------------------------
# Left gripper in handovers, the right one letting go of the block: (position, finger 1, finger 2) per frame.
# The trigger was held closed; the recorded commands are the limited ones, so it is taken as 99.
LEFT_012437_186_256 = [
    (47.0, 6, 15), (50.9, 94, 76), (54.7, 221, 162), (58.3, 419, 297), (61.4, 621, 429), (63.1, 746, 499), (63.5, 797, 539), (63.2, 779, 538), (61.6, 709, 478), (61.0, 645, 426), (60.9, 634, 419), (60.6, 625, 414), (60.6, 606, 405), (60.3, 593, 390), (60.2, 582, 387), (60.2, 574, 383), (60.2, 582, 387), (60.2, 578, 385), (60.2, 574, 382), (60.2, 578, 386), (60.2, 570, 390), (60.2, 570, 384), (60.2, 554, 390), (60.2, 490, 354), (60.2, 326, 234), (60.3, 216, 157), (60.6, 94, 70), (60.9, 78, 63), (61.2, 63, 58), (61.6, 50, 56), (61.9, 44, 49), (62.5, 41, 53), (62.9, 47, 54), (63.2, 61, 71), (63.7, 73, 78), (64.1, 100, 100), (64.4, 115, 108), (64.6, 122, 119), (65.2, 141, 145), (65.5, 159, 150), (65.8, 173, 165), (66.2, 173, 179), (66.6, 196, 202), (66.8, 200, 225), (67.2, 217, 242), (67.6, 231, 263), (67.8, 243, 272), (68.1, 251, 291), (68.5, 273, 319), (68.9, 284, 331), (69.1, 281, 340), (69.6, 297, 362), (70.0, 314, 385), (70.4, 326, 400), (70.6, 345, 420), (70.9, 356, 434), (71.2, 366, 454), (71.7, 387, 484), (72.0, 403, 509), (72.2, 418, 516), (72.5, 421, 522), (72.8, 438, 541), (73.1, 459, 571), (73.4, 473, 582), (73.6, 487, 593), (73.9, 502, 624), (74.0, 514, 632), (73.8, 517, 638), (72.5, 480, 579), (72.1, 469, 573), (72.1, 458, 563),
]  # fmt: skip
LEFT_224314_EP1_255_299 = [
    (66.7, 615, 687), (66.5, 607, 674), (66.0, 566, 643), (66.0, 566, 631), (65.6, 547, 612), (65.5, 536, 604), (65.2, 534, 590), (65.0, 511, 577), (65.0, 497, 570), (65.0, 442, 517), (65.0, 411, 462), (65.0, 380, 426), (65.0, 344, 388), (65.0, 286, 321), (65.1, 271, 307), (65.3, 258, 297), (65.6, 260, 299), (66.0, 272, 300), (66.2, 278, 308), (66.5, 293, 317), (66.8, 321, 326), (67.1, 333, 328), (67.5, 352, 345), (67.7, 368, 353), (68.0, 376, 368), (68.3, 401, 385), (68.7, 418, 410), (68.9, 435, 414), (69.4, 453, 437), (69.7, 471, 456), (70.0, 501, 480), (70.4, 516, 485), (70.6, 541, 503), (70.9, 552, 510), (71.3, 581, 533), (71.7, 609, 543), (71.7, 618, 551), (71.8, 621, 555), (71.5, 611, 532), (70.3, 578, 492), (70.0, 550, 469), (70.0, 544, 470), (70.0, 549, 480), (70.0, 542, 484), (70.0, 546, 476),
]  # fmt: skip
LEFT_224314_EP2_222_261 = [
    (68.2, 507, 362), (69.5, 593, 438), (69.6, 624, 453), (68.9, 614, 443), (68.2, 592, 430), (68.1, 581, 421), (68.1, 589, 427), (68.1, 592, 421), (68.1, 588, 425), (68.1, 597, 423), (68.1, 588, 429), (68.1, 600, 427), (68.1, 588, 429), (68.1, 586, 433), (68.1, 530, 434), (68.1, 443, 416), (68.1, 419, 399), (68.1, 405, 398), (68.1, 392, 393), (68.1, 386, 399), (68.2, 385, 403), (68.5, 389, 405), (68.7, 397, 403), (69.1, 403, 425), (69.3, 420, 443), (69.6, 430, 462), (69.9, 452, 480), (70.4, 475, 493), (70.6, 495, 516), (70.8, 504, 524), (71.2, 521, 537), (71.6, 555, 538), (71.9, 571, 540), (72.1, 592, 541), (72.4, 599, 535), (72.6, 609, 541), (72.7, 626, 548), (72.3, 628, 556), (71.2, 587, 527), (71.0, 568, 522),
]  # fmt: skip


def _handover_step(rig, regrip):
    """The fake rig's crosstalk differs from the real gripper's, so its touch threshold would call the
    light contact after the release "nothing there"; the real pads kept touch on. Touch stays on here."""
    cfg = rig["config"]()
    cfg.left.touch_base = cfg.left.touch_xtalk_frac = 0.0
    return make_step(cfg, then=None if regrip else lambda c: setattr(c.left, "contact_regrip_speed", 0.0))


@pytest.mark.parametrize(
    "frames, first, stop, release, firm, again",
    [
        (LEFT_012437_186_256, 186, 190, 210, 242, 251),  # the block nearly dropped
        (LEFT_224314_EP1_255_299, 255, 255, 266, 283, 290),
        (LEFT_224314_EP2_222_261, 222, 224, 237, 247, 257),
    ],
    ids=["012437", "224314-ep1", "224314-ep2"],
)
def test_replay_regrip_after_the_other_gripper_lets_go(rig, frames, first, stop, release, firm, again):
    dt = 1 / 29.9
    stop_only, no_regrip = _handover_step(rig, True), _handover_step(rig, False)
    stop_only("left", frames[0][0], frames[0][0], 10.0, dt)
    no_regrip("left", frames[0][0], frames[0][0], 10.0, dt)
    new = [stop_only("left", pos, 99.0, (f1, f2), dt) for pos, f1, f2 in frames]
    old = [no_regrip("left", pos, 99.0, (f1, f2), dt) for pos, f1, f2 in frames]
    pos = [f[0] for f in frames]
    k = lambda frame: frame - first  # noqa: E731
    assert new[: k(release)] == old[: k(release)]  # up to the release nothing changes, the stop included
    assert new[k(stop)] == old[k(stop)] <= pos[k(stop)] + 0.01
    # From the release it closes at up to 125 %/s, at most 15 ahead of the jaws; before, it crept at 15 %/s.
    assert new[k(release)] == pytest.approx(
        min(pos[k(release)] + 15.0, max(old[k(release) - 1], pos[k(release)]) + 125 * dt)
    )
    for i in range(k(release) + 3, k(firm)):
        assert pos[i] + 10.0 <= new[i] <= pos[i] + 15.0 + 1e-6
        assert old[i] <= pos[i] + 6.5
    # Both pads firm again (450): brake there and go on slowly; the stop still holds at 600.
    assert new[k(firm)] == pytest.approx(pos[k(firm)])
    for i in range(k(firm), k(again) - 1):  # slow closing: 15 %/s, plus what the jaws moved by themselves
        assert new[i + 1] - new[i] <= 15.0 * dt + max(pos[i + 1] - pos[i], 0.0) + 1e-6
    assert new[k(again)] <= pos[k(again)] + 0.01


def test_regrip_onto_nothing_is_never_faster_than_the_cap_and_ends_at_the_trigger(capped):
    pos = 50.0
    capped("left", pos, pos, 10.0)
    for _ in range(3):
        capped("left", pos, 99.0, 700.0)  # held
    sent = []
    for _ in range(60):  # the object is gone: nothing on the pads, the jaws follow the command
        cmd = capped("left", pos, 99.0, 0.0)
        sent.append(cmd)
        pos = cmd
    steps = [b - a for a, b in zip([50.0, *sent], sent, strict=False)]
    assert max(steps) <= 125.0 * FRAME_S + 1e-6
    assert sent[-1] == 99.0


def test_regrip_stops_after_its_travel_on_an_object_that_gives_way(stop_only):
    stop_only("left", 60.0, 60.0, 10.0)
    stop_only("left", 60.0, 99.0, 700.0)  # held at 60
    pos, sent = 60.0, []
    for _ in range(20):  # it gives way: the force stays low while the jaws close
        cmd = stop_only("left", pos, 99.0, 250.0)
        sent.append(cmd)
        pos = min(cmd, pos + 3.0)
    assert max(sent) <= 60.0 + 15.0 + 15.0 + 1e-6  # stopped re-gripping 15 past the hold, braked there
    late = [b - a for a, b in zip(sent[-8:], sent[-7:], strict=False)]
    assert all(d <= 15.0 * FRAME_S + 3.0 + 1e-6 for d in late)  # slow closing again (the jaws lag by 3)


def test_regrip_does_not_loop(stop_only):
    stop_only("left", 50.0, 50.0, 10.0)
    fast = []
    for _ in range(3):  # stop, collapse, re-grip, firm, stop again...
        stop_only("left", 50.0, 99.0, 700.0)
        first = stop_only("left", 50.0, 99.0, 300.0)  # let go
        fast.append(first > 50.0 + 15.0 * FRAME_S + 1e-6)
        stop_only("left", 50.0, 99.0, 500.0)  # firm
    assert fast == [True, True, False]  # contact_regrip_max = 2 per grasp
    stop_only("left", 50.0, 0.0, 0.0)  # opened and let go
    stop_only("left", 0.0, 0.0, 0.0)
    stop_only("left", 50.0, 99.0, 700.0)
    assert (
        stop_only("left", 50.0, 99.0, 300.0) > 50.0 + 15.0 * FRAME_S + 1e-6
    )  # a new grasp may re-grip again


def test_regrip_settings(rig):
    assert LeftGripperTactileConfig().contact_regrip_speed == 90.0
    slow = 15.0 * FRAME_S
    step = make_step(rig["config"](), then=lambda c: setattr(c.left, "contact_regrip_speed", 0.0))  # off
    step("left", 50.0, 50.0, 10.0)
    step("left", 50.0, 99.0, 700.0)
    assert step("left", 50.0, 99.0, 300.0) == pytest.approx(50.0 + slow)

    def slower(c):
        c.left.contact_regrip_speed, c.left.contact_regrip_below = 60.0, 200.0

    step = make_step(rig["config"](), then=slower)
    step("left", 50.0, 50.0, 10.0)
    step("left", 50.0, 99.0, 700.0)
    assert step("left", 50.0, 99.0, 300.0) == pytest.approx(50.0 + slow)  # 300 is not below 200
    assert step("left", 50.0, 99.0, 150.0) == pytest.approx(50.0 + slow + 60.0 * FRAME_S)


def test_no_regrip_while_the_trigger_is_not_closing(stop_only):
    stop_only("left", 50.0, 50.0, 10.0)
    stop_only("left", 50.0, 99.0, 700.0)
    assert stop_only("left", 50.0, 50.0, 300.0) == 50.0  # let go with the trigger where the jaws are
    assert stop_only("left", 50.0, 50.0, 300.0) == 50.0


# --- one pad pressed by the arm ------------------------------------------------------------------------------
# A handover where the left gripper came at the block (held by the right one) off-centre: the arm pressed its
# finger 2 flat against the block before finger 1 was anywhere near it. Limit 600 / release 450, re-grip
# below / firm 250. (position, command sent, finger 1, finger 2) per frame at 29.9 Hz.
LEFT_034007_182_300 = [
    (0.3, 2.6, 15, 128), (0.3, 7.4, 16, 144), (0.5, 10.9, 14, 177), (1.4, 16.7, 11, 182), (6.1, 22.5, 13, 263), (9.3, 27.1, 15, 271), (12.6, 29.6, 10, 266), (16.7, 34.5, 11, 309), (20.7, 37.8, 8, 386), (24.6, 41.7, 11, 512), (28.8, 28.8, 11, 638), (32.9, 28.8, 8, 668), (36.4, 28.8, 10, 797), (38.2, 28.8, 12, 950), (38.6, 28.8, 12, 905), (38.0, 28.8, 7, 875), (35.5, 28.8, 8, 900), (32.7, 28.8, 9, 878), (31.1, 28.8, 8, 899), (30.6, 28.8, 9, 800), (30.1, 28.8, 6, 603), (29.7, 28.8, 9, 479), (29.5, 30.0, 9, 379), (29.3, 30.6, 10, 292), (29.4, 30.9, 11, 267), (29.8, 31.4, 12, 250), (29.9, 36.7, 14, 251), (30.3, 41.0, 12, 247), (31.0, 45.5, 18, 239), (32.6, 47.6, 20, 239), (36.1, 51.1, 20, 231), (39.4, 54.3, 28, 237), (43.4, 58.4, 28, 227), (47.2, 47.2, 27, 216), (49.8, 50.2, 25, 217), (52.7, 53.2, 23, 221), (54.8, 55.2, 34, 214), (55.4, 55.9, 26, 214), (55.0, 56.4, 28, 216), (55.0, 56.9, 25, 204), (55.4, 57.4, 35, 207), (56.0, 57.9, 28, 206), (56.4, 58.4, 32, 208), (56.8, 58.8, 33, 204), (57.3, 59.3, 30, 196), (57.9, 59.8, 28, 181), (58.3, 60.4, 25, 161), (58.9, 60.9, 22, 148), (59.3, 61.4, 30, 139), (59.8, 61.9, 22, 139), (60.3, 62.4, 24, 147), (60.8, 63.0, 28, 166), (61.3, 63.5, 25, 151), (61.8, 64.0, 25, 133), (62.3, 64.4, 24, 117), (62.7, 64.9, 27, 114), (63.3, 65.4, 25, 115), (63.8, 65.9, 22, 98), (64.3, 66.5, 25, 99), (64.9, 67.1, 20, 101), (65.4, 67.7, 23, 97), (65.8, 68.0, 21, 85), (66.3, 68.6, 25, 75), (66.9, 68.9, 25, 64), (67.3, 69.2, 22, 51), (67.9, 69.9, 20, 50), (68.3, 70.4, 23, 54), (68.7, 70.9, 22, 56), (69.3, 71.3, 28, 53), (69.8, 71.8, 25, 42), (70.4, 72.3, 20, 37), (70.8, 72.8, 19, 45), (71.4, 73.2, 24, 51), (71.8, 73.8, 20, 52), (72.4, 74.3, 23, 61), (72.8, 74.7, 24, 62), (73.3, 75.4, 36, 59), (73.9, 76.1, 26, 59), (74.3, 76.4, 22, 53), (74.7, 76.8, 23, 57), (75.4, 77.3, 22, 50), (75.8, 77.9, 25, 50), (76.2, 78.5, 27, 56), (76.8, 79.1, 27, 58), (77.4, 79.6, 24, 57), (77.7, 79.8, 25, 55), (78.3, 80.3, 21, 56), (78.9, 80.9, 24, 51), (79.3, 81.5, 27, 51), (79.8, 81.8, 37, 56), (80.4, 82.5, 32, 54), (80.9, 83.0, 26, 54), (81.2, 83.6, 22, 51), (82.0, 62.3, 23, 50), (82.4, 43.6, 25, 51), (82.6, 30.5, 25, 51), (82.2, 21.4, 24, 55), (81.0, 14.9, 22, 60), (77.4, 10.5, 22, 58), (72.4, 7.3, 24, 62), (66.4, 5.1, 20, 55), (60.3, 3.6, 19, 61), (53.5, 2.5, 19, 68), (46.5, 1.8, 18, 72), (39.8, 1.2, 16, 84), (32.7, 0.9, 18, 93), (25.8, 0.6, 17, 96), (18.7, 0.4, 16, 104), (12.9, 0.3, 16, 116), (8.3, 0.2, 14, 131), (5.1, 0.1, 17, 158), (3.7, 0.1, 12, 170), (2.5, 0.1, 12, 186), (1.8, 0.0, 18, 203), (1.3, 0.0, 17, 202), (0.9, 0.0, 16, 193), (0.7, 0.0, 12, 184), (0.5, 0.0, 13, 205), (0.4, 1.3, 12, 208),
]  # fmt: skip
LEFT_034007_300_430 = [
    (0.4, 1.3, 12, 208), (0.3, 5.4, 21, 206), (0.7, 9.5, 19, 201), (1.3, 14.7, 17, 190), (3.4, 19.4, 22, 173), (6.6, 23.2, 15, 165), (10.1, 26.7, 18, 189), (14.0, 30.5, 18, 230), (18.0, 34.5, 13, 296), (22.1, 39.7, 12, 375), (26.1, 43.2, 18, 567), (30.0, 30.0, 16, 614), (34.1, 30.0, 20, 677), (37.5, 30.0, 17, 715), (39.6, 30.0, 18, 837), (40.0, 30.0, 20, 915), (39.6, 30.0, 24, 874), (37.0, 30.0, 21, 800), (34.0, 30.0, 15, 694), (32.5, 30.0, 15, 596), (31.7, 30.0, 12, 550), (31.3, 30.0, 11, 532), (30.9, 30.0, 11, 510), (30.7, 30.0, 8, 514), (30.5, 30.0, 10, 503), (30.5, 30.0, 10, 501), (30.5, 30.0, 11, 532), (30.5, 30.0, 18, 558), (30.5, 30.0, 15, 545), (30.5, 30.0, 16, 512), (30.5, 30.0, 18, 488), (30.5, 30.0, 17, 465), (30.5, 31.0, 21, 453), (30.5, 31.5, 21, 441), (30.5, 32.0, 20, 442), (30.9, 32.5, 14, 460), (31.0, 33.1, 15, 471), (31.3, 33.6, 14, 470), (31.9, 34.0, 15, 468), (32.5, 34.6, 22, 476), (33.0, 35.0, 16, 469), (33.5, 35.5, 18, 473), (34.1, 36.1, 17, 475), (34.5, 36.7, 13, 469), (35.0, 37.2, 13, 473), (35.5, 37.6, 14, 468), (35.9, 38.0, 18, 474), (36.5, 38.5, 13, 467), (37.1, 39.2, 11, 470), (37.6, 39.8, 13, 467), (38.2, 40.6, 16, 470), (38.8, 41.0, 13, 470), (39.2, 41.4, 16, 468), (39.8, 41.9, 12, 462), (40.4, 42.2, 14, 439), (40.8, 42.8, 11, 406), (41.3, 43.5, 9, 382), (41.8, 43.8, 11, 351), (42.3, 44.4, 12, 309), (42.9, 44.9, 13, 289), (43.3, 45.4, 16, 263), (43.8, 49.1, 16, 246), (44.3, 53.4, 17, 236), (45.0, 45.0, 16, 235), (46.8, 47.3, 15, 242), (49.2, 49.7, 19, 235), (50.7, 51.2, 28, 232), (51.0, 51.7, 28, 229), (50.4, 52.2, 26, 232), (50.6, 52.6, 26, 226), (51.2, 53.1, 32, 222), (51.6, 53.6, 36, 221), (51.9, 54.2, 40, 224), (52.3, 54.7, 50, 217), (52.7, 55.2, 44, 222), (53.2, 55.7, 47, 218), (53.6, 56.2, 57, 220), (54.0, 56.9, 65, 216), (54.5, 57.5, 66, 214), (54.9, 58.1, 78, 218), (55.5, 58.6, 92, 222), (55.9, 59.1, 89, 221), (56.4, 59.6, 99, 220), (56.8, 60.0, 114, 225), (57.3, 60.6, 127, 222), (57.8, 61.1, 141, 226), (58.1, 61.5, 148, 231), (58.7, 61.9, 167, 234), (59.0, 62.4, 181, 242), (59.4, 62.9, 185, 241), (59.8, 63.4, 208, 244), (60.2, 63.9, 217, 250), (60.6, 64.6, 247, 255), (61.0, 65.0, 254, 261), (61.2, 65.5, 269, 274), (61.8, 66.0, 285, 275), (62.1, 66.9, 301, 273), (62.7, 67.5, 328, 294), (63.1, 67.9, 348, 311), (63.5, 68.5, 364, 320), (64.1, 69.0, 390, 341), (64.4, 69.3, 401, 345), (64.8, 69.8, 425, 355), (65.2, 70.3, 446, 376), (65.6, 70.8, 466, 387), (65.9, 71.3, 475, 397), (66.4, 71.7, 498, 410), (66.6, 72.3, 508, 425), (67.1, 72.8, 534, 439), (67.3, 73.5, 546, 442), (67.5, 73.8, 564, 460), (67.7, 74.1, 567, 464), (68.3, 68.3, 601, 481), (68.8, 68.3, 632, 496), (68.8, 68.3, 637, 502), (68.2, 68.2, 635, 505), (67.1, 68.2, 595, 482), (67.0, 68.2, 589, 476), (67.0, 68.2, 587, 476), (67.0, 68.2, 590, 478), (67.0, 68.2, 584, 475), (67.0, 68.2, 590, 482), (67.0, 68.2, 584, 478), (67.0, 68.2, 588, 474), (67.0, 68.2, 592, 484), (67.0, 67.4, 583, 480), (67.0, 47.2, 597, 480), (66.7, 33.0, 590, 477), (65.8, 23.1, 552, 460), (64.0, 16.2, 471, 413), (60.6, 11.3, 351, 314),
]  # fmt: skip
LEFT_034007_440_470 = [
    (5.2, 0.3, 43, 225), (3.8, 0.2, 49, 225), (2.6, 0.2, 38, 210), (1.9, 0.1, 41, 206), (1.4, 0.1, 40, 210), (0.9, 0.1, 32, 208), (0.7, 0.0, 34, 207), (0.5, 0.0, 29, 210), (0.4, 0.0, 22, 216), (0.3, 4.8, 24, 216), (0.3, 9.0, 25, 212), (0.5, 13.5, 17, 210), (1.4, 17.0, 23, 199), (4.0, 22.5, 19, 193), (8.2, 26.6, 20, 205), (11.7, 30.5, 19, 194), (15.7, 35.2, 17, 169), (19.9, 38.6, 19, 165), (24.1, 42.3, 15, 176), (28.1, 46.0, 15, 170), (32.7, 50.2, 13, 159), (36.5, 56.1, 16, 143), (41.7, 59.8, 19, 133), (44.6, 63.6, 22, 136), (48.4, 67.3, 28, 114), (52.5, 52.5, 130, 172), (56.7, 57.2, 352, 467), (59.7, 59.7, 567, 690), (61.3, 59.7, 748, 939), (61.6, 59.7, 767, 966), (60.9, 59.7, 736, 913),
]  # fmt: skip


def _replay_034007(step, frames, first, closing_from, opening_from):
    """Commands for a recording; the trigger: as recorded before closing_from, 99 until opening_from, then
    as recorded (opening is never limited, so the recorded command there is the trigger)."""
    sent = []
    for i, (pos, cmd, f1, f2) in enumerate(frames):
        frame = first + i
        goal = 99.0 if closing_from <= frame < opening_from else cmd
        sent.append(step("left", pos, goal, (f1, f2), 1 / 29.9))
    return sent


def test_replay_034007_one_pad_no_longer_stops_the_gripper(capped):
    frames, first = LEFT_034007_182_300, 182
    sent = _replay_034007(capped, frames, first, 182, 275)
    pos = [f[0] for f in frames]
    k = lambda frame: frame - first  # noqa: E731
    # It stopped at 28.8 when finger 2 passed 600 (frame 192, up to 905), then crept on to 82 over nothing.
    # Now it closes on at the capped speed throughout: never held, never slowed to the jaws.
    for i in range(k(186), k(275)):
        assert sent[i] >= min(pos[i] + 4.0, 99.0)
    steps = [b - a for a, b in zip(sent[: k(275)], sent[1 : k(275)], strict=False)]
    assert max(steps) <= 125.0 / 29.9 + 1e-6
    assert sent[k(275) :] == [f[1] for f in frames[k(275) :]]  # opening: as asked


def test_replay_034007_one_pad_then_both_grip_at_the_stop(capped):
    frames, first = LEFT_034007_300_430, 300
    sent = _replay_034007(capped, frames, first, 300, 426)
    pos = [f[0] for f in frames]
    k = lambda frame: frame - first  # noqa: E731
    both = next(i for i, (_, _, f1, f2) in enumerate(frames) if min(f1, f2) > 60 and max(f1, f2) > 150)
    assert first + both == 377  # finger 1 reached the block
    # One pad only until then (finger 2 up to 915): it held at 30.0 and crept for 1.3 s. Now: no stop, no slowing.
    for i in range(k(303), both):
        assert sent[i] >= min(pos[i] + 4.0, 99.0)
    assert sent[both] <= pos[both] + 0.01  # both pads: brake, then slow closing as before
    for i in range(both, k(412)):
        assert sent[i + 1] - sent[i] <= 15.0 / 29.9 + max(pos[i + 1] - pos[i], 0.0) + 1e-6
    stop = next(i for i in range(both, len(frames)) if max(frames[i][2:]) > 600)
    assert first + stop == 412 and sent[stop] == pos[stop]  # the 600 stop (601 / 481), as before
    assert sent[k(426) :] == [f[1] for f in frames[k(426) :]]


def test_replay_034007_the_good_grip_is_unchanged(capped):
    frames, first = LEFT_034007_440_470, 440
    sent = _replay_034007(capped, frames, first, 450, 999)
    pos = [f[0] for f in frames]
    k = lambda frame: frame - first  # noqa: E731
    for i in range(k(452), k(465)):  # finger 2 alone (133-211): free, as recorded
        assert sent[i] >= min(pos[i] + 4.0, 99.0)
    assert sent[k(465)] <= pos[k(465)] + 0.01  # both pads (129 / 171): brake
    assert sent[k(467)] == pos[k(467)] == sent[k(468)]  # 567 / 690: the 600 stop, held as recorded


# --- gentle first, firmer on evidence ----------------------------------------------------------------------
# squeeze_out/20261221_040227_right_teleop_limit250_cap90_slow60: (position, trigger, finger 1, finger 2) per tick, from 6 ticks before 45 %
MANDARIN_CAP90 = [
    (28.6, 100.0, 8, 6), (31.6, 100.0, 8, 10), (34.6, 100.0, 8, 13), (38.4, 100.0, 8, 8), (40.5, 100.0, 6, 11), (43.4, 100.0, 7, 12), (46.5, 100.0, 6, 5), (49.5, 100.0, 9, 12), (52.5, 100.0, 12, 12), (55.5, 100.0, 9, 11), (58.5, 100.0, 34, 38), (61.2, 100.0, 74, 88), (63.8, 100.0, 153, 164), (65.4, 100.0, 208, 218), (65.7, 100.0, 231, 240), (65.3, 100.0, 224, 228), (65.0, 100.0, 214, 220), (65.3, 100.0, 219, 222), (65.7, 100.0, 241, 238), (65.8, 100.0, 232, 236), (66.0, 100.0, 239, 243), (66.4, 100.0, 264, 266), (66.6, 100.0, 272, 282), (66.4, 100.0, 273, 277), (65.8, 100.0, 245, 255), (65.7, 100.0, 249, 255), (65.3, 100.0, 234, 237), (65.3, 100.0, 234, 238), (65.3, 100.0, 230, 232), (65.3, 100.0, 225, 222), (65.3, 100.0, 223, 234), (65.3, 100.0, 233, 229), (65.3, 100.0, 233, 239), (65.3, 100.0, 221, 232), (65.3, 100.0, 225, 238), (65.3, 100.0, 221, 231), (65.3, 100.0, 230, 232), (65.3, 100.0, 225, 227), (65.3, 100.0, 227, 230), (65.3, 100.0, 228, 238),
]  # fmt: skip
# squeeze_out/20261221_040045_right_teleop: (position, trigger, finger 1, finger 2) per tick, from 6 ticks before 45 %
MANDARIN_CAP125 = [
    (21.6, 100.0, 6, 10), (25.8, 100.0, 8, 13), (29.8, 100.0, 9, 8), (34.1, 100.0, 8, 6), (38.2, 100.0, 6, 12), (42.4, 100.0, 8, 7), (46.5, 100.0, 11, 8), (51.7, 100.0, 12, 10), (54.6, 100.0, 32, 36), (58.4, 100.0, 100, 97), (62.2, 100.0, 186, 200), (65.7, 100.0, 309, 307), (68.2, 100.0, 406, 401), (69.5, 100.0, 458, 465), (69.7, 100.0, 481, 476), (69.2, 100.0, 466, 471), (68.5, 100.0, 446, 441), (68.5, 100.0, 444, 437), (68.8, 100.0, 445, 448), (69.0, 100.0, 456, 449), (69.0, 100.0, 449, 459), (69.3, 100.0, 457, 455), (69.6, 100.0, 474, 470), (70.1, 100.0, 500, 499), (70.2, 100.0, 504, 500), (70.5, 100.0, 514, 513), (71.0, 100.0, 536, 525), (71.3, 100.0, 558, 545), (71.5, 100.0, 579, 552), (71.8, 100.0, 589, 561), (72.1, 100.0, 616, 582), (72.5, 100.0, 622, 588), (72.5, 100.0, 623, 594), (71.6, 100.0, 599, 577), (70.8, 100.0, 558, 549), (70.7, 100.0, 549, 541), (70.7, 100.0, 539, 537), (70.7, 100.0, 542, 535), (70.7, 100.0, 544, 537), (70.7, 100.0, 541, 538),
]  # fmt: skip
# tactile_test_gentle_20261221_042355, right, frames 60-1290 at 30 Hz: position x 10, command sent x 10, finger 1, finger 2
GENTLE_LIFT = (
    [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 7, 17, 40, 62, 87, 117, 145, 172, 203, 235, 265, 294, 326, 355, 385, 415, 443, 473, 500, 526, 547, 558, 557, 554, 554, 558, 568, 572, 577, 580, 584, 587, 592, 595, 599, 603, 606, 610, 614, 617, 617, 610, 608, 606, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 604, 603, 603, 603, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 601, 600, 599, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 598, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 590, 576, 552, 508, 455, 394, 337, 268, 212, 149, 106, 69, 47, 32, 23, 17, 12, 9, 7, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 15, 27, 53, 80, 108, 137, 163, 195, 224, 251, 280, 311, 340, 369, 400, 431, 461, 492, 521, 555, 578, 604, 621, 633, 634, 630, 613, 601, 600, 598, 598, 596, 595, 593, 593, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 592, 590, 589, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 588, 589, 592, 593, 596, 599, 601, 602, 596, 593, 593, 593, 593, 593, 593, 590, 577, 557, 513, 461, 396, 344, 277, 214, 157, 108, 69, 45, 32, 22, 17, 12, 9, 6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 20, 55, 85, 111, 147, 170, 204, 238, 268, 291, 319, 351, 380, 409, 440, 469, 502, 532, 563, 592, 500, 530, 552, 565, 569, 574, 579, 584, 589, 593, 600, 606, 610, 615, 619, 624, 629, 634, 638, 643, 614, 614, 614, 610, 608, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 606, 604, 604, 604, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 603, 601, 601, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 598, 598, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 596, 535, 375, 262, 184, 129, 90, 63, 44, 31, 22, 15, 11, 7, 5, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 15, 51, 84, 106, 129, 159, 191, 225, 253, 278, 316, 341, 372, 408, 439, 473, 504, 528, 560, 592, 618, 656, 688, 578, 604, 604, 604, 604, 604, 604, 601, 600, 598, 598, 596, 595, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 593, 592, 592, 590, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 589, 594, 599, 604, 609, 614, 619, 623, 629, 599, 599, 599, 596, 596, 596, 596, 596, 419, 293, 205, 144, 101, 70, 49, 35, 24, 17, 12, 8, 6, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [11, 12, 7, 8, 9, 6, 8, 8, 6, 9, 7, 8, 7, 9, 6, 5, 11, 6, 9, 12, 7, 6, 8, 8, 7, 8, 8, 7, 7, 9, 8, 8, 6, 6, 8, 7, 12, 10, 7, 6, 9, 6, 8, 9, 9, 7, 9, 40, 99, 204, 247, 36, 20, 15, 15, 17, 27, 36, 62, 81, 97, 108, 141, 156, 182, 205, 215, 245, 276, 296, 301, 278, 263, 261, 245, 249, 241, 244, 244, 248, 242, 243, 244, 239, 240, 247, 249, 246, 243, 245, 240, 244, 243, 248, 249, 244, 251, 240, 240, 233, 239, 230, 236, 240, 235, 233, 234, 227, 240, 230, 244, 241, 240, 243, 239, 241, 235, 243, 237, 246, 236, 244, 249, 241, 235, 240, 232, 248, 241, 241, 240, 238, 242, 237, 244, 244, 243, 243, 238, 237, 238, 242, 244, 237, 245, 248, 244, 248, 246, 250, 245, 240, 235, 238, 227, 237, 226, 227, 239, 232, 227, 231, 229, 235, 229, 230, 224, 229, 222, 233, 229, 231, 229, 229, 223, 237, 225, 224, 230, 226, 226, 225, 227, 225, 228, 229, 218, 220, 221, 220, 219, 219, 211, 214, 215, 215, 220, 215, 219, 224, 224, 231, 225, 237, 231, 235, 242, 234, 234, 238, 241, 241, 237, 224, 238, 237, 235, 235, 235, 228, 230, 228, 230, 222, 228, 220, 227, 227, 220, 221, 222, 203, 213, 210, 206, 215, 215, 209, 219, 214, 219, 218, 222, 226, 229, 232, 233, 236, 232, 232, 238, 239, 236, 241, 232, 233, 235, 233, 231, 233, 236, 230, 230, 223, 229, 240, 228, 223, 217, 212, 220, 212, 218, 214, 214, 207, 210, 208, 203, 204, 198, 192, 203, 209, 215, 222, 220, 217, 221, 224, 220, 228, 231, 231, 224, 229, 234, 240, 239, 234, 230, 233, 227, 229, 226, 233, 232, 219, 219, 223, 229, 225, 221, 226, 226, 224, 225, 227, 221, 229, 221, 218, 225, 225, 218, 217, 220, 213, 215, 221, 220, 213, 226, 214, 222, 220, 228, 223, 226, 218, 218, 216, 220, 226, 221, 215, 215, 217, 222, 223, 222, 224, 224, 218, 220, 217, 218, 216, 227, 220, 228, 213, 224, 230, 232, 242, 242, 237, 237, 238, 241, 238, 233, 238, 229, 229, 223, 217, 219, 208, 216, 212, 220, 215, 219, 220, 221, 231, 233, 237, 239, 237, 246, 246, 244, 246, 245, 242, 236, 239, 239, 231, 224, 224, 220, 219, 214, 208, 205, 214, 201, 202, 200, 207, 207, 208, 209, 209, 207, 203, 210, 201, 205, 202, 202, 209, 201, 201, 204, 210, 209, 212, 222, 215, 225, 225, 234, 235, 228, 234, 239, 238, 234, 235, 243, 239, 234, 231, 239, 231, 239, 238, 242, 250, 247, 252, 248, 247, 248, 246, 245, 245, 247, 245, 249, 246, 243, 248, 248, 247, 251, 246, 250, 236, 242, 236, 231, 238, 226, 235, 226, 234, 229, 235, 236, 236, 243, 249, 248, 246, 253, 254, 252, 260, 252, 262, 267, 263, 252, 260, 262, 255, 262, 258, 260, 259, 267, 263, 261, 255, 262, 265, 259, 259, 258, 263, 261, 264, 259, 254, 261, 256, 261, 257, 261, 264, 257, 254, 260, 252, 257, 259, 260, 259, 255, 260, 255, 259, 256, 255, 251, 259, 256, 256, 259, 255, 258, 254, 261, 255, 251, 250, 258, 255, 251, 255, 260, 259, 260, 260, 255, 264, 261, 253, 262, 252, 262, 261, 264, 256, 268, 259, 264, 266, 261, 262, 258, 261, 260, 259, 263, 263, 252, 256, 265, 256, 259, 251, 255, 263, 264, 264, 258, 251, 254, 257, 258, 253, 253, 258, 249, 255, 250, 251, 248, 249, 254, 248, 245, 240, 240, 238, 234, 231, 224, 232, 222, 223, 217, 217, 218, 221, 206, 215, 211, 204, 209, 208, 209, 205, 205, 210, 209, 197, 207, 199, 200, 206, 207, 200, 208, 205, 200, 196, 201, 204, 192, 195, 196, 202, 205, 199, 192, 202, 199, 203, 199, 203, 204, 198, 198, 198, 203, 199, 192, 203, 198, 203, 204, 203, 203, 194, 189, 185, 191, 188, 191, 190, 190, 193, 191, 196, 199, 207, 203, 206, 205, 209, 220, 219, 209, 217, 217, 228, 225, 225, 231, 235, 225, 234, 232, 239, 240, 234, 231, 236, 236, 244, 240, 241, 242, 235, 247, 241, 245, 248, 239, 245, 252, 245, 240, 241, 242, 241, 238, 237, 240, 237, 232, 237, 239, 234, 231, 235, 239, 237, 237, 232, 236, 238, 235, 234, 232, 234, 227, 234, 231, 231, 231, 235, 232, 236, 235, 240, 244, 236, 238, 236, 229, 232, 232, 233, 228, 239, 236, 230, 234, 231, 228, 235, 237, 234, 235, 239, 234, 234, 237, 241, 239, 233, 239, 234, 232, 235, 234, 233, 242, 231, 234, 231, 232, 231, 234, 229, 229, 229, 223, 224, 224, 224, 215, 217, 217, 221, 208, 214, 217, 220, 219, 213, 213, 216, 224, 219, 219, 223, 217, 212, 209, 219, 218, 215, 220, 213, 215, 216, 221, 219, 223, 213, 223, 217, 221, 223, 220, 217, 213, 218, 222, 217, 218, 215, 219, 219, 219, 211, 218, 220, 214, 211, 218, 225, 220, 218, 218, 218, 220, 220, 216, 220, 221, 223, 222, 225, 219, 215, 219, 225, 218, 223, 219, 209, 212, 221, 220, 217, 222, 214, 221, 219, 215, 222, 215, 218, 216, 217, 219, 218, 219, 219, 215, 224, 223, 220, 214, 221, 224, 210, 212, 218, 217, 217, 220, 220, 205, 216, 216, 217, 222, 220, 220, 222, 220, 211, 216, 220, 216, 220, 216, 220, 216, 224, 218, 222, 221, 218, 220, 213, 214, 220, 220, 217, 216, 213, 219, 219, 217, 217, 214, 190, 139, 72, 71, 57, 64, 51, 55, 57, 49, 45, 44, 52, 42, 42, 45, 44, 43, 43, 40, 37, 38, 34, 27, 28, 24, 21, 20, 22, 20, 23, 16, 15, 13, 11, 19, 20, 12, 16, 16, 17, 14, 11, 13, 12, 13, 13, 13, 12, 15, 11, 11, 10, 7, 10, 9, 7, 10, 13, 6, 7, 9, 6, 5, 8, 6, 9, 13, 10, 8, 8, 7, 12, 8, 6, 9, 7, 8, 7, 12, 9, 11, 21, 103, 254, 383, 481, 509, 499, 407, 335, 308, 291, 295, 279, 271, 255, 255, 246, 246, 250, 242, 246, 238, 234, 242, 242, 242, 238, 234, 235, 234, 235, 238, 238, 231, 231, 231, 239, 232, 239, 240, 228, 239, 228, 228, 235, 228, 232, 236, 236, 236, 232, 233, 236, 240, 244, 232, 236, 237, 236, 233, 228, 236, 232, 236, 236, 243, 236, 235, 243, 247, 247, 243, 250, 250, 250, 253, 261, 249, 238, 242, 238, 243, 247, 240, 236, 234, 237, 230, 226, 230, 225, 229, 226, 226, 226, 218, 222, 226, 221, 218, 222, 226, 223, 227, 219, 223, 218, 218, 214, 215, 220, 218, 215, 215, 215, 223, 215, 216, 212, 212, 211, 220, 216, 220, 219, 222, 216, 223, 223, 221, 222, 224, 224, 228, 231, 231, 231, 226, 229, 229, 229, 226, 225, 217, 225, 221, 218, 206, 206, 202, 202, 206, 198, 198, 206, 206, 194, 194, 194, 190, 190, 183, 190, 194, 202, 215, 220, 240, 257, 265, 281, 267, 243, 239, 243, 239, 235, 243, 226, 161, 79, 50, 39, 34, 40, 41, 30, 24, 30, 19, 26, 14, 11, 9, 10, 14, 12, 19, 16, 14, 14, 18, 16, 16, 15, 17, 12, 13, 11],
    [6, 9, 8, 8, 10, 7, 6, 8, 5, 8, 9, 8, 5, 8, 5, 5, 6, 5, 8, 9, 6, 5, 10, 8, 10, 8, 6, 8, 9, 6, 8, 8, 9, 7, 13, 6, 5, 13, 6, 8, 7, 9, 10, 12, 7, 13, 7, 18, 59, 127, 149, 46, 10, 13, 12, 8, 24, 41, 57, 90, 102, 115, 141, 155, 182, 205, 218, 245, 273, 298, 309, 270, 263, 258, 238, 241, 245, 245, 243, 243, 240, 232, 244, 244, 239, 248, 244, 244, 248, 240, 241, 246, 238, 242, 242, 245, 238, 231, 237, 228, 230, 231, 229, 223, 230, 228, 227, 227, 229, 226, 232, 226, 231, 228, 224, 232, 224, 223, 227, 224, 224, 229, 224, 224, 221, 221, 227, 224, 231, 235, 224, 235, 233, 232, 229, 232, 220, 228, 229, 229, 224, 226, 233, 228, 228, 232, 227, 226, 215, 221, 217, 206, 208, 204, 211, 206, 199, 203, 203, 210, 211, 201, 199, 206, 207, 214, 199, 207, 206, 210, 207, 210, 206, 207, 206, 206, 208, 210, 205, 203, 203, 206, 211, 210, 207, 209, 219, 216, 219, 212, 211, 208, 210, 217, 214, 217, 211, 214, 213, 209, 203, 206, 203, 202, 198, 203, 201, 199, 198, 201, 198, 202, 201, 197, 209, 206, 204, 206, 210, 209, 209, 213, 206, 210, 213, 214, 214, 221, 218, 219, 220, 217, 220, 225, 217, 213, 206, 218, 223, 217, 214, 211, 212, 209, 207, 208, 203, 208, 206, 203, 206, 201, 202, 198, 200, 200, 204, 200, 207, 206, 209, 201, 205, 213, 208, 212, 216, 212, 220, 217, 225, 217, 229, 220, 226, 222, 231, 224, 228, 225, 220, 226, 223, 218, 221, 221, 218, 213, 218, 213, 214, 206, 214, 214, 206, 204, 208, 208, 208, 208, 211, 212, 206, 205, 213, 208, 211, 213, 212, 215, 216, 217, 217, 213, 213, 218, 211, 220, 217, 214, 212, 214, 218, 214, 214, 214, 216, 214, 215, 207, 214, 217, 216, 216, 214, 214, 210, 222, 214, 215, 209, 213, 214, 211, 213, 213, 212, 214, 214, 214, 215, 216, 209, 214, 217, 215, 212, 217, 214, 214, 218, 214, 214, 208, 208, 205, 195, 203, 197, 195, 192, 199, 203, 207, 203, 215, 220, 220, 222, 215, 226, 217, 222, 215, 217, 214, 210, 215, 206, 205, 202, 195, 199, 195, 196, 195, 199, 198, 198, 199, 201, 201, 209, 206, 215, 215, 222, 222, 222, 226, 218, 222, 222, 226, 229, 231, 230, 227, 227, 227, 238, 235, 239, 237, 236, 236, 240, 231, 230, 227, 226, 222, 225, 222, 216, 205, 208, 211, 204, 208, 207, 200, 205, 214, 209, 215, 211, 214, 206, 214, 210, 209, 201, 208, 201, 200, 196, 201, 193, 193, 192, 184, 181, 181, 181, 182, 178, 190, 181, 185, 194, 194, 190, 198, 198, 202, 199, 199, 206, 207, 206, 202, 195, 198, 199, 197, 195, 191, 189, 183, 181, 179, 183, 178, 176, 180, 181, 176, 177, 182, 172, 181, 177, 174, 178, 174, 177, 178, 178, 174, 171, 176, 177, 177, 180, 174, 185, 171, 176, 173, 173, 181, 169, 176, 180, 180, 180, 182, 184, 177, 184, 184, 176, 184, 184, 183, 184, 183, 190, 183, 182, 179, 178, 179, 182, 179, 174, 178, 178, 174, 182, 177, 185, 177, 171, 180, 176, 178, 174, 178, 172, 170, 175, 173, 172, 174, 164, 173, 173, 169, 171, 168, 170, 170, 173, 169, 169, 170, 175, 169, 176, 166, 171, 170, 177, 170, 168, 173, 168, 167, 170, 167, 170, 167, 170, 182, 168, 178, 173, 175, 177, 173, 177, 178, 181, 177, 183, 179, 183, 194, 188, 194, 192, 204, 204, 206, 200, 206, 207, 205, 212, 217, 214, 220, 221, 223, 214, 222, 224, 220, 223, 221, 228, 218, 223, 223, 228, 222, 225, 227, 222, 217, 228, 225, 225, 224, 216, 224, 229, 228, 221, 229, 225, 221, 227, 220, 221, 227, 217, 225, 223, 221, 220, 224, 228, 224, 225, 221, 221, 225, 225, 228, 227, 230, 230, 227, 234, 229, 229, 229, 225, 229, 220, 212, 223, 214, 218, 210, 210, 207, 207, 206, 198, 203, 203, 197, 204, 191, 195, 199, 191, 187, 193, 189, 188, 185, 189, 189, 184, 186, 185, 183, 182, 183, 183, 180, 196, 195, 191, 187, 189, 190, 189, 188, 194, 192, 188, 197, 193, 194, 193, 197, 191, 194, 196, 188, 191, 199, 192, 195, 201, 196, 198, 195, 197, 192, 198, 199, 191, 187, 193, 184, 190, 187, 193, 189, 184, 193, 193, 189, 190, 189, 188, 192, 191, 187, 195, 195, 197, 198, 185, 197, 192, 201, 196, 198, 196, 197, 201, 200, 200, 198, 196, 194, 190, 196, 190, 193, 193, 194, 193, 204, 193, 195, 186, 203, 202, 207, 207, 206, 202, 210, 206, 206, 207, 206, 206, 213, 207, 206, 213, 205, 210, 213, 212, 214, 207, 208, 202, 203, 202, 210, 207, 213, 210, 212, 210, 210, 210, 210, 210, 213, 210, 206, 202, 207, 207, 204, 203, 206, 205, 200, 203, 204, 204, 198, 207, 201, 209, 207, 207, 204, 207, 204, 207, 210, 201, 210, 202, 206, 206, 205, 205, 205, 204, 201, 205, 205, 205, 205, 210, 201, 207, 207, 207, 210, 203, 207, 203, 208, 210, 204, 204, 205, 209, 204, 204, 204, 209, 204, 209, 209, 198, 209, 210, 204, 204, 204, 210, 203, 209, 202, 206, 206, 205, 205, 206, 205, 203, 209, 205, 209, 204, 206, 212, 208, 217, 207, 205, 207, 205, 206, 201, 207, 210, 208, 202, 207, 207, 203, 199, 210, 206, 204, 209, 203, 207, 207, 204, 175, 122, 67, 53, 57, 45, 51, 52, 46, 48, 42, 38, 32, 35, 24, 31, 28, 23, 21, 22, 25, 18, 17, 19, 8, 21, 17, 14, 11, 12, 5, 18, 6, 5, 13, 7, 7, 7, 7, 9, 8, 6, 7, 8, 6, 9, 7, 7, 9, 8, 7, 10, 11, 9, 12, 8, 10, 10, 7, 9, 7, 9, 12, 10, 9, 9, 8, 9, 14, 16, 11, 14, 10, 6, 7, 10, 14, 8, 10, 8, 10, 7, 7, 88, 208, 313, 383, 403, 393, 329, 266, 244, 234, 242, 229, 221, 215, 212, 203, 199, 199, 195, 203, 200, 200, 199, 207, 208, 207, 207, 200, 204, 200, 208, 213, 213, 212, 216, 218, 221, 226, 221, 222, 221, 222, 230, 223, 227, 234, 227, 218, 219, 226, 224, 223, 227, 222, 227, 223, 228, 227, 227, 220, 227, 219, 224, 222, 223, 219, 219, 214, 211, 208, 203, 207, 203, 196, 188, 189, 186, 191, 186, 189, 191, 189, 196, 196, 196, 200, 199, 207, 209, 204, 200, 203, 207, 199, 206, 206, 206, 202, 203, 209, 203, 213, 202, 203, 214, 213, 206, 210, 209, 209, 207, 212, 210, 209, 209, 212, 217, 216, 210, 210, 218, 214, 206, 207, 205, 213, 206, 211, 202, 202, 199, 199, 190, 199, 188, 193, 192, 191, 187, 190, 192, 185, 194, 182, 186, 186, 189, 185, 193, 185, 185, 188, 184, 188, 188, 180, 187, 188, 187, 188, 180, 180, 180, 184, 190, 199, 212, 229, 234, 238, 224, 203, 203, 211, 211, 207, 207, 189, 148, 68, 44, 42, 30, 33, 29, 31, 20, 26, 22, 19, 18, 25, 17, 20, 16, 17, 16, 19, 22, 16, 11, 18, 17, 15, 17, 17, 13, 12],
)  # fmt: skip


@pytest.fixture
def soft(rig):
    """Every default, the closing speed cap included."""
    cfg = rig["config"]()
    cfg.left.close_speed_max = cfg.right.close_speed_max = LeftGripperTactileConfig().close_speed_max
    return make_step(cfg, legacy=False)


def test_gentle_defaults():
    cfg = LeftGripperTactileConfig()
    assert (cfg.contact_stop_limit, cfg.contact_stop_release, cfg.contact_stop_limit_max) == (
        250.0,
        187.5,
        600.0,
    )
    assert (cfg.contact_stop_tighten, cfg.contact_rise, cfg.close_speed_max) == (1.6, 60.0, 90.0)


@pytest.mark.parametrize("frames", [MANDARIN_CAP90, MANDARIN_CAP125], ids=["cap90", "cap125"])
def test_replay_mandarin_brakes_at_first_touch_and_stops_at_250(soft, frames):
    dt = 1 / 30
    soft("right", 0.3, 0.0, (8.0, 8.0), dt)  # open
    sent = [soft("right", pos, trig, (f1, f2), dt) for pos, trig, f1, f2 in frames]
    touch = next(i for i, f in enumerate(frames) if min(f[2:]) > 8 + 60)  # both pads 60 above open
    assert sent[touch] <= frames[touch][0] + 0.01  # brake on that frame
    assert all(c < 99.0 for c in sent[touch:])
    stop = next(i for i, f in enumerate(frames) if max(f[2:]) > 250)
    assert sent[stop] == frames[stop][0]  # the stop at 250
    arm = soft.arm("right")
    assert arm.stop.limit == 250.0 and arm.slow.regrips == 0  # nothing tightened the grip


def test_replay_gentle_block_lift_never_tightens(soft):
    pos, sent_rec, f1, f2 = (
        [v / 10 for v in GENTLE_LIFT[0]],
        [v / 10 for v in GENTLE_LIFT[1]],
        *GENTLE_LIFT[2:],
    )
    arm, holds = soft.arm("right"), []
    for p, cmd, a, b in zip(pos, sent_rec, f1, f2, strict=True):
        trigger = 99.0 if cmd >= p - 1.0 else cmd  # held or closing: the trigger was pulled
        soft("right", p, trigger, (float(a), float(b)), 1 / 30)
        assert arm.stop.limit == 250.0 and arm.slow.regrips == 0
        holds.append(arm.stop.hold is not None)
    first = holds.index(True)
    lift = holds[first : first + 28 * 30]  # 4.4-33 s: lifted and shaken
    assert sum(lift) / len(lift) > 0.95  # held at the stop the whole time, never let go into a re-grip


def test_replay_012437_collapse_tightens_to_400(rig):
    def keep_touch(c):
        c.left.touch_base = c.left.touch_xtalk_frac = 0.0  # see _handover_step

    cfg = rig["config"]()
    cfg.left.close_speed_max = LeftGripperTactileConfig().close_speed_max
    step, dt = make_step(cfg, legacy=False, then=keep_touch), 1 / 29.9
    arm, first = step.arm("left"), 186
    sent, limits = [], []
    for pos, f1, f2 in LEFT_012437_186_256:
        sent.append(step("left", pos, 99.0, (f1, f2), dt))
        limits.append(arm.stop.limit)
    k = lambda frame: frame - first  # noqa: E731
    assert limits[: k(210)] == [250.0] * k(210)
    assert sent[k(189)] == LEFT_012437_186_256[k(189)][0]  # 419: held at 250
    # Frame 212: the right gripper let go, the force fell to 94 / 70, below half of 250: re-grip, now 400
    assert limits[k(213)] == pytest.approx(400.0) and arm.slow.regrips == 1
    stop = next(i for i in range(k(213), len(sent)) if max(LEFT_012437_186_256[i][1:]) > 400)
    assert sent[stop] == LEFT_012437_186_256[stop][0]  # and the stop holds there


def test_tightens_at_most_to_600_and_starts_over_on_opening(soft):
    soft("left", 0.3, 0.0, (5.0, 5.0))
    limits = []
    for _ in range(3):
        soft("left", 50.0, 99.0, 900.0)  # held
        soft("left", 50.0, 99.0, 50.0)  # collapsed: re-grip
        soft("left", 50.0, 99.0, 900.0)  # firm again
        limits.append(soft.arm("left").stop.limit)
    assert limits == [pytest.approx(400.0), 600.0, 600.0]  # 250 x 1.6, then the maximum; 2 per grasp
    soft("left", 50.0, 0.0, 5.0)  # opened and let go
    soft("left", 0.3, 0.0, 5.0)
    assert soft.arm("left").stop.limit == 250.0
    assert soft.arm("left").stop.release == 187.5 and soft.arm("left").slow.regrip_below == 125.0


def test_contact_is_a_rise_above_what_the_pads_read_open(soft):
    soft("left", 0.3, 0.0, (100.0, 90.0))  # what a squeeze leaves for a few seconds
    assert soft("left", 30.0, 99.0, (110.0, 120.0)) > 30.0 + 1.0  # no contact: free
    assert soft("left", 31.0, 99.0, (170.0, 160.0)) <= 31.01  # both 60 above: brake


def test_replay_034007_one_pad_with_the_defaults(soft):
    dt, arm = 1 / 29.9, soft.arm("left")
    for frames, first, opening in ((LEFT_034007_182_300, 182, 275), (LEFT_034007_300_430, 300, 426)):
        both = None
        for i, (pos, cmd, f1, f2) in enumerate(frames):
            soft("left", pos, 99.0 if first + i < opening else cmd, (f1, f2), dt)
            if both is None and min(f1, f2) > 60:
                both = i
            if (
                both is None and first + i < opening
            ):  # one pad only (finger 2 up to 915): never held or slowed
                assert arm.stop.hold is None and arm.slow.target is None
        assert (first, both) in ((182, None), (300, 77))  # attempt 1 never touched with finger 1
