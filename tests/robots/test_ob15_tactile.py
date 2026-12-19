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

import json
import time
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
    ContactStop,
    LeftGripperTactileConfig,
    OB15TactileConfig,
    ob15_tactile_features,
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
    """Keys of an observation, minus gantry.vel, which the lift adds without declaring it."""
    return [k for k in robot.get_observation() if k != "gantry.vel"]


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
    obs = see(robot, rig, left=40.0, right=40.0, touch_left=(1200.0, 0.0), touch_right=(0.0, 300.0))
    assert (obs["left_tactile_f1.touch"], obs["left_tactile_f2.touch"]) == (1.0, 0.0)
    assert obs["right_tactile_f2.force"] == pytest.approx(300, abs=15)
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
    see(robot, rig, left=40.0, right=40.0, **{f"touch_{arm}": (1200.0, 0.0)})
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
    see(robot, rig, left=40.0, touch_left=(1200.0, 0.0))
    assert close_both(robot)[0] == 40.0
    see(robot, rig, left=39.0, touch_left=(900.0, 0.0))  # inside the band: the hold point stays
    assert close_both(robot)[0] == 40.0
    assert close_both(robot, 10.0)[0] == 10.0  # opening always passes
    see(robot, rig, left=39.0, touch_left=(700.0, 0.0))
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
    see(robot, rig, left=40.0, right=40.0, touch_left=(1200.0, 0.0), touch_right=(200.0, 0.0))
    assert close_both(robot) == (40.0, 90.0)
    rig["left"].dead = True
    time.sleep(0.2)
    caplog.clear()
    for _ in range(3):
        obs = see(robot, rig, left=40.0, right=40.0)
    assert set(returned(robot)) == set(robot.observation_features)
    assert all(v == 0.0 for k, v in obs.items() if k.startswith("left_tactile_"))
    assert obs["right_tactile_f1.force"] == pytest.approx(200, abs=15)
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
