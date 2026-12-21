"""eFlesh fingertip tactile sensing for the OB15 PincOpen gripper, with gripper-position
crosstalk correction.

Hardware: one QT Py RP2040 running the 10X eFlesh firmware streams both fingertips
(10 MLX90393 chips = 2 fingers x 5) as fixed 162-byte records: 10 x (t, x, y, z) float32
little-endian + b"\\r\\n", ~80 records/s.

Problem it solves: each fingertip's magnets reach the *other* fingertip's sensor board as
the gripper closes (measured 2026-12-16: ~0 in the open half, >25 from servo position
~1600, ~500-550 at full close - larger than a firm press). That interference depends only
on the gripper position, so it is removed with a lookup table made by
eFlesh/tools/gripper_drive_sweep.py (gripper_xtalk_table_<label>.npz: expected no-touch
x/y/z of every chip every 10 servo ticks).

    corrected = reading - baseline_open - (table(pos) - table(open))

baseline_open is each chip's reading at the open end with nothing touching. It is taken
at the first reading, or from the saved zero if the gripper does not start open (see
tools/tactile/save_baseline.py), and then re-zeroed automatically whenever the gripper is in the open
region (pos < rezero_below, where crosstalk is ~0) and that finger is not pressed - this
also removes slow drift and the small offsets seen when a pad shifts in its mount.

Output per gripper: 30 floats "tactile_f<finger>c<chip>.<x|y|z>" (finger 1 = chips 0-4 on
the STEMMA QT socket, finger 2 = chips 5-9 on the SDA/SCL pads), plus "tactile_f<f>.force"
(largest corrected |change| over that finger's chips) and "tactile_f<f>.touch" if enabled.

Raw readings (``OB15TactileConfig.record_raw``): every board's newest record at the moment the robot is
observed, exactly as sent (t = chip temperature in deg C, x/y/z in uT; no zero, no table, no smoothing), go
into the dataset under their own keys, outside observation.state:
    observation.tactile.<arm>       40 values "<arm>_raw_f<f>c<c>.<t|x|y|z>"
    observation.tactile.<arm>_sync  4 values: valid (0 = no reading, values are zeros), age_ms (record age
                                    at observe time), count (records since connect), gripper_ticks (the
                                    raw servo position the table was looked up at; -1 = unknown)
It is the same record the corrected values of that frame were computed from. Board, table and saved zero
are in the dataset's meta/info.json, under features[...]["info"].

``OB15Tactile`` runs one ``GripperTactile`` + ``ContactStop`` per arm for the robot classes; its
keys carry the arm name: "left_tactile_f1c0.x", "right_tactile_f2.force", ...

No LeRobot imports, so tools outside LeRobot (e.g. the arrow-key viewer) can use it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import struct
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

PER_FINGER = 5
AXES = ("x", "y", "z")
RAW_FIELDS = ("t", "x", "y", "z")  # one board record per chip, in the order sent
SYNC_FIELDS = ("valid", "age_ms", "count", "gripper_ticks")


@dataclass
class GripperTactileConfig:
    enabled: bool = False
    # QT Py RP2040 by serial number - never /dev/ttyACM*, the arm buses use those.
    port: str = "/dev/serial/by-id/usb-Adafruit_QT_Py_RP2040_DF63B83123410F2B-if00"
    num_mags: int = 10
    # Crosstalk table from eFlesh/tools/gripper_drive_sweep.py. Empty = no position
    # correction (re-zeroed readings only).
    table_path: str = str(Path.home() / "eFlesh/tools/gripper_xtalk_table_new_tips.npz")
    # Motor whose position the table is keyed on (the PincOpen gripper, servo ID 6).
    gripper_motor: str = "left_arm_gripper"
    # Servo Homing_Offset when the table was recorded. If LeRobot calibration writes a
    # different offset, Present_Position shifts by the difference; this undoes it.
    table_homing_offset: int | None = None  # None = use the value stored in the table file
    # Re-zero while the gripper is more open than this (raw servo ticks; crosstalk ~0 there).
    rezero_below: int = 1500
    rezero_rate: float = 0.05  # per observation; ~1 s time constant at 30 Hz
    # Don't re-zero a finger while it is pressed: corrected |change| above this = touch.
    touch_deadband: float = 40.0
    # ...unless its reading has been STEADY that long (open gripper): a pad that has
    # settled to a new rest shape after a squeeze sits still, a touch doesn't. Without
    # this the zero locked up once the offset passed touch_deadband (seen 2026-12-16: both
    # fingers stuck at ~110-140 for hours). steady_band = max per-chip wander allowed.
    steady_s: float = 1.5
    steady_band: float = 15.0
    # Only within this many ticks of the table's open end: further closed, a steady reading may be
    # an object being held.
    fully_open_ticks: int = 200
    # Saved zero (tools/tactile/save_baseline.py), one file per board: used when the gripper is not
    # open at connect. Empty = never use one.
    baseline_dir: str = str(Path.home() / "eFlesh/baselines")
    # Until a finger has been re-zeroed fully open, its zero can be off by this much (50-124 measured
    # 2026-12-20), so weaker touches are not reported. Also the level for "redo the setup" warnings.
    baseline_tolerance: float = 150.0
    add_force: bool = True  # also adds tactile_f<f>.force and tactile_f<f>.touch
    stale_timeout_s: float = 0.5
    # Touch threshold, position-dependent: the crosstalk correction leaves an error that
    # grows with the crosstalk it removes (empty-gripper cycles 2026-12-16: leftover up to
    # 26 / 53 / 98 where 112 / 271 / 661 was removed). A fixed 25 gave false touches near
    # full close, so: threshold = touch_base + touch_xtalk_frac * crosstalk removed
    # (~25 open, ~42 mid-stroke, ~66 at 3/4 closed, ~124 fully closed).
    touch_base: float = 25.0
    touch_xtalk_frac: float = 0.15
    # Contact stop: while either finger's corrected force is above the limit, commands that
    # would close the gripper further are replaced by its present position (opening is
    # always allowed). Needs enabled=True. Units = corrected magnetometer change
    # (150 ~ firm press; crosstalk is already removed, so closing on nothing reads ~0-50).
    contact_stop: bool = True  # active only when enabled=True
    # Gentle first, firmer on evidence (2026-12-21): the stop starts at contact_stop_limit (250 held a block
    # through a lift and shake, and a mandarin without visible flattening). Each re-grip after a collapse
    # (see contact_regrip_*) raises it by contact_stop_tighten, up to contact_stop_limit_max; opening and
    # letting go starts the next grasp at contact_stop_limit again. The release and the re-grip levels
    # scale with it. contact_stop_tighten = 1 keeps one fixed limit.
    contact_stop_limit: float = 250.0  # stop closing above this force
    contact_stop_release: float = 187.5  # closing allowed again once the force is below this
    contact_stop_tighten: float = 1.6
    contact_stop_limit_max: float = 600.0
    # One pad only (the weaker pad at most contact_slow_other_pad, or below contact_two_pad_ratio of the
    # stronger one): the arm is pushing one finger against the object, and the jaws must close on for the other
    # finger to reach it. In a handover the left gripper stopped at 29 % on one pad and took 3.7 s to grip
    # (2026-12-21). The stop then acts at contact_stop_one_pad_limit instead, and lets go in the same proportion
    # (1200 -> 900 with 600 / 450); slow closing does not start (see contact_slow_other_pad).
    contact_stop_one_pad_limit: float = 1200.0
    contact_two_pad_ratio: float = 0.25
    # Slow closing, part of the contact stop: once the force passes contact_slow_force, or after a stop,
    # the gripper closes at no more than contact_slow_speed (% of its range per second) until both pads
    # have felt nothing (below the touch threshold, or the weaker pad at most contact_slow_other_pad: one pad
    # pressed by the arm kept slow closing on to 82 % with nothing between the jaws, 2026-12-21) for
    # contact_slow_clear_s, or it is opened by
    # contact_slow_reopen %. Without it, an object that slipped or gave way after a stop let the
    # gripper slam shut (2026-12-20). Opening is never limited. contact_slow_speed = 0 turns it off.
    contact_slow_force: float = 150.0  # used only with contact_rise = 0
    # First contact = both pads more than contact_rise above what each read the last time the jaws were open
    # (within 5 % of the open end). A squeeze leaves 60-120 on the pads for a few seconds (2026-12-21), which a
    # fixed level would take for contact. 0 = the fixed contact_slow_force on the strongest pad, as before.
    contact_rise: float = 60.0
    # ...and only once the other pad also feels more than this. Real grips load both pads at once; the
    # other gripper's magnets passing close, or a brush, load one (2026-12-20). 0 = either pad is enough.
    contact_slow_other_pad: float = 60.0
    contact_slow_speed: float = 15.0
    contact_slow_reopen: float = 5.0
    contact_slow_clear_s: float = 0.2
    # Re-grip: when a contact stop lets go (force below contact_stop_release) with the trigger still closing,
    # and the force is below contact_regrip_below (None = half of contact_stop_limit), close at
    # contact_regrip_speed (% of the range per second) until both pads are firm again (contact_regrip_firm;
    # None = contact_stop_release), then brake and go on as slow closing. Both are levels for the first
    # limit and scale with it as it tightens. The block nearly dropped in a handover when
    # the other gripper let go and slow closing took 1.2 s to grip again (2026-12-21). It ends contact_regrip_travel
    # (% of the range) past the point the stop held, so an object that gives way is not crushed at speed (that
    # needed 12 % in the handover; the object that gave way on 2026-12-20 had already let the jaws 15 % further).
    # At most contact_regrip_max times per grasp; the count starts again once the gripper is opened.
    # contact_regrip_speed = 0 turns it off.
    contact_regrip_speed: float = 90.0
    contact_regrip_travel: float = 15.0
    contact_regrip_below: float | None = None
    contact_regrip_firm: float | None = None
    contact_regrip_max: int = 2
    # Closing never goes faster than this (% of the range per second; 125 = a full close in 0.8 s), also
    # without contact and with contact_stop off: at full speed (~170) the jaws went ~11 % past a contact
    # stop and the force reached 1687 with the limit at 600 (2026-12-20). Opening is not limited. 0 = off.
    # 90: the jaws coast ~4.5 % after braking instead of ~7.5 % at 125, so first contact with a mandarin
    # peaked at 282 instead of 623 (2026-12-21); a full close takes 1.1 s.
    close_speed_max: float = 90.0
    # Raw servo position grows as the PincOpen closes (941 open -> 2419 closed).
    closed_is_high_raw: bool = True


# Subclasses rather than default_factory(lambda: GripperTactileConfig(port=...)): when the CLI sets
# one nested field (--robot.tactile.right.port=...), the others come from the class defaults.
@dataclass
class LeftGripperTactileConfig(GripperTactileConfig):
    """Gripper 1, on the left arm (servo homing offset 477)."""

    enabled: bool = True  # only takes effect with OB15TactileConfig.enabled


@dataclass
class RightGripperTactileConfig(GripperTactileConfig):
    """Gripper 2, on the right arm (servo homing offset -1307)."""

    enabled: bool = True  # only takes effect with OB15TactileConfig.enabled
    port: str = "/dev/serial/by-id/usb-Adafruit_QT_Py_RP2040_DF63B831239D442D-if00"
    table_path: str = str(Path.home() / "eFlesh/tools/gripper_xtalk_table_gripper2.npz")
    gripper_motor: str = "right_arm_gripper"


@dataclass
class OB15TactileConfig:
    """Fingertip sensing for both grippers. Robot and client take the same flags and must agree."""

    # Off by default: enabling it adds values to observation.state (existing datasets / trained
    # policies won't match) and lets the contact stop limit closing commands.
    enabled: bool = False
    # What goes into the observation, per gripper. The contact stop works the same either way.
    #   "all"   - 34 values: x/y/z of all 10 chips, plus force and touch of both fingers
    #   "force" - 4 values: force and touch of both fingers (fits policies with a small state)
    features: str = "all"
    # Also store each board's raw readings in the dataset, under observation.tactile.<arm> and
    # observation.tactile.<arm>_sync (see the module docstring). observation.state is not changed.
    record_raw: bool = True
    left: LeftGripperTactileConfig = field(default_factory=LeftGripperTactileConfig)
    right: RightGripperTactileConfig = field(default_factory=RightGripperTactileConfig)

    def __post_init__(self):
        if self.features not in ("all", "force"):
            raise ValueError(f"tactile.features must be 'all' or 'force', got {self.features!r}")
        if self.features == "force" and not all(cfg.add_force for cfg in self.arms().values()):
            raise ValueError("tactile.features='force' needs add_force=true on every gripper in use")

    def arms(self) -> dict[str, GripperTactileConfig]:
        """The grippers in use, in feature order. Empty when disabled."""
        if not self.enabled:
            return {}
        return {name: cfg for name, cfg in (("left", self.left), ("right", self.right)) if cfg.enabled}


class ContactStop:
    """Contact stop with a hold band. Above `limit` closing stops and the position is held;
    closing is allowed again only once the force is below `release`. Opening always passes.

    The hold point stays fixed while the force is inside the band (following the present
    position there would slowly loosen the grip); above `limit` it can only move more open."""

    def __init__(self, limit: float, release: float, closed_is_high: bool = True):
        if release > limit:
            raise ValueError(f"contact stop release ({release}) must not exceed the limit ({limit})")
        self.limit, self.release, self.closed_is_high = limit, release, closed_is_high
        self.hold: float | None = None

    def update(self, goal: float, present: float, force: float) -> tuple[float, bool]:
        """Returns (goal to send, stopped)."""
        more_open = min if self.closed_is_high else max
        if force > self.limit:
            self.hold = present if self.hold is None else more_open(self.hold, present)
        elif force < self.release:
            self.hold = None
        if self.hold is None:
            return goal, False
        closing = goal > self.hold if self.closed_is_high else goal < self.hold
        return (self.hold, True) if closing else (goal, False)


class SlowClose:
    """Limits closing speed from first contact until contact is lost or the gripper is opened. Works on
    the LeRobot position (0-100); ``sign`` is +1 if a larger value is more closed, else -1."""

    MAX_LEAD = 15.0  # the target never runs further ahead of the jaws, so they can't jump if an object goes
    MAX_DT = 0.1  # a stalled control loop must not add up to one big step

    def __init__(
        self,
        force: float,
        speed: float,
        reopen: float,
        clear_s: float = 0.2,
        sign: int = 1,
        regrip_speed: float = 0.0,
        regrip_below: float = 0.0,
        regrip_firm: float = 0.0,
        regrip_max: int = 0,
        regrip_travel: float = 15.0,
    ):
        self.force, self.speed, self.reopen, self.clear_s, self.sign = force, speed, reopen, clear_s, sign
        self.regrip_speed, self.regrip_below, self.regrip_firm = regrip_speed, regrip_below, regrip_firm
        self.regrip_max, self.regrip_travel = regrip_max, regrip_travel
        self._hold_at = 0.0  # where the last contact stop held
        self.regrip = False  # closing at regrip_speed now
        self.regrips = 0  # re-grips in this grasp
        self._armed = False  # a contact stop let go: a re-grip may start
        self.target: float | None = None  # most closed position allowed now; None = not limiting
        self._furthest = 0.0  # most closed position of the jaws while limiting
        self._clear_since: float | None = None
        self._t = 0.0

    def update(
        self,
        goal: float,
        present: float,
        force: float | None,
        held: float | None,
        now: float,
        no_touch: bool = False,
        released: bool = False,
        strongest: float | None = None,
        contact: bool | None = None,
    ) -> float:
        """Goal to send. ``force`` None = unknown; ``held`` = position held by the contact stop, if any;
        ``no_touch`` = there is nothing to grip (both pads feel nothing, or only one pad does; never True for a
        missing reading); ``released`` =
        the contact stop has just let go; ``strongest`` = the strongest pad's force (``force`` counts only
        when both pads feel it), default ``force``; ``contact`` = first contact, default ``force`` above
        ``self.force``."""
        if self.speed <= 0:
            return goal if held is None else held
        g, p = self.sign * goal, self.sign * present
        dt, self._t = min(max(now - self._t, 0.0), self.MAX_DT), now
        open_end = 0.0 if self.sign > 0 else -100.0
        if contact is None:
            contact = force is not None and force > self.force
        self._furthest = p if self.target is None else max(self._furthest, p)
        if not no_touch or contact or held is not None:
            self._clear_since = None
        elif self._clear_since is None:
            self._clear_since = now
        if held is not None:
            self.target = self._hold_at = self.sign * held
            self.regrip = self._armed = False
            return held
        self._armed |= released and self.regrip_speed > 0
        closing = g > p + 0.5  # the trigger asks for more than where the jaws are
        strongest = force if strongest is None else strongest
        collapsed = strongest is not None and strongest < self.regrip_below
        if self._armed and self.target is not None and closing and collapsed:
            self._armed = False
            if self.regrips < self.regrip_max:
                self.regrip, self.regrips = True, self.regrips + 1
        if self.regrip and (force is None or not closing):
            self.regrip = False  # blind, or the trigger no longer closes: slow closing as before
        elif self.regrip and (force >= self.regrip_firm or p >= self._hold_at + self.regrip_travel):
            self.regrip = False
            self.target, dt = p, 0.0  # firm again, or far enough: brake, as at first contact
        if contact and self.target is None:
            self.target, dt = p, 0.0  # brake
        elif not contact and (g < self._furthest - self.reopen or g < open_end + self.reopen):
            self.target = None  # opened and let go, or the trigger is released with the jaws already open
        elif not self.regrip and self._clear_since is not None and now - self._clear_since >= self.clear_s:
            self.target = None  # nothing there any more
        if self.target is None:
            self.regrip = self._armed = False
            self.regrips = 0
            return goal
        speed = self.regrip_speed if self.regrip else self.speed
        # Never behind the jaws: momentum carries them past the braking point, and pulling them back
        # took them off a lightly touched object (2026-12-20).
        self.target = min(max(self.target, p) + speed * dt, p + self.MAX_LEAD, max(g, p))
        return self.sign * min(g, self.target)


class CloseSpeedCap:
    """Limits how fast the closing command may advance. Same position units and ``sign`` as SlowClose."""

    def __init__(self, speed: float, sign: int = 1):
        self.speed, self.sign = speed, sign
        self._last: float | None = None  # last command sent
        self._t = 0.0

    def update(self, goal: float, present: float | None, now: float) -> float:
        g = self.sign * goal
        dt, self._t = min(max(now - self._t, 0.0), SlowClose.MAX_DT), now
        # Start from the last command, or from the jaws if they are further closed (never pull them back).
        known = [x for x in (self._last, None if present is None else self.sign * present) if x is not None]
        if self.speed > 0 and known:
            if self._last is None:
                dt = 0.0  # first command: no time has passed yet
            g = min(g, max(known) + self.speed * dt)
        self._last = g
        return self.sign * g


def board_id(port: str) -> str | None:
    """Serial number of the board on ``port``, also when the port is a udev name or /dev/ttyACM*."""
    names = [port]
    with contextlib.suppress(OSError):
        real = os.path.realpath(port)
        names += [str(q) for q in Path("/dev/serial/by-id").iterdir() if os.path.realpath(q) == real]
    for name in names:
        if m := re.search(r"_([0-9A-Za-z]+)-if\d+$", name):
            return m.group(1)
    return None


def tactile_feature_names(num_mags: int = 10, add_force: bool = True, prefix: str = "") -> list[str]:
    names = []
    for k in range(num_mags):
        f, c = k // PER_FINGER + 1, k % PER_FINGER
        names += [f"tactile_f{f}c{c}.{a}" for a in AXES]
    if add_force:
        names += [f"tactile_f{f + 1}.force" for f in range(num_mags // PER_FINGER)]
        names += [f"tactile_f{f + 1}.touch" for f in range(num_mags // PER_FINGER)]
    return [prefix + n for n in names]


def raw_feature_names(num_mags: int = 10, prefix: str = "") -> list[str]:
    return [
        f"{prefix}raw_f{k // PER_FINGER + 1}c{k % PER_FINGER}.{a}"
        for k in range(num_mags)
        for a in RAW_FIELDS
    ]


def raw_sync_names(prefix: str = "") -> list[str]:
    return [f"{prefix}raw.{a}" for a in SYNC_FIELDS]


def ob15_tactile_features(config: OB15TactileConfig) -> dict[str, type]:
    """Observation features of every gripper in use. The robot and the client both use this."""
    names: list[str] = []
    for arm, cfg in config.arms().items():
        names += tactile_feature_names(cfg.num_mags, cfg.add_force, prefix=f"{arm}_")
    if config.features == "force":
        names = [n for n in names if n.endswith((".force", ".touch"))]
    return dict.fromkeys(names, float)


class CrosstalkTable:
    """Expected no-touch reading of every chip vs raw gripper servo position."""

    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=False)
        self.pos = np.asarray(z["pos"], dtype=float)  # (P,)
        self.B = np.asarray(z["B"], dtype=float)  # (P, N, 3)
        self.homing_offset = int(z["homing_offset"]) if "homing_offset" in z.files else None
        self.open_pos = float(self.pos[0])
        self.path = str(path)
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def delta(self, pos: float) -> np.ndarray:
        """table(pos) - table(open): the crosstalk expected at this position. (N, 3)"""
        p = float(np.clip(pos, self.pos[0], self.pos[-1]))
        i = int(np.searchsorted(self.pos, p))
        if i <= 0:
            row = self.B[0]
        else:
            w = (p - self.pos[i - 1]) / (self.pos[i] - self.pos[i - 1])
            row = (1 - w) * self.B[i - 1] + w * self.B[i]
        return row - self.B[0]


class GripperTactile:
    def __init__(self, config: GripperTactileConfig):
        self.cfg = config
        self.n = config.num_mags
        self._rec_len = self.n * 16 + 2
        self._fmt = f"<{self.n * 4}f"
        self.table = CrosstalkTable(config.table_path) if config.table_path else None
        if self.table is not None and self.table.B.shape[1:] != (self.n, 3):
            raise ValueError(
                f"crosstalk table {config.table_path} is for {self.table.B.shape[1]} chips, expected {self.n}"
            )
        self._serial = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None  # (N, 3)
        self._latest_full: np.ndarray | None = None  # (N, 4): t, x, y, z as sent
        self._latest_t = 0.0
        self.samples = 0  # records accepted since connect
        self.last_snapshot: tuple[np.ndarray, float, int] | None = None  # the record of the last observation
        self.baseline: np.ndarray | None = None  # (N, 3), open & untouched
        self.records = 0
        self.bad_records = 0
        # Frozen-chip guard: a chip that drops out of burst mode repeats its last reading
        # exactly (seen 2026-12-16). Its corrected output is forced to 0 so it can't fake a
        # force (subtracting the expected crosstalk from a frozen value looks like a press).
        self._last_vals: np.ndarray | None = None
        self._same_since = np.full(self.n, np.inf)
        self.frozen = np.zeros(self.n, dtype=bool)
        self.frozen_after_s = 0.5
        self._smooth: np.ndarray | None = None  # slow average of raw, per chip (steadiness test)
        self._steady_since = np.full(config.num_mags // PER_FINGER, np.inf)
        self.saved_baseline: np.ndarray | None = None  # (N, 3), loaded at connect
        # False from a start that was not open until that finger has been re-zeroed fully open
        self.zero_verified = np.ones(config.num_mags // PER_FINGER, dtype=bool)

    # ---------------------------------------------------------------- connection
    @property
    def is_connected(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def connect(self, wait_s: float = 2.0) -> None:
        import serial  # pyserial

        # Start clean, so a reconnect can't pass on old data or keep an old zero.
        self._latest = self._latest_full = self.baseline = self._smooth = self._last_vals = None
        self.last_snapshot, self.samples = None, 0
        self._same_since[:] = np.inf
        self._steady_since[:] = np.inf
        self.frozen[:] = False
        self.zero_verified[:] = True
        self.saved_baseline = self._load_baseline()
        try:
            self._serial = serial.Serial(self.cfg.port, 115200, timeout=0.1)
        except (serial.SerialException, OSError) as e:
            raise ConnectionError(
                f"eFlesh board for {self.cfg.gripper_motor} not available on {self.cfg.port} "
                f"(unplugged, or in use by another program?): {e}"
            ) from e
        self._serial.reset_input_buffer()
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, name="eflesh_reader", daemon=True)
        self._thread.start()
        t0 = time.time()
        while self._latest is None and time.time() - t0 < wait_s:
            time.sleep(0.01)
        if self._latest is None:
            self.disconnect()
            raise ConnectionError(
                f"no eFlesh records on {self.cfg.port} within {wait_s}s (flashed with the 10X firmware? "
                "another program using the port?)"
            )
        for f in range(self.n // PER_FINGER):  # an undetected fingertip streams exact zeros
            if not self._latest[f * PER_FINGER : (f + 1) * PER_FINGER].any():
                self.disconnect()
                raise ConnectionError(
                    f"finger {f + 1} on {self.cfg.port} ({self.cfg.gripper_motor}) was not detected by the board. "
                    "Check its cable, then press RESET once on the QT Py (it only looks for fingertips at start-up)."
                )
        self._check_polarity()
        if self.table is not None:
            logger.info(
                f"eFlesh tactile: {self.n} chips on {self.cfg.port}, crosstalk table {self.table.path}"
            )
        else:
            logger.warning(
                "eFlesh tactile: no crosstalk table - readings are NOT corrected for gripper position"
            )

    # ---------------------------------------------------------------- saved zero
    def baseline_path(self) -> Path | None:
        board = board_id(self.cfg.port)
        return Path(self.cfg.baseline_dir) / f"{board}.json" if board and self.cfg.baseline_dir else None

    def _load_baseline(self) -> np.ndarray | None:
        """The saved zero, or None with the reason logged."""
        if not self.cfg.baseline_dir:
            return None
        path, why = self.baseline_path(), None
        if path is None:
            why = f"cannot tell which board is on {self.cfg.port}"
        elif not path.is_file():
            why = f"{path} does not exist"
        else:
            try:
                d = json.loads(path.read_text())
                base = np.asarray(d["baseline"], dtype=float)
                if base.shape != (self.n, 3) or not np.isfinite(base).all():
                    why = f"{path} is damaged"
                elif d["table_sha256"] != (self.table.sha256 if self.table else None):
                    why = f"{path} was made with another interference table"
                else:
                    logger.info(f"eFlesh {self.cfg.gripper_motor}: saved zero from {d['saved_at']} loaded")
                    return base
            except (OSError, ValueError, KeyError, TypeError) as e:
                why = f"{path} is damaged ({e!r})"
        logger.warning(
            f"eFlesh {self.cfg.gripper_motor}: no saved zero ({why}). Start with the gripper open and empty, or "
            "run tools/tactile/save_baseline.py once."
        )
        return None

    def save_baseline(self, baseline: np.ndarray) -> Path:
        """Store the open, untouched reading of this board. The previous file is kept as .prev."""
        path = self.baseline_path()
        if path is None:
            raise ValueError(f"cannot tell which board is on {self.cfg.port}; use its /dev/serial/by-id path")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "board": board_id(self.cfg.port),
            "gripper_motor": self.cfg.gripper_motor,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "table": self.table.path if self.table else None,
            "table_sha256": self.table.sha256 if self.table else None,
            "baseline": np.round(np.asarray(baseline, dtype=float), 2).tolist(),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        if path.is_file():
            os.replace(path, path.with_suffix(".prev"))
        os.replace(tmp, path)
        return path

    def _fully_open(self, pos: float | None) -> bool:
        if pos is None:
            return False
        if self.table is None:
            return pos < self.cfg.rezero_below
        return pos < self.table.open_pos + self.cfg.fully_open_ticks

    def _first_zero(self, reading: np.ndarray, pos: float | None) -> None:
        """Set the zero from the first reading (interference already removed) or from the saved one."""
        name, tol = f"eFlesh {self.cfg.gripper_motor}", self.cfg.baseline_tolerance
        self.baseline = reading
        if self.saved_baseline is None or pos is None:
            if pos is None or pos >= self.cfg.rezero_below:
                logger.warning(
                    f"{name}: zeroed with the gripper not open (position {pos}); if it is "
                    "holding something, forces are wrong until it has been fully open for a moment"
                )
            return
        off = np.linalg.norm(reading - self.saved_baseline, axis=1).max()
        if self._fully_open(pos) and off <= tol:
            return  # open and close to the saved zero: the reading now is the more accurate one
        self.baseline = self.saved_baseline.copy()
        self.zero_verified[:] = False
        logger.warning(
            f"{name}: started at position {pos:.0f} with the saved zero (readings differ from it by up to {off:.0f}). "
            f"Touches weaker than {tol:.0f} are not reported until the gripper has been fully open for about 3 s."
        )
        if off > tol:
            logger.warning(
                f"{name}: that is more than {tol:.0f}. Normal if it is holding something; if it is empty, redo the "
                "setup with tools/tactile/save_baseline.py"
            )

    def _check_polarity(self) -> None:
        """Catch a table that belongs to another gripper: the magnets sit at z = +-3000..3800, far more
        than any touch or crosstalk changes, so each finger's sign identifies which way they face."""
        if self.table is None:
            return
        for f in range(self.n // PER_FINGER):
            sl = slice(f * PER_FINGER, (f + 1) * PER_FINGER)
            now, ref = float(np.median(self._latest[sl, 2])), float(np.median(self.table.B[0][sl, 2]))
            if abs(ref) > 1000 and abs(now) > 1000 and now * ref < 0:
                self.disconnect()
                raise ValueError(
                    f"finger {f + 1} on {self.cfg.port} has its magnets facing the other way than in "
                    f"{self.table.path} (z {now:.0f}, table {ref:.0f}): board and table belong to different "
                    "grippers, or the fingertips were changed and the table must be re-recorded."
                )

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._serial is not None:
            with contextlib.suppress(Exception):
                self._serial.close()
        self._thread = self._serial = None

    def _reader(self) -> None:
        buf = b""
        while not self._stop.is_set():
            try:
                buf += self._serial.read(max(self._serial.in_waiting, 1))
            except Exception as e:  # unplugged
                logger.error(f"eFlesh serial read failed: {e}")
                return
            self._parse(buf_holder := [buf])
            buf = buf_holder[0]

    def _parse(self, holder: list) -> None:
        """Consume complete records from holder[0]; keep the newest valid one."""
        buf = holder[0]
        latest = None
        while True:
            end = buf.find(b"\r\n", self._rec_len - 2)
            if end < 0:
                break
            if end == self._rec_len - 2:
                latest = buf[: self._rec_len - 2]
                self.records += 1
            else:
                self.bad_records += 1  # partial / misaligned record: drop it, resync
            buf = buf[end + 2 :]
        if len(buf) > 4 * self._rec_len:
            buf = buf[-self._rec_len :]
        holder[0] = buf
        if latest is not None:
            full = np.array(struct.unpack(self._fmt, latest), dtype=float).reshape(self.n, 4)
            v = full[:, 1:]
            if np.all(np.isfinite(v)) and np.abs(v).max() < 1e5:
                with self._lock:
                    self._update_frozen(v)
                    self._latest, self._latest_full, self._latest_t = v, full, time.time()
                    self.samples += 1
            else:
                self.bad_records += 1

    # ---------------------------------------------------------------- data
    def _update_frozen(self, v: np.ndarray) -> None:
        now = time.time()
        if self._last_vals is not None:
            same = np.all(v == self._last_vals, axis=1)
            self._same_since = np.where(same, np.minimum(self._same_since, now), np.inf)
            frozen = now - self._same_since > self.frozen_after_s
            for k in np.flatnonzero(frozen & ~self.frozen):
                logger.warning(
                    f"eFlesh chip {k} (finger {k // PER_FINGER + 1}) frozen - output zeroed "
                    "(reflash/power-cycle the QT Py if it persists)"
                )
            for k in np.flatnonzero(~frozen & self.frozen):
                logger.info(f"eFlesh chip {k} live again")
            self.frozen = frozen
        self._last_vals = v

    def raw(self) -> np.ndarray:
        """Newest raw reading (N, 3) in sensor units."""
        return self.snapshot()[0][:, 1:].copy()

    def snapshot(self) -> tuple[np.ndarray, float, int]:
        """Newest record as sent (N, 4: t, x, y, z), when it arrived (time.time()) and its number."""
        with self._lock:
            if self._latest_full is None:
                raise ConnectionError("no eFlesh data yet")
            age = time.time() - self._latest_t
            if age > self.cfg.stale_timeout_s:
                raise TimeoutError(f"eFlesh data stale ({age:.2f}s old)")
            return self._latest_full.copy(), self._latest_t, self.samples

    def table_pos(self, raw_pos: float, homing_offset: int | None = None) -> float:
        """Convert a raw Present_Position read now into the table's position frame."""
        ref_off = self.cfg.table_homing_offset
        if ref_off is None and self.table is not None:
            ref_off = self.table.homing_offset
        if homing_offset is None or ref_off is None:
            return float(raw_pos)
        # Present_Position = encoder - Homing_Offset (Feetech), so moving between offsets:
        return float(raw_pos) + (homing_offset - ref_off)

    def expected_crosstalk(self, pos: float | None) -> np.ndarray:
        if self.table is None or pos is None:
            return np.zeros((self.n, 3))
        return self.table.delta(pos)

    def touch_threshold(self, raw_pos: float | None, homing_offset: int | None = None) -> np.ndarray:
        """Per-finger touch threshold at this gripper position (raw servo ticks)."""
        nf = self.n // PER_FINGER
        if raw_pos is None:
            # Position unknown: assume the worst case (fully closed) rather than false touches.
            xt = (
                np.abs(self.table.B - self.table.B[0]).max(0)
                if self.table is not None
                else np.zeros((self.n, 3))
            )
        else:
            xt = self.expected_crosstalk(self.table_pos(raw_pos, homing_offset))
        removed = np.linalg.norm(xt, axis=1).reshape(nf, PER_FINGER).max(1)
        return self.cfg.touch_base + self.cfg.touch_xtalk_frac * removed

    def corrected(
        self, raw_pos: float | None, homing_offset: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """(corrected (N,3), raw (N,3)) for the current gripper position (raw servo ticks).
        raw_pos None = position unknown: no crosstalk correction, no re-zeroing."""
        self.last_snapshot = snap = self.snapshot()
        b = snap[0][:, 1:].copy()
        pos = None if raw_pos is None else self.table_pos(raw_pos, homing_offset)
        xt = self.expected_crosstalk(pos)
        if self.baseline is None:
            self._first_zero(b - xt, pos)
        out = b - self.baseline - xt
        out[self.frozen] = 0.0
        now = self._latest_t
        if self._smooth is None:
            self._smooth = b.copy()
        wander = np.linalg.norm(b - self._smooth, axis=1).reshape(-1, PER_FINGER).max(1)
        self._smooth += 0.1 * (b - self._smooth)
        still = wander < self.cfg.steady_band
        self._steady_since = np.where(still, np.minimum(self._steady_since, now), np.inf)
        steady = now - self._steady_since > self.cfg.steady_s
        if pos is not None and pos < self.cfg.rezero_below:
            per_finger = np.linalg.norm(out, axis=1).reshape(-1, PER_FINGER).max(1)
            fully_open = self._fully_open(pos)
            for f, m in enumerate(per_finger):
                settled = steady[f] and fully_open
                sl = slice(f * PER_FINGER, (f + 1) * PER_FINGER)
                if settled and not self.zero_verified[f]:
                    self._verify_zero(f, self._smooth[sl] - xt[sl])
                elif m < self.cfg.touch_deadband or settled:  # untouched, or settled: track zero
                    self.baseline[sl] += self.cfg.rezero_rate * (b[sl] - xt[sl] - self.baseline[sl])
        return out, b

    def _verify_zero(self, f: int, zero: np.ndarray) -> None:
        """First time fully open and still after a start on the saved zero: take the real one."""
        sl = slice(f * PER_FINGER, (f + 1) * PER_FINGER)
        off = np.linalg.norm(zero - self.saved_baseline[sl], axis=1).max()
        self.baseline[sl] = zero
        self.zero_verified[f] = True
        msg = f"eFlesh {self.cfg.gripper_motor} finger {f + 1}: zeroed fully open, {off:.0f} from the saved zero"
        if off > self.cfg.baseline_tolerance:
            logger.warning(msg + ". That is a lot: redo the setup with tools/tactile/save_baseline.py")
        else:
            logger.info(msg)

    def _peek(self, raw_pos: float | None, homing_offset: int | None) -> np.ndarray:
        """Corrected |change| per chip right now, without updating the baseline."""
        b = self.raw()
        pos = None if raw_pos is None else self.table_pos(raw_pos, homing_offset)
        out = b - self.baseline - self.expected_crosstalk(pos)
        out[self.frozen] = 0.0
        return np.linalg.norm(out, axis=1)

    def peek_fingers(self, raw_pos: float | None, homing_offset: int | None = None) -> np.ndarray:
        """Largest corrected |change| per finger right now, without updating the baseline.
        Zeros before the first observation."""
        if self.baseline is None:
            return np.zeros(self.n // PER_FINGER)
        return self._peek(raw_pos, homing_offset).reshape(-1, PER_FINGER).max(1)

    def peek_force(self, raw_pos: float | None, homing_offset: int | None = None) -> float:
        """Largest corrected |change| over both fingers right now (for the contact stop)."""
        return float(self.peek_fingers(raw_pos, homing_offset).max())

    def peek_no_touch(self, raw_pos: float | None, homing_offset: int | None = None) -> bool:
        """True only if both pads are known to feel nothing. Uses the normal touch threshold even while
        the zero is unverified, so a weak real touch then counts as touch. A frozen chip is unknown."""
        if self.baseline is None or raw_pos is None or self.frozen.any():
            return False
        per_finger = self._peek(raw_pos, homing_offset).reshape(-1, PER_FINGER).max(1)
        return bool((per_finger < self.touch_threshold(raw_pos, homing_offset)).all())

    def rezero(self, raw_pos: float | None = None, homing_offset: int | None = None) -> None:
        b = self.raw()
        pos = None if raw_pos is None else self.table_pos(raw_pos, homing_offset)
        self.baseline = b - self.expected_crosstalk(pos)
        self.zero_verified[:] = True

    def observation(self, raw_pos: float | None, homing_offset: int | None = None) -> dict[str, float]:
        out, _ = self.corrected(raw_pos, homing_offset)
        names = tactile_feature_names(self.n, add_force=False)
        obs = dict(zip(names, (float(v) for v in out.reshape(-1)), strict=True))
        if self.cfg.add_force:
            mags = np.linalg.norm(out, axis=1).reshape(-1, PER_FINGER).max(1)
            thr = self.touch_threshold(raw_pos, homing_offset)
            thr = np.where(self.zero_verified, thr, np.maximum(thr, self.cfg.baseline_tolerance))
            for f, m in enumerate(mags):
                obs[f"tactile_f{f + 1}.force"] = float(m)
            for f, m in enumerate(mags):  # same order as tactile_feature_names
                obs[f"tactile_f{f + 1}.touch"] = float(m > thr[f])
        return obs


class _Arm:
    """One gripper: its sensor, contact stop and last seen position."""

    def __init__(self, name: str, cfg: GripperTactileConfig):
        self.name, self.cfg = name, cfg
        self.key = f"{cfg.gripper_motor}.pos"
        self.prefix = f"{name}_"
        self.sensor = GripperTactile(cfg)
        self.reset()

    def reset(self) -> None:
        self.stop = ContactStop(
            self.cfg.contact_stop_limit, self.cfg.contact_stop_release, self.cfg.closed_is_high_raw
        )
        self.norm_last: float | None = None  # gripper position of the latest observation, LeRobot units
        self.hold_norm: float | None = None  # position held by the contact stop, LeRobot units
        release = self.cfg.contact_stop_release
        self.open_pads: np.ndarray | None = None  # what each pad read the last time the jaws were open
        self.tightened = 0  # times the limit was raised in this grasp
        self.slow = SlowClose(
            self.cfg.contact_slow_force,
            self.cfg.contact_slow_speed,
            self.cfg.contact_slow_reopen,
            self.cfg.contact_slow_clear_s,
            regrip_speed=self.cfg.contact_regrip_speed,
            regrip_below=self._first(self.cfg.contact_regrip_below, self.cfg.contact_stop_limit / 2),
            regrip_firm=self._first(self.cfg.contact_regrip_firm, release),
            regrip_max=self.cfg.contact_regrip_max,
            regrip_travel=self.cfg.contact_regrip_travel,
        )
        self.cap = CloseSpeedCap(self.cfg.close_speed_max)
        self.stopping = False
        self.failing = False

    @staticmethod
    def _first(value: float | None, default: float) -> float:
        return default if value is None else value

    def set_tightened(self, n: int) -> None:
        """Contact stop limit, release and re-grip levels for the n-th tightening of this grasp."""
        cfg = self.cfg
        limit = min(cfg.contact_stop_limit * cfg.contact_stop_tighten**n, cfg.contact_stop_limit_max)
        scale = max(limit, cfg.contact_stop_limit) / cfg.contact_stop_limit
        self.tightened = n
        self.stop.limit = cfg.contact_stop_limit * scale
        self.stop.release = cfg.contact_stop_release * scale
        self.slow.regrip_below = self._first(cfg.contact_regrip_below, cfg.contact_stop_limit / 2) * scale
        self.slow.regrip_firm = self._first(cfg.contact_regrip_firm, cfg.contact_stop_release) * scale


class OB15Tactile:
    """The fingertip sensors and contact stops of every gripper in use.

    ``calibration`` is passed on each call because the robot replaces its dict when it calibrates.
    """

    _clock = staticmethod(time.monotonic)

    def __init__(self, config: OB15TactileConfig):
        self._arms = [_Arm(name, cfg) for name, cfg in config.arms().items()]
        self._features = ob15_tactile_features(config)
        self.record_raw = config.record_raw
        for what, values in (
            ("port", [a.cfg.port for a in self._arms]),
            ("gripper_motor", [a.cfg.gripper_motor for a in self._arms]),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"tactile.left and tactile.right use the same {what}: {values[0]}")

    def connect(self, calibration: Mapping[str, Any]) -> None:
        """Open every board, or none: on any failure the ones already open are closed again."""
        try:
            for arm in self._arms:
                arm.reset()
                self._check_table_fits(arm, calibration)
                arm.sensor.connect()
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        for arm in self._arms:
            arm.sensor.disconnect()

    @staticmethod
    def _check_table_fits(arm: _Arm, calibration: Mapping[str, Any]) -> None:
        """The servo's open end, moved into the table's frame, must be where the table starts."""
        cal = calibration.get(arm.cfg.gripper_motor)
        if cal is None or arm.sensor.table is None:
            return
        open_raw = cal.range_min if arm.cfg.closed_is_high_raw else cal.range_max
        open_tab = arm.sensor.table_pos(open_raw, cal.homing_offset)
        if abs(open_tab - arm.sensor.table.open_pos) > 300:
            raise ValueError(
                f"tactile.{arm.name}: {arm.sensor.table.path} does not fit {arm.cfg.gripper_motor} (the gripper opens "
                f"at {open_tab:.0f} in the table's frame, the table starts at {arm.sensor.table.open_pos:.0f}). "
                "Is it the other gripper's table, or was the servo re-mounted or calibrated not fully open?"
            )

    @staticmethod
    def _raw_position(arm: _Arm, norm_value: float, calibration: Mapping[str, Any]) -> tuple[float, int]:
        """Undo LeRobot's RANGE_0_100 -> (raw servo ticks, homing offset); the table is keyed on raw ticks."""
        cal = calibration[arm.cfg.gripper_motor]
        frac = float(norm_value) / 100.0
        if cal.drive_mode:
            frac = 1.0 - frac
        return cal.range_min + frac * (cal.range_max - cal.range_min), cal.homing_offset

    def observation(self, obs: Mapping[str, Any], calibration: Mapping[str, Any]) -> dict[str, float]:
        """Tactile values for the robot observation ``obs``. Always every declared key: a sensor that
        fails mid-session gives zeros and one warning, so the state keeps its size."""
        out: dict[str, float] = {}
        raw: dict[str, float] = {}
        for arm in self._arms:
            raw_pos, homing = None, None
            arm.norm_last = obs.get(arm.key)
            try:
                raw_pos, homing = self._raw_position(arm, obs[arm.key], calibration)
            except (KeyError, TypeError, ValueError) as e:
                logger.debug(
                    f"tactile.{arm.name}: gripper position unavailable ({e!r}); crosstalk not corrected"
                )
            try:
                values = arm.sensor.observation(raw_pos, homing)
                ok = True
                if arm.failing:
                    logger.warning(f"tactile.{arm.name}: readings are back")
                arm.failing = False
            except Exception as e:
                if not arm.failing:
                    logger.error(
                        f"tactile.{arm.name}: no readings, sending zeros and contact stop is blind: {e}"
                    )
                arm.failing = True
                values = dict.fromkeys(tactile_feature_names(arm.cfg.num_mags, arm.cfg.add_force), 0.0)
                ok = False
            out.update({arm.prefix + k: v for k, v in values.items()})
            if self.record_raw:
                raw.update(self._raw_values(arm, ok, raw_pos))
        return {**{k: out[k] for k in self._features}, **raw}

    @staticmethod
    def _raw_values(arm: _Arm, ok: bool, raw_pos: float | None) -> dict[str, float]:
        """The record this observation used, as sent, and when it arrived. Zeros (valid 0) without one."""
        sensor, n = arm.sensor, arm.cfg.num_mags
        snap = sensor.last_snapshot if ok else None
        values = snap[0].reshape(-1) if snap is not None else np.zeros(n * len(RAW_FIELDS))
        arrived = snap[1] if snap is not None else (sensor._latest_t or None)
        sync = (
            float(snap is not None),
            -1.0 if arrived is None else (time.time() - arrived) * 1000.0,
            float(snap[2] if snap is not None else sensor.samples),
            -1.0 if raw_pos is None else float(raw_pos),
        )
        return {
            **dict(zip(raw_feature_names(n, arm.prefix), (float(v) for v in values), strict=True)),
            **dict(zip(raw_sync_names(arm.prefix), sync, strict=True)),
        }

    def dataset_features(self, calibration: Mapping[str, Any]) -> dict[str, dict]:
        """Dataset columns for the raw readings (outside observation.state), with what is needed to
        process them again later in each column's "info". Empty unless record_raw."""
        if not self.record_raw:
            return {}
        feats: dict[str, dict] = {}
        for arm in self._arms:
            names = raw_feature_names(arm.cfg.num_mags, arm.prefix)
            feats[f"observation.tactile.{arm.name}"] = {
                "dtype": "float32",
                "shape": (len(names),),
                "names": names,
                "info": self._raw_info(arm, calibration),
            }
            sync = raw_sync_names(arm.prefix)
            feats[f"observation.tactile.{arm.name}_sync"] = {
                "dtype": "float32",
                "shape": (len(sync),),
                "names": sync,
            }
        return feats

    @staticmethod
    def _raw_info(arm: _Arm, calibration: Mapping[str, Any]) -> dict[str, Any]:
        cfg, sensor, table = arm.cfg, arm.sensor, arm.sensor.table
        cal = calibration.get(cfg.gripper_motor)
        zero_path = sensor.baseline_path()
        try:
            zero = (
                json.loads(zero_path.read_text()) if zero_path is not None and zero_path.is_file() else None
            )
        except (OSError, ValueError):
            zero = None
        return {
            "about": (
                "eFlesh 10X board records as sent: the newest record when the frame was observed, the same one the "
                "tactile values in observation.state were computed from. f1 = finger 1 (STEMMA QT socket), f2 = "
                "finger 2 (pads); chips c0-c4 each. t in deg C, x/y/z in uT. Raw ticks of a LeRobot gripper "
                "position p (0-100): range_min + f * (range_max - range_min), f = p / 100, or 1 - p / 100 with "
                "drive_mode 1. Table lookup: ticks + homing_offset - table_homing_offset."
            ),
            "board_serial": board_id(cfg.port),
            "port": cfg.port,
            "gripper_motor": cfg.gripper_motor,
            "gripper_calibration": None
            if cal is None
            else {k: int(getattr(cal, k)) for k in ("homing_offset", "drive_mode", "range_min", "range_max")},
            "closed_is_high_raw": cfg.closed_is_high_raw,
            "crosstalk_table": None
            if table is None
            else {
                "file": table.path,
                "sha256": table.sha256,
                "table_homing_offset": cfg.table_homing_offset
                if cfg.table_homing_offset is not None
                else table.homing_offset,
            },
            "saved_zero": None
            if zero is None
            else {k: zero.get(k) for k in ("file", "saved_at", "table_sha256", "baseline")} | {"file": str(zero_path)},
            "online_processing": {
                k: getattr(cfg, k)
                for k in (
                    "rezero_below", "rezero_rate", "touch_deadband", "steady_s", "steady_band", "fully_open_ticks",
                    "baseline_tolerance", "touch_base", "touch_xtalk_frac", "stale_timeout_s",
                )
            },
        }  # fmt: skip

    def limit_action(self, action: dict[str, Any], calibration: Mapping[str, Any]) -> dict[str, Any]:
        """Limit how the grippers close: never faster than close_speed_max, slowly from first contact, and
        not at all above the force limit (contact stop). Opening always passes. Each arm only ever changes
        its own gripper key; every other key passes through."""
        for arm in self._arms:
            if arm.key not in action:
                continue
            cal = calibration.get(arm.cfg.gripper_motor)
            if cal is not None:  # +1: a larger position is more closed
                arm.slow.sign = arm.cap.sign = 1 if arm.cfg.closed_is_high_raw != bool(cal.drive_mode) else -1
            goal = action[arm.key]
            if arm.cfg.contact_stop and arm.norm_last is not None:
                action = self._limit_arm(arm, action, calibration)
            # Last, so it can only slow a command down further, never undo the contact stop.
            sent = arm.cap.update(float(action[arm.key]), arm.norm_last, self._clock())
            if sent != goal:
                action = {**action, arm.key: sent}
        return action

    def _limit_arm(self, arm: _Arm, action: dict[str, Any], calibration: Mapping[str, Any]) -> dict[str, Any]:
        try:
            present_raw, homing = self._raw_position(arm, arm.norm_last, calibration)
            goal_raw, _ = self._raw_position(arm, action[arm.key], calibration)
        except (KeyError, TypeError, ValueError) as e:
            logger.debug(f"tactile.{arm.name}: contact stop skipped: {e!r}")
            return action
        try:
            pads = arm.sensor.peek_fingers(present_raw, homing)
            force, weak = float(pads.max()), float(pads.min())
            both = weak > arm.cfg.contact_slow_other_pad
            # Slow closing needs every pad to feel it; the stop acts on the strongest one, at a higher limit
            # while only one pad is pressed.
            known = force if both else min(force, arm.slow.force)
            one_pad = not both or weak < arm.cfg.contact_two_pad_ratio * force
            limit = max(arm.cfg.contact_stop_one_pad_limit, arm.stop.limit) if one_pad else arm.stop.limit
            no_touch = not both or arm.sensor.peek_no_touch(present_raw, homing)
            contact = None
            if arm.cfg.contact_rise > 0:
                if arm.slow.sign * arm.norm_last <= (0.0 if arm.slow.sign > 0 else -100.0) + 5.0:
                    arm.open_pads = np.array(pads, dtype=float)
                rise = pads if arm.open_pads is None else pads - arm.open_pads
                contact = bool(rise.min() > arm.cfg.contact_rise)
        except Exception:  # reported by observation()
            # Blind: keep an existing hold (a force inside the band changes nothing), start no new one.
            force, known, no_touch, limit, contact = arm.stop.limit, None, False, arm.stop.limit, None
        prev_hold = arm.stop.hold
        # The stop compares force * scale with its limit and release: the one-pad limit, same proportions.
        _, stopped = arm.stop.update(goal_raw, present_raw, force * arm.stop.limit / limit)
        if arm.stop.hold != prev_hold:  # a new hold point is always the present position
            arm.hold_norm = arm.norm_last
        if stopped and not arm.stopping:
            logger.warning(
                f"Contact stop: {arm.name} fingertip force {force:.0f} > {limit:.0f}"
                f"{' (one pad)' if limit != arm.stop.limit else ''}, "
                "gripper held (opening still allowed)"
            )
        arm.stopping = stopped
        goal = float(action[arm.key])
        held = arm.hold_norm if stopped else None
        released = prev_hold is not None and arm.stop.hold is None
        if released and arm.slow.regrips < arm.slow.regrip_max and arm.slow.regrip_speed > 0:
            logger.info(f"tactile.{arm.name}: contact stop let go at force {force:.0f}; re-grip allowed")
        strongest = None if known is None else force
        sent = arm.slow.update(
            goal, arm.norm_last, known, held, self._clock(), no_touch, released, strongest, contact
        )
        if arm.slow.regrips != arm.tightened:  # a re-grip after a collapse tightens; a new grasp starts over
            arm.set_tightened(arm.slow.regrips)
            if arm.slow.regrips:
                logger.info(
                    f"tactile.{arm.name}: grip tightened, contact stop limit now {arm.stop.limit:.0f}"
                )
        return action if sent == goal else {**action, arm.key: sent}
