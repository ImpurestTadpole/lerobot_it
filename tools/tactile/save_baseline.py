#!/usr/bin/env python
"""Setup: save each gripper's resting reading, so the robot can also start with a gripper closed.

    python tools/tactile/save_baseline.py                # both grippers
    python tools/tactile/save_baseline.py --side left

Both grippers must be FULLY OPEN and EMPTY, with nothing touching the pads. Reads the sensor boards
only; nothing moves. Run it again after changing a fingertip or an interference table, or when the
robot says to. Files go to ~/eFlesh/baselines/<board serial>.json; the previous one is kept as .prev.
"""

import argparse
import sys
import time

import numpy as np

from lerobot.robots.ob15.gripper_tactile import PER_FINGER, GripperTactile, OB15TactileConfig

MAX_STD = 8.0  # uT: more means something moved or touched a pad
MAX_FROM_TABLE = 250.0  # uT per chip from the table's open reading: more means not open, or not empty


def measure(sensor: GripperTactile, seconds: float) -> np.ndarray:
    """Readings (T, N, 3) over ``seconds``, one per new record."""
    rows, last, end = [], -1, time.monotonic() + seconds
    while time.monotonic() < end:
        if sensor.records != last:
            last = sensor.records
            rows.append(sensor.raw())
        time.sleep(0.002)
    return np.array(rows)


def problems(sensor: GripperTactile, rows: np.ndarray) -> list[str]:
    """Reasons not to save this measurement."""
    out = []
    if len(rows) < 50:
        out.append(f"only {len(rows)} readings")
    if sensor.frozen.any():
        out.append(f"frozen chips: {np.flatnonzero(sensor.frozen).tolist()}")
    if (std := rows.std(axis=0).max()) > MAX_STD:
        out.append(f"readings were not still (std {std:.1f}): something moved or touched a pad")
    if sensor.table is not None:
        off = np.linalg.norm(np.median(rows, axis=0) - sensor.table.B[0], axis=1)
        if off.max() > MAX_FROM_TABLE:
            k = int(off.argmax())
            out.append(
                f"finger {k // PER_FINGER + 1} reads {off.max():.0f} away from its open reading in the table: "
                "gripper not fully open, something on the pad, or the table is out of date"
            )
    return out


def main(argv=None, config: OB15TactileConfig | None = None) -> int:
    """Measure and save; returns the process exit code. Saves all requested grippers or none."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", choices=("left", "right"), help="default: both")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    args = ap.parse_args(argv)
    arms = (config or OB15TactileConfig(enabled=True)).arms()
    if args.side:
        arms = {args.side: arms[args.side]}
    print("The gripper(s) must be FULLY OPEN and EMPTY, with nothing touching the pads. Nothing will move.")
    if not args.yes and input("Type open and press Enter to continue: ").strip().lower() != "open":
        print("Cancelled. Nothing saved.")
        return 1
    done, ok = [], True
    for name, cfg in arms.items():
        sensor = GripperTactile(cfg)
        try:
            sensor.connect()
            time.sleep(min(args.seconds, 0.7))  # long enough to notice a frozen chip
            rows = measure(sensor, args.seconds)
            bad = problems(sensor, rows)
        except (ConnectionError, TimeoutError, ValueError) as e:
            bad = [str(e)]
        finally:
            sensor.disconnect()
        if bad:
            ok = False
            print(f"{name}: PROBLEM: " + "; ".join(bad))
        else:
            done.append((name, sensor, np.median(rows, axis=0)))
    if not ok:
        print("Nothing saved.")
        return 1
    for name, sensor, zero in done:
        note = ""
        if sensor.saved_baseline is not None:
            moved = np.linalg.norm(zero - sensor.saved_baseline, axis=1).max()
            note = f" (moved by up to {moved:.0f} since the last setup)"
        print(f"{name}: saved to {sensor.save_baseline(zero)}{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
