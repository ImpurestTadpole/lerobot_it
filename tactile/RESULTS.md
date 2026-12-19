# OB15 tactile results

## Stage 0: discovery - done (19 Dec 2026)

See `HARDWARE.md`. The udev rules are written but not installed. No motors were used.

## Gate 1: bench test - in progress

Hands-off noise test on the Jetson, 60 s per side, 19 Dec 2026, installed (100 kHz) firmware. Run remotely, so "nobody
touching the pads" is assumed; the low noise and drift fit that.

| Check | Needed | Left | Right | Result |
|---|---|---|---|---|
| Rate | >= 100 Hz | 79.6 Hz | 80.0 Hz | **FAIL** |
| Jitter | < 20 % | 4 % | 4 % | PASS |
| Longest gap | - | 13 ms | 13 ms | |
| Bad bytes | - | 0 | 0 | |
| Noise std, worst axis | - | 3.95 uT | 3.73 uT | |
| Drift over 60 s, worst axis | - | 3.3 uT | 1.6 uT | |
| Light touch | > 10 x noise std | not run | not run | needs Owen |
| Clipping on a hard press | none | not run | not run | needs Owen |

Noise is about 2.3 uT on x and y and 3.7 uT on z, so a light touch must reach about 23 uT (x, y) or 37 uT (z).
Highest reading in earlier tests: 5,754 uT, under 5 % of full scale, so clipping is unlikely.

Likely fix for the rate: `~/eFlesh/arduino/10X_eflesh_stream_rp2040_400k`, the same firmware with the I2C clock at
400 kHz, as in the stock firmware. It compiles; it has not been flashed or tried. The faster clock tolerates long
wires less well, so check it for bus resets and bad data before keeping it.

To run, for each side, with the gripper powered off or still and nothing else using the board:

    python tools/tactile/bench.py noise  --side left --seconds 60
    python tools/tactile/bench.py log    --side left --out left.csv
    python tools/tactile/bench.py report left.csv

`noise` has run on both real boards. `log` and `report` were tested against a simulated board only.

## Gate 2: on-gripper characterisation - not run

Already available: empty-gripper sweeps of both grippers (2 cycles, the plan asks for 5), and tables built from them.
Force left after correction, median / worst: left 3.8 / 60 (finger 1) and 3.5 / 43 (finger 2); right 2.0 / 28 and
4.1 / 25. Missing: light-grasp signal to compare with, 20 grasps, 10 slips, 30 min drift. The right gripper's open
readings wandered by up to about 80 on 18 Dec, cause unknown, so drift matters.

## Gate 3: LeRobot integration - needs changes to what exists

Integration for both grippers is on this branch and installed on the Jetson, disabled by default. Compared with the plan:

| Plan | Now |
|---|---|
| Raw values stored | Corrected values stored; raw values are lost |
| New keys `observation.tactile.left/right` | Added to the end of `observation.state`, which changes its size |
| Repeat the last value when stale, and count it | Sends zeros and logs one error |
| Reconnect after an error | No reconnect |
| Refuse to start if a sensor is absent | Done, also for swapped boards or tables |
| Tare and correction in processing code | Done on the robot (the contact stop needs it there too) |

Do not record datasets to keep with tactile enabled until this is changed.

## Open problems

1. Shape: the plan has 15 values per side, but each gripper has two fingers, so 30. Proposed: shape (30,) per side, with
   names `finger{1-2}_chip{0-4}_{x,y,z}`.
2. Connecting `ob15_arms` moves the head and lift to a hold pose by default, against the rule of no head or lift motion.
   `hold_on_connect=false` is meant to hold them where they are instead, but lift homing can still move the lift. Check
   this before Stage 2 teleop.
3. The contact stop changes how grasps behave. Keep it the same (on or off) for all demonstrations and both policies.
4. 20 trials per model is few: the 95 % interval on the difference is about +/-30 points, so a real gain of 25 points
   could easily look like chance. 40 or more trials per model would be better.
5. The closing limits in the robot calibration (2435 / 2644) differ from the newer ones (2660 / 2850). Settle this before
   Stage 2, since the sweep depends on it.
6. Stage 5 task (A, B or C) not chosen.
