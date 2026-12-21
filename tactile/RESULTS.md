# OB15 tactile results

## Stage 0: discovery - done (19 Dec 2026)

See `HARDWARE.md`. The udev rules are installed. No motors were used.

## Gate 1: bench test - PASS (19 Dec 2026)

Both boards now run the 400 kHz firmware. Hands-off test on the Jetson, 19 Dec 2026 (60 s / 300 s):

| Check | Needed | Left | Right | Result |
|---|---|---|---|---|
| Rate | >= 100 Hz | 257.5 / 257.4 Hz | 260.7 / 260.7 Hz | PASS |
| Jitter | < 20 % | 8 / 8 % | 10 / 10 % | PASS |
| Bad bytes | 0 | 0 / 0 | 0 / 0 | PASS |
| Noise within 1 s, worst axis | <= 5 uT | 3.83 / 3.86 uT | 3.66 / 3.68 uT | PASS |
| Slow shift, worst axis | - | 3.9 / 14.0 uT | 2.9 / 25.8 uT | see below |
| Light touch | > 10 x noise std | 61 x | 67 x | PASS, see note |
| Clipping on a hard press | none | 3.9 % of full scale | 3.8 % | PASS |

Press test: Owen pressed freely while both boards were recorded (244 s), so this is not a labelled `bench.py log` run and
there are no separate centre, corner and shear results.

| Pad | Presses | Weakest | Strongest | Strongest, other finger at that moment |
|---|---|---|---|---|
| Left finger 1 | 8 | 259 uT | 1288 uT | 12 uT |
| Left finger 2 | 8 | 237 uT | 1267 uT | 12 uT |
| Right finger 1 | 9 | 256 uT | 1060 uT | 7 uT |
| Right finger 2 | 7 | 344 uT | 2244 uT | 16 uT |

Note: the weakest press on each pad was still clear, but a touch as light as holding a paper cup was not tried.
All 20 chips respond; chip 4 is generally the weakest. No chip needs a lower gain.

![Presses on all four pads](plots/gate1_presses.png)

**Pads recover slowly.** Worst chip after the last release, 1 / 5 / 20 s: left finger 2 (1267 uT press) 63 / 42 / 32 uT,
right finger 2 (after presses up to 2244 uT) 88 / 68 / 53 uT. That is above the 25 uT touch threshold, so touch can stay on
after letting go. The robot code corrects this only while the gripper is open.

The right board shifted 25.8 uT in 5 minutes while its finger 1 stayed at 26.5 C, so chip warming does not explain that
shift. The cause is still unknown.

### First test, old 100 kHz firmware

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

### 400 kHz firmware, left board, 19 Dec 2026

| Run | Rate | Jitter | Bad bytes | Noise within 1 s | Slow shift |
|---|---|---|---|---|---|
| 60 s | 257.4 Hz | 8 % | 0 | 4.0 uT (whole run) | 3.4 uT |
| 300 s | 258.5 Hz | 9 % | 0 | not measured | 30.2 uT |
| 300 s, both boards together | 260.6 Hz | 10 % | 0 | 3.95 uT | 31.1 uT |
| Right board in that joint run (old firmware) | 80.0 Hz | 4 % | 0 | 4.02 uT | 13.9 uT |

It meets the rate, jitter and data checks. It was rolled back because the keep rule (std under 5 uT over the whole run)
counted slow shifts as noise. That rule was wrong; the rule is now std within 1 s. The right board, on the old firmware,
broke the same rule. It was flashed again later the same day, see the top of this section.

### Slow shifts at rest

Between and during these runs the resting values moved by up to 59 uT on one axis, on both grippers, whichever firmware
was used. That is more than the 25 uT touch threshold. Two terms explain almost all of it (about 98 % of the sideways part):

1. z shrinks towards zero by 0.7-1.0 %, on all four fingers, whichever way the magnets face. Magnets weakening as they
   warm by very roughly 8 C would do this. Not confirmed: temperature was not logged. `bench.py noise` now shows it.
2. x and y shift by the same amount on all five chips of a finger (up to 70 uT), once the chips' mounting angles on the
   board are allowed for (chips 0-4: 0, 0, 90, 180, 270 degrees). An outside magnetic field would do this, such as the
   Earth's field (about 50 uT) as the arm turns, or steel or a magnet nearby. A pad sliding slightly sideways would look
   the same, so the cause is not confirmed.

Consequences: a tare at episode start is not enough if the arm turns the gripper during the episode. Term 2 could be
removed by subtracting the shift common to all five chips, but that also removes real sideways force, so test it first.
Stage 2 needs an extra test: turn the empty, open gripper through its working angles and log the readings.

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

## Gate 3: LeRobot integration - raw values recorded, other changes still open

Integration for both grippers is on this branch and installed on the Jetson, disabled by default. Compared with the plan:

| Plan | Now |
|---|---|
| Raw values stored | Done (21 Dec 2026): raw readings in their own columns, see below; corrected values stay in `observation.state` |
| New keys `observation.tactile.left/right` | Raw readings there; the corrected values were already added to the end of `observation.state` (83 values with "all") |
| Repeat the last value when stale, and count it | Sends zeros and logs one error |
| Reconnect after an error | No reconnect |
| Refuse to start if a sensor is absent | Done, also for swapped boards or tables |
| Tare and correction in processing code | Done on the robot (the contact stop needs it there too); can now be redone offline from the raw columns |
| `tactile_mode` processor, old datasets padded | Not built |

Datasets recorded from the raw-values commit on keep everything needed to process them again.

### Raw values in the dataset (21 Dec 2026)

With tactile enabled (`--robot.tactile.record_raw=false` turns it off), each frame stores:

| Column | Values |
|---|---|
| `observation.tactile.left`, `.right` | 40: `<arm>_raw_f<f>c<c>.<t\|x\|y\|z>`, the board record as sent (t in deg C, x/y/z in uT) |
| `observation.tactile.left_sync`, `.right_sync` | 4: `valid` (0 = no reading, values zero), `age_ms`, `count` (records since connect), `gripper_ticks` (-1 = unknown) |

- Timing: the newest record when the robot is observed, the same one the corrected values in `observation.state` were
  computed from. No median, no smoothing. The board sends about 260 records/s, so it is normally 0-4 ms old; the
  exact age is stored per frame. Older than `stale_timeout_s` (0.5 s): no reading, `valid` 0 and zeros.
- `count` rises by about 8-9 per frame at 30 fps; a smaller step means records were lost. It is float32, so it stays
  exact for about 18 h after a connect.
- `meta/info.json`, `features["observation.tactile.<arm>"]["info"]`: board serial, port, gripper calibration, table file
  and sha256, the table's homing offset, the saved zero, the online processing settings, and how to turn a gripper
  position into table ticks. On `--resume` the info stays as written in the first session.
- `observation.state` and the action are unchanged.
- Policies: LeRobot lists the new columns as extra state inputs, but ACT, Diffusion, pi0 and SmolVLA only feed
  `observation.state` and the images to the network. Checked with ACT on a recorded test dataset: one training
  step works, and it gives the same action with or without the raw columns at inference, and runs without them.
- Cost (tools/tactile/raw_cost.py, PC): +0.05 ms per frame; saving an episode takes about 0.3 s longer per minute
  of recording. Size: +0.39 MB per minute with real readings (0.85 MB with synthetic noise). The parquet of the last
  handover recording was about 1 MB per minute without them.
- Not stored: the full 260 Hz stream (Owen chose 30 per second), and raw values from `lerobot-rollout` or the
  remote client.

## First motor run and the changes it led to (20 Dec 2026)

A throwaway test episode (about 14 s, contact stop 600 / release 450), recorded outside the plan's stages.

- Right: stopped at 712, peak 800, then held at 63.5 % with a steady force of about 540 for under 1 s.
- Left: stopped at 673, peak 749, then the object gave way: force fell while the jaws were still closing, the stop let
  go, and the gripper closed to 97 % at full speed.
- Small forces (up to 46 uT) showed on the left gripper's finger 2 and the right gripper's finger 1 while both were open
  and the right arm was still. All five chips shifted together, only on those two pads, while the left arm moved. This
  fits the two grippers' magnets sensing each other when they are close. It is enough to set the touch flag.

Changes, tested without hardware only:

1. **Slow closing.** Above a force of 150, or after a stop, closing is limited to 15 % of the range per second until the
   gripper is opened by 5 %. Opening is never limited. The recorded command (with the slow limit included) is what is
   stored as the action. Settings: `contact_slow_force`, `contact_slow_speed` (0 = off), `contact_slow_reopen`.
2. **Saved zero.** `python tools/tactile/save_baseline.py`, both grippers fully open and empty, stores the resting
   readings in `~/eFlesh/baselines/<board serial>.json`. A start that is not fully open then uses it. Until the gripper
   has been fully open for about 3 s, touches weaker than 150 are not reported; the force values still are, and can be
   off by 50-124 (measured). Redo it after changing a fingertip or a table.
3. A steady reading is only taken as the new zero near the open end. Before, an object held still in a gripper less than
   about 38 % closed was slowly zeroed away.

### Second motor run, with slow closing (20 Dec 2026, commit 4cdc27fdb)

Throwaway episode, 412 frames, limit 600 / release 450. After contact neither gripper closed faster than 17 % of its range
per second, and force never dropped suddenly.

- Left: stopped at 601, peak 624 (749 in the first run). The hold then eased from 96.8 % to 90.9 % in about 1.3 s, because it
  gives way while force is above 600, and stayed there for about 5 s at 575-595. It stops easing as soon as force is
  under the limit, so it does not let go.
- Right: reached about 550 with the command at its 15 % lead cap. It did not reach 600, so its stop was not tested here.
- Left finger 2 and right finger 1 again read up to 37 uT with both grippers open, all five chips together.
- Not tested yet: starting with a gripper closed or holding something.

![Second motor run](plots/slow_close_check_20261220.png)

### Third motor run: the gripper stayed slow after a brief contact (20 Dec 2026)

Throwaway episode `tactile_test_check_20261220_081610`. The left gripper touched something lightly at 55 %, felt nothing
from frame 143 on, and still crept at 15 % per second until Owen opened the trigger and pulled again. Two faults:

1. Slow closing only ended when the gripper was opened. It now also ends once both pads have been below the touch
   threshold for 0.2 s (`contact_slow_clear_s`). A missing reading or a frozen chip does not count as "nothing felt".
2. Braking pulled the jaws back from 74 % to 55 %, off the object. The command now never falls behind the jaws while
   braking. The contact stop itself is unchanged.

Remaining limit: for several seconds after a hard squeeze the pads can read more than the touch threshold, so slow closing
can last that long unless the trigger is opened.

Also seen: closing at full speed (about 170 % of the range per second), the right gripper went about 11 % further after the
stop triggered, and peaked at 1687 with the limit at 600. The servos already use their highest acceleration. Not changed.

### Closing speed cap (20 Dec 2026)

Closing is limited to 125 % of the range per second, a full close in 0.8 s, with or without contact (`close_speed_max`,
0 = off). Opening is not limited. Slow closing and the contact stop still apply on top.

Estimates from a servo model fitted to the recordings (1.7 % of range typical error), for the full-trigger close that
peaked at 1687 with the limit at 600. Not measured on the robot:

| | No cap | 150 %/s | 125 %/s | 100 %/s |
|---|---|---|---|---|
| Peak force, model | 1055 | 768 | 649 | 526 |

The model reads low (1055 against 1687 recorded), so use the trend, not the numbers: expect roughly 700-1050 at 125 %/s.
An empty close: the command takes 0.8 s, the jaws reach 95 % after about 0.9 s and 98 % after about 1.0 s (about 0.70 and
0.75 s without the cap).

### Fourth motor run, with the speed cap (20 Dec 2026, commit 70a119be7)

Throwaway episode `tactile_test_check_20261220_090245`, 1304 frames at 29.96 Hz, limit 600. The object may differ from before.

- Peak force 691 left and 614 right; 1117 and 1687 without the cap. Better than the 700-1050 estimate.
- The left grip held for about 35 s: jaws 79.7 to 78.5 %, force about 365/580 falling to 340/555.
- After that hold the left pads still read about 50/65 some 2.5 s after opening.
- Right grip 2, finger 1 fell from about 460 to 350 at 24 s while finger 2 stayed the same and an arm moved faster: the
  object probably shifted in the grip.
- Right, closed to 99 % at 28-31 s: 115-138 on all chips with pads still recovering. Probably empty, yet touch was on.
- Still not seen on hardware: slow closing ending by itself after lost contact.

Spikes with a gripper open:

- Frames 1278-1285, both open: left finger 2 and right finger 1 rose and fell together (301 / 357, correlation 0.98).
  The grippers were very close or touching; the data cannot tell which.
- Frames 1005-1022, right finger 1 (240-258) while the left held the object: left finger 1 rose by about 100 at the same time and
  settled lower afterwards, and right finger 1 took about 1 s to recover. That looks like a real touch.

Fault found this way: a spike above 150 with the gripper already open switched slow closing on, and releasing the trigger
could not clear it. Fixed: a released trigger now clears it.

### Slow closing needs both pads (20 Dec 2026)

In all four motor runs, every real grip loaded both pads above 132 on the first frame over 150. The brush that froze the
left gripper and the three spikes from the grippers passing close loaded one pad (the other at 6-30). Slow closing now
starts only when the other pad is also above `contact_slow_other_pad` (60; 0 = either pad, as before). The contact stop
still acts on either pad, and the speed cap is unchanged. A thin or off-centre object that loads only one pad now has
no slow phase, only the cap and the stop.

### Re-grip after a contact stop lets go (21 Dec 2026)

In a handover (`tactile_test_task_20261221_012437`, left, frames 186-256) the left gripper held the block at the 600 stop
while the right one still held it. When the right let go, the left force fell 570 -> 44 with the jaws held, the stop
let go at 450, and slow closing (15 %/s) took about 1.27 s to get back to 450 (the block nearly dropped). The same in
`224314` episode 1 (736 -> 258) and episode 2 (589 -> 385).

Now, when the stop lets go with the trigger still closing, the gripper re-grips at `contact_regrip_speed` (125 %/s, the
same as the speed cap) until both pads are back at `contact_regrip_firm` (default the stop's release, 450), then
brakes and goes on as slow closing; the 600 stop is unchanged. It ends `contact_regrip_travel` (15 %) past the hold
point, so an object that gives way is not crushed at speed: the handovers needed 12, 4 and 2 %, while the object that
gave way on 20 Dec had already let the jaws 15 % past the hold. At most `contact_regrip_max` (2) per grasp.

Expected time back to 450 in the 012437 case: about 0.2-0.35 s instead of 1.27 s (11 % of travel at 125 %/s, plus
0.1-0.2 s of servo lag; a servo model gives 0.22 s). An estimate: not yet tried on the robot.

### One pad pressed by the arm (21 Dec 2026)

`tactile_test_task_20261221_034007`, left: the gripper came at the block (held by the right one) off-centre, and the
arm pressed finger 2 flat against it (all five chips, up to 905 / 915) before finger 1 was near. The 600 stop held at
29-30 %; attempt 1 then crept on to 82 % with nothing between the jaws (finger 2's 50-200 kept slow closing on),
attempt 2 took 3.7 s from the trigger to the stop.

Now, while only one pad is pressed (the weaker pad at most `contact_slow_other_pad` = 60, or below
`contact_two_pad_ratio` = 0.25 of the stronger), the stop acts at `contact_stop_one_pad_limit` (1200; it lets go
in the same proportion, 900 with 600 / 450), and slow closing ends after `contact_slow_clear_s` with only one pad
(it was: both pads below the touch threshold). Both pads: unchanged. Replays of all three attempts are in the tests.

Expected for attempt 2 (servo model, finger 1 meeting the block at 52 % as in attempts 2 and 3): both pads at about
0.55 s and the 600 stop at about 0.6 s after the trigger (recorded: 2.6 s and 3.7 s). The peak on finger 2 depends on
how much the arm's push keeps growing as the jaws close: 700 if it does not, 1100-1650 if it grows at 10-25 per %
as in the first 0.3 s of attempts 1 and 2. An estimate: not yet tried on the robot.

### Gentle first, firmer on evidence (21 Dec 2026)

One rule for every object; Owen: the robot cannot tell a soft object from a hard one beforehand.

- The first squeeze is set by the jaw speed at contact: after the brake the jaws coast about v^2 / (2 x 898 %/s^2)
  (7-8 % at 125 %/s, 4.5 % at 90), and holding the command does not shorten it (mandarin, `squeeze_out/`).
- `close_speed_max` 90 (full close 1.1 s). First contact = both pads more than `contact_rise` (60) above what they
  read when the jaws were last open, so the residual a squeeze leaves (60-120 for a few seconds) is not taken for
  contact.
- The stop starts at `contact_stop_limit` 250 (release 187.5). A re-grip after a collapse (the force below half the
  limit with the trigger closing) raises it x `contact_stop_tighten` 1.6, up to `contact_stop_limit_max` 600
  (250 -> 400 -> 600, at most 2 per grasp); opening starts the next grasp at 250. Release and re-grip levels scale.
- Measured before building: mandarin peak 282 / settled 241 at these settings (623 / 542 before); the block held at
  250 through a lift and a shake (`tactile_test_gentle_20261221_042355`): no collapse, and after the shaking the
  chips show the block where it started (no slip). Replays of both, of 012437 (tightens to 400) and of the one-pad
  attempts are in the tests. Not yet tried as a whole on the robot.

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
7. Touch on/off at 25 uT is not reliable: drift and slow pad recovery both exceed it. Choose a new threshold from the
   Stage 2 grasps. The contact stop (1000) is not affected; 7 of the 32 hand presses exceeded it.
