# Tactile session log (template for the gate)

The robot moves only with Owen present. The gate is the changed tactile gate accepted on 21 Dec (`TACTILE_GATE.md`).

## Session data

| Date | Recorder branch and commit | Limiter settings | Block (object) | Light |
|---|---|---|---|---|
| | | | | |

## A1 to A3: 20 grasps

Each: 5 s open, close, lift, shake, hold 3 s, release. Grasps 1 to 10 left gripper, 11 to 20 right gripper.

| Grasp | Gripper | Onset seen (from each pad's open reading) | Touch flag on for the full hold | Touch flag on after release (s) | Note |
|---|---|---|---|---|---|
| 1 | left | | | | |
| ... | | | | | |
| 20 | right | | | | |

Pass: onset 20 of 20 and hold 20 of 20. The release time is reported, not judged: the longest one is the time for which Verify ignores tactile (now 4 s).

## A4: 20 handover approaches

Approach to handover distance with one gripper empty. 1 to 10 left empty, 11 to 20 right empty.

| Approach | Empty gripper | False both-pad contact | False grip stop | Peak on the facing pads |
|---|---|---|---|---|
| 1 | left | | | |
| ... | | | | |
| 20 | right | | | |

Pass: 0 false contacts and 0 false stops.

## A5: drift, 30 min

| Pad | Reading at 0 min | Reading at 30 min | Difference |
|---|---|---|---|
| left f1 | | | |
| left f2 | | | |
| right f1 | | | |
| right f2 | | | |

Pass: each difference under 30.

## Gate result

| Check | Result | Pass |
|---|---|---|
| 1 Onset, 20 of 20 | | |
| 2 Hold, 20 of 20 | | |
| 3 Release time (longest, s) | | reported |
| 4 Handover approaches, 0 and 0 | | |
| 5 Drift under 30 per pad | | |
