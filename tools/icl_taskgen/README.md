# icl_taskgen

Paired, randomized OB15 episodes for in-context imitation learning, planned with
[batchplan](https://github.com/natsuku-lab/batchplan) (`batches==0.16.0`) and rendered in MuJoCo.
Plan: `docs/plans/icl_taskgen_batchplan.md`. Its own uv project: batchplan is not a LeRobot dependency.

```bash
cd tools/icl_taskgen
bash fetch_batchplan.sh        # batchplan's source at the pinned tag (assets, validate/replay scripts)
uv sync                        # Python 3.12; lerobot from ../.. (editable)
env -u PYTHONPATH uv run pytest -q tests   # ROS Humble's PYTHONPATH breaks pytest plugins
```

## Pieces

| Module | What |
|---|---|
| `icl_taskgen/robot.py` | The OB15 from the Jetson's `ob15.xacro`, one arm free; TCP at the PincOpen fingertips; LeRobot .pos units (normalized, from the calibration) <-> URDF radians (driver directions); calibration joint limits; MoveIt velocity/acceleration limits; SRDF; collision spheres (cached); `check_pairs` |
| `icl_taskgen/scenes.py` | Reach maps (collision-free top-down and tilted IK at the pick's heights, cached) and the scene sampler (task objects on reachable cells, turned to be graspable) |
| `icl_taskgen/sampling.py` | Hand poses, waypoints and spots inside the reach map |
| `icl_taskgen/templates.py` | Programs from `plan` + `follow` (batchplan's `pick` fails on 5-DOF arms): `pick_lift`, `pick_place` (also stacking), `push`, `waypoints` (reach_above, touch_seq, random_waypoints) |
| `icl_taskgen/pairs.py` | Step 5: template instances (object-relative parameters, a unique task string) realised in K worlds |
| `icl_taskgen/augment.py` | Step 6: recoveries (perturb the first free-space path, replan back), gripper flips |
| `icl_taskgen/render.py` | Step 8: MuJoCo replay (CPU via Mesa llvmpipe, or the GPU via EGL): TPU pads, wrist cameras from CAD with a fisheye lens, placeholder head camera, objects |
| `icl_taskgen/export.py` | Step 7: LeRobot datasets with exactly a reference `ob15_arms` recording's features (checked identical to block_passing_gv), in its units and at its hold; generator metadata beside the features (`meta/taskgen_frames.parquet`, `taskgen.json`, `ob15_hold.json`) |

Main scripts: `run_ob15_templates.py` (yields per template, `--future` per-task lifts, `--no-export`),
`run_pairs.py` (Steps 5-6, scratch exports), `replay_render.py --workers 8` (Step 8),
`calibrate_wrist.py` (lens from checkerboard photos), `probe_*.py` (checks against real recordings).

## Units and hold

The recordings' `.pos` values are LeRobot's normalized units (-100..100 across each joint's
calibrated range; every OB15 recording peaks at exactly 100), not degrees: `mapping.units` and
`mapping.calibration` convert them (pan 1.21, lift 1.02, elbow 0.97, wrist flex 1.05, roll 1.55 deg
a unit). The 13 `ob15_arms` recordings hold lift 23 mm, head pan 0, tilt 60 (units); the older
`ob15` recording keys_into_bowl holds 3 mm, 16, 31. Exports take the hold from their reference
dataset (`export.reference_hold`); a dataset that mixes holds (cleaning_up_brackets: 2 and 23 mm)
needs an explicit hold.

## Lifts (config `hold.task_lifts_mm`, recorded per export in `meta/ob15_hold.json`)

- `mix`: 23 mm, the `ob15_arms` recordings' hold: for sim that mixes with them.
- `future`: 35 mm (most reachable table for whole picks: 0.045 m2 against 0.032 at 0 mm), stacking
  at 25 mm (stacking falls to 14/40 at 35 mm; Owen: 3-25 mm).

## Final mix (plan)

random_waypoints is the largest share: the most varied motions, the instance programs closest to
Instant Policy's pseudo-demos. The named templates share the rest by how task-like they are.

| Template | Share | Yield (3 mm runs, 40-120 scenes) | Instances for 5,000 nominal episodes (K = 5) |
|---|---|---|---|
| random_waypoints | 40% | 0.97 | 2,000 / (5 x 0.97) = 412 |
| pick_place_rel | 15% | 0.63 | 750 / (5 x 0.63) = 238 |
| pick_lift | 12% | 0.97 | 600 / (5 x 0.97) = 124 |
| push | 10% | 0.70 | 500 / (5 x 0.70) = 143 |
| stack | 8% | 0.88 | 400 / (5 x 0.88) = 91 |
| touch_seq | 8% | 0.83 | 400 / (5 x 0.83) = 97 |
| reach_above | 7% | 0.85 | 350 / (5 x 0.85) = 83 |

random_waypoints samples waypoints 2.5-11 cm above the table at a random reachable yaw, clear of
object tops, with two alternatives each (`scripts/variety_waypoints.py`, 120 scenes at 23 mm: 114-118
succeed, 43 deg of yaw change between waypoints, 104/114 distinct paths; the strict version kept 13
deg and 2.4-7.8 cm).

Rendering: 32 ms a frame on 8 CPU workers; on the GPU (EGL) rendering is 6 ms a frame and the whole
pipeline 26 ms with 4 workers, bound by frame writing and video encoding on the CPU.

On top: recoveries (~30% of nominal episodes are perturbed; 13-28% replan per template) and gripper
flips (~10% of nominal episodes, in place). About 6,250 episodes in all; at ~180 frames an episode
and 32 ms a frame (8 CPU workers, three cameras) about 10 h of rendering. `place_into` (containers)
is not built yet; when it is, it takes ~4% from pick_place_rel.

## Open before any OB15 data

Joints 1 and 5 and the head's directions (RViz check); the URDF does not match the robot in some
recorded poses (gantry vs links 2 and 4, link_1 vs link_3/link_4: shoulder-pan axis measurement);
gripper gaps, reference length and TCP (the TPU pad may put it ~9 mm further out); table distance;
head intrinsics and pose (AprilTag); wrist lens (checkerboard photos); the FK check
(`fk_check` in the config). Exports are batchplan's layout (URDF joints); Step 7 maps them to
`ob15_arms`.
