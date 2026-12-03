# Plan: in-context task generator on batchplan (sim pairs for VDLA / ICL)

Branch: `icl-taskgen`. For a Claude Code session on PC1/PC2.
Parent plan: project doc `instant-policy-lerobot-plan.md`, Phase 6 / 6b ("Sim pair generator candidate: batchplan").

## 0. Goal

Generate **paired episodes** for in-context imitation learning on OB15's arm:

- Many **task templates** (pick, place, push, stack, reach sequences, random waypoint programs).
- Each template **instance** runs in **K different worlds** (objects moved/resized). Same template instance = same `task` string → `InContextDataset` pairs them (demo episode + target episode).
- Motions are collision-free and inside joint limits (batchplan), with **recovery** episodes.
- Output: **LeRobot v3.0 datasets with the same feature names, units and cameras as real `ob15_arms` data**, so sim and real data mix in one training run.

Not a physics simulator: replay is kinematic (objects attach on grasp). This matches Instant Policy / SynthICL pseudo-demos.

## 1. Where the code lives

- New folder `tools/icl_taskgen/` with its **own** `pyproject.toml` (uv). Do **not** add `batches` to LeRobot's `pyproject.toml` / `uv.lock`.
- Dependencies: `batches==0.15.*` (batchplan Python bindings, imported as `batchplan`), `numpy`, `mujoco`, `fast-simplification`, `pyyaml`, `rerun-sdk` (debug view), and `lerobot` from this repo (editable, for loading/validating).
- Layout:
  ```
  tools/icl_taskgen/
    pyproject.toml
    README.md
    configs/ob15_right_arm.yaml      # robot, hold pose, cameras, units, randomization
    icl_taskgen/
      robot.py        # load arm URDF, hand frame, gripper calibration, unit conversion
      scenes.py       # table + object sampler inside the reachable workspace
      templates.py    # task templates → batchplan calls
      pairs.py        # instance × K worlds, keep instances with >= 2 successes
      augment.py      # recoveries, gripper-flip, speed scale
      export.py       # batchplan lerobot.export + OB15 feature mapping + metadata
      render.py       # MuJoCo replay at OB15 cameras, randomization, depth
      cli.py          # `icl-taskgen generate --config ... --out ...`
    tests/
  ```
- batchplan is pre-1.0: pin the exact version, keep all batchplan calls inside `robot.py`, `templates.py`, `export.py`.

## 2. Read first

- batchplan `docs/python.md`, `docs/training-data.md`, `docs/robots.md` (hands, `finger_links`, `qualify`), `docs/planning.md` (pick/place/follow), `AGENTS.md` (call table, failure diagnosis).
- batchplan `scripts/replay_mujoco.py` and `scripts/validate_lerobot.py`.
- This repo: `src/lerobot/robots/ob15/` (`arms_only.py` key names, `config_ob15.py` camera keys), an existing real `ob15_arms` dataset's `meta/info.json` (feature names, shapes, units, fps).

## 3. Steps

### Step 1 — Environment + smoke test (half a day)
- `uv venv` in `tools/icl_taskgen`, install deps.
- Run batchplan's SO-101 asset (`assets/so101/so101_new_calib.urdf`): load, `qualify`, one `pick` of a box, one `datagen.pick_and_place` + `lerobot.export` of 10 episodes, `validate_lerobot.py`.
- **Gate:** export validates and loads with `LeRobotDataset`.

### Step 2 — OB15 arm model (1 day)
- Start with **one arm** (right) as a single robot. Use the SO-101 URDF (OB15 arms share its joint layout) unless an OB15 arm URDF exists in `ros2_ws`; prefer the real one if it does.
- Place the arm base where it sits on OB15 at the chosen **hold pose** (lift height, mount offset) relative to a table frame. Put these numbers in `configs/ob15_right_arm.yaml`.
- Hand frame (`RobotOptions.frames`): at the fingertip centre, **z out along the fingers, y along the closing direction** (batchplan's convention for `grasps` / `pick` / `place`). Name the SO-101 fingers with `finger_links` (fixed jaw is part of `gripper_link`).
- `GripperCalibration`: open width and closed width of the real gripper.
- **Joint mapping (critical):** write `urdf_to_lerobot(q)` / `lerobot_to_urdf(q)` for each joint: sign, offset, units (LeRobot OB15 uses degrees / gripper 0–100 per calibration). Derive from OB15 calibration files; check with 3–4 measured real poses (record joint values, compare FK hand pose with the real gripper position).
- `qualify` the robot; record which way the fingers point and the sphere fit report.
- **Gate:** FK of 4 real recorded poses matches the real gripper within ~1 cm; `qualify` passes.

### Step 3 — Scene sampler (1 day)
- Table plane at the hold pose's table height. 1–3 task objects + 0–2 distractors.
- Shapes: boxes and cylinders (sizes the real gripper can grasp, 2–7 cm), random yaw. Optional later: meshes via `grasps_on` + `Surface.from_points`.
- Sample object positions **inside the reachable workspace**: precompute a reachability map (batched IK on a grid of top-down grasp poses), sample only from reachable cells.
- Objects do not overlap; minimum spacing.
- Each world stores object ids, shapes, sizes, poses, colours (for rendering).

### Step 4 — Task templates (2–3 days)
Each template = object-centric parameters + a batchplan program + a task string. Parameters are relative to objects, so the same instance runs in any world.

| Template | Program | Notes |
|---|---|---|
| `reach_above(A)` | `plan` to pose above A | |
| `pick_lift(A)` | `pick` A, lift by h | |
| `pick_place_rel(A, dx, dy)` | `pick` A, `place` at A + offset | |
| `pick_place_on(A, B)` | `pick` A, `place` on top of B | |
| `place_into(A, C)` | `pick` A, release over container C | `falls_into` / place docs |
| `push(A, dir, d)` | approach behind A, `follow` straight line | gripper closed |
| `stack(A, B)` | pick A, place on B | |
| `touch_seq(A, B[, C])` | reach above each in order | multi-waypoint |
| `random_waypoints(n=2–6)` | IP-style: object-centric waypoints, random gripper toggles, `plan`/`follow` between them | biggest source of variety |

- Task string: unique per **instance**, e.g. `"tpl=pick_place_rel id=000123 dx=0.15 dy=0.00"`. Also store a human-readable language string in metadata for prompt-dropout training later.
- Use `join` to connect motions; every motion is collision-checked against the world and held objects.

### Step 5 — Pairs (1 day)
- For each instance: sample K = 5 worlds (same object set and roles, new poses/sizes within ranges), run the program batched over all K.
- Keep instances with **≥ 2** successful episodes; drop the rest. Log failure reasons (batchplan failure kinds) per template.
- Report per template: success rate, mean duration, kept instances.

### Step 6 — Augmentation (1 day)
- **Recoveries:** `datagen.recovery_problems` on ~30% of episodes (perturb 20–80% along, replan to goal). Mark `is_recovery`.
- **Gripper flip:** ~10% of episodes with a wrong open/close for a short span then corrected (re-grasp examples).
- **Speed scale:** random 60–100% of max speed (batchplan default) — keep consistent with real teleop speeds; cap joint speed to the real robot's.

### Step 7 — Export in OB15 format (1–2 days)
- `bp.lerobot.export(...)`, then a mapping pass (or build `Demonstration`s directly) so that:
  - `observation.state` / `action` have **exactly** the `ob15_arms` names and order. For a one-arm export, fill the other arm with its rest pose (constant) or export a one-arm feature set and document it; decide by what the ICL policy loader expects. Head/lift values = the hold pose (constant).
  - Units converted with `urdf_to_lerobot`.
  - fps = real dataset fps (30).
  - Extra columns: `observation.ee_pose` (hand pose in base frame, from FK) for relative-gripper-action policies; `template`, `instance_id`, `is_recovery`, `world_index`.
- Write `meta/ob15_hold.json` (same format as the `hold_from` work) so the hold pose is recorded.
- Write `meta/taskgen.json`: generator version, batchplan version, config, seed, per-instance parameters.

### Step 8 — Rendering (2–3 days)
- Extend `replay_mujoco.py` (copy into `render.py`, keep batchplan's licence header if copied) with a `replay.json` for OB15:
  - `head`: D435i pose from FK at the hold pose (head pan/tilt + lift), 640×360, D435i colour FOV.
  - `wrist_right` (and `wrist_left` if two arms): on the hand frame at the measured wrist-camera offset, Innomaker FOV.
  - Camera keys = the real dataset's image keys.
- **Depth:** render the head camera depth too, store as the real `observation.images.head_depth` (uint16 mm, same shape/encoding as real).
- **Domain randomization** per episode: table and object textures/colours, light count/direction/intensity, camera pose jitter (±1–2 cm, ±2°), slight colour jitter. Keep the gripper mesh realistic (it is in the wrist view).
- Render the OB15 gripper and arm meshes (simplified) so the wrist view matches.
- **Gate:** side-by-side image of a real and a sim frame from the same pose look framed the same (head and wrist).

### Step 9 — Validation (1 day)
- `validate_lerobot.py` on every export; load with this repo's `LeRobotDataset`; feature names/shapes/dtypes equal a real `ob15_arms` dataset (`assert` test).
- 50-step ACT smoke train on sim only, and on sim + one real dataset (shared features).
- **Real-robot replay check:** replay 3 sim episodes' joint actions open-loop on the real OB15 arm, slow, objects absent, E-stop in hand. The arm must follow the same path without hitting limits. This proves the joint mapping.
- Rerun view of a few episodes (cameras + ee pose).

### Step 10 — Scale run (half a day)
- 20 template families × 50 instances × K=5 ≈ 5,000 episodes (before filtering).
- Measure planning time vs rendering time per episode; parallelize rendering over processes.
- Report: episodes kept, failure reasons, disk size, render time per frame.

## 4. Tests (`tools/icl_taskgen/tests/`)
- Joint mapping round trip `lerobot_to_urdf(urdf_to_lerobot(q)) == q`, and FK against stored real poses.
- Scene sampler: objects inside reachable cells, no overlaps, deterministic with a seed.
- Each template: runs on 2 fixed worlds, produces gripper close/open events where expected.
- Pairs: every kept instance has ≥ 2 episodes with identical `task`.
- Export schema equals a real `ob15_arms` dataset's (names, order, dtypes, shapes, fps).
- Render: frames and depth have the real shapes and dtypes.

## 5. Done when
- `icl-taskgen generate --config configs/ob15_right_arm.yaml --out data/icl_sim_v0 --instances 50` produces a validated dataset.
- Tests pass; real-robot replay check passes.
- README documents config, templates, outputs, known gaps.
- Commit on `icl-taskgen` with a GitHub noreply author email; push; report numbers from Step 10.

## 6. Known gaps / later
- Bimanual (combined URDF with `ee_links` for both hands, handover template from `datagen.handover`).
- Mesh objects (ShapeNet/Objaverse) via `grasps_on`.
- Physics checks of grasps (MuJoCo dynamics) for contact-rich templates.
- Point-cloud output for Instant Policy-style models (depth → base-frame points per frame).
- Licence check of any asset (URDFs, textures, meshes) before publishing datasets.

## Prompt to paste into the Claude Code session

> Read `docs/plans/icl_taskgen_batchplan.md` on branch `icl-taskgen` of my fork. Build `tools/icl_taskgen/` step by step, stopping at each gate to report results. Do not add batchplan to LeRobot's own dependencies. Ask me for OB15 measurements you need (arm mount offset, hold pose, camera poses, gripper widths, real joint poses for the FK check) instead of guessing. Commit with my GitHub noreply email and push.
