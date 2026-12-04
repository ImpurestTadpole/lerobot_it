"""Step 4 on the OB15: every template on random reach-guided scenes, batched; yield and failures.

    uv run python scripts/run_ob15_templates.py [n_per_template] [template ...]

Templates: reach_above, touch_seq, random_waypoints, pick_lift, pick_place_rel, stack, push.
Each runs on its own n scenes (the recordings' table: top z 0.59 in base_link, from the robot's
front edge out) at the config's hold pose. Prints per template: success, failure stages, episode
duration; exports each template's episodes under data/ob15_<template> (validate with
third_party/batchplan/scripts/validate_lerobot.py). The PincOpen gap is a stand-in (LOADED_GAP)
until the config's gripper widths are measured.
"""

import collections
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import batchplan as bp
from icl_taskgen.robot import load
from icl_taskgen.scenes import SceneOptions, Table, _graspable_yaw, cached_reach_map, down_quat, sample_scene, yaw_quat
from icl_taskgen.templates import PickSpec, PlaceSpec, PushSpec, WaypointSpec, pick_lift, pick_place, push, waypoints
from lerobot.datasets.lerobot_dataset import LeRobotDataset

LOADED_GAP = 0.06  # m, stand-in for the PincOpen's measured open gap
# The recordings' table (scripts/probe_real_fk.py: top z 0.597-0.623 in base_link), reached from the
# robot's front edge out. The reach map's heights bound every hand target above it.
TABLE = Table(top_z=0.59, x=(0.0, 0.45), y=(-0.40, 0.10))
REACH_HEIGHTS = (0.015, 0.05, 0.08)
COLOUR_NAMES = ["red", "blue", "yellow", "green", "purple", "orange"]
ALL = ["reach_above", "touch_seq", "random_waypoints", "pick_lift", "pick_place_rel", "stack", "push"]


def name_of(o) -> str:
    from icl_taskgen.scenes import COLOURS

    return f"{COLOUR_NAMES[COLOURS.index(o.colour)]} {'block' if o.shape == 'box' else 'cylinder'}"


def hand_over(reach, rng, o, height: float, jitter: float = 0.0) -> bp.Pose:
    """A fingers-down hand pose `height` above object `o`'s top, at a yaw the arm reaches there. The
    height is clamped into the reach map's band above the table (tall objects get a lower hover)."""
    xy = np.asarray(o.pose.position[:2]) + rng.uniform(-jitter, jitter, 2)
    yaws = reach.reachable_yaws(float(xy[0]), float(xy[1]))
    yaw = float(rng.choice(yaws)) if len(yaws) else float(rng.uniform(-np.pi / 2, np.pi / 2))
    top = o.pose.position[2] + o.size[-1]
    z = min(top + height, reach.table.top_z + max(reach.heights) + 0.01)
    return bp.Pose((float(xy[0]), float(xy[1]), float(max(z, top + 0.01))), down_quat(yaw))


def reachable_point(reach, rng, height: tuple[float, float]) -> bp.Pose:
    """A fingers-down hand pose over a reachable cell, `height` above the table, at a reachable yaw."""
    cells = np.argwhere(reach.reachable())
    i, j = cells[rng.integers(len(cells))]
    xy = np.array([reach.xs[i], reach.ys[j]]) + rng.uniform(-0.5, 0.5, 2) * reach.cell
    yaws = reach.reachable_yaws(float(xy[0]), float(xy[1]))
    yaw = float(rng.choice(yaws)) if len(yaws) else 0.0
    return bp.Pose((float(xy[0]), float(xy[1]), float(reach.table.top_z + rng.uniform(*height))), down_quat(yaw))


def is_reachable(reach, xy) -> bool:
    i = int(np.round((xy[0] - reach.xs[0]) / reach.cell))
    j = int(np.round((xy[1] - reach.ys[0]) / reach.cell))
    r = reach.reachable()
    return 0 <= i < r.shape[0] and 0 <= j < r.shape[1] and bool(r[i, j])


def reachable_spot(reach, rng, avoid, min_gap: float):
    """A reachable table cell centre at least `min_gap` from every (x, y, radius) in `avoid`."""
    cells = np.argwhere(reach.reachable())
    for _ in range(200):
        i, j = cells[rng.integers(len(cells))]
        xy = np.array([reach.xs[i], reach.ys[j]]) + rng.uniform(-0.5, 0.5, 2) * reach.cell
        if all(np.hypot(*(xy - a[:2])) >= a[2] + min_gap for a in avoid):
            return xy
    return None


def build(tpl, arm, reach, rng, n):
    """(worlds, specs, run) for `n` scenes of template `tpl`."""
    q0 = arm.robot.default_q
    worlds, specs = [], []
    need_two = tpl in ("touch_seq", "stack")
    # Objects 3-5 cm tall: a grasp 2 cm below the top plus a 5 cm approach stays in the map's band.
    opts = SceneOptions(task_objects=(2, 3) if need_two else (1, 3), edge=0.005, height=(0.03, 0.05),
                        cylinder_share=0.0 if tpl == "stack" else 0.3)
    while len(specs) < n:
        try:
            scene = sample_scene(rng, reach, opts)
        except ValueError:
            continue
        tasks = [o for o in scene.objects if o.role == "task"]
        if need_two and len(tasks) < 2:
            continue
        w, i = scene.world(), len(specs)
        speed = float(rng.uniform(0.6, 1.0))
        a = tasks[0]
        if tpl == "reach_above":
            spec = WaypointSpec(i, q0, [hand_over(reach, rng, a, rng.uniform(0.03, 0.06))], [None], speed,
                                f"Move the gripper above the {name_of(a)}.")
        elif tpl == "touch_seq":
            order = [tasks[k] for k in rng.permutation(len(tasks))]
            spec = WaypointSpec(i, q0, [hand_over(reach, rng, o, 0.04) for o in order], [None] * len(order), speed,
                                "Move the gripper above the " + ", then the ".join(name_of(o) for o in order) + ".")
        elif tpl == "random_waypoints":
            k = int(rng.integers(2, 7))
            # Waypoints over reachable cells, inside the map's height band (not around any object:
            # distractors may lie out of reach).
            poses = [reachable_point(reach, rng, (min(REACH_HEIGHTS) + 0.01, max(REACH_HEIGHTS) + 0.03)) for _ in range(k)]
            grip = [float(rng.integers(0, 2)) if rng.random() < 0.3 else None for _ in range(k)]
            spec = WaypointSpec(i, q0, poses, grip, speed, f"Follow the {k} waypoints.")
        elif tpl == "pick_lift":
            spec = PickSpec(i, scene.index(a.name), 0, q0, approach=0.05, lift=0.05, speed_scale=speed,
                            task=f"Pick up the {name_of(a)}.")
        elif tpl == "pick_place_rel":
            avoid = [(*np.asarray(o.pose.position[:2]), o.footprint()) for o in scene.objects]
            xy = reachable_spot(reach, rng, avoid, a.footprint() + 0.01)
            if xy is None or np.hypot(*(xy - np.asarray(a.pose.position[:2]))) < 0.05:
                continue
            yaw = _graspable_yaw(rng, reach, xy, a.shape, a.size, float(rng.uniform(-np.pi, np.pi)))
            place = bp.Pose((float(xy[0]), float(xy[1]), a.pose.position[2]), yaw_quat(yaw))
            dx, dy = (xy - np.asarray(a.pose.position[:2])) * 100
            spec = PlaceSpec(PickSpec(i, scene.index(a.name), 0, q0, approach=0.05, lift=0.05, speed_scale=speed), place,
                             approach=0.05, task=f"Move the {name_of(a)} {dx:+.0f} cm forward, {dy:+.0f} cm left.")
        elif tpl == "stack":
            b = tasks[1]
            if a.shape != "box" or b.shape != "box":
                continue
            z = b.pose.position[2] + b.size[2] + a.size[2]
            place = bp.Pose((float(b.pose.position[0]), float(b.pose.position[1]), float(z)), b.pose.rotation)
            spec = PlaceSpec(PickSpec(i, scene.index(a.name), 0, q0, approach=0.05, lift=0.08, speed_scale=speed), place,
                             approach=0.05, support=scene.index(b.name), task=f"Stack the {name_of(a)} on the {name_of(b)}.")
        elif tpl == "push":
            half = np.array(a.size if a.shape == "box" else (a.size[0], a.size[0], a.size[1]))
            # A heading and distance whose start (behind the box) and end both lie on reachable
            # cells: the push is scaled to the reachable patch.
            c = np.asarray(a.pose.position[:2])
            found = None
            for _ in range(40):
                heading = float(rng.uniform(-np.pi, np.pi))
                d = float(rng.uniform(0.03, 0.06))
                u = np.array([np.cos(heading), np.sin(heading)])
                if is_reachable(reach, c - (np.max(half[:2]) + 0.03) * u) and is_reachable(reach, c + d * u):
                    found = (heading, d)
                    break
            if found is None:
                continue
            heading, d = found
            spec = PushSpec(i, scene.index(a.name), q0, half, heading, d, speed_scale=speed,
                            task=f"Push the {name_of(a)} {d * 100:.0f} cm.")
        worlds.append(w)
        specs.append(spec)
    return worlds, specs


def main() -> None:
    args = sys.argv[1:]
    n = int(args[0]) if args and args[0].isdigit() else 40
    if "--lift-mm" in args:
        args = [a for k, a in enumerate(args) if k != args.index("--lift-mm") + 1]
    chosen = [a for a in args if a in ALL] or ALL
    # --no-export: measure yields only, write no dataset.
    # --lift-mm N: the hold lift (default the config's, the recordings' 3 mm, for sim that mixes with
    # the real data; the reach-best lift for data meant to go with future recordings).
    lift = float(sys.argv[sys.argv.index("--lift-mm") + 1]) if "--lift-mm" in sys.argv else None
    arm = load("configs/ob15_right_arm.yaml", lift_mm=lift)
    print(f"hold lift {1000 * arm.lift_m:.0f} mm")
    device = arm.device()
    motion = arm.motion
    cfg = arm.cfg["gripper"]
    gap = LOADED_GAP if cfg["open_mm"] is None else cfg["open_mm"] / 1000
    closed = 0.0 if cfg["closed_mm"] is None else cfg["closed_mm"] / 1000
    hand = arm.robot.gripper(0, bp.GripperCalibration(gap, closed, {f"{arm.arm}_pinc_open_gripper": cfg["urdf_closed"]}))
    t = time.perf_counter()
    reach = cached_reach_map(arm, TABLE, heights=REACH_HEIGHTS, yaws=8, ik=motion.goal_ik, device=device,
                             pitches=motion.grasp_pitches)
    print(f"reach map: {reach.area_m2():.3f} m² ({time.perf_counter() - t:.0f} s, cached under data/cache)")
    rng = np.random.default_rng(0)
    summary = []
    for tpl in chosen:
        worlds, specs = build(tpl, arm, reach, rng, n)
        t = time.perf_counter()
        if tpl in ("reach_above", "touch_seq", "random_waypoints"):
            results = waypoints(device, arm.robot, worlds, specs, motion=motion)
        elif tpl == "pick_lift":
            results = pick_lift(device, arm.robot, worlds, specs, hand, motion=motion)
        elif tpl in ("pick_place_rel", "stack"):
            results = pick_place(device, arm.robot, worlds, specs, hand, motion=motion)
        else:
            results = push(device, arm.robot, worlds, specs, motion=motion)
        took = time.perf_counter() - t
        done = [r for r in results if r.demo is not None]
        fails = collections.Counter(r.stage.split(" ")[0] for r in results if r.demo is None)
        dur = [r.demo.trajectory.duration for r in done]
        print(f"{tpl:17s} {len(done):3d}/{n} in {took:5.1f} s; episodes {np.median(dur) if dur else 0:.1f} s median; "
              f"failures {dict(fails)}")
        for r in [r for r in results if r.demo is None][:2]:
            print(f"    e.g. {r.stage}: {r.reason[:140]}")
        summary.append((tpl, len(done), n))
        if done and "--no-export" not in sys.argv:
            out = Path(f"data/ob15_{tpl}")
            if out.exists():
                shutil.rmtree(out)
            bp.lerobot.export(str(out), arm.robot, worlds, [r.demo for r in done], bp.lerobot.ExportOptions(robot_type="ob15"))
            ds = LeRobotDataset(f"local/ob15_{tpl}", root=out)
            print(f"    exported {ds.num_episodes} episodes / {ds.num_frames} frames, e.g. '{done[0].demo.task}'")
    total = sum(d for _, d, _ in summary)
    print(f"total: {total}/{sum(k for _, _, k in summary)} episodes")


if __name__ == "__main__":
    main()
