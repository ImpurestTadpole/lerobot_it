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
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import batchplan as bp
import json

from icl_taskgen.robot import load, load_config
from icl_taskgen.scenes import SceneOptions, Table, _graspable_yaw, cached_reach_map, down_quat, sample_scene, yaw_quat
from icl_taskgen.templates import PickSpec, PlaceSpec, PushSpec, WaypointSpec, pick_lift, pick_place, push, waypoints
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from icl_taskgen.sampling import (  # noqa: E402
    ALL, COLOUR_NAMES, LOADED_GAP, REACH_HEIGHTS, TABLE, hand_over, is_reachable, name_of, reachable_point,
    reachable_spot, waypoint_candidates, yaw_of,
)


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
            # Waypoints over reachable cells inside the map's height band, clear of every object's
            # top, each with two alternatives; yaw kept close to the previous waypoint's.
            chosen_wp, alts, prev = [], [], None
            for _ in range(k):
                cands = waypoint_candidates(reach, rng, scene, prev, 3)
                chosen_wp.append(cands[0])
                alts.append(cands[1:])
                prev = cands[0]
            grip = [float(rng.integers(0, 2)) if rng.random() < 0.3 else None for _ in range(k)]
            spec = WaypointSpec(i, q0, chosen_wp, grip, speed, f"Follow the {k} waypoints.", alternatives=alts)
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
    args = [a for a in args if not a.startswith("--")]
    chosen = [a for a in args if a in ALL] or ALL
    # --no-export: measure yields only, write no dataset.
    # Lifts: --lift-mm N for every template; --future for each template's future-recording lift
    # (config hold.task_lifts_mm.future); otherwise hold.task_lifts_mm.mix (the recordings' 3 mm), for
    # sim that mixes with the existing data.
    cfg_all = load_config("configs/ob15_right_arm.yaml")
    lifts = cfg_all["hold"]["task_lifts_mm"]

    def lift_for(tpl: str) -> float:
        if "--lift-mm" in sys.argv:
            return float(sys.argv[sys.argv.index("--lift-mm") + 1])
        if "--future" in sys.argv:
            return float(lifts["future"].get(tpl, lifts["future"]["default"]))
        return float(lifts["mix"])

    setups = {}

    def setup(lift_mm: float):
        """Robot, device, motion, hand and reach map for a lift (built once per lift)."""
        if lift_mm not in setups:
            arm = load(cfg_all, lift_mm=lift_mm)
            device = arm.device()
            motion = arm.motion
            g = arm.cfg["gripper"]
            gap = LOADED_GAP if g["open_mm"] is None else g["open_mm"] / 1000
            closed = 0.0 if g["closed_mm"] is None else g["closed_mm"] / 1000
            hand = arm.robot.gripper(0, bp.GripperCalibration(gap, closed, {f"{arm.arm}_pinc_open_gripper": g["urdf_closed"]}))
            t = time.perf_counter()
            reach = cached_reach_map(arm, TABLE, heights=REACH_HEIGHTS, yaws=8, ik=motion.goal_ik, device=device,
                                     pitches=motion.grasp_pitches)
            print(f"lift {lift_mm:.0f} mm: reach map {reach.area_m2():.3f} m2 ({time.perf_counter() - t:.0f} s, cached)")
            setups[lift_mm] = (arm, device, motion, hand, reach)
        return setups[lift_mm]

    rng = np.random.default_rng(0)
    summary = []
    for tpl in chosen:
        lift_mm = lift_for(tpl)
        arm, device, motion, hand, reach = setup(lift_mm)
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
        print(f"{tpl:17s} (lift {lift_mm:.0f} mm) {len(done):3d}/{n} in {took:5.1f} s; episodes {np.median(dur) if dur else 0:.1f} s median; "
              f"failures {dict(fails)}")
        # Every failure by stage and kind: the failure class, and for collisions what collided.
        kinds = collections.Counter()
        for r in results:
            if r.demo is not None:
                continue
            kind = r.reason.split("(")[0]
            pairs = re.findall(r'links=\("([^"]+)", "([^"]+)"\)|link="([^"]+)", obstacle=(\d+)', r.reason)
            what = ", ".join(f"{a}/{b}" if a else f"{c}/obstacle {o}" for a, b, c, o in pairs[:2])
            kinds[f"{r.stage.split()[0]}: {kind}{' [' + what + ']' if what else ''}"] += 1
        for k, v in kinds.most_common(12):
            print(f"    {v:3d}  {k}")
        summary.append((tpl, len(done), n))
        if done and "--no-export" not in sys.argv:
            out = Path(f"data/ob15_{tpl}")
            if out.exists():
                shutil.rmtree(out)
            bp.lerobot.export(str(out), arm.robot, worlds, [r.demo for r in done], bp.lerobot.ExportOptions(robot_type="ob15"))
            # The hold pose these episodes were made at (as ob15_arms' hold_from records it).
            hold = {"lift_mm": lift_mm, "head_pan_deg": cfg_all["hold"]["head_pan_deg"],
                    "head_tilt_deg": cfg_all["hold"]["head_tilt_deg"], "other_arm_rest_urdf": cfg_all["hold"]["other_arm_rest"],
                    "template": tpl, "lift_use": "future" if "--future" in sys.argv else "mix"}
            (out / "meta/ob15_hold.json").write_text(json.dumps(hold, indent=2))
            ds = LeRobotDataset(f"local/ob15_{tpl}", root=out)
            print(f"    exported {ds.num_episodes} episodes / {ds.num_frames} frames, e.g. '{done[0].demo.task}'")
    total = sum(d for _, d, _ in summary)
    print(f"total: {total}/{sum(k for _, _, k in summary)} episodes")


if __name__ == "__main__":
    main()
