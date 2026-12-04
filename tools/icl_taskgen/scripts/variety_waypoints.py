"""random_waypoints variety: the old sampler vs the fixed one, and each constraint loosened alone.

    uv run python scripts/variety_waypoints.py [n_scenes] [variant ...]

Every variant runs on the same scenes with the same skeleton per scene (waypoint count, gripper
toggles); only the waypoint placement rules differ. Reported on the successful episodes: waypoint
count, gripper events, fingertip path length, fingertip height range above the table, waypoint
positions relative to objects, yaw change between waypoints, coverage of the reachable table, and
distinct paths (fingertip paths resampled to 20 points, average-linkage clusters cut at 3 cm).
"""

import sys
import time

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

import batchplan as bp
from icl_taskgen.robot import load, load_config
from icl_taskgen.sampling import REACH_HEIGHTS, TABLE, reachable_point, waypoint_candidates, yaw_of
from icl_taskgen.scenes import SceneOptions, cached_reach_map, down_quat, sample_scene
from icl_taskgen.templates import WaypointSpec, waypoints

VARIANTS = {
    # name: (band top above table, object clearance, yaw continuity, collision-free map, alternatives)
    "before (old sampler, old map)": dict(top=0.11, clear=False, cont=False, free_map=False, alts=False, old=True),
    "after (all fixes)": dict(top=0.08, clear=True, cont=True, free_map=True, alts=True, old=False),
    "after, band to 11 cm": dict(top=0.11, clear=True, cont=True, free_map=True, alts=True, old=False),
    "after, no object clearance": dict(top=0.08, clear=False, cont=True, free_map=True, alts=True, old=False),
    "after, random yaw": dict(top=0.08, clear=True, cont=False, free_map=True, alts=True, old=False),
    "after, old map": dict(top=0.08, clear=True, cont=True, free_map=False, alts=True, old=False),
    "after, no alternatives": dict(top=0.08, clear=True, cont=True, free_map=True, alts=False, old=False),
    "after, band 11 cm + random yaw": dict(top=0.11, clear=True, cont=False, free_map=True, alts=True, old=False),
}


def sample_waypoints(v, reach, rng, scene, k):
    """Waypoints for one scene under a variant's rules: (poses, alternatives or None)."""
    lo = min(reach.heights) + 0.01 if v["old"] else min(reach.heights) + 0.005
    if v["old"]:  # the old rule: any reachable cell, random reachable yaw, up to `top`
        return [reachable_point(reach, rng, (lo, v["top"])) for _ in range(k)], None
    poses, alts, prev = [], [], None
    for _ in range(k):
        cands = []
        for _ in range(200):
            if len(cands) == (3 if v["alts"] else 1):
                break
            c = waypoint_candidates(reach, rng, scene if v["clear"] else _empty(scene), prev if v["cont"] else None, 1)[0]
            if v["top"] > max(reach.heights):  # widen the band: redraw the height up to `top`
                z = reach.table.top_z + rng.uniform(lo, v["top"])
                c = bp.Pose((c.position[0], c.position[1], float(z)), c.rotation)
            cands.append(c)
        poses.append(cands[0])
        alts.append(cands[1:])
        prev = cands[0]
    return poses, (alts if v["alts"] else None)


class _empty:
    """A scene stand-in with no objects (no clearance rule)."""

    def __init__(self, scene):
        self.objects = []


def metrics(arm, reach, scenes, specs, results):
    r = arm.robot
    top = reach.table.top_z
    out = {"wz": [], "k": [], "grip": [], "length": [], "zmin": [], "zmax": [], "dist": [], "over": [], "dyaw": [], "paths": [], "cells": set()}
    for sc, sp, res in zip(scenes, specs, results):
        if res.demo is None:
            continue
        pos = np.asarray(res.demo.trajectory.positions)
        tcp = np.array([r.ee_pose(q, 0).position for q in pos])
        out["k"].append(len(sp.waypoints))
        g = np.asarray(res.demo.gripper)[:, 0]
        out["grip"].append(int(np.sum(np.abs(np.diff(g)) > 0) and np.sum(np.abs(np.diff(np.round(g))) > 0)))
        out["length"].append(float(np.sum(np.linalg.norm(np.diff(tcp, axis=0), axis=1))))
        out["zmin"].append(float(tcp[:, 2].min() - top))
        out["zmax"].append(float(tcp[:, 2].max() - top))
        yaws = [yaw_of(w) for w in sp.waypoints]
        out["dyaw"] += [abs((b - a + np.pi / 2) % np.pi - np.pi / 2) for a, b in zip(yaws[:-1], yaws[1:])]
        for w in sp.waypoints:
            out["wz"].append(float(w.position[2] - top))
            xy = np.asarray(w.position[:2])
            d = [np.hypot(*(xy - np.asarray(o.pose.position[:2]))) for o in sc.objects]
            if d:
                k = int(np.argmin(d))
                out["dist"].append(d[k])
                out["over"].append(d[k] < sc.objects[k].footprint())
            i = int(np.round((xy[0] - reach.xs[0]) / reach.cell))
            j = int(np.round((xy[1] - reach.ys[0]) / reach.cell))
            out["cells"].add((i, j))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(tcp, axis=0), axis=1))])
        u = np.linspace(0, s[-1], 20)
        out["paths"].append(np.stack([np.interp(u, s, tcp[:, a]) for a in range(3)], axis=1).ravel())
    return out


def clusters(paths, cut=0.03):
    if len(paths) < 2:
        return len(paths)
    X = np.asarray(paths)
    d = pdist(X, lambda a, b: float(np.mean(np.linalg.norm(a.reshape(20, 3) - b.reshape(20, 3), axis=1))))
    return int(fcluster(linkage(d, "average"), cut, criterion="distance").max())


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(args[0]) if args and args[0].isdigit() else 120
    chosen = [v for v in VARIANTS if not args[1:] or any(a in v for a in args[1:])]
    cfg = load_config("configs/ob15_right_arm.yaml")
    arm = load(cfg, lift_mm=cfg["hold"]["task_lifts_mm"]["mix"])
    device, motion = arm.device(), arm.motion
    maps = {}
    for free in (True, False):
        maps[free] = cached_reach_map(arm, TABLE, heights=REACH_HEIGHTS, yaws=8, ik=motion.goal_ik, device=device,
                                      pitches=motion.grasp_pitches, collision_free=free)
        print(f"reach map ({'collision-free seeds' if free else 'any converged seed'}): {maps[free].area_m2():.3f} m2")
    # The same scenes and skeletons (waypoint count, gripper toggles) for every variant.
    srng = np.random.default_rng(0)
    opts = SceneOptions(task_objects=(1, 3), edge=0.005, height=(0.03, 0.05))
    scenes, skel = [], []
    while len(scenes) < n:
        try:
            scenes.append(sample_scene(srng, maps[True], opts))
        except ValueError:
            continue
        k = int(srng.integers(2, 7))
        skel.append((k, [float(srng.integers(0, 2)) if srng.random() < 0.3 else None for _ in range(k)]))
    worlds = [s.world() for s in scenes]
    total_cells = int(maps[True].reachable().sum())
    print(f"{n} scenes; reachable table {total_cells} cells of {maps[True].cell * 100:.0f} cm\n")
    header = (f"{'variant':32s} {'ok':>7s} {'wp/ep':>6s} {'grip ev':>7s} {'path m':>11s} {'waypoint z 5-95%':>17s} "
              f"{'wp-obj cm':>9s} {'over obj':>8s} {'dyaw deg':>8s} {'cells':>5s} {'paths':>9s}")
    print(header)
    for name in chosen:
        v = VARIANTS[name]
        reach = maps[v["free_map"]]
        rng = np.random.default_rng(1)
        specs = []
        for i, (sc, (k, grip)) in enumerate(zip(scenes, skel)):
            poses, alts = sample_waypoints(v, reach, rng, sc, k)
            specs.append(WaypointSpec(i, arm.robot.default_q, poses, list(grip), 0.8, "wp", alternatives=alts))
        t = time.perf_counter()
        results = waypoints(device, arm.robot, worlds, specs, motion=motion)
        m = metrics(arm, reach, scenes, specs, results)
        ok = sum(r.demo is not None for r in results)
        L = np.asarray(m["length"])
        print(f"{name:32s} {ok:3d}/{n:<3d} {np.mean(m['k']):6.2f} {np.mean(m['grip']):7.2f} "
              f"{np.median(L):5.2f} ({np.percentile(L, 10):.2f}-{np.percentile(L, 90):.2f}) "
              f"{np.percentile(m['wz'], 5):6.3f}..{np.percentile(m['wz'], 95):.3f} (sd {np.std(m['wz']):.3f}) "
              f"{100 * np.median(m['dist']):9.1f} {np.mean(m['over']):8.0%} {np.degrees(np.mean(m['dyaw'])):8.1f} "
              f"{len(m['cells']):5d} {clusters(m['paths']):4d}/{ok:<4d}  ({time.perf_counter() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
