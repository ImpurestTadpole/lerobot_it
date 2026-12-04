"""Sampling inside the OB15 arm's reach: hand poses, waypoints and spots on reachable table cells.

Shared by scripts/run_ob15_templates.py (one scene per spec) and icl_taskgen.pairs (template
instances realised in several worlds).
"""

from __future__ import annotations

import numpy as np

import batchplan as bp

from .scenes import Table, down_quat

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


def yaw_of(pose: bp.Pose) -> float:
    """The yaw of a fingers-down pose built by down_quat (Rz(yaw) Rx(pi)): (cos y/2, sin y/2, 0, 0)."""
    x, y = pose.rotation[0], pose.rotation[1]
    return float(2 * np.arctan2(y, x))


# Waypoint heights above the table, and whether consecutive waypoints keep a close yaw. Chosen from
# scripts/variety_waypoints.py (120 scenes, 23 mm lift): the strict sampler (heights to the reach
# map's 8 cm, yaw kept close) succeeded 119/120 but cut the yaw change between waypoints from 43 to
# 13 deg and the heights to 2.4-7.8 cm; heights to 11 cm with a random reachable yaw keep 114/120
# and restore both (43 deg, 2.5-10.5 cm). Object clearance and the alternatives stay.
WAYPOINT_TOP = 0.11
YAW_CONTINUITY = False


def waypoint_candidates(reach, rng, scene, prev: bp.Pose | None, n: int) -> list[bp.Pose]:
    """`n` fingers-down poses over reachable cells, inside the reach map's height band, clear of
    the objects (over an object's footprint, 3 cm above its top), at the reachable yaw closest to the
    previous waypoint's (a parallel gripper repeats every half turn)."""
    lo, hi = min(reach.heights) + 0.005, max(WAYPOINT_TOP, max(reach.heights))
    cells = np.argwhere(reach.reachable())
    out = []
    for _ in range(200):
        if len(out) == n:
            break
        i, j = cells[rng.integers(len(cells))]
        xy = np.array([reach.xs[i], reach.ys[j]]) + rng.uniform(-0.5, 0.5, 2) * reach.cell
        z = reach.table.top_z + rng.uniform(lo, hi)
        blocked = False
        for o in scene.objects:
            top = o.pose.position[2] + o.size[-1]
            if np.hypot(*(xy - np.asarray(o.pose.position[:2]))) < o.footprint() + 0.03 and z < top + 0.03:
                blocked = True
                break
        if blocked or z > reach.table.top_z + hi + 1e-6:
            continue
        yaws = reach.reachable_yaws(float(xy[0]), float(xy[1]))
        if not len(yaws):
            continue
        if prev is None or not YAW_CONTINUITY:
            yaw = float(rng.choice(yaws))
        else:
            p = yaw_of(prev)
            d = np.abs((yaws - p + np.pi / 2) % np.pi - np.pi / 2)
            yaw = float(yaws[np.argmin(d)])
        out.append(bp.Pose((float(xy[0]), float(xy[1]), float(z)), down_quat(yaw)))
    while len(out) < n:  # crowded scene: repeat the last good one
        out.append(out[-1] if out else reachable_point(reach, rng, (lo, hi)))
    return out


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


