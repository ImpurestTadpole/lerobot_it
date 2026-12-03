"""Task programs built from batchplan's `plan` and `follow`, batched over problems.

batchplan 0.16's `pick` calls every grasp of a 5-DOF arm out of reach (scripts/diag_so101.py),
though IK solves the top-down grasp poses alone. So picks are composed here instead:

    plan → 10 cm above a top-down grasp           (free-space path, collision-checked)
    follow straight down to the grasp              (hand may touch the box; spin about z free)
    close the gripper                              (held still, gripper channel 1 → 0)
    follow straight up, holding the box            (the box may touch the table it leaves)

The straight moves use `PoseTolerance.axis_aligned`: position and the fingers' axis are held,
spin about the fingers is free, which is the freedom a 5-DOF hand does not have.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import batchplan as bp

# A 5-DOF hand can't hold an arbitrary orientation: position to 1 mm, orientation best effort.
IK5 = bp.IkOptions(seeds=256, iterations=60, rotation_weight=0.02, rotation_tolerance=0.3)
PLAN5 = bp.PlanOptions(goal_ik=IK5)
# Straight moves: within 1 mm of the line, fingers' axis within ~3 deg of the grasp's.
LINE_TOLERANCE = bp.PoseTolerance.axis_aligned(0.001, 0.05)
# Lifting may tilt the fingers more: high above the table near the base, a 5-DOF arm cannot keep
# them vertical (SO-101: lifts stopped 70-75% of the way up at 0.05 rad).
LIFT_TOLERANCE = bp.PoseTolerance.axis_aligned(0.002, 0.25)


@dataclass
class PickSpec:
    """One pick-and-lift problem: a box obstacle of a world, and how to grab it."""

    world: int  # index into the worlds list
    box: int  # obstacle index of the box in that world
    support: int  # obstacle index it rests on (the table)
    start: np.ndarray  # start configuration
    lift: float = 0.08  # meters to lift after the grasp
    approach: float = 0.10  # meters above the grasp the straight move in starts
    speed_scale: float = 1.0  # timing: fraction of the joints' limits
    task: str = "Pick up the box."


@dataclass
class Segment:
    """A timed piece of an episode: joint samples, gripper value, and carried-object poses."""

    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    gripper: np.ndarray  # (samples,) 1 open, 0 closed
    carried: list[bp.Pose] | None = None  # pose of the carried box per sample, or None (resting)


@dataclass
class PickResult:
    spec: PickSpec
    demo: bp.datagen.Demonstration | None = None
    stage: str = ""  # where it failed: "grasps", "plan", "down", "lift"; "" when it worked
    reason: str = ""
    grasp: bp.Pose | None = None  # hand pose in the box's frame, for later templates
    end_q: np.ndarray | None = None
    segments: list[Segment] = field(default_factory=list)


def top_down(grasps: tuple[bp.Pose, ...], box: bp.Obstacle) -> list[bp.Pose]:
    """The grasps whose fingers point down in the world (hand z along world -z)."""
    keep = []
    for g in grasps:
        hand = box.pose.mul_pose(g)
        z = bp.Pose((0, 0, 0), hand.rotation).mul_pose(bp.Pose((0, 0, 1), (0, 0, 0, 1))).position
        if z[2] < -0.99:
            keep.append(g)
    return keep


def _shift(pose: bp.Pose, dz: float) -> bp.Pose:
    p = np.asarray(pose.position, dtype=np.float64) + (0.0, 0.0, dz)
    return bp.Pose(tuple(p), pose.rotation)


def _timed(robot: bp.Robot, path, dt: float, speed: float, gripper: float) -> Segment:
    s = bp.Trajectory(robot, path, speed).sample(1.0 / dt)
    pos, vel, acc = (np.asarray(a, dtype=np.float32) for a in (s.positions, s.velocities, s.accelerations))
    return Segment(pos, vel, acc, np.full(len(pos), gripper, dtype=np.float32))


def _hold(q: np.ndarray, seconds: float, dt: float, g0: float, g1: float) -> Segment:
    n = max(2, round(seconds / dt) + 1)
    pos = np.repeat(np.asarray(q, dtype=np.float32)[None], n, axis=0)
    zero = np.zeros_like(pos)
    return Segment(pos, zero, zero.copy(), np.linspace(g0, g1, n, dtype=np.float32))


def pick_lift(
    device: bp.Device,
    robot: bp.Robot,
    worlds: list[bp.World],
    specs: list[PickSpec],
    hand: bp.Gripper,
    dt: float = 1 / 30,
    gripper_time: float = 0.5,
    grasp_options: bp.ShapeGraspOptions | None = None,
) -> list[PickResult]:
    """Pick up and lift each spec's box, all specs batched per stage. Tries each top-down grasp
    in turn, until one gets through or none is left."""
    grasp_options = grasp_options or bp.ShapeGraspOptions(floor=0.005)
    results = [PickResult(s) for s in specs]
    candidates: list[list[bp.Pose]] = []
    for r in results:
        box = worlds[r.spec.world].obstacles[r.spec.box]
        try:
            candidates.append(top_down(bp.grasps(box, hand, grasp_options), box))
        except bp.Error as e:
            candidates.append([])
            r.stage, r.reason = "grasps", str(e)
        if not candidates[-1] and not r.stage:
            r.stage, r.reason = "grasps", "no top-down grasp fits"

    # Per world: one where the hand may touch the box (moving in), and one without the box where
    # the held box may touch the table (lifting). Uploaded once, indexed like `worlds`.
    hand_links = list(robot.hand_links(0))
    approach_worlds = [w.replace(touch=[*w.touch, bp.Touch(s.box, hand_links)]) for w, s in _per_world(worlds, specs)]
    free = device.upload(worlds)
    touching = device.upload(approach_worlds)
    lift_worlds = [w.without(s.box).replace(touch=[*w.without(s.box).touch, bp.Touch.held(s.support, 0)])
                   for w, s in _per_world(worlds, specs)]
    lifting = device.upload(lift_worlds)

    pending = [i for i, c in enumerate(candidates) if c]
    attempt = 0
    while pending:
        # 1. plan to above the grasp, for every pending spec's candidate `attempt`.
        goals = {}
        for i in pending:
            s, g = specs[i], candidates[i][attempt]
            box = worlds[s.world].obstacles[s.box]
            goals[i] = (g, box.pose.mul_pose(g))
        planned = bp.plan(
            device, free,
            [bp.PlanProblem(specs[i].world, specs[i].start, _shift(goals[i][1], specs[i].approach)) for i in pending],
            PLAN5,
        )
        ok_plan = {}
        for k, i in enumerate(pending):
            if planned.failures[k] is None:
                ok_plan[i] = planned.best(k)
            else:
                results[i].stage, results[i].reason = "plan", str(planned.failures[k])

        # 2. straight down to the grasp.
        down_ids = list(ok_plan)
        downs = bp.follow(
            device, touching,
            [bp.ToolPath(specs[i].world, np.asarray(ok_plan[i])[-1], [goals[i][1]], tolerance=LINE_TOLERANCE)
             for i in down_ids],
        ) if down_ids else None
        ok_down = {}
        for k, i in enumerate(down_ids):
            if downs.stopped[k] is None:
                ok_down[i] = downs.paths[k]
            else:
                results[i].stage, results[i].reason = "down", f"{downs.stopped[k]} at {downs.fraction[k]:.0%}"

        # 3. straight up holding the box (in the world without it; it may touch the table).
        lift_ids = list(ok_down)
        lifts = bp.follow(
            device, lifting,
            [bp.ToolPath(
                specs[i].world, np.asarray(ok_down[i])[-1], [_shift(goals[i][1], specs[i].lift)],
                tolerance=LIFT_TOLERANCE,
                holding=bp.Held(0, worlds[specs[i].world].obstacles[specs[i].box], goals[i][0]),
            ) for i in lift_ids],
        ) if lift_ids else None
        for k, i in enumerate(lift_ids):
            if lifts.stopped[k] is not None:
                results[i].stage, results[i].reason = "lift", f"{lifts.stopped[k]} at {lifts.fraction[k]:.0%}"
                continue
            s, (g, grasp_world) = specs[i], goals[i]
            segs = [
                _timed(robot, ok_plan[i], dt, s.speed_scale, 1.0),
                _timed(robot, ok_down[i], dt, s.speed_scale, 1.0),
            ]
            q_grasp = segs[-1].positions[-1]
            segs.append(_hold(q_grasp, gripper_time, dt, 1.0, 0.0))
            up = _timed(robot, lifts.paths[k], dt, s.speed_scale, 0.0)
            up.carried = [robot.ee_pose(q, 0).mul_pose(g.inverse()) for q in up.positions]
            segs.append(up)
            r = results[i]
            r.stage, r.reason, r.grasp, r.end_q, r.segments = "", "", g, up.positions[-1], segs
            r.demo = _demonstration(s, worlds[s.world].obstacles[s.box].pose, grasp_world, segs, dt)

        attempt += 1
        pending = [i for i in pending if results[i].demo is None and attempt < len(candidates[i])]
    return results


def _per_world(worlds: list[bp.World], specs: list[PickSpec]):
    """(world, the spec that names it) for each world: every world has exactly one spec."""
    by_world = {s.world: s for s in specs}
    assert len(by_world) == len(worlds), "pick_lift wants one spec per world"
    return [(w, by_world[i]) for i, w in enumerate(worlds)]


def _demonstration(spec: PickSpec, box_pose: bp.Pose, goal: bp.Pose, segs: list[Segment], dt: float):
    # Joining segments: each ends where the next starts, so drop the duplicate first sample.
    parts = [segs[0]] + [
        Segment(s.positions[1:], s.velocities[1:], s.accelerations[1:], s.gripper[1:],
                None if s.carried is None else s.carried[1:])
        for s in segs[1:]
    ]
    pos = np.concatenate([p.positions for p in parts])
    vel = np.concatenate([p.velocities for p in parts])
    acc = np.concatenate([p.accelerations for p in parts])
    grip = np.concatenate([p.gripper for p in parts])[:, None]
    poses = []
    for p in parts:
        poses += p.carried if p.carried is not None else [box_pose] * len(p.positions)
    traj = bp.JointTrajectory(dt, dt * (len(pos) - 1), pos, vel, acc)
    return bp.datagen.Demonstration(
        spec.world, spec.task, goal, traj, grip, carried=bp.datagen.Carried(spec.box, poses)
    )
