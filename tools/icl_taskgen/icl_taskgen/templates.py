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
TILT = 0.15  # rad, ~9 deg: the OB15's one tilt allowance for every top-down step
TOPDOWN_IK = bp.IkOptions(seeds=256, iterations=60, rotation_tolerance=TILT)


@dataclass(frozen=True)
class Motion:
    """How strictly a robot's top-down steps hold the fingers' direction.

    `goal_ik` solves the plan's goal above a grasp; `line` and `lift` are the straight moves'
    tolerances (down/along, and carrying up or retreating). The defaults suit the SO-101, whose
    hand frame is not aligned with its fingers: a relaxed goal IK, lines held to 0.05 rad, lifts to
    0.25 (lifts stopped 70-75% of the way up at 0.05). OB15_MOTION uses one tilt for all three:
    with a looser goal IK than line tolerance, the OB15's plans landed tilted where the straight
    move down could not start (13 of 40 picks).
    """

    goal_ik: bp.IkOptions = field(default_factory=lambda: IK5)
    line: bp.PoseTolerance = field(default_factory=lambda: bp.PoseTolerance.axis_aligned(0.001, 0.05))
    lift: bp.PoseTolerance = field(default_factory=lambda: bp.PoseTolerance.axis_aligned(0.002, 0.25))
    # Grasps tilted about the closing axis (radians), tried in this order after each top-down
    # grasp's own: the pads still close across the same faces, the approach comes in at an angle.
    grasp_pitches: tuple[float, ...] = (0.0,)

    @property
    def plan(self) -> bp.PlanOptions:
        return bp.PlanOptions(goal_ik=self.goal_ik)


SO101_MOTION = Motion()
OB15_MOTION = Motion(TOPDOWN_IK, bp.PoseTolerance.axis_aligned(0.001, TILT), bp.PoseTolerance.axis_aligned(0.002, TILT))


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


def tilted(grasps: list[bp.Pose], pitches: tuple[float, ...]) -> list[bp.Pose]:
    """Each grasp turned by each pitch about its closing axis (hand y, through the grasp point):
    the fingers lean while the pads keep to the same faces. Smallest tilt first."""
    out = []
    for p in sorted(pitches, key=abs):
        turn = bp.Pose((0.0, 0.0, 0.0), (0.0, float(np.sin(p / 2)), 0.0, float(np.cos(p / 2))))
        out += [g.mul_pose(turn) for g in grasps]
    return out


def _back(pose: bp.Pose, d: float) -> bp.Pose:
    """`pose` moved `d` back along its own z, against the fingers: the start of a straight move in
    (straight up for a top-down grasp, along the fingers for a tilted one)."""
    return pose.mul_pose(bp.Pose((0.0, 0.0, -d), (0.0, 0.0, 0.0, 1.0)))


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
    motion: Motion = SO101_MOTION,
) -> list[PickResult]:
    """Pick up and lift each spec's box, all specs batched per stage. Tries each top-down grasp, then
    the same grasps tilted by `motion.grasp_pitches`, until one gets through or none is left. The
    straight move in follows the fingers; the lift is straight up."""
    grasp_options = grasp_options or bp.ShapeGraspOptions(floor=0.005)
    results = [PickResult(s) for s in specs]
    candidates: list[list[bp.Pose]] = []
    for r in results:
        box = worlds[r.spec.world].obstacles[r.spec.box]
        try:
            candidates.append(tilted(top_down(bp.grasps(box, hand, grasp_options), box), motion.grasp_pitches))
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
            [bp.PlanProblem(specs[i].world, specs[i].start, _back(goals[i][1], specs[i].approach)) for i in pending],
            motion.plan,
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
            [bp.ToolPath(specs[i].world, np.asarray(ok_plan[i])[-1], [goals[i][1]], tolerance=motion.line)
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
                tolerance=motion.lift,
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


def _follow(device, uploaded, ids, results, stage, path_of) -> dict:
    """`follow` the paths of `ids` as one batch; record stops on `results` under `stage`."""
    if not ids:
        return {}
    out = bp.follow(device, uploaded, [path_of(i) for i in ids])
    done = {}
    for k, i in enumerate(ids):
        if out.stopped[k] is None:
            done[i] = out.paths[k]
        else:
            results[i].stage, results[i].reason = stage, f"{out.stopped[k]} at {out.fraction[k]:.0%}"
    return done


def _world_with_moved_box(world: bp.World, box_index: int, moved: bp.Obstacle, hand_links: list[str]) -> bp.World:
    """`world` with its box replaced by `moved` (appended last), the hand allowed to touch it."""
    rest = world.without(box_index)
    return rest.replace(
        obstacles=[*rest.obstacles, moved], touch=[*rest.touch, bp.Touch(len(rest.obstacles), hand_links)]
    )


# ── Place ──────────────────────────────────────────────────────────────────────────────────────


@dataclass
class PlaceSpec:
    """Pick a box up, then set it down with its centre and yaw at `place` (upright, resting)."""

    pick: PickSpec
    place: bp.Pose
    approach: float = 0.08  # meters above the place pose the straight move down starts
    task: str = "Put the box down at the target."
    # What it is set down on (an obstacle index of the world): the table by default (the pick's
    # support), or another object to stack on.
    support: int | None = None

    @property
    def place_support(self) -> int:
        """The support's index once the picked object is out of the world (world.without)."""
        b = self.pick.support if self.support is None else self.support
        return b - 1 if b > self.pick.box else b

    @property
    def world(self) -> int:
        return self.pick.world

    @property
    def box(self) -> int:
        return self.pick.box


def pick_place(
    device: bp.Device,
    robot: bp.Robot,
    worlds: list[bp.World],
    specs: list[PlaceSpec],
    hand: bp.Gripper,
    dt: float = 1 / 30,
    gripper_time: float = 0.5,
    motion: Motion = SO101_MOTION,
) -> list[PickResult]:
    """`pick_lift`, then carry (planned, holding the box), lower straight onto the support (the
    table, or another object: `PlaceSpec.support`), open,
    and back off straight up. Results carry the PlaceSpec in `spec`; stages "carry", "lower" and
    "retreat" are added to pick's."""
    picks = pick_lift(device, robot, worlds, [s.pick for s in specs], hand, dt, gripper_time, motion=motion)
    results = [PickResult(s, stage=p.stage, reason=p.reason) for s, p in zip(specs, picks)]
    ids = [i for i, p in enumerate(picks) if p.demo is not None]
    if not ids:
        return results
    hand_links = list(robot.hand_links(0))
    pairs = _per_world(worlds, specs)
    # Carry without the box, nothing may touch; lower with the held box allowed onto its support;
    # retreat with the box where it was set down, the hand allowed to touch it.
    carry_w = device.upload([w.without(s.box) for w, s in pairs])
    lower_w = device.upload([
        w.without(s.box).replace(touch=[*w.without(s.box).touch, bp.Touch.held(s.place_support, 0)]) for w, s in pairs
    ])
    retreat_w = device.upload([
        _world_with_moved_box(w, s.box, w.obstacles[s.box].placed(s.place), hand_links) for w, s in pairs
    ])

    def held(i: int) -> bp.Held:
        return bp.Held(0, worlds[specs[i].world].obstacles[specs[i].box], picks[i].grasp)

    def hand_at_place(i: int) -> bp.Pose:
        return specs[i].place.mul_pose(picks[i].grasp)

    carry = bp.plan(device, carry_w, [
        bp.PlanProblem(specs[i].world, picks[i].end_q, _shift(hand_at_place(i), specs[i].approach), holding=held(i))
        for i in ids
    ], motion.plan)
    carried = {}
    for k, i in enumerate(ids):
        if carry.failures[k] is None:
            carried[i] = carry.best(k)
        else:
            results[i].stage, results[i].reason = "carry", str(carry.failures[k])
    lowered = _follow(device, lower_w, list(carried), results, "lower", lambda i: bp.ToolPath(
        specs[i].world, np.asarray(carried[i])[-1], [hand_at_place(i)], tolerance=motion.lift, holding=held(i)))
    retreats = _follow(device, retreat_w, list(lowered), results, "retreat", lambda i: bp.ToolPath(
        specs[i].world, np.asarray(lowered[i])[-1], [_back(hand_at_place(i), specs[i].approach)],
        tolerance=motion.lift))
    for i in retreats:
        s, g, speed = specs[i], picks[i].grasp, specs[i].pick.speed_scale
        segs = list(picks[i].segments)
        for path in (carried[i], lowered[i]):
            seg = _timed(robot, path, dt, speed, 0.0)
            seg.carried = [robot.ee_pose(q, 0).mul_pose(g.inverse()) for q in seg.positions]
            segs.append(seg)
        opened = _hold(segs[-1].positions[-1], gripper_time, dt, 0.0, 1.0)
        back = _timed(robot, retreats[i], dt, speed, 1.0)
        for seg in (opened, back):
            seg.carried = [s.place] * len(seg.positions)
            segs.append(seg)
        r = results[i]
        r.stage, r.reason, r.grasp, r.end_q, r.segments = "", "", g, back.positions[-1], segs
        r.demo = _demonstration(s, worlds[s.world].obstacles[s.box].pose, s.place, segs, dt)
    return results


# ── Push ───────────────────────────────────────────────────────────────────────────────────────


@dataclass
class PushSpec:
    """Push a box `distance` meters along world heading `angle` (rad, about z) with the fingertips."""

    world: int
    box: int
    start: np.ndarray
    half_size: np.ndarray  # the box's half extents in its own frame
    angle: float
    distance: float
    standoff: float = 0.02  # meters between the fingers and the box's back face before pushing
    above: float = 0.06  # meters above the push height the straight move down starts
    finger_radius: float = 0.008  # meters from the hand frame's axis to the fingers' pushing face
    speed_scale: float = 1.0
    task: str = "Push the box."


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _down_with_yaw(yaw: float):
    """Hand z down (half turn about x), then turned `yaw` about world z."""
    return _quat_mul((0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)), (1.0, 0.0, 0.0, 0.0))


def _axes(pose: bp.Pose) -> tuple[np.ndarray, np.ndarray]:
    """World directions of a pose's x and y axes."""
    rot = bp.Pose((0, 0, 0), pose.rotation)
    return tuple(np.asarray(rot.mul_pose(bp.Pose(v, (0, 0, 0, 1))).position, dtype=np.float64)
                 for v in ((1, 0, 0), (0, 1, 0)))


def push(
    device: bp.Device,
    robot: bp.Robot,
    worlds: list[bp.World],
    specs: list[PushSpec],
    dt: float = 1 / 30,
    motion: Motion = SO101_MOTION,
) -> list[PickResult]:
    """Plan to above the point behind the box, move straight down beside it, push straight along
    the heading (the box moves with the fingers once they reach it), then back off straight up.
    The gripper stays open, as the robot model is locked; the fingertips push at mid-height."""
    results = [PickResult(s) for s in specs]
    tip = float(robot.tip(0))
    geo = {}
    for i, s in enumerate(specs):
        box = worlds[s.world].obstacles[s.box]
        c = np.asarray(box.pose.position, dtype=np.float64)
        ux, uy = _axes(box.pose)
        d = np.array([np.cos(s.angle), np.sin(s.angle), 0.0])
        h = np.asarray(s.half_size, dtype=np.float64)
        back = abs(d @ ux) * h[0] + abs(d @ uy) * h[1] + s.finger_radius + s.standoff
        rot = _down_with_yaw(s.angle)
        # Hand frame `tip` above the box's centre: the fingertips (tip past it, down) at mid-height.
        pre = bp.Pose(tuple(c - back * d + (0.0, 0.0, tip)), rot)
        end = bp.Pose(tuple(np.asarray(pre.position) + (s.standoff + s.distance) * d), rot)
        moved = box.placed(bp.Pose(tuple(c + s.distance * d), box.pose.rotation))
        geo[i] = (pre, end, d, box, moved)

    pairs = _per_world(worlds, specs)
    free = device.upload(worlds)
    no_box = device.upload([w.without(s.box) for w, s in pairs])
    hand_links = list(robot.hand_links(0))
    after = device.upload([_world_with_moved_box(w, s.box, geo[s.world][4], hand_links) for w, s in pairs])

    planned = bp.plan(device, free, [
        bp.PlanProblem(s.world, s.start, _shift(geo[i][0], s.above)) for i, s in enumerate(specs)
    ], motion.plan)
    above = {}
    for i in range(len(specs)):
        if planned.failures[i] is None:
            above[i] = planned.best(i)
        else:
            results[i].stage, results[i].reason = "plan", str(planned.failures[i])
    downs = _follow(device, free, list(above), results, "down", lambda i: bp.ToolPath(
        specs[i].world, np.asarray(above[i])[-1], [geo[i][0]], tolerance=motion.line))
    pushes = _follow(device, no_box, list(downs), results, "push", lambda i: bp.ToolPath(
        specs[i].world, np.asarray(downs[i])[-1], [geo[i][1]], tolerance=motion.line))
    ups = _follow(device, after, list(pushes), results, "retreat", lambda i: bp.ToolPath(
        specs[i].world, np.asarray(pushes[i])[-1], [_shift(geo[i][1], specs[i].above)], tolerance=motion.lift))
    for i in ups:
        s = specs[i]
        pre, _, d, box, moved = geo[i]
        segs = [_timed(robot, p, dt, s.speed_scale, 1.0) for p in (above[i], downs[i], pushes[i], ups[i])]
        for seg in segs[:2]:
            seg.carried = [box.pose] * len(seg.positions)
        # The box moves once the fingers have closed the standoff, with them along d.
        p0, c0 = np.asarray(pre.position, dtype=np.float64), np.asarray(box.pose.position, dtype=np.float64)
        segs[2].carried = []
        for q in segs[2].positions:
            travelled = float((np.asarray(robot.ee_pose(q, 0).position) - p0) @ d)
            shift = min(max(travelled - s.standoff, 0.0), s.distance)
            segs[2].carried.append(bp.Pose(tuple(c0 + shift * d), box.pose.rotation))
        segs[3].carried = [moved.pose] * len(segs[3].positions)
        r = results[i]
        r.stage, r.reason, r.end_q, r.segments = "", "", segs[3].positions[-1], segs
        r.demo = _demonstration(s, box.pose, moved.pose, segs, dt)
    return results


# ── Waypoints (reach_above, touch_seq, random_waypoints) ────────────────────────────────────────


@dataclass
class WaypointSpec:
    """Visit hand poses in order, each by a planned free-space path; after a waypoint the gripper
    may open (1) or close (0). Nothing is carried: the gripper channel is all that changes."""

    world: int
    start: np.ndarray
    waypoints: list[bp.Pose]
    gripper_after: list[float | None]  # per waypoint: the gripper value to go to there, or None
    speed_scale: float = 1.0
    task: str = "Move the gripper through the waypoints."
    gripper_start: float = 1.0
    # Per waypoint, more poses to try in turn when the first cannot be planned to (same role: an
    # instance's waypoint may land anywhere in its tolerance band).
    alternatives: list[list[bp.Pose]] | None = None


def waypoints(
    device: bp.Device,
    robot: bp.Robot,
    worlds: list[bp.World],
    specs: list[WaypointSpec],
    dt: float = 1 / 30,
    gripper_time: float = 0.5,
    motion: Motion = SO101_MOTION,
) -> list[PickResult]:
    """Plan each spec from its start through its waypoints, batched per waypoint index over the
    specs still going; a spec stops at the first waypoint it cannot reach (stage "waypoint k")."""
    uploaded = device.upload(worlds)
    results = [PickResult(s) for s in specs]
    q = {i: np.asarray(s.start, dtype=np.float32) for i, s in enumerate(specs)}
    grip = {i: float(s.gripper_start) for i, s in enumerate(specs)}
    segs: dict[int, list[Segment]] = {i: [] for i in range(len(specs))}
    for k in range(max(len(s.waypoints) for s in specs)):
        ids = [i for i, s in enumerate(specs) if k < len(s.waypoints) and not results[i].stage]
        if not ids:
            break
        target = {i: specs[i].waypoints[k] for i in ids}
        paths: dict[int, object] = {}
        tries = [ids]
        alt = 0
        while tries[-1]:
            batch = tries[-1]
            planned = bp.plan(device, uploaded, [bp.PlanProblem(specs[i].world, q[i], target[i]) for i in batch],
                              motion.plan)
            again = []
            for n, i in enumerate(batch):
                if planned.failures[n] is None:
                    paths[i] = planned.best(n)
                    continue
                options = (specs[i].alternatives or [[]] * len(specs[i].waypoints))[k]
                if alt < len(options):
                    target[i] = options[alt]
                    again.append(i)
                else:
                    results[i].stage, results[i].reason = f"waypoint {k}", str(planned.failures[n])
            alt += 1
            tries.append(again)
        for i in ids:
            if i not in paths:
                continue
            specs[i].waypoints[k] = target[i]  # the pose actually reached
            seg = _timed(robot, paths[i], dt, specs[i].speed_scale, grip[i])
            segs[i].append(seg)
            q[i] = seg.positions[-1]
            g = specs[i].gripper_after[k]
            if g is not None and g != grip[i]:
                segs[i].append(_hold(q[i], gripper_time, dt, grip[i], g))
                grip[i] = g
    for i, s in enumerate(specs):
        if results[i].stage or not segs[i]:
            continue
        parts = [segs[i][0]] + [
            Segment(x.positions[1:], x.velocities[1:], x.accelerations[1:], x.gripper[1:]) for x in segs[i][1:]
        ]
        pos = np.concatenate([x.positions for x in parts])
        traj = bp.JointTrajectory(dt, dt * (len(pos) - 1), pos, np.concatenate([x.velocities for x in parts]),
                                  np.concatenate([x.accelerations for x in parts]))
        grip_ch = np.concatenate([x.gripper for x in parts])[:, None]
        r = results[i]
        r.end_q, r.segments = pos[-1], segs[i]
        r.demo = bp.datagen.Demonstration(s.world, s.task, s.waypoints[-1], traj, grip_ch)
    return results
