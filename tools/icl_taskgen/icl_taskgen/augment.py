"""Step 6: recoveries and gripper flips on episodes made from segments (icl_taskgen.templates).

- Recovery: the arm is knocked off its first free-space path partway along (joint noise, sigma 0.15
  rad by default), the perturbed state kept only if collision-free, and replanned back to where
  that path ends; the rest of the episode follows unchanged. Marked as a recovery of its parent
  (Origin.Recovery, `is_recovery` in the LeRobot export).
- Gripper flip: at a segment boundary where nothing is held, the gripper briefly goes the wrong
  way and back (a re-grasp on picks), then the episode goes on. Same task string: still a success.
"""

from __future__ import annotations

import numpy as np

import batchplan as bp

from .templates import Segment, _hold, _timed


def build_demo(world: int, task: str, goal: bp.Pose, segs: list[Segment], dt: float,
               box: int | None = None, rest_pose: bp.Pose | None = None, origin=None):
    """A Demonstration from consecutive segments (each starts where the last ends)."""
    parts = [segs[0]] + [Segment(s.positions[1:], s.velocities[1:], s.accelerations[1:], s.gripper[1:],
                                 None if s.carried is None else s.carried[1:]) for s in segs[1:]]
    pos = np.concatenate([p.positions for p in parts])
    traj = bp.JointTrajectory(dt, dt * (len(pos) - 1), pos, np.concatenate([p.velocities for p in parts]),
                              np.concatenate([p.accelerations for p in parts]))
    grip = np.concatenate([p.gripper for p in parts])[:, None]
    kw = {}
    if box is not None and any(p.carried is not None for p in parts):
        poses = []
        for p in parts:
            poses += list(p.carried) if p.carried is not None else [rest_pose] * len(p.positions)
        kw["carried"] = bp.datagen.Carried(box, poses)
    demo = bp.datagen.Demonstration(world, task, goal, traj, grip, **kw)
    return demo.replace(origin=origin) if origin is not None else demo


def recoveries(device, robot, uploaded, items, frac: float, rng: np.random.Generator, motion, dt: float = 1 / 30,
               sigma: float = 0.15, phase: tuple[float, float] = (0.2, 0.8)):
    """Recovery episodes for about `frac` of `items` (parent demo index, world, PickResult, spec, box,
    rest pose), batched. Returns (parent index, demo) for those that plan."""
    lo, hi = np.asarray(robot.lower), np.asarray(robot.upper)
    chosen = [it for it in items if rng.random() < frac]
    starts, keep = [], []
    for it in chosen:
        _, world, r, _, _, _ = it
        seg0 = r.segments[0]
        n = len(seg0.positions)
        if n < 6:
            continue
        k = int(rng.integers(int(phase[0] * n), max(int(phase[0] * n) + 1, int(phase[1] * n))))
        q = np.clip(seg0.positions[k] + rng.normal(0.0, sigma, robot.dof), lo, hi).astype(np.float32)
        starts.append(q)
        keep.append((it, k / n))
    if not keep:
        return []
    hits = device.contacts(uploaded, [it[1] for it, _ in keep], np.asarray(starts), 0.0)
    problems, ok = [], []
    for (it, ph), q, h in zip(keep, starts, hits):
        if h:
            continue  # the perturbed state collides: no recovery from there
        problems.append(bp.PlanProblem(it[1], q, np.asarray(it[2].segments[0].positions[-1])))
        ok.append((it, ph))
    if not problems:
        return []
    planned = bp.plan(device, uploaded, problems, motion.plan)
    out = []
    for m, ((parent, world, r, spec, box, rest), ph) in enumerate(ok):
        if planned.failures[m] is not None:
            continue
        seg0 = r.segments[0]
        new = _timed(robot, planned.best(m), dt, getattr(spec, "speed_scale", None) or getattr(getattr(spec, "pick", None), "speed_scale", 1.0),
                     float(seg0.gripper[0]))
        if seg0.carried is not None:
            new.carried = [seg0.carried[0]] * len(new.positions)
        demo = build_demo(world, spec.task, _goal(spec, r), [new, *r.segments[1:]], dt, box, rest,
                          origin=bp.datagen.Origin.Recovery(parent, float(ph)))
        out.append((parent, demo))
    return out


def gripper_flip(r, spec, world: int, dt: float, rng: np.random.Generator, box=None, rest=None, seconds: float = 0.25):
    """The episode with a brief wrong gripper move at a boundary where nothing is held, or None."""
    segs = r.segments
    # Boundaries between segments, or after the last (a one-segment reach), where nothing is held.
    bounds = [b for b in range(1, len(segs) + 1) if segs[b - 1].carried is None or
              (box is not None and rest is not None and _same(segs[b - 1].carried[-1], rest))]
    if not bounds:
        return None
    b = int(rng.choice(bounds))
    q = segs[b - 1].positions[-1]
    g = float(segs[b - 1].gripper[-1])
    wrong = _hold(q, seconds, dt, g, 1.0 - g)
    back = _hold(q, seconds, dt, 1.0 - g, g)
    if segs[b - 1].carried is not None:
        wrong.carried = [segs[b - 1].carried[-1]] * len(wrong.positions)
        back.carried = [segs[b - 1].carried[-1]] * len(back.positions)
    return build_demo(world, spec.task, _goal(spec, r), [*segs[:b], wrong, back, *segs[b:]], dt, box, rest)


def _same(a: bp.Pose, b: bp.Pose) -> bool:
    return np.allclose(a.position, b.position, atol=1e-6)


def _goal(spec, r) -> bp.Pose:
    if hasattr(spec, "place"):
        return spec.place
    if hasattr(spec, "waypoints"):
        return spec.waypoints[-1]
    return r.demo.goal
