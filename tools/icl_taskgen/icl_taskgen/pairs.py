"""Step 5: template instances, each realised in K worlds; instances with >= 2 successes are kept.

An instance is a template plus object-relative parameters ("move A 6 cm forward", "push A at 30 deg
for 4 cm", a waypoint program relative to objects A and B). Its task string is unique to it, so an
in-context loader pairs episodes by `task`: any two successes of one instance are a demo/target pair.
Each instance runs in K freshly sampled worlds with the same object roles (sizes, poses and
distractors redrawn), all instances of a template batched in one call per stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import batchplan as bp

from .sampling import WAYPOINT_TOP, YAW_CONTINUITY, hand_over, is_reachable, name_of, yaw_of
from .scenes import SceneOptions, _graspable_yaw, down_quat, sample_scene, yaw_quat
from .templates import PickSpec, PlaceSpec, PushSpec, WaypointSpec, pick_lift, pick_place, push, waypoints

WAYPOINT_TEMPLATES = ("reach_above", "touch_seq", "random_waypoints")


@dataclass
class Instance:
    template: str
    id: int
    params: dict
    language: str = ""

    @property
    def task(self) -> str:
        """The instance's task string: unique per instance, shared by its K episodes."""
        kv = " ".join(f"{k}={v:+.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.params.items()
                      if k != "program")
        return f"tpl={self.template} id={self.id:06d} {kv}".strip()


@dataclass
class PairResult:
    instance: Instance
    results: list = field(default_factory=list)  # PickResult per world
    world_indices: list[int] = field(default_factory=list)

    @property
    def successes(self) -> int:
        return sum(r.demo is not None for r in self.results)


def sample_instance(template: str, ident: int, rng: np.random.Generator) -> Instance:
    """Object-relative parameters for one instance of `template`."""
    if template == "reach_above":
        return Instance(template, ident, {"h": float(rng.uniform(0.02, 0.05))}, "Move the gripper above the {A}.")
    if template == "touch_seq":
        n = int(rng.integers(2, 4))
        return Instance(template, ident, {"n": n, "h": float(rng.uniform(0.03, 0.05))},
                        "Move the gripper above the " + ", then the ".join(f"{{{r}}}" for r in "ABC"[:n]) + ".")
    if template == "random_waypoints":
        k = int(rng.integers(2, 7))
        program = [{"role": int(rng.integers(0, 2)), "dx": float(rng.uniform(-0.03, 0.03)),
                    "dy": float(rng.uniform(-0.03, 0.03)), "h": float(rng.uniform(0.025, WAYPOINT_TOP)),
                    "grip": (float(rng.integers(0, 2)) if rng.random() < 0.3 else None)} for _ in range(k)]
        return Instance(template, ident, {"k": k, "program": program}, f"Follow the {k} waypoints around the {{A}} and the {{B}}.")
    if template == "pick_lift":
        return Instance(template, ident, {"lift": float(rng.uniform(0.04, 0.06))}, "Pick up the {A}.")
    if template == "pick_place_rel":
        r, a = float(rng.uniform(0.05, 0.10)), float(rng.uniform(-np.pi, np.pi))
        return Instance(template, ident, {"dx": r * np.cos(a), "dy": r * np.sin(a), "dyaw": float(rng.uniform(-0.6, 0.6))},
                        "Move the {A} {dx_cm:+.0f} cm forward and {dy_cm:+.0f} cm left.")
    if template == "stack":
        return Instance(template, ident, {}, "Stack the {A} on the {B}.")
    if template == "push":
        return Instance(template, ident, {"heading": float(rng.uniform(-np.pi, np.pi)), "d": float(rng.uniform(0.03, 0.06))},
                        "Push the {A} {d_cm:.0f} cm.")
    raise ValueError(template)


def _roles_needed(template: str, inst: Instance) -> int:
    return {"touch_seq": inst.params.get("n", 2), "stack": 2, "random_waypoints": 2}.get(template, 1)


def scene_for(inst: Instance, reach, rng: np.random.Generator):
    """A world for the instance: enough task objects for its roles (boxes for stacking), objects
    3-5 cm tall so its motions stay within the reach map's height band."""
    need = _roles_needed(inst.template, inst)
    opts = SceneOptions(task_objects=(need, need + 1), edge=0.005, height=(0.03, 0.05),
                        cylinder_share=0.0 if inst.template == "stack" else 0.3)
    for _ in range(50):
        try:
            s = sample_scene(rng, reach, opts)
        except ValueError:
            continue
        tasks = [o for o in s.objects if o.role == "task"]
        if len(tasks) >= need and (inst.template != "stack" or all(o.shape == "box" for o in tasks[:2])):
            return s
    return None


def realize(inst: Instance, scene, world: int, start: np.ndarray, reach, rng: np.random.Generator):
    """The spec running `inst` in `scene` (world index `world`), or None where the instance cannot be
    placed there (its target falls off the reachable table)."""
    tasks = [o for o in scene.objects if o.role == "task"]
    A = tasks[0]
    p, t = inst.params, inst.template
    speed = float(rng.uniform(0.6, 1.0))
    if t == "reach_above":
        poses = [hand_over(reach, rng, A, p["h"])]
        alts = [[hand_over(reach, rng, A, p["h"], jitter=0.01) for _ in range(2)]]
        return WaypointSpec(world, start, poses, [None], speed, inst.task, alternatives=alts)
    if t == "touch_seq":
        order = tasks[:p["n"]]
        poses = [hand_over(reach, rng, o, p["h"]) for o in order]
        alts = [[hand_over(reach, rng, o, p["h"], jitter=0.01) for _ in range(2)] for o in order]
        return WaypointSpec(world, start, poses, [None] * len(order), speed, inst.task, alternatives=alts)
    if t == "random_waypoints":
        poses, alts, grips, prev = [], [], [], None
        for w in p["program"]:
            o = tasks[w["role"]]
            cands = []
            for jitter in (0.0, 0.01, 0.01):
                xy = np.asarray(o.pose.position[:2]) + (w["dx"], w["dy"]) + rng.uniform(-jitter, jitter, 2)
                top = o.pose.position[2] + o.size[-1]
                z = max(reach.table.top_z + w["h"], top + 0.03)
                yaws = reach.reachable_yaws(float(xy[0]), float(xy[1]))
                if not len(yaws):
                    continue
                if prev is None or not YAW_CONTINUITY:
                    yaw = float(rng.choice(yaws))
                else:
                    pv = yaw_of(prev)
                    yaw = float(yaws[np.argmin(np.abs((yaws - pv + np.pi / 2) % np.pi - np.pi / 2))])
                cands.append(bp.Pose((float(xy[0]), float(xy[1]), float(z)), down_quat(yaw)))
            if not cands:
                return None
            poses.append(cands[0])
            alts.append(cands[1:])
            grips.append(w["grip"])
            prev = cands[0]
        return WaypointSpec(world, start, poses, grips, speed, inst.task, alternatives=alts)
    if t == "pick_lift":
        return PickSpec(world, scene.index(A.name), 0, start, approach=0.05, lift=p["lift"], speed_scale=speed, task=inst.task)
    if t == "pick_place_rel":
        xy = np.asarray(A.pose.position[:2]) + (p["dx"], p["dy"])
        if not is_reachable(reach, xy):
            return None
        for o in scene.objects:
            if o is not A and np.hypot(*(xy - np.asarray(o.pose.position[:2]))) < o.footprint() + A.footprint() + 0.01:
                return None
        yaw = _graspable_yaw(rng, reach, xy, A.shape, A.size, float(rng.uniform(-np.pi, np.pi)))
        place = bp.Pose((float(xy[0]), float(xy[1]), A.pose.position[2]), yaw_quat(yaw))
        return PlaceSpec(PickSpec(world, scene.index(A.name), 0, start, approach=0.05, lift=0.05, speed_scale=speed),
                         place, approach=0.05, task=inst.task)
    if t == "stack":
        B = tasks[1]
        z = B.pose.position[2] + B.size[2] + A.size[2]
        place = bp.Pose((float(B.pose.position[0]), float(B.pose.position[1]), float(z)), B.pose.rotation)
        return PlaceSpec(PickSpec(world, scene.index(A.name), 0, start, approach=0.05, lift=0.08, speed_scale=speed),
                         place, approach=0.05, support=scene.index(B.name), task=inst.task)
    if t == "push":
        half = np.array(A.size if A.shape == "box" else (A.size[0], A.size[0], A.size[1]))
        u = np.array([np.cos(p["heading"]), np.sin(p["heading"])])
        c = np.asarray(A.pose.position[:2])
        if not (is_reachable(reach, c - (np.max(half[:2]) + 0.03) * u) and is_reachable(reach, c + p["d"] * u)):
            return None
        return PushSpec(world, scene.index(A.name), start, half, p["heading"], p["d"], speed_scale=speed, task=inst.task)
    raise ValueError(t)


def language(inst: Instance, scene) -> str:
    """The instance's human-readable instruction in one of its worlds (for prompt-dropout training)."""
    tasks = [o for o in scene.objects if o.role == "task"]
    names = {r: name_of(o) for r, o in zip("ABC", tasks)}
    extra = {"dx_cm": 100 * inst.params.get("dx", 0.0), "dy_cm": 100 * inst.params.get("dy", 0.0),
             "d_cm": 100 * inst.params.get("d", 0.0)}
    return inst.language.format(**names, **extra)


def run_template(template: str, n_instances: int, k: int, arm, device, motion, hand, reach,
                 rng: np.random.Generator, first_id: int = 0, tries: int = 10):
    """`n_instances` instances of `template`, each realised in `k` worlds, batched. Returns the
    PairResults, the worlds, the scenes, and per world (instance index, result or None)."""
    instances = [sample_instance(template, first_id + i, rng) for i in range(n_instances)]
    worlds, scenes, specs, owner = [], [], [], []
    q0 = arm.robot.default_q
    for ii, inst in enumerate(instances):
        for _ in range(k):
            # The instance is fixed, its worlds are not: redraw a world (up to `tries` times) until
            # the instance's object-relative target lands on the reachable table in it.
            spec = scene = None
            for _ in range(tries):
                scene = scene_for(inst, reach, rng)
                if scene is None:
                    continue
                spec = realize(inst, scene, len(worlds), q0, reach, rng)
                if spec is not None:
                    break
            if spec is None:
                continue
            worlds.append(scene.world())
            scenes.append(scene)
            specs.append(spec)
            owner.append(ii)
    if not specs:
        return [PairResult(i) for i in instances], worlds, scenes, []
    if template in WAYPOINT_TEMPLATES:
        results = waypoints(device, arm.robot, worlds, specs, motion=motion)
    elif template == "pick_lift":
        results = pick_lift(device, arm.robot, worlds, specs, hand, motion=motion)
    elif template in ("pick_place_rel", "stack"):
        results = pick_place(device, arm.robot, worlds, specs, hand, motion=motion)
    else:
        results = push(device, arm.robot, worlds, specs, motion=motion)
    pairs = [PairResult(inst) for inst in instances]
    for w, (ii, res) in enumerate(zip(owner, results)):
        pairs[ii].results.append(res)
        pairs[ii].world_indices.append(w)
    return pairs, worlds, scenes, list(zip(owner, results))
