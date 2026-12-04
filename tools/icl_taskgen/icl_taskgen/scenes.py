"""Tables and objects, placed where the arm can reach them.

`reach_map` solves IK for top-down grasps over a grid on the table (several yaws per cell), at
one lift height and table height. `sample_scene` puts task objects only on cells some yaw reaches,
distractors anywhere on the table, none overlapping. Everything is in the robot's base_link frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import batchplan as bp

from .robot import Ob15Arm
from .templates import OB15_MOTION

COLOURS = [(0.85, 0.2, 0.2), (0.2, 0.6, 0.9), (0.95, 0.8, 0.2), (0.3, 0.75, 0.35), (0.6, 0.35, 0.8), (0.95, 0.55, 0.2)]


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))


def down_quat(yaw: float) -> tuple[float, float, float, float]:
    """Hand z pointing down, turned `yaw` about world z: Rz(yaw) * Rx(pi)."""
    return (float(np.cos(yaw / 2)), float(np.sin(yaw / 2)), 0.0, 0.0)


@dataclass
class Table:
    top_z: float  # m, height of the table top in base_link
    x: tuple[float, float] = (0.15, 0.70)  # m, extent in base_link x (front edge first)
    y: tuple[float, float] = (-0.45, 0.45)
    thickness: float = 0.03

    def obstacle(self) -> bp.Obstacle:
        cx, cy = (self.x[0] + self.x[1]) / 2, (self.y[0] + self.y[1]) / 2
        half = ((self.x[1] - self.x[0]) / 2, (self.y[1] - self.y[0]) / 2, self.thickness / 2)
        return bp.Obstacle.cuboid((cx, cy, self.top_z - self.thickness / 2), half)


@dataclass
class ReachMap:
    table: Table
    lift_m: float
    xs: np.ndarray
    ys: np.ndarray
    yaws: np.ndarray
    ok: np.ndarray  # (len(xs), len(ys), len(yaws)) bool: top-down IK solves at every height
    heights: tuple[float, ...]  # m above the table top the hand was solved at (grasp to approach)

    @property
    def cell(self) -> float:
        return float(self.xs[1] - self.xs[0])

    def reachable(self) -> np.ndarray:
        """(nx, ny) cells some yaw reaches."""
        return self.ok.any(axis=2)

    def area_m2(self) -> float:
        return float(self.reachable().sum()) * self.cell**2

    def ascii(self) -> str:
        """The map as text: rows x (far at top), columns y (left to right), '#' reachable."""
        r = self.reachable()
        rows = [f"x={x:.2f} " + "".join("#" if r[i, j] else "." for j in range(len(self.ys)))
                for i, x in reversed(list(enumerate(self.xs)))]
        return "\n".join(rows) + f"\n       y {self.ys[0]:+.2f} .. {self.ys[-1]:+.2f} (step {self.cell:.2f} m)"

    def reachable_yaws(self, x: float, y: float) -> np.ndarray:
        i = int(np.clip(np.round((x - self.xs[0]) / self.cell), 0, len(self.xs) - 1))
        j = int(np.clip(np.round((y - self.ys[0]) / self.cell), 0, len(self.ys) - 1))
        return self.yaws[self.ok[i, j]]


def reach_map(
    arm: Ob15Arm,
    table: Table,
    cell: float = 0.025,
    yaws: int = 8,
    heights: tuple[float, ...] = (0.015, 0.05, 0.10),
    device: bp.Device | None = None,
    ik: bp.IkOptions = OB15_MOTION.goal_ik,
    pitches: tuple[float, ...] = (0.0,),
    collision_free: bool = True,
) -> ReachMap:
    """IK for a top-down hand at each of `heights` above every cell of the table (a pick passes
    from its grasp up to its approach point), at `yaws` yaws over half a turn (a parallel gripper
    repeats every half turn), against the table. A cell and yaw count where every height solves,
    with the fingers within `ik`'s tolerance of vertical (OB15_MOTION: as its straight moves keep them)."""
    device = device or arm.device()
    xs = np.arange(table.x[0] + cell / 2, table.x[1], cell)
    ys = np.arange(table.y[0] + cell / 2, table.y[1], cell)
    yaw_list = np.linspace(-np.pi / 2, np.pi / 2, yaws, endpoint=False)
    worlds = device.upload([bp.World([table.obstacle()])])
    # A cell and yaw count if, for some pitch (tilted about the closing axis), every height solves.
    ok = np.zeros((len(xs), len(ys), len(yaw_list)), dtype=bool)
    for p in pitches:
        turn = bp.Pose((0.0, 0.0, 0.0), (0.0, float(np.sin(p / 2)), 0.0, float(np.cos(p / 2))))
        ok_p = np.ones_like(ok)
        for h in heights:
            z = table.top_z + h
            problems = [
                bp.IkProblem(0, bp.Pose((float(x), float(y), z), down_quat(float(a))).mul_pose(turn))
                for x in xs for y in ys for a in yaw_list
            ]
            result = bp.solve_ik(device, worlds, problems, ik)
            # A seed counts only if it is also collision-free (self and table): IK converging into
            # self-collision made plans fail with GoalCollides at "reachable" cells.
            free = (np.asarray(result.self_clearance) >= 0) & (np.asarray(result.world_clearance) >= 0)
            if not collision_free:  # the old rule, kept for comparisons: any converged seed
                free = np.ones_like(free)
            hit = np.asarray(result.success) & free
            ok_p &= hit.any(axis=1).reshape(len(xs), len(ys), len(yaw_list))
        ok |= ok_p
    return ReachMap(table, arm.lift_m, xs, ys, yaw_list, ok, tuple(heights))


def cached_reach_map(arm: Ob15Arm, table: Table, **kwargs) -> ReachMap:
    """`reach_map`, saved under data/cache by everything that decides it (the robot's config,
    the hold pose, the table, the options), since with fine spheres it takes minutes."""
    import hashlib
    import json

    from .robot import CACHE

    ik = kwargs.get("ik", OB15_MOTION.goal_ik)
    key = json.dumps(["v2: collision-free seeds only", arm.cfg, arm.lift_m, [table.top_z, list(table.x), list(table.y), table.thickness],
                      {k: v for k, v in kwargs.items() if k not in ("ik", "device")}, repr(ik)],
                     sort_keys=True, default=str)
    path = CACHE / f"reach-{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"
    if path.exists():
        d = np.load(path)
        return ReachMap(table, arm.lift_m, d["xs"], d["ys"], d["yaws"], d["ok"], tuple(d["heights"]))
    m = reach_map(arm, table, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, xs=m.xs, ys=m.ys, yaws=m.yaws, ok=m.ok, heights=np.asarray(m.heights))
    return m


@dataclass
class SceneObject:
    name: str
    role: str  # "task" (reachable) or "distractor"
    shape: str  # "box" or "cylinder"
    size: tuple[float, ...]  # box: half extents (x, y, z); cylinder: (radius, half height)
    pose: bp.Pose
    colour: tuple[float, float, float]

    def obstacle(self) -> bp.Obstacle:
        if self.shape == "box":
            return bp.Obstacle.cuboid((0, 0, 0), self.size).placed(self.pose)
        return bp.Obstacle.cylinder((0, 0, 0), self.size[0], self.size[1]).placed(self.pose)

    def footprint(self) -> float:
        """Radius of a circle on the table that covers it."""
        return float(np.hypot(*self.size[:2])) if self.shape == "box" else float(self.size[0])


@dataclass
class Scene:
    table: Table
    objects: list[SceneObject] = field(default_factory=list)

    def world(self) -> bp.World:
        """Obstacle 0 is the table; object k is obstacle k + 1."""
        return bp.World([self.table.obstacle(), *(o.obstacle() for o in self.objects)])

    def index(self, name: str) -> int:
        return 1 + [o.name for o in self.objects].index(name)

    def meta(self) -> dict:
        return {
            "table": {"top_z": self.table.top_z, "x": list(self.table.x), "y": list(self.table.y)},
            "objects": [
                {"name": o.name, "role": o.role, "shape": o.shape, "size": list(o.size),
                 "position": [float(v) for v in o.pose.position], "rotation": [float(v) for v in o.pose.rotation],
                 "colour": list(o.colour)}
                for o in self.objects
            ],
        }


@dataclass
class SceneOptions:
    task_objects: tuple[int, int] = (1, 3)
    distractors: tuple[int, int] = (0, 2)
    # Graspable widths: the narrower side of a box, or a cylinder's diameter, fits the open gripper.
    width: tuple[float, float] = (0.02, 0.05)  # m, full width of the side the gripper closes on
    length: tuple[float, float] = (0.02, 0.07)  # m, the other side
    height: tuple[float, float] = (0.03, 0.07)  # m
    cylinder_share: float = 0.3
    spacing: float = 0.03  # m, least gap between objects' footprints
    edge: float = 0.03  # m, least gap to the table's edge
    attempts: int = 200


def _shape(rng: np.random.Generator, o: SceneOptions) -> tuple[str, tuple[float, ...]]:
    h = rng.uniform(*o.height) / 2
    if rng.random() < o.cylinder_share:
        return "cylinder", (rng.uniform(*o.width) / 2, h)
    w, l_ = rng.uniform(*o.width) / 2, rng.uniform(*o.length) / 2
    sides = (w, max(w, l_)) if rng.random() < 0.5 else (max(w, l_), w)
    return "box", (sides[0], sides[1], h)


def _graspable_yaw(rng, reach: ReachMap, xy, shape: str, size, fallback: float) -> float:
    """An object yaw a 5-DOF arm can grasp top-down at `xy`: a hand yaw the map reaches there
    (jittered within its yaw step), with the box's narrow side across the closing direction.

    The hand at yaw `a` (Rz(a) Rx(pi)) closes along its y axis, which points at world angle
    a - pi/2; a box closes across its narrower half extent, x (size[0]) or y (size[1])."""
    yaws = reach.reachable_yaws(float(xy[0]), float(xy[1]))
    if len(yaws) == 0:
        return fallback
    step = np.pi / len(reach.yaws)
    a = float(rng.choice(yaws) + rng.uniform(-0.5, 0.5) * step)
    if shape != "box":
        return a
    closing = a - np.pi / 2
    return closing if size[0] <= size[1] else closing - np.pi / 2


def sample_scene(rng: np.random.Generator, reach: ReachMap, options: SceneOptions | None = None) -> Scene:
    """Task objects on reachable cells (jittered within the cell), distractors anywhere on the
    table, all non-overlapping, random yaw and colour. Deterministic for a seeded `rng`."""
    o = options or SceneOptions()
    table = reach.table
    cells = np.argwhere(reach.reachable())
    if len(cells) == 0:
        raise ValueError("no reachable cell on this table at this lift height")
    scene = Scene(table)
    n_task = int(rng.integers(o.task_objects[0], o.task_objects[1] + 1))
    n_dis = int(rng.integers(o.distractors[0], o.distractors[1] + 1))
    colours = rng.permutation(len(COLOURS))
    for k, role in enumerate(["task"] * n_task + ["distractor"] * n_dis):
        shape, size = _shape(rng, o)
        radius = float(np.hypot(*size[:2])) if shape == "box" else float(size[0])
        for attempt in range(o.attempts):
            if attempt and attempt % 20 == 0:  # a smaller object may fit where this one does not
                shape, size = _shape(rng, o)
                radius = float(np.hypot(*size[:2])) if shape == "box" else float(size[0])
            if role == "task":
                i, j = cells[rng.integers(len(cells))]
                xy = np.array([reach.xs[i], reach.ys[j]]) + rng.uniform(-0.5, 0.5, 2) * reach.cell
            else:
                xy = np.array([rng.uniform(*table.x), rng.uniform(*table.y)])
            inside = (table.x[0] + radius + o.edge <= xy[0] <= table.x[1] - radius - o.edge
                      and table.y[0] + radius + o.edge <= xy[1] <= table.y[1] - radius - o.edge)
            clear = all(np.hypot(*(xy - np.asarray(p.pose.position[:2]))) >= radius + p.footprint() + o.spacing
                        for p in scene.objects)
            if inside and clear:
                break
        else:
            continue  # no room: fewer objects rather than an overlap
        yaw = float(rng.uniform(-np.pi, np.pi))
        if role == "task":
            yaw = _graspable_yaw(rng, reach, xy, shape, size, yaw)
        pose = bp.Pose((float(xy[0]), float(xy[1]), table.top_z + size[-1]), yaw_quat(yaw))
        scene.objects.append(SceneObject(f"{role}_{k}", role, shape, size, pose, COLOURS[colours[k % len(COLOURS)]]))
    if not any(ob.role == "task" for ob in scene.objects):
        raise ValueError("no task object fits on the reachable cells (too few, or too near the table's edge)")
    return scene
