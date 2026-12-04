"""The OB15 as batchplan sees it: one arm free, everything else held at the hold pose.

All batchplan robot setup lives here (configs/ob15_right_arm.yaml): the xacro description, the
MoveIt limits and SRDF, the TCP frame, collision spheres (cached), and the 5-DOF IK settings.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

import batchplan as bp

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache"
ARM_JOINTS = [f"arm_joint_{k}" for k in range(1, 6)]


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_path"] = str(Path(path).resolve())
    return cfg


JOINT_KEYS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def unit_scales(cfg: dict) -> dict[str, np.ndarray]:
    """Degrees per LeRobot .pos unit: per arm (joints 1-5) and for the head ("head": pan, tilt).

    config mapping.units: "normalized" (LeRobot's default, use_degrees=False: -100..100 across each
    joint's calibrated range, zero at its middle; every OB15 recording peaks at exactly 100, so they
    are in these units) gives half the calibrated range / 100 from mapping.calibration; "degrees"
    gives 1 (recordings made with use_degrees=True)."""
    import json

    m = cfg["mapping"]
    if m.get("units", "normalized") == "degrees":
        one = np.ones(5)
        return {"right": one, "left": one, "head": np.ones(2)}
    cal_path = Path(m["calibration"])
    if not cal_path.is_absolute():
        cal_path = Path(cfg.get("_path", ROOT / "configs/x")).parent / cal_path
    cal = json.loads(cal_path.read_text())

    def half(key: str) -> float:
        c = cal[key]
        return (c["range_max"] - c["range_min"]) / 2 * 360.0 / 4095.0 / 100.0

    return {side: np.array([half(f"{side}_arm_{j}") for j in JOINT_KEYS]) for side in ("right", "left")} | {
        "head": np.array([half("head_pan"), half("head_tilt")])}


def head_to_urdf(cfg: dict, pan_pos: float, tilt_pos: float) -> tuple[float, float]:
    """LeRobot head_pan/head_tilt .pos -> URDF head_pan_joint/head_tilt_joint radians (directions
    from cameras.head.head_directions, the head driver's, unverified)."""
    sc = unit_scales(cfg)["head"]
    d = cfg["cameras"]["head"].get("head_directions", [1, -1])
    return float(d[0] * np.radians(pan_pos * sc[0])), float(d[1] * np.radians(tilt_pos * sc[1]))


def pos_to_urdf(cfg: dict, side: str, pos: np.ndarray) -> np.ndarray:
    """An arm's LeRobot .pos values (..., 5) -> URDF radians, for either arm."""
    d = np.asarray(cfg["mapping"][side]["directions"], dtype=np.float64)
    return np.radians(np.asarray(pos, dtype=np.float64) * unit_scales(cfg)[side]) * d


def expand_xacro(cfg: dict) -> Path:
    """The xacro expanded to a URDF, cached by the xacro file's content."""
    xacro = Path(cfg["robot"]["xacro"])
    digest = hashlib.sha1(xacro.read_bytes()).hexdigest()[:12]
    out = CACHE / f"{xacro.stem}-{digest}.urdf"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        sources = " && ".join(f"source {s}" for s in cfg["robot"]["ros_setup"])
        subprocess.run(["bash", "-c", f"{sources} && xacro {xacro} -o {out}"], check=True)
    return out


def moveit_limits(path: str | Path) -> dict[str, bp.JointLimits]:
    """MoveIt's joint_limits.yaml (velocity, acceleration) as batchplan JointLimits."""
    out = {}
    for joint, lim in yaml.safe_load(Path(path).read_text())["joint_limits"].items():
        out[joint] = bp.JointLimits(
            velocity=lim.get("max_velocity") if lim.get("has_velocity_limits") else None,
            acceleration=lim.get("max_acceleration") if lim.get("has_acceleration_limits") else None,
        )
    return out


@dataclass
class Ob15Arm:
    robot: bp.Robot
    cfg: dict
    arm: str  # "right" or "left"
    lift_m: float
    urdf: Path

    @property
    def joint_names(self) -> list[str]:
        return list(self.robot.joint_names)

    @property
    def ik(self) -> bp.IkOptions:
        return bp.IkOptions(**self.cfg["ik"])

    @property
    def plan(self) -> bp.PlanOptions:
        return bp.PlanOptions(goal_ik=self.ik)

    def device(self) -> bp.Device:
        return bp.Device.cpu(self.robot)

    @property
    def motion(self):
        """Top-down tolerances: one tilt for the goal IK, the straight moves and the reach map."""
        from .templates import Motion  # templates imports nothing from here; avoid a cycle anyway

        tilt = float(np.radians(self.cfg["motion"]["tilt_deg"]))
        pitches = tuple(float(np.radians(p)) for p in self.cfg["motion"].get("grasp_pitches_deg", [0]))
        return Motion(
            bp.IkOptions(seeds=self.cfg["ik"]["seeds"], iterations=self.cfg["ik"]["iterations"], rotation_tolerance=tilt),
            bp.PoseTolerance.axis_aligned(0.001, tilt),
            bp.PoseTolerance.axis_aligned(0.002, tilt),
            pitches,
        )

    def base_pose(self) -> bp.Pose:
        """Where the arm's first joint sits in base_link, at the hold pose."""
        return self.robot.link_pose(self.robot.default_q, f"{self.arm}_arm_link_1")

    # ── Units: URDF radians <-> LeRobot ob15_arms values ───────────────────────────────────────
    # Arms: the ROS driver (sts3215_node.cpp) reads rad = dir * (raw * 2pi/4095 - off) with off =
    # the LeRobot calibration mid-point, and LeRobot's use_degrees is (raw - mid) * 360/4095, so
    # URDF rad = dir * radians(LeRobot deg). dir per joint from the driver's yaml (config).

    @property
    def directions(self) -> np.ndarray:
        return np.asarray(self.cfg["mapping"][self.arm]["directions"], dtype=np.float64)

    @property
    def deg_per_unit(self) -> np.ndarray:
        """Degrees per LeRobot .pos unit, this arm's joints 1-5 (see unit_scales)."""
        return unit_scales(self.cfg)[self.arm]

    def urdf_to_lerobot(self, q: np.ndarray) -> np.ndarray:
        """URDF radians (..., 5) -> LeRobot .pos values (..., 5) in the recordings' units."""
        return np.degrees(np.asarray(q, dtype=np.float64) * self.directions) / self.deg_per_unit

    def lerobot_to_urdf(self, pos: np.ndarray) -> np.ndarray:
        """LeRobot .pos values (..., 5) in the recordings' units -> URDF radians."""
        return np.radians(np.asarray(pos, dtype=np.float64) * self.deg_per_unit) * self.directions

    def gripper_to_lerobot(self, opening: np.ndarray) -> np.ndarray:
        """batchplan's gripper channel (1 open, 0 closed) -> LeRobot gripper.pos (0-100), linear
        between the measured open and closed positions."""
        g = self.cfg["gripper"]
        if g["open_pos"] is None or g["closed_pos"] is None:
            raise ValueError("set gripper.open_pos and gripper.closed_pos in the config (measured)")
        o = np.asarray(opening, dtype=np.float64)
        return g["closed_pos"] + o * (g["open_pos"] - g["closed_pos"])

    def fingertips(self, deg: np.ndarray) -> np.ndarray:
        """Fingertip middle (the TCP) in base_link for LeRobot degrees of this arm."""
        q = self.lerobot_to_urdf(deg).astype(np.float32)
        return np.asarray(self.robot.ee_pose(q, 0).position, dtype=np.float64)


def load(config: str | Path | dict, lift_mm: float | None = None, refit: bool = False) -> Ob15Arm:
    """Load the OB15 with one arm free. `lift_mm` overrides the config's hold lift (for sweeps);
    one of the two must be set. Head angles default to 0 while the config leaves them unset."""
    cfg = config if isinstance(config, dict) else load_config(config)
    r, hold = cfg["robot"], cfg["hold"]
    arm = r["arm"]
    other = "left" if arm == "right" else "right"
    lift_mm = hold["lift_mm"] if lift_mm is None else lift_mm
    if lift_mm is None:
        raise ValueError("set hold.lift_mm in the config, or pass lift_mm")
    lift_m = float(lift_mm) / 1000.0

    locked = {"gantry_axis": lift_m}
    locked["head_pan_joint"], locked["head_tilt_joint"] = head_to_urdf(cfg, hold["head_pan_pos"] or 0.0,
                                                                    hold["head_tilt_pos"] or 0.0)
    for name, q in zip(ARM_JOINTS, hold["other_arm_rest"]):
        locked[f"{other}_{name}"] = float(q)
    for k, q in enumerate(hold["wheels"], start=1):
        locked[f"wheel_{k}_joint"] = float(q)
    for side in ("left", "right"):  # both grippers held open; episodes record the gripper apart
        locked[f"{side}_pinc_open_gripper"] = float(cfg["gripper"]["urdf_open"])

    limits = moveit_limits(r["joint_limits"])
    # Position limits from the real recordings, LeRobot degrees -> URDF radians (a flipped joint
    # swaps its ends).
    mapping = cfg.get("mapping", {}).get(arm, {})
    for k, (name, bounds) in enumerate(zip(ARM_JOINTS, mapping.get("limits_deg") or [])):
        d = float(mapping["directions"][k])
        a, b = sorted(np.radians(np.asarray(bounds, dtype=np.float64)) * d)
        joint = f"{arm}_{name}"
        base = limits.get(joint, bp.JointLimits())
        limits[joint] = base.replace(position=(float(a), float(b)))

    hand_base = r["hand_base"].format(arm=arm)
    tcp = f"{arm}_tcp"
    urdf = expand_xacro(cfg)
    # Spheres are fitted with the locked joints at their values: one cache per lift and head pose.
    tolerances = {k.format(arm=arm): float(v) for k, v in (r.get("sphere_tolerances") or {}).items()}
    key = hashlib.sha1(repr((urdf.name, sorted(locked.items()), r["sphere_budget"], arm, sorted(tolerances.items()))).encode()).hexdigest()[:12]
    # (Limits do not change the fitted spheres; the cache key leaves them out.)
    spheres = CACHE / f"spheres-{arm}-{key}.json"
    options = bp.RobotOptions(
        ee_links=[tcp],
        frames=[bp.Frame(tcp, hand_base, bp.Pose(tuple(r["tcp_offset"]), tuple(r["tcp_rotation"])))],
        lock_joints=locked,
        package_dirs=list(r["package_dirs"]),
        joint_limits=limits,
        # The SRDF's comments hold "--", which strict XML refuses and MoveIt tolerates.
        srdf=re.sub(r"<!--.*?-->", "", Path(r["srdf"]).read_text(), flags=re.S),
        spheres=bp.SphereOptions(budget=r["sphere_budget"]),
        sphere_tolerances=tolerances,
    )
    if spheres.exists() and not refit:
        options = options.replace(collision_model=bp.CollisionModel.load(str(spheres)))
    robot = bp.Robot.load(str(urdf), options)
    if not spheres.exists() or refit:
        spheres.parent.mkdir(parents=True, exist_ok=True)
        robot.collision_model.save(str(spheres))
    check = [tuple(p) for p in (r.get("check_pairs") or [])]
    if check:
        robot = _check_pairs(robot, urdf, options, check)
    return Ob15Arm(robot, cfg, arm, lift_m, urdf)


def _check_pairs(robot: bp.Robot, urdf: Path, options: bp.RobotOptions, pairs: list[tuple[str, str]]) -> bp.Robot:
    """Reload `robot` with `pairs` checked: out of the collision model's ignore list and out of the
    SRDF's disabled collisions (which would ignore them again at load). config robot.check_pairs:
    ignored pairs whose meshes can meet within the limits (scripts/unignore_meeting_pairs.py)."""
    import json

    model = json.loads(robot.collision_model.to_json())
    ignore = model.get("self_collision_ignore", {})
    drop = {frozenset(p) for p in pairs}
    for a in list(ignore):
        ignore[a] = [b for b in ignore[a] if frozenset((a, b)) not in drop]
        if not ignore[a]:
            del ignore[a]
    srdf = options.srdf or ""
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            srdf = re.sub(rf'<disable_collisions\s+link1="{re.escape(x)}"\s+link2="{re.escape(y)}"[^>]*/>', "", srdf)
    options = options.replace(collision_model=bp.CollisionModel.from_json(json.dumps(model)), srdf=srdf)
    return bp.Robot.load(str(urdf), options)
