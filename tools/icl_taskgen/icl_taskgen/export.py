"""Step 7: write episodes as LeRobot datasets with exactly a real ob15_arms dataset's features.

The features (names, dtypes, shapes, fps, robot type) are copied from a reference recording's
meta/info.json, so sim and real datasets merge and train together:

- observation.state (15): both arms' 5 joints and gripper, head_pan.pos, head_tilt.pos,
  gantry.height_mm; action (12): both arms' joints and grippers (the next frame's state);
- arm joints in the recordings' units (normalized -100..100 by default, mapping.units), grippers
  0-100 (config gripper.open_pos / closed_pos), the head at the hold pose, the lift in mm;
- the working arm from the episode, the other arm at its rest pose with its gripper open;
- one video per camera, rendered (icl_taskgen.render) at the reference's image sizes.

What the generator knows beyond those features goes beside them, not into them (extra features
would stop sim and real datasets merging): meta/taskgen_frames.parquet (per frame: template,
instance task, recovery parent, the TCP pose, world index), meta/taskgen.json (versions, config,
instances with their parameters and instructions) and meta/ob15_hold.json (the lift per episode).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import batchplan as bp

from .render import Frame, SceneRenderer
from .robot import JOINT_KEYS, Ob15Arm, pos_to_urdf, unit_scales

ARMS = ("left", "right")


@dataclass
class EpisodeItem:
    demo: object  # bp.datagen.Demonstration
    scene: object  # icl_taskgen.scenes.Scene of the episode's world
    lift_mm: float
    template: str
    is_recovery: bool = False
    parent: int = -1  # index of the parent episode in the same export, for a recovery
    extra: dict = field(default_factory=dict)


def reference_features(root: Path) -> tuple[dict, int, str]:
    info = json.loads((Path(root) / "meta/info.json").read_text())
    keep = {k: v for k, v in info["features"].items() if k.startswith(("observation.", "action"))}
    return keep, int(info["fps"]), info.get("robot_type", "ob15_arms")


def scene_rows(scene, carried: int | None = None, carried_pose: bp.Pose | None = None) -> np.ndarray:
    """The scene's table and objects as batchplan's obstacle rows (icl_taskgen.render.Frame.objects):
    present, kind (0 box, 2 cylinder), centre, size, quaternion xyzw; the carried object (obstacle
    index, the table being 0) at `carried_pose`."""
    t = scene.table
    rows = [[1, 0, (t.x[0] + t.x[1]) / 2, (t.y[0] + t.y[1]) / 2, t.top_z - t.thickness / 2,
             (t.x[1] - t.x[0]) / 2, (t.y[1] - t.y[0]) / 2, t.thickness / 2, 0, 0, 0, 1]]
    for k, o in enumerate(scene.objects, start=1):
        pose = carried_pose if (carried == k and carried_pose is not None) else o.pose
        size = o.size if o.shape == "box" else (o.size[0], o.size[0], o.size[1])
        rows.append([1, 0 if o.shape == "box" else 2, *pose.position, *size, *pose.rotation])
    return np.asarray(rows, dtype=np.float64)


def reference_hold(root: Path) -> dict:
    """The hold pose a reference recording was made at: the mean of its head_pan.pos, head_tilt.pos
    and gantry.height_mm (held still while recording). Sim meant to mix with it uses the same."""
    info = json.loads((Path(root) / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    mean = json.loads((Path(root) / "meta/stats.json").read_text())["observation.state"]["mean"]
    lift_key = next(n for n in names if n.endswith(".height_mm"))
    return {"head_pan_pos": float(mean[names.index("head_pan.pos")]),
            "head_tilt_pos": float(mean[names.index("head_tilt.pos")]),
            "lift_mm": float(mean[names.index(lift_key)])}


def ob15_values(arm: Ob15Arm, q: np.ndarray, grip: np.ndarray, lift_mm: float, hold: dict | None = None) -> np.ndarray:
    """(n, 15) observation.state in the reference's order, from the working arm's URDF joints (n, 5)
    and gripper channel (n,)."""
    cfg = arm.cfg
    other = "left" if arm.arm == "right" else "right"
    rest = np.asarray(cfg["hold"]["other_arm_rest"], dtype=np.float64)
    rest_pos = np.degrees(rest * np.asarray(cfg["mapping"][other]["directions"])) / unit_scales(cfg)[other]
    g_open = float(cfg["gripper"]["open_pos"])
    n = len(q)
    per = {arm.arm: np.c_[arm.urdf_to_lerobot(q), arm.gripper_to_lerobot(grip)],
           other: np.tile(np.r_[rest_pos, g_open], (n, 1))}
    hold = hold or cfg["hold"]
    head = np.tile([hold["head_pan_pos"], hold["head_tilt_pos"], lift_mm], (n, 1))
    return np.c_[per["left"], per["right"], head].astype(np.float32)


def frames_for(arm: Ob15Arm, item: EpisodeItem, hold: dict | None = None) -> list[Frame]:
    """Render frames of an episode: its joints and gripper, its objects (the carried one moving)."""
    from .robot import head_to_urdf

    cfg = arm.cfg
    d = item.demo
    q = np.asarray(d.trajectory.positions)
    grip = np.asarray(d.gripper)[:, 0]
    other = "left" if arm.arm == "right" else "right"
    hold = hold or cfg["hold"]
    pan, tilt = head_to_urdf(cfg, hold["head_pan_pos"], hold["head_tilt_pos"])
    base = {"gantry_axis": item.lift_mm / 1000.0, "head_pan_joint": pan, "head_tilt_joint": tilt}
    base.update({f"{other}_arm_joint_{k + 1}": float(v) for k, v in enumerate(cfg["hold"]["other_arm_rest"])})
    names = list(arm.robot.joint_names)
    carried = d.carried.obstacle if d.carried is not None else None
    poses = list(d.carried.poses) if d.carried is not None else None
    out = []
    for i in range(len(q)):
        joints = dict(base)
        joints.update({n: float(v) for n, v in zip(names, q[i])})
        rows = scene_rows(item.scene, carried, poses[i] if poses else None)
        hold = {arm.arm: carried} if carried is not None else None
        out.append(Frame(joints, {arm.arm: float(grip[i]), other: 1.0}, rows, hold))
    return out


def export_ob15(out: Path, items: list[EpisodeItem], arm: Ob15Arm, renderer: SceneRenderer, reference: Path,
                instances: dict | None = None, seed: int = 0, hold: dict | None = None) -> Path:
    """Write `items` as a LeRobot dataset at `out` with the reference's exact features, at the
    reference's hold pose (head and lift; `hold` overrides it). Episodes planned at another lift
    than the hold's (more than 5 mm off) are refused: their arm would not match the recordings'."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    hold = hold or reference_hold(reference)
    off = [it.lift_mm for it in items if abs(it.lift_mm - hold["lift_mm"]) > 5.0]
    if off:
        raise ValueError(f"episodes planned at lift {sorted(set(off))} mm; the reference holds {hold['lift_mm']:.1f} mm: "
                         "plan them at the reference's lift (config hold.task_lifts_mm)")

    feats, fps, robot_type = reference_features(reference)
    image_keys = [k for k, v in feats.items() if v["dtype"] in ("video", "image")]
    cams = [k.split(".")[-1] for k in image_keys]
    missing = [c for c in cams if c not in renderer.camera_names]
    if missing:
        raise ValueError(f"the renderer has no camera for {missing} (config cameras)")
    for k, c in zip(image_keys, cams):
        want = tuple(feats[k]["shape"][:2])
        have = (renderer.lenses[c].height, renderer.lenses[c].width)
        if want != have:
            raise ValueError(f"{k}: the reference is {want}, the {c} camera renders {have} (config cameras.{c})")
    feats = {k: {"dtype": v["dtype"], "shape": tuple(v["shape"]), "names": v.get("names")} for k, v in feats.items()}
    if out.exists():
        shutil.rmtree(out)
    ds = LeRobotDataset.create(f"local/{out.name}", fps=fps, features=feats, root=out, robot_type=robot_type,
                               use_videos=True)
    side = []
    state_names = feats["observation.state"]["names"]
    action_names = feats["action"]["names"]
    a_idx = [state_names.index(n) for n in action_names]
    for e, item in enumerate(items):
        d = item.demo
        q = np.asarray(d.trajectory.positions)
        grip = np.asarray(d.gripper)[:, 0]
        state = ob15_values(arm, q, grip, hold["lift_mm"], hold)
        action = np.vstack([state[1:], state[-1:]])[:, a_idx]  # the next frame's arm targets
        renderer.new_episode()
        for i, frame in enumerate(frames_for(arm, item, hold)):
            renderer.set_frame(frame)
            row = {"observation.state": state[i], "action": action[i], "task": d.task}
            for k, c in zip(image_keys, cams):
                row[k] = renderer.render(c)
            ds.add_frame(row)
            tcp = arm.robot.ee_pose(q[i].astype(np.float32), 0)
            side.append({"episode_index": e, "frame_index": i, "template": item.template, "task": d.task,
                         "is_recovery": item.is_recovery, "parent_episode_index": item.parent,
                         "world_index": int(d.world), **{f"tcp_{a}": float(v) for a, v in zip("xyz", tcp.position)},
                         **{f"tcp_q{a}": float(v) for a, v in zip("xyzw", tcp.rotation)}})
        ds.save_episode()
    ds.finalize()
    pd.DataFrame(side).to_parquet(out / "meta/taskgen_frames.parquet")
    (out / "meta/ob15_hold.json").write_text(json.dumps({
        "head_pan.pos": hold["head_pan_pos"], "head_tilt.pos": hold["head_tilt_pos"], "gantry.height_mm": hold["lift_mm"],
        "from": str(reference), "planned at lift mm by episode": [it.lift_mm for it in items]}, indent=1))
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        rev = ""
    (out / "meta/taskgen.json").write_text(json.dumps({
        "generator": "icl_taskgen", "git": rev, "batchplan": bp.__version__, "seed": seed,
        "reference_dataset": str(reference), "units": arm.cfg["mapping"].get("units"),
        "config": {k: v for k, v in arm.cfg.items() if not k.startswith("_")}, "instances": instances or {}},
        indent=1, default=str))
    return out


def same_schema(a: Path, b: Path) -> list[str]:
    """Differences between two datasets' features (names, dtypes, shapes), fps and robot type."""
    ia, ib = (json.loads((Path(p) / "meta/info.json").read_text()) for p in (a, b))
    diffs = []
    for key in ("fps", "robot_type"):
        if ia.get(key) != ib.get(key):
            diffs.append(f"{key}: {ia.get(key)} != {ib.get(key)}")
    fa = {k: v for k, v in ia["features"].items()}
    fb = {k: v for k, v in ib["features"].items()}
    for k in sorted(set(fa) | set(fb)):
        if k not in fa or k not in fb:
            diffs.append(f"{k}: only in {'b' if k not in fa else 'a'}")
            continue
        for field_ in ("dtype", "shape", "names"):
            va, vb = fa[k].get(field_), fb[k].get(field_)
            if field_ == "names" and fa[k]["dtype"] in ("video", "image"):
                continue
            if list(va or []) != list(vb or []) if isinstance(va, list) or isinstance(vb, list) else va != vb:
                diffs.append(f"{k}.{field_}: {va} != {vb}")
    return diffs
