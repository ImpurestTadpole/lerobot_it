"""Which joint directions are right? Draw the modelled right arm on the real head-camera image.

    uv run python scripts/overlay_check.py [dataset_root] [n_frames]

For recorded frames where the right hand is near its lowest point (low over the table, so in the
head camera's view), the right arm's shoulder -> elbow -> wrist -> fingertips is computed for
each joint-direction option, from the frame's own joint values, and projected into that frame's
head image. The head's pose comes from the URDF's head chain at the frame's head_pan/head_tilt,
under each head-direction option (also unverified), one panel each. The right option's chain
lies on the real arm, its fingertip dot on the real gripper. Writes data/overlay/*.png.

The head camera's intrinsics are approximate: a D435i's colour field of view (69 x 42 deg) at the
recorded 640 x 360, principal point at the centre; the optical frame is the URDF head_camera link
with x forward, y left, z up (ROS body axes).
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from icl_taskgen.robot import load, load_config, unit_scales
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ARM_OPTIONS = {  # LeRobot -> URDF direction per joint 1..5, and the colour drawn
    "all +1 (driver)": ([1, 1, 1, 1, 1], (255, 60, 60)),
    "j4 flipped": ([1, 1, 1, -1, 1], (60, 200, 255)),
    "j3+j4 flipped": ([1, 1, -1, -1, 1], (80, 255, 80)),
}
HEAD_OPTIONS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]  # (pan dir, tilt dir)
LINKS = ["right_arm_link_1", "right_arm_link_3", "right_arm_link_5"]  # shoulder, elbow, wrist
W, H = 640, 360
FX = (W / 2) / np.tan(np.radians(69.0 / 2))
FY = (H / 2) / np.tan(np.radians(42.0 / 2))


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, a):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def transform(rot, xyz):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rot, xyz
    return t


def head_chain(urdf: Path):
    """(origin transform, axis) of head_pan_joint, head_tilt_joint, and the fixed camera joint."""
    root = ET.parse(urdf).getroot()
    out = {}
    for j in root.findall("joint"):
        if j.get("name") in ("head_pan_joint", "head_tilt_joint", "head_camera_joint"):
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz").split()]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
            ax = j.find("axis")
            axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [1, 0, 0]
            out[j.get("name")] = (transform(rpy_matrix(*rpy), xyz), axis)
    return out


def camera_in_base(chain, pan: float, tilt: float) -> np.ndarray:
    (tp, ap), (tt, at), (tc, _) = chain["head_pan_joint"], chain["head_tilt_joint"], chain["head_camera_joint"]
    return tp @ transform(axis_angle(ap, pan), [0, 0, 0]) @ tt @ transform(axis_angle(at, tilt), [0, 0, 0]) @ tc


def project(cam: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Base-frame points -> pixels; NaN behind the camera."""
    local = (np.linalg.inv(cam) @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
    x, y, z = local.T
    u = W / 2 - FX * y / x
    v = H / 2 - FY * z / x
    uv = np.c_[u, v]
    uv[x <= 0.01] = np.nan
    return uv


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = Path(args[0]) if args else Path.home() / ".cache/huggingface/lerobot/Odog16/keys_into_bowl_ob15_depth_rgb"
    n = int(args[1]) if len(args) > 1 else 6
    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    col = {k: i for i, k in enumerate(names)}
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    state = np.stack(frames["observation.state"].to_numpy())
    arm_cols = [col[f"right_arm_{j}.pos"] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]

    cfg = load_config("configs/ob15_right_arm.yaml")
    arm = load(cfg)
    chain = head_chain(arm.urdf)
    lift0 = arm.lift_m

    # Frames: per episode, the frame where the right hand (under the configured mapping) is lowest;
    # n episodes spread over the dataset.
    deg = state[:, arm_cols]
    q_cfg = arm.lerobot_to_urdf(deg).astype(np.float32)
    z = np.array([arm.robot.ee_pose(q, 0).position[2] for q in q_cfg]) - (state[:, col["gantry.height_mm"]] / 1000 - lift0)
    ep = frames["episode_index"].to_numpy()
    episodes = np.unique(ep)[np.linspace(0, len(np.unique(ep)) - 1, n).astype(int)]
    picks = [np.flatnonzero(ep == e)[np.argmin(z[ep == e])] for e in episodes]

    ds = LeRobotDataset(f"local/{root.name}", root=root)
    out = Path("data/overlay")
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    for k in picks:
        global_index = int(frames["index"].to_numpy()[k])
        img = (ds[global_index]["observation.images.head"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        dz = state[k, col["gantry.height_mm"]] / 1000 - lift0  # arm moves with the lift, the head does not
        panels = []
        for pan_dir, tilt_dir in HEAD_OPTIONS:
            hsc = unit_scales(cfg)["head"]
            cam = camera_in_base(chain, pan_dir * np.radians(state[k, col["head_pan.pos"]] * hsc[0]),
                                 tilt_dir * np.radians(state[k, col["head_tilt.pos"]] * hsc[1]))
            panel = Image.fromarray(img.copy())
            draw = ImageDraw.Draw(panel)
            for label, (dirs, colour) in ARM_OPTIONS.items():
                q = (np.radians(deg[k] * arm.deg_per_unit) * np.asarray(dirs)).astype(np.float32)
                pts = [np.asarray(arm.robot.link_pose(q, link).position, dtype=np.float64) for link in LINKS]
                pts.append(np.asarray(arm.robot.ee_pose(q, 0).position, dtype=np.float64))
                pts = np.array(pts) - (0, 0, dz)
                uv = project(cam, pts)
                # Draw what is in front of the camera: each segment whose ends both are.
                for a, b in zip(uv[:-1], uv[1:]):
                    if not (np.isnan(a).any() or np.isnan(b).any()):
                        draw.line([tuple(a), tuple(b)], fill=colour, width=3)
                tip = uv[-1]
                if not np.isnan(tip).any():
                    draw.ellipse([tip[0] - 7, tip[1] - 7, tip[0] + 7, tip[1] + 7], outline=colour, width=3)
                    draw.text((tip[0] + 9, tip[1] - 6), label.split()[0], fill=colour, font=font)
            draw.text((6, 6), f"head dirs pan {pan_dir:+d} tilt {tilt_dir:+d}", fill=(255, 255, 255), font=font)
            panels.append(panel)
        grid = Image.new("RGB", (2 * W, 2 * H + 24))
        for i, panel in enumerate(panels):
            grid.paste(panel, ((i % 2) * W, (i // 2) * H))
        legend = ImageDraw.Draw(grid)
        x = 6
        for label, (_, colour) in ARM_OPTIONS.items():
            legend.text((x, 2 * H + 6), f"■ {label}", fill=colour, font=font)
            x += 200
        path = out / f"{root.name}_ep{ep[k]:03d}_frame{global_index}.png"
        grid.save(path)
        print(f"{path}  (head pan {state[k, col['head_pan.pos']]:.0f}, tilt {state[k, col['head_tilt.pos']]:.0f}; "
              f"gripper {state[k, col['right_arm_gripper.pos']]:.0f})")


if __name__ == "__main__":
    main()
