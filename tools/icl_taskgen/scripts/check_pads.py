"""Recheck the wrist cameras with the real pads and the lens model: where are the yellow pads?

    MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        uv run python scripts/check_pads.py

For recorded frames (right: keys_into_bowl 18195 open, 1753 closed; left: block_passing_gv 11199
open, 10980 closed) it renders the wrist camera at the frame's joints and gripper, side by side
with the real image, and measures the yellow pads in both (HSV threshold): centroid, area, and the
offset between them. Writes data/wrist_check/pads_*.png.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from icl_taskgen.render import Frame, SceneRenderer
from icl_taskgen.robot import expand_xacro, load_config, pos_to_urdf
from lerobot.datasets.lerobot_dataset import LeRobotDataset

DATA = Path.home() / ".cache/huggingface/lerobot/Odog16"
CASES = [("right", "keys_into_bowl_ob15_depth_rgb", 18195), ("right", "keys_into_bowl_ob15_depth_rgb", 1753),
         ("left", "block_passing_gv", 11199), ("left", "block_passing_gv", 10980)]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def yellow(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 90)


def stats(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.mean(), ys.mean()]), len(xs)


def main() -> None:
    cfg = load_config("configs/ob15_right_arm.yaml")
    r = SceneRenderer(cfg, expand_xacro(cfg), cameras=["right_wrist", "left_wrist"])
    r.new_episode()
    dirs = {s: np.asarray(cfg["mapping"][s]["directions"], dtype=np.float64) for s in ("right", "left")}
    g = cfg["gripper"]
    out = Path("data/wrist_check")
    datasets, rows = {}, []
    for side, name, gi in CASES:
        root = DATA / name
        if name not in datasets:
            info = json.loads((root / "meta/info.json").read_text())
            frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
            datasets[name] = (info, frames, LeRobotDataset(f"local/{name}", root=root))
        info, frames, ds = datasets[name]
        col = {n: k for k, n in enumerate(info["features"]["observation.state"]["names"])}
        s = np.stack(frames["observation.state"].to_numpy())[int(np.flatnonzero(frames["index"].to_numpy() == gi)[0])]
        joints = {"gantry_axis": s[col["gantry.height_mm"]] / 1000.0}
        for arm in ("right", "left"):
            deg = s[[col[f"{arm}_arm_{j}.pos"] for j in JOINTS]]
            joints.update({f"{arm}_arm_joint_{k + 1}": v for k, v in enumerate(pos_to_urdf(cfg, arm, deg))})
        # LeRobot gripper.pos -> batchplan channel (1 open, 0 closed), the measured polarity.
        grip = {arm: float(np.clip((s[col[f"{arm}_arm_gripper.pos"]] - g["closed_pos"]) / (g["open_pos"] - g["closed_pos"]), 0, 1))
                for arm in ("right", "left")}
        # The recordings' table (scripts/probe_real_fk.py: top ~0.60 m in base_link), for context.
        table = np.array([[1, 0, 0.30, -0.10, 0.585, 0.30, 0.45, 0.015, 0, 0, 0, 1]], dtype=np.float64)
        r.set_frame(Frame(joints, grip, table))
        raw = r.render_raw(f"{side}_wrist")
        Image.fromarray(raw).save(out / f"pads_raw_{side}_{gi}.png")
        sim = r.lenses[f"{side}_wrist"].apply(raw)
        real = (ds[gi][f"observation.images.{side}_wrist"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        a, b = stats(yellow(real)), stats(yellow(sim))
        state = "open" if grip[side] > 0.5 else "closed"
        if a and b:
            d = b[0] - a[0]
            rows.append((side, gi, state, a, b, d))
            print(f"{side} wrist, frame {gi} ({state}): real pads at ({a[0][0]:.0f}, {a[0][1]:.0f}) px, "
                  f"{a[1]} px; sim at ({b[0][0]:.0f}, {b[0][1]:.0f}), {b[1]} px; offset ({d[0]:+.0f}, {d[1]:+.0f}) px, "
                  f"area ratio {b[1] / a[1]:.2f}")
        else:
            print(f"{side} wrist, frame {gi}: no yellow found in {'real' if not a else 'sim'}")
        pair = Image.new("RGB", (1280, 378), "white")
        pair.paste(Image.fromarray(real), (0, 18))
        pair.paste(Image.fromarray(sim), (640, 18))
        dr = ImageDraw.Draw(pair)
        dr.text((4, 3), f"real {side}_wrist frame {gi} ({state})", fill=(0, 0, 0))
        dr.text((644, 3), "sim: CAD camera, TPU pads, fisheye placeholder (D = 0)", fill=(0, 0, 0))
        for (stat, x0) in ((a, 0), (b, 640)):
            if stat:
                cx, cy = stat[0]
                dr.ellipse([x0 + cx - 6, 18 + cy - 6, x0 + cx + 6, 18 + cy + 6], outline=(255, 0, 0), width=3)
        pair.save(out / f"pads_{side}_{gi}.png")


if __name__ == "__main__":
    main()
