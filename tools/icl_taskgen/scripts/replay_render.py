"""Step 8 (first version): render exported episodes into a LeRobot dataset with camera videos.

    MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        uv run python scripts/replay_render.py EXPORT_ROOT OUT_ROOT [--episodes 0 1] [--cameras head right_wrist left_wrist]

EXPORT_ROOT is a batchplan LeRobot export of OB15 episodes (scripts/run_ob15_templates.py writes
data/ob15_<template>). For each episode it replays the frames in MuJoCo (icl_taskgen.render: the
OB15 with the PincOpen pads, the cameras of the config, the episode's objects, the hold pose for the
lift, head and other arm) and writes OUT_ROOT: the episode's state, action and environment state,
plus one video per camera, and OUT_ROOT/contact_sheet_ep<k>.png (first, middle and last frame
of every camera). CPU only with the Mesa line above. The head camera is a placeholder until its
intrinsics and pose are measured; the wrist lenses are placeholders until calibrate_wrist.py runs.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from icl_taskgen.render import SceneRenderer, frames_from_export
from icl_taskgen.robot import expand_xacro, load_config
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--episodes", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--cameras", nargs="*", default=["head", "right_wrist", "left_wrist"])
    ap.add_argument("--config", default="tools/icl_taskgen/configs/ob15_right_arm.yaml")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    hold = dict(cfg["hold"], head_directions=cfg["cameras"]["head"].get("head_directions", [1, -1]))
    renderer = SceneRenderer(cfg, expand_xacro(cfg), cameras=args.cameras, seed=args.seed)
    info = json.loads((args.export / "meta/info.json").read_text())
    tasks = pd.read_parquet(args.export / "meta/tasks.parquet")
    task_of = {int(i): t for t, i in zip(tasks.index, tasks["task_index"])}
    data = pd.concat(pd.read_parquet(p) for p in sorted((args.export / "data").rglob("*.parquet")))

    features = {k: info["features"][k] for k in ("observation.state", "action", "observation.environment_state")}
    for name in args.cameras:
        cam = cfg["cameras"][name]
        features[f"observation.images.{name}"] = {"dtype": "video", "shape": (cam["height"], cam["width"], 3),
                                                  "names": ["height", "width", "channels"]}
    if args.out.exists():
        shutil.rmtree(args.out)
    ds = LeRobotDataset.create(f"local/{args.out.name}", fps=int(info["fps"]), features=features, root=args.out,
                               robot_type="ob15", use_videos=True)
    for ep in args.episodes:
        rows = data[data["episode_index"] == ep].sort_values("frame_index")
        frames, _ = frames_from_export(args.export, ep, hold, cfg["hold"]["other_arm_rest"], arm=cfg["robot"]["arm"])
        task = task_of[int(rows["task_index"].iloc[0])]
        renderer.new_episode()
        t = time.perf_counter()
        keep = {name: [] for name in args.cameras}
        picks = {0, len(frames) // 2, len(frames) - 1}
        for k, (frame, (_, row)) in enumerate(zip(frames, rows.iterrows())):
            renderer.set_frame(frame)
            out = {key: np.asarray(row[key], dtype=np.float32) for key in ("observation.state", "action", "observation.environment_state")}
            for name in args.cameras:
                img = renderer.render(name)
                out[f"observation.images.{name}"] = img
                if k in picks:
                    keep[name].append(img)
            out["task"] = task
            ds.add_frame(out)
        took = time.perf_counter() - t
        ds.save_episode()
        print(f"episode {ep}: {len(frames)} frames x {len(args.cameras)} cameras in {took:.1f} s "
              f"({1000 * took / len(frames):.0f} ms a frame), task '{task}'")
        sheet = Image.new("RGB", (3 * 640, len(args.cameras) * 378), "white")
        draw = ImageDraw.Draw(sheet)
        for r_i, name in enumerate(args.cameras):
            for c_i, img in enumerate(keep[name]):
                small = Image.fromarray(img).resize((640, 360))
                sheet.paste(small, (c_i * 640, r_i * 378 + 18))
            draw.text((4, r_i * 378 + 3), f"{name} (first, middle, last frame)", fill=(0, 0, 0))
        sheet.save(args.out / f"contact_sheet_ep{ep}.png")
    ds.finalize()
    loaded = LeRobotDataset(f"local/{args.out.name}", root=args.out)
    print(f"wrote {loaded.num_episodes} episodes / {loaded.num_frames} frames to {args.out}; "
          f"features {[k for k in loaded.features if k.startswith('observation.images')]}")


if __name__ == "__main__":
    main()
