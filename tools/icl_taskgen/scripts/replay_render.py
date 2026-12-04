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


def run_workers(args) -> None:
    """Shard the episodes over processes: worker k renders every n-th episode into OUT/shard_k,
    with Mesa's rasterizer threads split between the workers. Prints overall throughput."""
    import os
    import subprocess
    import sys

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    threads = max(1, (os.cpu_count() or 1) // args.workers)
    env = dict(os.environ, LP_NUM_THREADS=str(threads))
    env.pop("PYTHONPATH", None)
    procs = []
    t = time.perf_counter()
    for k in range(args.workers):
        eps = args.episodes[k::args.workers]
        if not eps:
            continue
        cmd = [sys.executable, __file__, str(args.export), str(args.out / f"shard_{k}"), "--episodes", *map(str, eps),
               "--cameras", *args.cameras, "--config", args.config, "--seed", str(args.seed + k)]
        log = (args.out / f"shard_{k}.log").open("w")
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    failed = 0
    for p, log in procs:
        failed += p.wait() != 0
        log.close()
    wall = time.perf_counter() - t
    frames = 0
    for k in range(len(procs)):
        try:
            frames += LeRobotDataset(f"local/shard_{k}", root=args.out / f"shard_{k}").num_frames
        except Exception as e:  # noqa: BLE001 - report and go on
            print(f"shard_{k}: {e}")
    print(f"{args.workers} workers (LP_NUM_THREADS={threads}): {len(args.episodes)} episodes, {frames} frames in "
          f"{wall:.0f} s wall = {1000 * wall / max(frames, 1):.1f} ms a frame overall (rendering, writing, encoding); "
          f"{failed} workers failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--episodes", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--cameras", nargs="*", default=["head", "right_wrist", "left_wrist"])
    ap.add_argument("--config", default="tools/icl_taskgen/configs/ob15_right_arm.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="every episode of the export")
    ap.add_argument("--workers", type=int, default=1,
                    help="split the episodes over this many processes, each writing OUT/shard_<k> (CPU cores split)")
    args = ap.parse_args()
    if args.all:
        info0 = json.loads((args.export / "meta/info.json").read_text())
        args.episodes = list(range(int(info0["total_episodes"])))
    if args.workers > 1:
        run_workers(args)
        return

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
        t_render = t_add = 0.0
        keep = {name: [] for name in args.cameras}
        picks = {0, len(frames) // 2, len(frames) - 1}
        for k, (frame, (_, row)) in enumerate(zip(frames, rows.iterrows())):
            t0 = time.perf_counter()
            renderer.set_frame(frame)
            out = {key: np.asarray(row[key], dtype=np.float32) for key in ("observation.state", "action", "observation.environment_state")}
            for name in args.cameras:
                img = renderer.render(name)
                out[f"observation.images.{name}"] = img
                if k in picks:
                    keep[name].append(img)
            out["task"] = task
            t1 = time.perf_counter()
            ds.add_frame(out)
            t_render += t1 - t0
            t_add += time.perf_counter() - t1
        took = time.perf_counter() - t
        t0 = time.perf_counter()
        ds.save_episode()
        t_save = time.perf_counter() - t0
        n = len(frames)
        print(f"episode {ep}: {n} frames x {len(args.cameras)} cameras: render {1000 * t_render / n:.0f} ms, "
              f"add_frame {1000 * t_add / n:.0f} ms, save_episode (encode) {1000 * t_save / n:.0f} ms a frame; "
              f"task '{task}'")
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
