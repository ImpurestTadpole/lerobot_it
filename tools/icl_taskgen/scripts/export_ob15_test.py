"""Step 7 check: export a few OB15 episodes in the ob15_arms format and compare with a real dataset.

    MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        uv run python scripts/export_ob15_test.py [reference_dataset] [template]

Plans a few instances (Step 5), exports them with rendered cameras to data/scratch/ob15_export_test,
then compares the features with the reference (names, dtypes, shapes, fps, robot type), loads the
export with LeRobotDataset, and checks the values' ranges against the reference's stats.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

import batchplan as bp
from icl_taskgen.export import EpisodeItem, export_ob15, same_schema
from icl_taskgen.pairs import run_template
from icl_taskgen.render import SceneRenderer
from icl_taskgen.robot import expand_xacro, load, load_config
from icl_taskgen.sampling import LOADED_GAP, REACH_HEIGHTS, TABLE
from icl_taskgen.scenes import cached_reach_map
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ref = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache/huggingface/lerobot/Odog16/block_passing_gv"
template = sys.argv[2] if len(sys.argv) > 2 else "pick_lift"
cfg = load_config("configs/ob15_right_arm.yaml")
lift = float(cfg["hold"]["task_lifts_mm"]["mix"])
arm = load(cfg, lift_mm=lift)
device, motion = arm.device(), arm.motion
hand = arm.robot.gripper(0, bp.GripperCalibration(LOADED_GAP, 0.0, {"right_pinc_open_gripper": 0.0}))
reach = cached_reach_map(arm, TABLE, heights=REACH_HEIGHTS, yaws=8, ik=motion.goal_ik, device=device, pitches=motion.grasp_pitches)
rng = np.random.default_rng(5)
pairs, worlds, scenes, _ = run_template(template, 2, 3, arm, device, motion, hand, reach, rng)
items = [EpisodeItem(r.demo, scenes[w], lift, template) for p in pairs for w, r in zip(p.world_indices, p.results)
         if r.demo is not None][:4]
print(f"{len(items)} episodes to export")
renderer = SceneRenderer(cfg, expand_xacro(cfg), cameras=["head", "right_wrist", "left_wrist"])
out = Path("data/scratch/ob15_export_test")
t = time.perf_counter()
export_ob15(out, items, arm, renderer, ref, instances={p.instance.task: p.instance.params for p in pairs})
print(f"exported in {time.perf_counter() - t:.0f} s")

diffs = same_schema(out, ref)
print("schema vs", ref.name, ":", "IDENTICAL" if not diffs else diffs)
ds = LeRobotDataset("local/ob15_export_test", root=out)
info = json.loads((out / "meta/info.json").read_text())
state = np.stack([ds[i]["observation.state"].numpy() for i in range(0, ds.num_frames, 7)])
names = info["features"]["observation.state"]["names"]
rstats = json.loads((ref / "meta/stats.json").read_text())["observation.state"]
print(f"loaded {ds.num_episodes} episodes / {ds.num_frames} frames; images {[k for k in ds.features if 'images' in k]}")
for k, n in enumerate(names):
    lo, hi = state[:, k].min(), state[:, k].max()
    print(f"  {n:28s} sim {lo:8.1f} .. {hi:8.1f}   real {rstats['min'][k]:8.1f} .. {rstats['max'][k]:8.1f}")
frame = ds[0]
print("frame 0 images:", {k: tuple(v.shape) for k, v in frame.items() if "images" in k}, "task:", frame["task"])
