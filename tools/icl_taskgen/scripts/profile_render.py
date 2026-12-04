"""Where does a rendered frame's time go? Profile SceneRenderer on an exported episode.

    MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        uv run python scripts/profile_render.py [EXPORT_ROOT] [episode] [--frames N]

Prints the model's triangles (total and the largest meshes), then per frame: set_frame, each
camera's pinhole render and lens remap, and the LeRobot add_frame of the images (PNG writes).
"""

import shutil
import sys
import time
from pathlib import Path

import numpy as np

from icl_taskgen.render import SceneRenderer, frames_from_export
from icl_taskgen.robot import expand_xacro, load_config

args = [a for a in sys.argv[1:] if not a.startswith("--")]
export = Path(args[0]) if args else Path("data/ob15_pick_lift")
episode = int(args[1]) if len(args) > 1 else 0
n = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 40
max_faces = int(sys.argv[sys.argv.index("--max-faces") + 1]) if "--max-faces" in sys.argv else None
shadows = False if "--no-shadows" in sys.argv else None

cfg = load_config("configs/ob15_right_arm.yaml")
t = time.perf_counter()
r = SceneRenderer(cfg, expand_xacro(cfg), max_faces=max_faces, shadows=shadows)
print(f"build {time.perf_counter() - t:.2f} s")
m = r.model
faces = [(m.mesh(i).name, int(m.mesh_facenum[i])) for i in range(m.nmesh)]
total = sum(f for _, f in faces)
print(f"{m.nmesh} meshes, {total:,} triangles; largest:")
for name, f in sorted(faces, key=lambda x: -x[1])[:10]:
    print(f"   {f:9,d}  {name}")

hold = dict(cfg["hold"], head_directions=cfg["cameras"]["head"].get("head_directions", [1, -1]))
frames, _ = frames_from_export(export, episode, hold, cfg["hold"]["other_arm_rest"], arm=cfg["robot"]["arm"])
frames = frames[:n]
r.new_episode()
timing = {"set_frame": []}
for name in r.camera_names:
    timing[f"{name} render"] = []
    timing[f"{name} lens"] = []
images = []
for f in frames:
    t = time.perf_counter()
    r.set_frame(f)
    timing["set_frame"].append(time.perf_counter() - t)
    row = {}
    for name in r.camera_names:
        t = time.perf_counter()
        raw = r.render_raw(name)
        timing[f"{name} render"].append(time.perf_counter() - t)
        t = time.perf_counter()
        row[name] = r.lenses[name].apply(raw)
        timing[f"{name} lens"].append(time.perf_counter() - t)
    images.append(row)
for key, v in timing.items():
    print(f"{key:22s} {1000 * np.median(v):7.1f} ms median")
per_frame = sum(np.median(v) for v in timing.values())
print(f"render total {1000 * per_frame:.1f} ms a frame ({len(frames)} frames; max_faces {max_faces}, shadows {shadows})")
if "--no-write" in sys.argv:
    sys.exit()

# The LeRobot write of the same images (PNG files, then video encoding at save_episode).
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

out = Path("data/profile_ds")
if out.exists():
    shutil.rmtree(out)
feats = {f"observation.images.{k}": {"dtype": "video", "shape": (360, 640, 3), "names": ["height", "width", "channels"]}
         for k in r.camera_names}
feats["x"] = {"dtype": "float32", "shape": (1,), "names": None}
ds = LeRobotDataset.create("local/profile", fps=30, features=feats, root=out, use_videos=True)
t = time.perf_counter()
for row in images:
    ds.add_frame({**{f"observation.images.{k}": v for k, v in row.items()}, "x": np.zeros(1, np.float32), "task": "t"})
add = time.perf_counter() - t
t = time.perf_counter()
ds.save_episode()
enc = time.perf_counter() - t
print(f"add_frame {1000 * add / len(images):.1f} ms a frame; save_episode (encode) {1000 * enc / len(images):.1f} ms a frame")
