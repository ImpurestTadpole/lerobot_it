"""Do closed pads stop at the held object? Pad gap vs the object's width, and a wrist image.

    MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        uv run python scripts/check_grip_width.py [EXPORT_ROOT] [episodes ...]
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from icl_taskgen.render import SceneRenderer, frames_from_export, object_width, pad_gap_mm
from icl_taskgen.robot import expand_xacro, load_config

export = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/ob15_pick_lift")
episodes = [int(a) for a in sys.argv[2:]] or [0, 1, 2, 3]
cfg = load_config("configs/ob15_right_arm.yaml")
hold = dict(cfg["hold"], head_directions=cfg["cameras"]["head"].get("head_directions", [1, -1]))
r = SceneRenderer(cfg, expand_xacro(cfg), cameras=["right_wrist"])
r.new_episode()
m, d = r.model, r.data
for ep in episodes:
    frames, _ = frames_from_export(export, ep, hold, cfg["hold"]["other_arm_rest"], arm="right")
    f = frames[-1]
    r.set_frame(f)
    q = d.qpos[m.joint("right_pinc_open_gripper").qposadr[0]]
    row = f.objects[f.holding["right"]]
    y = d.xmat[m.body("right_pinc_open_base_link").id].reshape(3, 3)[:, 1]
    print(f"episode {ep}: gripper channel {f.grippers['right']:.2f}; pad gap {pad_gap_mm(q):.1f} mm, object width "
          f"across the fingers {1000 * object_width(row, y):.1f} mm (kind {int(row[1])})")
    Image.fromarray(r.render("right_wrist")).save(f"data/grip_width_ep{ep}.png")
