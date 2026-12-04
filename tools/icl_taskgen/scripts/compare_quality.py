"""The same frame rendered at full quality and at fast settings, every camera side by side.

    MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        uv run python scripts/compare_quality.py [EXPORT_ROOT] [episode] [frame] [max_faces]
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from icl_taskgen.render import SceneRenderer, frames_from_export
from icl_taskgen.robot import expand_xacro, load_config

export = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/ob15_pick_lift")
episode = int(sys.argv[2]) if len(sys.argv) > 2 else 1
frame_k = int(sys.argv[3]) if len(sys.argv) > 3 else -1
fast_faces = int(sys.argv[4]) if len(sys.argv) > 4 else 1500

cfg = load_config("configs/ob15_right_arm.yaml")
hold = dict(cfg["hold"], head_directions=cfg["cameras"]["head"].get("head_directions", [1, -1]))
frames, _ = frames_from_export(export, episode, hold, cfg["hold"]["other_arm_rest"], arm=cfg["robot"]["arm"])
frame = frames[frame_k]
variants = [("full meshes, shadows", dict(max_faces=None, shadows=True)),
            (f"<= {fast_faces} faces, no shadows", dict(max_faces=fast_faces, shadows=False))]
cams = list(cfg["cameras"])
sheet = Image.new("RGB", (len(variants) * 640, len(cams) * 378), "white")
draw = ImageDraw.Draw(sheet)
for c, (label, kw) in enumerate(variants):
    r = SceneRenderer(cfg, expand_xacro(cfg), seed=0, **kw)
    r.new_episode()
    r.set_frame(frame)
    for k, cam in enumerate(cams):
        sheet.paste(Image.fromarray(r.render(cam)), (c * 640, k * 378 + 18))
        draw.text((c * 640 + 4, k * 378 + 3), f"{cam}: {label}", fill=(0, 0, 0))
out = Path("data/render_quality.png")
sheet.save(out)
print(out)
