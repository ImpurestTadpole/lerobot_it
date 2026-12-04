"""Render the right wrist camera at its CAD pose and compare with the real wrist image.

    MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
        uv run python scripts/wrist_camera_check.py [dataset_root] [frame_index ...]

The camera pose comes from PincOpen's pincopen_assembly.STEP (scripts/cad_extract.py): the
U20CAM-1080P module on Camera_basement_2nd_version (same part as Camera_basement), lens axis
(-0.906, 0, 0.423) through the 28 x 28 mm board-hole centre, lens front (-19.5, 0, 61.17) mm.
The assembly frame is the URDF's {arm}_pinc_open_base_link shifted 53.5 mm along x (fingertips at
assembly x 70 mm = TCP 123.5 mm; the base collision box spans the plates' x and z). So in
right_pinc_open_base_link: lens front (0.0340, 0, 0.0612) m, looking along (0.906, 0, -0.423).

For each frame: the real right-wrist image, and renders with the image upright or upside down
(board orientation is not in the CAD), the gripper open or closed (the 0-100 polarity is not
known), and the spec's field of view (103 deg horizontal) or a buyer's ~50 deg measurement.
Rendering is on the CPU (Mesa llvmpipe), so the GPU is untouched.
"""

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from icl_taskgen.robot import load, load_config, pos_to_urdf
from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAM_POS = (0.0340, 0.0, 0.0612)  # m, right_pinc_open_base_link
VIEW = np.array([0.906, 0.0, -0.423])
UP = np.array([0.423, 0.0, 0.906])
W, H = 640, 360
PACKAGES = {"ob15_description": "/home/owen/ob15_description_jetson", "pinc_open_driver": "/home/owen/ros2_ws/src/pinc_open_driver"}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def fovy(h_deg: float) -> float:
    return float(np.degrees(2 * np.arctan(np.tan(np.radians(h_deg) / 2) * H / W)))


def mujoco_urdf(urdf: Path) -> tuple[str, dict]:
    """URDF text MuJoCo compiles (absolute mesh paths, fixed links kept), and the mimic joints."""
    text = urdf.read_text()
    for pkg, path in PACKAGES.items():
        text = text.replace(f"package://{pkg}/", f"{path}/")
    root = ET.fromstring(text)
    mimic = {}
    for j in root.findall("joint"):
        m = j.find("mimic")
        if m is not None:
            mimic[j.get("name")] = (m.get("joint"), float(m.get("multiplier", 1)), float(m.get("offset", 0)))
            j.remove(m)
        for tag in ("collision",):
            pass
    for link in root.findall("link"):
        for c in link.findall("collision"):
            link.remove(c)
    ext = ET.SubElement(root, "mujoco")
    ET.SubElement(ext, "compiler", {"fusestatic": "false", "discardvisual": "false", "strippath": "false", "balanceinertia": "true"})
    return ET.tostring(root, encoding="unicode"), mimic


def build(urdf: Path):
    text, mimic = mujoco_urdf(urdf)
    spec = mujoco.MjSpec.from_string(text)
    spec.worldbody.add_light(pos=[0.5, 0, 2.0], dir=[0, 0, -1], diffuse=[0.9, 0.9, 0.9])
    spec.worldbody.add_light(pos=[0.5, -0.5, 1.5], dir=[0, 0.3, -1], diffuse=[0.4, 0.4, 0.4])
    # A floor and the recordings' table (top z 0.59 in base_link) for context.
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.4, 0.015], pos=[0.25, -0.1, 0.575], rgba=[0.85, 0.85, 0.8, 1])
    # The same pose on both grippers: it lies on the gripper's centre plane (y = 0), so the left
    # camera, mirrored across the robot's centreline, has the same numbers in its own gripper frame
    # (the URDF's left and right wrist camera joints agree, as do the gripper mounts).
    for side in ("right", "left"):
        body = spec.body(f"{side}_pinc_open_base_link")
        for name, up in (("upright", UP), ("flipped", -UP)):
            z = -VIEW  # MuJoCo cameras look along -z
            y = up
            x = np.cross(y, z)
            body.add_camera(name=f"{side}_wrist_{name}", pos=list(CAM_POS), xyaxes=[*x, *y], fovy=fovy(103))
    model = spec.compile()
    # The camera sits inside the URDF's own wrist-camera mesh (board and lens, placed by the OB15
    # assembly within ~3 mm of this pose): hide it, as a real camera does not see itself.
    hidden = {model.body(n).id for n in ("right_wrist_camera", "left_wrist_camera")}
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in hidden:
            model.geom_rgba[g, 3] = 0.0
    return model, mimic


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    side = "left" if "--left" in sys.argv else "right"
    root = Path(args[0]) if args and not args[0].isdigit() else Path.home() / ".cache/huggingface/lerobot/Odog16/keys_into_bowl_ob15_depth_rgb"
    want = [int(a) for a in args if a.isdigit()]
    cfg = load_config("configs/ob15_right_arm.yaml")
    arm = load(cfg)
    model, mimic = build(arm.urdf)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W)

    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    col = {n: k for k, n in enumerate(names)}
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    state = np.stack(frames["observation.state"].to_numpy())
    grip = state[:, col[f"{side}_arm_gripper.pos"]]
    if not want:  # one frame with the gripper at its lowest value and one at its highest, mid-episode
        want = [int(frames["index"].to_numpy()[np.argmin(grip)]), int(frames["index"].to_numpy()[np.argmax(grip)])]
    ds = LeRobotDataset(f"local/{root.name}", root=root)
    dirs = {side: np.asarray(cfg["mapping"][side]["directions"], dtype=np.float64) for side in ("right", "left")}
    out = Path("data/wrist_check")
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    def jid(name: str) -> int:
        return model.joint(name).qposadr[0]

    for gi in want:
        k = int(np.flatnonzero(frames["index"].to_numpy() == gi)[0])
        real = (ds[gi][f"observation.images.{side}_wrist"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        panels = [(f"real {side}_wrist", Image.fromarray(real))]
        for g_name, g_val in (("open", -2.44), ("closed", 0.0)):
            data.qpos[:] = 0
            for a in ("right", "left"):  # not `side`: that is the camera's arm
                pos = state[k, [col[f"{a}_arm_{j}.pos"] for j in JOINTS]]
                for n, v in enumerate(pos_to_urdf(cfg, a, pos)):
                    data.qpos[jid(f"{a}_arm_joint_{n + 1}")] = v
            data.qpos[jid("gantry_axis")] = state[k, col["gantry.height_mm"]] / 1000
            other = "left" if side == "right" else "right"
            data.qpos[jid(f"{side}_pinc_open_gripper")] = g_val
            data.qpos[jid(f"{other}_pinc_open_gripper")] = -2.44
            for joint, (leader, mul, off) in mimic.items():
                data.qpos[jid(joint)] = mul * data.qpos[jid(leader)] + off
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)  # camera poses (mj_kinematics alone leaves them at the origin)
            for cam in (f"{side}_wrist_upright", f"{side}_wrist_flipped"):
                for h_deg in (103, 50):
                    model.cam(cam).fovy[0] = fovy(h_deg)
                    renderer.update_scene(data, cam)
                    panels.append((f"{cam.split('_')[-1]}, gripper {g_name}, {h_deg} deg H", Image.fromarray(renderer.render())))
        cols = 3
        rows = (len(panels) + cols - 1) // cols
        grid = Image.new("RGB", (cols * W, rows * (H + 18)), "white")
        draw = ImageDraw.Draw(grid)
        for i, (label, img) in enumerate(panels):
            x, y = (i % cols) * W, (i // cols) * (H + 18)
            grid.paste(img, (x, y + 18))
            draw.text((x + 4, y + 3), label, fill=(0, 0, 0), font=font)
        path = out / f"{root.name}_{side}_frame{gi}.png"
        grid.save(path)
        print(f"{path}: gripper.pos {grip[k]:.0f}")


if __name__ == "__main__":
    main()
