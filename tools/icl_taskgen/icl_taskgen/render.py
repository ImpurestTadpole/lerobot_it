"""Step 8: render episodes in MuJoCo from the OB15's cameras (kinematic replay, CPU friendly).

The scene is the OB15 URDF (the config's xacro, meshes from ~/ros2_ws and the Jetson's
description), with:
- the PincOpen TPU pads (assets/) in place of the sim finger visuals, yellow with jitter;
- the URDF's own wrist-camera meshes hidden (the cameras sit inside them);
- cameras from the config (pose on a link; pinhole, or fisheye applied after a pinhole render);
- reusable object slots (boxes, cylinders) whose size, pose and colour are set per frame.

Joint values are URDF radians; the gripper channel is batchplan's (1 open, 0 closed), mapped to the
PincOpen joint by pad gap (gripper_range) and on to its mimic joints.

Rendering needs an OpenGL context: on a machine whose GPU must stay free, run with Mesa's CPU
rasterizer, MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {"ob15_description": "/home/owen/ob15_description_jetson", "pinc_open_driver": "/home/owen/ros2_ws/src/pinc_open_driver"}
GRIPPER_OPEN = -2.44
MAX_BOXES, MAX_CYLINDERS = 8, 4

# The sim gripper is the PincOpen parallelogram's inner link: base pivot 32.5 mm off the centre
# line, 40.0 mm to the finger joint, at 30 deg + q/2 (q: the URDF's {arm}_pinc_open_gripper). The
# TPU pad's inner face is 4.8 mm inward of that joint (scripts/make_pad_meshes.py). So the gap
# between the pads is 2 * (27.7 - 40 sin(30 deg + q/2)) mm: touching at q = +0.483 rad, past the
# URDF's closed limit (0, a 15.4 mm gap), and 106.7 mm at its open limit (-2.44).
PIVOT_MM, LINK_MM, PAD_INSET_MM = 32.5, 40.0, 4.8


def pad_gap_mm(q: float) -> float:
    return 2.0 * (PIVOT_MM - PAD_INSET_MM - LINK_MM * np.sin(np.radians(30.0) + q / 2.0))


def q_for_gap(gap_mm: float) -> float:
    s = (PIVOT_MM - PAD_INSET_MM - gap_mm / 2.0) / LINK_MM
    return float(2.0 * (np.arcsin(np.clip(s, -1.0, 1.0)) - np.radians(30.0)))


def gripper_range(cfg: dict) -> tuple[float, float]:
    """(q open, q closed) for rendering: from the measured pad gaps when the config has them; until
    then pads touching when closed, and the URDF's open limit when open."""
    g = cfg["gripper"]
    q_open = q_for_gap(g["open_mm"]) if g.get("open_mm") is not None else GRIPPER_OPEN
    q_closed = q_for_gap(g["closed_mm"]) if g.get("closed_mm") is not None else q_for_gap(0.0)
    return q_open, q_closed
OBJECT_COLOURS = [(0.85, 0.2, 0.2), (0.2, 0.6, 0.9), (0.95, 0.8, 0.2), (0.3, 0.75, 0.35), (0.6, 0.35, 0.8), (0.95, 0.55, 0.2)]


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def mujoco_urdf(urdf: Path) -> tuple[str, dict]:
    """URDF text MuJoCo compiles: absolute mesh paths, no collision geometry, fixed links kept;
    and the mimic joints, which MuJoCo's URDF import drops (applied by hand per frame)."""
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
    for link in root.findall("link"):
        for c in link.findall("collision"):
            link.remove(c)
    ext = ET.SubElement(root, "mujoco")
    ET.SubElement(ext, "compiler", {"fusestatic": "false", "discardvisual": "false", "strippath": "false",
                                    "balanceinertia": "true"})
    return ET.tostring(root, encoding="unicode"), mimic


def read_stl(path: Path) -> np.ndarray:
    """Triangles (n, 3, 3) of a binary or ASCII STL."""
    import struct

    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        v = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines()
             if ln.strip().startswith("vertex")]
        return np.asarray(v, dtype=np.float64).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(np.float64)


def write_stl(path: Path, tri: np.ndarray) -> None:
    import struct

    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tri
    path.write_bytes(b"simplified".ljust(80, b" ") + struct.pack("<I", len(tri)) + rec.tobytes())


def simplified(path: Path, max_faces: int, cache: Path) -> Path:
    """`path`, or a decimated copy with at most `max_faces` triangles (cached by file and target).
    The renderer is geometry-bound: the OB15's visual meshes total ~900k triangles, mostly in
    parts the cameras barely see (gantry, base, wheels)."""
    import hashlib

    import fast_simplification

    tri = read_stl(path)
    if len(tri) <= max_faces:
        return path
    key = hashlib.sha1(f"{path}:{path.stat().st_mtime}:{max_faces}".encode()).hexdigest()[:12]
    out = cache / f"{path.stem.replace(' ', '_')}-{key}.stl"
    if not out.exists():
        verts, inverse = np.unique(np.round(tri.reshape(-1, 3), 7), axis=0, return_inverse=True)
        faces = inverse.reshape(-1, 3)
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        v2, f2 = fast_simplification.simplify(verts.astype(np.float32), faces.astype(np.int64),
                                              target_reduction=1.0 - max_faces / len(faces))
        cache.mkdir(parents=True, exist_ok=True)
        write_stl(out, v2[f2])
    return out


def object_width(row: np.ndarray, direction: np.ndarray) -> float:
    """Width (m) of a batchplan obstacle row along a world direction: a box's extent along it, a
    cylinder's diameter (grasped across its axis), a sphere's diameter."""
    kind, size = int(round(row[1])), np.asarray(row[5:8], dtype=np.float64)
    if kind == 0:
        x, y, z, w = row[8:12]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        u = np.asarray(direction, dtype=np.float64)
        return float(2.0 * np.sum(np.abs(R.T @ (u / np.linalg.norm(u))) * size))
    return float(2.0 * size[0])


class Lens:
    """A camera's projection: a pinhole render, remapped to the lens's model if it is a fisheye."""

    def __init__(self, cam: dict):
        self.width, self.height = int(cam["width"]), int(cam["height"])
        lens = cam.get("lens") or {"model": "pinhole"}
        self.fisheye = lens.get("model") == "fisheye"
        if not self.fisheye:
            fx = (self.width / 2) / np.tan(np.radians(cam["fov_h_deg"]) / 2)
            self.render_size = (self.width, self.height)
            self.fovy = float(np.degrees(2 * np.arctan((self.height / 2) / fx)))
            return
        K, D = np.asarray(lens["K"], dtype=np.float64), np.asarray(lens["D"], dtype=np.float64)
        # Undistorted directions of every output pixel; the pinhole render covers them with margin.
        u, v = np.meshgrid(np.arange(self.width, dtype=np.float64), np.arange(self.height, dtype=np.float64))
        pts = np.stack([u.ravel(), v.ravel()], axis=1)[:, None, :]
        und = cv2.fisheye.undistortPoints(pts, K, D).reshape(self.height, self.width, 2)  # x/z, y/z
        reach = np.abs(und).reshape(-1, 2).max(axis=0) * 1.02
        # Pinhole render: twice the output size, focal length so the image half-sizes reach `reach`.
        rw, rh = 2 * self.width, 2 * self.height
        f = min((rw / 2) / reach[0], (rh / 2) / reach[1])
        self.render_size = (rw, rh)
        self.fovy = float(np.degrees(2 * np.arctan((rh / 2) / f)))
        self.map_x = (rw / 2 + f * und[..., 0]).astype(np.float32)
        self.map_y = (rh / 2 + f * und[..., 1]).astype(np.float32)

    def apply(self, image: np.ndarray) -> np.ndarray:
        if not self.fisheye:
            return image
        return cv2.remap(image, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


@dataclass
class Frame:
    """What one rendered frame shows: URDF joint values, gripper channels, objects."""

    joints: dict[str, float]
    grippers: dict[str, float]  # side -> batchplan gripper channel (1 open, 0 closed)
    objects: np.ndarray  # (k, 12): present, kind, centre xyz, size xyz, quaternion xyzw (batchplan)
    # side -> the row of `objects` that hand closes on (the episode's carried object), if any: a
    # closing gripper stops at its width across the fingers instead of closing through it.
    holding: dict[str, int] | None = None


class SceneRenderer:
    def __init__(self, cfg: dict, urdf: Path, cameras: list[str] | None = None, seed: int = 0,
                 max_faces: int | dict | None = None, shadows: bool | None = None):
        render_cfg = cfg.get("render", {})
        max_faces = render_cfg.get("mesh_faces") if max_faces is None else max_faces
        shadows = render_cfg.get("shadows", True) if shadows is None else shadows
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.camera_names = cameras or list(cfg["cameras"])
        text, self.mimic = mujoco_urdf(urdf)
        spec = mujoco.MjSpec.from_string(text)
        # Triangle budgets by what the cameras see: a number for every mesh, or a dict of file-stem
        # substrings to budgets with "default" (config render.mesh_faces).
        budgets = max_faces if isinstance(max_faces, dict) else ({"default": max_faces} if max_faces else None)
        if budgets:
            for mesh in spec.meshes:
                stem = Path(mesh.file).stem.lower()
                cap = next((v for k, v in budgets.items() if k != "default" and k.lower() in stem), budgets.get("default"))
                if cap:
                    mesh.file = str(simplified(Path(mesh.file), int(cap), ROOT / "data/cache/meshes"))
        self.lenses = {name: Lens(cfg["cameras"][name]) for name in self.camera_names}
        width = max(lens.render_size[0] for lens in self.lenses.values())
        height = max(lens.render_size[1] for lens in self.lenses.values())
        spec.visual.global_.offwidth = max(width, 640)
        spec.visual.global_.offheight = max(height, 480)
        # The wrist cameras see their own fingers a few cm away. MuJoCo's near plane is a fraction
        # of the model's extent (which the floor enlarges), so fix the extent and set a small one:
        # 1 m extent, near plane 3 mm.
        spec.stat.extent = 1.0
        # Shadow map size: MuJoCo's default 4096 x 4096 is filled for every camera render, which on
        # a CPU rasterizer costs more than the scene (config render.shadow_size).
        spec.visual.quality.shadowsize = int(render_cfg.get("shadow_size", 4096))
        spec.visual.map.znear = 0.003
        spec.visual.map.zfar = 20.0
        # A head light and ambient light so surfaces facing away from the top light still read in
        # their colour (the pads' faces the wrist camera sees are mostly side-lit).
        spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
        spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
        spec.worldbody.add_light(pos=[0.5, 0, 2.2], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], castshadow=shadows)
        spec.worldbody.add_light(pos=[0.2, -0.8, 1.6], dir=[0.2, 0.6, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.1], pos=[0, 0, -0.08],
                                rgba=[0.45, 0.42, 0.40, 1])  # the floor, about where it is under base_link

        # Pads in place of the finger visuals.
        pads = cfg["pads"]
        for side in ("left", "right"):
            for finger in ("left", "right"):
                body = spec.body(f"{side}_pinc_open_{finger}_finger")
                for g in list(body.geoms):
                    spec.delete(g)
                mesh_name = f"pad_{side}_{finger}"
                spec.add_mesh(name=mesh_name, file=str(ROOT / pads[f"{finger}_finger_mesh"]))
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, rgba=list(pads["rgba"]),
                              name=f"{mesh_name}_geom", contype=0, conaffinity=0)

        # Cameras: config frame x = optical axis, z = image up; MuJoCo looks along -z with y up.
        for name in self.camera_names:
            cam = cfg["cameras"][name]
            R = rpy_matrix(*cam["rpy"])
            look, up = R[:, 0], R[:, 2]
            z = -look
            x = np.cross(up, z)
            spec.body(cam["parent"]).add_camera(name=name, pos=list(cam["xyz"]), xyaxes=[*x, *up],
                                                fovy=self.lenses[name].fovy)

        # Object slots: mocap bodies, sizes and colours set per episode.
        self.slots = {"box": [], "cylinder": []}
        for kind, n, gtype in (("box", MAX_BOXES, mujoco.mjtGeom.mjGEOM_BOX), ("cylinder", MAX_CYLINDERS, mujoco.mjtGeom.mjGEOM_CYLINDER)):
            for k in range(n):
                b = spec.worldbody.add_body(name=f"obj_{kind}_{k}", mocap=True, pos=[0, 0, -10])
                b.add_geom(name=f"obj_{kind}_{k}_geom", type=gtype, size=[0.01, 0.01, 0.01], rgba=[1, 1, 1, 0],
                           contype=0, conaffinity=0)
                self.slots[kind].append(f"obj_{kind}_{k}")

        self.model = spec.compile()
        m = self.model
        # The real gripper's finger links are white (the sim meshes default to blue).
        for side in ("left", "right"):
            for finger in ("left", "right"):
                body = m.body(f"{side}_pinc_open_{finger}_arm").id
                for gi in range(m.ngeom):
                    if m.geom_bodyid[gi] == body:
                        m.geom_rgba[gi] = (0.93, 0.93, 0.92, 1.0)
        self.q_open, self.q_closed = gripper_range(cfg)
        hidden = {m.body(n).id for n in ("right_wrist_camera", "left_wrist_camera")}
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in hidden:
                m.geom_rgba[g, 3] = 0.0
        self.pad_geoms = [m.geom(f"pad_{s}_{f}_geom").id for s in ("left", "right") for f in ("left", "right")]
        self.data = mujoco.MjData(m)
        self.renderers = {}
        for name, lens in self.lenses.items():
            key = lens.render_size
            if key not in self.renderers:
                self.renderers[key] = mujoco.Renderer(m, key[1], key[0])
        self.object_colours: list[tuple] = []

    # ── per episode ──
    def new_episode(self) -> None:
        """Re-draw colours: the pads' jitter and the objects' colours."""
        m, j = self.model, float(self.cfg["pads"]["colour_jitter"])
        base = np.asarray(self.cfg["pads"]["rgba"][:3])
        colour = np.clip(base + self.rng.uniform(-j, j, 3), 0, 1)
        for g in self.pad_geoms:
            m.geom_rgba[g, :3] = colour
        order = self.rng.permutation(len(OBJECT_COLOURS))
        self.object_colours = [OBJECT_COLOURS[k] for k in order]

    # ── per frame ──
    def set_frame(self, frame: Frame) -> None:
        m, d = self.model, self.data
        d.qpos[:] = 0
        for name, value in frame.joints.items():
            d.qpos[m.joint(name).qposadr[0]] = value
        holding = frame.holding or {}
        if holding:
            mujoco.mj_kinematics(m, d)  # the hands' orientations, for the widths across the fingers
        for side, g in frame.grippers.items():
            q_closed = self.q_closed
            row = holding.get(side)
            if row is not None and row < len(frame.objects) and frame.objects[row][0] > 0.5:
                closing = d.xmat[m.body(f"{side}_pinc_open_base_link").id].reshape(3, 3)[:, 1]  # hand y
                q_closed = max(q_for_gap(1000.0 * object_width(frame.objects[row], closing)), self.q_open)
            d.qpos[m.joint(f"{side}_pinc_open_gripper").qposadr[0]] = q_closed + float(g) * (self.q_open - q_closed)
        for joint, (leader, mul, off) in self.mimic.items():
            d.qpos[m.joint(joint).qposadr[0]] = mul * d.qpos[m.joint(leader).qposadr[0]] + off
        used = {"box": 0, "cylinder": 0}
        for k, row in enumerate(frame.objects):
            present, kind = row[0] > 0.5, int(round(row[1]))
            name = {0: "box", 2: "cylinder"}.get(kind)
            if not present or name is None or used[name] >= len(self.slots[name]):
                continue
            body = self.slots[name][used[name]]
            used[name] += 1
            b, g = m.body(body), m.geom(f"{body}_geom")
            size = row[5:8]
            m.geom_size[g.id] = size if name == "box" else (size[0], size[2], 0)
            # Obstacle 0 is the table: a table colour; the rest cycle through the object colours.
            m.geom_rgba[g.id] = (0.88, 0.87, 0.84, 1.0) if k == 0 else (*self.object_colours[(k - 1) % len(self.object_colours)], 1.0)
            mid = b.mocapid[0]
            d.mocap_pos[mid] = row[2:5]
            x, y, z, w = row[8:12]
            d.mocap_quat[mid] = (w, x, y, z)
        for name in ("box", "cylinder"):
            for body in self.slots[name][used[name]:]:
                m.geom_rgba[m.geom(f"{body}_geom").id, 3] = 0.0
                d.mocap_pos[m.body(body).mocapid[0]] = (0, 0, -10)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)

    def render_raw(self, camera: str) -> np.ndarray:
        """The pinhole render before the lens model is applied."""
        lens = self.lenses[camera]
        r = self.renderers[lens.render_size]
        r.update_scene(self.data, camera)
        return r.render()

    def render(self, camera: str) -> np.ndarray:
        return self.lenses[camera].apply(self.render_raw(camera))


# ── Episodes exported by batchplan (bp.lerobot.export) ──────────────────────────────────────────


def frames_from_export(root: Path, episode: int, hold: dict, other_arm_rest: list[float], arm: str = "right"):
    """Frames of one episode of a batchplan LeRobot export: its arm joints and gripper from
    observation.state, its objects from observation.environment_state; the lift, head and other
    arm at the hold pose."""
    import json

    import pandas as pd

    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    rows = frames[frames["episode_index"] == episode].sort_values("frame_index")
    state = np.stack(rows["observation.state"].to_numpy())
    env = np.stack(rows["observation.environment_state"].to_numpy())
    other = "left" if arm == "right" else "right"
    meta = json.loads((root / "meta/batchplan.json").read_text())
    carried = meta["episodes"][episode].get("carried_obstacle")
    holding = {arm: int(carried)} if carried is not None and carried >= 0 else None
    head_dirs = hold.get("head_directions", [1, -1])
    base = {"gantry_axis": float(hold["lift_mm"]) / 1000.0,
            "head_pan_joint": head_dirs[0] * np.radians(hold["head_pan_deg"]),
            "head_tilt_joint": head_dirs[1] * np.radians(hold["head_tilt_deg"])}
    base.update({f"{other}_arm_joint_{k + 1}": float(v) for k, v in enumerate(other_arm_rest)})
    out = []
    for s, e in zip(state, env):
        joints = dict(base)
        for k, n in enumerate(names):
            if n.startswith(f"{arm}_arm_joint_"):
                joints[n] = float(s[k])
        grip = float(s[names.index("gripper")]) if "gripper" in names else 1.0
        out.append(Frame(joints, {arm: grip, other: 1.0}, e[7:].reshape(-1, 12), holding))
    return out, float(info["fps"])
