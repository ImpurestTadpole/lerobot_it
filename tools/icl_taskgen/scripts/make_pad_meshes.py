"""Write the PincOpen TPU finger pad as meshes in the sim's finger link frames (assets/).

    uv run python scripts/cad_extract.py /media/owen/FAST1/PincOpen-main/cad/step/Distal_Rod_TPU.STEP data/distal_tpu.npz
    uv run python scripts/make_pad_meshes.py data/distal_tpu.npz

Registration (all mm). The pad (Distal_Rod_TPU.STEP) has its two pivot holes on z axes at
(34.64, -12.5) (inner, r 1.63) and (34.64, -24.0) (outer, r 1.5), 11.5 mm apart along y. In
pincopen_assembly.STEP the old finger (Distal_Rod) has the same pair at (35.29, -51.32, -0.6) and
(35.29, -62.82): the pad drops onto it by a translation (0.65, -38.82, -0.6). The assembly frame is
the URDF's {arm}_pinc_open_base_link shifted 53.5 mm along x (scripts/wrist_camera_check.py). The
sim's gripper is the parallelogram's inner link: base pivot (53.49, -32.5) mm, 40.0 mm to the
finger joint, which keeps the finger parallel to the base. With the gripper joint at -2.027 rad
its finger joint lands on the assembly's inner hole, (88.78, -51.32) mm. So in the right finger
link ({arm}_pinc_open_right_finger) the pad is the STEP mesh plus (-34.63, 12.5, 7.6) mm, and in
the left finger the y-mirrored mesh plus (-34.63, -12.5, 7.6) mm; the inner hole sits on the joint.
"""

import struct
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "assets"
OFFSET_RIGHT = np.array([-34.63, 12.5, 7.6])
OFFSET_LEFT = np.array([-34.63, -12.5, 7.6])


def write_stl(path: Path, tri: np.ndarray) -> None:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with path.open("wb") as f:
        f.write(b"PincOpen TPU finger pad, finger link frame, m".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        for normal, t in zip(n, tri):
            f.write(struct.pack("<12fH", *normal, *t.reshape(-1), 0))


def main() -> None:
    npz = np.load(sys.argv[1] if len(sys.argv) > 1 else "data/distal_tpu.npz")
    tri = npz[npz.files[0]].astype(np.float64)  # mm, STEP frame
    OUT.mkdir(exist_ok=True)
    right = (tri + OFFSET_RIGHT) / 1000.0
    mirrored = tri * np.array([1.0, -1.0, 1.0])
    left = (mirrored[:, ::-1] + OFFSET_LEFT) / 1000.0  # mirroring flips the winding: reverse it
    write_stl(OUT / "pincopen_pad_right.stl", right)
    write_stl(OUT / "pincopen_pad_left.stl", left)
    for name, t in (("right", right), ("left", left)):
        flat = t.reshape(-1, 3)
        print(f"pad {name}: {len(t)} triangles, extent {np.round(flat.min(0) * 1e3, 1).tolist()} .. "
              f"{np.round(flat.max(0) * 1e3, 1).tolist()} mm (finger link frame)")


if __name__ == "__main__":
    main()
