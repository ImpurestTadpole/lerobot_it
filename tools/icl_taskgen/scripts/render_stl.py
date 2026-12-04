"""Render STL meshes side by side (matplotlib), to compare camera brackets by eye.

    uv run python scripts/render_stl.py out.png a.stl [b.stl ...]
"""

import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def read_stl(path: Path) -> np.ndarray:
    """Triangles (n, 3, 3), binary or ASCII STL."""
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        v = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines() if ln.strip().startswith("vertex")]
        return np.asarray(v, dtype=np.float64).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(np.float64)


out, paths = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
fig = plt.figure(figsize=(5 * len(paths), 5))
for k, p in enumerate(paths):
    tri = read_stl(p)
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    ax = fig.add_subplot(1, len(paths), k + 1, projection="3d")
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.clip(normals @ np.array([0.4, -0.5, 0.75]), 0, 1)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=plt.cm.Greys(shade * 0.8 + 0.1), edgecolor="none"))
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=25, azim=-60)
    size = hi - lo
    unit = "mm" if size.max() > 1 else "m"
    ax.set_title(f"{p.name}\n{len(tri)} triangles, {size.round(3).tolist()} {unit}", fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=110)
print(out)
