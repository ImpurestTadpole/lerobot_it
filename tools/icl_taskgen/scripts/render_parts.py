"""Render parts of an extracted assembly (scripts/cad_extract.py's .npz) side by side.

    uv run python scripts/render_parts.py ASSEMBLY.npz OUT.png PART [PART ...]
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

npz, out, names = np.load(sys.argv[1]), sys.argv[2], sys.argv[3:]
fig = plt.figure(figsize=(4.5 * len(names), 4.5))
for k, name in enumerate(names):
    tri = npz[name]
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    ax = fig.add_subplot(1, len(names), k + 1, projection="3d")
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.clip(n @ np.array([0.4, -0.5, 0.75]), 0, 1)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=plt.cm.YlOrBr(0.2 + 0.6 * shade), edgecolor="none"))
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=30, azim=-130)
    ax.set_title(f"{name}\n{(hi - lo).round(1).tolist()} mm", fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=100)
print(out)
