#!/usr/bin/env python3
"""Top-down map of a scene: splat centres coloured by their colour, the route, the corridor
edges and the capture camera path. First thing to look at after align_scene.py.

  python scripts/topdown.py --scene scenes/hallway --out out/hallway_topdown.png
"""
import argparse

import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from splatdrive import Scene

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-points", type=int, default=300000)
ap.add_argument("--zmax", type=float, default=None, help="hide Gaussians above this height (m), e.g. ceilings")
a = ap.parse_args()
sc = Scene.load(a.scene)
P = sc.g.means.numpy()
C = sc.g.rgb().numpy()
op = sc.g.opacities().numpy()
m = op > 0.2
if a.zmax is not None:
    m &= P[:, 2] < a.zmax
idx = np.flatnonzero(m)
if len(idx) > a.max_points:
    idx = np.random.default_rng(0).choice(idx, a.max_points, replace=False)
idx = idx[np.argsort(P[idx, 2])]  # draw higher points last
tr = sc.track
fig, ax = plt.subplots(figsize=(9, 9))
ax.scatter(P[idx, 0], P[idx, 1], c=C[idx], s=0.5, linewidths=0)
ax.plot(tr.xy[:, 0], tr.xy[:, 1], "m-", lw=1.2, label="route")
for e in tr.edges():
    ax.plot(e[:, 0], e[:, 1], "m--", lw=0.8)
if sc.capture_cams is not None:
    cc = sc.capture_cams[:, :3, 3]
    ax.plot(cc[:, 0], cc[:, 1], "c.", ms=2, label="capture cameras")
lo, hi = tr.xy.min(0) - 3 * tr.half_width - 1, tr.xy.max(0) + 3 * tr.half_width + 1
ax.set_xlim(lo[0], hi[0])
ax.set_ylim(lo[1], hi[1])
ax.set_aspect("equal")
ax.set_facecolor("black")
ax.legend(loc="upper right", fontsize=8)
ax.set_title(f"{sc.meta.get('name', a.scene)}: route {tr.length:.1f} m, half-width {tr.hw_v.min():.2f}-{tr.hw_v.max():.2f} m")
fig.tight_layout()
fig.savefig(a.out, dpi=120)
print("wrote", a.out)
