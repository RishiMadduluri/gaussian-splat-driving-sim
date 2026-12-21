#!/usr/bin/env python3
"""Pretend a GT scene was captured and reconstructed: write its splat and its capture poses in a
random, unknown similarity frame (as COLMAP would), so align_scene.py can be tested end to end.

  python scripts/make_fake_capture.py --scene scenes/synth_loop --out /tmp/fake_capture
"""
import argparse
import json
import os

import _common  # noqa: F401
import numpy as np

from splatdrive import Scene, save_ply
from splatdrive.gaussians import rotmat_to_quat

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--side-passes", type=float, default=0.0,
                help="also add left/right passes at this fraction of the LOCAL half-width (tests --width-from-passes)")
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
sc = Scene.load(a.scene)
q = rng.normal(size=4)
q /= np.linalg.norm(q)
w, x, y, z = q
R = np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
              [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
              [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])
s = float(rng.uniform(0.2, 3.0))
T = np.eye(4)
T[:3, :3] = s * R
T[:3, 3] = rng.normal(size=3) * 5
os.makedirs(os.path.join(a.out, "sparse/0"), exist_ok=True)
save_ply(sc.g.transformed(T), os.path.join(a.out, "recon.ply"))
cams = sc.capture_cams.copy()
names = [f"center_{i:05d}.jpg" for i in range(len(cams))]
if a.side_passes:
    from splatdrive import Rig
    rig = Rig.preset("front", scale=float(sc.meta.get("scale", 1.0)))
    tr = sc.track
    ss = np.arange(0, tr.length, 0.10)
    xy, hd = tr.point_at(ss)
    hw = tr.half_width_at(ss)
    for tag, sgn in (("left", 1), ("right", -1)):
        for i, ((x, y), h, w) in enumerate(zip(xy, hd, hw)):
            p = np.array([x, y]) + sgn * a.side_passes * w * np.array([-np.sin(h), np.cos(h)])
            cams = np.concatenate([cams, rig.world_from_cams(p[0], p[1], h)])
            names.append(f"{tag}_{i:05d}.jpg")
c2w = np.einsum("ij,njk->nik", T, cams)
c2w[:, :3, :3] /= s
with open(os.path.join(a.out, "sparse/0/images.txt"), "w") as f:
    f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
    for i, M in enumerate(c2w):
        Rw2c = M[:3, :3].T
        t = -Rw2c @ M[:3, 3]
        qq = rotmat_to_quat(Rw2c)
        f.write(f"{i+1} {' '.join(f'{v:.9f}' for v in qq)} {' '.join(f'{v:.9f}' for v in t)} 1 {names[i]}\n\n")
json.dump({"T_recon_from_world": T.tolist(), "scale": s}, open(os.path.join(a.out, "truth.json"), "w"), indent=1)
print(f"fake capture in {a.out}: scale {s:.3f}, {len(c2w)} cameras")
