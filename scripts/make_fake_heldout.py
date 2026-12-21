#!/usr/bin/env python3
"""Make fake "real" held-out phone frames from a ground-truth scene, in nerfstudio format, to check
real_frame_policy_test.py end to end (pose handling, the warp, the expert labels).

  python scripts/make_fake_heldout.py --scene scenes/synth_loop --out /tmp/heldout --offsets 0.25 -0.25

Frames are rendered at phone resolution and a phone-like FOV, with the phone tilted and rolled
a little (hand-held), at car-camera height, along passes offset from the route. Poses go into
transforms.json (OpenGL camera-to-world, as nerfstudio writes them) in the scene's world frame.
"""
import argparse
import json
import os

import _common
import numpy as np
from PIL import Image

from splatdrive import Rig, Scene, render
from splatdrive.rig import CameraSpec

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--offsets", type=float, nargs="+", default=[0.25, -0.25], help="fractions of the local half-width")
ap.add_argument("--step", type=float, default=0.5)
ap.add_argument("--res", default="480x360")
ap.add_argument("--hfov", type=float, default=115.0)
ap.add_argument("--tilt-deg", type=float, default=5.0)
ap.add_argument("--backend", default="auto")
a = ap.parse_args()
dev = _common.pick_device()
sc = Scene.load(a.scene, dev)
W, H = map(int, a.res.split("x"))
os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
rng = np.random.default_rng(0)
tr = sc.track
cam = CameraSpec("phone", 0.20, 0.0, 0.15, 0.0, 8.0, a.hfov, W, H)
K = cam.K()
frames = []
for o in a.offsets:
    tag = f"held{'L' if o > 0 else 'R'}{abs(o):.2f}".replace(".", "p")
    for i, s0 in enumerate(np.arange(0, tr.length, a.step)):
        (xy,), (h,) = tr.point_at([s0])
        p = xy + o * tr.half_width_at(s0) * np.array([-np.sin(h), np.cos(h)])
        cam.pitch_deg = 8.0 + rng.uniform(-a.tilt_deg, a.tilt_deg)
        cam.yaw_deg = rng.uniform(-a.tilt_deg, a.tilt_deg)
        rig = Rig([cam])
        V, Kt = rig.viewmats_Ks(p[0], p[1], h, sc.ground_z, dev)
        rgb = render(sc.g, V, Kt, W, H, bg=sc.bg, backend=a.backend)[0][0]
        name = f"{tag}_{i:04d}.jpg"
        Image.fromarray((rgb.cpu().numpy() * 255).astype(np.uint8)).save(os.path.join(a.out, "images", name), quality=92)
        c2w = np.linalg.inv(V[0].cpu().numpy())
        c2w[:3, 1:3] *= -1  # OpenCV -> OpenGL, as nerfstudio stores it
        frames.append({"file_path": f"images/{name}", "transform_matrix": c2w.tolist()})
json.dump({"fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": W, "h": H, "frames": frames},
          open(os.path.join(a.out, "transforms.json"), "w"), indent=1)
print(f"{len(frames)} fake held-out frames -> {a.out}")
