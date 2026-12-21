#!/usr/bin/env python3
"""Build the procedural test scene (road loop + buildings + trees) as a splat on disk.

  python scripts/make_synthetic_scene.py --out scenes/synth_loop            # RC-car scale (1 m wide road)
  python scripts/make_synthetic_scene.py --out scenes/synth_loop_car --scale 4 --preset car
  python scripts/make_synthetic_scene.py --out scenes/synth_basement --varying-width     # corridor narrows/widens
  # memorisation test: SAME landmarks as scenes/synth_loop, DIFFERENT road shape
  python scripts/make_synthetic_scene.py --out scenes/synth_variant1 --road-variant 1 --base scenes/synth_loop
"""
import argparse

import _common  # noqa: F401
import numpy as np

from splatdrive.rig import Rig
from splatdrive.scene import Scene
from splatdrive.scene_synth import make_scene

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="scenes/synth_loop")
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--preset", default="rc", choices=["rc", "car"])
ap.add_argument("--density", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hq", action="store_true", help="same layout, better looks (shading, shadows, sky, crisp paint)")
ap.add_argument("--varying-width", action="store_true", help="corridor half-width varies 0.2-0.75 m along the loop")
ap.add_argument("--road-variant", type=int, default=0, help="1-3: new road shape (needs --base for the landmarks)")
ap.add_argument("--base", default=None, help="scene whose landmarks are kept for --road-variant")
a = ap.parse_args()

extra = {}
if a.road_variant:
    if not a.base:
        raise SystemExit("--road-variant needs --base <scene dir> (the scene the policy trained on)")
    from splatdrive.scene_synth import make_road_variant
    base = Scene.load(a.base)
    g, track, extra = make_road_variant(base.g, a.scale, a.road_variant, a.varying_width, a.density, a.seed)
    extra["base_scene"] = a.base
else:
    g, track = make_scene(a.scale, a.seed, a.density, a.varying_width, hq=a.hq)
# A pretend "recording": one centred pass with a forward phone at the car's camera height,
# one frame every 10 cm. Real scenes get this from COLMAP/nerfstudio via align_scene.py.
rig = Rig.preset("front", scale=a.scale)
ss = np.arange(0, track.length, 0.10 * a.scale)
xy, hd = track.point_at(ss)
cams = np.concatenate([rig.world_from_cams(x, y, h) for (x, y), h in zip(xy, hd)])
meta = {"name": a.out.rstrip("/").split("/")[-1], "scale_preset": a.preset, "scale": a.scale, "ground_z": 0.0,
        "bg": [0.55, 0.70, 0.90], "source": "synthetic", "num_gaussians": len(g), "road_variant": a.road_variant,
        "varying_width": a.varying_width, "hq": a.hq, **extra}
Scene(g, track, meta, cams).save(a.out)
print(f"wrote {a.out}: {len(g):,} Gaussians, route {track.length:.1f} m, half-width {track.hw_v.min():.2f}-{track.hw_v.max():.2f} m, {len(cams)} capture poses")
