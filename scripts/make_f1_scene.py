#!/usr/bin/env python3
"""Build a miniature circuit scene from a real circuit's centreline, sized for the RC car.

  python scripts/make_f1_scene.py --circuit Austin --out scenes/f1_austin --preview out/austin.jpg
  python scripts/make_f1_scene.py --circuit Spa --check          # geometry only, nothing is written

Real: the layout (TUM racetrack-database, LGPL-3.0, traced from OpenStreetMap, ODbL; downloaded, not stored here).
Not real: all scenery and colours, the road width, and bends tighter than the car can steer, which are opened up.
"""
import argparse
import io
import json
import urllib.request

import _common  # noqa: F401
import numpy as np

from splatdrive.scene import Scene
from splatdrive.scene_f1 import KERBS, fit_circuit, make_circuit

URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{}.csv"


def preview(sc, path, device):
    """Four chase views and one from above, as a contact sheet."""
    import cv2
    import torch
    from splatdrive.render import render
    W, H, ims = 960, 540, []; g = sc.g.to(device)

    def shot(p, t, fov, up=(0, 0, 1)):
        p, t = np.asarray(p, float), np.asarray(t, float); z = (t - p) / np.linalg.norm(t - p); x = np.cross(z, up); x /= np.linalg.norm(x); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, p
        f = H / 2 / np.tan(np.radians(fov) / 2); K = torch.tensor([[[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]], dtype=torch.float32, device=device); V = torch.tensor(np.linalg.inv(M)[None], dtype=torch.float32, device=device)
        ims.append((render(g, V, K, W, H, bg=sc.bg, backend="auto")[0][0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8))
    for s in np.r_[-2.2, np.linspace(.12, .85, 4) * sc.track.length]:
        (a, b), _ = sc.track.point_at([s % sc.track.length, (s + 1.9) % sc.track.length]); shot([*a, .85], [*b, .06], 58)
    e = np.ptp(sc.track.xy, axis=0).max(); shot([0, -.45 * e, 1.0 * e], [0, 0, 0], 60); cv2.imwrite(path, np.vstack([np.hstack(ims[i:i + 2]) for i in (0, 2, 4)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--circuit", required=True, help="file name in the database, e.g. Spa, Monza, Austin"); ap.add_argument("--csv", help="use this file instead of downloading")
    ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--kerb", default="red", choices=sorted(KERBS)); ap.add_argument("--density", type=float, default=1.0)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--preview"); a = ap.parse_args()
    raw = open(a.csv).read() if a.csv else urllib.request.urlopen(URL.format(a.circuit), timeout=30).read().decode()
    xy, info = fit_circuit(np.loadtxt(io.StringIO(raw), delimiter=",")[:, :2]); print(a.circuit, json.dumps(info), flush=True)
    if a.check: return
    g, tr = make_circuit(xy, seed=a.seed, kerb=a.kerb, density=a.density)
    meta = dict(name=f"f1_{a.circuit.lower()}", scale_preset="rc", scale=1.0, ground_z=0.0, bg=[.62, .76, .92], hf_max_height=0.3, layout_source="TUMFTM/racetrack-database (LGPL-3.0), from OpenStreetMap (ODbL)",
                note="real layout, invented scenery; width and tightest bends changed for the car", num_gaussians=len(g), circuit=a.circuit, **info)
    sc = Scene(g, tr, meta); sc.save(a.out); print(f"wrote {a.out}: {len(g):,} Gaussians", flush=True)
    if a.preview:
        import torch
        preview(sc, a.preview, "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
