#!/usr/bin/env python3
"""Plan the demo's camera work from recorded laps. Writes one shots.json for the splat and car renderers.

  python demo/make_shots.py --scene scenes/alameda --rec rec/nominal.npz --out demo_out/shots.json

The chase and tracking cameras sit on the path the car really drove (behind or ahead of it), so they stay in
free space and never pass through walls. Every frame carries its shot name and lap time for demo/compose.py.
"""
import argparse, json, os, sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from splatdrive.track import Track  # noqa: E402

FPS = 30


def look(p, t, up=(0, 0, 1)):
    p, t = np.asarray(p, float), np.asarray(t, float); z = (t - p) / np.linalg.norm(t - p); x = np.cross(z, up); x /= np.linalg.norm(x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, p; return M


class Lap:
    def __init__(self, path, wheel_r=0.0361):
        r = np.load(path); self.r = r; t = np.arange(len(r["x"])) * float(r["dt"]); self.T = t[-1]
        self.c = {k: CubicSpline(t, np.unwrap(r[k]) if k == "yaw" else r[k]) for k in ("x", "y", "yaw", "steer", "v")}
        d = np.r_[0, np.cumsum(np.hypot(np.diff(r["x"]), np.diff(r["y"])))]; self.d = CubicSpline(t, d); self.wheel_r = wheel_r
        self.t_of_d = lambda q: np.interp(q, d, t)

    def car(self, t):
        t = np.clip(t, 0, self.T); return [float(self.c[k](t)) for k in ("x", "y", "yaw")], float(self.c["steer"](t)), float(self.d(t) / self.wheel_r)

    def along(self, t, dist):
        """Point on the driven line `dist` metres ahead (+) or behind (-) of the car; straight ahead of the ends."""
        q = float(self.d(np.clip(t, 0, self.T))) + dist; e = np.clip(q, 0, float(self.d(self.T))); u = self.t_of_d(e)
        (x, y, h), _, _ = self.car(u); return np.array([x + (q - e) * np.cos(h), y + (q - e) * np.sin(h)])


def smooth_cams(pos, tgt, sig):
    f = lambda a: gaussian_filter1d(np.array(a), sig, axis=0, mode="nearest"); return [look(p, t) for p, t in zip(f(pos), f(tgt))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True); ap.add_argument("--rec", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rig"); ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080]); ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--chase", type=float, nargs=3, default=[0.80, 0.47, 0.62], help="chase camera: metres behind, metres up, metres ahead it looks")
    ap.add_argument("--hero", type=float, nargs=3, default=[11.0, 12.35, 12.0], help="lap time the hero shot starts, ends, and where its camera waits")
    a = ap.parse_args(); W, H = a.size; lap = Lap(a.rec); tr = Track.load(os.path.join(a.scene, "track.json")); F = []
    foc = lambda deg: H / 2 / np.tan(np.radians(deg) / 2)

    def add(shot, cams, times=None, fov=55, **extra):
        for i, M in enumerate(cams):
            f = dict(shot=shot, i=i, n=len(cams), c2w=np.asarray(M).tolist(), fy=foc(fov[i] if np.ndim(fov) else fov), **{k: (v[i] if np.ndim(v) else v) for k, v in extra.items()})
            if times is not None: c, st, ro = lap.car(times[i]); f.update(car=c, steer=st, roll=ro, t=float(times[i]))
            F.append(f)

    ease = lambda u: u * u * (3 - 2 * u)
    # 1 reveal: glide through the house at head height while points grow into the photoreal scene
    n = int(5.0 * FPS); u = np.linspace(0, 1, n); s = tr.length * (0.02 + 0.30 * u)
    P = np.c_[tr.point_at(s)[0], 1.15 - 0.45 * ease(u)]; Q = np.c_[tr.point_at(s + 1.6)[0], 0.75 - 0.35 * ease(u)]
    add("reveal", smooth_cams(P, Q, 14), fov=68, grow=np.round(ease(np.clip((u - 0.12) / 0.6, 0, 1)), 4).tolist())
    # 2 hero: a low camera on the floor near the lane; the car drives up to it in slow motion
    n = int(4.5 * FPS); t0, t1, tc = a.hero; t = np.linspace(t0, t1, n); (x, y, h), _, _ = lap.car(tc); pos, tgt = [], []
    for k, q in enumerate(t):
        w = ease(k / n); b = h + np.radians(25 + 6 * w); (cx, cy, ch), _, _ = lap.car(q); r = 1.12 - 0.10 * w
        pos.append([x + r * np.cos(b), y + r * np.sin(b), 0.20 + 0.10 * w]); tgt.append([cx + .12 * np.cos(ch), cy + .12 * np.sin(ch), 0.11])
    add("hero", smooth_cams(pos, tgt, 9), t, fov=46)
    # 3 full lap, chase view, real time
    t = np.arange(0, lap.T, 1 / FPS); back, up, ahead = a.chase; pos = [[*lap.along(q, -back), up] for q in t]; tgt = [[*lap.along(q, ahead), 0.06] for q in t]
    add("lap", smooth_cams(pos, tgt, 7), t, fov=58)
    # 4 dollhouse: from above, with the ceiling cut away by the near plane
    n = int(6 * FPS); u = np.linspace(0, 1, n); t = np.linspace(0, lap.T, n); c = (tr.xy.min(0) + tr.xy.max(0)) / 2; pos = []; cams = []
    for k in range(n):
        az = np.radians(-100 + 28 * ease(u[k])); p = np.array([c[0] + 3.4 * np.cos(az), c[1] + 3.4 * np.sin(az), 8.6]); cams.append(look(p, [*c, 0]))
    add("top", cams, t, fov=46, cut=1.55)
    rig = json.load(open(a.rig or os.path.join(a.scene, "rig.json")))["cameras"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(width=W, height=H, samples=a.samples, fps=FPS, rig=rig, frames=F), open(a.out, "w"))
    names = [f["shot"] for f in F]; print(len(F), "frames", {k: names.count(k) for k in dict.fromkeys(names)}, "lap", round(lap.T, 2), "s")


if __name__ == "__main__":
    main()
