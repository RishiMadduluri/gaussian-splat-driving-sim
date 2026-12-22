#!/usr/bin/env python3
"""Turn a walked-through house (COLMAP model + splat) into a drivable scene with a closed route.

  python scripts/build_house_scene.py --config scenes/alameda/build.json --colmap data/alameda/sparse/0 --out scenes/alameda

align_scene.py takes the route from the camera path, which works when you film while walking the
route. House captures wander everywhere, so here the route comes from the floor plan instead:
  1. fit the floor plane to points below the cameras, turn walls parallel to x/y, apply the scale;
  2. mark cells with points between 5 cm and 50 cm above the floor as obstacles;
  3. join the config's rough waypoints with the cheapest path that stays clear of obstacles;
  4. relax it like an elastic band: smooth, but pushed away from anything closer than `clear_m`.
Writes scene.json, track.json (width varies with the free space), capture_cams.npy, plan.png and
views.txt (photos within view_radius_m of the route, for train_splat.py --views).

build.json: {"metres_per_unit", "scale_source", "waypoints": [[x,y],...] in metres in the output frame,
"car_half_width", "max_half_width", "clear_m", "stiffness"}
"""
import argparse, heapq, json, os

import _common  # noqa: F401  (path setup)
import numpy as np
from scipy import ndimage as nd

from splatdrive.colmap_io import read_model
from splatdrive.track import Track


def fit_floor(P, C, R, seed=0):
    """Rotation and origin that put the floor at z=0 and walls along the axes."""
    rng = np.random.default_rng(seed)
    up = -R[:, 1].mean(0); up /= np.linalg.norm(up)
    h = P @ up; low = P[h < np.median(C @ up) - 0.2]
    best, n, p0 = 0, None, None
    for _ in range(3000):
        q = low[rng.choice(len(low), 3, replace=False)]; m = np.cross(q[1] - q[0], q[2] - q[0]); L = np.linalg.norm(m)
        if L < 1e-6: continue
        m = m / L * np.sign(m @ up)
        if m @ up < np.cos(np.radians(25)): continue
        k = (np.abs((low - q[0]) @ m) < 0.015).sum()
        if k > best: best, n, p0 = k, m, q[0]
    for _ in range(5):
        I = low[np.abs((low - p0) @ n) < 0.015]; p0 = I.mean(0)
        n = np.linalg.eigh(np.cov((I - p0).T))[1][:, 0]; n *= np.sign(n @ up)
    z = np.array([0, 0, 1.0]); v = np.cross(n, z); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Rw = np.eye(3) + K + K @ K / (1 + n @ z)
    Q = (P - p0) @ Rw.T; Q = Q[(Q[:, 2] > .3) & (Q[:, 2] < 1.2)]

    def entropy(a):
        c, s = np.cos(a), np.sin(a); H = 0
        for q in (Q[:, 0] * c - Q[:, 1] * s, Q[:, 0] * s + Q[:, 1] * c):
            p = np.histogram(q, bins=400, range=(-12, 12))[0] / len(Q); H -= (p[p > 0] * np.log(p[p > 0])).sum()
        return H
    A = np.radians(np.arange(0, 90, .5)); a = A[np.argmin([entropy(x) for x in A])]
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ Rw, p0, len(I)


def shortest(cost, a, b):
    dist, prev, heap = {a: 0.0}, {}, [(0.0, a)]
    while heap:
        c, u = heapq.heappop(heap)
        if u == b: break
        if c > dist[u]: continue
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                v = (u[0] + dy, u[1] + dx)
                if v == u or not (0 <= v[0] < cost.shape[0] and 0 <= v[1] < cost.shape[1]): continue
                w = c + np.hypot(dx, dy) * cost[v]
                if w < dist.get(v, 1e18): dist[v] = w; prev[v] = u; heapq.heappush(heap, (w, v))
    p = [b]
    while p[-1] != a: p.append(prev[p[-1]])
    return p[::-1]


def even(p, n):
    c = np.vstack([p, p[:1]]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0, L[-1], n, endpoint=False)
    return np.c_[np.interp(t, L, c[:, 0]), np.interp(t, L, c[:, 1])], L[-1]


def plan_route(occ, lo, s, way, clear, stiff=4, n=500, iters=800):
    """Closed route through the waypoints that keeps `clear` metres from occupied cells."""
    D = nd.distance_transform_edt(~occ) * s
    cost = 1 + 30 * np.exp(-D / 0.08); cost[D < 0.12] = 1e4
    cell = lambda p: (int((p[1] - lo[1]) / s), int((p[0] - lo[0]) / s))
    pts = [c for i in range(len(way)) for c in shortest(cost, cell(way[i]), cell(way[(i + 1) % len(way)]))[:-1]]
    p, _ = even(np.array([(lo[0] + (x + .5) * s, lo[1] + (y + .5) * s) for y, x in pts]), n)
    Ds = nd.gaussian_filter(D, 1.5); gy, gx = np.gradient(Ds, s)
    at = lambda A, q: nd.map_coordinates(A, [(q[:, 1] - lo[1]) / s - .5, (q[:, 0] - lo[0]) / s - .5], order=1, mode="nearest")
    for _ in range(iters):
        p = nd.gaussian_filter1d(p, stiff, axis=0, mode="wrap")
        push = np.clip(clear - at(D, p), 0, None)[:, None] * np.c_[at(gx, p), at(gy, p)]
        p = p + 0.35 * nd.gaussian_filter1d(push, 6 + stiff, axis=0, mode="wrap")
        p, L = even(p, n)
    return p, at(D, p), L


def min_radius(p, L):
    t = np.roll(p, -4, 0) - np.roll(p, 4, 0); a = np.arctan2(t[:, 1], t[:, 0])
    d = (np.roll(a, -4) - np.roll(a, 4) + np.pi) % (2 * np.pi) - np.pi
    return 1 / (np.abs(d) / (8 * L / len(p))).max()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True); ap.add_argument("--colmap", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cell", type=float, default=0.025)
    a = ap.parse_args()
    cfg = json.load(open(a.config)); sfm = read_model(a.colmap); m = cfg["metres_per_unit"]
    R, C = sfm["R"], -np.einsum("nji,nj->ni", sfm["R"], sfm["t"])
    P, tl, col = sfm["xyz"], sfm["track_len"], sfm["rgb"]
    Rw, p0, k = fit_floor(P[tl >= 4], C, R)
    T = np.eye(4); T[:3, :3] = m * Rw; T[:3, 3] = -m * Rw @ p0
    W, Cw = (P - p0) @ Rw.T * m, (C - p0) @ Rw.T * m
    way = np.array(cfg["waypoints"]); lo, hi = way.min(0) - 1.5, way.max(0) + 1.5; s = a.cell
    n = np.ceil((hi - lo) / s).astype(int); H = np.zeros(n[::-1])
    q = ((W[:, :2] - lo) / s).astype(int); ok = ((W[:, :2] > lo) & (q < n)).all(1) & (tl >= 3) & (W[:, 2] > .05) & (W[:, 2] < .5)
    np.add.at(H, (q[ok, 1], q[ok, 0]), 1); occ = nd.uniform_filter(H, 3) * 9 >= 2
    p, D, L = plan_route(occ, lo, s, way, cfg["clear_m"], cfg.get("stiffness", 4))
    hw = np.clip(nd.gaussian_filter1d(nd.minimum_filter1d(D, 15, mode="wrap"), 5, mode="wrap") - cfg["car_half_width"], 0.05, cfg["max_half_width"])
    tr = Track(p, hw, True)
    os.makedirs(a.out, exist_ok=True); tr.save(os.path.join(a.out, "track.json"))
    cams = np.tile(np.eye(4), (len(C), 1, 1)); cams[:, :3, :3] = Rw @ R.transpose(0, 2, 1); cams[:, :3, 3] = Cw
    np.save(os.path.join(a.out, "capture_cams.npy"), cams)
    near = np.sqrt(((Cw[:, None, :2] - tr.xy[None, ::10]) ** 2).sum(-1)).min(1) < cfg.get("view_radius_m", 3.0)
    open(os.path.join(a.out, "views.txt"), "w").write("\n".join(n for n, k_ in zip(sfm["names"], near) if k_) + "\n")
    stats = dict(route_m=round(L, 2), min_clearance_m=round(float(D.min()), 3), median_clearance_m=round(float(np.median(D)), 3),
                 min_turn_radius_m=round(float(min_radius(p, L)), 3), half_width_m=[round(float(x), 3) for x in (hw.min(), np.median(hw), hw.max())],
                 floor_inliers=int(k), median_camera_height_m=round(float(np.median(Cw[:, 2])), 2))
    json.dump(dict(name=os.path.basename(a.out.rstrip("/")), scale_preset="rc", scale=1.0, ground_z=0.0, bg=[0, 0, 0], ply="scene.ply",
                   T_world_from_ply=T.tolist(), scale_source=cfg["scale_source"], **{k: cfg[k] for k in ("vehicle", "expert") if k in cfg}, hf_max_height=0.3, hf_min_splats=3, lane_margin_m=round(cfg["car_half_width"] - 0.04, 3), source=cfg.get("source"), route=stats),
              open(os.path.join(a.out, "scene.json"), "w"), indent=1)
    print(json.dumps(stats))
    from PIL import Image, ImageDraw
    img = np.full((*H.shape, 3), 16, np.uint8); o = np.argsort(W[:, 2]); o = o[ok[o] | (np.abs(W[o, 2]) < .05)]
    o = o[((W[o, :2] > lo) & (q[o] < n)).all(1)]; img[q[o, 1], q[o, 0]] = np.minimum(255, col[o] * 1.2); img[occ] = (img[occ] // 2 + 110)
    z = 4; im = Image.fromarray(img[::-1]).resize((n[0] * z, n[1] * z), 0); dr = ImageDraw.Draw(im)
    px = lambda e: [((x - lo[0]) / s * z, (hi[1] - y) / s * z) for x, y in np.vstack([e, e[:1]])]
    for e in tr.edges(): dr.line(px(e), fill=(0, 200, 255), width=2)
    dr.line(px(tr.xy), fill=(255, 210, 0), width=4); im.save(os.path.join(a.out, "plan.png"))


if __name__ == "__main__":
    main()
