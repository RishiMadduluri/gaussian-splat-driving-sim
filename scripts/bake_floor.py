#!/usr/bin/env python3
"""Rebuild a scene's floor from the photos: sharp, flat, and free of haze for cameras near the ground.

  python scripts/bake_floor.py --scene scenes/alameda --colmap data/alameda/sparse/0 --images data/alameda/images_2 --out scene_floor.ply

House photos are taken at head height, so the floor's splats are thick blobs that look like fog from a small
car. But the floor is a known plane and many photos show it. For every small patch of it:
  1. keep the photos that really see that patch (the splat's own depth says nothing stands in between; splats
     lower than 12 cm are left out of that test, because floor haze would block everything);
  2. blend them in two bands: broad averages for tone (no seams), the closest and steepest photos for detail;
  3. where enough photos see the patch and COLMAP has no 3D points 4-50 cm above it (toys, shoes, legs), drop the splats within 25 cm above it and everything
     below, and lay down one flat splat per patch.
Patches under furniture that no photo sees keep their old splats. The new floor has no view-dependent shine.
"""
import argparse, json, os
from concurrent.futures import ThreadPoolExecutor

import _common
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from splatdrive import Scene, render
from splatdrive.colmap_io import read_model
from splatdrive.gaussians import SH_C0, Gaussians, load_ply, save_ply


def blur(img, k):
    """Cheap wide blur of (3,h,w): shrink, then grow back."""
    h, w = img.shape[1:]; s = F.interpolate(img[None], size=(max(2, h // k), max(2, w // k)), mode="area")
    return F.interpolate(s, size=(h, w), mode="bicubic", align_corners=False)[0]


class FloorBaker:
    """Accumulates photo colour for points X (N,3) on the floor, in metres."""

    def __init__(self, X, max_dist=4.0, sharp=5.0):
        self.X, self.md, self.sharp = X, max_dist, sharp; z = lambda *s: torch.zeros(len(X), *s, device=X.device)
        self.lo, self.wl, self.hi, self.wh, self.seen, self.ok = z(3), z(), z(3), z(), z(), z()

    def add(self, img, K, V, depth=None):
        """img (3,h,w) in [0,1]; K 3x3 for that size; V world->camera; depth (h',w') metres of the current splat."""
        h, w = img.shape[1:]; C = -V[:3, :3].T @ V[:3, 3]; d = (self.X - C).norm(dim=1); near = torch.nonzero(d < self.md).flatten()
        q = self.X[near] @ V[:3, :3].T + V[:3, 3]; f = q[:, 2] > 0.15; near, q = near[f], q[f]
        uv = torch.stack([q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2], q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]], 1); g = uv / uv.new_tensor([w, h]) * 2 - 1
        f = (g.abs() < 0.97).all(1); near, q, g = near[f], q[f], g[f]
        if not len(near): return
        G = g[None, None]; samp = lambda im, mode="bilinear": F.grid_sample(im[None], G, mode=mode, align_corners=False)[0, :, 0].T
        ok = torch.ones(len(near), dtype=torch.bool, device=near.device)
        if depth is not None: ok = samp(depth[None], "nearest")[:, 0] > q[:, 2] * 0.95 - 0.04
        self.seen[near] += 1; self.ok[near[ok]] += 1; near, d = near[ok], d[near[ok]]
        cos = C[2] / d; edge = (1 - g[ok].abs().max(1).values.clamp(0, 1)).clamp(0, 0.3) / 0.3; w0 = edge * cos / d
        low = blur(img, 24); s = lambda im: samp(im)[ok]
        self.lo[near] += w0[:, None] * s(low); self.wl[near] += w0
        wh = edge * (cos / d) ** self.sharp; self.hi[near] += wh[:, None] * s(img - low); self.wh[near] += wh

    def result(self, min_views=4, agree=0.2):
        c = self.lo / self.wl.clamp_min(1e-9)[:, None] + self.hi / self.wh.clamp_min(1e-12)[:, None]
        return c.clamp(0, 1), (self.ok >= min_views) & (self.ok > agree * self.seen)


def grid_erode(m, k):
    return -F.max_pool2d(-m[None, None].float(), 2 * k + 1, 1, k)[0, 0] > 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True); ap.add_argument("--colmap", required=True); ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--views", help="text file of photo names to use"); ap.add_argument("--cell", type=float, default=0.005); ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--every", type=int, default=1); ap.add_argument("--clear", type=float, default=0.25, help="metres above bare floor to empty"); ap.add_argument("--device", default="auto")
    a = ap.parse_args(); dev = _common.pick_device(a.device); sc = Scene.load(a.scene, dev); T = np.array(sc.meta["T_world_from_ply"]); m = np.cbrt(np.linalg.det(T[:3, :3]))
    M = read_model(a.colmap); keep = set(open(a.views).read().split()) if a.views else None
    lo, hi = sc.track.xy.min(0) - a.margin, sc.track.xy.max(0) + a.margin; nx, ny = np.ceil((hi - lo) / a.cell).astype(int)
    gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + .5) * a.cell, lo[1] + (np.arange(ny) + .5) * a.cell)
    t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=dev); X = t(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, sc.ground_z)]); B = FloorBaker(X)
    zw = sc.g.means[:, 2] - sc.ground_z; tall = sc.g.subset((zw > 0.12) & (sc.g.opacities() > 0.3))
    Q = M["xyz"][M["track_len"] >= 3] @ T[:3, :3].T + T[:3, 3]; Q = Q[(Q[:, 2] > sc.ground_z + 0.04) & (Q[:, 2] < sc.ground_z + 0.5) & (Q[:, :2] > lo).all(1) & (Q[:, :2] < hi).all(1)]
    kx = int(round(0.05 / a.cell)); cnt = torch.zeros(ny, nx, device=dev); I = ((Q[:, :2] - lo) / a.cell).astype(int)
    cnt.index_put_((torch.tensor(I[:, 1], device=dev), torch.tensor(I[:, 0], device=dev)), torch.ones(len(I), device=dev), accumulate=True)
    things = F.avg_pool2d(cnt[None, None], 2 * kx + 1, 1, kx, divisor_override=1)[0, 0] >= 3        # 3+ points within about 5 cm
    from scipy import ndimage as nd
    lab, n = nd.label(things.cpu().numpy()); big = np.bincount(lab.ravel()) * a.cell ** 2 > 0.025; big[0] = False       # a speck is noise, not a toy
    from scipy.spatial import cKDTree
    q = np.arange(0, sc.track.length, 0.01); dist, j = cKDTree(sc.track.point_at(q)[0]).query(X[:, :2].cpu().numpy(), workers=-1)
    lane = (dist < np.array([float(sc.track.half_width_at(v)) for v in q])[j] + 0.06).reshape(ny, nx)      # the route is known to be empty
    things = torch.tensor(big[lab] & ~lane, device=dev); lane = torch.tensor(lane, device=dev)
    ids = [i for i, n in enumerate(M["names"]) if keep is None or n in keep][:: a.every]

    def load(i):
        p = os.path.join(a.images, M["names"][i]); return i, np.asarray(Image.open(p).convert("RGB")) if os.path.exists(p) else None
    used = 0
    with ThreadPoolExecutor(6) as ex:
        for k in range(0, len(ids), 24):                       # small groups, so photos do not pile up in memory
            for i, im in ex.map(load, ids[k:k + 24]):
                if im is None: continue
                _, w0, h0, q = M["cameras"][int(M["cam_id"][i])]; h, w = im.shape[:2]
                K = np.array([[q[0] * w / w0, 0, q[2] * w / w0], [0, q[1] * h / h0, q[3] * h / h0], [0, 0, 1]])
                Rw = M["R"][i] @ T[:3, :3].T / m; V = np.eye(4); V[:3, :3] = Rw; C = T[:3, :3] @ (-M["R"][i].T @ M["t"][i]) + T[:3, 3]; V[:3, 3] = -Rw @ C
                Kd = K.copy(); Kd[:2] /= 4; _, dep, al = render(tall, t(V), t(Kd), w // 4, h // 4, bg=(0, 0, 0), near=0.2)
                B.add(t(im).permute(2, 0, 1) / 255, t(K), t(V), torch.where(al[0] > .5, dep[0], torch.full_like(dep[0], 99.))); used += 1
    rgb, bare = B.result(); bare = bare.view(ny, nx) & ~things; bare = grid_erode(~grid_erode(~bare, 4), 4) & ~things; bare = (bare | lane) & (B.ok.view(ny, nx) > 0); solid = grid_erode(bare, 2)       # stay 1 cm away from furniture feet
    g = load_ply(sc.meta.get("source_ply", os.path.join(a.scene, "scene.ply"))); W = g.means.double().numpy() @ T[:3, :3].T + T[:3, 3]
    ix, iy = ((W[:, 0] - lo[0]) / a.cell).astype(int), ((W[:, 1] - lo[1]) / a.cell).astype(int); in_ = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
    s = solid.cpu().numpy(); z = W[:, 2] - sc.ground_z; gone = np.zeros(len(W), bool); gone[in_] = s[iy[in_], ix[in_]] & (z[in_] < a.clear)
    sel = torch.nonzero(bare.flatten()).flatten().cpu(); P = X.cpu().numpy()[sel].astype(np.float64); n = len(P)
    Ti = np.linalg.inv(T); Rq = Ti[:3, :3] * m; from splatdrive.gaussians import rotmat_to_quat
    ls = np.log(np.array([a.cell * .7, a.cell * .7, 5e-4]) / m); K1 = g.sh_rest.shape[1] if g.sh_rest is not None else 0; ft = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    new = Gaussians(ft(P @ Ti[:3, :3].T + Ti[:3, 3]), ft(np.tile(rotmat_to_quat(Rq), (n, 1))), ft(np.tile(ls, (n, 1))), torch.full((n,), 5.0), (rgb.cpu()[sel] - .5) / SH_C0, torch.zeros(n, K1, 3) if K1 else None)
    save_ply(Gaussians.concat([g.subset(torch.tensor(~gone)), new]), a.out)
    tex = (rgb.view(ny, nx, 3) * bare[..., None]).cpu().numpy(); Image.fromarray((tex[::-1] * 255).astype(np.uint8)).save(os.path.splitext(a.out)[0] + "_floor.jpg", quality=90)
    print(json.dumps(dict(photos=used, floor_m2=round(float(bare.sum()) * a.cell ** 2, 2), new_splats=n, removed=int(gone.sum()), kept=int((~gone).sum()), out=a.out)))


if __name__ == "__main__":
    main()
