#!/usr/bin/env python3
"""Export a perception dataset from a splat: multi-camera RGB + per-camera depth + a 2D LiDAR
scan + a top-down occupancy grid + privileged pose labels, along randomly perturbed drives.

  python scripts/export_dataset.py --scene scenes/synth_loop --frames 2000 --out data/synth_perception

Use it to train the "Tesla-style" pieces on a GPU: a BEV / occupancy network that lifts
the cameras' features into a top-down grid (supervised by splat depth, for free), a
camera-only lane/pose estimator, or a LiDAR baseline from the same world.
Shards: shard_XXXX.npz with images (N,C,H,W,3) uint8, depth (N,C,H,W) float16,
lidar (N,B) float16, bev (N,G,G) uint8 (1 = occupied above ground), state (N,6).
"""
import argparse
import json
import os

import _common
import numpy as np

from splatdrive import Rig, Scene, render
from splatdrive.sensors import lidar_2d


def bev_occupancy(scene, x, y, yaw, size_m, cells, z_lo, z_hi, min_opacity=0.3):
    """Ego-centred top-down grid: a cell is occupied if an opaque Gaussian sits in it between
    z_lo and z_hi (obstacles, walls, cones; not the road surface)."""
    g = scene.g
    P = g.means.cpu().numpy()
    op = g.opacities().cpu().numpy()
    m = (P[:, 2] > scene.ground_z + z_lo) & (P[:, 2] < scene.ground_z + z_hi) & (op > min_opacity)
    d = P[m, :2] - np.array([x, y])
    c, s = np.cos(-yaw), np.sin(-yaw)
    loc = d @ np.array([[c, -s], [s, c]]).T  # body frame: x forward, y left
    res = size_m / cells
    ix = np.floor(loc[:, 0] / res + cells / 2).astype(int)
    iy = np.floor(loc[:, 1] / res + cells / 2).astype(int)
    ok = (ix >= 0) & (ix < cells) & (iy >= 0) & (iy < cells)
    grid = np.zeros((cells, cells), np.uint8)
    grid[cells - 1 - ix[ok], cells - 1 - iy[ok]] = 1  # row 0 = far ahead, col 0 = far left
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--rig", default="3cam")
    ap.add_argument("--res", default="128x96")
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--shard", type=int, default=250)
    ap.add_argument("--max-lat-frac", type=float, default=0.9, help="sample lateral offsets up to this fraction of the half-width")
    ap.add_argument("--max-yaw-deg", type=float, default=25)
    ap.add_argument("--bev-size", type=float, default=4.0, help="metres (scaled by scene scale)")
    ap.add_argument("--bev-cells", type=int, default=64)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = _common.pick_device(a.device)
    rng = np.random.default_rng(a.seed)
    sc = Scene.load(a.scene, dev)
    scale = float(sc.meta.get("scale", 1.0))
    W, H = map(int, a.res.split("x"))
    rig = Rig.load(a.rig) if a.rig.endswith(".json") else Rig.preset(a.rig, W, H, scale)
    os.makedirs(a.out, exist_ok=True)
    rig.save(os.path.join(a.out, "rig.json"))
    tr, hw = sc.track, sc.track.half_width
    buf = {k: [] for k in ("images", "depth", "lidar", "bev", "state")}
    shard = 0
    for i in range(a.frames):
        s0 = rng.uniform(0, tr.length)
        (xy,), (h,) = tr.point_at([s0])
        lat = rng.uniform(-a.max_lat_frac, a.max_lat_frac) * hw
        dyaw = np.deg2rad(rng.uniform(-a.max_yaw_deg, a.max_yaw_deg))
        p = xy + lat * np.array([-np.sin(h), np.cos(h)])
        yaw = h + dyaw
        V, K = rig.viewmats_Ks(p[0], p[1], yaw, sc.ground_z, dev)
        rgb, depth, alpha = render(sc.g, V, K, rig.W, rig.H, bg=sc.bg, backend=a.backend)
        _, ranges = lidar_2d(sc, p[0], p[1], yaw, height=0.12 * scale, beams=360, max_range=12 * scale, backend=a.backend)
        buf["images"].append((rgb * 255).byte().cpu().numpy())
        buf["depth"].append(np.where(alpha.cpu().numpy() > 0.5, depth.cpu().numpy(), 0).astype(np.float16))
        buf["lidar"].append(np.nan_to_num(ranges, posinf=0).astype(np.float16))
        buf["bev"].append(bev_occupancy(sc, p[0], p[1], yaw, a.bev_size * scale, a.bev_cells, 0.03 * scale, 1.5 * scale))
        buf["state"].append([p[0], p[1], yaw, s0, lat, dyaw])
        if len(buf["state"]) == a.shard or i == a.frames - 1:
            np.savez_compressed(os.path.join(a.out, f"shard_{shard:04d}.npz"), **{k: np.stack(v) for k, v in buf.items()})
            print(f"shard {shard}: {len(buf['state'])} frames", flush=True)
            shard += 1
            buf = {k: [] for k in buf}
    json.dump({"scene": a.scene, "frames": a.frames, "res": [W, H], "cams": [c.name for c in rig.cams], "bev_size_m": a.bev_size * scale,
               "bev_cells": a.bev_cells, "state_cols": ["x", "y", "yaw", "s", "lateral", "heading_err"]},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
