#!/usr/bin/env python3
"""Render the rig's cameras along the route at several lateral offsets (novel driving viewpoints).

  python scripts/render_views.py --scene scenes/synth_loop --offsets -0.3 0 0.3 --out out/views
Writes one MP4 per offset (cameras side by side), a contact sheet PNG and a CSV of
per-frame novelty and splat coverage (low coverage = holes = off the captured region).
"""
import argparse
import csv
import os
import time

import _common
import numpy as np
import torch

from splatdrive import Rig, Scene, render

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--rig", default="3cam", help="preset name (front|3cam|4cam) or a rig .json")
ap.add_argument("--res", default="320x240")
ap.add_argument("--offsets", type=float, nargs="+", default=[0.0], help="lateral offsets in metres (left +)")
ap.add_argument("--yaw-offset-deg", type=float, default=0.0)
ap.add_argument("--step", type=float, default=0.05, help="metres between frames")
ap.add_argument("--max-frames", type=int, default=0)
ap.add_argument("--backend", default="auto")
ap.add_argument("--device", default="auto")
ap.add_argument("--out", default="out/views")
a = ap.parse_args()

dev = _common.pick_device(a.device)
W, H = map(int, a.res.split("x"))
sc = Scene.load(a.scene, dev)
scale = float(sc.meta.get("scale", 1.0))
rig = Rig.load(a.rig) if a.rig.endswith(".json") else Rig.preset(a.rig, W, H, scale)
tr = sc.track
ss = np.arange(0, tr.length, a.step * scale)
if a.max_frames:
    ss = ss[: a.max_frames]
os.makedirs(a.out, exist_ok=True)
sheet_rows, log = [], []
t0 = time.time()
n = 0
for off in a.offsets:
    frames = []
    for k, s in enumerate(ss):
        (xy,), (h,) = tr.point_at([s])
        p = xy + off * np.array([-np.sin(h), np.cos(h)])
        yaw = h + np.deg2rad(a.yaw_offset_deg)
        V, K = rig.viewmats_Ks(p[0], p[1], yaw, sc.ground_z, dev)
        rgb, depth, alpha = render(sc.g, V, K, rig.W, rig.H, bg=sc.bg, backend=a.backend)
        n += 1
        img = (torch.cat(list(rgb), 1) * 255).byte().cpu().numpy()
        frames.append(img)
        nov = sc.novelty(np.linalg.inv(V.cpu().numpy()))
        cov = alpha[:, H // 2:].mean(dim=(1, 2)).cpu().numpy()
        log.append([off, round(float(s), 3)] + [round(float(x), 3) for x in nov] + [round(float(x), 4) for x in cov])
        if k == len(ss) // 3:
            sheet_rows.append(img)
    _common.write_video(frames, os.path.join(a.out, f"offset_{off:+.2f}m.mp4"))
dt = time.time() - t0
import imageio
imageio.imwrite(os.path.join(a.out, "contact_sheet.png"), np.concatenate(sheet_rows, 0))
with open(os.path.join(a.out, "frames.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lateral_offset_m", "s_m"] + [f"novelty_{c.name}" for c in rig.cams] + [f"coverage_{c.name}" for c in rig.cams])
    w.writerows(log)
print(f"rendered {n} rig frames ({len(rig.cams)} cams @ {W}x{H}) in {dt:.1f}s = {n/dt:.1f} rig-frames/s on {dev} -> {a.out}")
for off in a.offsets:
    rows = np.array([r for r in log if r[0] == off])
    C = len(rig.cams)
    nov = " ".join(f"{c.name}={rows[:, 2 + i].mean():.2f}" for i, c in enumerate(rig.cams))
    cov = " ".join(f"{c.name}={rows[:, 2 + C + i].mean():.3f}" for i, c in enumerate(rig.cams))
    print(f"  offset {off:+.2f} m | novelty (0 = seen in capture, >1 = expect artifacts): {nov} | coverage: {cov}")
