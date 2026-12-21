"""Extra sensors rendered from the same splat, so camera-only and LiDAR policies can be
compared in the *same* reconstructed world (the Tesla-vs-Waymo question, at desk scale).

lidar_2d(): a planar 360-degree LiDAR (RPLIDAR C1 / LD19 style) from splat depth.
  It renders 4 thin 90-degree cameras at the LiDAR height and converts per-pixel
  expected depth (along the optical axis) to range along each beam. Pixels whose
  accumulated opacity is below `min_alpha` return no hit (inf), like a dropout.
  Splats have no true surfaces, so treat this as a geometry proxy, not a LiDAR model
  (no beam divergence, no glass/black-material dropouts unless you add them).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .render import render
from .rig import R_BODY_FROM_CV, rot_z


def lidar_2d(scene, x: float, y: float, yaw: float, height: float = 0.12, beams: int = 360,
             max_range: float = 12.0, min_alpha: float = 0.5, noise_std: float = 0.0, rng=None, backend: str = "auto"):
    per = beams // 4
    W, H = per, 3
    f = 0.5 * W / math.tan(math.radians(45))
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float32, device=scene.g.device)
    Vs = []
    for k in range(4):
        Twc = np.eye(4)
        # camera k looks at yaw + 90k, and scans right-to-left after the flip below
        Twc[:3, :3] = rot_z(yaw + math.pi / 2 * k) @ R_BODY_FROM_CV
        Twc[:3, 3] = [x, y, scene.ground_z + height]
        Vs.append(np.linalg.inv(Twc))
    V = torch.tensor(np.stack(Vs), dtype=torch.float32, device=scene.g.device)
    _, depth, alpha = render(scene.g, V, K.expand(4, 3, 3), W, H, bg=scene.bg, backend=backend)
    d = depth[:, H // 2, :].flip(-1)          # image left = more CCW -> flip so angle increases CCW
    a = alpha[:, H // 2, :].flip(-1)
    px = torch.arange(W, device=d.device).float() + 0.5
    ang_in = torch.atan((W / 2 - px.flip(0)) / f)   # beam angle relative to the camera axis (CCW +)
    rng_ = d / torch.cos(ang_in)[None]
    rng_ = torch.where(a > min_alpha, rng_, torch.full_like(rng_, float("inf")))
    ranges = rng_.reshape(-1).cpu().numpy()
    angles = (np.concatenate([(np.pi / 2 * k) + ang_in.cpu().numpy() for k in range(4)]) + np.pi) % (2 * np.pi) - np.pi
    order = np.argsort(angles)
    ranges, angles = ranges[order], angles[order]
    ranges[ranges > max_range] = np.inf
    if noise_std:
        rng = rng or np.random.default_rng()
        fin = np.isfinite(ranges)
        ranges[fin] += rng.normal(0, noise_std, fin.sum())
    return angles, ranges
