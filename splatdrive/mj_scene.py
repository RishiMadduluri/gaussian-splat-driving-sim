"""Turn the splat into MuJoCo collision geometry: a 2.5D heightfield of everything that
sticks up from the ground (walls, cones, trees, boxes). The car's chassis hitting it is a
crash; its wheels can ride on low things (kerbs). Splats are not surfaces, so this is a
proxy built from opaque Gaussian centres + their size; check it with topdown.py."""
from __future__ import annotations

import numpy as np


def splat_heightfield(scene, cell: float | None = None, min_height: float | None = None, max_height: float | None = None,
                      min_opacity: float = 0.5, margin: float = 2.0, exclude_road: bool = True) -> dict:
    """Optional scene.json keys for splats of real places, which have overhangs and stray splats in mid-air:
    hf_max_height (m; higher things cannot touch the car, and a heightfield would extend them down to the floor),
    hf_min_splats (a cell is solid only with this many) and lane_margin_m (free space known to exist beside the
    lane, normally the car's half-width less one cell, because the lane marks where the car's centre may go)."""
    scale = float(scene.meta.get("scale", 1.0))
    need, side = int(scene.meta.get("hf_min_splats", 1)), float(scene.meta.get("lane_margin_m", 0.0))
    cell = cell or 0.04 * scale
    min_height = min_height if min_height is not None else 0.03 * scale
    max_height = max_height or float(scene.meta.get("hf_max_height", 1.0 * scale))
    g = scene.g
    P = g.means.cpu().numpy()
    op = g.opacities().cpu().numpy()
    rad = np.exp(g.log_scales.cpu().numpy()).max(1)
    z = P[:, 2] - scene.ground_z
    keep = (op > min_opacity) & (z > min_height) & (z < max_height) & (rad < 0.25 * scale)
    tr = scene.track
    lo = tr.xy.min(0) - margin * scale
    hi = tr.xy.max(0) + margin * scale
    keep &= np.all((P[:, :2] > lo) & (P[:, :2] < hi), axis=1)
    if exclude_road:  # anything inside the drivable corridor is treated as paint/noise, not an obstacle
        _, lat, j = tr.project(P[keep, :2])
        idx = np.flatnonzero(keep)
        keep[idx[np.abs(lat) < tr.hw_at(j) + side]] = False
    ncol = int(np.ceil((hi[0] - lo[0]) / cell))
    nrow = int(np.ceil((hi[1] - lo[1]) / cell))
    H = np.zeros((nrow, ncol), np.float32)
    ix = np.clip(((P[keep, 0] - lo[0]) / cell).astype(int), 0, ncol - 1)
    iy = np.clip(((P[keep, 1] - lo[1]) / cell).astype(int), 0, nrow - 1)
    np.maximum.at(H, (iy, ix), (z[keep] + rad[keep]).astype(np.float32))
    if need > 1:
        n = np.zeros((nrow, ncol), int); np.add.at(n, (iy, ix), 1); H[n < need] = 0
    top = float(max(H.max(), 1e-3))
    rx, ry = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
    return {"nrow": nrow, "ncol": ncol, "size": [rx, ry, top, 0.01 * scale], "data": (H / top).tolist(),
            "pos": [lo[0] + rx, lo[1] + ry, scene.ground_z - 1e-4], "cell": cell, "occupied_frac": float((H > 0).mean())}
