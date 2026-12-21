"""Procedural test scene made of Gaussians: a looping road with lane lines, curbs,
cones, textured buildings and trees.

It stands in for a real phone capture so the whole pipeline (render, drive,
train, evaluate) can be built and tested before you have a reconstruction.
Because it is a true 3D scene, it is also the *ground truth* for measuring how
much a reconstruction degrades off the recorded path.
"""
from __future__ import annotations

import numpy as np
import torch

from .gaussians import SH_C0, Gaussians
from .track import Track


def _g(points, rgb, scale, opacity=0.95):
    n = len(points)
    scale = np.broadcast_to(np.asarray(scale, np.float32), (n, 3))
    q = np.zeros((n, 4), np.float32)
    q[:, 0] = 1
    op = np.clip(np.broadcast_to(np.asarray(opacity, np.float32), (n,)), 1e-4, 1 - 1e-4)
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)
    return Gaussians(t(points), t(q), t(np.log(scale)), t(np.log(op / (1 - op))), t((np.clip(rgb, 0, 1) - 0.5) / SH_C0))


ROAD_VARIANTS = {  # polar road shapes r(t) = 3 * (1 + a sin(m t + p) + b cos(2t + q)); 0 = the training loop
    0: (0.22, 3, 0.0, 0.08, 0.7),
    1: (0.18, 2, 0.6, 0.10, 2.0),    # peanut
    2: (0.12, 4, 0.3, 0.06, -1.0),   # four-lobed
    3: (-0.22, 3, 0.5, 0.05, 0.0),   # the training shape mirrored and rotated
}


def make_track(scale: float = 1.0, seed: int = 0, variant: int = 0, varying_width: bool = False) -> Track:
    a, m, ph, b, q = ROAD_VARIANTS[variant]
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    r = 3.0 * scale * (1 + a * np.sin(m * t + ph) + b * np.cos(2 * t + q))
    xy = np.stack([r * np.cos(t), r * np.sin(t)], 1)
    hw = 0.5 * scale * (1 + 0.4 * np.sin(2 * t + 0.3) + 0.15 * np.sin(5 * t)) if varying_width else 0.5 * scale
    return Track(xy, half_width=hw, closed=True, resample=0.02 * scale)


SUN = np.array([0.55, 0.35, 0.76]) / np.linalg.norm([0.55, 0.35, 0.76])  # direction TO the sun (hq shading/shadows)


def _ground_and_lines(track: Track, scale: float, rng, density: float, lo, hi, fine: bool = False):
    """Ground discs (asphalt / kerb / grass, decided by the LOCAL corridor width) + lane paint.
    fine=True (hq): denser, crisper paint, tyre-polished bands and finer grain."""
    parts = []
    sp = 0.06 * scale / np.sqrt(density)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], sp), np.arange(lo[1], hi[1], sp))
    pts = np.stack([gx.ravel(), gy.ravel()], 1) + rng.uniform(-0.3, 0.3, (gx.size, 2)) * sp
    s, lat, jj = track.project(pts)
    alat = np.abs(lat)
    hw = track.hw_at(jj)
    # low-frequency colour variation (patches) so the ground has texture
    f = (np.sin(pts[:, 0] / (0.7 * scale)) * np.cos(pts[:, 1] / (0.9 * scale)) + np.sin((pts[:, 0] + pts[:, 1]) / (0.31 * scale))) * 0.5
    noise = rng.normal(0, 1, len(pts))
    rgb = np.zeros((len(pts), 3))
    road = alat < hw
    curb = (alat >= hw) & (alat < hw + 0.07 * scale)
    grass = ~road & ~curb
    rgb[road] = (0.32 + 0.03 * f[road] + 0.03 * noise[road])[:, None] * np.array([1, 1, 1.05])
    if fine:  # darker polished bands where tyres run, plus fine grain
        band = np.exp(-(((alat[road] / hw[road]) - 0.45) / 0.12) ** 2)
        rgb[road] *= (1 - 0.10 * band)[:, None]
        rgb[road] += rng.normal(0, 0.018, (road.sum(), 1))
    stripe = (np.floor(s[curb] / (0.12 * scale)) % 2) == 0
    rgb[curb] = np.where(stripe[:, None], [0.85, 0.15, 0.12], [0.92, 0.92, 0.92])
    gcol = np.array([0.25, 0.50, 0.20]) + 0.06 * f[grass, None] * np.array([1, 1.4, 0.6]) + 0.04 * noise[grass, None]
    rgb[grass] = gcol
    z = np.where(curb, 0.012 * scale, 0.0) + rng.normal(0, 0.001 * scale, len(pts))
    parts.append(_g(np.column_stack([pts, z]), rgb, [0.6 * sp, 0.6 * sp, 0.004 * scale], 0.98))

    # ---- lane markings (finer) ---------------------------------------------
    ds = (0.006 if fine else 0.012) * scale
    ss = np.arange(0, track.length, ds)
    xy, hd = track.point_at(ss)
    nrm = np.stack([-np.sin(hd), np.cos(hd)], 1)
    hws = track.half_width_at(ss)
    for off, col, dashed in [(hws - 0.04 * scale, [0.95, 0.95, 0.95], False), (-(hws - 0.04 * scale), [0.95, 0.95, 0.95], False),
                             (np.zeros_like(ss), [0.95, 0.80, 0.10], True)]:
        keep = ((ss / (0.25 * scale)) % 1.0 < 0.5) if dashed else np.ones_like(ss, bool)
        p = xy[keep] + off[keep, None] * nrm[keep]
        lw = 0.007 if fine else 0.012
        parts.append(_g(np.column_stack([p, np.full(len(p), 0.003 * scale)]), np.tile(col, (len(p), 1)),
                        [lw * scale, lw * scale, 0.002 * scale], 0.99))
    return parts


def make_scene(scale: float = 1.0, seed: int = 0, density: float = 1.0, varying_width: bool = False, hq: bool = False):
    """hq=True: same layout (identical random draws), better looks: 2.5x denser ground with
    crisp paint, sun shading on buildings and trees, contact shadows, a sky dome with clouds."""
    rng = np.random.default_rng(seed)
    track = make_track(scale, seed, 0, varying_width)
    hw = track.half_width
    lo = track.xy.min(0) - 3.0 * scale
    hi = track.xy.max(0) + 3.0 * scale
    parts = _ground_and_lines(track, scale, rng, density, lo, hi)
    if hq:  # keep the base draws (layout) but replace the ground layer with a finer one
        parts = _ground_and_lines(track, scale, np.random.default_rng(seed + 99), density * 2.5, lo, hi, fine=True)
    shadows = []  # (kind, params) for hq contact shadows
    # ---- cones on the outside of bends ----------------------------------
    for sc in np.arange(0, track.length, 1.6 * scale):
        (cxy,), (h,) = track.point_at([sc])
        n = np.array([-np.sin(h), np.cos(h)])
        side = 1 if rng.random() < 0.5 else -1
        base = cxy + side * (hw + 0.25 * scale) * n
        k = 160
        hgt = rng.uniform(0, 1, k) ** 0.7
        ang = rng.uniform(0, 2 * np.pi, k)
        rad = (1 - hgt) * 0.05 * scale
        p = np.column_stack([base[0] + rad * np.cos(ang), base[1] + rad * np.sin(ang), hgt * 0.13 * scale])
        col = np.where(((hgt > 0.45) & (hgt < 0.6))[:, None], [0.95, 0.95, 0.95], [1.0, 0.45, 0.05])
        if hq:
            nrm_xy = np.column_stack([np.cos(ang), np.sin(ang)])
            col = col * (0.7 + 0.3 * np.clip(nrm_xy @ SUN[:2] / np.linalg.norm(SUN[:2]), 0, 1))[:, None]
        parts.append(_g(p, col, 0.008 * scale, 0.95))
        shadows.append(("disc", base, 0.06 * scale, 0.13 * scale))

    # ---- textured buildings around the loop -------------------------------
    nb = 10
    for i in range(nb):
        sc = (i + rng.uniform(0.1, 0.9)) * track.length / nb
        (cxy,), (h,) = track.point_at([sc])
        n = np.array([-np.sin(h), np.cos(h)])
        side = 1 if i % 2 == 0 else -1
        dist = hw + rng.uniform(1.0, 2.2) * scale
        c = cxy + side * dist * n
        L, Wd, Hh = rng.uniform(0.8, 1.8) * scale, rng.uniform(0.3, 0.7) * scale, rng.uniform(0.5, 1.4) * scale
        base_col = rng.uniform(0.35, 0.85, 3)
        parts.append(_box(c, h, L, Wd, Hh, base_col, rng, sp=0.04 * scale / np.sqrt(density), scale=scale, shade=hq))
        shadows.append(("box", c, h, L, Wd, Hh))

    # ---- trees -----------------------------------------------------------
    for i in range(14):
        sc = rng.uniform(0, track.length)
        (cxy,), (h,) = track.point_at([sc])
        n = np.array([-np.sin(h), np.cos(h)])
        c = cxy + (1 if rng.random() < 0.5 else -1) * (hw + rng.uniform(0.6, 2.8) * scale) * n
        th = rng.uniform(0.4, 0.8) * scale
        k = 120
        p = np.column_stack([c[0] + rng.normal(0, 0.015 * scale, k), c[1] + rng.normal(0, 0.015 * scale, k), rng.uniform(0, th, k)])
        parts.append(_g(p, np.tile([0.40, 0.26, 0.13], (k, 1)), 0.012 * scale))
        k = 900
        d = rng.normal(0, 1, (k, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        rr = rng.uniform(0.5, 1, k) ** 0.5
        crown = np.array([0.28, 0.28, 0.35]) * scale * rng.uniform(0.8, 1.3)
        p = np.array([c[0], c[1], th + crown[2] * 0.8]) + d * rr[:, None] * crown
        col = np.array([0.15, 0.42, 0.15]) + rng.normal(0, 0.05, (k, 3))
        if hq:  # lit from above/sun side, darker underneath
            lit = np.clip(d @ SUN, -1, 1)
            col = col * (0.6 + 0.3 * (lit + 1) / 2 + 0.25 * (d[:, 2] + 1) / 2)[:, None]
        parts.append(_g(p, col, 0.03 * scale, 0.9))
        shadows.append(("disc", c, crown[0] * 1.1, th + crown[2]))

    # ---- distant hills ring (horizon features) ----------------------------
    k = 2500
    ang = rng.uniform(0, 2 * np.pi, k)
    R = 18 * scale
    hgt = (np.abs(np.sin(3 * ang) + 0.5 * np.sin(7 * ang + 1)) * 2.5 + 0.5) * scale
    zz = rng.uniform(0, 1, k) * hgt
    p = np.column_stack([R * np.cos(ang), R * np.sin(ang), zz])
    col = np.array([0.35, 0.48, 0.40]) + 0.15 * (zz / hgt)[:, None] * np.array([0.3, 0.2, 0.4]) + rng.normal(0, 0.03, (k, 3))
    parts.append(_g(p, col, 0.45 * scale, 0.9))

    if hq:
        r2 = np.random.default_rng(seed + 7)
        parts.append(_contact_shadows(shadows, scale, r2))
        parts.append(_far_ground(lo, hi, scale, r2))
        parts.append(_sky_dome(scale, r2))
    return Gaussians.concat(parts), track


def _contact_shadows(shadows, scale, rng):
    """Soft dark ground discs offset away from the sun: cheap shadows that make objects sit on the ground."""
    off_dir = -SUN[:2] / np.linalg.norm(SUN[:2])
    tan_elev = SUN[2] / np.linalg.norm(SUN[:2])
    pts, ops = [], []
    for sh in shadows:
        if sh[0] == "disc":
            _, c, r, hgt = sh
            k = max(30, int(400 * (r / (0.3 * scale)) ** 2))
            a = rng.uniform(0, 2 * np.pi, k)
            rr = r * np.sqrt(rng.uniform(0, 1, k))
            cc = np.asarray(c) + off_dir * 0.5 * hgt / tan_elev
            pts.append(np.column_stack([cc[0] + rr * np.cos(a), cc[1] + rr * np.sin(a)]))
            ops.append(0.5 * (1 - (rr / r) ** 2))
        else:
            _, c, h, L, Wd, Hh = sh
            Rz = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
            k = int(1500 * L * Wd / scale ** 2) + 200
            uv = rng.uniform(-0.5, 0.5, (k, 2)) * [L, Wd]
            for t in np.linspace(0, 1, 4):  # sweep the footprint along the shadow direction
                pts.append(uv @ Rz.T + c + off_dir * t * Hh / tan_elev * 0.9)
                ops.append(np.full(k, 0.32 * (1 - 0.6 * t)))
    P = np.vstack(pts)
    op = np.concatenate(ops)
    return _g(np.column_stack([P, np.full(len(P), 0.0045 * scale)]), np.zeros((len(P), 3)) + 0.03,
              [0.05 * scale, 0.05 * scale, 0.002 * scale], np.clip(op, 0.02, 0.6))


def _far_ground(lo, hi, scale, rng):
    """Coarse grass beyond the detailed area out to the hills, so the world has no edge."""
    sp = 0.35 * scale
    g = np.arange(-17 * scale, 17 * scale, sp)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel(), Y.ravel()]) + rng.uniform(-0.4, 0.4, (X.size, 2)) * sp
    inside = np.all((P > lo + 0.3 * scale) & (P < hi - 0.3 * scale), axis=1)
    P = P[~inside & (np.linalg.norm(P, axis=1) < 17.5 * scale)]
    f = np.sin(P[:, 0] / (2.1 * scale)) * np.cos(P[:, 1] / (1.7 * scale))
    col = np.array([0.25, 0.50, 0.20]) + 0.05 * f[:, None] * np.array([1, 1.4, 0.6]) + rng.normal(0, 0.03, (len(P), 3))
    return _g(np.column_stack([P, np.full(len(P), -0.003 * scale)]), col, [0.7 * sp, 0.7 * sp, 0.01 * scale], 0.98)


def _sky_dome(scale, rng):
    k = 3500
    az = rng.uniform(0, 2 * np.pi, k)
    el = np.arcsin(rng.uniform(0.0, 1.0, k))  # uniform on the hemisphere
    R = 32 * scale
    d = np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    t = (el / (np.pi / 2)) ** 0.6
    col = (1 - t)[:, None] * np.array([0.86, 0.90, 0.95]) + t[:, None] * np.array([0.33, 0.53, 0.86])
    parts = [_g(d * R - [0, 0, 0.5 * scale], col, 1.6 * scale, 0.98)]
    for _ in range(9):  # clouds
        a0, e0 = rng.uniform(0, 2 * np.pi), rng.uniform(0.18, 0.6)
        m = 260
        da, de = rng.normal(0, 0.09, m), rng.normal(0, 0.03, m)
        dd = np.column_stack([np.cos(e0 + de) * np.cos(a0 + da), np.cos(e0 + de) * np.sin(a0 + da), np.sin(e0 + de)])
        cc = 0.92 + 0.08 * rng.random((m, 1)) - 0.12 * np.clip(-de[:, None] / 0.05, 0, 1)
        parts.append(_g(dd * (R - 1.5 * scale), np.tile(cc, (1, 3)), 0.55 * scale, 0.85))
    return Gaussians.concat(parts)


def make_road_variant(base_g: Gaussians, scale: float = 1.0, variant: int = 1, varying_width: bool = False,
                      density: float = 1.0, seed: int = 0, clearance: float = 0.15):
    """Memorisation test scene: keep every landmark of a base scene (buildings, trees, hills,
    and the cones that marked the OLD road) exactly where they were, but repaint the ground
    with a different road shape. A policy that steers by the paint follows the new road; one
    that memorised "turn left at the red house" does not. Landmarks that would sit on the new
    road (inside its corridor + clearance) are removed."""
    rng = np.random.default_rng(seed + 1000 * variant)
    track = make_track(scale, seed, variant, varying_width)
    P = base_g.means.numpy()
    thick = base_g.scales().numpy()[:, 2] > 0.006 * scale
    landmark = (P[:, 2] > 0.02 * scale) | thick       # ground discs and paint are flat and low
    _, lat, j = track.project(P[:, :2])
    on_new_road = np.abs(lat) < track.hw_at(j) + clearance * scale
    keep = landmark & ~(on_new_road & (P[:, 2] < 3.0 * scale))
    lo = np.minimum(track.xy.min(0), P[landmark & (P[:, 2] < 2 * scale), :2].min(0)) - 0.5 * scale
    hi = np.maximum(track.xy.max(0), P[landmark & (P[:, 2] < 2 * scale), :2].max(0)) + 0.5 * scale
    lo, hi = np.maximum(lo, track.xy.min(0) - 3.0 * scale), np.minimum(hi, track.xy.max(0) + 3.0 * scale)
    parts = _ground_and_lines(track, scale, rng, density, lo, hi)
    parts.append(base_g.subset(torch.tensor(keep)))
    return Gaussians.concat(parts), track, {"landmarks_kept": int(keep.sum()), "landmarks_removed": int((landmark & ~keep).sum())}


def _box(center, heading, L, Wd, Hh, base_col, rng, sp, scale, shade: bool = False):
    """Surface-sampled box with window-grid texture on its walls (shade=True: sun-lit faces, darker base)."""
    pts, cols = [], []
    ca, sa = np.cos(heading), np.sin(heading)
    Rz = np.array([[ca, -sa], [sa, ca]])
    for (ax, half, other_half) in [(0, L / 2, Wd / 2), (1, Wd / 2, L / 2)]:
        for sign in (-1, 1):
            u = np.arange(-other_half, other_half, sp)
            w = np.arange(0, Hh, sp)
            U, Wv = np.meshgrid(u, w)
            U, Wv = U.ravel(), Wv.ravel()
            local = np.zeros((len(U), 2))
            local[:, ax] = sign * half
            local[:, 1 - ax] = U
            xy = local @ Rz.T + center
            win = ((np.floor(U / (0.16 * scale)) % 2 == 0) & (np.floor(Wv / (0.18 * scale)) % 2 == 1) & (Wv < Hh - 0.08 * scale))
            col = np.where(win[:, None], [0.15, 0.2, 0.3], base_col) + rng.normal(0, 0.025, (len(U), 3))
            if shade:
                nrm = sign * Rz[:, ax]
                lit = 0.62 + 0.38 * max(0.0, float(nrm @ SUN[:2]) / np.linalg.norm(SUN[:2]))
                ao = 0.8 + 0.2 * np.clip(Wv / (0.25 * scale), 0, 1)
                col = col * (lit * ao)[:, None] if np.ndim(ao) else col * lit
                col = np.where(win[:, None], col + 0.12 * (Wv / Hh)[:, None] * np.array([0.6, 0.7, 0.9]), col)  # sky reflection
            pts.append(np.column_stack([xy, Wv]))
            cols.append(col)
    # roof
    u = np.arange(-L / 2, L / 2, sp)
    v = np.arange(-Wd / 2, Wd / 2, sp)
    U, V = np.meshgrid(u, v)
    xy = np.column_stack([U.ravel(), V.ravel()]) @ Rz.T + center
    pts.append(np.column_stack([xy, np.full(len(xy), Hh)]))
    cols.append(np.tile(base_col * (0.95 if shade else 0.7), (len(xy), 1)))
    return _g(np.vstack(pts), np.vstack(cols), 0.6 * sp, 0.97)
