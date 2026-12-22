"""Miniature race circuits made of Gaussians: the LAYOUT is a real circuit's centreline, everything else is invented.

`fit_circuit` shrinks a real centreline to RC-car size and opens up only the bends that are tighter than the car can
steer; it also checks that neighbouring stretches of road stay apart. `make_circuit` then paints asphalt, kerbs,
grass, gravel, barriers, grandstands and trees around it. Road width is NOT to scale: a true 1:80 road would be
narrower than the car.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

from .gaussians import SH_C0, Gaussians
from .scene_synth import SUN, _box, _contact_shadows, _far_ground, _g, _sky_dome
from .track import Track

KERBS = {"red": ([.80, .10, .09], [.93, .93, .93]), "blue": ([.12, .25, .68], [.93, .93, .93]), "yellow": ([.80, .10, .09], [.95, .78, .12]),
         "green": ([.08, .48, .22], [.95, .80, .15])}


def _even(xy, step):
    q = np.vstack([xy, xy[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; u = np.linspace(0, s[-1], max(8, int(round(s[-1] / step))), endpoint=False)
    return np.c_[np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])]


def curvature(xy):
    """Signed curvature (1/m, left positive) at each point of a closed, evenly spaced line."""
    a, b = np.roll(xy, 1, 0), np.roll(xy, -1, 0); d1 = (b - a) / 2; d2 = a + b - 2 * xy
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(*d1.T), 1e-9) ** 3


def separation(xy, step, skip):
    """Smallest distance between points that are more than `skip` metres apart along the lap."""
    t = cKDTree(xy); best, n, k = np.inf, len(xy), int(skip / step)
    for r in (0.6, 0.9, 1.2, 1.8, 3.0):
        p = t.query_pairs(r, output_type="ndarray")
        if len(p):
            g = np.abs(p[:, 0] - p[:, 1]); p = p[np.minimum(g, n - g) > k]
        if len(p): best = float(np.hypot(*(xy[p[:, 0]] - xy[p[:, 1]]).T).min()); break
    return best


def _open_bends(ref, min_radius, step):
    """Least squares: stay on `ref`, but turn no tighter than `min_radius`. Tight hairpins bulge open instead of being cut off."""
    n = len(ref); lim = step / min_radius * 0.96; q = ref.copy(); i = np.arange(n); t = np.roll(ref, -1, 0) - np.roll(ref, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); nr = np.c_[-t[:, 1], t[:, 0]]

    def res(v, w):
        p = v.reshape(n, 2); d = np.roll(p, -1, 0) - p; L = np.hypot(*d.T); e = np.roll(d, 1, 0); a = np.arctan2(e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0], (e * d).sum(1)); off = p - ref
        return np.r_[0.2 * (off * nr).sum(1), 0.03 * (off * t).sum(1), 3 * (L - np.roll(L, 1)), w * np.sign(a) * np.maximum(np.abs(a) - lim * np.clip(L / step, .5, 2), 0), 0.4 * (a - np.roll(a, 1))]
    S = lil_matrix((5 * n, 2 * n), dtype=int)
    for b in range(5):
        for o in (0,) if b < 2 else (-2, -1, 0, 1):
            for c in (0, 1): S[b * n + i, 2 * ((i + o) % n) + c] = 1
    for w in (1.0, 4.0, 15.0, 40.0): q = least_squares(res, q.ravel(), jac_sparsity=S, method="trf", tr_solver="lsmr", x_scale=0.1, max_nfev=120, args=(w,)).x.reshape(n, 2)
    return q


def fit_circuit(xy, half_width=0.32, min_radius=0.80, gap=0.26, max_shift=0.50, lengths=np.arange(56, 97, 5), step=0.10):
    """Smallest lap (m) whose bends the car can steer, whose neighbouring roads are `gap` apart and which stays within
    `max_shift` of the true shape. -> (xy, info)"""
    raw = np.asarray(xy, float); raw = raw[np.r_[True, np.hypot(*np.diff(raw, axis=0).T) > 1e-9]]; L0 = np.hypot(*np.diff(np.vstack([raw, raw[:1]]), axis=0).T).sum()
    for L in lengths:
        ref = gaussian_filter1d(_even(raw * L / L0, step), 1.0, axis=0, mode="wrap"); q = _even(_open_bends(ref, min_radius, step), step / 2); q = gaussian_filter1d(q, 1.5, axis=0, mode="wrap")
        k = np.abs(curvature(q)); sep = separation(q, step / 2, 3.2 * min_radius); shift = float(cKDTree(q).query(ref)[0].max())
        if 1 / k.max() >= 0.9 * min_radius and sep >= 2 * half_width + gap and shift <= max_shift:
            c = (q.min(0) + q.max(0)) / 2; lap = float(np.hypot(*np.diff(np.vstack([q, q[:1]]), axis=0).T).sum()); turn = np.abs(gaussian_filter1d(k, 4, mode="wrap")) > 0.35
            return q - c, dict(real_length_m=round(float(L0)), lap_m=round(lap, 1), miniature=f"1:{L0 / L:.0f}", min_radius_m=round(float(1 / k.max()), 2), nearest_roads_m=round(min(sep, 9.9), 2),
                               max_shift_cm=round(100 * shift, 1), mean_shift_cm=round(100 * float(cKDTree(q).query(ref)[0].mean()), 1), bends=int((turn & ~np.roll(turn, 1)).sum()))
    raise ValueError(f"no lap length fits: last try L={L} radius {1 / k.max():.2f} separation {sep:.2f} shift {shift:.2f}")


class _Near:
    def __init__(self, tr): self.tr, self.t = tr, cKDTree(tr.xy)

    def __call__(self, p):
        d, j = self.t.query(p, workers=-1); tan = self.tr.tangent[j]; r = p - self.tr.xy[j]
        return self.tr.s[j], tan[:, 0] * r[:, 1] - tan[:, 1] * r[:, 0], j, d


def _rot(h): return np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])


def _stand(c, h, L, rng, col):
    """Grandstand facing local -y: stepped rows of coloured spectators under a flat roof."""
    P, C = [], []; rows = 7
    for r in range(rows):
        n = int(L / 0.028); x = np.linspace(-L / 2, L / 2, n); y, z = 0.085 * r, 0.10 + 0.075 * r
        for dz in np.arange(0, 0.075, 0.02): P.append(np.c_[x, np.full(n, y), np.full(n, z - dz)]); C.append(np.tile([.56, .57, .60], (n, 1)))
        for dy in (0.02, 0.05): P.append(np.c_[x, np.full(n, y + dy), np.full(n, z)]); C.append(np.tile([.42, .43, .46], (n, 1)))
        m = rng.random(n) < 0.8; body = np.array([col, [.9, .9, .9], [.12, .16, .3], [.85, .65, .1], [.3, .3, .33]])[rng.integers(0, 5, n)] * rng.uniform(.75, 1.05, (n, 1))
        P += [np.c_[x, np.full(n, y + .03), np.full(n, z + .025)][m], np.c_[x, np.full(n, y + .03), np.full(n, z + .052)][m]]; C += [body[m], np.tile([.72, .53, .42], (n, 1))[m] * rng.uniform(.6, 1.1, (m.sum(), 1))]
    D, Z = 0.085 * rows + .05, 0.10 + 0.075 * rows + .28; X, Y = (q.ravel() for q in np.meshgrid(np.arange(-L / 2 - .05, L / 2 + .05, .03), np.arange(-.08, D, .03)))
    P.append(np.c_[X, Y, Z + .05 * Y]); C.append(np.tile([.88, .89, .91], (len(X), 1)))
    X, Y = (q.ravel() for q in np.meshgrid(np.arange(-L / 2, L / 2, .03), np.arange(0, Z, .03))); P.append(np.c_[X, np.full(len(X), D), Y]); C.append(np.tile(np.array(col) * .8 + .08, (len(X), 1)))
    P, C = np.vstack(P), np.vstack(C); P[:, :2] = P[:, :2] @ _rot(h).T + c; return _g(P, C, 0.013, 0.97)


def make_circuit(xy, half_width=0.32, seed=0, kerb="red", density=1.0):
    """Closed, fitted centreline -> (Gaussians, Track)."""
    rng = np.random.default_rng(seed); tr = Track(xy, half_width=half_width, closed=True, resample=0.02); near = _Near(tr); hw = half_width
    k = gaussian_filter1d(curvature(tr.xy), 12, mode="wrap"); bend = np.clip(gaussian_filter1d((np.abs(k) > 0.33).astype(float), 14, mode="wrap") * 1.6, 0, 1)
    outside = -np.sign(gaussian_filter1d(k, 25, mode="wrap")); lo, hi = tr.xy.min(0) - 3, tr.xy.max(0) + 3; parts, shadows = [], []
    hue = rng.uniform(-.03, .03, 3); tone = rng.uniform(.25, .33); ka, kb = map(np.array, KERBS[kerb])

    def ground(sp, d0, d1):
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0], sp), np.arange(lo[1], hi[1], sp)); p = np.c_[gx.ravel(), gy.ravel()].astype(np.float32); d = near.t.query(p, distance_upper_bound=d1 + sp, workers=-1)[0] if np.isfinite(d1) else near.t.query(p, workers=-1)[0]
        p = p[(d >= d0) & (d < d1)]; p = p + rng.uniform(-.35, .35, p.shape) * sp; s, lat, j, dist = near(p); al = np.abs(lat); n = rng.normal(0, 1, len(p)); c = np.zeros((len(p), 3)); z = np.zeros(len(p))
        f = .5 * (np.sin(p[:, 0] / .83) * np.cos(p[:, 1] / 1.1) + np.sin((p[:, 0] + 1.7 * p[:, 1]) / .47)); road = al < hw; kb_ = (al >= hw) & (al < hw + .085) & (bend[j] > .45); out = lat * outside[j] > 0
        gravel = ~road & ~kb_ & out & (bend[j] > .55) & (al < hw + .50); apron = ~road & ~kb_ & ~gravel & (al < hw + .05); grass = ~(road | kb_ | gravel | apron)
        rub = np.exp(-((lat - .35 * hw * np.clip(k[j] / .8, -1, 1)) / (.36 * hw)) ** 2)
        c[road] = ((tone + .02 * f + .022 * n) * (1 - .22 * rub))[road, None] * [1, 1, 1.04]; c[apron] = ((tone + .10) + .03 * n[apron])[:, None]
        c[kb_] = np.where(((np.floor(s / .13) % 2) == 0)[kb_, None], ka, kb) * (1 + .03 * n[kb_, None]); z[kb_] = .010
        c[gravel] = np.array([.70, .62, .48]) * (1 + .09 * n[gravel, None]); mow = np.where(np.floor((p[:, 0] * .8 + p[:, 1] * .6) / .55) % 2 == 0, 1.0, .86)
        c[grass] = (np.array([.31, .40, .19]) + hue + .03 * f[grass, None] + .03 * n[grass, None] * [1, 1.2, .7]) * mow[grass, None]
        st = np.minimum(s, tr.length - s) < .10; chk = road & st & (al < hw - .04); c[chk] = np.where(((np.floor(s / .05) + np.floor((lat + 9) / .05)) % 2 == 0)[chk, None], .95, .06)
        g = (tr.length - s); slot = road & (g > .3) & (g < 3.6) & (np.abs((g % .55) - .04) < .012) & (np.abs(al - .5 * hw) < .30 * hw) & (((g // .55) % 2 == 0) == (lat > 0)); c[slot] = .92
        parts.append(_g(np.c_[p, z + rng.normal(0, .0006, len(p))], c, [.62 * sp, .62 * sp, .0025], .985)); return p[grass], c[grass]

    q = 1 / np.sqrt(density); ground(.0105 * q, 0, hw + .11); gp, gc = ground(.024 * q, hw + .11, 1.35); ground(.055 * q, 1.35, np.inf)
    # paint and kerbs as strips that follow the road, so their edges are smooth
    s = np.arange(0, tr.length, .005); p, h = tr.point_at(s); nr = np.c_[-np.sin(h), np.cos(h)]; bs = np.interp(s, tr.s[:-1], bend)
    along = lambda pts, col, sz: parts.append(_g(pts, col, sz, .985))
    for side in (1, -1):
        for off in np.arange(hw - .034, hw - .009, .005): along(np.c_[p + side * off * nr, np.full(len(s), .0060)], np.full((len(s), 3), .93), [.0042, .0042, .0010])
        for off in np.arange(hw + .004, hw + .086, .0055):
            m = bs > .45; along(np.c_[p + side * off * nr, np.full(len(s), .0125)][m], np.where(((np.floor(s / .13) % 2) == 0)[m, None], ka, kb), [.0046, .0046, .002])
    m = rng.random(len(gp)) < .55; b = gp[m] + rng.normal(0, .008, (m.sum(), 2)); h = rng.uniform(.006, .015, len(b))       # short grass blades beside the road
    parts.append(_g(np.c_[b, h], gc[m] * rng.uniform(.85, 1.25, (len(b), 1)), np.c_[np.full(len(b), .0028), np.full(len(b), .0028), h * .7], .9))

    def beside(s, side, d):
        (p,), (h,) = tr.point_at([s % tr.length]); return p + side * d * np.array([-np.sin(h), np.cos(h)]), h
    free = lambda p, r: near.t.query(p)[0] > r
    # barriers: a steel rail on both sides, tyre stacks outside the bends
    dB = hw + .62; ds = .016
    for side in (1, -1):
        s = np.arange(0, tr.length, ds); p, h = tr.point_at(s); p = p + side * dB * np.c_[-np.sin(h), np.cos(h)]; ok = near.t.query(p)[0] > dB - .03; p, s, h = p[ok], s[ok], h[ok]; j = near(p)[2]; ty = (bend[j] > .6) & (outside[j] == side)
        for zz in np.arange(.05, .135, .012):
            shade = .62 + .22 * np.sin((zz - .05) / .085 * np.pi * 2); parts.append(_g(np.c_[p[~ty], np.full((~ty).sum(), zz)], np.tile(np.array([.95, .97, 1.0]) * shade, ((~ty).sum(), 1)), .0095, .97))
        post = (np.floor(s / ds) % 24 == 0) & ~ty
        for zz in np.arange(0, .05, .012): parts.append(_g(np.c_[p[post], np.full(post.sum(), zz)], np.tile([.4, .41, .43], (post.sum(), 1)), .008, .97))
        for zz in np.arange(.01, .16, .012):
            u = p[ty] + rng.normal(0, .004, (ty.sum(), 2)); band = np.floor(s[ty] / .30) % 3; col = np.where(band[:, None] == 0, ka, np.where(band[:, None] == 1, kb, [.09, .09, .10])) * (.62 + .38 * np.abs(np.sin(zz / .04 * np.pi)))
            parts.append(_g(np.c_[u, np.full(len(u), zz)], col, .013, .97))
    # start gantry: posts beside the road, beam above it
    a, h0 = beside(.15, 1, hw + .22); b_, _ = beside(.15, -1, hw + .22); t = np.arange(0, 1, .012)
    for e in (a, b_):
        for dx in (-.02, .02): parts.append(_g(np.c_[np.tile(e + dx, (90, 1)), np.linspace(0, 1.18, 90)], np.tile([.16, .17, .19], (90, 1)), .014, .98))
    for zz in np.arange(1.06, 1.24, .014):
        x = a + (b_ - a) * t[:, None]; chk = (np.floor(t * 22) + np.floor((zz - 1.06) / .06)) % 2 == 0; parts.append(_g(np.c_[x, np.full(len(x), zz)], np.where(chk[:, None], .94, .07) * np.ones((len(x), 3)), .012, .98))
    # grandstands: by the start and outside some bends; buildings and trees farther out
    spots = [(tr.length - 1.6, 1), (tr.length - 1.6, -1), (1.9, 1)] + [(tr.s[j], outside[j]) for j in rng.choice(np.flatnonzero(bend > .8), 9)]; taken = []
    for s, side in spots:
        L = rng.uniform(1.6, 2.6); c, h = beside(s, side, dB + .35); r = _rot(h + (0 if side > 0 else np.pi)); foot = np.array([[x, y] for x in np.linspace(-L / 2, L / 2, 9) for y in (0, .35, .7)]) @ r.T + c
        if near.t.query(foot)[0].min() < dB + .1 or any(np.hypot(*(c - o).T) < 2.2 for o in taken): continue
        taken.append(c); parts.append(_stand(c, h + (0 if side > 0 else np.pi), L, rng, np.array([[.75, .13, .12], [.14, .27, .60], [.20, .22, .26], [.85, .86, .88], [.92, .68, .14]])[rng.integers(0, 5)])); shadows.append(("box", c + r @ [0, .3], h, L, .6, .7))
    for _ in range(400):
        if len(taken) > 22: break
        c = rng.uniform(lo - 1, hi + 1)
        if not free(c, dB + 1.0) or any(np.hypot(*(c - o).T) < 2.0 for o in taken): continue
        taken.append(c); L, W, Hh, h = rng.uniform(.8, 1.7), rng.uniform(.5, .9), rng.uniform(.35, .9), rng.uniform(0, np.pi); parts.append(_box(c, h, L, W, Hh, np.array([[.86, .86, .84], [.74, .76, .79], [.80, .72, .60], [.62, .64, .68], [.72, .47, .38]])[rng.integers(0, 5)] * rng.uniform(.9, 1.05), rng, sp=.03, scale=1.0, shade=True)); shadows.append(("box", c, h, L, W, Hh))
    n = 0
    for _ in range(6000):
        if n >= 150: break
        c = rng.uniform(lo - 2.5, hi + 2.5)
        if not free(c, dB + .42) or any(np.hypot(*(c - o).T) < 1.25 for o in taken): continue
        n += 1; th, r = rng.uniform(.35, .8), rng.uniform(.20, .36); u = np.linspace(0, th + r, 40); parts.append(_g(np.c_[np.tile(c, (40, 1)) + rng.normal(0, .008, (40, 2)), u], np.tile([.34, .24, .15], (40, 1)), .016, .97))
        m = 2600; d = rng.normal(0, 1, (m, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); lump = 1 + .16 * np.sin(5 * d[:, 0] + n) * np.sin(4 * d[:, 1] + 2 * n) + .12 * np.sin(7 * d[:, 2] + n); rr = rng.uniform(.72, 1, m) * lump
        P = np.r_[c, th + .9 * r] + d * rr[:, None] * [r, r, 1.15 * r]; lit = .42 + .38 * np.clip(d @ SUN, -.3, 1) + .22 * (d[:, 2] + 1) / 2; col = (np.array([.27, .37, .17]) + hue + rng.uniform(-.04, .04, 3)) * 1.45 * lit[:, None] * rng.uniform(.75, 1.2, (m, 1))
        parts.append(_g(P, col, rng.uniform(.012, .024, (m, 1)) * [1, 1, .7], .93)); shadows.append(("disc", c, r * 1.1, th + r))
    ws = max(1.0, float(np.abs(np.r_[lo, hi]).max()) / 11); far = _far_ground(lo, hi, ws, rng); far.sh_dc = far.sh_dc + far.sh_dc.new_tensor([.03, -.12, -.03]) / SH_C0; parts += [_contact_shadows(shadows, 1.0, rng), far, _sky_dome(ws, rng)]
    m = 9000; az = rng.uniform(0, 2 * np.pi, m); H = (1.1 + np.abs(np.sin(3 * az + seed)) + .5 * np.abs(np.sin(7 * az))) * ws; zz = rng.uniform(0, 1, m) * H; P = np.c_[17.6 * ws * np.cos(az), 17.6 * ws * np.sin(az), zz]
    parts.append(_g(P, np.array([.25, .38, .27]) + .18 * (zz / H)[:, None] * [.5, .5, 1.0] + rng.normal(0, .02, (m, 3)), .22 * ws, .95)); return Gaussians.concat(parts), tr
