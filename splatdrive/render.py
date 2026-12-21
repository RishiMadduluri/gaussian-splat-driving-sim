"""Gaussian-splat rasteriser with two backends.

* backend="gsplat": nerfstudio's CUDA rasteriser (fast; RTX 2070 Super / cloud).
* backend="torch": pure-PyTorch tile rasteriser (CPU, Apple MPS, any CUDA).
  Same maths as 3DGS (EWA projection, depth sort, front-to-back alpha
  compositing), view-independent colour (SH DC only). Slow but exact enough
  for small images, so the whole sim runs on a Mac with no CUDA.

All cameras use the OpenCV convention (x right, y down, z forward) and a
4x4 world->camera matrix `viewmat`.
"""
from __future__ import annotations

import math

import torch

from .gaussians import Gaussians, quat_to_rotmat

_HAS_GSPLAT = None


def has_gsplat() -> bool:
    global _HAS_GSPLAT
    if _HAS_GSPLAT is None:
        try:
            import gsplat  # noqa: F401
            _HAS_GSPLAT = torch.cuda.is_available()
        except Exception:
            _HAS_GSPLAT = False
    return _HAS_GSPLAT


def pick_backend(backend: str, device) -> str:
    """auto -> gsplat on CUDA if installed, else the vectorised torch rasteriser.
    "torch_loop" is the slow, simple reference implementation (used by the tests)."""
    if backend == "auto":
        return "gsplat" if (has_gsplat() and str(device).startswith("cuda")) else "torch"
    return backend


@torch.no_grad()
def render(g: Gaussians, viewmats: torch.Tensor, Ks: torch.Tensor, width: int, height: int,
           bg=(0.55, 0.70, 0.90), backend: str = "auto", near: float = 0.02, far: float = 1e4):
    """Render C cameras.

    viewmats: (C,4,4) world->camera; Ks: (C,3,3).
    Returns rgb (C,H,W,3) in [0,1], depth (C,H,W) expected depth, alpha (C,H,W).
    """
    backend = pick_backend(backend, g.device)
    if viewmats.dim() == 2:
        viewmats, Ks = viewmats[None], Ks[None]
    bg_t = torch.tensor(bg, dtype=torch.float32, device=g.device)
    if backend == "gsplat":
        return _render_gsplat(g, viewmats, Ks, width, height, bg_t, near, far)
    if backend not in ("torch", "torch_loop"):
        raise ValueError(f"unknown backend {backend!r} (auto|gsplat|torch|torch_loop)")
    fn = _render_torch_vec if backend == "torch" else _render_torch
    outs = [fn(g, viewmats[i], Ks[i], width, height, bg_t, near, far) for i in range(viewmats.shape[0])]
    return tuple(torch.stack(x) for x in zip(*outs))


# ---------------------------------------------------------------------------
def _render_gsplat(g, viewmats, Ks, W, H, bg, near, far):
    from gsplat import rasterization

    deg = g.sh_degree()
    colors = g.sh_dc[:, None, :] if deg == 0 else torch.cat([g.sh_dc[:, None, :], g.sh_rest], 1)
    renders, alphas, _ = rasterization(
        means=g.means, quats=g.quats / g.quats.norm(dim=-1, keepdim=True), scales=g.scales(),
        opacities=g.opacities(), colors=colors, viewmats=viewmats, Ks=Ks, width=W, height=H,
        near_plane=near, far_plane=far, sh_degree=deg, render_mode="RGB+ED",
    )
    a = alphas[..., 0]
    rgb = (renders[..., :3] + (1.0 - a[..., None]) * bg).clamp(0, 1)
    depth = renders[..., 3]
    return rgb, depth, a


# ---------------------------------------------------------------------------
def project(g: Gaussians, viewmat: torch.Tensor, K: torch.Tensor, W: int, H: int, near: float, far: float):
    """EWA projection. Returns dict of per-visible-Gaussian 2D quantities."""
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    pc = g.means @ R.T + t
    z = pc[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    keep = (z > near) & (z < far)
    idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
    pc, z = pc[idx], z[idx]
    # clamp like 3DGS so the Jacobian stays sane near the frustum edge
    limx, limy = 1.3 * (0.5 * W / fx), 1.3 * (0.5 * H / fy)
    tx = (pc[:, 0] / z).clamp(-limx, limx) * z
    ty = (pc[:, 1] / z).clamp(-limy, limy) * z
    J = torch.zeros(len(idx), 2, 3, device=g.device)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * tx / (z * z)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * ty / (z * z)
    Rg = quat_to_rotmat(g.quats[idx])
    S = g.scales()[idx]
    M = Rg * S[:, None, :]                       # R diag(s)
    cov_w = M @ M.transpose(1, 2)                 # world covariance
    cov_c = R @ cov_w @ R.T                       # camera covariance
    cov2 = J @ cov_c @ J.transpose(1, 2)
    cov2[:, 0, 0] += 0.3
    cov2[:, 1, 1] += 0.3
    a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]
    det = (a * c - b * b).clamp_min(1e-12)
    conic = torch.stack([c / det, -b / det, a / det], 1)
    mid = 0.5 * (a + c)
    lam = mid + torch.sqrt((mid * mid - det).clamp_min(0.1))
    radius = torch.ceil(3.0 * torch.sqrt(lam))
    u = fx * pc[:, 0] / z + cx
    v = fy * pc[:, 1] / z + cy
    onscreen = (u + radius > 0) & (u - radius < W) & (v + radius > 0) & (v - radius < H)
    sel = onscreen
    return dict(idx=idx[sel], u=u[sel], v=v[sel], z=z[sel], conic=conic[sel], radius=radius[sel])


def _render_torch(g, viewmat, K, W, H, bg, near, far, tile: int = 16, chunk: int = 4096):
    dev = g.device
    p = project(g, viewmat, K, W, H, near, far)
    rgb = bg.expand(H, W, 3).clone()  # tiles no Gaussian touches stay background
    depth = torch.zeros(H, W, device=dev)
    alpha_img = torch.zeros(H, W, device=dev)
    if p["idx"].numel() == 0:
        return rgb, depth, alpha_img
    order = torch.argsort(p["z"])
    for k in ("idx", "u", "v", "z", "conic", "radius"):
        p[k] = p[k][order]
    col = g.rgb()[p["idx"]]
    op = g.opacities()[p["idx"]]
    u, v, r = p["u"], p["v"], p["radius"]
    nty, ntx = math.ceil(H / tile), math.ceil(W / tile)
    # tile bounding ranges per Gaussian
    tx0 = ((u - r) / tile).floor().clamp(0, ntx - 1).long()
    tx1 = ((u + r) / tile).floor().clamp(0, ntx - 1).long()
    ty0 = ((v - r) / tile).floor().clamp(0, nty - 1).long()
    ty1 = ((v + r) / tile).floor().clamp(0, nty - 1).long()
    ys, xs = torch.meshgrid(torch.arange(tile, device=dev), torch.arange(tile, device=dev), indexing="ij")
    for ty in range(nty):
        rowmask = (ty0 <= ty) & (ty1 >= ty)
        if not rowmask.any():
            continue
        for tx in range(ntx):
            m = rowmask & (tx0 <= tx) & (tx1 >= tx)
            gi = torch.nonzero(m, as_tuple=False).squeeze(1)  # already depth-sorted
            if gi.numel() == 0:
                continue
            y0, x0 = ty * tile, tx * tile
            hh, ww = min(tile, H - y0), min(tile, W - x0)
            px = (xs[:hh, :ww].reshape(-1) + x0).float() + 0.5
            py = (ys[:hh, :ww].reshape(-1) + y0).float() + 0.5
            T = torch.ones(px.numel(), device=dev)
            acc_c = torch.zeros(px.numel(), 3, device=dev)
            acc_d = torch.zeros(px.numel(), device=dev)
            for s in range(0, gi.numel(), chunk):
                gg = gi[s:s + chunk]
                dx = px[None, :] - u[gg, None]
                dy = py[None, :] - v[gg, None]
                cA, cB, cC = p["conic"][gg, 0:1], p["conic"][gg, 1:2], p["conic"][gg, 2:3]
                power = -0.5 * (cA * dx * dx + cC * dy * dy) - cB * dx * dy
                al = (op[gg, None] * torch.exp(power.clamp(max=0.0))).clamp(max=0.99)
                al = torch.where(al < 1.0 / 255.0, torch.zeros_like(al), al)
                trans = torch.cumprod(1.0 - al, 0)
                excl = torch.cat([torch.ones_like(trans[:1]), trans[:-1]], 0) * T[None, :]
                w = al * excl
                acc_c += w.T @ col[gg]
                acc_d += w.T @ p["z"][gg]
                T = T * trans[-1]
                if float(T.max()) < 1e-4:
                    break
            a = 1.0 - T
            rgb[y0:y0 + hh, x0:x0 + ww] = (acc_c + T[:, None] * bg).reshape(hh, ww, 3)
            depth[y0:y0 + hh, x0:x0 + ww] = (acc_d / a.clamp_min(1e-6)).reshape(hh, ww)
            alpha_img[y0:y0 + hh, x0:x0 + ww] = a.reshape(hh, ww)
    return rgb.clamp(0, 1), depth, alpha_img


def _render_torch_vec(g, viewmat, K, W, H, bg, near, far, tile: int | None = None, pair_budget: int = 16384):
    """Vectorised tile rasteriser: all (Gaussian, tile) pairs are processed in a few big
    batches; per-tile front-to-back transmittance comes from a segmented log-cumsum.
    Same output as `_render_torch` (backend="torch_loop"), several times faster on CPU/MPS."""
    dev = g.device
    if tile is None:  # small tiles waste fewer pixel evaluations on big near-camera Gaussians
        tile = 4 if W * H <= 160 * 120 else 8
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64  # MPS has no float64
    p = project(g, viewmat, K, W, H, near, far)
    nty, ntx = math.ceil(H / tile), math.ceil(W / tile)
    nt = nty * ntx
    if p["idx"].numel() == 0:
        return bg.expand(H, W, 3).clone(), torch.zeros(H, W, device=dev), torch.zeros(H, W, device=dev)
    order = torch.argsort(p["z"])
    u, v, r, z, conic = (p[k][order] for k in ("u", "v", "radius", "z", "conic"))
    gid = p["idx"][order]
    col, op = g.rgb()[gid], g.opacities()[gid]
    tx0 = ((u - r) / tile).floor().clamp(0, ntx - 1).long()
    tx1 = ((u + r) / tile).floor().clamp(0, ntx - 1).long()
    ty0 = ((v - r) / tile).floor().clamp(0, nty - 1).long()
    ty1 = ((v + r) / tile).floor().clamp(0, nty - 1).long()
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1
    cnt = nx * ny
    gi = torch.repeat_interleave(torch.arange(len(u), device=dev), cnt)
    start = torch.cumsum(cnt, 0) - cnt
    local = torch.arange(gi.numel(), device=dev) - start[gi]
    tid = (ty0[gi] + local // nx[gi]) * ntx + (tx0[gi] + local % nx[gi])
    # stable sort by tile keeps depth order inside each tile
    srt = torch.sort(tid, stable=True).indices
    tid, gi = tid[srt], gi[srt]
    per_tile = torch.bincount(tid, minlength=nt)
    tile_start = torch.cumsum(per_tile, 0) - per_tile
    ys, xs = torch.meshgrid(torch.arange(tile, device=dev), torch.arange(tile, device=dev), indexing="ij")
    lx, ly = xs.reshape(-1).float() + 0.5, ys.reshape(-1).float() + 0.5
    out_c = torch.zeros(nt, tile * tile, 3, device=dev)
    out_d = torch.zeros(nt, tile * tile, device=dev)
    out_T = torch.ones(nt, tile * tile, device=dev)
    # batch whole tiles so no tile straddles a batch
    t0 = 0
    cum = torch.cumsum(per_tile, 0).tolist()
    while t0 < nt:
        base = 0 if t0 == 0 else cum[t0 - 1]
        t1 = t0 + 1
        while t1 < nt and cum[t1] - base <= pair_budget:
            t1 += 1
        a, b = base, cum[t1 - 1]
        if b > a:
            tt, gg = tid[a:b], gi[a:b]
            px = lx[None] + ((tt % ntx) * tile).float()[:, None]
            py = ly[None] + ((tt // ntx) * tile).float()[:, None]
            dx, dy = px - u[gg, None], py - v[gg, None]
            power = -0.5 * (conic[gg, 0:1] * dx * dx + conic[gg, 2:3] * dy * dy) - conic[gg, 1:2] * dx * dy
            al = (op[gg, None] * torch.exp(power.clamp(max=0.0))).clamp(max=0.99)
            al = torch.where(al < 1.0 / 255.0, torch.zeros_like(al), al)
            lg = torch.log1p(-al).to(acc_dtype)
            cs = torch.cumsum(lg, 0)
            seg0 = (tile_start[tt] - a)  # index of first pair of this tile within the batch
            prev = torch.where((seg0 > 0)[:, None], cs[(seg0 - 1).clamp_min(0)], torch.zeros_like(cs))
            excl = torch.exp((cs - prev - lg)).float()
            w = al * excl
            out_c.index_add_(0, tt, w[..., None] * col[gg][:, None, :])
            out_d.index_add_(0, tt, w * z[gg, None])
            # final transmittance per tile = exp(sum of logs of its pairs)
            seg_sum = torch.zeros(nt, tile * tile, dtype=acc_dtype, device=dev).index_add_(0, tt, lg)
            touched = torch.zeros(nt, dtype=torch.bool, device=dev)
            touched[tt] = True
            out_T[touched] = torch.exp(seg_sum[touched]).float()
        t0 = t1
    A = 1.0 - out_T
    rgb = out_c + out_T[..., None] * bg
    depth = out_d / A.clamp_min(1e-6)

    def untile(x):
        sh = x.shape[2:]
        x = x.reshape(nty, ntx, tile, tile, *sh).permute(0, 2, 1, 3, *range(4, 4 + len(sh)))
        return x.reshape(nty * tile, ntx * tile, *sh)[:H, :W]

    return untile(rgb).clamp(0, 1), untile(depth), untile(A)
