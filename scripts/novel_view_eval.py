#!/usr/bin/env python3
"""How far can the car leave the recorded path before the splat stops looking real?

Real data (the M3 experiment): capture several parallel passes, train the splat on some,
hold out others, then score held-out frames against renders at the same poses:

  python scripts/novel_view_eval.py --scene scenes/hallway \
      --transforms data/hallway/transforms.json --dataparser outputs/.../dataparser_transforms.json \
      --images data/hallway --only-tags pass_left2 pass_right2 --out out/nv_eval

Synthetic demo (no capture needed): GT scene vs a "reconstruction" that degrades with
distance from the capture path, to check the metric pipeline and plot shape:

  python scripts/novel_view_eval.py --scene scenes/synth_loop --demo-synthetic --out out/nv_demo

Outputs per-frame CSV (PSNR, SSIM, coverage, distance to the nearest training camera)
and a PSNR-vs-distance plot: the curve that tells you how wide the drivable corridor
can be for a given capture pattern.
"""
import argparse
import csv
import json
import os

import _common
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from splatdrive import Rig, Scene, render
from splatdrive.gaussians import Gaussians


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-10)))


def ssim(a, b):
    """Simple SSIM on luminance, 7x7 box window. a,b: (H,W,3) in [0,1]."""
    w = torch.tensor([0.299, 0.587, 0.114], device=a.device)
    x, y = (a @ w)[None, None], (b @ w)[None, None]
    k = torch.ones(1, 1, 7, 7, device=a.device) / 49
    mx, my = F.conv2d(x, k), F.conv2d(y, k)
    sx = F.conv2d(x * x, k) - mx ** 2
    sy = F.conv2d(y * y, k) - my ** 2
    sxy = F.conv2d(x * y, k) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sx + sy + c2))).mean())


def nearest_cam_dist(c2w, train_c2w):
    d = np.linalg.norm(c2w[:3, 3][None] - train_c2w[:, :3, 3], axis=1)
    return float(d.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--transforms")
    ap.add_argument("--dataparser")
    ap.add_argument("--images", help="root that transforms.json file_paths are relative to")
    ap.add_argument("--only-tags", nargs="*", help="evaluate only frames whose name starts with these (held-out passes)")
    ap.add_argument("--downscale", type=int, default=4)
    ap.add_argument("--demo-synthetic", action="store_true")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="out/nv_eval")
    a = ap.parse_args()
    dev = _common.pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    sc = Scene.load(a.scene, dev)
    rows = []
    if a.demo_synthetic:
        rng = np.random.default_rng(0)
        assert sc.capture_cams is not None
        cc = sc.capture_cams[:, :3, 3]
        P = sc.g.means.cpu().numpy()
        # distance of every Gaussian to the capture path (subsampled)
        d = np.min(np.linalg.norm(P[:, None, :2] - cc[None, ::4, :2], axis=-1), axis=1)
        # fake reconstruction quality: Gaussians far from where the camera went are noisier / missing
        jit = torch.tensor(rng.normal(0, 1, P.shape) * (0.01 + 0.04 * np.clip(d - 0.5, 0, None))[:, None], dtype=torch.float32, device=dev)
        keep = torch.tensor(rng.random(len(P)) > np.clip(0.15 * (d - 1.0), 0, 0.8), device=dev)
        recon = Gaussians(sc.g.means + jit, sc.g.quats, sc.g.log_scales, sc.g.opacity_logits, sc.g.sh_dc).subset(keep)
        rig = Rig.preset("front", 160, 120, float(sc.meta.get("scale", 1.0)))
        tr = sc.track
        for off in [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8]:
            for s0 in np.linspace(0, tr.length, 12, endpoint=False):
                (xy,), (h,) = tr.point_at([s0])
                p = xy + off * np.array([-np.sin(h), np.cos(h)])
                V, K = rig.viewmats_Ks(p[0], p[1], h, 0.0, dev)
                gt = render(sc.g, V, K, 160, 120, bg=sc.bg, backend=a.backend)[0][0]
                rr, _, al = render(recon, V, K, 160, 120, bg=sc.bg, backend=a.backend)
                c2w = np.linalg.inv(V[0].cpu().numpy())
                rows.append(dict(name=f"off{off:.2f}_s{s0:.1f}", dist_to_train_m=round(nearest_cam_dist(c2w, sc.capture_cams), 3),
                                 psnr=round(psnr(rr[0], gt), 2), ssim=round(ssim(rr[0], gt), 4), coverage=round(float(al.mean()), 4)))
    else:
        from align_scene import read_transforms
        names, c2w_all = read_transforms(a.transforms, a.dataparser)
        meta = json.load(open(a.transforms))
        T = np.array(sc.meta["T_world_from_ply"])
        s = np.cbrt(np.linalg.det(T[:3, :3]))
        frames = {os.path.basename(f["file_path"]): f for f in meta["frames"]}
        for name, M in zip(names, c2w_all):
            if a.only_tags and not any(name.startswith(t) for t in a.only_tags):
                continue
            f = frames[name]
            Wf, Hf = int(f.get("w", meta.get("w"))), int(f.get("h", meta.get("h")))
            fx, fy = float(f.get("fl_x", meta.get("fl_x"))), float(f.get("fl_y", meta.get("fl_y")))
            cx, cy = float(f.get("cx", meta.get("cx"))), float(f.get("cy", meta.get("cy")))
            ds = a.downscale
            W, H = Wf // ds, Hf // ds
            K = torch.tensor([[fx / ds, 0, cx / ds], [0, fy / ds, cy / ds], [0, 0, 1]], dtype=torch.float32, device=dev)
            Mw = T @ M
            Mw[:3, :3] /= s
            V = torch.tensor(np.linalg.inv(Mw), dtype=torch.float32, device=dev)
            img = Image.open(os.path.join(a.images, f["file_path"])).convert("RGB").resize((W, H), Image.BILINEAR)
            gt = torch.tensor(np.asarray(img), dtype=torch.float32, device=dev) / 255
            rr, _, al = render(sc.g, V, K, W, H, bg=sc.bg, backend=a.backend)
            rows.append(dict(name=name, dist_to_train_m=round(nearest_cam_dist(Mw, sc.capture_cams), 3), psnr=round(psnr(rr[0], gt), 2),
                             ssim=round(ssim(rr[0], gt), 4), coverage=round(float(al.mean()), 4)))
            if len(rows) <= 6:
                Image.fromarray((torch.cat([gt, rr[0]], 1).cpu().numpy() * 255).astype(np.uint8)).save(os.path.join(a.out, f"cmp_{name}.png"))
    with open(os.path.join(a.out, "novel_view_eval.csv"), "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    d = np.array([r["dist_to_train_m"] for r in rows])
    p = np.array([r["psnr"] for r in rows])
    bins = np.quantile(d, np.linspace(0, 1, 6))
    print("distance to nearest training camera (m) -> mean PSNR (dB)")
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d >= lo) & (d <= hi)
        if m.any():
            print(f"  {lo:5.2f}-{hi:5.2f}: {p[m].mean():6.2f}  (n={m.sum()})")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(5, 3.5))
        plt.scatter(d, p, s=10)
        plt.xlabel("distance to nearest training camera (m)")
        plt.ylabel("PSNR vs real image (dB)")
        plt.title("splat quality off the recorded path")
        plt.tight_layout()
        plt.savefig(os.path.join(a.out, "psnr_vs_distance.png"), dpi=120)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
