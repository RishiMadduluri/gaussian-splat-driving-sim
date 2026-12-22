#!/usr/bin/env python3
"""Render the splat part of the demo on a CUDA GPU: colour, depth and light maps for the car.

  python demo/render_splat.py shots.json scenes/alameda out/ [--no-env]

shots.json is the file demo/blender_car.py reads. For frame i this writes
  rgb/00000.jpg    the scene at full resolution with view-dependent colour (all SH bands)
  depth/00000.npz  metres along the optical axis, half size, float16 (hides the car behind furniture)
  env/00000.hdr    360-degree view from the car's position, used to light and reflect in the car
The simulator drops view-dependent colour when it moves the splat into metres; here the cameras are
moved into the splat's own frame instead, so nothing is lost.
Per frame, optional "grow" (0..1) scales every splat for the point-cloud-to-photo reveal.
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from splatdrive.gaussians import load_ply  # noqa: E402


class Splat:
    def __init__(self, scene, device="cuda"):
        meta = json.load(open(os.path.join(scene, "scene.json")))
        T = np.array(meta["T_world_from_ply"]); self.m = float(np.cbrt(np.linalg.det(T[:3, :3])))
        self.R, self.t = T[:3, :3] / self.m, T[:3, 3]
        self.g = load_ply(os.path.join(scene, meta.get("ply", "scene.ply")), device=device); self.dev = device
        self.col = torch.cat([self.g.sh_dc[:, None], self.g.sh_rest], 1) if self.g.sh_rest is not None else self.g.sh_dc[:, None]
        self.q = self.g.quats / self.g.quats.norm(dim=1, keepdim=True); self.s, self.o = self.g.scales(), self.g.opacities()

    @torch.no_grad()
    def render(self, c2w, fy, W, H, near=0.03, grow=1.0, cut=None):
        """c2w: (N,4,4) OpenCV camera to world in metres. Returns rgb (N,H,W,3), depth in metres, alpha."""
        from gsplat import rasterization
        V = np.linalg.inv(np.asarray(c2w, dtype=np.float64)); P = np.tile(np.eye(4), (len(V), 1, 1))
        P[:, :3, :3] = V[:, :3, :3] @ self.R; P[:, :3, 3] = (V[:, :3, :3] @ self.t + V[:, :3, 3]) / self.m
        K = torch.tensor([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]], device=self.dev).float().expand(len(V), 3, 3)
        s, o = self.s, self.o
        if cut is not None:                    # remove everything above this height (the ceiling)
            if getattr(self, "z", None) is None: self.z = (self.g.means @ torch.tensor(self.R[2], dtype=torch.float32, device=self.dev)) * self.m + float(self.t[2])
            o = torch.where(self.z > cut, torch.zeros_like(o), o)
        if grow < 1:
            s = torch.minimum(s, torch.full_like(s, 0.0012 / self.m)) * (1 - grow) + s * grow
            o = self.o if grow > 0.5 else (self.o * 1.5).clamp(max=1)
        out, a, _ = rasterization(self.g.means, self.q, s, o, self.col, torch.tensor(P, dtype=torch.float32, device=self.dev), K, W, H,
                                  sh_degree=self.g.sh_degree(), near_plane=near / self.m, render_mode="RGB+ED")
        return out[..., :3].clamp(0, 1), out[..., 3] * self.m, a[..., 0]


FACES = np.array([[[0, -1, 0], [0, 0, -1], [1, 0, 0]], [[0, 1, 0], [0, 0, -1], [-1, 0, 0]], [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
                  [[-1, 0, 0], [0, 0, -1], [0, -1, 0]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]], float)  # rows: right, down, forward


def panorama(sp, pos, h=256, n=256):
    """Equirectangular radiance around `pos` in Blender's layout (image centre looks along +x... see below)."""
    c2w = np.tile(np.eye(4), (6, 1, 1)); c2w[:, :3, :3] = FACES.transpose(0, 2, 1); c2w[:, :3, 3] = pos
    f = sp.render(c2w, n / 2 / np.tan(np.radians(46)), n, n)[0].cpu().numpy()
    v, u = np.meshgrid((np.arange(h) + .5) / h, (np.arange(2 * h) + .5) / (2 * h), indexing="ij")
    el, az = np.pi * (0.5 - v), 2 * np.pi * (0.5 - u)      # Blender: u = 0.5 looks along +x, u grows clockwise from above
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    k = np.argmax(np.einsum("fj,hwj->hwf", FACES[:, 2], d), -1); B = FACES[k]
    c = np.einsum("hwij,hwj->hwi", B, d); r = n / 2 / np.tan(np.radians(46))
    x, y = (np.clip(c[..., i] / c[..., 2] * r + n / 2, 0, n - 1).astype(int) for i in (0, 1))
    lin = f[k, y, x] ** 2.2; lum = lin.mean(-1, keepdims=True)
    return (lin * (1 + 5 * np.clip((lum - 0.65) / 0.35, 0, 1) ** 2)).astype(np.float32)   # photos clip at windows: restore some headroom


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shots"); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--no-env", action="store_true")
    ap.add_argument("--range", type=int, nargs=2)
    a = ap.parse_args()
    import cv2
    S = json.load(open(a.shots)); W, H = S["width"], S["height"]; sp = Splat(a.scene); F = S["frames"]
    for d in ("rgb", "depth", "env"): os.makedirs(os.path.join(a.out, d), exist_ok=True)
    pool = ThreadPoolExecutor(8); jobs = []
    for i in range(*(a.range or (0, len(F)))):
        f = F[i]; rgb, dep, al = sp.render([f["c2w"]], f["fy"], W, H, grow=f.get("grow", 1.0), cut=f.get("cut"))
        im = (rgb[0] * 255 + .5).byte().cpu().numpy()[..., ::-1].copy()
        z = torch.where(al[0] > .5, dep[0], torch.full_like(dep[0], 100.0))[::2, ::2].cpu().numpy().astype(np.float16)
        jobs.append(pool.submit(cv2.imwrite, f"{a.out}/rgb/{i:05d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 96]))
        jobs.append(pool.submit(np.savez_compressed, f"{a.out}/depth/{i:05d}.npz", z=z))
        if not a.no_env and f.get("car"):
            x, y, _ = f["car"]
            jobs.append(pool.submit(cv2.imwrite, f"{a.out}/env/{i:05d}.hdr", panorama(sp, [x, y, 0.25])[..., ::-1].copy()))
        if i % 100 == 0: print(i, len(F), flush=True)
    [j.result() for j in jobs]; print("RENDER_OK")


if __name__ == "__main__":
    main()
