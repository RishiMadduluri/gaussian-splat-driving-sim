#!/usr/bin/env python3
"""Print what this machine can do: torch/CUDA/MPS, gsplat, ffmpeg, COLMAP, nerfstudio, and a render benchmark."""
import shutil
import subprocess
import time

import _common  # noqa: F401
import torch

from splatdrive import Rig, has_gsplat, render
from splatdrive.scene_synth import make_scene

print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      f"({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB)" if torch.cuda.is_available() else "",
      "| mps", getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())
print("gsplat usable:", has_gsplat())
for tool in ["ffmpeg", "colmap", "glomap", "ns-train", "brush"]:
    print(f"{tool:9s}", shutil.which(tool) or "-")
dev = _common.pick_device()
g, tr = make_scene(1.0, density=0.5)
g = g.to(dev)
(xy,), (h,) = tr.point_at([3.0])
for res in [(96, 72), (320, 240)]:
    rig = Rig.preset("3cam", *res)
    V, K = rig.viewmats_Ks(xy[0], xy[1], h, device=dev)
    for backend in (["gsplat"] if has_gsplat() and dev == "cuda" else []) + ["torch"]:
        render(g, V, K, *res, backend=backend)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        n = 20 if backend == "gsplat" else 3
        for _ in range(n):
            render(g, V, K, *res, backend=backend)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t) / n
        print(f"render 3 cams @ {res[0]}x{res[1]} on {dev}/{backend}: {dt*1000:.0f} ms per rig frame ({1/dt:.1f} rig-frames/s), {len(g):,} Gaussians")
