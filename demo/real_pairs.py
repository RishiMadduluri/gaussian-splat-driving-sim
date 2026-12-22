#!/usr/bin/env python3
"""Real held-out photos next to the splat rendered from the same camera pose, for the video.

  python demo/real_pairs.py --scene scenes/pioneer --transforms scenes/pioneer/heldout.json --images data/undistorted/images --out pairs
"""
import argparse, json, os, sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import _common  # noqa: E402
from align_scene import read_transforms  # noqa: E402
from splatdrive import Scene, render  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("scene", "transforms", "images", "out"): ap.add_argument("--" + k, required=True)
    a = ap.parse_args(); dev = _common.pick_device("auto"); sc = Scene.load(a.scene, dev); m = json.load(open(a.transforms)); os.makedirs(a.out, exist_ok=True)
    t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=dev); K = [[m["fl_x"], 0, m["cx"]], [0, m["fl_y"], m["cy"]], [0, 0, 1]]
    for n, M in zip(*read_transforms(a.transforms)):
        c = render(sc.g, t(np.linalg.inv(M)), t(K), m["w"], m["h"], bg=(0, 0, 0), near=0.1)[0][0]; real = np.asarray(Image.open(os.path.join(a.images, n)).convert("RGB"))
        Image.fromarray(np.hstack([real, (c.clamp(0, 1) * 255).byte().cpu().numpy()])).save(os.path.join(a.out, n.rsplit(".", 1)[0] + ".jpg"), quality=95)
    print("PAIRS_OK", len(os.listdir(a.out)))


if __name__ == "__main__":
    main()
