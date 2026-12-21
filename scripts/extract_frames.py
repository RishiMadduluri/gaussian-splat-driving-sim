#!/usr/bin/env python3
"""Turn one or more phone/camera videos into a sharp, evenly spaced image set for COLMAP / splatting.

  python scripts/extract_frames.py --videos capture/pass_center.mov capture/pass_left.mov capture/pass_right.mov \
      --out data/hallway/images --fps 4 --max-side 1600

* Decodes with ffmpeg at a candidate rate (fps * oversample), then keeps the sharpest
  frame (variance of a Laplacian) in each window -> fewer blurry frames, which is
  the number-one cause of bad splats from walking video.
* File names carry the video tag (pass_left_00012.jpg) so later steps can hold out a
  whole pass for the novel-view test, or rebuild the route from one pass.
* Writes frames.json with the source video and timestamp of every kept frame.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image


def sharpness(path: str) -> float:
    g = np.asarray(Image.open(path).convert("L").resize((320, 240)), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=3.0, help="kept frames per second of video")
    ap.add_argument("--oversample", type=int, default=4, help="candidates per kept frame")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--min-sharpness-frac", type=float, default=0.25,
                    help="drop kept frames whose sharpness is below this fraction of the video's median")
    a = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found (mac: brew install ffmpeg; linux: apt install ffmpeg; conda: conda install ffmpeg)")
    os.makedirs(a.out, exist_ok=True)
    index = []
    for vid in a.videos:
        tag = os.path.splitext(os.path.basename(vid))[0].replace(" ", "_")
        with tempfile.TemporaryDirectory() as td:
            rate = a.fps * a.oversample
            vf = f"fps={rate},scale='if(gt(iw,ih),min({a.max_side},iw),-2)':'if(gt(iw,ih),-2,min({a.max_side},ih))'"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-i", vid, "-vf", vf, "-q:v", "2", os.path.join(td, "%06d.jpg")], check=True)
            cands = sorted(glob.glob(os.path.join(td, "*.jpg")))
            if not cands:
                print(f"warning: no frames decoded from {vid}")
                continue
            sh = np.array([sharpness(c) for c in cands])
            kept = []
            for w0 in range(0, len(cands), a.oversample):
                j = w0 + int(np.argmax(sh[w0:w0 + a.oversample]))
                kept.append(j)
            med = float(np.median(sh[kept]))
            n_drop = 0
            for k, j in enumerate(kept):
                if sh[j] < a.min_sharpness_frac * med:
                    n_drop += 1
                    continue
                name = f"{tag}_{k:05d}.jpg"
                shutil.copy(cands[j], os.path.join(a.out, name))
                index.append({"file": name, "video": vid, "tag": tag, "t_sec": round(j / rate, 3), "sharpness": round(float(sh[j]), 2)})
            print(f"{vid}: {len(cands)} candidates -> kept {len(kept) - n_drop} (dropped {n_drop} blurry)")
    json.dump(index, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "frames.json"), "w"), indent=1)
    print(f"{len(index)} images in {a.out}")


if __name__ == "__main__":
    main()
