#!/usr/bin/env python3
"""End card, final cut and README preview.

  python demo/finish.py --main main.mp4 --real segment.mp4 --facts facts.json --out results/demo_house

facts.json["end"]: {"title", "rows": [[number, label], ...], "credits": [lines]}. Every number there comes from a results file.
Writes demo.mp4 (all parts), demo_preview.gif (short loop) and hero.png.
"""
import argparse, json, os, subprocess, sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compose import CY, text  # noqa: E402

W, H, GREY = 1920, 1080, (176, 181, 190)


def card(C):
    im = Image.new("RGBA", (W, H), (11, 13, 17, 255)); text(im, (144, 120), C["title"], 64, 700, shadow=False); y = 290
    for num, lab in C["rows"]:
        text(im, (144, y), num, 62, 680, CY, shadow=False); text(im, (640, y + 20), lab, 32, 450, shadow=False); y += 118
    y = H - 60 - 34 * len(C["credits"])
    for c in C["credits"]: text(im, (144, y), c, 21, 450, GREY, shadow=False); y += 34
    return im.convert("RGB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("main", "real", "facts", "out"): ap.add_argument("--" + k, required=k != "real")
    ap.add_argument("--gif", type=float, nargs=2, default=[5.2, 8.0], help="start and length of the preview, seconds"); ap.add_argument("--still", type=float, default=7.0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); o = lambda n: os.path.join(a.out, n); run = lambda *c: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, c)], check=True)
    card(json.load(open(a.facts))["end"]).save(o("end.png")); enc = ["-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", "-r", "30"]
    run("-loop", 1, "-t", 5.5, "-i", o("end.png"), "-vf", "fade=in:0:15,fade=out:st=5:d=0.5", *enc, o("end.mp4")); parts = [p for p in (a.main, a.real, o("end.mp4")) if p]
    ins = [x for p in parts for x in ("-i", p)]; run(*ins, "-filter_complex", "".join(f"[{i}:v]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1[v]", "-map", "[v]", "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", o("demo.mp4"))
    run("-ss", a.gif[0], "-t", a.gif[1], "-i", a.main, "-vf", "fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", o("demo_preview.gif"))
    run("-ss", a.still, "-i", a.main, "-frames:v", 1, o("hero.png")); [os.remove(o(f)) for f in ("end.png", "end.mp4")]
    print({f: f"{os.path.getsize(o(f)) / 1e6:.1f} MB" for f in ("demo.mp4", "demo_preview.gif", "hero.png")})


if __name__ == "__main__":
    main()
