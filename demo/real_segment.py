#!/usr/bin/env python3
"""Video segment: real frames of an unseen drive, the splat at the same poses, and the steering on both.

  python demo/real_segment.py --pairs pairs --csv real/real_frame_test.csv --facts facts.json --out segment.mp4 [--still 0.6 still.png]

Curves are read from the csv written by scripts/real_frame_policy_test.py; nothing is recomputed or smoothed.
"""
import argparse, csv, json, os, subprocess, sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compose import CY, card, fade, font, text  # noqa: E402

W, H, FPS, AMB, GREY, MAX = 1920, 1080, 30, (255, 176, 64), (190, 194, 202), 25.0
PW, PH, PX, PY = 800, 600, 144, 150          # photo panels
GX, GY, GW, GH = 144, 816, 1632, 190         # graph


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("pairs", "csv", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--facts"); ap.add_argument("--hold", type=int, default=3, help="video frames per photo"); ap.add_argument("--tail", type=int, default=45); ap.add_argument("--still", nargs=2)
    a = ap.parse_args(); R = list(csv.DictReader(open(a.csv))); C = json.load(open(a.facts)).get("real", {}) if a.facts else {}
    ims = [Image.open(os.path.join(a.pairs, r["frame"].rsplit(".", 1)[0] + ".jpg")) for r in R]; n = len(R)
    S = {k: np.array([float(r["steer_" + k]) for r in R]) * MAX for k in ("expert", "render", "real")}; top = max(5.0, np.ceil(max(np.abs(v).max() for v in S.values()) / 5) * 5)
    x = GX + np.arange(n) / max(1, n - 1) * GW; y = lambda v: GY + GH / 2 - v / top * GH / 2; total = n * a.hold + a.tail

    def frame(i):
        k = min(n - 1, i // a.hold); im = Image.new("RGBA", (W, H), (11, 13, 17, 255)); al = fade(i, total, 12, 12); w = ims[k].width // 2
        text(im, (GX, 34), C.get("title", ""), 44, 680, a=al, shadow=False); text(im, (GX, 92), C.get("sub", ""), 25, 450, GREY, al, shadow=False)
        for j, (lab, col) in enumerate((("Real robot camera, a drive the model never saw", AMB), ("Splat render, same pose", CY))):
            X = PX + j * (PW + 32); im.paste(ims[k].crop((j * w, 0, j * w + w, ims[k].height)).resize((PW, PH), Image.LANCZOS), (X, PY)); card(im, [X + 14, PY + 14, X + 46 + font(24, 620).getlength(lab), PY + 58], 12, 190); text(im, (X + 30, PY + 22), lab, 24, 620, col, shadow=False)
        d = ImageDraw.Draw(im); d.line([(GX, y(0)), (GX + GW, y(0))], fill=(70, 74, 82), width=1)
        for v in (top, -top): text(im, (GX - 14, y(v)), f"{v:+.0f}°", 20, 450, GREY, anchor="rm", shadow=False)
        big = Image.new("RGBA", (W * 2, (GH + 60) * 2)); q = ImageDraw.Draw(big)
        for key, col, wd in (("expert", (150, 154, 162), 4), ("render", CY, 6), ("real", AMB, 6)):
            pts = [(float(x[m]) * 2, (float(y(S[key][m])) - GY + 30) * 2) for m in range(k + 1)]
            if len(pts) > 1: q.line(pts, fill=(*col, 255), width=wd, joint="curve")
            px, py = pts[-1]; q.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(*col, 255))
        im.alpha_composite(big.resize((W, GH + 60), Image.LANCZOS), (0, GY - 30)); X = GX
        for lab, col in (("steering on the real photo", AMB), ("steering on the render", CY), ("expert, true position", (150, 154, 162))): text(im, (X, 1032), lab, 23, 560, col, shadow=False); X += 370
        text(im, (GX + GW, 1032), C.get("stat", ""), 23, 620, a=al, anchor="ra", shadow=False)
        o = np.array(im.convert("RGB")); return (o * al).astype(np.uint8) if al < 1 else o
    if a.still: Image.fromarray(frame(int(float(a.still[0]) * (total - 1)))).save(a.still[1]); return
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    last, b = None, None
    for i in range(total):
        key = (min(n - 1, i // a.hold), fade(i, total, 12, 12))
        if key != last: b, last = frame(i).tobytes(), key
        ff.stdin.write(b)
    ff.stdin.close(); ff.wait(); print("SEGMENT_OK", total)


if __name__ == "__main__":
    main()
