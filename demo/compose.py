#!/usr/bin/env python3
"""Join the splat frames, the car and the overlays into the demo video.

  python demo/compose.py --dir demo_out --rec rec/nominal.npz --scene scenes/alameda --out results/demo/demo.mp4 [--only lap --every 30]

--dir holds shots.json, rgb/ and depth/ (render_splat.py) and car/ (blender_car.py). The car is hidden wherever
the splat is nearer than the car. The ribbon on the floor is the policy's own steering command at that moment,
drawn as the arc the front wheels would follow. The insets are the exact images the policy was given.
Copy and numbers come from --facts (json), so nothing on screen is typed into this file.
"""
import argparse, functools, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from splatdrive.track import Track  # noqa: E402

CY, WHITE, WB, MAX_STEER = (56, 214, 255), (255, 255, 255), 0.26, np.radians(25)
G = {}


@functools.lru_cache(None)
def font(size, w=500):
    f = ImageFont.truetype(os.path.join(ROOT, "demo/fonts/Inter.ttf"), size); f.set_variation_by_axes([min(32, max(14, size)), w]); return f


def load_car(i):
    p = f"{G['dir']}/car/{i:05d}.exr"
    if not os.path.exists(p): return None
    import OpenEXR
    ch = {q.header["name"]: q.channels for q in OpenEXR.File(p).parts}
    c = [v for k, v in ch.items() if k.endswith("Combined")][0]; z = [v for k, v in ch.items() if k.endswith("Depth")][0]
    return next(iter(c.values())).pixels.astype(np.float32), next(iter(z.values())).pixels.astype(np.float32)


def project(f, P):
    M = np.array(f["c2w"]); q = (np.asarray(P) - M[:3, 3]) @ M[:3, :3]; z = q[:, 2]; k = f["fy"] / np.maximum(z, 1e-3)
    return np.c_[q[:, 0] * k + G["W"] / 2, q[:, 1] * k + G["H"] / 2], z


def floor_mask(f, dep):
    """1 where the floor (z=0) is what this pixel shows, 0 where something stands in front of it."""
    H, W = G["H"] // 2, G["W"] // 2; M = np.array(f["c2w"]); x, y = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    d = np.stack([(x - W / 2) / (f["fy"] / 2), (y - H / 2) / (f["fy"] / 2), np.ones_like(x)], -1) @ M[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"): t = np.where(d[..., 2] < -1e-4, -M[2, 3] / d[..., 2], 1e6)
    return cv2.resize(cv2.GaussianBlur((dep > t - 0.07 - 0.03 * t).astype(np.float32), (0, 0), 1.2), (G["W"], G["H"]))


def poly_layer(polys):
    m = np.zeros((G["H"], G["W"]), np.float32)
    for p, a in polys:
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], float(a))
    return cv2.GaussianBlur(m, (0, 0), 1.0)


def ribbon(f, steer_cmd, length=1.25, half=0.045):
    x, y, h = f["car"]; k = np.tan(steer_cmd * MAX_STEER) / WB; s = np.linspace(0.40, length, 26)
    X, Y = (np.sin(k * s) / k, (1 - np.cos(k * s)) / k) if abs(k) > 1e-4 else (s, 0 * s)
    a = k * s; L, R = (np.c_[X - sg * half * np.sin(a), Y + sg * half * np.cos(a)] for sg in (1, -1))
    rot = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]]); out = []
    w = lambda p: np.c_[p @ rot.T + [x, y], np.full(len(p), 0.004)]
    (pl, zl), (pr, zr) = project(f, w(L)), project(f, w(R))
    for i in range(len(s) - 1):
        if min(zl[i], zl[i + 1], zr[i], zr[i + 1]) > 0.05: out.append((np.array([pl[i], pl[i + 1], pr[i + 1], pr[i]]), 0.85 * (1 - i / len(s)) ** 0.8))
    return poly_layer(out)


def scene_frame(i):
    """Splat + ribbon + car with shadow, occluded by whatever stands in front."""
    f = G["S"]["frames"][i]; bg = cv2.imread(f"{G['dir']}/rgb/{i:05d}.jpg")[..., ::-1].astype(np.float32) / 255
    if f.get("car") is None: return bg
    dep = np.load(f"{G['dir']}/depth/{i:05d}.npz")["z"].astype(np.float32); fl = floor_mask(f, dep)
    if f["shot"] == "lap":
        m = (ribbon(f, float(np.interp(f["t"], G["t"], G["rec"]["act_steer"]))) * fl)[..., None]; bg = bg * (1 - .72 * m) + np.array(CY) / 255 * .72 * m + .10 * m
    if f["shot"] == "top": bg = trail(f, bg)
    car = load_car(i)
    if car is None: return bg
    c, z = car; D = cv2.resize(dep, (G["W"], G["H"]), interpolation=cv2.INTER_LINEAR); solid = z < 50
    vis = np.where(solid, cv2.GaussianBlur((D > z - 0.10).astype(np.float32), (0, 0), 1.0), fl)[..., None]
    lin = bg ** 2.2 * (1 - c[..., 3:] * vis) + c[..., :3] * vis
    return np.clip(lin, 0, 1) ** (1 / 2.2)


def trail(f, bg):
    r = G["rec"]; k = G["t"] <= f["t"]; P = np.c_[r["x"], r["y"], np.full(len(r["x"]), .01)]; ov = np.zeros((G["H"], G["W"]), np.float32)
    e = [project(f, np.c_[q, np.full(len(q), .01)])[0] for q in G["track"].edges()]
    for q in e: cv2.polylines(ov, [np.round(np.vstack([q, q[:1]])).astype(int)], False, .45, 2, cv2.LINE_AA)
    bg = bg * (1 - ov[..., None]) + ov[..., None]
    if k.sum() > 1:
        t = np.zeros((G["H"], G["W"]), np.float32); cv2.polylines(t, [np.round(project(f, P[k])[0]).astype(int)], False, 1.0, 7, cv2.LINE_AA)
        glow = np.clip(cv2.GaussianBlur(t, (0, 0), 9) * .9, 0, 1)[..., None]; c = np.array(CY) / 255
        bg = bg * (1 - .5 * glow) + c * .5 * glow; bg = bg * (1 - .95 * t[..., None]) + c * .95 * t[..., None]
    return bg


def card(im, box, r=18, a=150):
    ov = Image.new("RGBA", im.size); ImageDraw.Draw(ov).rounded_rectangle(box, r, fill=(10, 12, 16, a)); im.alpha_composite(ov)


def text(im, xy, s, size, w=500, fill=WHITE, a=1.0, anchor="la", shadow=True):
    if a <= 0.01: return
    ov = Image.new("RGBA", im.size); d = ImageDraw.Draw(ov); f = font(size, w)
    if shadow:
        d.text((xy[0], xy[1] + 1), s, font=f, fill=(0, 0, 0, int(190 * a)), anchor=anchor); ov = Image.fromarray(cv2.GaussianBlur(np.array(ov), (0, 0), 7)); d = ImageDraw.Draw(ov)
    d.text(xy, s, font=f, fill=(*fill, int(255 * a)), anchor=anchor); im.alpha_composite(ov)


def inset(im, arr, xy, wh, label, r=14):
    t = Image.fromarray(arr).resize(wh, Image.BICUBIC).convert("RGBA"); m = Image.new("L", (wh[0] * 2, wh[1] * 2)); ImageDraw.Draw(m).rounded_rectangle([0, 0, 2 * wh[0] - 1, 2 * wh[1] - 1], 2 * r, fill=255)
    im.paste(t, xy, m.resize(wh, Image.LANCZOS)); ImageDraw.Draw(im).rounded_rectangle([xy[0], xy[1], xy[0] + wh[0] - 1, xy[1] + wh[1] - 1], r, outline=(255, 255, 255, 110), width=2)
    text(im, (xy[0] + 12, xy[1] + 9), label, 19, 600)


def fade(i, n, up=12, down=12): return float(np.clip(min((i + 1) / up, (n - i) / down), 0, 1))


def hud(im, f):
    r, t = G["rec"], f["t"]; k = int(np.clip(np.searchsorted(G["t"], t, "right") - 1, 0, len(G["t"]) - 1)); g = r["img"][k]; w, h, y = 300, 225, G["H"] - 225 - 48
    names = [c["name"] for c in G["S"]["rig"]]; order = [names.index(n) for n in ("left", "front", "right") if n in names]
    for j, c in enumerate(order): inset(im, g[c], (48 + j * (w + 14), y), (w, h), names[c])
    text(im, (48, y - 34), "What the policy sees, and all it sees", 24, 560)
    x0, y0, R = G["W"] - 210, G["H"] - 150, 92; st = float(np.interp(t, G["t"], r["act_steer"])); v = float(np.interp(t, G["t"], r["v"]))
    ov = Image.new("RGBA", (440, 440)); d = ImageDraw.Draw(ov); b = [220 - 2 * R, 220 - 2 * R, 220 + 2 * R, 220 + 2 * R]
    d.arc(b, 210, 330, fill=(255, 255, 255, 90), width=14); a = 270 - st * 60; d.arc(b, min(a, 270), max(a, 270) + .1, fill=(*CY, 255), width=14)
    im.alpha_composite(ov.resize((220, 220), Image.LANCZOS), (x0 - 110, y0 - 110)); text(im, (x0, y0 - 8), f"{v:.1f}", 58, 650, anchor="mm"); text(im, (x0, y0 + 36), "m/s", 22, 500, anchor="mm")


def overlay(i, img):
    f = G["S"]["frames"][i]; im = Image.fromarray((np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)).convert("RGBA"); C = G["facts"].get(f["shot"], {}); a = fade(f["i"], f["n"], 15, 12); W, H = im.size
    if f["shot"] == "reveal":
        a = float(np.clip(min((f["i"] - 14) / 18, (f["n"] - f["i"]) / 12), 0, 1))
        text(im, (96, H - 236), C.get("title", ""), 76, 700, a=a); text(im, (98, H - 136), C.get("sub", ""), 34, 450, a=a)
    elif f["shot"] == "lap": text(im, (48, 44), C.get("title", ""), 38, 650, a=a); text(im, (48, 96), C.get("sub", ""), 25, 450, a=a); hud(im, f)
    elif f["shot"] == "top":        # the unfilmed corner of the house is empty: darken it and put the numbers there
        x, y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H)); m = np.clip(1.35 - np.hypot((x - 1.0) / 0.50, (y - 0.95) / 0.72), 0, 1); m = m * m * (3 - 2 * m)
        ov = np.zeros((H, W, 4), np.uint8); ov[..., :3] = (9, 11, 15); ov[..., 3] = (m * 245).astype(np.uint8); im.alpha_composite(Image.fromarray(ov)); X, Y = W - 640, H - 474
        text(im, (X, Y), C.get("title", ""), 46, 680, a=a)
        for j, s in enumerate(C.get("rows", [])): text(im, (X, Y + 82 + 108 * j), s[0], 52, 680, fill=CY, a=a); text(im, (X, Y + 142 + 108 * j), s[1], 25, 450, a=a)
    else: text(im, (72, H - 170), C.get("title", ""), 52, 680, a=a); text(im, (74, H - 100), C.get("sub", ""), 28, 450, a=a)
    o = np.array(im.convert("RGB"))
    if i < 12: o = (o * (i / 12)).astype(np.uint8)
    return o


def init(a):
    r = dict(np.load(a.rec)); S = json.load(open(f"{a.dir}/shots.json"))
    G.update(dir=a.dir, S=S, W=S["width"], H=S["height"], rec=r, t=np.arange(len(r["x"])) * float(r["dt"]), track=Track.load(f"{a.scene}/track.json"), facts=json.load(open(a.facts)) if a.facts else {})
    cv2.setNumThreads(1)


def one(i): return overlay(i, scene_frame(i))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True); ap.add_argument("--rec", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--facts"); ap.add_argument("--only"); ap.add_argument("--every", type=int, default=1); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(); init(a); ids = [i for i, f in enumerate(G["S"]["frames"]) if a.only in (None, f["shot"])][:: a.every]; W, H = G["W"], G["H"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.out.endswith(".png"):      # contact sheet for checking
        fr = [cv2.resize(one(i), (W // 2, H // 2), interpolation=cv2.INTER_AREA) for i in ids]; fr += [np.zeros_like(fr[0])] * (len(fr) % 2)
        Image.fromarray(np.vstack([np.hstack(fr[k:k + 2]) for k in range(0, len(fr), 2)])).save(a.out); return
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(G["S"]["fps"]), "-i", "-",
                           "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    with ProcessPoolExecutor(a.jobs, initializer=init, initargs=(a,)) as ex:
        for o in ex.map(one, ids, chunksize=4): ff.stdin.write(o.tobytes())
    ff.stdin.close(); ff.wait(); print("COMPOSE_OK", len(ids), a.out)


if __name__ == "__main__":
    main()
