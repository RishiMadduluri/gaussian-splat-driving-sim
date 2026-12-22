#!/usr/bin/env python3
"""Demo video in the style of streaming-reconstruction project pages, for a real place or a circuit.

  python demo/stream_demo.py plan    --cfg demo/stream_house.json --dir out/st_house      # cameras -> shots.json
  python demo/stream_demo.py render  --cfg demo/stream_house.json --dir out/st_house      # CUDA: splat, depth, insets
  modal run cloud/modal_blender.py --job st_house                                         # the car
  python demo/stream_demo.py compose --cfg demo/stream_house.json --dir out/st_house --out main.mp4   # CPU

Charcoal background; the place appears as points behind the capture camera, the points grow into splats, the view
drops in behind the car, and the recorded lap plays with a map and the car's own camera top right. The streaming is a
visualisation: the splat was trained on all photos at once. The lap is the recorded one, not driven again.
All words and numbers come from the --cfg file.
"""
import argparse, json, math, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "demo")]
from make_shots import Lap, look  # noqa: E402
from splatdrive.track import Track  # noqa: E402

W, H, FPS, IW, IH = 1920, 1080, 30, 450, 253
BG, TEAL, ORANGE, FG, DIM = (40, 41, 43), (70, 214, 205), (255, 146, 40), (238, 238, 240), (205, 207, 212)
ease = lambda u: .5 - .5 * np.cos(np.pi * np.clip(u, 0, 1))
foc = lambda deg, h=H: h / 2 / math.tan(math.radians(deg) / 2)


def capture(cfg):
    if cfg.get("capture"): c = np.load(os.path.join(ROOT, cfg["scene_dir"], "capture_cams.npy")); a, b = cfg["capture"]; return c[a:b]
    tr = Track.load(os.path.join(ROOT, cfg["scene_dir"], "track.json")); s = np.linspace(0, tr.length * cfg.get("capture_share", 1.0), 240); (p, h) = tr.point_at(s % tr.length)
    return np.array([look([*q, .35], [q[0] + math.cos(a), q[1] + math.sin(a), .22]) for q, a in zip(p, h)])


def overview(cfg, tr, ang):
    c = (tr.xy.min(0) + tr.xy.max(0)) / 2; e = np.ptp(tr.xy, axis=0).max(); r, z = cfg.get("overview", [.62, .72]); a = math.radians(cfg.get("overview_deg", -90)) + ang
    return np.r_[c + r * e * np.array([math.cos(a), math.sin(a)]), z * e], np.r_[c, 0.0]


def plan(cfg, d):
    tr = Track.load(os.path.join(ROOT, cfg["scene_dir"], "track.json")); lap = Lap(cfg["rec"]); F = []; os.makedirs(d, exist_ok=True); parts = cfg["parts"]; fv = cfg.get("fov", 60)
    def add(shot, n, f): F.extend(dict(shot=shot, i=i, n=n, **f(i)) for i in range(n))
    if "stream" in parts:
        n = int(parts["stream"] * FPS); C = capture(cfg); q = (len(C) - 1) * ease(np.linspace(0, 1, n)) ** 1.0; P = gaussian_filter1d(C[:, :3, 3], 4, axis=0, mode="nearest"); D = gaussian_filter1d(C[:, :3, 2], cfg.get("turn_smooth", 9), axis=0, mode="nearest")
        p = np.c_[[np.interp(q, np.arange(len(C)), P[:, k]) for k in range(3)]].T; h = np.c_[[np.interp(q, np.arange(len(C)), D[:, k]) for k in range(2)]].T; h /= np.linalg.norm(h, axis=1, keepdims=True)
        b, u, a = cfg.get("follow", [1.5, .75, 1.6]); eye = gaussian_filter1d(np.c_[p[:, :2] - b * h, p[:, 2] + u], 10, axis=0, mode="nearest"); tgt = gaussian_filter1d(np.c_[p[:, :2] + a * h, p[:, 2] * .45], 10, axis=0, mode="nearest")
        add("stream", n, lambda i: dict(c2w=look(eye[i], tgt[i]).tolist(), fy=foc(68), f=float(q[i]), cap=p[i].tolist())); e0, t0, f0 = eye[-1], tgt[-1], 68
    if "morph" in parts:
        n = int(parts["morph"] * FPS)
        def g(i):
            u = ease(i / (.85 * n)); e, t = overview(cfg, tr, .30 * i / n); return dict(c2w=look((1 - u) * e0 + u * e, (1 - u) * t0 + u * t).tolist(), fy=foc((1 - u) * f0 + u * 50), f=1e6, grow=float(ease((i / n - .15) / .7)))
        add("morph", n, g)
    L = json.load(open(cfg["lap_frames"]))["frames"] if cfg.get("lap_frames") else None
    if L: lapf = [f for f in L if f["shot"] == "lap"]
    else:
        ta, tb = cfg.get("window", [0, lap.T]); t = np.arange(ta, min(tb, lap.T), 1 / FPS); b, u, a = cfg.get("chase", [1.2, .85, .7])
        eye = gaussian_filter1d([[*lap.along(x, -b), u] for x in t], 7, axis=0, mode="nearest"); tgt = gaussian_filter1d([[*lap.along(x, a), .06] for x in t], 7, axis=0, mode="nearest"); lapf = [dict(c2w=look(e, q).tolist(), fy=foc(58), t=float(x)) for e, q, x in zip(eye, tgt, t)]
        for f in lapf: c, st, ro = lap.car(f["t"]); f.update(car=c, steer=st, roll=ro)
    if "drop" in parts:
        n = int(parts["drop"] * FPS); M = np.array(lapf[0]["c2w"]); e1 = M[:3, 3]; t1 = e1 + M[:3, 2] * (e1[2] - .06) / max(-M[2, 2], .05); e0, t0 = overview(cfg, tr, .30); fe = 2 * math.degrees(math.atan(H / 2 / lapf[0]["fy"])); c, st, ro = lap.car(lapf[0]["t"])
        add("drop", n, lambda i: (lambda u: dict(c2w=look(e0 + (e1 - e0) * np.r_[(v := float(ease(u / .62))), v, float(ease((u - .22) / .78))], t0 + (t1 - t0) * v).tolist(), fy=foc(50 + (fe - 50) * float(ease(u))), car=c, steer=st, roll=ro, t=lapf[0]["t"]))((i + 1) / n))
    for i, f in enumerate(lapf): F.append({**f, "shot": "lap", "i": i, "n": len(lapf), **({"src": L.index(f)} if L else {})})
    if "outro" in parts:
        n = int(parts["outro"] * FPS); M = np.array(lapf[-1]["c2w"]); e0 = M[:3, 3]; t0 = e0 + M[:3, 2] * (e0[2] - .06) / max(-M[2, 2], .05)
        def g(i): w = i / (.46 * n); u = float(ease((w - .30) / .70)); up = float(ease(w / .80)); e, t = overview(cfg, tr, .30 + .22 * i / n); return dict(c2w=look(e0 + (e - e0) * np.r_[u, u, up], t0 + (t - t0) * u).tolist(), fy=foc((1 - u) * 58 + u * 50), t=float(lapf[-1]["t"] + (lap.T - lapf[-1]["t"]) * ease((i / n - .10) / .5)))
        add("outro", n, g)
    rig = json.load(open(os.path.join(ROOT, "scenes/alameda/rig.json")))["cameras"]; json.dump(dict(width=W, height=H, samples=cfg.get("samples", 72), fps=FPS, rig=rig, frames=F), open(f"{d}/shots.json", "w"))
    names = [f["shot"] for f in F]; print(len(F), "frames", {k: names.count(k) for k in dict.fromkeys(names)}, "car frames to render", sum("car" in f and "src" not in f for f in F))


def map_cam(cfg, tr):
    c = (tr.xy.min(0) + tr.xy.max(0)) / 2; e = np.ptp(tr.xy, axis=0) + cfg.get("map_margin", 1.6); tall = e[1] > e[0]; up = (1, 0, 0) if tall else (0, 1, 0); hh = max(min(e), max(e) * IH / IW) / 2
    return look([*c, hh / math.tan(math.radians(20))], [*c, 0], up), foc(40, 2 * IH)


def render(cfg, d, every):
    import torch
    from gsplat import rasterization
    from render_splat import Splat, panorama
    sp = Splat(cfg["splat_dir"]); dev = sp.dev; tr = Track.load(os.path.join(ROOT, cfg["scene_dir"], "track.json")); S = json.load(open(f"{d}/shots.json")); F = S["frames"]; bg = torch.tensor(BG, device=dev) / 255
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev); X = (sp.g.means @ T(sp.R).T) * sp.m + T(sp.t); near = cKDTree(tr.xy).query(X[:, :2].cpu().numpy(), workers=-1)[0]; isl = cfg.get("island", 3.4)
    fadeo = T(np.clip((isl - near) / (.3 * isl), 0, 1)); keep = (fadeo > 0) & (X[:, 2] > -.5) & (X[:, 2] < cfg.get("top", 5.0)); ix = keep.nonzero()[:, 0]; X = X[ix]; o0 = (sp.o[ix] * fadeo[ix]).clamp(1e-4, 1); s0, q0, m0, c0 = sp.s[ix], sp.q[ix], sp.g.means[ix], sp.col[ix]; print("splats shown", len(ix), flush=True)
    seen = torch.full((len(ix),), 1e9, device=dev)
    if "stream" in cfg["parts"]:
        t = math.tan(math.radians(cfg.get("seen_fov", 80)) / 2)
        for i, M in enumerate(capture(cfg)):
            P = (X - T(M[:3, 3])) @ T(M[:3, :3]); z = P[:, 2]; r = P.norm(dim=1); v = ((z > .05) & (r < cfg.get("seen_far", 4.0)) & (P[:, 0].abs() < t * z) & (P[:, 1].abs() < .8 * t * z)) | (r < .5); seen[v & (seen > 1e8)] = i + .9 * torch.rand(1, device=dev)
    pt = cfg.get("point", .0042) / sp.m * (.7 + .6 * torch.rand(len(ix), 1, device=dev)); lo = torch.minimum(s0, pt.expand_as(s0))

    def shot(M, fy, w, h, s, o, clip=.03):
        V = np.linalg.inv(np.asarray(M, float)); P = np.eye(4); P[:3, :3] = V[:3, :3] @ sp.R; P[:3, 3] = (V[:3, :3] @ sp.t + V[:3, 3]) / sp.m; k = (o > .004).nonzero()[:, 0]
        if not len(k): return bg.expand(h, w, 3), torch.full((h, w), 100., device=dev), torch.zeros(h, w, device=dev)
        out, a, _ = rasterization(m0[k], q0[k], s[k], o[k], c0[k], T(P)[None], T([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])[None], w, h, sh_degree=sp.g.sh_degree(), near_plane=clip / sp.m, render_mode="RGB+ED")
        return (out[0, ..., :3] + (1 - a[0]) * bg).clamp(0, 1), out[0, ..., 3] * sp.m, a[0, ..., 0]
    for x in ("rgb", "depth", "env", "map", "live"): os.makedirs(f"{d}/{x}", exist_ok=True)
    pool, jobs = ThreadPoolExecutor(8), []; u8 = lambda x: (x * 255 + .5).byte().cpu().numpy()[..., ::-1].copy(); Mm, fm = map_cam(cfg, tr); cut = cfg.get("cut"); C = capture(cfg) if "stream" in cfg["parts"] else []; photos = cfg.get("photos"); names = [l.strip() for l in open(cfg["photo_names"])] if photos else []
    front = [c for c in S["rig"] if c["name"] == "front"][0]; hgt = lambda o, c: o if c is None else torch.where(X[:, 2] > c, torch.zeros_like(o), o); save = lambda p, im, q=95: jobs.append(pool.submit(cv2.imwrite, p, im, [cv2.IMWRITE_JPEG_QUALITY, q]))
    save(f"{d}/map/full.jpg", u8(shot(Mm, fm, 2 * IW, 2 * IH, s0, hgt(o0, cut))[0]))
    for i in range(0, len(F), every):
        f = F[i]; M = np.array(f["c2w"]); s, o, c = s0, o0, None; sh = f["shot"]
        if sh in ("stream", "morph"):
            g = f.get("grow", 0.0); age = (f["f"] + 5 - seen).clamp(-1, 1e3); known = seen < 1e8; o = torch.where(known, (age / 7).clamp(0, 1) * ((1 - g) * .96 + g * o0) * (o0 > .12 + 0 * o0).float().lerp(torch.ones_like(o0), g), o0 * g); s = lo * (1 - g) + s0 * g
            c = cfg.get("stream_cut") if sh == "stream" else cut
        elif sh == "drop" and cut: u = (f["i"] + 1) / f["n"]; c = cut if u < .80 else (cut + (3.2 - cut) * (u - .80) / .20)
        elif sh == "outro" and cut: c = cut if f["i"] > .12 * f["n"] else 3.2 - (3.2 - cut) * f["i"] / (.12 * f["n"])
        if "src" not in f:
            clip = .55 if sh == "stream" else .5 if sh in ("drop", "outro") and M[2, 3] > 1.3 else .03; rgb, z, a = shot(M, f["fy"], W, H, s, hgt(o, c), clip); save(f"{d}/rgb/{i:05d}.jpg", u8(rgb), 96)
            jobs.append(pool.submit(np.savez_compressed, f"{d}/depth/{i:05d}.npz", z=torch.where(a > .5, z, torch.full_like(z, 100.))[::2, ::2].cpu().numpy().astype(np.float16)))
            if f.get("car"): jobs.append(pool.submit(cv2.imwrite, f"{d}/env/{i:05d}.hdr", panorama(sp, [*f["car"][:2], .25])[..., ::-1].copy()))
        if sh in ("stream", "morph"): save(f"{d}/map/{i:05d}.jpg", u8(shot(Mm, fm, 2 * IW, 2 * IH, torch.maximum(s, torch.minimum(s0, 2.2 * lo)), hgt(o, cut))[0]))
        if sh == "stream":
            k = int(f["f"]); p = f"{photos}/{names[k]}" if photos else ""; im = cv2.imread(p) if p else None
            if photos and im is None: raise SystemExit(f"photo missing: {p}")
            if im is None: im = (sp.render([C[k]], foc(62, 2 * IH), 2 * IW, 2 * IH)[0][0] * 255).byte().cpu().numpy()[..., ::-1]
            k = min(im.shape[1] / IW, im.shape[0] / IH); y0 = int(im.shape[0] - k * IH) // 2; x0 = int(im.shape[1] - k * IW) // 2; save(f"{d}/live/{i:05d}.jpg", cv2.resize(im[y0:y0 + int(k * IH), x0:x0 + int(k * IW)], (2 * IW, 2 * IH), interpolation=cv2.INTER_AREA))
        if sh in ("drop", "lap"):
            x, y, h = f["car"]; p = np.array([x + front["x"] * math.cos(h), y + front["x"] * math.sin(h), front["z"]]); t = math.tan(math.radians(front["pitch_deg"])); save(f"{d}/live/{i:05d}.jpg", (sp.render([look(p, p + [math.cos(h), math.sin(h), -t])], IW / math.tan(math.radians(front["hfov_deg"]) / 2), 2 * IW, 2 * IH)[0][0] * 255).byte().cpu().numpy()[..., ::-1].copy())
        if i % 90 == 0: print("RENDER", i, len(F), flush=True)
    [j.result() for j in jobs]; print("RENDER_OK")


Z = {}


def init(cfg, d):
    import compose as C
    S = json.load(open(f"{d}/shots.json")); r = {k: v for k, v in np.load(cfg["rec"]).items() if k != "img"}; tr = Track.load(os.path.join(ROOT, cfg["scene_dir"], "track.json")); cv2.setNumThreads(1); C.G.update(dir=d, S=S, W=W, H=H, rec=r)
    Mm, fm = map_cam(cfg, tr); a = np.zeros((H, 1), np.float32); a[:230, 0] = np.linspace(1, 0, 230) ** 1.5 * 135; a[H - 190:, 0] = np.linspace(0, 1, 190) ** 1.5 * 140; band = np.zeros((H, W, 4), np.uint8); band[..., :3] = BG; band[..., 3] = np.repeat(a, W, 1)
    Z.update(C=C, cfg=cfg, d=d, F=S["frames"], r=r, t=np.arange(len(r["x"])) * float(r["dt"]), Mm=dict(c2w=Mm.tolist(), fy=fm / 2), cap=capture(cfg)[:, :3, 3] if "stream" in cfg["parts"] else None, band=Image.fromarray(band), P=np.c_[r["x"], r["y"], np.full(len(r["x"]), .008)], L=tr.length)


def line(img, f, P, col, w, mask=None, size=(W, H), glow=True):
    q = (np.asarray(P) - np.array(f["c2w"])[:3, 3]) @ np.array(f["c2w"])[:3, :3]; k = f["fy"] / np.maximum(q[:, 2], 1e-3); uv = np.c_[q[:, 0] * k + size[0] / 2, q[:, 1] * k + size[1] / 2]; m = np.zeros((size[1], size[0]), np.float32)
    for a, b in zip(range(len(uv) - 1), range(1, len(uv))):
        if min(q[a, 2], q[b, 2]) > .08 and np.abs(uv[[a, b]]).max() < 2e4: cv2.line(m, tuple(int(v * 8) for v in uv[a]), tuple(int(v * 8) for v in uv[b]), 1.0, w, cv2.LINE_AA, 3)
    if mask is not None: m *= mask
    c = np.array(col, np.float32) / 255
    if glow: gl = np.clip(cv2.GaussianBlur(m, (0, 0), 2.2 * w), 0, 1)[..., None] * .45; img = img * (1 - gl) + c * gl
    return img * (1 - m[..., None]) + c * m[..., None]


def smooth(P): return gaussian_filter1d(P, 4, axis=0, mode="nearest") if len(P) > 8 else P


def frame(i):
    C, d, F, cfg = Z["C"], Z["d"], Z["F"], Z["cfg"]; f = F[i]; sh = f["shot"]; T = cfg["text"][sh]; src = (cfg["lap_dir"], f["src"]) if "src" in f else (d, i)
    im = cv2.imread(f"{src[0]}/rgb/{src[1]:05d}.jpg")[..., ::-1].astype(np.float32) / 255; dep = np.load(f"{src[0]}/depth/{src[1]:05d}.npz")["z"].astype(np.float32); full = cv2.resize(dep, (W, H)); mp = cv2.imread(f"{d}/map/{i:05d}.jpg" if sh in ("stream", "morph") else f"{d}/map/full.jpg")[..., ::-1]; mp = cv2.resize(mp, (IW, IH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; live = None; dot = None; name = ""
    if sh in ("stream", "morph"):
        k = int(min(f["f"], len(Z["cap"]) - 1)); P = smooth(Z["cap"])[: k + 1]; P = np.vstack([P, f["cap"]]) if sh == "stream" else P; im = line(im, f, P, TEAL, 5); mp = line(mp, Z["Mm"], P, TEAL, 2, size=(IW, IH), glow=False); dot = P[-1]
        if sh == "stream":
            M = capture(cfg)[k]; R = M[:3, :3]; s = cfg.get("frustum", .20); p = np.array(f["cap"]); c = [p + R @ np.array([x * .75, y * .5, 1.0]) * s for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for seg in [[p, q] for q in c] + [c + [c[0]]]: im = line(im, f, np.array(seg), (255, 255, 255), 3, glow=False)
            live = f"{d}/live/{i:05d}.jpg"
        else: live = f"{d}/live/{max(j for j in range(i) if F[j]['shot'] == 'stream' and os.path.exists(f'{d}/live/{j:05d}.jpg')):05d}.jpg"
        name = cfg["live_capture"]
    else:
        fl = C.floor_mask(f, dep); n = int(np.searchsorted(Z["t"], f["t"], "right"))
        if sh != "drop" and n > 1: x = np.vstack([Z["P"][:n], [*(f["car"][:2] if f.get("car") else Z["P"][n - 1][:2]), .008]]); im = line(im, f, x, TEAL, 6, fl); mp = line(mp, Z["Mm"], x, TEAL, 2, size=(IW, IH), glow=False); dot = x[-1]
        else: dot = Z["P"][min(n, len(Z["P"]) - 1)]
        C.G["dir"] = src[0]; car = C.load_car(src[1])
        if car is not None:
            c, z = car; vis = np.where(z < 50, cv2.GaussianBlur((full > z - .10).astype(np.float32), (0, 0), 1.0), fl)[..., None]; im = np.clip(np.clip(im, 0, 1) ** 2.2 * (1 - c[..., 3:] * vis) + c[..., :3] * vis, 0, 1) ** (1 / 2.2)
        if sh != "outro": live = f"{d}/live/{i:05d}.jpg"; name = cfg.get("live_car", "front camera (the policy gets it at 128×96)")
    q = (np.array(dot) - np.array(Z["Mm"]["c2w"])[:3, 3]) @ np.array(Z["Mm"]["c2w"])[:3, :3]; k = Z["Mm"]["fy"] / q[2]; mp = (np.clip(mp, 0, 1) * 255).astype(np.uint8).copy(); cv2.circle(mp, (int((q[0] * k + IW / 2) * 16), int((q[1] * k + IH / 2) * 16)), 10 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4); cv2.circle(mp, (int((q[0] * k + IW / 2) * 16), int((q[1] * k + IH / 2) * 16)), 7 * 16, (255, 70, 30), -1, cv2.LINE_AA, 4)
    im = Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).convert("RGBA"); k, n = f["i"], f["n"]; veil = 0.0
    if sh == "outro" and T.get("card"): veil = float(ease((k / n - .62) / .16)); im.alpha_composite(Image.new("RGBA", (W, H), (*BG, int(215 * veil))))
    im.alpha_composite(Z["band"]); dr = ImageDraw.Draw(im); x0 = W - 34 - IW
    for j, (a, nm) in enumerate([(live, name), (mp, "map")]):
        if a is None or veil >= 1: continue
        a = Image.open(a).resize((IW, IH), Image.LANCZOS) if isinstance(a, str) else Image.fromarray(a); x = x0 - j * (IW + 26) if live is not None else x0; a = a.convert("RGBA")
        if veil: a = Image.blend(im.crop((x, 34, x + IW, 34 + IH)), a, 1 - veil)
        im.paste(a, (x, 34))
        if not veil: ImageDraw.Draw(im).rectangle((x - 1, 33, x + IW, 34 + IH), outline=(196, 196, 200), width=2); C.text(im, (x + 2, 34 + IH + 10), nm, 20, 450, DIM)
    m = int(k * 30 / FPS); lab = T["label"]; cont = k if f.get("t") is None or sh != "lap" else k; lab = lab[:m] + ("|" if m < len(lab) and (k // 8) % 2 == 0 else ""); C.text(im, (50, 36), lab, 45, 680, FG); C.text(im, (52, 98), T.get("sub", ""), 25, 450, DIM, a=float(np.clip((cont - 12) / 12, 0, 1)))
    cp = T.get("captions", []); j = min(len(cp) - 1, int(k / n * len(cp))) if cp else -1
    if j >= 0 and not veil: a = float(np.clip((k - math.ceil(j * n / len(cp)) + 1) / 10, 0, 1)); C.text(im, (50, H - 88), "//", 32, 600, TEAL, a=a); C.text(im, (96, H - 88), cp[j], 32, 480, FG, a=a)
    if sh == "lap": e = float(np.interp(f["t"], Z["t"], Z["r"]["act_steer"])); v = float(np.interp(f["t"], Z["t"], Z["r"]["v"])); pr = float(np.interp(f["t"], Z["t"], np.r_[0, np.cumsum(np.hypot(*np.diff(Z["P"][:, :2], axis=0).T))])) / Z["L"]; C.text(im, (W - 44, H - 80), f"steer {25 * e:+.0f}°   ·   {v:.2f} m/s   ·   lap {min(1, pr) * 100:.0f}%", 24, 500, FG, anchor="ra")
    if veil:
        c = T["card"]; C.text(im, (W // 2, 400), c[0], 72, 700, FG, a=veil, anchor="mm", shadow=False)
        for j, s in enumerate(c[1:]): C.text(im, (W // 2, 500 + 52 * j), s, 32 if j == 0 else 27, 560 if j == 0 else 450, TEAL if j == 0 else DIM, a=veil, anchor="mm", shadow=False)
    o = np.array(im.convert("RGB")); u = min(1, (i + 1) / 10, (len(F) - i) / 10); return (o * u + np.array(BG) * (1 - u)).astype(np.uint8) if u < 1 else o


def title(cfg):
    import compose as C
    t = cfg.get("title"); n = int(1.9 * FPS) if t else 0
    cps, size = (max(22, len(t[0]) / .9), 92 if len(t[0]) < 30 else 76) if t else (22, 92)  # long names type faster and smaller
    for k in range(n):
        im = Image.new("RGBA", (W, H), (*BG, 255)); m = int(k * cps / FPS); a = float(np.clip((k - 18) / 14, 0, 1)) * min(1, (n - k) / 8); C.text(im, (W // 2, 470), t[0][:m], size, 700, FG, a=min(1, (n - k) / 8), anchor="mm", shadow=False)
        for j, s in enumerate(t[1:]): C.text(im, (W // 2, 570 + 52 * j), s, 31 - 6 * j, 450, FG if j == 0 else DIM, a=a, anchor="mm", shadow=False)
        yield np.array(im.convert("RGB"))


def compose(cfg, d, out, jobs, sheet):
    init(cfg, d); F = Z["F"]
    if sheet: fr = [cv2.resize(frame(i), (W // 2, H // 2), interpolation=cv2.INTER_AREA) for i in range(0, len(F), sheet)]; fr += [np.zeros_like(fr[0])] * (-len(fr) % 3); Image.fromarray(np.vstack([np.hstack(fr[k:k + 3]) for k in range(0, len(fr), 3)])).save(out, quality=90); print("SHEET_OK"); return
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for o in title(cfg): ff.stdin.write(o.tobytes())
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(cfg, d)) as ex:
        for o in ex.map(frame, range(len(F)), chunksize=4): ff.stdin.write(o.tobytes())
    ff.stdin.close(); assert ff.wait() == 0; print("COMPOSE_OK", len(F), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("step", choices=["plan", "render", "compose"]); ap.add_argument("--cfg", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--out"); ap.add_argument("--every", type=int, default=1, help="render only each n-th frame, for a quick look"); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--sheet", type=int, default=0, help="contact sheet of every n-th frame instead of a video"); a = ap.parse_args(); cfg = json.load(open(a.cfg))
    plan(cfg, a.dir) if a.step == "plan" else render(cfg, a.dir, a.every) if a.step == "render" else compose(cfg, a.dir, a.out, a.jobs, a.sheet)


if __name__ == "__main__":
    main()
