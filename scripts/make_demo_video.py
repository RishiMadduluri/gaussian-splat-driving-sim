#!/usr/bin/env python3
"""Project-page demo video in the style of streaming-reconstruction papers (e.g. LingBot-Map).

  python scripts/make_demo_video.py --run results/dagger_mujoco --scene scenes/synth_loop_hq --out results/demo/demo.mp4

One full-frame 3D view on a charcoal background, two thin-bordered insets top right
(top-down map + live camera), a typed scene label top left and "//" captions bottom left.

  1  stream   a follow camera rides behind the capture camera while the scene appears as a
              point cloud, point by point, as the capture camera first sees it (teal = capture path)
  2  splat    pull back to an oblique overview while the points grow into Gaussian splats
  3  drop in  fly down behind the car
  4  drive    the camera-only policy drives a lap, MuJoCo simulates the car (teal = driven path);
              insets show the map and the front camera, exactly as rendered for the policy
  5  outro    rise to the overview, results card

The streaming in step 1 is a visualisation of how a capture builds the map; the simulator
itself always has the full scene. The dashboard-style video is scripts/make_demo_dashboard.py.
Also writes a GIF preview and a hero still for the README.
"""
import argparse
import math
import os
import subprocess

import _common
import numpy as np
import torch
from PIL import Image, ImageDraw

from make_demo_dashboard import Kmat, car_box, draw_frustum, draw_poly, font, frustum, look_at, project
from splatdrive import Rig, Scene, render
from splatdrive.env import SplatDriveEnv
from splatdrive.policy import DrivingPolicy
from splatdrive.rig import CameraSpec

W, H = 1280, 720
BG = (40, 41, 43)
BGF = tuple(v / 255 for v in BG)
FG = (238, 238, 240)
DIM = (150, 152, 158)
TEAL = (70, 214, 205)
ORANGE = (255, 146, 40)
BORDER = (196, 196, 200)
IW, IH = 300, 169            # inset size (16:9)
INSETS = [(W - 2 * IW - 2 * 22, 22), (W - IW - 22, 22)]


def ease(u):
    u = min(1.0, max(0.0, u))
    return 0.5 - 0.5 * math.cos(math.pi * u)


SKIP = False  # set when the current frame is already cached on disk (see --frames-dir)


def rend(g, V, K, w, h, dev, backend, bg=BGF):
    if SKIP:
        return Image.new("RGB", (w, h), BG)
    rgb = render(g, torch.tensor(V[None], dtype=torch.float32, device=dev),
                 torch.tensor(K[None], dtype=torch.float32, device=dev), w, h, bg=bg, backend=backend)[0][0]
    return Image.fromarray((rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def with_attrs(g, log_scales, opacity_logits):
    return type(g)(g.means, g.quats, log_scales, opacity_logits, g.sh_dc, None, g.meta)


def cull_near(g, V, near, ground_z):
    """Drop above-ground Gaussians closer to the camera than `near` (keeps walls from filling a follow cam)."""
    Vt = torch.tensor(V, dtype=g.means.dtype, device=g.means.device)
    z = g.means @ Vt[2, :3] + Vt[2, 3]
    keep = ~((z < near) & (g.means[:, 2] > ground_z + 0.03))
    return g.subset(keep)


def logit(p):
    p = torch.as_tensor(p).clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


class Overlay:
    """Draws the paper-style chrome: insets, typed label, captions, HUD."""

    def __init__(self, fps):
        self.fps = fps
        self.f_label = font(30, True)
        self.f_sub = font(16)
        self.f_cap = font(21)
        self.f_tiny = font(13)
        self.f_hud = font(15)
        self.cap_text, self.cap_t0 = None, 0
        # soft dark bands top and bottom so text stays readable over bright scenes
        a = np.zeros((H, 1), np.float32)
        a[:150, 0] = np.linspace(1, 0, 150) ** 1.5 * 120
        a[H - 120:, 0] = np.linspace(0, 1, 120) ** 1.5 * 120
        band = np.zeros((H, W, 4), np.uint8)
        band[..., :3] = BG
        band[..., 3] = np.repeat(a, W, 1).astype(np.uint8)
        self.band = Image.fromarray(band, "RGBA")

    @staticmethod
    def text(d, xy, s, font, fill, anchor="la"):
        alpha = fill[3] if len(fill) == 4 else 255
        d.text((xy[0] + 1, xy[1] + 1), s, font=font, fill=(0, 0, 0, int(0.6 * alpha)), anchor=anchor)
        d.text(xy, s, font=font, fill=fill, anchor=anchor)

    def typed(self, text, k, cps=28):
        n = int(k * cps / self.fps)
        return text[:n] + ("|" if n < len(text) and (k // 6) % 2 == 0 else "")

    def apply(self, img, k_phase, label, sub, caption, insets=(), hud=None, k_global=0):
        img.paste(self.band, (0, 0), self.band)
        d = ImageDraw.Draw(img, "RGBA")
        self.text(d, (34, 26), self.typed(label, k_phase), self.f_label, FG)
        if sub:
            a = int(255 * min(1.0, max(0.0, (k_phase - 0.4 * self.fps) / (0.4 * self.fps))))
            self.text(d, (36, 66), sub, self.f_sub, (205, 207, 212, a))
        for (x, y), (im, name) in zip(INSETS, insets):
            img.paste(im.resize((IW, IH), Image.BILINEAR), (x, y))
            d.rectangle((x - 1, y - 1, x + IW, y + IH), outline=BORDER, width=1)
            self.text(d, (x + 2, y + IH + 6), name, self.f_tiny, (205, 207, 212))
        if caption != self.cap_text:
            self.cap_text, self.cap_t0 = caption, k_global
        if caption:
            a = int(255 * min(1.0, (k_global - self.cap_t0 + 1) / (0.35 * self.fps)))
            self.text(d, (34, H - 58), "//", self.f_cap, TEAL + (a,))
            self.text(d, (64, H - 58), caption, self.f_cap, FG + (a,))
        if hud:
            self.text(d, (W - 26, H - 52), hud, self.f_hud, FG, anchor="ra")
        return img


def path_pose(P, f):
    """Position and smoothed heading at fractional index f along an (N,3) path."""
    n = len(P)
    i0 = int(math.floor(f)) % n
    i1 = (i0 + 1) % n
    u = f - math.floor(f)
    p = (1 - u) * P[i0] + u * P[i1]
    a, b = P[(i0 - 4) % n], P[(i0 + 5) % n]
    d = b - a
    return p, math.atan2(d[1], d[0])


def first_seen(means, cams, hfov_deg=95.0, far=5.0):
    """Index of the first capture camera that sees each Gaussian (len(cams) if never)."""
    N = len(means)
    seen = np.full(N, len(cams), np.int64)
    t = math.tan(math.radians(hfov_deg) / 2)
    Ph = np.c_[means, np.ones(N)]
    for i, Twc in enumerate(cams):
        Pc = Ph @ np.linalg.inv(Twc).T
        z = Pc[:, 2]
        vis = (z > 0.05) & (z < far) & (np.abs(Pc[:, 0]) < t * z) & (np.abs(Pc[:, 1]) < 0.75 * t * z)
        near = np.linalg.norm(Pc[:, :3], axis=1) < 0.7  # ground right under the camera
        new = (vis | near) & (seen == len(cams))
        seen[new] = i
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", default="results/demo/demo.mp4")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--stream-seconds", type=float, default=7.0)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--crop-radius", type=float, default=8.5, help="island radius around the route, in scene scale units")
    ap.add_argument("--label", default="Outdoor loop")
    ap.add_argument("--sub", default="synthetic stand-in scene  ·  replace with your phone capture")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--preview", action="store_true", help="render a few stills only (fast look)")
    ap.add_argument("--end-notes", nargs="*", default=[])
    ap.add_argument("--frames-dir", default="", help="cache rendered frames here so an interrupted render resumes")
    a = ap.parse_args()
    global SKIP
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = _common.pick_device(a.device)
    sc = Scene.load(a.scene, dev)
    s = float(sc.meta.get("scale", 1.0))
    rig = Rig.load(os.path.join(a.run, "rig.json"))
    pol = DrivingPolicy(len(rig.cams)).to(dev)
    pol.load_state_dict(torch.load(os.path.join(a.run, "policy.pt"), map_location=dev))
    pol.eval()
    tr = sc.track
    fps = a.fps
    ov = Overlay(fps)
    frames = []
    kg = 0

    def cache_path(k):
        return os.path.join(a.frames_dir, f"{k:05d}.jpg") if a.frames_dir else ""

    def push(img):
        global SKIP
        nonlocal kg
        if SKIP:
            frames.append(np.asarray(Image.open(cache_path(kg)).convert("RGB")))
        else:
            arr = np.asarray(img.convert("RGB"))
            frames.append(arr)
            if a.frames_dir:
                Image.fromarray(arr).save(cache_path(kg), quality=95)
        kg += 1
        SKIP = bool(a.frames_dir) and os.path.exists(cache_path(kg))

    if a.frames_dir:
        os.makedirs(a.frames_dir, exist_ok=True)
        SKIP = os.path.exists(cache_path(0))

    # ---- the island: crop the sky dome / far ground, soften the edge ------------------
    center2 = tr.xy.mean(0)
    center = np.r_[center2, 0.0]
    R = a.crop_radius * s
    Pm = sc.g.means
    r = torch.linalg.norm(Pm[:, :2] - torch.tensor(center2, dtype=Pm.dtype, device=Pm.device), dim=1)
    keep = (r < R) & (Pm[:, 2] < 4.0 * s)
    g = sc.g.subset(keep)
    r = r[keep]
    edge = ((R - r) / (0.25 * R)).clamp(0, 1)
    g = with_attrs(g, g.log_scales, logit(torch.sigmoid(g.opacity_logits) * edge))
    n_g = len(g.means)
    sky = tuple(sc.bg)

    K_main = Kmat(W, H, 72)
    K_inset = Kmat(IW, IH, 82)
    span = np.ptp(tr.xy, axis=0).max() + 2.0 * s
    Vmap = look_at(center + [0, 0, 1.25 * span], center, up=(0, 1, 0))
    K_map = Kmat(IW, IH, 50)

    # ---- capture path --------------------------------------------------------------
    cc = sc.capture_cams
    if cc is None:  # fall back to the route itself at camera height
        pts = tr.xy[:: max(1, len(tr.xy) // 200)]
        cc = []
        for i in range(len(pts)):
            d = pts[(i + 1) % len(pts)] - pts[i]
            yaw = math.atan2(d[1], d[0])
            cc.append(np.linalg.inv(look_at(np.r_[pts[i], 0.15 * s], np.r_[pts[i] + [math.cos(yaw), math.sin(yaw)], 0.15 * s])))
        cc = np.array(cc)
    cpos = cc[:, :3, 3]
    nc = len(cc)
    seen = torch.tensor(first_seen(g.means.cpu().numpy(), cc, far=5.0 * s), device=g.means.device)
    point_ls = math.log(0.008 * s)
    rng = torch.Generator(device="cpu").manual_seed(0)
    jitter = (0.75 + 0.5 * torch.rand(n_g, generator=rng)).to(g.means.device)
    pts_ls = torch.minimum(g.log_scales, torch.full_like(g.log_scales, point_ls) + torch.log(jitter)[:, None])
    pts_op = torch.full_like(g.opacity_logits, 2.6)

    def follow_view(p, yaw, back=1.25, up=0.85, ahead=1.3, lift=0.05):
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        eye = np.r_[p[:2], 0.0] - back * s * fwd + [0, 0, up * s]
        tgt = np.r_[p[:2], lift * s] + ahead * s * fwd
        return eye, tgt

    # ---- title card ----------------------------------------------------------------
    nt = int(1.7 * fps)
    for k in range(nt):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im, "RGBA")
        d.text((W // 2, 300), ov.typed("splatdrive", k, cps=16), font=font(62, True), fill=FG, anchor="mm")
        al = int(255 * min(1.0, max(0.0, (k - 0.6 * fps) / (0.5 * fps))))
        d.text((W // 2, 372), "a car that drives on three cheap cameras, trained in a Gaussian-splat world with MuJoCo physics",
               font=font(20), fill=FG + (al,), anchor="mm")
        d.text((W // 2, 410), a.sub, font=font(16), fill=DIM + (al,), anchor="mm")
        if a.preview and k < nt - 1:
            continue
        push(im)

    # ---- 1  stream: point cloud grows as the capture camera moves ----------------------
    nA = int(a.stream_seconds * fps)
    view_eye = view_tgt = None
    live = None
    cap_lines = ["streaming a phone-height capture into a 3D map", "the map grows from what the camera has seen"]
    ks = [0, nA // 2, nA - 1] if a.preview else range(nA)
    for k in ks:
        f = (nc - 1) * 0.98 * ease(k / (nA - 1))
        p, yaw = path_pose(cpos, f)
        view_eye, view_tgt = follow_view(p, yaw)
        V = look_at(view_eye, view_tgt)
        age = f - seen.float()
        vis = age >= 0
        fade = (age / 6.0).clamp(0, 1)
        gk = with_attrs(g, pts_ls, pts_op + logit(0.15 + 0.85 * fade)).subset(vis)
        img = rend(gk, V, K_main, W, H, dev, a.backend)
        dr = ImageDraw.Draw(img, "RGBA")
        i = int(f)
        path = np.r_[cpos[: i + 1], p[None]]
        uv, ok = project(path, V, K_main)
        draw_poly(dr, uv, ok, TEAL + (255,), 3)
        apex, fr = frustum(np.linalg.inv(look_at(p, p + [math.cos(yaw), math.sin(yaw), 0])), Kmat(64, 36, 70), 64, 36, 0.13 * s)
        draw_frustum(dr, apex, fr, V, K_main, (255, 255, 255, 255), 2)
        mp = rend(gk, Vmap, K_map, IW, IH, dev, a.backend)
        dm = ImageDraw.Draw(mp, "RGBA")
        u2, o2 = project(path, Vmap, K_map)
        draw_poly(dm, u2, o2, TEAL + (255,), 2)
        pu, _ = project(p[None], Vmap, K_map)
        dm.ellipse((pu[0, 0] - 4, pu[0, 1] - 4, pu[0, 0] + 4, pu[0, 1] + 4), fill=ORANGE)
        live = rend(sc.g, np.linalg.inv(cc[i]), K_inset, IW, IH, dev, a.backend, bg=sky)
        ov.apply(img, k, a.label, a.sub, cap_lines[0] if k < nA * 0.55 else cap_lines[1],
                 insets=[(mp, "map"), (live, "capture camera")], k_global=kg)
        push(img)
    last_live = live

    # ---- 2  pull back to the overview while points become splats -----------------------
    nB = int(3.2 * fps)
    ov_ang0 = math.atan2(view_eye[1] - center[1], view_eye[0] - center[0])
    ov_rad, ov_h = 0.95 * span, 0.62 * span

    def overview(t_ang):
        ang = ov_ang0 + t_ang
        return center + np.array([ov_rad * math.cos(ang), ov_rad * math.sin(ang), ov_h]), center + [0, 0, -0.05 * s]

    never = seen >= nc
    ks = [nB - 1] if a.preview else range(nB)
    for k in ks:
        u = ease(k / (nB - 1))
        e1, t1 = overview(0.35 * k / nB)
        V = look_at((1 - u) * view_eye + u * e1, (1 - u) * view_tgt + u * t1)
        m = ease((k - 0.2 * nB) / (0.7 * nB))
        ls = pts_ls * (1 - m) + g.log_scales * m
        op = torch.where(never, g.opacity_logits + logit(max(m, 1e-3)), pts_op * (1 - m) + g.opacity_logits * m)
        gk = with_attrs(g, torch.where(never[:, None], g.log_scales, ls), op)
        img = rend(gk, V, K_main, W, H, dev, a.backend)
        dr = ImageDraw.Draw(img, "RGBA")
        uv, ok = project(np.r_[cpos, cpos[:1]], V, K_main)
        draw_poly(dr, uv, ok, TEAL + (255,), 3)
        mp = rend(gk, Vmap, K_map, IW, IH, dev, a.backend)
        dm = ImageDraw.Draw(mp, "RGBA")
        u2, o2 = project(np.r_[cpos, cpos[:1]], Vmap, K_map)
        draw_poly(dm, u2, o2, TEAL + (255,), 2)
        ov.apply(img, k, "Gaussian splats", f"{n_g:,} Gaussians  ·  renders any viewpoint, not just the captured ones",
                 "points become Gaussian splats", insets=[(mp, "map"), (last_live, "capture camera")], k_global=kg)
        push(img)
    ov_end_ang = 0.35

    # ---- 3/4  drop into the car, then drive a lap ------------------------------------------
    env = SplatDriveEnv(sc, rig, backend=a.backend, device=dev, dynamics="mujoco", max_steps=a.max_steps)
    obs, info = env.reset(options={"s0": 0.0, "lat0": 0.0, "dyaw0": 0.0})
    skip_was, SKIP = SKIP, False  # the map is reused by every later frame, so always render it
    map_full = rend(g, Vmap, K_map, IW, IH, dev, a.backend)
    SKIP = skip_was
    front = rig.cams[0]
    fcam = Rig([CameraSpec(front.name, front.x, front.y, front.z, front.yaw_deg, front.pitch_deg, 82.0, IW, IH)])
    chase_yaw = env.car.yaw
    e_car, t_car = follow_view(np.array([env.car.x, env.car.y, 0]), chase_yaw, back=1.45, up=0.78, ahead=1.7)
    nC = int(2.0 * fps)
    e0, t0 = overview(ov_end_ang)
    ks = [nC - 1] if a.preview else range(nC)
    for k in ks:
        u = ease((k + 1) / nC)
        eye = (1 - u) * e0 + u * e_car + np.array([0, 0, 0.25 * span * math.sin(math.pi * u)])
        V = look_at(eye, (1 - u) * t0 + u * t_car)
        img = rend(g, V, K_main, W, H, dev, a.backend)
        dr = ImageDraw.Draw(img, "RGBA")
        bot, top = car_box(env.car.x, env.car.y, env.car.yaw, s)
        for ring in (bot, top):
            uu, oo = project(np.vstack([ring, ring[:1]]), V, K_main)
            draw_poly(dr, uu, oo, (255, 255, 255, int(255 * u)), 2)
        ov.apply(img, k, "MuJoCo car", "Ackermann steering, tyre friction, motor and speed loop", "dropping a car into the splat",
                 insets=[(map_full, "map"), (last_live, "capture camera")], k_global=kg)
        push(img)

    trail, est, true = [], [], []
    caps = ["three cheap cameras, pixels only: the policy never sees the map",
            "camera-only policy, trained with DAgger in this splat world",
            "MuJoCo simulates the car: steering lag, tyre grip, wheel torque"]
    hero = None
    eye, tgt = e_car, t_car
    steps = range(min(a.max_steps, 40)) if a.preview else range(a.max_steps)
    for t in steps:
        act, aux = pol.act_np(obs, dev)
        obs, rwd, term, trunc, info = env.step(act)
        x, y, yaw = env.car.x, env.car.y, env.car.yaw
        trail.append((x, y))
        est.append(float(aux[0]) * tr.half_width)
        true.append(float(info["lateral"]))
        chase_yaw += ((yaw - chase_yaw + math.pi) % (2 * math.pi) - math.pi) * 0.12
        if a.preview and t < 39:
            continue
        eye, tgt = follow_view(np.array([x, y, 0]), chase_yaw, back=1.45, up=0.78, ahead=1.7)
        V = look_at(eye, tgt)
        img = rend(cull_near(g, V, 1.1 * s, sc.ground_z), V, K_main, W, H, dev, a.backend)
        dr = ImageDraw.Draw(img, "RGBA")
        tp = np.c_[np.array(trail), np.full(len(trail), 0.006 * s)]
        uv, ok = project(tp, V, K_main)
        draw_poly(dr, uv, ok, TEAL + (255,), 4)
        bot, top = car_box(x, y, yaw, s)
        for ring in (bot, top):
            uu, oo = project(np.vstack([ring, ring[:1]]), V, K_main)
            draw_poly(dr, uu, oo, (255, 255, 255, 255), 2)
        for i in range(4):
            uu, oo = project(np.vstack([bot[i], top[i]]), V, K_main)
            draw_poly(dr, uu, oo, (255, 255, 255, 255), 2)
        Twc = rig.world_from_cams(x, y, yaw, sc.ground_z)
        for i, c in enumerate(rig.cams):
            apex, fr = frustum(Twc[i], c.K(), c.width, c.height, 0.1 * s)
            draw_frustum(dr, apex, fr, V, K_main, TEAL + (230,), 1)
        mp = map_full.copy()
        dm = ImageDraw.Draw(mp, "RGBA")
        u2, o2 = project(tp, Vmap, K_map)
        draw_poly(dm, u2, o2, TEAL + (255,), 2)
        pu, _ = project(np.array([[x, y, 0.0]]), Vmap, K_map)
        dm.ellipse((pu[0, 0] - 4, pu[0, 1] - 4, pu[0, 0] + 4, pu[0, 1] + 4), fill=ORANGE)
        V3, K3 = fcam.viewmats_Ks(x, y, yaw, sc.ground_z, dev)
        live = Image.new("RGB", (IW, IH)) if SKIP else Image.fromarray(
            (render(sc.g, V3, K3, IW, IH, bg=sky, backend=a.backend)[0][0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        seg = t // int(4.5 * fps)
        cap = caps[seg] if seg < len(caps) else f"lane offset read from pixels {100 * est[-1]:+.1f} cm  ·  true {100 * true[-1]:+.1f} cm"
        hud = f"steer {float(act[0]):+.2f}   ·   {env.car.v:.2f} m/s   ·   lap {min(1.0, env.progress / tr.length) * 100:3.0f}%"
        ov.apply(img, t, "Closed loop", "camera-only policy  ·  MuJoCo physics  ·  live splat render", cap,
                 insets=[(mp, "map"), (live, "front camera (what the policy sees)")], hud=hud, k_global=kg)
        if hero is None and t == int(6 * fps):
            hero = img.copy()
        push(img)
        if term or trunc:
            break

    # ---- 5  outro: rise to the overview with the whole driven path ---------------------
    nE = int(3.4 * fps)
    lat = np.abs(np.array(true))
    e_end, t_end = overview(ov_end_ang + 0.5)
    tp = np.c_[np.array(trail), np.full(len(trail), 0.006 * s)]
    done = bool(info.get("lap_complete"))
    e_s, t_s = eye, tgt
    ks = [nE - 1] if a.preview else range(nE)
    for k in ks:
        u = ease((k + 1) / (0.6 * nE))
        V = look_at((1 - u) * e_s + u * e_end, (1 - u) * t_s + u * t_end)
        img = rend(cull_near(g, V, 1.1 * s * (1 - u), sc.ground_z), V, K_main, W, H, dev, a.backend)
        dr = ImageDraw.Draw(img, "RGBA")
        uv, ok = project(tp, V, K_main)
        draw_poly(dr, uv, ok, TEAL + (255,), 4)
        al = int(255 * min(1.0, max(0.0, (k - 0.55 * nE) / (0.3 * nE))))
        if al:
            veil = Image.new("RGBA", (W, H), BG + (int(0.82 * al),))
            img = Image.alpha_composite(img.convert("RGBA"), veil).convert("RGB")
            dr = ImageDraw.Draw(img, "RGBA")
            dr.text((W // 2, 300), "lap complete" if done else "episode ended", font=font(46, True), fill=FG + (al,), anchor="mm")
            dr.text((W // 2, 360), f"mean distance from the centre line {100 * lat.mean():.1f} cm   ·   max {100 * lat.max():.1f} cm   ·   "
                    f"{len(true) * env.vp.dt:.1f} s", font=font(20), fill=FG + (al,), anchor="mm")
            for j, line in enumerate(a.end_notes):
                dr.text((W // 2, 420 + 30 * j), line, font=font(18, bold=(j == 0)), fill=(TEAL if j == 0 else DIM) + (al,), anchor="mm")
        ov.apply(img, k, "Result", "", "same pipeline, your own phone capture next" if k > 0.5 * nE else "", k_global=kg)
        push(img)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.preview:
        pdir = os.path.splitext(a.out)[0] + "_preview_stills"
        os.makedirs(pdir, exist_ok=True)
        for i, fr in enumerate(frames):
            Image.fromarray(fr).save(os.path.join(pdir, f"{i:02d}.png"))
        print(f"wrote {len(frames)} stills to {pdir}")
        return
    _common.write_video(frames, a.out, fps=fps)
    if hero is not None:
        hero.save(os.path.join(os.path.dirname(os.path.abspath(a.out)), "hero.png"))
    gif = os.path.splitext(a.out)[0] + "_preview.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.out, "-vf",
                    "fps=6,scale=420:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64:stats_mode=diff[p];"
                    "[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", gif], check=True)
    print(f"wrote {a.out} ({len(frames)} frames, {len(frames) / fps:.1f} s), {gif} and hero.png")


if __name__ == "__main__":
    main()
