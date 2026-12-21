#!/usr/bin/env python3
"""Paper-style demo video for the GitHub page.

  python scripts/make_demo_video.py --run results/dagger_mujoco --scene scenes/synth_loop --out results/demo/demo.mp4

Layout (1280x720, dark theme, like streaming-reconstruction / driving-sim paper videos):
  intro   title card, then an orbit around the scene while the splat "streams in" along the
          capture path with the capture cameras drawn as frustums (how the scene was built);
  drive   [ chase view of the car in the splat: trail, car box, rig camera frustums ] [ BEV map + live stats ]
          [ front camera ][ left camera ][ right camera ]   (the policy sees these at 96x72; inset shows exactly that)
Everything is rendered from the scene; the car is driven closed loop by the camera-only policy
with MuJoCo dynamics. On-screen text says what the scene is (synthetic vs your capture).
Also writes a small GIF preview for the README.
"""
import argparse
import math
import os

import _common
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from splatdrive import Rig, Scene, render
from splatdrive.env import SplatDriveEnv
from splatdrive.policy import DrivingPolicy
from splatdrive.rig import CameraSpec

BG = (13, 13, 17)
FG = (235, 235, 240)
DIM = (150, 150, 160)
ACC = (0, 200, 255)
CAM_COLORS = [(255, 90, 90), (90, 220, 120), (90, 150, 255), (255, 200, 60)]


def font(size, bold=False):
    import matplotlib
    d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
    return ImageFont.truetype(os.path.join(d, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def look_at(eye, target, up=(0, 0, 1)):
    """world->camera (OpenCV) for a camera at eye looking at target."""
    eye, target, up = map(lambda v: np.asarray(v, float), (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], 1)  # world_from_cam columns
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = eye
    return np.linalg.inv(T)


def Kmat(W, H, hfov):
    f = 0.5 * W / math.tan(math.radians(hfov) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def project(P, V, K):
    Pc = (np.c_[P, np.ones(len(P))] @ V.T)[:, :3]
    z = Pc[:, 2]
    uv = (Pc @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    return uv, z > 0.02


def rend(scene, V, K, W, H, dev, backend, bg=None):
    rgb = render(scene.g, torch.tensor(V[None], dtype=torch.float32, device=dev),
                 torch.tensor(K[None], dtype=torch.float32, device=dev), W, H, bg=bg or scene.bg, backend=backend)[0][0]
    return Image.fromarray((rgb.cpu().numpy() * 255).astype(np.uint8))


def draw_poly(d, uv, ok, color, width=2):
    for i in range(len(uv) - 1):
        if ok[i] and ok[i + 1]:
            d.line([tuple(uv[i]), tuple(uv[i + 1])], fill=color, width=width)


def car_box(x, y, yaw, s):
    L0, L1, w, h = -0.06 * s, 0.36 * s, 0.10 * s, 0.09 * s
    c = np.array([[L0, -w], [L1, -w], [L1, w], [L0, w]])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    xy = c @ R.T + [x, y]
    bot = np.c_[xy, np.zeros(4)]
    top = np.c_[xy, np.full(4, h)]
    return bot, top


def frustum(Twc, K, W, H, depth):
    corners = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float)
    rays = (np.linalg.inv(K) @ corners.T).T * depth
    pts = (Twc[:3, :3] @ rays.T).T + Twc[:3, 3]
    return Twc[:3, 3], pts


def draw_frustum(d, apex, pts, V, K, color, width=2):
    uv, ok = project(np.vstack([apex[None], pts]), V, K)
    if not ok.all():
        return
    a = tuple(uv[0])
    q = [tuple(p) for p in uv[1:]]
    for p in q:
        d.line([a, p], fill=color, width=width)
    d.line(q + [q[0]], fill=color, width=width)


def label(img, text, xy=(10, 8), size=18, color=FG, box=True):
    d = ImageDraw.Draw(img, "RGBA")
    f = font(size, bold=True)
    if box:
        b = d.textbbox(xy, text, font=f)
        d.rounded_rectangle((b[0] - 6, b[1] - 4, b[2] + 6, b[3] + 4), radius=6, fill=(0, 0, 0, 150))
    d.text(xy, text, font=f, fill=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", default="results/demo/demo.mp4")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--intro-frames", type=int, default=70)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--scene-label", default="procedural splat scene (stand-in for your phone capture)")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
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
    frames = []
    big, small = font(44, True), font(22)

    # ---------------- intro: title card -----------------------------------
    for k in range(int(1.6 * a.fps)):
        im = Image.new("RGB", (1280, 720), BG)
        d = ImageDraw.Draw(im)
        alpha = min(1.0, k / (0.5 * a.fps))
        c = tuple(int(alpha * v + (1 - alpha) * b) for v, b in zip(FG, BG))
        d.text((640, 300), "splatdrive", font=font(64, True), fill=c, anchor="mm")
        d.text((640, 375), "camera-only driving in a Gaussian-splat world, with MuJoCo physics", font=small, fill=c, anchor="mm")
        d.text((640, 420), a.scene_label, font=font(18), fill=tuple(int(alpha * v + (1 - alpha) * b) for v, b in zip(DIM, BG)), anchor="mm")
        frames.append(np.asarray(im))

    # ---------------- intro: orbit while the splat streams in ------------
    center = np.r_[tr.xy.mean(0), 0.0]
    radius = 1.25 * np.ptp(tr.xy, axis=0).max()
    W0, H0 = 640, 360
    K0 = Kmat(W0, H0, 60)
    cc = sc.capture_cams
    g_full = sc.g
    if cc is not None:
        # reveal order: distance of each Gaussian to the capture path, scaled to the capture index
        P = g_full.means.cpu().numpy()
        cpos = cc[:, :3, 3]
        sub = cpos[:: max(1, len(cpos) // 150)]
        d2 = ((P[:, None, :2] - sub[None, :, :2]) ** 2).sum(-1)
        nearest = d2.argmin(1) / len(sub)
        far = np.sqrt(d2.min(1)) > 3.5 * s
        nearest[far] = 1.0 + 0.2 * np.random.default_rng(0).random(far.sum())
    for k in range(a.intro_frames):
        t = k / max(1, a.intro_frames - 1)
        ang = -0.6 + 1.6 * t
        eye = center + np.array([radius * math.cos(ang), radius * math.sin(ang), 0.55 * radius])
        V = look_at(eye, center)
        if cc is not None:
            reveal = min(1.2, 1.25 * t + 0.05)
            sc.g = g_full.subset(torch.tensor(nearest <= reveal, device=g_full.device))
        img = rend(sc, V, K0, W0, H0, dev, a.backend, bg=tuple(v / 255 for v in BG)).resize((1280, 720), Image.BILINEAR)
        sc.g = g_full
        dr = ImageDraw.Draw(img, "RGBA")
        if cc is not None:
            n_show = int(len(cc) * min(1.0, 1.25 * t + 0.05))
            Ks = K0 * np.array([[2, 1, 2], [1, 2, 2], [1, 1, 1]])
            for i in range(0, n_show, 6):
                apex, pts = frustum(cc[i], Kmat(64, 48, 70), 64, 48, 0.18 * s)
                draw_frustum(dr, apex, pts, V, Ks, (255, 170, 40, 230), 2)
            uv, ok = project(cc[:n_show, :3, 3], V, Ks)
            draw_poly(dr, uv, ok, (255, 170, 40, 255), 3)
        label(img, "1  scene: Gaussian splat + capture path (orange = capture camera poses)", (24, 20), 22)
        frames.append(np.asarray(img))

    # ---------------- drive: closed loop with the camera-only policy -----
    env = SplatDriveEnv(sc, rig, backend=a.backend, device=dev, dynamics="mujoco", max_steps=a.max_steps)
    obs, info = env.reset(options={"s0": 0.0, "lat0": 0.0, "dyaw0": 0.0})
    # BEV background: high camera straight down
    Wb, Hb = 427, 262
    span = np.ptp(tr.xy, axis=0) + 2.2 * s
    hfov = 40.0
    hgt = 0.5 * max(span[0], span[1] * Wb / Hb) / math.tan(math.radians(hfov) / 2)
    Vb = look_at(center + [0, 0, hgt], center, up=(0, 1, 0))
    Kb = Kmat(Wb, Hb, hfov)
    bev_bg = rend(sc, Vb, Kb, Wb, Hb, dev, a.backend)
    disp_cams = Rig([CameraSpec(c.name, c.x, c.y, c.z, c.yaw_deg, c.pitch_deg, c.hfov_deg, 426, 240) for c in rig.cams])
    trail = []
    chase_yaw = env.car.yaw
    Wc, Hc = 853, 480
    Kc = Kmat(Wc, Hc, 70)
    Kc2 = Kc
    est_hist, true_hist = [], []
    for t in range(a.max_steps):
        act, aux = pol.act_np(obs, dev)
        policy_imgs = obs["images"]
        obs, r, term, trunc, info = env.step(act)
        x, y, yaw = env.car.x, env.car.y, env.car.yaw
        trail.append((x, y))
        est_hist.append(aux[0] * tr.half_width)
        true_hist.append(info["lateral"])
        chase_yaw += ((yaw - chase_yaw + math.pi) % (2 * math.pi) - math.pi) * 0.15
        fwd = np.array([math.cos(chase_yaw), math.sin(chase_yaw), 0])
        eye = np.array([x, y, 0]) - 1.5 * s * fwd + [0, 0, 1.0 * s]
        Vc = look_at(eye, np.array([x, y, 0]) + 1.2 * s * fwd)
        chase = rend(sc, Vc, Kc, Wc, Hc, dev, a.backend)
        dr = ImageDraw.Draw(chase, "RGBA")
        tp = np.c_[np.array(trail), np.full(len(trail), 0.004 * s)]
        uv, ok = project(tp, Vc, Kc2)
        draw_poly(dr, uv, ok, ACC + (255,), 4)
        bot, top = car_box(x, y, yaw, s)
        for ring in (bot, top):
            u, o = project(np.vstack([ring, ring[:1]]), Vc, Kc2)
            draw_poly(dr, u, o, (255, 255, 255, 255), 2)
        for i in range(4):
            u, o = project(np.vstack([bot[i], top[i]]), Vc, Kc2)
            draw_poly(dr, u, o, (255, 255, 255, 255), 2)
        Twc = rig.world_from_cams(x, y, yaw, sc.ground_z)
        for i, c in enumerate(rig.cams):
            apex, pts = frustum(Twc[i], c.K(), c.width, c.height, 0.15 * s)
            draw_frustum(dr, apex, pts, Vc, Kc2, CAM_COLORS[i % 4] + (255,), 2)
        label(chase, "2  closed loop: camera-only policy drives, MuJoCo simulates the car", (16, 14), 20)

        # right panel
        panel = Image.new("RGB", (427, 480), BG)
        bev = bev_bg.copy()
        db = ImageDraw.Draw(bev, "RGBA")
        for e in tr.edges():
            u, o = project(np.c_[e, np.zeros(len(e))], Vb, Kb)
            draw_poly(db, np.vstack([u, u[:1]]), np.r_[o, o[:1]], (255, 255, 255, 120), 1)
        u, o = project(tp, Vb, Kb)
        draw_poly(db, u, o, ACC + (255,), 3)
        pu, po = project(np.array([[x, y, 0]]), Vb, Kb)
        if po[0]:
            db.ellipse((pu[0, 0] - 6, pu[0, 1] - 6, pu[0, 0] + 6, pu[0, 1] + 6), fill=(255, 255, 255, 255), outline=ACC, width=2)
        label(bev, "BEV  route + driven path", (8, 6), 14)
        panel.paste(bev, (0, 0))
        dp = ImageDraw.Draw(panel)
        f14, f16 = font(14), font(16, True)
        y0 = Hb + 8
        dp.text((12, y0), "policy input: 3 cameras at 96x72, pixels only", font=f14, fill=DIM)
        strip = np.concatenate(list(policy_imgs), 1)
        si = Image.fromarray(strip).resize((403, int(403 * strip.shape[0] / strip.shape[1])), Image.NEAREST)
        panel.paste(si, (12, y0 + 20))
        y1 = y0 + 28 + si.height
        st = float(act[0])
        dp.text((12, y1), "steer", font=f14, fill=DIM)
        dp.rectangle((70, y1 + 3, 415, y1 + 15), outline=(80, 80, 90))
        mid = 242
        end = mid - st * 172  # left steer drawn to the left
        dp.rectangle((min(mid, end), y1 + 4, max(mid, end), y1 + 14), fill=ACC)
        dp.line((mid, y1 + 1, mid, y1 + 17), fill=FG)
        dp.text((12, y1 + 22), f"speed {env.car.v:4.2f} m/s", font=f16, fill=FG)
        dp.text((215, y1 + 22), f"lap {min(1.0, env.progress / tr.length) * 100:5.1f}%", font=f16, fill=FG)
        dp.text((12, y1 + 44), f"offset from centre: true {100 * info['lateral']:+5.1f} cm", font=f14, fill=FG)
        dp.text((12, y1 + 62), f"policy's own estimate from pixels {100 * est_hist[-1]:+5.1f} cm", font=f14, fill=ACC)

        frame = Image.new("RGB", (1280, 720), BG)
        frame.paste(chase, (0, 0))
        frame.paste(panel, (853, 0))
        V3, K3 = disp_cams.viewmats_Ks(x, y, yaw, sc.ground_z, dev)
        rgb3 = render(sc.g, V3, K3, 426, 240, bg=sc.bg, backend=a.backend)[0]
        for i, c in enumerate(rig.cams):
            tile = Image.fromarray((rgb3[i].cpu().numpy() * 255).astype(np.uint8))
            dt = ImageDraw.Draw(tile)
            dt.rectangle((0, 0, 425, 239), outline=CAM_COLORS[i % 4], width=3)
            label(tile, f"{c.name} camera", (10, 8), 15, CAM_COLORS[i % 4])
            frame.paste(tile, (i * 427, 480))
        frames.append(np.asarray(frame))
        if term or trunc:
            break
    # end card with the honest summary
    lat = np.abs(np.array(true_hist))
    for k in range(int(2.5 * a.fps)):
        im = Image.fromarray(frames[-1]).point(lambda v: int(v * 0.25))
        d = ImageDraw.Draw(im)
        d.text((640, 300), "lap complete" if info.get("lap_complete") else "episode ended", font=big, fill=FG, anchor="mm")
        d.text((640, 360), f"mean distance from centre line {100 * lat.mean():.1f} cm   ·   max {100 * lat.max():.1f} cm   ·   "
               f"{len(true_hist) * env.vp.dt:.1f} s", font=small, fill=FG, anchor="mm")
        d.text((640, 400), "policy sees only camera pixels + speed  ·  " + a.scene_label, font=font(16), fill=DIM, anchor="mm")
        frames.append(np.asarray(im))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    _common.write_video(frames, a.out, fps=a.fps)
    gif = [np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in frames[int(1.6 * a.fps)::2]]
    _common.write_video(gif, os.path.splitext(a.out)[0] + "_preview.gif", fps=a.fps // 2)
    print(f"wrote {a.out} ({len(frames)} frames, {len(frames) / a.fps:.1f} s) and a GIF preview")


if __name__ == "__main__":
    main()
