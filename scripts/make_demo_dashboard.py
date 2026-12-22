#!/usr/bin/env python3
"""Dashboard-style demo video (chase view + BEV + all camera tiles). The README video is make_demo_video.py.

  python scripts/make_demo_dashboard.py --run results/dagger_mujoco --scene scenes/synth_loop --out results/demo/demo.mp4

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


def turbo(x):
    """Google's Turbo colormap (polynomial fit), x in [0,1] -> uint8 RGB."""
    x = np.clip(x, 0, 1)[..., None]
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return (np.clip(np.concatenate([r, g, b], -1), 0, 1) * 255).astype(np.uint8)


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
    ap.add_argument("--intro-frames", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--scene-label", default="procedural splat scene (stand-in for your phone capture)")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--end-notes", nargs="*", default=[], help="lines of results shown on the end card")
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

    # ---------------- intro: streaming reconstruction -> splat -> fly down ----
    center = np.r_[tr.xy.mean(0), 0.0]
    radius = 1.25 * np.ptp(tr.xy, axis=0).max()
    W0, H0 = 960, 540
    K0 = Kmat(W0, H0, 55)
    up_s = 1280 / W0
    Ks = K0 * np.array([[up_s, 1, up_s], [1, up_s, up_s], [1, 1, 1]])
    cc = sc.capture_cams
    g_full = sc.g
    dark = tuple(v / 255 for v in BG)
    P = g_full.means.cpu().numpy()
    if cc is not None:
        cpos = cc[:, :3, 3]
        sub = cpos[:: max(1, len(cpos) // 150)]
        d2 = np.min(((P[:, None, :2] - sub[None, :, :2]) ** 2).sum(-1), axis=1) if len(P) < 400000 else np.zeros(len(P))
        idx_near = np.argmin(((P[:, None, :2] - sub[None, :, :2]) ** 2).sum(-1), axis=1) / len(sub)
        far = np.sqrt(d2) > 3.5 * s
        order_key = np.where(far, 1.0 + 0.2 * np.random.default_rng(0).random(len(P)), idx_near)
    else:
        order_key = np.random.default_rng(0).random(len(P))
    nA, nB = a.intro_frames, int(0.9 * a.fps)  # stream-in frames, points->splats morph frames

    def orbit_pose(t):
        ang = -0.6 + 1.4 * t
        eye = center + np.array([radius * math.cos(ang), radius * math.sin(ang), 0.55 * radius])
        return eye, center.copy()

    point_scale = math.log(0.006 * s)
    for k in range(nA + nB):
        t = min(1.0, k / max(1, nA - 1))
        eye, tgt = orbit_pose(min(1.0, k / (nA + nB - 1)))
        V = look_at(eye, tgt)
        reveal = min(1.2, 1.25 * t + 0.05)
        keep = torch.tensor(order_key <= reveal, device=g_full.device)
        gk = g_full.subset(keep)
        m = 0.0 if k < nA else (k - nA + 1) / nB  # 0 = points, 1 = full splats
        far_k = torch.tensor(order_key > 1.0, device=g_full.device)[keep]  # far background: no point stage
        ls = gk.log_scales * m + point_scale * (1 - m)
        ls = torch.minimum(ls, gk.log_scales) if m < 1 else gk.log_scales
        ls = torch.where(far_k[:, None], gk.log_scales, ls)
        op = gk.opacity_logits * m + 6.0 * (1 - m)
        op = torch.where(far_k, gk.opacity_logits + math.log(max(m, 1e-3) / max(1 - m, 1e-3)), op)
        sc.g = type(gk)(gk.means, gk.quats, ls, op, gk.sh_dc, None, gk.meta)
        img = rend(sc, V, K0, W0, H0, dev, a.backend, bg=dark).resize((1280, 720), Image.BICUBIC)
        sc.g = g_full
        dr = ImageDraw.Draw(img, "RGBA")
        if cc is not None and k < nA + nB // 2:
            n_show = int(len(cc) * min(1.0, 1.25 * t + 0.05))
            fade = 255 if k < nA else int(255 * (1 - (k - nA) / (nB / 2)))
            for i in range(0, n_show, 6):
                apex, pts = frustum(cc[i], Kmat(64, 48, 70), 64, 48, 0.18 * s)
                draw_frustum(dr, apex, pts, V, Ks, (255, 170, 40, fade), 2)
            uv, ok = project(cc[:n_show, :3, 3], V, Ks)
            draw_poly(dr, uv, ok, (255, 170, 40, fade), 3)
        cap = ("1  capture path + streaming reconstruction (orange = camera poses)" if k < nA
               else "2  points become Gaussian splats")
        label(img, cap, (24, 20), 22)
        frames.append(np.asarray(img))
    intro_last_pose = orbit_pose(1.0)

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
    # fly down from the orbit to the chase camera
    fwd0 = np.array([math.cos(env.car.yaw), math.sin(env.car.yaw), 0])
    car0 = np.array([env.car.x, env.car.y, 0])
    eye1, tgt1 = car0 - 1.5 * s * fwd0 + [0, 0, 1.0 * s], car0 + 1.2 * s * fwd0
    eye0, tgt0 = intro_last_pose
    nfly = int(1.5 * a.fps)
    for k in range(nfly):
        u = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / nfly)  # ease in-out
        eye = (1 - u) * eye0 + u * eye1 + np.array([0, 0, 0.6 * radius * math.sin(math.pi * u) * 0.3])
        V = look_at(eye, (1 - u) * tgt0 + u * tgt1)
        img = rend(sc, V, K0, W0, H0, dev, a.backend).resize((1280, 720), Image.BICUBIC)
        label(img, "3  drop into the car", (24, 20), 22)
        frames.append(np.asarray(img))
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
        label(chase, "4  closed loop: camera-only policy drives, MuJoCo simulates the car", (16, 14), 20)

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

        V3, K3 = disp_cams.viewmats_Ks(x, y, yaw, sc.ground_z, dev)
        rgb3, dep3, al3 = render(sc.g, V3, K3, 426, 240, bg=sc.bg, backend=a.backend)
        # depth inset (front camera, from the splat): the geometry a camera-only stack must infer
        dz = dep3[0].cpu().numpy()
        valid = al3[0].cpu().numpy() > 0.5
        lo_d, hi_d = math.log(0.15 * s), math.log(8.0 * s)
        dn = np.where(valid, 1 - np.clip((np.log(np.maximum(dz, 1e-3)) - lo_d) / (hi_d - lo_d), 0, 1), 0)
        dimg = Image.fromarray(np.where(valid[..., None], turbo(dn), np.array(BG, np.uint8))).resize((256, 144), Image.BILINEAR)
        frame_depth = dimg
        frame = Image.new("RGB", (1280, 720), BG)
        chase.paste(frame_depth, (12, 480 - 144 - 12))
        dch = ImageDraw.Draw(chase)
        dch.rectangle((12, 480 - 144 - 12, 12 + 255, 480 - 13), outline=(255, 255, 255), width=1)
        label(chase, "front depth from the splat", (20, 480 - 144 - 6), 13)
        frame.paste(chase, (0, 0))
        frame.paste(panel, (853, 0))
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
    from PIL import ImageFilter
    base_end = Image.fromarray(frames[-1]).filter(ImageFilter.GaussianBlur(8))
    for k in range(int(3.5 * a.fps)):
        fade = min(1.0, k / (0.6 * a.fps))
        im = base_end.point(lambda v: int(v * (1 - 0.6 * fade)))
        d = ImageDraw.Draw(im)
        d.text((640, 260 if a.end_notes else 300), "lap complete" if info.get("lap_complete") else "episode ended", font=big, fill=FG, anchor="mm")
        d.text((640, 320 if a.end_notes else 360), f"mean distance from centre line {100 * lat.mean():.1f} cm   ·   max {100 * lat.max():.1f} cm   ·   "
               f"{len(true_hist) * env.vp.dt:.1f} s", font=small, fill=FG, anchor="mm")
        d.text((640, 360 if a.end_notes else 400), "policy sees only camera pixels + speed  ·  " + a.scene_label, font=font(16), fill=DIM, anchor="mm")
        for j, line in enumerate(a.end_notes):
            d.text((640, 430 + 32 * j), line, font=font(19, bold=(j == 0)), fill=FG if j else ACC, anchor="mm")
        frames.append(np.asarray(im))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    _common.write_video(frames, a.out, fps=a.fps)
    import subprocess
    gif = os.path.splitext(a.out)[0] + "_preview.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.out, "-vf",
                    "fps=8,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                    gif], check=True)
    print(f"wrote {a.out} ({len(frames)} frames, {len(frames) / a.fps:.1f} s) and a GIF preview")


if __name__ == "__main__":
    main()
