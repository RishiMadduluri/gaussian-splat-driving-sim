"""Train a 3D Gaussian splat (gsplat) from a COLMAP model; report PSNR/SSIM on held-out frames.

usage: python train_splat.py <scene> <out> [--steps 30000] [--holdout-prefix offset_ recover_]

<scene> holds images/ and sparse/0/. Frames are undistorted first. Held out from training:
every --test-every-th frame, plus every frame whose name starts with a --holdout-prefix (use
this for whole passes that leave the main path). The two groups are scored separately,
because frames between training frames are much easier than an unseen pass.
"""
import argparse, json, math, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import DefaultStrategy, MCMCStrategy, export_splats, rasterization

C0 = 0.28209479177387814


def ssim(a, b, win):
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    f = lambda x: F.conv2d(x, win, padding=5, groups=3)
    ma, mb = f(a), f(b)
    va, vb, cov = f(a * a) - ma**2, f(b * b) - mb**2, f(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cov + 9e-4)) / ((ma**2 + mb**2 + 1e-4) * (va + vb + 9e-4))).mean()


def add_depth_prior(views, dev):
    """Dense inverse depth from Depth Anything V2 (small, Apache 2.0), fitted to each photo's COLMAP points.

    Plain floors and walls carry no texture, so photos alone leave their depth undecided."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    name = "depth-anything/Depth-Anything-V2-Small-hf"
    proc = AutoImageProcessor.from_pretrained(name); net = AutoModelForDepthEstimation.from_pretrained(name).to(dev).eval()
    err = []
    for v in views:
        if len(v["dep"]) < 30: continue
        with torch.no_grad():
            m = net(**proc(images=Image.fromarray(v["px"].numpy()), return_tensors="pt").to(dev)).predicted_depth[None]
        x = F.grid_sample(m, v["uv"][None, None], align_corners=False)[0, 0, 0]; y = 1 / v["dep"]
        ok = torch.ones_like(x, dtype=torch.bool)
        for _ in range(6):                      # least squares with outliers dropped
            A = torch.stack([x[ok], torch.ones_like(x[ok])], 1); k = torch.linalg.lstsq(A, y[ok][:, None]).solution[:, 0]
            e = (k[0] * x + k[1] - y).abs(); ok = e < 3 * e[ok].median().clamp_min(1e-4)
        rel = (e / y).median().item(); err.append(rel)
        if k[0] > 0 and rel < 0.08: v["prior"] = (k[0] * m[0, 0] + k[1]).half().cpu()
    print(f"depth prior: kept {sum('prior' in v for v in views)}/{len(views)} photos, median misfit {100 * np.median(err):.1f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--holdout-prefix", nargs="*", default=[])
    ap.add_argument("--max-splats", type=int, default=2_000_000)
    ap.add_argument("--sh", type=int, default=3)
    ap.add_argument("--images", default=None, help="image folder to use as is, e.g. images_2, for scenes that are already undistorted")
    ap.add_argument("--mcmc", action="store_true", help="MCMC densification: fixed splat budget, fewer floaters in large interiors")
    ap.add_argument("--views", type=Path, help="text file of image names to use (one per line); default: all")
    ap.add_argument("--near", type=float, default=0.01, help="training near plane (scene units); set it just under the closest the camera got to a surface")
    ap.add_argument("--depth-weight", type=float, default=0.0, help="weight of the inverse-depth loss on COLMAP points; stops haze in front of the cameras")
    ap.add_argument("--depth-prior", type=float, default=0.0, help="starting weight of a single-image depth prior (fades to 2%% of it); needs transformers")
    ap.add_argument("--max-angle", type=float, default=0.0, help="cap each splat's size at this fraction of its distance to the nearest camera, e.g. 0.1")
    ap.add_argument("--scene-scale", type=float, default=0, help="length that sets the position step size; default: camera extent. Use about the camera-to-surface distance for multi-room captures")
    ap.add_argument("--selftest", type=int, default=0, help="also export and score at this step and every 10,000 steps, to catch failures early")
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); dev = "cuda"
    a.out.mkdir(parents=True, exist_ok=True)

    if a.images:
        img_dir, model = a.scene / a.images, a.scene / "sparse/0"
    else:
        und = a.out / "undistorted"; img_dir, model = und / "images", und / "sparse"
        if not model.exists():
            pycolmap.undistort_images(und, a.scene / "sparse/0", a.scene / "images")
    rec = pycolmap.Reconstruction(model)
    if a.images and any(c.model.name not in ("PINHOLE", "SIMPLE_PINHOLE") for c in rec.cameras.values()):
        raise SystemExit("--images needs an undistorted (pinhole) model")

    def load(im):
        pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        w2c = np.eye(4); w2c[:3] = pose.matrix()
        cam = rec.cameras[im.camera_id]; K = np.array(cam.calibration_matrix())
        px = torch.from_numpy(np.array(Image.open(img_dir / im.name).convert("RGB")))
        K[0] *= px.shape[1] / cam.width; K[1] *= px.shape[0] / cam.height
        uv, dep = [], []
        for p2 in im.points2D if a.depth_weight or a.depth_prior else []:   # COLMAP points this photo really observed
            if p2.has_point3D():
                p3 = rec.points3D[p2.point3D_id]
                if p3.track.length() >= 3 and p3.error < 2:
                    z = (w2c[:3, :3] @ p3.xyz + w2c[:3, 3])[2]
                    if z > a.near: uv.append(p2.xy); dep.append(z)
        uv = np.array(uv, dtype=np.float32).reshape(-1, 2) * [2 / cam.width, 2 / cam.height] - 1   # grid_sample range
        return dict(name=im.name, uv=torch.tensor(uv, dtype=torch.float32, device=dev), dep=torch.tensor(np.array(dep), dtype=torch.float32, device=dev), w2c=torch.tensor(w2c, dtype=torch.float32, device=dev),
                    K=torch.tensor(K, dtype=torch.float32, device=dev), px=px)

    ims = sorted(rec.images.values(), key=lambda i: i.name)
    if a.views:
        keep = set(a.views.read_text().split()); ims = [i for i in ims if i.name in keep]
    with ThreadPoolExecutor(8) as ex:
        views = list(ex.map(load, ims))
    shifted = [v for v in views if v["name"].startswith(tuple(a.holdout_prefix))] if a.holdout_prefix else []
    ids = {id(v) for v in shifted}
    rest = [v for v in views if id(v) not in ids]
    test = rest[::a.test_every]
    train = [v for i, v in enumerate(rest) if i % a.test_every]
    cams = np.stack([np.linalg.inv(v["w2c"].cpu().numpy())[:3, 3] for v in train])
    scale = float(np.linalg.norm(cams - cams.mean(0), axis=1).max() * 1.1)
    print(f"camera extent {scale:.2f}, using {a.scene_scale or scale:.2f}", flush=True); scale = a.scene_scale or scale
    print(f"{len(train)} train, {len(test)} interpolation test, {len(shifted)} unseen-pass test", flush=True)

    good = [p for p in rec.points3D.values() if p.track.length() >= 3 and p.error < 2]
    if a.depth_prior: add_depth_prior(train, dev)
    pts = np.array([p.xyz for p in good]); rgb = np.array([p.color for p in good]) / 255
    near_cams = np.linalg.norm(pts - cams.mean(0), axis=1) < 4 * np.linalg.norm(cams - cams.mean(0), axis=1).max()
    pts, rgb = pts[near_cams], rgb[near_cams]
    camt = torch.tensor(cams, dtype=torch.float32, device=dev)
    xyz = torch.tensor(pts, dtype=torch.float32, device=dev)
    knn = torch.cat([torch.cdist(c, xyz).topk(4, largest=False).values[:, 1:] for c in xyz.split(1024)])
    n, nsh = len(xyz), (a.sh + 1) ** 2
    P = torch.nn.ParameterDict(dict(
        means=xyz, scales=knn.pow(2).mean(1).sqrt().clamp_min(1e-6).mul(0.1 if a.mcmc else 1.0).log()[:, None].repeat(1, 3),
        quats=F.normalize(torch.randn(n, 4, device=dev), dim=1),
        opacities=torch.full((n,), 0.0 if a.mcmc else math.log(0.1 / 0.9), device=dev),
        sh0=(torch.tensor(rgb, dtype=torch.float32, device=dev)[:, None] - 0.5) / C0,
        shN=torch.zeros(n, nsh - 1, 3, device=dev))).to(dev)
    lr = dict(means=1.6e-4 * scale, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
    opt = {k: torch.optim.Adam([{"params": P[k], "lr": lr[k], "name": k}], eps=1e-15) for k in P}
    sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], 0.01 ** (1 / a.steps))
    if a.mcmc:
        strat = MCMCStrategy(cap_max=a.max_splats, refine_stop_iter=int(a.steps * 0.83)); state = strat.initialize_state()
    else:
        strat = DefaultStrategy(refine_stop_iter=a.steps // 2); state = strat.initialize_state(scene_scale=scale)
    strat.check_sanity(P, opt)
    g = torch.exp(-(torch.arange(11.0) - 5) ** 2 / (2 * 1.5**2)); g = g / g.sum()
    win = (g[:, None] * g[None]).expand(3, 1, 11, 11).contiguous().to(dev)

    def render(v, sh, depth=False):
        h, w = v["px"].shape[:2]
        out, _, info = rasterization(P["means"], P["quats"], P["scales"].exp(), P["opacities"].sigmoid(),
                                     torch.cat([P["sh0"], P["shN"]], 1), v["w2c"][None], v["K"][None],
                                     w, h, sh_degree=sh, packed=False, near_plane=a.near,
                                     render_mode="RGB+ED" if depth else "RGB")
        return out[0], info

    def finish(step, limit):
        export_splats(*(P[k].detach() for k in ("means", "scales", "quats", "opacities", "sh0", "shN")), format="ply",
                      save_to=str(a.out / "splat.ply"))
        res = dict(scene=a.scene.name, steps=step, splats=len(P["means"]), seconds=round(time.time() - t0),
                   gpu=torch.cuda.get_device_name(), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   n_train=len(train))
        with torch.no_grad():
            for tag, group in (("train_views", train[::max(1, len(train) // 20)]), ("interpolation", test), ("unseen_pass", shifted)):
                rows = []
                (a.out / tag).mkdir(exist_ok=True)
                for v in (group[::max(1, len(group) // limit)] if limit else group):
                    img = render(v, a.sh)[0].clamp(0, 1); gt = v["px"].to(dev).float() / 255
                    rows.append((v["name"], -10 * math.log10(F.mse_loss(img, gt).item()), ssim(img, gt, win).item()))
                    pair = (torch.cat([gt, img], 1) * 255).byte().cpu().numpy()   # real | render
                    Image.fromarray(pair).save(a.out / tag / v["name"].replace("/", "_"))
                if rows:
                    res[tag] = dict(n=len(rows), psnr=round(float(np.mean([r[1] for r in rows])), 2),
                                    ssim=round(float(np.mean([r[2] for r in rows])), 3),
                                    per_frame=[(r[0], round(r[1], 2), round(r[2], 3)) for r in rows])
        (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
        print({k: ({x: y for x, y in v.items() if x != "per_frame"} if isinstance(v, dict) else v) for k, v in res.items()})

    t0 = time.time()
    for step in range(a.steps):
        v = train[np.random.randint(len(train))]; gt = v["px"].to(dev).float() / 255
        use_d = (a.depth_weight > 0 and len(v["dep"]) > 0) or "prior" in v
        img, info = render(v, min(step // 1000, a.sh), use_d)
        img, dimg = img[..., :3], img[..., 3:]
        if not a.mcmc: strat.step_pre_backward(P, opt, state, step, info)
        loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1 - ssim(img, gt, win))
        if a.mcmc: loss = loss + 0.01 * P["opacities"].sigmoid().mean() + 0.01 * P["scales"].exp().mean()
        if use_d:
            d = F.grid_sample(dimg.permute(2, 0, 1)[None], v["uv"][None, None], align_corners=False)[0, 0, 0]
            loss = loss + a.depth_weight * (torch.where(d > 0, 1 / d.clamp_min(1e-3), 0) - 1 / v["dep"]).abs().mean()
            if "prior" in v:
                q = F.interpolate(v["prior"].to(dev).float()[None, None], dimg.shape[:2], mode="bilinear")[0, 0]
                r_ = torch.where(dimg[..., 0] > 0, 1 / dimg[..., 0].clamp_min(1e-3), 0)
                loss = loss + a.depth_prior * 0.02 ** (step / a.steps) * ((r_ - q).abs() * (q > 0)).mean()
        loss.backward()
        for o in opt.values(): o.step(); o.zero_grad(set_to_none=True)
        sched.step()
        if a.mcmc:
            strat.step_post_backward(P, opt, state, step, info, lr=sched.get_last_lr()[0])
        elif len(P["means"]) < a.max_splats or step >= strat.refine_stop_iter:
            strat.step_post_backward(P, opt, state, step, info, packed=False)
        if a.max_angle and step % 100 == 0:
            with torch.no_grad():
                dist = torch.cat([torch.cdist(c, camt).min(1).values for c in P["means"].split(65536)])
                P["scales"].data.clamp_(max=(a.max_angle * dist.clamp_min(a.near)).log()[:, None])
        if a.selftest and (step == a.selftest or (step and step % 10000 == 0)): finish(step, 12)
        if step % 1000 == 0:
            print(f"{step} loss {loss.item():.4f} splats {len(P['means'])} {time.time() - t0:.0f}s", flush=True)
    finish(a.steps, None)
    print("TRAIN_OK")


if __name__ == "__main__":
    main()
