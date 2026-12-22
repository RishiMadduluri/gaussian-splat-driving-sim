"""Checks for the real-data tools: interval coverage, COLMAP reading, route building, camera augmentation."""
import os
import struct
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "demo")]


def test_block_interval_covers_the_true_mean_of_correlated_frames():
    from real_frame_policy_test import block_ci
    r = np.random.default_rng(1); hit = 0
    for _ in range(400):
        e = r.normal(size=219)
        for i in range(1, 219): e[i] += 0.7 * e[i - 1]
        lo, hi = block_ci(e); hit += lo < 0 < hi
    assert 0.91 < hit / 400 < 0.985      # frame-by-frame intervals cover only about 0.6 here


def test_colmap_reader(tmp_path):
    from splatdrive.colmap_io import read_model
    (tmp_path / "cameras.bin").write_bytes(struct.pack("<Q", 1) + struct.pack("<iiQQ4d", 1, 1, 640, 480, 500, 501, 320, 240))
    q = (np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4))       # 90 degrees about z
    img = lambda i, n: struct.pack("<i7di", i, *q, 1, 2, 3, 1) + n + b"\0" + struct.pack("<Q", 1) + struct.pack("<ddq", 5, 6, 1)
    (tmp_path / "images.bin").write_bytes(struct.pack("<Q", 2) + img(1, b"b.png") + img(2, b"a.png"))
    (tmp_path / "points3D.bin").write_bytes(struct.pack("<Q", 1) + struct.pack("<Q3d3BdQ", 1, 7, 8, 9, 10, 20, 30, 0.5, 2) + struct.pack("<4i", 1, 0, 2, 0))
    m = read_model(str(tmp_path))
    assert m["names"] == ["a.png", "b.png"] and m["cameras"][1][1:3] == (640, 480)
    assert np.allclose(m["R"][0] @ [1, 0, 0], [0, 1, 0]) and np.allclose(m["t"][1], [1, 2, 3])
    assert np.allclose(m["xyz"], [[7, 8, 9]]) and m["rgb"].tolist() == [[10, 20, 30]] and m["track_len"].tolist() == [2]


def test_route_from_a_driven_path():
    from tum_scene import near, smooth_path
    from splatdrive.track import Track
    a = np.linspace(0, np.pi, 40); p, L, r = smooth_path(2 * np.c_[np.cos(a), np.sin(a)], 6)
    assert abs(r - 2) < 0.2 and 5.2 < L < 6.4      # smoothing trims the ends
    assert len(Track(p, 0.4, closed=False).edges()[0]) == len(Track(p, 0.4, closed=False).heading)
    t = Track(p, 0.4, closed=False); xy = np.array([[0, 2.0], [0, 2.0], [0, 3.0], [2.0, -3.0]]); yaw = np.radians([180, 0, 180, 90])
    assert near(t, xy, yaw, 0.4, 30).tolist() == [True, False, False, False]      # last: far before the start


def test_camera_augmentation_keeps_shape_and_range():
    from splatdrive.augment import camera_aug
    torch.manual_seed(0); x = torch.rand(6, 3, 3, 24, 32); y = camera_aug(x)
    assert y.shape == x.shape and 0 <= float(y.min()) and float(y.max()) <= 1
    d = (y - x).abs().mean((1, 2, 3, 4)); assert (d > 0.01).all() and (d < 0.4).all()


def test_floor_bake_recovers_the_pattern_and_ignores_blocked_views():
    from bake_floor import FloorBaker
    from make_shots import look
    n = 60; a = (np.arange(n) + .5) / n - .5; gx, gy = np.meshgrid(a, a); X = torch.tensor(np.c_[gx.ravel(), gy.ravel(), 0 * gx.ravel()], dtype=torch.float32)
    tone = lambda x, y: 0.5 + 0.3 * torch.sign(torch.sin(x * 25) * torch.sin(y * 25)); B = FloorBaker(X); W, H, f = 640, 480, 500.0
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    for k in range(9):
        c = look([1.1 * np.cos(k), 1.1 * np.sin(k), 1.3], [0, 0, 0]); V = torch.tensor(np.linalg.inv(c), dtype=torch.float32); c = torch.tensor(c, dtype=torch.float32)
        v, u = torch.meshgrid(torch.arange(H) + .5, torch.arange(W) + .5, indexing="ij"); d = torch.stack([(u - W / 2) / f, (v - H / 2) / f, torch.ones_like(u)], -1) @ c[:3, :3].T
        t = -c[2, 3] / d[..., 2]; img = tone(c[0, 3] + t * d[..., 0], c[1, 3] + t * d[..., 1]).expand(3, H, W)
        blocked = k >= 6; B.add(torch.zeros(3, H, W) if blocked else img, K, V, torch.full((H // 4, W // 4), 0.4) if blocked else torch.where(t > 0, t, 99.)[::4, ::4])
    c, bare = B.result(); inner = (X[:, :2].abs() < 0.45).all(1)
    assert bare[inner].all() and (c[inner, 0] - tone(X[:, 0], X[:, 1])[inner]).abs().median() < 0.05


def test_stray_splats_are_not_walls_but_dense_ones_are():
    from types import SimpleNamespace
    from splatdrive import Gaussians
    from splatdrive.mj_scene import splat_heightfield
    from splatdrive.track import Track
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False); tr = Track(2 * np.c_[np.cos(a), np.sin(a)], 0.2)
    P = np.array([[2.25, 0, .1]] * 9 + [[2.5, 0, .1]] * 9 + [[-2.5, 0, .1]] + [[0, 2.5, .6]] * 9); n = len(P); t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    g = Gaussians(t(P), t([[1, 0, 0, 0]] * n), torch.full((n, 3), -5.0), torch.full((n,), 4.0), torch.zeros(n, 3))

    def solid(x, y=0.0, **meta):
        h = splat_heightfield(SimpleNamespace(meta=meta, g=g, track=tr, ground_z=0.0)); H = np.reshape(h["data"], (h["nrow"], h["ncol"]))
        lo = np.array(h["pos"][:2]) - h["size"][:2]; i = ((np.array([x, y]) - lo) / h["cell"]).astype(int); return H[i[1], i[0]] > 0
    assert solid(2.25) and solid(2.5) and solid(-2.5)
    k = dict(hf_min_splats=3, lane_margin_m=0.06); assert solid(2.5, **k) and not solid(2.25, **k) and not solid(-2.5, **k)
    assert solid(0, 2.5) and not solid(0, 2.5, hf_max_height=0.3)      # a shelf at 60 cm does not block a 15 cm car


def test_a_car_that_cannot_move_ends_the_episode_as_a_crash():
    from splatdrive import Gaussians, Rig, Scene
    from splatdrive.env import SplatDriveEnv
    from splatdrive.track import Track
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False); t = lambda v: torch.tensor(v, dtype=torch.float32)
    g = Gaussians(t([[0., 0, .1]]), t([[1., 0, 0, 0]]), t([[-5.] * 3]), t([4.]), torch.zeros(1, 3))
    e = SplatDriveEnv(Scene(g, Track(2 * np.c_[np.cos(a), np.sin(a)], 0.2), {"scale": 1.0}), Rig.preset("front", 32, 24)); e.reset(options={"s0": 0.0}); real = e.car.step

    def pinned(steer, speed): real(steer, 0.0); e.car.v = 0.0
    e.car.step = pinned; n = 0
    while True:
        _, _, term, trunc, info = e.step(np.array([0.0, 0.5])); n += 1
        if term or trunc: break
    assert term and info["stuck"] and info["crashed"] and n * e.vp.dt < 1.2


def test_pooling_averages_seeds_before_counting_samples():
    from pool_real_frames import pool
    r = np.random.default_rng(0); d = r.normal(5, 1, (1, 80)); one, copies = pool([d]), pool([np.repeat(d, 3, 0)])
    assert one == copies and one["blocks"] == 4 and one["ci95"][0] < 5 < one["ci95"][1]
