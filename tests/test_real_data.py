"""Checks for the real-data tools: interval coverage, COLMAP reading, route building, camera augmentation."""
import os
import struct
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]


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


def test_route_from_a_driven_loop():
    from tum_scene import loop_from, near
    from splatdrive.track import Track
    a = np.linspace(0, 2 * np.pi, 80, endpoint=False); p, L, r = loop_from(2 * np.c_[np.cos(a), np.sin(a)], 6)
    assert abs(r - 2) < 0.1 and abs(L - 4 * np.pi) < 0.3
    t = Track(p, 0.4); xy = np.array([[2.0, 0], [2.0, 0], [3.0, 0]]); yaw = np.radians([90, -90, 90])
    assert near(t, xy, yaw, 0.4, 30).tolist() == [True, False, False]


def test_camera_augmentation_keeps_shape_and_range():
    from splatdrive.augment import camera_aug
    torch.manual_seed(0); x = torch.rand(6, 3, 3, 24, 32); y = camera_aug(x)
    assert y.shape == x.shape and 0 <= float(y.min()) and float(y.max()) <= 1
    d = (y - x).abs().mean((1, 2, 3, 4)); assert (d > 0.01).all() and (d < 0.4).all()
