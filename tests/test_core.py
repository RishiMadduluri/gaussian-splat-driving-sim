"""Fast checks of the geometry and renderer.  Run: python -m pytest -q tests"""
import importlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from splatdrive import Gaussians, Rig, Track, Vehicle, VehicleParams, render  # noqa: E402
from splatdrive.gaussians import SH_C0  # noqa: E402

R = importlib.import_module("splatdrive.render")


def one_gaussian(pos, rgb=(1, 0, 0), s=0.05, op=0.9):
    t = lambda a: torch.tensor([a], dtype=torch.float32)
    return Gaussians(t(pos), t([1, 0, 0, 0]), t([np.log(s)] * 3), t(np.log(op / (1 - op))), t([(c - 0.5) / SH_C0 for c in rgb]))


def test_front_camera_looks_forward_and_projects_center():
    rig = Rig.preset("front", 64, 48)
    rig.cams[0].pitch_deg = 0.0
    c = rig.cams[0]
    g = one_gaussian([c.x + 2.0, 0.0, c.z])  # 2 m straight ahead, at lens height
    V, K = rig.viewmats_Ks(0, 0, 0)
    p = R.project(g, V[0], K[0], 64, 48, 0.02, 100)
    assert p["idx"].numel() == 1
    assert abs(float(p["u"]) - 32) < 1e-3 and abs(float(p["v"]) - 24) < 1e-3
    assert abs(float(p["z"]) - 2.0) < 1e-5


def test_left_is_left():
    rig = Rig.preset("front", 64, 48)
    g = one_gaussian([2.0, 0.5, 0.15])  # ahead and to the LEFT (+y)
    V, K = rig.viewmats_Ks(0, 0, 0)
    assert float(R.project(g, V[0], K[0], 64, 48, 0.02, 100)["u"]) < 32


@pytest.mark.parametrize("pos", [[1.5, 0.1, 0.2], [3.0, -0.4, 0.05]])
def test_vectorised_matches_reference(pos):
    rng = np.random.default_rng(0)
    gs = [one_gaussian(list(np.array(pos) + rng.normal(0, 0.1, 3)), tuple(rng.uniform(0, 1, 3)), rng.uniform(0.02, 0.2)) for _ in range(60)]
    g = Gaussians.concat(gs)
    rig = Rig.preset("3cam", 48, 36)
    V, K = rig.viewmats_Ks(0, 0, 0)
    bg = torch.tensor([0.55, 0.7, 0.9])
    for i in range(3):  # same tile size -> same 3-sigma truncation -> same image
        a = R._render_torch_vec(g, V[i], K[i], 48, 36, bg, 0.02, 100, tile=16)
        b = R._render_torch(g, V[i], K[i], 48, 36, bg, 0.02, 100, tile=16)
        for x, y in zip(a, b):
            assert torch.allclose(x, y, atol=2e-4)
    # the public entry point (adaptive tile) agrees to ~3-sigma truncation error
    a = render(g, V, K, 48, 36, backend="torch")
    b = render(g, V, K, 48, 36, backend="torch_loop")
    assert (a[0] - b[0]).abs().max() < 0.03


def test_track_lateral_sign_and_length():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    tr = Track(np.stack([np.cos(t), np.sin(t)], 1) * 2.0, 0.3)  # CCW circle r=2
    assert abs(tr.length - 2 * np.pi * 2) < 0.01
    s, lat, _ = tr.project(np.array([[1.5, 0.0], [2.5, 0.0]]))  # inside is LEFT of CCW travel
    assert lat[0] > 0.49 and lat[1] < -0.49


def test_bicycle_turning_radius():
    p = VehicleParams(steer_tau=1e-3, dt=0.01)
    car = Vehicle(p)
    car.reset(0, 0, 0, 1.0)
    pts = []
    for _ in range(2000):
        car.step(1.0, 1.0)
        pts.append((car.x, car.y))
    pts = np.array(pts)
    r_expected = p.wheelbase / np.tan(np.deg2rad(p.max_steer_deg))
    c = pts.mean(0)
    assert abs(np.linalg.norm(pts - c, axis=1).mean() - r_expected) < 0.02


def test_align_recovers_metric_ground(tmp_path):
    """Synthetic scene -> random similarity frame (fake COLMAP) -> align_scene -> back to metric, z-up."""
    py = sys.executable
    scene = tmp_path / "gt"
    subprocess.run([py, f"{ROOT}/scripts/make_synthetic_scene.py", "--out", str(scene), "--density", "0.3"], check=True)
    fake = tmp_path / "fake"
    subprocess.run([py, f"{ROOT}/scripts/make_fake_capture.py", "--scene", str(scene), "--out", str(fake)], check=True)
    out = tmp_path / "aligned"
    subprocess.run([py, f"{ROOT}/scripts/align_scene.py", "--ply", str(fake / "recon.ply"), "--colmap", str(fake / "sparse/0"),
                    "--cam-height", "0.15", "--half-width", "0.5", "--out", str(out)], check=True)
    meta = json.load(open(out / "scene.json"))
    truth = json.load(open(fake / "truth.json"))
    T_wr = np.array(meta["T_world_from_ply"])
    T_rw = np.array(truth["T_recon_from_world"])
    M = T_wr @ T_rw  # GT world -> aligned world; should be a z-rotation + xy shift, scale 1
    s = np.cbrt(np.linalg.det(M[:3, :3]))
    assert abs(s - 1) < 0.03, s
    assert abs(M[2, 2] / s - 1) < 1e-3          # z maps to z (gravity found)
    assert abs(M[2, 3]) < 0.01                   # ground at z = 0 (within 1 cm)
    tr_gt = json.load(open(scene / "track.json"))["length_m"]
    tr_al = json.load(open(out / "track.json"))["length_m"]
    assert abs(tr_al - tr_gt) / tr_gt < 0.05


def test_lidar_hits_a_wall_at_the_right_range():
    """A wall of Gaussians 2 m ahead (x = 2): the forward beam reads ~2 m, the side beams ~2/cos."""
    from splatdrive.scene import Scene
    from splatdrive.sensors import lidar_2d
    ys, zs = np.meshgrid(np.arange(-3, 3, 0.02), np.arange(0, 0.4, 0.02))
    n = ys.size
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    g = Gaussians(t(np.stack([np.full(n, 2.0), ys.ravel(), zs.ravel()], 1)), t(np.tile([1, 0, 0, 0], (n, 1))),
                  t(np.full((n, 3), np.log(0.015))), t(np.full(n, 4.0)), t(np.zeros((n, 3))))
    sc = Scene(g, Track(np.array([[0, 0], [5, 0]]), 0.5, closed=False), {"bg": [0.5, 0.5, 0.5]})
    ang, rng_ = lidar_2d(sc, 0, 0, 0, height=0.12, beams=360, backend="torch")
    fwd = rng_[np.argmin(np.abs(ang))]
    assert abs(fwd - 2.0) < 0.05, fwd
    a30 = rng_[np.argmin(np.abs(ang - np.radians(30)))]
    assert abs(a30 - 2.0 / np.cos(np.radians(30))) < 0.08, a30
    assert np.isinf(rng_[np.argmin(np.abs(np.abs(ang) - np.pi))])  # nothing behind


mujoco = pytest.importorskip("mujoco")


def test_mujoco_car_tracks_speed_and_turns_like_a_bicycle():
    from splatdrive.mj_vehicle import MujocoVehicle
    p = VehicleParams()
    car = MujocoVehicle(p)
    car.reset(0, 0, 0, 0)
    for _ in range(40):
        car.step(0.0, 1.5)
    assert abs(car.v - 1.5) < 0.05 and abs(car.y) < 1e-3
    car.reset(0, 0, 0, 0.5)
    pts = []
    for _ in range(300):
        car.step(1.0, 0.5)
        pts.append((car.x, car.y))
    pts = np.array(pts[100:])
    r = np.linalg.norm(pts - pts.mean(0), axis=1).mean()
    r_kin = p.wheelbase / np.tan(np.deg2rad(p.max_steer_deg))
    assert r_kin < r < 1.3 * r_kin  # tyre compliance -> a little understeer, never oversteer at low speed


def test_mujoco_low_friction_spins_out_but_high_friction_holds():
    from splatdrive.mj_vehicle import MujocoVehicle
    p = VehicleParams()
    out = {}
    for mu in (1.0, 0.1):
        car = MujocoVehicle(p, friction=mu)
        car.reset(0, 0, 0, 2.0)
        yaw_rates = []
        for _ in range(30):
            car.step(1.0, 2.0)
            yaw_rates.append(car.yaw_rate)
        out[mu] = np.mean(np.abs(yaw_rates[10:]))
    expected = 2.0 / (p.wheelbase / np.tan(np.deg2rad(p.max_steer_deg)))  # v / R without slip
    assert out[1.0] > 0.6 * expected and out[0.1] < 0.6 * out[1.0]


def test_splat_obstacles_become_mujoco_crashes(tmp_path):
    from splatdrive.mj_scene import splat_heightfield
    from splatdrive.mj_vehicle import MujocoVehicle
    from splatdrive.scene import Scene
    ys, zs = np.meshgrid(np.arange(-1, 1, 0.02), np.arange(0, 0.3, 0.02))
    n = ys.size
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    wall = Gaussians(t(np.stack([np.full(n, 2.5), ys.ravel(), zs.ravel()], 1)), t(np.tile([1, 0, 0, 0], (n, 1))),
                     t(np.full((n, 3), np.log(0.015))), t(np.full(n, 4.0)), t(np.zeros((n, 3))))
    sc = Scene(wall, Track(np.array([[0, -3], [0, 3]]), 0.3, closed=False), {"bg": [0.5, 0.5, 0.5]})
    hf = splat_heightfield(sc, margin=3.0)
    car = MujocoVehicle(VehicleParams(), hfield=hf)
    car.reset(1.0, 0.0, 0.0, 1.0)  # 1.5 m from the wall, driving at it
    crashed = False
    for _ in range(60):
        car.step(0.0, 1.0)
        crashed |= car.crashed
    assert crashed and car.x < 2.5


def test_varying_width_from_side_passes(tmp_path):
    """Basement-style corridor: width changes along the route; align_scene recovers it from side passes."""
    py = sys.executable
    scene = tmp_path / "basement"
    subprocess.run([py, f"{ROOT}/scripts/make_synthetic_scene.py", "--out", str(scene), "--density", "0.3", "--varying-width"], check=True)
    fake = tmp_path / "fake"
    subprocess.run([py, f"{ROOT}/scripts/make_fake_capture.py", "--scene", str(scene), "--out", str(fake), "--side-passes", "0.8"], check=True)
    out = tmp_path / "aligned"
    subprocess.run([py, f"{ROOT}/scripts/align_scene.py", "--ply", str(fake / "recon.ply"), "--colmap", str(fake / "sparse/0"),
                    "--cam-height", "0.15", "--route-tags", "center", "--width-from-passes", "0.05", "--out", str(out)], check=True)
    gt, al = Track.load(str(scene / "track.json")), Track.load(str(out / "track.json"))
    assert gt.varying_width and al.varying_width
    ss = np.linspace(0, gt.length, 60, endpoint=False)
    expect = 0.8 * gt.half_width_at(ss) + 0.05
    # aligned route starts at the first centre camera, which is s=0 of the GT track
    got = al.half_width_at(ss * al.length / gt.length)
    assert np.corrcoef(expect, got)[0, 1] > 0.9
    assert np.median(np.abs(expect - got)) < 0.05


def test_wilson_interval():
    from splatdrive.evaluate import wilson
    lo, hi = wilson(6, 6)
    assert abs(lo - 0.61) < 0.01 and hi > 0.999


def test_real_frame_warp_identity_and_rotation():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from real_frame_policy_test import warp_to_slot
    rng = np.random.default_rng(0)
    img = torch.tensor(rng.random((48, 64, 3)), dtype=torch.float32)
    K = np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]])
    R = np.eye(3)
    out, inside = warp_to_slot(img, K, R, K, R, 64, 48)
    assert inside.all() and torch.allclose(out, img, atol=1e-4)
    # a virtual camera with half the focal length sees a wider view: the centre pixel still matches
    K2 = K.copy()
    K2[0, 0] = K2[1, 1] = 25.0
    yy, xx = torch.meshgrid(torch.arange(48.0), torch.arange(64.0), indexing="ij")
    smooth = torch.stack([xx / 64, yy / 48, 0.5 * torch.ones_like(xx)], -1)
    out2, inside2 = warp_to_slot(smooth, K, R, K2, R, 64, 48)
    assert inside2[24, 32] and not inside2.all()
    assert torch.allclose(out2[24, 32], smooth[24, 32], atol=0.03)
