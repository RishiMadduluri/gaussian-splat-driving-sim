"""Circuit scenes: the fit must keep the real layout, be steerable, and leave a free road. No network needed."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from splatdrive.env import VehicleParams
from splatdrive.mj_scene import splat_heightfield
from splatdrive.scene import Scene
from splatdrive.scene_f1 import _even, curvature, fit_circuit, make_circuit


def hairpins():
    """A made-up 4 km circuit with two hairpins far tighter than the small car can steer."""
    c = np.array([[0, 0], [900, 0], [965, 60], [900, 120], [420, 130], [320, 230], [420, 340], [900, 400], [965, 460], [900, 520], [0, 480], [-120, 240]], float)
    return _even(c, 5.0)


@pytest.fixture(scope="module")
def fitted():
    return fit_circuit(hairpins())


def test_fit_is_steerable_and_keeps_the_layout(fitted):
    raw = hairpins(); xy, info = fitted; vp = VehicleParams(); tightest = vp.wheelbase / np.tan(np.radians(vp.max_steer_deg))
    assert 1 / np.abs(curvature(xy)).max() > 1.2 * tightest
    L = np.hypot(*np.diff(np.vstack([raw, raw[:1]]), axis=0).T).sum(); ref = raw / float(info["miniature"][2:]); ref = ref - ref.min(0) + xy.min(0)
    assert np.median(cKDTree(xy).query(ref)[0]) < 0.30 and info["max_shift_cm"] <= 50 and info["nearest_roads_m"] >= 0.9 and L > 0


def test_scene_road_is_clear_and_walled(fitted):
    xy, _ = fitted; g, tr = make_circuit(xy, seed=1, density=0.06); sc = Scene(g, tr, dict(scale=1.0, hf_max_height=0.3)); hf = splat_heightfield(sc, cell=0.06)
    H = np.array(hf["data"]).reshape(hf["nrow"], hf["ncol"]); iy, ix = np.nonzero(H > 0); p = np.c_[ix + .5, iy + .5] * hf["cell"] + np.array(hf["pos"][:2]) - hf["size"][:2]
    d = cKDTree(tr.xy).query(p)[0]; assert d.min() > tr.half_width + 0.10                                   # nothing solid on or right beside the road
    assert (np.abs(d - (tr.half_width + .62)) < .1).sum() > 0.5 * tr.length / hf["cell"]                      # barriers along most of the lap
