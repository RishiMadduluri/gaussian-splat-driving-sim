"""Read COLMAP binary models with numpy only (pycolmap and torch each ship an OpenMP runtime and clash on macOS)."""
from __future__ import annotations

import os
import struct

import numpy as np

_N_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_model(path: str) -> dict:
    """names, R (N,3,3) and t (N,3) world->camera, cam_id, cameras {id: (model, w, h, params)}, xyz, rgb, track_len."""
    b = open(os.path.join(path, "cameras.bin"), "rb").read()
    n, p, cams = struct.unpack_from("<Q", b)[0], 8, {}
    for _ in range(n):
        cid, model, w, h = struct.unpack_from("<iiQQ", b, p); p += 24
        k = _N_PARAMS[model]; cams[cid] = (model, w, h, np.frombuffer(b, "<f8", k, p).copy()); p += 8 * k
    b = open(os.path.join(path, "images.bin"), "rb").read()
    n, p, names, R, t, cam = struct.unpack_from("<Q", b)[0], 8, [], [], [], []
    for _ in range(n):
        v = struct.unpack_from("<i7di", b, p); p += 64
        e = b.index(b"\0", p); names.append(b[p:e].decode()); p = e + 1
        p += 8 + 24 * struct.unpack_from("<Q", b, p)[0]
        R.append(quat_to_R(v[1:5])); t.append(v[5:8]); cam.append(v[8])
    b = open(os.path.join(path, "points3D.bin"), "rb").read()
    n, p = struct.unpack_from("<Q", b)[0], 8
    xyz, rgb, tl = np.zeros((n, 3)), np.zeros((n, 3), np.uint8), np.zeros(n, int)
    for i in range(n):
        v = struct.unpack_from("<Q3d3BdQ", b, p); p += 51 + 8 * v[8]
        xyz[i], rgb[i], tl[i] = v[1:4], v[4:7], v[8]
    o = np.argsort(names)
    return dict(names=[names[i] for i in o], R=np.array(R)[o], t=np.array(t)[o], cam_id=np.array(cam)[o], cameras=cams,
                xyz=xyz, rgb=rgb, track_len=tl)
