"""A drivable scene on disk:

scenes/<name>/
  scene.ply            Gaussian splat (any 3DGS-format PLY)
  scene.json           {"T_world_from_ply": 4x4, "bg": [r,g,b], "ground_z": 0, "scale_preset": "rc"|"car", ...}
  track.json           drivable centreline in WORLD coords (metric, z up)
  capture_cams.npy     (optional) (N,4,4) camera->world poses of the frames used to
                        build the splat, in WORLD coords -> used for the novelty score
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from .gaussians import Gaussians, load_ply, save_ply
from .track import Track


class Scene:
    def __init__(self, gaussians: Gaussians, track: Track, meta: dict, capture_cams: np.ndarray | None = None):
        self.g = gaussians
        self.track = track
        self.meta = meta
        self.capture_cams = capture_cams
        self.bg = tuple(meta.get("bg", (0.55, 0.70, 0.90)))
        self.ground_z = float(meta.get("ground_z", 0.0))

    @staticmethod
    def load(path: str, device: str = "cpu") -> "Scene":
        meta = json.load(open(os.path.join(path, "scene.json")))
        g = load_ply(os.path.join(path, meta.get("ply", "scene.ply")), device=device, max_sh_degree=meta.get("max_sh_degree"))
        T = np.asarray(meta.get("T_world_from_ply", np.eye(4)))
        if not np.allclose(T, np.eye(4)):
            g = g.transformed(T)
        if meta.get("crop_radius"):
            c = torch.tensor(meta.get("crop_center", [0, 0, 0]), dtype=torch.float32, device=device)
            g = g.subset((g.means - c).norm(dim=1) < float(meta["crop_radius"]))
        track = Track.load(os.path.join(path, "track.json"))
        cc = os.path.join(path, "capture_cams.npy")
        return Scene(g, track, meta, np.load(cc) if os.path.exists(cc) else None)

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        save_ply(self.g, os.path.join(path, "scene.ply"))
        meta = dict(self.meta)
        meta.setdefault("T_world_from_ply", np.eye(4).tolist())
        json.dump(meta, open(os.path.join(path, "scene.json"), "w"), indent=2)
        self.track.save(os.path.join(path, "track.json"))
        if self.capture_cams is not None:
            np.save(os.path.join(path, "capture_cams.npy"), self.capture_cams)

    # -----------------------------------------------------------------
    def novelty(self, cam_to_world: np.ndarray, pos_scale: float = 1.0, ang_scale_deg: float = 30.0) -> np.ndarray:
        """How far each query camera is from the nearest capture camera.

        score = min_i ( |c - c_i| / pos_scale + angle(z, z_i) / ang_scale ).
        ~0 = a view the splat was trained on; >1 = expect artifacts.
        Returns zeros if the scene has no capture poses (synthetic GT scenes).
        """
        if self.capture_cams is None:
            return np.zeros(len(cam_to_world))
        cc = self.capture_cams
        d = np.linalg.norm(cam_to_world[:, None, :3, 3] - cc[None, :, :3, 3], axis=-1) / pos_scale
        cosang = np.clip((cam_to_world[:, None, :3, 2] * cc[None, :, :3, 2]).sum(-1), -1, 1)
        a = np.degrees(np.arccos(cosang)) / ang_scale_deg
        return (d + a).min(1)
