"""Multi-camera rig: several cheap cameras bolted to the car at known poses.

Body frame: x forward, y left, z up, origin on the ground under the rear axle.
Camera frame: OpenCV (x right, y down, z forward).
yaw_deg > 0 turns a camera to the left; pitch_deg > 0 tilts it down.
The same JSON describes the real car's rig later, so sim and car match.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

R_BODY_FROM_CV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


@dataclass
class CameraSpec:
    name: str
    x: float
    y: float
    z: float
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    hfov_deg: float = 100.0
    width: int = 96
    height: int = 72

    def K(self) -> np.ndarray:
        fx = 0.5 * self.width / math.tan(math.radians(self.hfov_deg) / 2)
        return np.array([[fx, 0, self.width / 2], [0, fx, self.height / 2], [0, 0, 1.0]])

    def R_body_from_cam(self) -> np.ndarray:
        return rot_z(math.radians(self.yaw_deg)) @ rot_y(math.radians(self.pitch_deg)) @ R_BODY_FROM_CV


class Rig:
    def __init__(self, cams: list[CameraSpec]):
        self.cams = cams
        assert len({(c.width, c.height) for c in cams}) == 1, "all cameras share one resolution (batched render)"

    @property
    def W(self):
        return self.cams[0].width

    @property
    def H(self):
        return self.cams[0].height

    @staticmethod
    def preset(name: str, width: int = 96, height: int = 72, scale: float = 1.0) -> "Rig":
        h = 0.15 * scale
        if name == "front":
            cams = [CameraSpec("front", 0.20 * scale, 0, h, 0, 8, 110)]
        elif name == "3cam":   # cheap Tesla-ish layout: front + two side-forward cameras
            cams = [CameraSpec("front", 0.20 * scale, 0.0, h, 0, 8, 100),
                    CameraSpec("left", 0.15 * scale, 0.05 * scale, h, 65, 8, 100),
                    CameraSpec("right", 0.15 * scale, -0.05 * scale, h, -65, 8, 100)]
        elif name == "4cam":   # surround: front, back, left, right
            cams = [CameraSpec("front", 0.20 * scale, 0, h, 0, 8, 110), CameraSpec("rear", -0.05 * scale, 0, h, 180, 8, 110),
                    CameraSpec("left", 0.08 * scale, 0.06 * scale, h, 90, 8, 110), CameraSpec("right", 0.08 * scale, -0.06 * scale, h, -90, 8, 110)]
        else:
            raise ValueError(name)
        for c in cams:
            c.width, c.height = width, height
        return Rig(cams)

    @staticmethod
    def load(path: str) -> "Rig":
        return Rig([CameraSpec(**c) for c in json.load(open(path))["cameras"]])

    def save(self, path: str):
        json.dump({"cameras": [asdict(c) for c in self.cams]}, open(path, "w"), indent=2)

    # -----------------------------------------------------------------
    def world_from_cams(self, x: float, y: float, yaw: float, ground_z: float = 0.0) -> np.ndarray:
        """(C,4,4) camera->world for a vehicle at (x,y,yaw)."""
        Rwb = rot_z(yaw)
        out = []
        for c in self.cams:
            T = np.eye(4)
            T[:3, :3] = Rwb @ c.R_body_from_cam()
            T[:3, 3] = np.array([x, y, ground_z]) + Rwb @ np.array([c.x, c.y, c.z])
            out.append(T)
        return np.stack(out)

    def viewmats_Ks(self, x, y, yaw, ground_z=0.0, device="cpu", perturb: dict | None = None):
        """World->camera (C,4,4) and intrinsics (C,3,3) as torch tensors.

        perturb (optional) simulates mount error: {"dz":m, "dpitch_deg":deg, "dyaw_deg":deg}.
        """
        Twc = self.world_from_cams(x, y, yaw, ground_z)
        if perturb:
            for i in range(len(Twc)):
                dR = rot_z(math.radians(perturb.get("dyaw_deg", 0.0)))
                Twc[i, :3, :3] = dR @ Twc[i, :3, :3] @ _rot_x(math.radians(perturb.get("dpitch_deg", 0.0)))
                Twc[i, 2, 3] += perturb.get("dz", 0.0)
        V = np.linalg.inv(Twc)
        K = np.stack([c.K() for c in self.cams])
        return torch.tensor(V, dtype=torch.float32, device=device), torch.tensor(K, dtype=torch.float32, device=device)


def _rot_x(a):
    # rotation about the camera x axis (OpenCV): positive tilts the view down
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, s], [0, -s, c]])
