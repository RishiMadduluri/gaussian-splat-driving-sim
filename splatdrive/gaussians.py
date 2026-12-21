"""3D Gaussian scene container + INRIA/gsplat-style PLY I/O.

The PLY layout is the one written by the original 3DGS code, gsplat's
simple_trainer, nerfstudio's `ns-export gaussian-splat` and Brush:
  x y z, nx ny nz (optional), f_dc_0..2, f_rest_0..(3*K-1), opacity (logit),
  scale_0..2 (log), rot_0..3 (quaternion w x y z, unnormalised).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

SH_C0 = 0.28209479177387814


@dataclass
class Gaussians:
    means: torch.Tensor            # (N,3) world positions
    quats: torch.Tensor            # (N,4) w,x,y,z (normalised on use)
    log_scales: torch.Tensor       # (N,3)
    opacity_logits: torch.Tensor   # (N,)
    sh_dc: torch.Tensor            # (N,3) SH degree-0 coefficients
    sh_rest: torch.Tensor | None = None  # (N,K-1,3) higher-order SH, optional
    meta: dict = field(default_factory=dict)

    # ---- convenience -------------------------------------------------
    def __len__(self) -> int:
        return self.means.shape[0]

    @property
    def device(self):
        return self.means.device

    def to(self, device) -> "Gaussians":
        rest = None if self.sh_rest is None else self.sh_rest.to(device)
        return Gaussians(self.means.to(device), self.quats.to(device), self.log_scales.to(device),
                         self.opacity_logits.to(device), self.sh_dc.to(device), rest, dict(self.meta))

    def rgb(self) -> torch.Tensor:
        """View-independent colour from the DC term, clamped to [0,1]."""
        return (0.5 + SH_C0 * self.sh_dc).clamp(0.0, 1.0)

    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_logits)

    def scales(self) -> torch.Tensor:
        return torch.exp(self.log_scales)

    def sh_degree(self) -> int:
        if self.sh_rest is None:
            return 0
        k = self.sh_rest.shape[1] + 1
        return int(round(np.sqrt(k))) - 1

    def subset(self, mask: torch.Tensor) -> "Gaussians":
        rest = None if self.sh_rest is None else self.sh_rest[mask]
        return Gaussians(self.means[mask], self.quats[mask], self.log_scales[mask],
                         self.opacity_logits[mask], self.sh_dc[mask], rest, dict(self.meta))

    @staticmethod
    def concat(parts: list["Gaussians"]) -> "Gaussians":
        has_rest = all(p.sh_rest is not None for p in parts)
        return Gaussians(
            torch.cat([p.means for p in parts]), torch.cat([p.quats for p in parts]),
            torch.cat([p.log_scales for p in parts]), torch.cat([p.opacity_logits for p in parts]),
            torch.cat([p.sh_dc for p in parts]),
            torch.cat([p.sh_rest for p in parts]) if has_rest else None,
        )

    # ---- rigid / similarity transform -------------------------------
    def transformed(self, T: np.ndarray) -> "Gaussians":
        """Apply a 4x4 similarity transform (uniform scale s, rotation R, translation t).

        Higher-order SH are dropped (rotating SH is not needed for this sim);
        the DC colour is kept.
        """
        T = np.asarray(T, dtype=np.float64)
        A = T[:3, :3]
        s = float(np.cbrt(np.linalg.det(A)))
        R = A / s
        dev = self.device
        Rt = torch.tensor(R, dtype=torch.float32, device=dev)
        t = torch.tensor(T[:3, 3], dtype=torch.float32, device=dev)
        means = self.means @ Rt.T * s + t
        qR = torch.tensor(rotmat_to_quat(R), dtype=torch.float32, device=dev)
        quats = quat_multiply(qR.expand_as(self.quats), self.quats)
        log_scales = self.log_scales + float(np.log(s))
        return Gaussians(means, quats, log_scales, self.opacity_logits.clone(), self.sh_dc.clone(), None, dict(self.meta))


# ---- quaternion helpers ---------------------------------------------
def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(q.shape[:-1] + (3, 3))


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


# ---- PLY I/O ----------------------------------------------------------
def load_ply(path: str, device: str = "cpu", max_sh_degree: int | None = None) -> Gaussians:
    from plyfile import PlyData

    v = PlyData.read(path)["vertex"]
    names = v.data.dtype.names

    def col(n):
        return np.asarray(v[n], dtype=np.float32)

    means = np.stack([col("x"), col("y"), col("z")], 1)
    dc = np.stack([col(f"f_dc_{i}") for i in range(3)], 1)
    rest_names = sorted([n for n in names if n.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
    rest = None
    if rest_names:
        r = np.stack([col(n) for n in rest_names], 1)  # (N, 3*(K-1)), channel-major
        km1 = r.shape[1] // 3
        rest = r.reshape(-1, 3, km1).transpose(0, 2, 1)  # (N, K-1, 3)
        if max_sh_degree is not None:
            keep = (max_sh_degree + 1) ** 2 - 1
            rest = rest[:, :keep] if keep > 0 else None
    op = col("opacity")
    sc = np.stack([col(f"scale_{i}") for i in range(3)], 1)
    rot = np.stack([col(f"rot_{i}") for i in range(4)], 1)
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return Gaussians(t(means), t(rot), t(sc), t(op), t(dc), None if rest is None else t(rest), {"source": path})


def save_ply(g: Gaussians, path: str) -> None:
    from plyfile import PlyData, PlyElement

    N = len(g)
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    cols = [g.means.cpu().numpy(), np.zeros((N, 3), np.float32), g.sh_dc.cpu().numpy()]
    if g.sh_rest is not None:
        r = g.sh_rest.cpu().numpy().transpose(0, 2, 1).reshape(N, -1)
        fields += [f"f_rest_{i}" for i in range(r.shape[1])]
        cols.append(r)
    fields += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    cols += [g.opacity_logits.cpu().numpy()[:, None], g.log_scales.cpu().numpy(), g.quats.cpu().numpy()]
    data = np.concatenate(cols, 1).astype(np.float32)
    arr = np.empty(N, dtype=[(f, "f4") for f in fields])
    for i, f in enumerate(fields):
        arr[f] = data[:, i]
    PlyData([PlyElement.describe(arr, "vertex")]).write(path)
