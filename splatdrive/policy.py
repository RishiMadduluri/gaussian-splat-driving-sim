"""Camera-only driving policy: one shared CNN per camera + a camera embedding, fused with speed.

Heads:
  action  -> [steer (-1..1), speed_frac (0..1)]
  aux     -> [lateral_offset / half_width, heading_error (rad)]  (a tiny "vector space":
             the net must locate itself on the road from pixels; Tesla/BEV stacks do the
             same at scale with occupancy + lanes). Used only as a training signal and
             as a diagnostic, never fed back to the car.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CamEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 5, 2, 2), nn.GELU(),
            nn.Conv2d(24, 32, 5, 2, 2), nn.GELU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.GELU(),
            nn.Conv2d(48, 64, 3, 1, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
            nn.Linear(64 * 12, out_dim), nn.GELU())

    def forward(self, x):
        return self.net(x)


class DrivingPolicy(nn.Module):
    def __init__(self, n_cams: int, feat: int = 128, hidden: int = 256):
        super().__init__()
        self.n_cams = n_cams
        self.enc = CamEncoder(feat)
        self.cam_emb = nn.Parameter(torch.zeros(n_cams, feat))
        self.mlp = nn.Sequential(nn.Linear(n_cams * feat + 1, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.act = nn.Linear(hidden, 2)
        self.aux = nn.Linear(hidden, 2)

    @staticmethod
    def preprocess(images_uint8: torch.Tensor) -> torch.Tensor:
        """(B,C,H,W,3) uint8 -> (B,C,3,H,W) float in [-0.5,0.5]."""
        return images_uint8.permute(0, 1, 4, 2, 3).float() / 255.0 - 0.5

    def forward(self, images: torch.Tensor, speed: torch.Tensor):
        B, C = images.shape[:2]
        f = self.enc(images.flatten(0, 1)).view(B, C, -1) + self.cam_emb[None]
        h = self.mlp(torch.cat([f.flatten(1), speed.view(B, 1) / 2.0], 1))
        a = self.act(h)
        return torch.stack([torch.tanh(a[:, 0]), torch.sigmoid(a[:, 1])], 1), self.aux(h)

    @torch.no_grad()
    def act_np(self, obs: dict, device="cpu"):
        img = torch.as_tensor(obs["images"], device=device)[None]
        sp = torch.as_tensor(obs["speed"], device=device)[None]
        a, aux = self(self.preprocess(img), sp)
        return a[0].cpu().numpy(), aux[0].cpu().numpy()
