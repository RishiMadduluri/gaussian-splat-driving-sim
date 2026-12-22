"""Image augmentation for policies that must work on real cameras after training on renders."""
import torch
import torch.nn.functional as F


def camera_aug(x):
    """x (B,C,3,H,W) in [0,1]. Differences between a render and a cheap real camera, drawn per sample."""
    B, C, _, h, w = x.shape
    u = lambda lo, hi, *sh: torch.rand(B, *sh, device=x.device) * (hi - lo) + lo
    x = x.clamp(1e-4, 1) ** u(0.6, 1.6, 1, 1, 1, 1) * u(0.7, 1.35, 1, 1, 1, 1) * u(0.85, 1.15, 1, 3, 1, 1)
    m = x.mean((3, 4), keepdim=True); x = m + (x - m) * u(0.7, 1.3, 1, 1, 1, 1)
    small = F.interpolate(x.flatten(0, 1), scale_factor=0.5, mode="area")
    soft = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False).view_as(x)
    k = u(0, 1, 1, 1, 1, 1); x = k * x + (1 - k) * soft + u(0, 0.05, 1, 1, 1, 1) * torch.randn_like(x)
    ph, pw = h // 4, w // 4
    for i in torch.nonzero(torch.rand(B, device=x.device) < 0.3).flatten().tolist():
        y0, x0, c = int(torch.randint(h - ph, (1,))), int(torch.randint(w - pw, (1,))), int(torch.randint(C, (1,)))
        x[i, c, :, y0:y0 + ph, x0:x0 + pw] = torch.rand(3, 1, 1, device=x.device)
    return x.clamp(0, 1)
