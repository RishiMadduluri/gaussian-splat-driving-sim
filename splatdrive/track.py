"""Drivable route = a closed or open centreline polyline in metric world coords (z up).

The corridor half-width may be one number or vary along the route (a basement or
hallway that narrows at a door): pass an array with one width per input vertex, or save
`half_widths` in track.json. `half_width` stays a single typical value (the median) for
normalising labels; use `half_width_at(s)` / `hw_at(j)` for the local width.
"""
from __future__ import annotations

import json

import numpy as np


class Track:
    def __init__(self, xy: np.ndarray, half_width, closed: bool = True, resample: float = 0.02):
        xy = np.asarray(xy, dtype=np.float64)
        self.closed = bool(closed)
        hw_in = np.broadcast_to(np.asarray(half_width, dtype=np.float64), (len(xy),)).copy()
        self.xy, self.hw_v = _resample(xy, resample, closed, hw_in)
        self.varying_width = bool(np.ptp(self.hw_v) > 1e-6)
        self.half_width = float(np.median(self.hw_v))
        seg = np.diff(np.vstack([self.xy, self.xy[:1]]) if closed else self.xy, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])  # arc length at vertices
        self.length = float(self.s[-1])
        self.tangent = seg / np.maximum(self.seg_len[:, None], 1e-9)
        self.heading = np.arctan2(self.tangent[:, 1], self.tangent[:, 0])
        if not closed: self.heading = np.append(self.heading, self.heading[-1])  # one per vertex, like a closed route

    # -----------------------------------------------------------------
    @staticmethod
    def load(path: str) -> "Track":
        d = json.load(open(path))
        hw = np.array(d["half_widths"]) if "half_widths" in d else d["half_width"]
        return Track(np.array(d["centerline_xy"]), hw, d.get("closed", True), d.get("resample", 0.02))

    def save(self, path: str, extra: dict | None = None) -> None:
        d = {"centerline_xy": self.xy.tolist(), "half_width": self.half_width, "closed": self.closed,
             "length_m": self.length}
        if self.varying_width:
            d["half_widths"] = [round(float(x), 4) for x in self.hw_v]
            d["half_width_min_max"] = [float(self.hw_v.min()), float(self.hw_v.max())]
        d.update(extra or {})
        json.dump(d, open(path, "w"))

    # -----------------------------------------------------------------
    def project(self, p: np.ndarray):
        """Closest point on the polyline for points p (...,2).

        Returns (s, lateral, seg_index) with lateral > 0 to the LEFT of travel.
        """
        p = np.asarray(p, dtype=np.float64)
        flat = p.reshape(-1, 2)
        if len(flat) > 2048:  # chunk to bound memory (P x S matrices)
            outs = [self.project(flat[i:i + 2048]) for i in range(0, len(flat), 2048)]
            s, lat, j = (np.concatenate(x) for x in zip(*outs))
            shp = p.shape[:-1]
            return s.reshape(shp), lat.reshape(shp), j.reshape(shp)
        a = self.xy[: len(self.seg_len)]
        d = self.tangent * self.seg_len[:, None]
        # (P,S) projection parameter
        rel = flat[:, None, :] - a[None]
        t = np.clip((rel * d[None]).sum(-1) / np.maximum(self.seg_len ** 2, 1e-12)[None], 0.0, 1.0)
        closest = a[None] + t[..., None] * d[None]
        dist2 = ((flat[:, None, :] - closest) ** 2).sum(-1)
        j = dist2.argmin(1)
        tj = t[np.arange(len(flat)), j]
        s = self.s[j] + tj * self.seg_len[j]
        rel_j = flat - closest[np.arange(len(flat)), j]
        tan = self.tangent[j]
        lateral = tan[:, 0] * rel_j[:, 1] - tan[:, 1] * rel_j[:, 0]
        shp = p.shape[:-1]
        return s.reshape(shp), lateral.reshape(shp), j.reshape(shp)

    def hw_at(self, j):
        """Local half-width at vertex/segment index j (from project())."""
        return self.hw_v[np.asarray(j)]

    def half_width_at(self, s):
        s = np.asarray(s, dtype=np.float64)
        if self.closed:
            s = np.mod(s, self.length)
        sv = self.s[: len(self.hw_v)]
        if self.closed:
            return np.interp(s, np.append(sv, self.length), np.append(self.hw_v, self.hw_v[0]))
        return np.interp(s, sv, self.hw_v)

    def edges(self):
        """Left and right corridor edges (N,2) each, for plotting."""
        n = np.stack([-np.sin(self.heading), np.cos(self.heading)], 1)
        return self.xy + self.hw_v[:, None] * n, self.xy - self.hw_v[:, None] * n

    def point_at(self, s):
        s = np.asarray(s, dtype=np.float64)
        if self.closed:
            s = np.mod(s, self.length)
        else:
            s = np.clip(s, 0, self.length - 1e-9)
        j = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.seg_len) - 1)
        t = (s - self.s[j]) / np.maximum(self.seg_len[j], 1e-12)
        xy = self.xy[j] + (t[..., None] * self.tangent[j] * self.seg_len[j, None])
        return xy, self.heading[j]

    def ds(self, s0, s1):
        """Signed progress from s0 to s1 (wraps on closed tracks)."""
        d = s1 - s0
        if self.closed:
            d = (d + 0.5 * self.length) % self.length - 0.5 * self.length
        return d


def _resample(xy: np.ndarray, step: float, closed: bool, hw: np.ndarray):
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    hws = np.append(hw, hw[:1]) if closed else hw
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / step), 8)
    si = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(si, s, pts[:, 0]), np.interp(si, s, pts[:, 1])], 1), np.interp(si, s, hws)
