"""Kinematic bicycle with a first-order steering actuator and speed limits.

The steering lag matters: the KB's racing notes (2504.02420) found that a
policy trained without an actuator model lost ~15% lap time on the real car.
Measure tau on the real car later (step the servo, film it) and put it here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class VehicleParams:
    wheelbase: float = 0.26        # m (1/10 RC car ~0.26-0.33; full car ~2.8)
    max_steer_deg: float = 25.0
    steer_tau: float = 0.08        # s, first-order servo lag
    max_speed: float = 2.0         # m/s
    max_accel: float = 3.0         # m/s^2
    dt: float = 0.05               # s (20 Hz control)

    @staticmethod
    def preset(name: str) -> "VehicleParams":
        if name == "rc":
            return VehicleParams()
        if name == "car":
            return VehicleParams(wheelbase=2.8, max_steer_deg=30.0, steer_tau=0.15, max_speed=12.0, max_accel=3.0, dt=0.1)
        raise ValueError(name)

    @staticmethod
    def for_scene(meta: dict) -> "VehicleParams":
        """The scene's preset with its own limits on top, e.g. scene.json "vehicle": {"max_speed": 1.2} indoors."""
        return replace(VehicleParams.preset(meta.get("scale_preset", "rc")), **meta.get("vehicle", {}))


class Vehicle:
    def __init__(self, params: VehicleParams):
        self.p = params
        self.reset(0.0, 0.0, 0.0, 0.0)

    def reset(self, x, y, yaw, v=0.0):
        self.x, self.y, self.yaw, self.v = float(x), float(y), float(yaw), float(v)
        self.steer = 0.0  # actual wheel angle (rad)

    @property
    def pose(self):
        return self.x, self.y, self.yaw

    def step(self, steer_cmd: float, speed_cmd: float):
        """steer_cmd in [-1,1] (left positive), speed_cmd in m/s."""
        p = self.p
        target = float(np.clip(steer_cmd, -1, 1)) * np.deg2rad(p.max_steer_deg)
        a = p.dt / max(p.steer_tau, 1e-6)
        self.steer += (target - self.steer) * min(a, 1.0)
        dv = np.clip(float(np.clip(speed_cmd, 0, p.max_speed)) - self.v, -p.max_accel * p.dt, p.max_accel * p.dt)
        self.v += dv
        self.x += self.v * np.cos(self.yaw) * p.dt
        self.y += self.v * np.sin(self.yaw) * p.dt
        self.yaw += self.v / p.wheelbase * np.tan(self.steer) * p.dt
        self.yaw = (self.yaw + np.pi) % (2 * np.pi) - np.pi
