"""Gymnasium environment: a car with a camera rig driving inside a Gaussian splat.

Observation: {"images": uint8 (C,H,W,3) from the rig, "speed": float32[1]}
Action:      [steer in -1..1 (left +), speed_frac in 0..1]
Dynamics:    "mujoco" (default: MuJoCo car with wheels, servo, tyre friction) or
             "kinematic" (bicycle model, no slip; fast, no MuJoCo needed)
Reward:      progress along the route (m, normalised) - lateral penalty - off-road penalty
Info:        privileged state (lateral offset, heading error, progress, novelty, splat
             coverage) for experts, logging and DAgger labels. A camera-only
             policy must never read `info`.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from .render import render
from .rig import Rig
from .scene import Scene
from .vehicle import Vehicle, VehicleParams


class SplatDriveEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, scene: Scene, rig: Rig, vparams: VehicleParams | None = None, backend: str = "auto",
                 device: str = "cpu", max_steps: int = 600, laps: float = 1.0, start_lat_std: float = 0.0,
                 start_yaw_std_deg: float = 0.0, novelty_limit: float | None = None, perturb: dict | None = None,
                 brightness: float = 1.0, seed: int | None = None, dynamics: str = "mujoco", friction: float = 1.0,
                 collide: bool = True, offroad_margin: float = 0.0):
        self.scene, self.rig = scene, rig
        self.vp = vparams or VehicleParams.for_scene(scene.meta)
        if dynamics == "mujoco":
            from .mj_scene import splat_heightfield
            from .mj_vehicle import MujocoVehicle
            hf = None
            if collide:  # cache the splat->heightfield conversion on the scene object
                if getattr(scene, "_hfield", None) is None:
                    scene._hfield = splat_heightfield(scene)
                hf = scene._hfield
            self.car = MujocoVehicle(self.vp, friction=friction, hfield=hf)
        elif dynamics == "kinematic":
            self.car = Vehicle(self.vp)
        else:
            raise ValueError(dynamics)
        self.dynamics = dynamics
        self.backend, self.device = backend, device
        self.max_steps, self.laps = max_steps, laps
        self.start_lat_std, self.start_yaw_std = start_lat_std, np.deg2rad(start_yaw_std_deg)
        self.novelty_limit = novelty_limit
        self.offroad_margin = offroad_margin  # >0 lets data collection see recoveries slightly off the road
        self.perturb = perturb
        self.brightness = brightness
        self.rng = np.random.default_rng(seed)
        C, H, W = len(rig.cams), rig.H, rig.W
        self.observation_space = gym.spaces.Dict({
            "images": gym.spaces.Box(0, 255, (C, H, W, 3), np.uint8),
            "speed": gym.spaces.Box(0, np.inf, (1,), np.float32)})
        self.action_space = gym.spaces.Box(np.array([-1, 0], np.float32), np.array([1, 1], np.float32))
        self._last = None

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opts = options or {}
        tr = self.scene.track
        s0 = opts.get("s0", self.rng.uniform(0, tr.length) if tr.closed else 0.0)
        (xy,), (h,) = tr.point_at([s0])
        lat = opts.get("lat0", self.rng.normal(0, self.start_lat_std) if self.start_lat_std else 0.0)
        dyaw = opts.get("dyaw0", self.rng.normal(0, self.start_yaw_std) if self.start_yaw_std else 0.0)
        n = np.array([-np.sin(h), np.cos(h)])
        p = xy + lat * n
        self.car.reset(p[0], p[1], h + dyaw, opts.get("v0", 0.5 * self.vp.max_speed))
        self.t = self.stalled = 0
        self.s_prev, _, _ = tr.project(np.array([self.car.x, self.car.y]))
        self.progress = 0.0
        obs, info = self._observe()
        return obs, info

    def step(self, action):
        steer, sp = float(action[0]), float(action[1])
        self.car.step(steer, sp * self.vp.max_speed)
        self.t += 1
        tr = self.scene.track
        s, lat, jseg = tr.project(np.array([self.car.x, self.car.y]))
        ds = tr.ds(self.s_prev, s)
        self.s_prev = s
        self.progress += ds
        obs, info = self._observe()
        hw = float(tr.hw_at(int(jseg)))  # local corridor half-width (may vary along the route)
        # one second of throttle without moving: a wheel is caught on something, which is a crash too
        self.stalled = self.stalled + 1 if sp > 0.15 and abs(self.car.v) < 0.02 * self.vp.max_speed else 0
        stuck = self.stalled * self.vp.dt >= 1.0
        crashed = bool(getattr(self.car, "crashed", False)) or stuck
        offroad = abs(info["lateral"]) > hw + self.offroad_margin or crashed
        reward = ds / (self.vp.max_speed * self.vp.dt) - 0.3 * (info["lateral"] / hw) ** 2 - (5.0 if offroad else 0.0)
        novel = self.novelty_limit is not None and info["novelty"] > self.novelty_limit
        terminated = bool(offroad or novel)
        done_lap = self.progress >= self.laps * tr.length if tr.closed else s >= tr.length - 0.05
        truncated = bool(self.t >= self.max_steps or done_lap)
        info.update(offroad=offroad, crashed=crashed, stuck=stuck, novelty_exceeded=novel, lap_complete=bool(done_lap))
        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def state(self):
        tr = self.scene.track
        s, lat, j = tr.project(np.array([self.car.x, self.car.y]))
        herr = (self.car.yaw - tr.heading[int(j)] + np.pi) % (2 * np.pi) - np.pi
        return dict(x=self.car.x, y=self.car.y, yaw=self.car.yaw, v=self.car.v, s=float(s), lateral=float(lat),
                    heading_err=float(herr), progress=self.progress, t=self.t, half_width=float(tr.hw_at(int(j))))

    def _observe(self):
        V, K = self.rig.viewmats_Ks(self.car.x, self.car.y, self.car.yaw, self.scene.ground_z, self.device, self.perturb)
        rgb, depth, alpha = render(self.scene.g, V, K, self.rig.W, self.rig.H, bg=self.scene.bg, backend=self.backend)
        if self.brightness != 1.0:
            rgb = (rgb * self.brightness).clamp(0, 1)
        imgs = (rgb * 255).byte().cpu().numpy()
        Twc = np.linalg.inv(V.cpu().numpy())
        info = self.state()
        nov = self.scene.novelty(Twc)
        info["novelty"] = float(nov.max())            # worst camera
        info["novelty_per_cam"] = [round(float(x), 3) for x in nov]
        info["coverage"] = float(alpha[:, alpha.shape[1] // 2:].mean())  # lower half = road; holes => low
        self._last = (rgb, depth, alpha)
        return {"images": imgs, "speed": np.array([self.car.v], np.float32)}, info

    def render(self):
        rgb = self._last[0]
        return (torch.cat(list(rgb), dim=1) * 255).byte().cpu().numpy()


class PurePursuitExpert:
    """Privileged expert (reads true pose). Labels states for BC/DAgger and is the baseline."""

    def __init__(self, env: SplatDriveEnv, lookahead: float | None = None, lat_accel: float | None = None):
        self.env = env
        L = env.vp.wheelbase
        tuned = env.scene.meta.get("expert", {})        # narrow indoor lanes want a tighter, slower line
        self.lookahead = lookahead or tuned.get("lookahead") or 1.75 * L
        self.lat_accel = lat_accel or tuned.get("lat_accel") or (2.0 if env.vp.max_speed <= 3 else 3.0)

    def __call__(self, state=None):
        e = self.env
        st = state or e.state()
        tr = e.scene.track
        Ld = self.lookahead + 0.3 * st["v"]
        (g,), _ = tr.point_at([st["s"] + Ld])
        gx, gy = g
        dx, dy = gx - st["x"], gy - st["y"]
        alpha = np.arctan2(dy, dx) - st["yaw"]
        ld = np.hypot(dx, dy)
        delta = np.arctan2(2 * e.vp.wheelbase * np.sin(alpha), ld)
        steer = float(np.clip(delta / np.deg2rad(e.vp.max_steer_deg), -1, 1))
        # curvature-limited speed from the steering we are about to apply
        kappa = abs(np.tan(delta)) / e.vp.wheelbase
        v = min(e.vp.max_speed, np.sqrt(self.lat_accel / max(kappa, 1e-3)))
        return np.array([steer, v / e.vp.max_speed], np.float32)
