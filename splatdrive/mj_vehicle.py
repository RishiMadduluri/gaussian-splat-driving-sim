"""MuJoCo car: the physics backend of the sim (the splat only makes the pictures).

A free-floating chassis with four wheels: front wheels on Ackermann steering hinges
driven by stiff position servos (the commanded angle first passes through the same
first-order servo lag as the kinematic model), rear wheels driven by torque motors
through an open differential (equal torque to both, so they may turn at different speeds
in a bend) from a speed controller with a torque limit (so acceleration is bounded by
traction and motor torque, not by a formula). Tyre-floor contact uses MuJoCo's friction cone, so wheel slip, understeer at
speed and a low-friction floor (`friction=0.4`, a polished hallway) come out of the
physics. Same interface as `vehicle.Vehicle` (reset / step / x, y, yaw, v).

The body origin sits on the rear axle (at wheel-centre height), matching the rig's
body frame (origin under the rear axle).
"""
from __future__ import annotations

import math

import numpy as np

from .vehicle import VehicleParams


def car_mjcf(p: VehicleParams, friction: float = 1.0, mass: float | None = None, wheel_r: float | None = None,
             track_w: float | None = None, timestep: float = 0.002, hfield: dict | None = None) -> str:
    """hfield (optional): obstacles from the splat, {"nrow","ncol","size":[rx,ry,top,base],"pos":[x,y,z]}.
    Contact bits: wheels hit floor + obstacles; chassis hits obstacles only (that is a crash)."""
    L = p.wheelbase
    s = L / 0.26                       # geometry scales with the wheelbase (RC car = 1)
    r = wheel_r or 0.035 * s
    tw = track_w or 0.16 * s           # left-right wheel spacing
    m = mass or (1.6 if s < 2 else 1500.0)
    wm = m * 0.03
    wheel_w = 0.03 * s
    body_len, body_w, body_h = 1.35 * L, 0.9 * tw, 0.04 * s
    max_steer = math.radians(p.max_steer_deg)
    # torque limit from the commanded max acceleration (+ margin), per driven wheel
    tau = 0.5 * m * p.max_accel * r * 1.5
    asset = hgeom = ""
    if hfield:
        asset = f'<asset><hfield name="obstacles" nrow="{hfield["nrow"]}" ncol="{hfield["ncol"]}" size="{" ".join(map(str, hfield["size"]))}"/></asset>'
        hgeom = (f'<geom name="obstacles" type="hfield" hfield="obstacles" pos="{" ".join(map(str, hfield["pos"]))}" '
                 f'contype="0" conaffinity="3" friction="{friction} 0.005 0.0001"/>')
    steer_kp = 50.0 * m * s * s
    return f"""
<mujoco model="splatdrive_car">
  <option timestep="{timestep}" integrator="implicitfast" cone="elliptic"/>
  <default>
    <joint damping="{1e-5 * m * s * s}" armature="{1e-4 * m * s * s}"/>
    <geom friction="{friction} 0.005 0.0001" condim="6" solref="0.004 1" contype="1" conaffinity="0"/>
  </default>
  {asset}
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" friction="{friction} 0.005 0.0001" contype="0" conaffinity="1"/>
    {hgeom}
    <body name="chassis" pos="0 0 {r}">
      <freejoint/>
      <geom name="body" type="box" pos="{L / 2} 0 {r * 0.6 + body_h / 2}" size="{body_len / 2} {body_w / 2} {body_h / 2}" mass="{m - 4 * wm}" contype="2" conaffinity="0"/>
      <body name="fl_steer" pos="{L} {tw / 2} 0">
        <joint name="steer_fl" type="hinge" axis="0 0 1" range="{-max_steer * 1.4} {max_steer * 1.4}"/>
        <inertial pos="0 0 0" mass="{0.2 * wm}" diaginertia="{0.2 * wm * r * r} {0.2 * wm * r * r} {0.2 * wm * r * r}"/>
        <body name="fl_wheel">
          <joint name="spin_fl" type="hinge" axis="0 1 0"/>
          <geom type="cylinder" size="{r} {wheel_w / 2}" euler="90 0 0" mass="{wm}"/>
        </body>
      </body>
      <body name="fr_steer" pos="{L} {-tw / 2} 0">
        <joint name="steer_fr" type="hinge" axis="0 0 1" range="{-max_steer * 1.4} {max_steer * 1.4}"/>
        <inertial pos="0 0 0" mass="{0.2 * wm}" diaginertia="{0.2 * wm * r * r} {0.2 * wm * r * r} {0.2 * wm * r * r}"/>
        <body name="fr_wheel">
          <joint name="spin_fr" type="hinge" axis="0 1 0"/>
          <geom type="cylinder" size="{r} {wheel_w / 2}" euler="90 0 0" mass="{wm}"/>
        </body>
      </body>
      <body name="rl_wheel" pos="0 {tw / 2} 0">
        <joint name="spin_rl" type="hinge" axis="0 1 0"/>
        <geom type="cylinder" size="{r} {wheel_w / 2}" euler="90 0 0" mass="{wm}"/>
      </body>
      <body name="rr_wheel" pos="0 {-tw / 2} 0">
        <joint name="spin_rr" type="hinge" axis="0 1 0"/>
        <geom type="cylinder" size="{r} {wheel_w / 2}" euler="90 0 0" mass="{wm}"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="servo_fl" joint="steer_fl" kp="{steer_kp}" ctrlrange="{-max_steer * 1.4} {max_steer * 1.4}"/>
    <position name="servo_fr" joint="steer_fr" kp="{steer_kp}" ctrlrange="{-max_steer * 1.4} {max_steer * 1.4}"/>
    <motor name="motor_rl" joint="spin_rl" ctrlrange="{-tau} {tau}"/>
    <motor name="motor_rr" joint="spin_rr" ctrlrange="{-tau} {tau}"/>
  </actuator>
</mujoco>"""


class MujocoVehicle:
    def __init__(self, params: VehicleParams, friction: float = 1.0, hfield: dict | None = None, **kw):
        import mujoco

        self.mj = mujoco
        self.p = params
        self.friction = friction
        self.xml = car_mjcf(params, friction, hfield=hfield, **kw)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        if hfield:
            self.model.hfield_data[:] = np.asarray(hfield["data"], dtype=np.float32).ravel()
        self.body_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "body")
        self.obst_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacles") if hfield else -1
        self.data = mujoco.MjData(self.model)
        self.n_sub = max(1, int(round(params.dt / self.model.opt.timestep)))
        jid = lambda n: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        did = lambda n: self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        self.spin_dofs = [did(n) for n in ("spin_fl", "spin_fr", "spin_rl", "spin_rr")]
        wheel = [g for g in range(self.model.ngeom) if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER][0]
        self.wheel_r = float(self.model.geom_size[wheel, 0])
        self.track_w = 2 * float(self.model.body_pos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "fl_steer"), 1])
        self.reset(0, 0, 0, 0)

    def reset(self, x, y, yaw, v=0.0):
        mj, d = self.mj, self.data
        mj.mj_resetData(self.model, d)
        d.qpos[0:3] = [x, y, self.wheel_r]
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qvel[0:2] = [v * math.cos(yaw), v * math.sin(yaw)]
        for dof in self.spin_dofs:
            d.qvel[dof] = v / self.wheel_r
        self.steer = 0.0
        mj.mj_forward(self.model, d)
        self._read()

    def _read(self):
        d = self.data
        self.x, self.y = float(d.qpos[0]), float(d.qpos[1])
        w, qx, qy, qz = d.qpos[3:7]
        self.yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        self.v = float(d.qvel[0] * math.cos(self.yaw) + d.qvel[1] * math.sin(self.yaw))
        self.yaw_rate = float(d.qvel[5])
        self.crashed = False
        if self.obst_geom >= 0:
            for i in range(d.ncon):
                c = d.contact[i]
                if {c.geom1, c.geom2} == {self.body_geom, self.obst_geom}:
                    self.crashed = True
                    break

    @property
    def pose(self):
        return self.x, self.y, self.yaw

    def step(self, steer_cmd: float, speed_cmd: float):
        p = self.p
        target = float(np.clip(steer_cmd, -1, 1)) * math.radians(p.max_steer_deg)
        self.steer += (target - self.steer) * min(p.dt / max(p.steer_tau, 1e-6), 1.0)
        # Ackermann split of the bicycle angle
        L, tw = p.wheelbase, self.track_w
        if abs(self.steer) < 1e-4:
            dl = dr = self.steer
        else:
            R = L / math.tan(self.steer)
            dl, dr = math.atan(L / (R - tw / 2)), math.atan(L / (R + tw / 2))
        v_cmd = float(np.clip(speed_cmd, 0, p.max_speed))
        d = self.data
        d.ctrl[0:2] = [dl, dr]
        tau_max = float(self.model.actuator_ctrlrange[2, 1])
        k = 3.0 * tau_max / max(0.1 * p.max_speed, 1e-3)  # saturates at 1/3 of a 10%-of-vmax error
        for _ in range(self.n_sub):
            # speed loop on rear-wheel rpm (like a VESC / sensored ESC), so a slipping wheel
            # does not run away; on a slippery floor the car still loses grip if pushed
            v = 0.5 * (d.qvel[self.spin_dofs[2]] + d.qvel[self.spin_dofs[3]]) * self.wheel_r
            tq = float(np.clip(k * (v_cmd - v), -tau_max, tau_max))
            if v_cmd <= 1e-3 and v < 0.05:
                tq = 0.0
            d.ctrl[2:4] = [tq, tq]
            self.mj.mj_step(self.model, d)
        self._read()
