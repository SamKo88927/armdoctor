"""Quasi-static gravity physics of the nominal model, shared by the self-test designer and the feature extractor.

Holding torque at rest, G(q), in N*m (or N for slide joints) per arm joint. It is linear in every link mass and
in a point payload at the tool point, so the gravity residual of a run can be written as

    residual(q) ~ -dG/dq(q) @ zero_offset  +  sum_b  g_b(q) * dm_b  +  g_tcp(q) * payload

which `regressors` returns column by column.
"""

from __future__ import annotations

from typing import Any

import mujoco as _mujoco
import numpy as np
from numpy.typing import NDArray

from .robot import Robot

mj: Any = _mujoco
Vec = NDArray[np.float64]
Mat = NDArray[np.float64]
GRAVITY_FD_STEP = 1e-4  # rad


def force_reference(m: Any, actuator_ids: list[int]) -> Vec:
    """Per arm actuator: its force limit, or kp * 0.1 rad when it has none. Loads are per-mille of this."""
    out = np.empty(len(actuator_ids))
    for i, a in enumerate(actuator_ids):
        limited = bool(m.actuator_forcelimited[a]) and float(m.actuator_forcerange[a, 1]) > 0
        out[i] = float(m.actuator_forcerange[a, 1]) if limited else float(m.actuator_gainprm[a, 0]) * 0.1
    return out


class GravityModel:
    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        m = robot.load_model()
        m.body_gravcomp[:] = 0  # gravity must appear in qfrc_inverse
        self.m = m
        self.d = mj.MjData(m)
        self.qpos0 = robot.arm.qpos0.copy()
        if len(robot.arm.gripper_qadr):
            self.qpos0[robot.arm.gripper_qadr] = robot.arm.home_gripper
        self.qadr = robot.arm.qadr
        self.dadr = robot.arm.dadr
        moving = robot.arm.moving_body
        self.bodies = [b for b in range(m.nbody) if moving[b] and float(m.body_mass[b]) > 1e-6]
        self.body_mass = np.array([float(m.body_mass[b]) for b in self.bodies])
        self.body_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or f"#{b}" for b in self.bodies]
        self.g = float(np.linalg.norm(m.opt.gravity))
        self.up = -np.asarray(m.opt.gravity, dtype=float) / max(self.g, 1e-12)
        self.site = robot.arm.site
        self.tcp_body = robot.arm.body
        self.tcp_offset = robot.arm.offset

    def _set(self, q: Vec) -> None:
        self.d.qpos[:] = self.qpos0
        self.d.qpos[self.qadr] = q
        self.d.qvel[:] = 0
        self.d.qacc[:] = 0

    def torque(self, q: Vec) -> Mat:
        """Holding torque at rest for each row of q (n x J)."""
        q2 = np.atleast_2d(np.asarray(q, dtype=float))
        out = np.empty_like(q2)
        for i, row in enumerate(q2):
            self._set(row)
            mj.mj_inverse(self.m, self.d)
            out[i] = self.d.qfrc_inverse[self.dadr]
        return out

    def tcp_point(self, q: Vec) -> Vec:
        self._set(q)
        mj.mj_kinematics(self.m, self.d)
        if self.site >= 0:
            return np.asarray(self.d.site_xpos[self.site], dtype=float).copy()
        rot = self.d.xmat[self.tcp_body].reshape(3, 3)
        return np.asarray(self.d.xpos[self.tcp_body] + rot @ self.tcp_offset, dtype=float)

    def regressors(self, q: Vec) -> tuple[Mat, Mat, Vec]:
        """At one configuration: dG/dq (J x J), per-kg gravity torque of each moving body (J x nb), and per-kg
        gravity torque of a point mass at the tool point (J)."""
        q = np.asarray(q, dtype=float)
        n = len(q)
        dg = np.empty((n, n))
        for k in range(n):
            e = np.zeros(n)
            e[k] = GRAVITY_FD_STEP
            dg[:, k] = (self.torque(q + e)[0] - self.torque(q - e)[0]) / (2 * GRAVITY_FD_STEP)
        tcp = self.tcp_point(q)
        mj.mj_comPos(self.m, self.d)
        jacp = np.zeros((3, self.m.nv))
        per_body = np.empty((n, len(self.bodies)))
        lift = self.up * self.g  # holding a mass against gravity needs J^T (m g up)
        for i, b in enumerate(self.bodies):
            mj.mj_jac(self.m, self.d, jacp, None, self.d.xipos[b], b)
            per_body[:, i] = (jacp.T @ lift)[self.dadr]
        body = int(self.m.site_bodyid[self.site]) if self.site >= 0 else self.tcp_body
        mj.mj_jac(self.m, self.d, jacp, None, tcp, body)
        payload = (jacp.T @ lift)[self.dadr]
        return dg, per_body, payload
