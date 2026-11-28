"""Streaming waypoints into a MuJoCo model with position servos; used by the twin and by the synthetic plant."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mujoco as _mujoco
import numpy as np
from numpy.typing import NDArray

from .robot import Robot

mj: Any = _mujoco
Vec = NDArray[np.float64]


def initial_state(robot: Robot, m: Any, d: Any, start: Vec, ctrl_offset: Vec | None = None) -> None:
    """Arm at `start`, gripper at home, every actuator holding its joint where it is."""
    arm = robot.arm
    key = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, robot.config.keyframe) if robot.config.keyframe else -1
    if key >= 0:
        mj.mj_resetDataKeyframe(m, d, key)
    else:
        mj.mj_resetData(m, d)
        d.qpos[:] = arm.qpos0
        for a in range(m.nu):  # position servos on other joints hold their initial angle
            if int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT):
                d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    if len(arm.gripper_qadr):
        d.qpos[arm.gripper_qadr] = arm.home_gripper
    off = np.zeros(robot.n) if ctrl_offset is None else ctrl_offset
    d.qpos[arm.qadr] = start - off
    d.qvel[:] = 0
    d.ctrl[arm.actuator_ids] = start - off
    mj.mj_forward(m, d)


def stream(
    m: Any,
    d: Any,
    waypoints: Vec,
    period_s: float,
    set_ctrl: Callable[[Vec], None],
    log: Callable[[], None],
    settle_s: float = 0.6,
    log_every: int = 1,
) -> None:
    steps = max(1, round(period_s / m.opt.timestep))
    k = 0
    log()
    for wp in waypoints:
        set_ctrl(wp)
        for _ in range(steps):
            mj.mj_step(m, d)
            k += 1
            if k % log_every == 0:
                log()
    for _ in range(round(settle_s / m.opt.timestep)):
        mj.mj_step(m, d)
        k += 1
        if k % log_every == 0:
            log()


def no_contacts(m: Any) -> None:
    """The self-test is collision-free by construction (mjguard); skipping contacts only speeds up the replay."""
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)


class Twin:
    """The nominal model following the planned waypoints: what a healthy arm *should* report."""

    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.m = robot.load_model()
        no_contacts(self.m)
        self.d = mj.MjData(self.m)
        self._cache: dict[tuple[Any, ...], tuple[Vec, Vec]] = {}

    def replay(self, start: Vec, planned: Vec, period_s: float) -> tuple[Vec, Vec]:
        """(times, n x J joints) of the twin, sampled every two physics steps."""
        key = (np.round(start, 6).tobytes(), np.round(planned, 6).tobytes(), round(period_s, 6))
        if key in self._cache:
            return self._cache[key]
        m, d, arm = self.m, self.d, self.robot.arm
        initial_state(self.robot, m, d, start)
        ts: list[float] = []
        qs: list[Vec] = []

        def set_ctrl(wp: Vec) -> None:
            d.ctrl[arm.actuator_ids] = wp

        def log() -> None:
            ts.append(float(d.time))
            qs.append(d.qpos[arm.qadr].copy())

        stream(m, d, planned, period_s, set_ctrl, log, log_every=2)
        out = (np.asarray(ts), np.asarray(qs))
        self._cache[key] = out
        return out
