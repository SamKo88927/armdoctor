"""A synthetic stand-in for a real arm, for simulation studies only: a perturbed MuJoCo model that is *not* the twin.

Starting from the robot's nominal model, every run gets
  * healthy unit-to-unit variation: link masses x(1 +- 5%), joint dry friction x(1 +- 20%);
  * the robot's plant settings (`PlantSettings`): actuators carry gravity, force-limit scale, a nominal dry friction
    for joints whose model has none;
  * low-cost servo sensing: 0.3 deg position noise, 4096-tick quantisation, 11-20 Hz feedback, 30-80 ms latency,
    integer load readings with noise (optionally jittered feedback times, `SensorSpec.jitter`);
  * optionally one or more injected faults (`Faults`).
The detector never sees any of these parameters; it only compares the plant's episodes with the nominal twin.

Fault models (plant only). Joint indices are arm-joint indices.
  payload_kg   extra point mass at the tool point.
  zero_offset  encoder zero shifted: the servo holds (command - offset) physically and reports the command.
  friction     joint dry friction (frictionloss) multiplied.
  gain         position gain kp multiplied (a weak servo: more sag, slower tracking).
  backlash     gear play of this full width: the output lags a reversing command by up to half of it.

These models, the sensor numbers and the variation ranges are assumptions, not measurements of any real servo.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import mujoco as _mujoco
import numpy as np
from numpy.typing import NDArray

from .physics import force_reference
from .robot import Robot
from .selftest import SelfTest
from .sim import initial_state, no_contacts, stream

mj: Any = _mujoco
Vec = NDArray[np.float64]
TICK = 2 * math.pi / 4096
KINDS = ("payload", "zero_offset", "friction", "gain", "backlash")
UNITS = {"payload": "kg", "zero_offset": "deg", "friction": "x", "gain": "x", "backlash": "deg"}


@dataclass
class Faults:
    n: int
    payload_kg: float = 0.0
    zero_offset: list[float] = field(default_factory=list[float])  # rad
    friction: list[float] = field(default_factory=list[float])  # multiplier
    gain: list[float] = field(default_factory=list[float])  # multiplier
    backlash: list[float] = field(default_factory=list[float])  # rad, full width

    def __post_init__(self) -> None:
        self.zero_offset = self.zero_offset or [0.0] * self.n
        self.friction = self.friction or [1.0] * self.n
        self.gain = self.gain or [1.0] * self.n
        self.backlash = self.backlash or [0.0] * self.n

    @classmethod
    def single(cls, n: int, kind: str, magnitude: float, joint: int = 0) -> Faults:
        """One fault. Units: payload kg; zero_offset and backlash deg; friction and gain multiplier."""
        return cls.multi(n, [(kind, joint, magnitude)])

    @classmethod
    def multi(cls, n: int, faults: list[tuple[str, int, float]]) -> Faults:
        """Several simultaneous faults, each (kind, joint, magnitude) in the units of `single`."""
        f = cls(n)
        for kind, joint, magnitude in faults:
            f.add(kind, magnitude, joint)
        return f

    def add(self, kind: str, magnitude: float, joint: int = 0) -> None:
        if kind == "payload":
            self.payload_kg = magnitude
        elif kind == "zero_offset":
            self.zero_offset[joint] = math.radians(magnitude)
        elif kind == "friction":
            self.friction[joint] = magnitude
        elif kind == "gain":
            self.gain[joint] = magnitude
        elif kind == "backlash":
            self.backlash[joint] = math.radians(magnitude)
        else:
            raise ValueError(f"unknown fault kind {kind!r}")

    @property
    def healthy(self) -> bool:
        return self == Faults(self.n)


@dataclass
class SensorSpec:
    noise_deg: float = 0.3
    rate_hz: tuple[float, float] = (11.0, 20.0)
    latency_s: tuple[float, float] = (0.03, 0.08)
    load_noise: float = 8.0  # per-mille of the force reference
    mass_var: float = 0.05
    friction_var: float = 0.20
    jitter: float = 0.0  # feedback interval drawn from (1 +- jitter) / rate; 0 = a fixed rate


def add_point_mass(m: Any, body: int, point_local: Vec, kg: float) -> None:
    """Add a point mass at a point given in the body frame (parallel-axis inertia, frame rotation ignored)."""
    m0, c0 = float(m.body_mass[body]), np.asarray(m.body_ipos[body], dtype=float).copy()
    m1 = m0 + kg
    c1 = (m0 * c0 + kg * point_local) / m1
    d0, dp = c0 - c1, point_local - c1
    extra = m0 * (np.dot(d0, d0) - d0**2) + kg * (np.dot(dp, dp) - dp**2)
    m.body_mass[body] = m1
    m.body_ipos[body] = c1
    m.body_inertia[body] = m.body_inertia[body] + extra


class Plant:
    def __init__(self, robot: Robot, seed: int, faults: Faults | None = None, sensor: SensorSpec | None = None) -> None:
        self.robot = robot
        self.seed = seed
        self.faults = faults or Faults(robot.n)
        self.sensor = sensor or SensorSpec()
        rng = np.random.default_rng(seed)
        self.rng = rng
        s, ps, arm = self.sensor, robot.plant, robot.arm
        m = robot.load_model()
        no_contacts(m)
        if ps.gravcomp is False:
            m.body_gravcomp[:] = 0
        m.actuator_forcerange[:] *= ps.force_scale
        mass_scale = rng.uniform(1 - s.mass_var, 1 + s.mass_var, m.nbody)
        mass_scale[0] = 1.0
        m.body_mass[:] = m.body_mass * mass_scale
        m.body_inertia[:] = m.body_inertia * mass_scale[:, None]
        self.force_ref = force_reference(m, arm.actuator_ids)
        nominal = np.asarray(m.dof_frictionloss[arm.dadr], dtype=float)
        nominal = np.where(nominal > 0, nominal, ps.friction_frac * self.force_ref)
        friction_scale = rng.uniform(1 - s.friction_var, 1 + s.friction_var, robot.n)
        m.dof_frictionloss[arm.dadr] = nominal * friction_scale * np.asarray(self.faults.friction)
        gain = np.asarray(self.faults.gain)
        ids = arm.actuator_ids
        m.actuator_gainprm[ids, 0] *= gain
        m.actuator_biasprm[ids, 1] *= gain
        if self.faults.payload_kg > 0:
            if arm.site >= 0:
                body, point = int(m.site_bodyid[arm.site]), np.asarray(m.site_pos[arm.site], dtype=float)
            else:
                body, point = arm.body, arm.offset
            add_point_mass(m, body, point, self.faults.payload_kg)
        self.model = m
        self.data = mj.MjData(m)
        mj.mj_setConst(m, self.data)
        self.rate_hz = float(rng.uniform(*s.rate_hz))
        self.latency_s = float(rng.uniform(*s.latency_s))

    def run(self, test: SelfTest) -> dict[str, Any]:
        m, d, f, s, rng, arm = self.model, self.data, self.faults, self.sensor, self.rng, self.robot.arm
        off = np.asarray(f.zero_offset)
        half = np.asarray(f.backlash) / 2
        ids = arm.actuator_ids
        initial_state(self.robot, m, d, test.start, off)
        held = test.start.copy()  # play operator: where the output is being driven
        hist_t: list[float] = []
        hist_q: list[Vec] = []
        hist_l: list[Vec] = []

        def set_ctrl(cmd: Vec) -> None:
            nonlocal held
            held = np.where(cmd > held + half, cmd - half, np.where(cmd < held - half, cmd + half, held))
            d.ctrl[ids] = held - off

        def log() -> None:
            hist_t.append(float(d.time))
            hist_q.append(d.qpos[arm.qadr] + off)  # the servo reports its own (shifted) encoder
            hist_l.append(d.actuator_force[ids] / self.force_ref * 1000.0)

        stream(m, d, test.waypoints, test.period_s, set_ctrl, log)
        ht, hq, hl = np.asarray(hist_t), np.asarray(hist_q), np.asarray(hist_l)
        if s.jitter > 0:  # irregular feedback times: the sampling phase no longer locks to the command steps
            n_max = int(ht[-1] * self.rate_hz / (1 - s.jitter)) + 2
            gaps = rng.uniform(1 - s.jitter, 1 + s.jitter, n_max) / self.rate_hz
            sample_t = np.concatenate([[0.0], np.cumsum(gaps)])
            sample_t = sample_t[sample_t <= ht[-1] + 1e-9]
        else:
            sample_t = np.arange(0.0, ht[-1] + 1e-9, 1.0 / self.rate_hz)
        src = np.clip(np.searchsorted(ht, sample_t - self.latency_s, side="right") - 1, 0, len(ht) - 1)
        hinge = arm.hinge
        q = hq[src].copy()
        q[:, hinge] = np.round(q[:, hinge] / TICK) * TICK
        q += rng.normal(0, math.radians(s.noise_deg), q.shape) * np.where(hinge, 1.0, 1e-3 / math.radians(1))
        load = np.round(hl[src] + rng.normal(0, s.load_noise, hl[src].shape))
        return {
            "format": "armdoctor-episode/1",
            "robot": self.robot.name,
            "joints": list(self.robot.joints),
            "selftest": test.fingerprint(),
            "period_s": test.period_s,
            "start": np.round(test.start, 6).tolist(),
            "planned": np.round(test.waypoints, 6).tolist(),
            "measured": [
                [round(float(t), 4), *(round(float(v), 6) for v in row)] for t, row in zip(sample_t, q, strict=True)
            ],
            "loads": [[round(float(t), 4), *(float(v) for v in row)] for t, row in zip(sample_t, load, strict=True)],
            "load_units": "permille_of_force_limit",
            "truth": {
                "synthetic": True,
                "seed": self.seed,
                "rate_hz": round(self.rate_hz, 2),
                "latency_s": round(self.latency_s, 3),
                "faults": asdict(f),
                "healthy": f.healthy,
            },
        }
