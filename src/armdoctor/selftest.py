"""The self-test trajectory: a fixed list of joint waypoints, streamed one per `period_s`, that excites every joint.

Two designs:

v1  (RoArm-M3 only) the hand-written goal list of the first experiments: nine poses, each approached at 60% of the
    speed limit and held for 0.8 s.
v2  (any robot) generated from the model:
    1. dwell poses (gravity holding torque <= 55% of each joint's effective force limit = model limit x the
       robot's force_scale; for the RoArm-M3 that scale is 2, an assumption) chosen greedily to make the gravity
       regression well conditioned (D-optimal over random candidates near home): many orientations of every
       gravity-loaded joint, so a zero offset (which shifts the gravity torque by dG/dq * offset) is separable
       from link-mass and payload errors;
    2. one slow constant-velocity sweep per joint with two reversals (+A, -A, back), so dry friction shows up as
       a load step between the two directions of motion, which a dwell cannot show.

Every waypoint is checked by mjguard's Guard (joint margins, contacts, floor clearance, obstacles, workspace), every
step is within its waypoint-step limit and every speed within its joint-speed limit. `verify` re-checks a stored
self-test the same way; nothing should run a self-test that fails it.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from mjguard.guard import Refusal
from numpy.typing import NDArray

from .physics import GravityModel, force_reference
from .robot import Robot

Vec = NDArray[np.float64]

PERIOD_S = 0.05
MOVE_SPEED = 0.6  # fraction of the joint speed limit
SWEEP_SPEED = 0.1
DWELL_S = 0.8
SWEEP_AMPLITUDES_DEG = (20.0, 12.0, 6.0)
POSE_SPAN_DEG = 60.0  # dwell candidates: home +- this on every non-vertical joint
N_POSES = 8
N_CANDIDATES = 400
MAX_HOLD_FRAC = 0.55  # dwell poses: gravity holding torque at most this fraction of the effective force limit


@dataclass(frozen=True)
class Segment:
    label: str
    kind: str  # "move", "dwell" or "sweep"
    joint: int | None  # sweeps: the joint that moves
    start: int  # first waypoint index
    end: int  # one past the last waypoint index


@dataclass
class SelfTest:
    robot: str
    joints: tuple[str, ...]
    design: str
    start: Vec
    gripper: Vec  # gripper joints are held here throughout
    waypoints: Vec  # n x J
    period_s: float
    segments: list[Segment]

    @property
    def duration_s(self) -> float:
        return len(self.waypoints) * self.period_s

    def fingerprint(self) -> str:
        """Hash of what the arm is asked to do; a baseline only applies to episodes of the same self-test."""
        payload = json.dumps(
            [
                self.robot,
                list(self.joints),
                np.round(self.start, 6).tolist(),
                np.round(self.waypoints, 6).tolist(),
                round(self.period_s, 6),
            ]
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "armdoctor-selftest/1",
            "robot": self.robot,
            "joints": list(self.joints),
            "design": self.design,
            "fingerprint": self.fingerprint(),
            "period_s": self.period_s,
            "start": np.round(self.start, 6).tolist(),
            "gripper": np.round(self.gripper, 6).tolist(),
            "waypoints": np.round(self.waypoints, 6).tolist(),
            "segments": [s.__dict__ for s in self.segments],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SelfTest:
        return cls(
            robot=str(d["robot"]),
            joints=tuple(d["joints"]),
            design=str(d.get("design", "")),
            start=np.asarray(d["start"], dtype=float),
            gripper=np.asarray(d.get("gripper", []), dtype=float),
            waypoints=np.asarray(d["waypoints"], dtype=float),
            period_s=float(d["period_s"]),
            segments=[Segment(**s) for s in d.get("segments", [])],
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> SelfTest:
        return cls.from_dict(json.loads(Path(path).read_text()))


class _Builder:
    def __init__(self, robot: Robot, period_s: float) -> None:
        self.robot = robot
        self.guard = robot.guard
        self.period = period_s
        self.vmax = math.radians(robot.config.limits.max_joint_speed_dps)
        self.gripper = robot.arm.home_gripper.copy()
        self.current = robot.home()
        self.waypoints: list[Vec] = []
        self.segments: list[Segment] = []

    def _line(self, goal: Vec, speed_frac: float) -> list[Vec]:
        step = min(float(np.min(self.guard.max_step)), speed_frac * self.vmax * self.period)
        span = float(np.max(np.abs(goal - self.current)))
        n = max(1, math.ceil(span / step))
        return [self.current + (goal - self.current) * (i / n) for i in range(1, n + 1)]

    def try_move(
        self, label: str, goal: Vec, kind: str = "move", joint: int | None = None, speed_frac: float = MOVE_SPEED
    ) -> bool:
        goal = np.asarray(goal, dtype=float)
        plan = self.guard.check_path(self.current, goal, self.gripper)
        if isinstance(plan, Refusal):
            return False
        line = self._line(goal, speed_frac)
        for q in line:  # the finer line lies on the checked one; check it anyway
            bad, _ = self.guard.check_configuration(q, self.gripper)
            if bad is not None:
                return False
        start = len(self.waypoints)
        self.waypoints.extend(line)
        self.segments.append(Segment(label, kind, joint, start, len(self.waypoints)))
        self.current = goal
        return True

    def move(self, label: str, goal: Vec, **kw: Any) -> None:
        if not self.try_move(label, goal, **kw):
            plan = self.guard.check_path(self.current, np.asarray(goal, dtype=float), self.gripper)
            why = plan.message if isinstance(plan, Refusal) else "a fine waypoint failed the check"
            raise RuntimeError(f"self-test segment {label!r} refused by mjguard: {why}")

    def dwell(self, label: str, seconds: float = DWELL_S) -> None:
        start = len(self.waypoints)
        self.waypoints.extend(self.current.copy() for _ in range(round(seconds / self.period)))
        self.segments.append(Segment(label, "dwell", None, start, len(self.waypoints)))

    def build(self, design: str) -> SelfTest:
        return SelfTest(
            self.robot.name,
            self.robot.joints,
            design,
            np.round(self.robot.home(), 6),
            np.round(self.gripper, 6),
            np.round(np.asarray(self.waypoints), 6),
            round(self.period, 4),
            self.segments,
        )


# v1: the hand-written RoArm-M3 goals of stage 1 (arm joints only; the gripper stays open).
V1_GOALS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("reach_forward", (0.0, 0.6, 1.2, 0.3, 0.0)),
    ("lean_back", (0.0, -0.4, 1.9, -0.3, 0.0)),
    ("wrist_up", (0.0, 0.2, 1.4, 0.9, 0.0)),
    ("wrist_down", (0.0, 0.2, 1.4, -0.9, 0.0)),
    ("base_left", (0.9, 0.3, 1.3, 0.2, 0.0)),
    ("base_right", (-0.9, 0.3, 1.3, 0.2, 0.0)),
    ("roll_plus", (0.0, 0.2, 1.4, 0.3, 1.2)),
    ("roll_minus", (0.0, 0.2, 1.4, 0.3, -1.2)),
    ("home", (0.0, 0.0, 1.5708, 0.0, 0.0)),
)
V1_PERIOD_S = 0.0556  # roarm-mcp: max waypoint step 0.05 rad at 60% of 1.5 rad/s


def build_v1(robot: Robot) -> SelfTest:
    if robot.n != 5 or robot.joints[1] != "shoulder":
        raise ValueError("design v1 is the hand-written RoArm-M3 test; use v2 for other robots")
    b = _Builder(robot, V1_PERIOD_S)
    for label, goal in V1_GOALS:
        b.move(label, np.asarray(goal))
        b.dwell(label + "_hold")
    return b.build("v1")


def _design_rows(grav: GravityModel, q: Vec, scale: Vec) -> Vec:
    dg, per_body, payload = grav.regressors(q)
    return np.hstack([-dg, per_body, payload[:, None]]) / scale[:, None]


def choose_poses(robot: Robot, n_poses: int = N_POSES, seed: int = 0) -> list[Vec]:
    """Greedy D-optimal dwell poses for the gravity regression (zero offsets, link masses, payload)."""
    rng = np.random.default_rng(seed)
    grav = GravityModel(robot)
    scale = force_reference(robot.arm.m, robot.arm.actuator_ids)
    limit = scale * robot.plant.force_scale  # e.g. two servos on one joint
    vertical = np.array(robot.vertical_joints())
    home = robot.home()
    lo, hi = robot.guard.lower, robot.guard.upper
    span = math.radians(POSE_SPAN_DEG)
    cands: list[tuple[Vec, Vec]] = []
    for _ in range(N_CANDIDATES):
        q = home + rng.uniform(-span, span, robot.n) * (~vertical)
        q = np.clip(q, lo, hi)
        bad, _ = robot.guard.check_configuration(q, robot.arm.home_gripper)
        if bad is None and np.all(np.abs(grav.torque(q)[0]) <= MAX_HOLD_FRAC * limit):
            cands.append((q, _design_rows(grav, q, scale)))
    if not cands:
        raise RuntimeError("no candidate dwell pose passed mjguard's checks")
    k = cands[0][1].shape[1]
    # Prior: zero offsets ~ 5 deg, masses ~ 5% of each link, payload ~ 10% of the arm, in normalized units.
    prior = np.concatenate([np.full(robot.n, math.radians(5.0)), 0.05 * grav.body_mass, [0.1 * grav.body_mass.sum()]])
    info = np.diag(1.0 / prior**2) * 1e-6
    chosen: list[Vec] = []
    remaining = list(range(len(cands)))
    for _ in range(min(n_poses, len(cands))):
        best, best_val = -1, -np.inf
        for i in remaining:
            a = cands[i][1]
            val = float(np.linalg.slogdet(info + a.T @ a + np.eye(k) * 1e-12)[1])
            if val > best_val:
                best, best_val = i, val
        chosen.append(cands[best][0])
        info = info + cands[best][1].T @ cands[best][1]
        remaining.remove(best)
    return chosen


def build_v2(
    robot: Robot, period_s: float = PERIOD_S, n_poses: int = N_POSES, seed: int = 0, sweep_speed: float = SWEEP_SPEED
) -> SelfTest:
    b = _Builder(robot, period_s)
    home = robot.home()
    poses = choose_poses(robot, n_poses, seed)
    # Visit in nearest-neighbour order from home; skip a pose whose path mjguard refuses.
    left = list(range(len(poses)))
    k = 0
    while left:
        left.sort(key=lambda i: float(np.max(np.abs(poses[i] - b.current))))
        for i in list(left):
            left.remove(i)
            if b.try_move(f"to_pose{k}", poses[i]):
                b.dwell(f"pose{k}")
                k += 1
                break
    b.move("home", home)
    for j, name in enumerate(robot.joints):
        for amp in SWEEP_AMPLITUDES_DEG:
            a = math.radians(amp) if robot.arm.hinge[j] else amp / 1000
            e = np.zeros(robot.n)
            e[j] = a
            saved = (b.current.copy(), len(b.waypoints), len(b.segments))
            ok = (
                b.try_move(f"sweep_{name}_up", home + e, "sweep", j, sweep_speed)
                and b.try_move(f"sweep_{name}_down", home - e, "sweep", j, sweep_speed)
                and b.try_move(f"sweep_{name}_back", home, "sweep", j, sweep_speed)
            )
            if ok:
                break
            b.current, n_wp, n_seg = saved  # roll back a partly accepted sweep and try a smaller one
            del b.waypoints[n_wp:]
            del b.segments[n_seg:]
    b.dwell("end", 0.5)
    return b.build("v2")


def build(robot: Robot, design: str = "v2") -> SelfTest:
    if design == "v1":
        return build_v1(robot)
    if design == "v2":
        return build_v2(robot)
    raise ValueError(f"unknown self-test design {design!r}")


def verify(test: SelfTest, robot: Robot) -> list[str]:
    """Problems that should stop anyone from running this self-test on `robot`. Empty = it passes mjguard."""
    problems: list[str] = []
    if tuple(test.joints) != tuple(robot.joints):
        return [f"self-test joints {list(test.joints)} do not match the robot's {list(robot.joints)}"]
    guard = robot.guard
    vmax = math.radians(robot.config.limits.max_joint_speed_dps)
    gripper = test.gripper if len(test.gripper) else None
    seq = np.vstack([test.start, test.waypoints])
    steps = np.abs(np.diff(seq, axis=0))
    if np.any(steps > guard.max_step + 1e-9):
        i = int(np.argmax(np.max(steps - guard.max_step, axis=1)))
        problems.append(f"waypoint {i}: step exceeds mjguard's max_step_deg")
    speed = steps / test.period_s
    limit = np.where(robot.arm.hinge, vmax, np.inf)  # mjguard's speed limit is for hinge joints
    if np.any(speed > limit + 1e-9):
        i = int(np.argmax(np.max(speed - limit, axis=1)))
        problems.append(f"waypoint {i}: joint speed exceeds mjguard's max_joint_speed_dps")
    for i, q in enumerate(seq):
        bad, _ = guard.check_configuration(q, gripper)
        if bad is not None:
            problems.append(f"waypoint {i - 1 if i else 'start'}: {bad.code}: {bad.message}")
            if len(problems) > 10:
                break
    return problems
