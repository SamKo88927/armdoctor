"""Residual features: what an episode shows that the nominal twin did not predict.

Alignment. The planned waypoints are replayed on the twin; the feedback lag that best fits the reported positions
is found on a 5 ms grid; the residual is r = reported - twin(t - lag). Each sample is mapped to the waypoint that
was active at t - lag, and so to its self-test segment.

Per arm joint:
  pos_rms, pos_bias   RMS and mean of r (deg)
  pos_hyst            area of the (twin angle, r) loop (deg^2), r smoothed over 5 samples: play opens the loop
  pos_dir             in the joint's own sweep: (mean r moving +) - (mean r moving -), halved (deg)
With loads, after a per-joint linear calibration reading ~ scale * G(q) + offset fitted on healthy runs
(G = the twin's gravity holding torque at the reported angles):
  load_rms, load_bias RMS and mean of the load residual over dwell samples (reading units)
  fric                in the joint's own sweep: (mean load residual moving +) - (moving -), halved, in N*m (N):
                      dry friction plus viscous terms at sweep speed. Dwells cannot show it.
  zero                zero-offset estimate (deg) from the gravity regression over dwell poses (below)
and one global feature:
  payload             payload estimate (kg) at the tool point, from the same regression.

Gravity regression. At dwell pose p the load residual (in N*m) is modelled as
    y_p = -dG/dq(q_p) @ offset + sum_b g_b(q_p) dm_b + g_tcp(q_p) payload + noise,
with weak Gaussian priors (offset 10 deg, link masses 3%, payload 50% of the arm mass). Joints with a vertical
axis carry no gravity, so their zero offset is unobservable and the feature is left out (`observable_zero`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .episode import Episode
from .physics import GravityModel, force_reference
from .robot import Robot
from .selftest import SelfTest
from .sim import Twin

Vec = NDArray[np.float64]
MAX_LAG_S = 0.4
LAG_STEP_S = 0.005
DWELL_SKIP_S = 0.25  # ignore the start of a dwell: the arm is still settling
SWEEP_SKIP_S = 0.3  # ignore the start of a sweep leg: reversal transient and play take-up
TAIL_S = 0.2  # ignore the end of a dwell or sweep leg: loads react to the next command before positions do
POS_KEYS = ("pos_rms", "pos_bias", "pos_hyst", "pos_dir")
LOAD_KEYS = ("load_rms", "load_bias", "fric", "zero")


def _interp(times: Vec, rows: Vec, at: Vec) -> Vec:
    return np.stack([np.interp(at, times, rows[:, i]) for i in range(rows.shape[1])], axis=1)


@dataclass
class Aligned:
    t: Vec
    q: Vec  # reported, n x J
    expected: Vec  # twin at t - lag
    loads: Vec | None
    lag_s: float
    segment: NDArray[np.int64]  # index into test.segments, -1 before/after
    direction: Vec  # n x J sign of the planned motion at each sample (sweeps)


class Extractor:
    """Everything needed to turn an episode of one self-test on one robot into features."""

    def __init__(self, robot: Robot, test: SelfTest) -> None:
        self.robot = robot
        self.test = test
        self.twin = Twin(robot)
        self.grav = GravityModel(robot)
        self.force_ref = force_reference(robot.arm.m, robot.arm.actuator_ids)
        self.sim_t, self.sim_q = self.twin.replay(test.start, test.waypoints, test.period_s)
        vertical = robot.vertical_joints()
        self.observable_zero = [not v for v in vertical]
        n = robot.n
        self.names = [f"{j}.{k}" for j in robot.joints for k in POS_KEYS]
        self.load_names = [f"{j}.{k}" for j in robot.joints for k in LOAD_KEYS] + ["payload"]
        # Which waypoint is active when, and which segment it belongs to.
        seg_of_wp = np.full(len(test.waypoints), -1, dtype=np.int64)
        for i, s in enumerate(test.segments):
            seg_of_wp[s.start : s.end] = i
        self.seg_of_wp = seg_of_wp
        prev = np.vstack([test.start, test.waypoints[:-1]])
        self.wp_dir = np.sign(np.round(test.waypoints - prev, 9))
        self._dwell_regressors: dict[tuple[int, int], tuple[Vec, Vec, Vec]] = {}
        self.n = n

    # ------------------------------------------------------------------ alignment
    def align(self, ep: Episode) -> Aligned:
        if ep.q.shape[1] != self.n:
            raise ValueError(f"episode has {ep.q.shape[1]} joints, robot has {self.n}")
        best_lag, best_err = 0.0, math.inf
        for lag in np.arange(0.0, MAX_LAG_S + 1e-9, LAG_STEP_S):
            err = float(np.mean((ep.q - _interp(self.sim_t, self.sim_q, ep.t - lag)) ** 2))
            if err < best_err:
                best_lag, best_err = float(lag), err
        tt = ep.t - best_lag
        expected = _interp(self.sim_t, self.sim_q, tt)
        wp = np.floor(tt / self.test.period_s).astype(np.int64)
        inside = (wp >= 0) & (wp < len(self.test.waypoints))
        seg = np.where(inside, self.seg_of_wp[np.clip(wp, 0, len(self.seg_of_wp) - 1)], -1)
        direction = np.where(inside[:, None], self.wp_dir[np.clip(wp, 0, len(self.wp_dir) - 1)], 0.0)
        return Aligned(ep.t, ep.q, expected, ep.loads, best_lag, seg, direction)

    def _since_segment_start(self, a: Aligned) -> Vec:
        starts = np.array([s.start for s in self.test.segments] + [0])
        return (a.t - a.lag_s) - starts[a.segment] * self.test.period_s

    def _until_segment_end(self, a: Aligned) -> Vec:
        ends = np.array([s.end for s in self.test.segments] + [0])
        return ends[a.segment] * self.test.period_s - (a.t - a.lag_s)

    def dwell_mask(self, a: Aligned) -> NDArray[np.bool_]:
        kinds = np.array([s.kind == "dwell" for s in self.test.segments] + [False])
        return (
            kinds[a.segment] & (self._since_segment_start(a) >= DWELL_SKIP_S) & (self._until_segment_end(a) >= TAIL_S)
        )

    def sweep_mask(self, a: Aligned, joint: int) -> NDArray[np.bool_]:
        own = np.array([s.kind == "sweep" and s.joint == joint for s in self.test.segments] + [False])
        return own[a.segment] & (self._since_segment_start(a) >= SWEEP_SKIP_S) & (self._until_segment_end(a) >= TAIL_S)

    # ------------------------------------------------------------------ features
    def position_features(self, a: Aligned) -> dict[str, float]:
        r = np.degrees(a.q - a.expected)
        exp_deg = np.degrees(a.expected)
        out: dict[str, float] = {}
        for j, name in enumerate(self.robot.joints):
            out[f"{name}.pos_rms"] = float(np.sqrt(np.mean(r[:, j] ** 2)))
            out[f"{name}.pos_bias"] = float(np.mean(r[:, j]))
            out[f"{name}.pos_hyst"] = _loop_area(exp_deg[:, j], np.convolve(r[:, j], np.ones(5) / 5, mode="same"))
            out[f"{name}.pos_dir"] = _dir_split(r[:, j], a.expected[:, j], a.direction[:, j], self.sweep_mask(a, j))
        return out

    def load_residual(self, a: Aligned, calib: LoadCalibration) -> Vec:
        assert a.loads is not None
        return a.loads - (self.grav.torque(a.q) * calib.scale + calib.offset)

    def load_features(self, a: Aligned, calib: LoadCalibration) -> dict[str, float]:
        res = self.load_residual(a, calib)  # reading units
        res_nm = res / calib.scale
        dwell = self.dwell_mask(a)
        out: dict[str, float] = {}
        zero, payload = self.gravity_regression(a, res_nm, calib)
        for j, name in enumerate(self.robot.joints):
            out[f"{name}.load_rms"] = float(np.sqrt(np.mean(res[dwell, j] ** 2)))
            out[f"{name}.load_bias"] = float(np.mean(res[dwell, j]))
            out[f"{name}.fric"] = _dir_split(res_nm[:, j], a.q[:, j], a.direction[:, j], self.sweep_mask(a, j))
            out[f"{name}.zero"] = float(math.degrees(zero[j]))
        out["payload"] = float(payload)
        return out

    def _regressors(self, key: tuple[int, int], q: Vec) -> tuple[Vec, Vec, Vec]:
        if key not in self._dwell_regressors:  # twin poses are fixed by the self-test: compute once
            self._dwell_regressors[key] = self.grav.regressors(q)
        return self._dwell_regressors[key]

    def _approach(self, seg: int) -> Vec:
        """Sign of each joint's last motion before this segment (+1, -1, or 0 if it never moved)."""
        stop = self.test.segments[seg].start
        signs = np.zeros(self.n)
        moved = self.wp_dir[:stop]
        for j in range(self.n):
            nz = np.flatnonzero(moved[:, j])
            signs[j] = moved[nz[-1], j] if len(nz) else 0.0
        return signs

    def _gravity_design(self, a: Aligned, res_nm: Vec, calib: LoadCalibration) -> tuple[Vec, Vec, Vec] | None:
        """Weighted design (x, y, prior std) for the unknowns (zero offsets, link-mass errors, payload, dwell friction).

        Rows: the mean residual of every dwell pose (with a per-joint dry-friction term times the sign of the
        joint's approach direction, since a servo that stops against friction holds part of it), and the
        friction-cancelled mean (+ and - direction averaged) in angle bins of every sweep."""
        n = self.n
        dwell = self.dwell_mask(a)
        rows: list[Vec] = []
        ys: list[Vec] = []
        for seg in np.unique(a.segment[dwell]):
            k = dwell & (a.segment == seg)
            if k.sum() < 3:
                continue
            seg_i = int(seg)
            q_twin = self.test.waypoints[self.test.segments[seg_i].start]
            dg, per_body, pay = self._regressors((seg_i, -1), q_twin)
            fric = np.diag(self._approach(seg_i))
            rows.append(np.hstack([-dg, per_body, pay[:, None], fric]) / calib.sigma_nm[:, None])
            ys.append(res_nm[k].mean(axis=0) / calib.sigma_nm)
        for j in range(n):
            for idx, mean in _dir_mean(res_nm, a.expected[:, j], a.direction[:, j], self.sweep_mask(a, j)):
                q_twin = np.round(a.expected[idx], 2)  # bin centres repeat across runs to ~0.01 rad
                dg, per_body, pay = self._regressors((-1 - j, hash(q_twin.tobytes())), q_twin)
                rows.append(np.hstack([-dg, per_body, pay[:, None], np.zeros((n, n))]) / calib.sigma_nm[:, None])
                ys.append(mean / calib.sigma_nm)
        if not rows:
            return None
        mass = self.grav.body_mass
        prior = np.concatenate(
            [
                np.full(n, math.radians(10.0)),
                0.03 * mass,
                [0.5 * float(mass.sum())],
                np.maximum(3 * calib.sigma_nm, 1e-9),
            ]
        )
        return np.vstack(rows), np.concatenate(ys), prior

    def gravity_regression(self, a: Aligned, res_nm: Vec, calib: LoadCalibration) -> tuple[Vec, float]:
        """MAP estimate of the zero offsets (rad) and the payload (kg); see `_gravity_design`."""
        design = self._gravity_design(a, res_nm, calib)
        if design is None:
            return np.zeros(self.n), 0.0
        x, y, prior = design
        theta = np.linalg.solve(x.T @ x + np.diag(1.0 / prior**2), x.T @ y)
        zero = theta[: self.n] * np.asarray(self.observable_zero, dtype=float)
        return zero, float(theta[self.n + len(self.grav.bodies)])

    def zero_posterior_std(self, a: Aligned, calib: LoadCalibration) -> Vec:
        """Posterior standard deviation (rad) of each zero-offset estimate, if the noise model is right."""
        assert a.loads is not None
        design = self._gravity_design(a, self.load_residual(a, calib) / calib.scale, calib)
        if design is None:
            return np.full(self.n, np.inf)
        x, _, prior = design
        return np.sqrt(np.diag(np.linalg.inv(x.T @ x + np.diag(1.0 / prior**2)))[: self.n])

    def features(self, ep: Episode, calib: LoadCalibration | None) -> dict[str, float]:
        a = self.align(ep)
        out = self.position_features(a)
        if calib is not None and a.loads is not None:
            out.update(self.load_features(a, calib))
        return out


def _dir_split(r: Vec, angle: Vec, direction: Vec, mask: NDArray[np.bool_], bins: int = 8) -> float:
    """Half the difference between moving + and moving - at matched angles (averaged over angle bins)."""
    up, down = mask & (direction > 0), mask & (direction < 0)
    if up.sum() < 3 or down.sum() < 3:
        return 0.0
    lo, hi = float(np.min(angle[mask])), float(np.max(angle[mask]))
    edges = np.linspace(lo, hi + 1e-12, bins + 1)
    which = np.digitize(angle, edges) - 1
    diffs: list[float] = []
    for b in range(bins):
        u, d = up & (which == b), down & (which == b)
        if u.sum() >= 2 and d.sum() >= 2:
            diffs.append(float(np.mean(r[u]) - np.mean(r[d])))
    return float(np.mean(diffs) / 2) if diffs else 0.0


def _dir_mean(r: Vec, angle: Vec, direction: Vec, mask: NDArray[np.bool_], bins: int = 4) -> list[tuple[int, Vec]]:
    """Per angle bin: (sample index nearest the bin centre, mean of the + and - direction means of r).

    Averaging the two directions cancels dry friction, leaving the gravity residual along the sweep."""
    up, down = mask & (direction > 0), mask & (direction < 0)
    out: list[tuple[int, Vec]] = []
    if up.sum() < 3 or down.sum() < 3:
        return out
    lo, hi = float(np.min(angle[mask])), float(np.max(angle[mask]))
    edges = np.linspace(lo, hi + 1e-12, bins + 1)
    which = np.digitize(angle, edges) - 1
    for b in range(bins):
        u, d = up & (which == b), down & (which == b)
        if u.sum() >= 2 and d.sum() >= 2:
            centre = np.flatnonzero(mask & (which == b))
            out.append((int(centre[len(centre) // 2]), (r[u].mean(axis=0) + r[d].mean(axis=0)) / 2))
    return out


def _loop_area(x: Vec, y: Vec) -> float:
    return float(0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) + x[-1] * y[0] - x[0] * y[-1]))


@dataclass
class LoadCalibration:
    """reading ~ scale * G + offset per joint; sigma_nm = healthy spread of a dwell-mean residual, in N*m."""

    scale: Vec
    offset: Vec
    sigma_nm: Vec

    @classmethod
    def fit(cls, ex: Extractor, aligned: list[Aligned]) -> LoadCalibration:
        n = ex.n
        scale, offset = np.zeros(n), np.zeros(n)
        masks = [ex.dwell_mask(a) for a in aligned]
        taus = [ex.grav.torque(a.q[k]) for a, k in zip(aligned, masks, strict=True)]
        loads = [a.loads[k] for a, k in zip(aligned, masks, strict=True) if a.loads is not None]
        for j in range(n):
            tau = np.concatenate([t[:, j] for t in taus])
            y = np.concatenate([lo[:, j] for lo in loads])
            if float(np.ptp(tau)) < 1e-3 * float(ex.force_ref[j]):
                # No gravity load on this joint: the unit scale cannot be fitted; assume per-mille of the force
                # reference (true for armdoctor's synthetic plant, an assumption for real servos).
                scale[j], offset[j] = 1000.0 / ex.force_ref[j], float(np.mean(y))
            else:
                (scale[j], offset[j]), *_ = np.linalg.lstsq(np.stack([tau, np.ones_like(tau)], 1), y, rcond=None)
        # Spread of per-dwell mean residuals across healthy runs, in N*m.
        means: list[Vec] = []
        for a, k in zip(aligned, masks, strict=True):
            assert a.loads is not None
            res = (a.loads - (ex.grav.torque(a.q) * scale + offset)) / scale
            for seg in np.unique(a.segment[k]):
                kk = k & (a.segment == seg)
                if kk.sum() >= 3:
                    means.append(res[kk].mean(axis=0))
        sigma = np.std(np.asarray(means), axis=0) + 1e-6 * ex.force_ref
        return cls(scale, offset, sigma)

    def to_dict(self) -> dict[str, Any]:
        return {"scale": self.scale.tolist(), "offset": self.offset.tolist(), "sigma_nm": self.sigma_nm.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LoadCalibration:
        return cls(np.asarray(d["scale"]), np.asarray(d["offset"]), np.asarray(d["sigma_nm"]))
