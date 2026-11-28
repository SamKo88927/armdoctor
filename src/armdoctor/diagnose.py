"""Healthy baseline, anomaly detector and fault classifier.

Baseline. Fitted on healthy episodes of one self-test on one robot: the load calibration, then the mean and
standard deviation of every feature. A second, disjoint set of healthy episodes sets the alarm threshold on the
anomaly score (largest |z| over all features) at the chosen false-alarm rate alpha: the ceil((n + 1)(1 - alpha))-th
smallest of the n threshold-run scores (a split-conformal threshold). If healthy runs are exchangeable, a new
healthy run then exceeds it with probability at most alpha, for any n.

Classifier. k-nearest neighbours in z-space over labelled fault episodes (kind, joint, magnitude), typically
simulated with the synthetic plant. It only runs when the detector fires. It names the fault kind and joint by
majority vote. Magnitude: for each (kind, joint) the training runs give a monotone map from the one feature that
tracks the magnitude best (largest |Spearman rank correlation|) to the magnitude, through the median feature
value at each training magnitude; the estimate interpolates it, so it is continuous within the training range and
clamped at its ends. Without such a map the magnitude is the median magnitude of the neighbours that agree.
Simple on purpose: the neighbours and the feature are listed in the report, so a reader can see why.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .episode import Episode
from .features import Extractor, LoadCalibration
from .robot import Robot
from .selftest import SelfTest

Vec = NDArray[np.float64]
MIN_STD_FRAC = 1e-6


@dataclass
class Label:
    kind: str  # "payload", "zero_offset", "friction", "gain", "backlash"
    joint: int  # -1 for payload
    magnitude: float

    def key(self) -> tuple[str, int]:
        return (self.kind, self.joint)


def conformal_threshold(scores: Vec, false_alarm: float) -> float:
    """The ceil((n + 1)(1 - false_alarm))-th smallest score; the largest score if n is too small for that."""
    s = np.sort(np.asarray(scores, dtype=float))
    rank = math.ceil((len(s) + 1) * (1 - false_alarm))
    return float(s[min(rank, len(s)) - 1])


def _ranks(x: Vec) -> Vec:
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


@dataclass
class MagnitudeMap:
    """Magnitude as a monotone, piecewise-linear function of one z-feature, from training runs of one fault."""

    feature: int
    sign: float  # +1 if the feature grows with the magnitude
    x: list[float]  # sign * median z at each training magnitude, non-decreasing
    y: list[float]  # the training magnitudes

    def __call__(self, z: Vec) -> float:
        return float(np.interp(self.sign * z[self.feature], self.x, self.y))

    @classmethod
    def fit(cls, z: Vec, magnitudes: Vec) -> MagnitudeMap | None:
        grid = np.unique(magnitudes)
        if len(grid) < 2:
            return None
        rm = _ranks(magnitudes)
        rho = np.array(
            [np.corrcoef(_ranks(z[:, f]), rm)[0, 1] if np.ptp(z[:, f]) > 0 else 0.0 for f in range(z.shape[1])]
        )
        f = int(np.nanargmax(np.abs(np.nan_to_num(rho))))
        sign = 1.0 if rho[f] >= 0 else -1.0
        med = np.array([np.median(sign * z[magnitudes == m, f]) for m in grid])
        med = np.maximum.accumulate(med) + np.arange(len(med)) * 1e-9  # monotone, strictly increasing for interp
        return cls(f, sign, med.tolist(), grid.tolist())


@dataclass
class Classifier:
    z: Vec  # m x F
    labels: list[Label]
    k: int = 5
    magnitude_maps: dict[tuple[str, int], MagnitudeMap] = field(default_factory=dict[tuple[str, int], MagnitudeMap])

    def fit_magnitude(self) -> Classifier:
        """Fit a magnitude map for every (kind, joint) in the training set (see the module docstring)."""
        keys = [lab.key() for lab in self.labels]
        mags = np.array([lab.magnitude for lab in self.labels])
        self.magnitude_maps = {}
        for key in dict.fromkeys(keys):
            idx = np.array([kk == key for kk in keys])
            mm = MagnitudeMap.fit(self.z[idx], mags[idx])
            if mm is not None:
                self.magnitude_maps[key] = mm
        return self

    def predict(self, z: Vec) -> tuple[Label, list[tuple[Label, float]]]:
        d = np.sqrt(np.sum((self.z - z) ** 2, axis=1))
        order = np.argsort(d)[: self.k]
        votes = Counter(self.labels[i].key() for i in order)
        (kind, joint), _ = votes.most_common(1)[0]
        neighbours = [(self.labels[i], float(d[i])) for i in order]
        mm = self.magnitude_maps.get((kind, joint))
        if mm is not None:
            return Label(kind, joint, mm(z)), neighbours
        return Label(kind, joint, self.neighbour_magnitude(neighbours, (kind, joint))), neighbours

    @staticmethod
    def neighbour_magnitude(neighbours: list[tuple[Label, float]], key: tuple[str, int]) -> float:
        """Median magnitude of the neighbours with this (kind, joint): snaps to training values."""
        return float(np.median([lab.magnitude for lab, _ in neighbours if lab.key() == key]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "z": np.round(self.z, 3).tolist(),
            "labels": [lab.__dict__ for lab in self.labels],
            "magnitude_maps": [
                {"kind": kind, "joint": joint, **mm.__dict__} for (kind, joint), mm in self.magnitude_maps.items()
            ],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Classifier:
        maps = {
            (m["kind"], int(m["joint"])): MagnitudeMap(int(m["feature"]), float(m["sign"]), list(m["x"]), list(m["y"]))
            for m in d.get("magnitude_maps", [])
        }
        return cls(np.asarray(d["z"], dtype=float), [Label(**lab) for lab in d["labels"]], int(d["k"]), maps)


@dataclass
class Baseline:
    robot: str
    joints: list[str]
    selftest: SelfTest
    calib: LoadCalibration | None
    names: list[str]
    mean: Vec
    std: Vec
    threshold: float = math.inf
    false_alarm: float = 0.05
    provenance: dict[str, Any] = field(default_factory=dict[str, Any])
    classifier: Classifier | None = None

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(
        cls,
        ex: Extractor,
        healthy: list[Episode],
        use_loads: bool = True,
        provenance: dict[str, Any] | None = None,
    ) -> Baseline:
        aligned = [ex.align(e) for e in healthy]
        calib = None
        if use_loads and all(a.loads is not None for a in aligned):
            calib = LoadCalibration.fit(ex, aligned)
        feats = [ex.position_features(a) | (ex.load_features(a, calib) if calib else {}) for a in aligned]
        names = list(feats[0])
        x = np.array([[f[k] for k in names] for f in feats])
        std = x.std(axis=0)
        keep = std > MIN_STD_FRAC * (np.abs(x.mean(axis=0)) + 1e-9)  # e.g. a zero offset that is never observable
        names = [n for n, k in zip(names, keep, strict=True) if k]
        return cls(
            ex.robot.name,
            list(ex.robot.joints),
            ex.test,
            calib,
            names,
            x.mean(axis=0)[keep],
            std[keep],
            provenance=dict(provenance or {}, healthy_fit_runs=len(healthy)),
        )

    def set_threshold(self, healthy_scores: Vec, false_alarm: float = 0.05) -> None:
        """Alarm threshold from healthy runs that were *not* used in `fit` (split-conformal, see module docstring).

        With fewer than 1/false_alarm - 1 runs the guarantee cannot be met and the largest score is used."""
        self.threshold = conformal_threshold(healthy_scores, false_alarm)
        self.false_alarm = false_alarm
        self.provenance["healthy_threshold_runs"] = len(healthy_scores)

    # ------------------------------------------------------------------ scoring
    def vector(self, f: dict[str, float]) -> Vec:
        return np.array([f.get(k, math.nan) for k in self.names])

    def z(self, f: dict[str, float]) -> Vec:
        return (self.vector(f) - self.mean) / self.std

    @staticmethod
    def score(z: Vec) -> float:
        return float(np.nanmax(np.abs(z)))

    def features(self, ex: Extractor, ep: Episode) -> dict[str, float]:
        return ex.features(ep, self.calib)

    # ------------------------------------------------------------------ storage
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "armdoctor-baseline/1",
            "robot": self.robot,
            "joints": self.joints,
            "selftest": self.selftest.to_dict(),
            "calibration": self.calib.to_dict() if self.calib else None,
            "features": self.names,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "threshold": self.threshold,
            "false_alarm": self.false_alarm,
            "provenance": self.provenance,
            "classifier": self.classifier.to_dict() if self.classifier else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Baseline:
        return cls(
            robot=d["robot"],
            joints=list(d["joints"]),
            selftest=SelfTest.from_dict(d["selftest"]),
            calib=LoadCalibration.from_dict(d["calibration"]) if d.get("calibration") else None,
            names=list(d["features"]),
            mean=np.asarray(d["mean"], dtype=float),
            std=np.asarray(d["std"], dtype=float),
            threshold=float(d["threshold"]),
            false_alarm=float(d["false_alarm"]),
            provenance=dict(d.get("provenance", {})),
            classifier=Classifier.from_dict(d["classifier"]) if d.get("classifier") else None,
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> Baseline:
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass
class Diagnosis:
    score: float
    threshold: float
    alarm: bool
    z: dict[str, float]
    features: dict[str, float]
    lag_s: float
    label: Label | None = None
    neighbours: list[tuple[Label, float]] = field(default_factory=list[tuple[Label, float]])
    warnings: list[str] = field(default_factory=list[str])


def diagnose(baseline: Baseline, robot: Robot, ep: Episode, ex: Extractor | None = None) -> Diagnosis:
    warnings: list[str] = []
    if ep.selftest and ep.selftest != baseline.selftest.fingerprint():
        raise ValueError("episode was recorded with a different self-test than the baseline (fingerprint mismatch)")
    planned = baseline.selftest.waypoints
    if ep.planned.shape != planned.shape or not np.allclose(ep.planned, planned, atol=1e-4):
        raise ValueError("episode's planned waypoints differ from the baseline's self-test; features would not compare")
    ex = ex or Extractor(robot, baseline.selftest)
    if baseline.calib is not None and ep.loads is None:
        warnings.append("episode has no loads: position features only; load-based faults cannot be seen")
    a = ex.align(ep)
    f = ex.position_features(a)
    if baseline.calib is not None and a.loads is not None:
        f |= ex.load_features(a, baseline.calib)
    z = baseline.z(f)
    use = ~np.isnan(z)
    # Without loads, max|z| runs over fewer features than the threshold was set on: no more false alarms, less
    # sensitivity.
    s = Baseline.score(z[use])
    out = Diagnosis(
        s,
        baseline.threshold,
        s > baseline.threshold,
        {k: float(v) for k, v, u in zip(baseline.names, z, use, strict=True) if u},
        f,
        a.lag_s,
        warnings=warnings,
    )
    clf = baseline.classifier
    if out.alarm and clf is not None and bool(np.all(use)):
        out.label, out.neighbours = clf.predict(z)
    elif out.alarm and clf is not None:
        warnings.append("classifier skipped: it was trained on the full feature set")
    return out
