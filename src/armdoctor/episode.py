"""Episode logs: what the arm was asked to do and what it reported.

armdoctor-episode/1 (JSON):
  format      "armdoctor-episode/1"
  robot       robot name; joints: arm joint names, in column order
  selftest    fingerprint of the self-test that ran (optional; checked against the baseline when present)
  period_s    seconds per planned waypoint; start: arm joints at t = 0; planned: [[q...], ...]
  measured    [[t, q...], ...] reported arm joint positions (rad or m), t in seconds
  loads       optional [[t, l...], ...] reported actuator loads in any consistent unit (fitted on healthy runs)
  truth       optional, synthetic episodes only: the plant's parameters. armdoctor never reads it when checking.

roarm-mcp episode files (version 1: `start_joints`, `planned`, `measured` with six joint columns) are accepted
too; the first len(joints) columns are used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Vec = NDArray[np.float64]


@dataclass
class Episode:
    t: Vec  # sample times (s), starting at 0
    q: Vec  # n x J reported positions
    loads: Vec | None  # n x J or None
    start: Vec
    planned: Vec
    period_s: float
    selftest: str | None = None
    robot: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any], n_joints: int) -> Episode:
        if d.get("format") == "armdoctor-episode/1":
            start = d["start"]
        elif d.get("version") == 1 and "start_joints" in d:
            start = d["start_joints"]
        else:
            raise ValueError("not an armdoctor-episode/1 or roarm-mcp version-1 episode")
        meas = np.asarray(d["measured"], dtype=float)
        if meas.ndim != 2 or meas.shape[1] < n_joints + 1 or len(meas) < 10:
            raise ValueError(f"measured must have at least 10 rows of [t, q0..q{n_joints - 1}]")
        t = meas[:, 0] - meas[0, 0]
        loads = None
        if d.get("loads"):
            raw = np.asarray(d["loads"], dtype=float)
            if raw.shape[0] != meas.shape[0] or raw.shape[1] < n_joints + 1:
                raise ValueError("loads must have one [t, l...] row per measured row")
            loads = raw[:, 1 : n_joints + 1]
        return cls(
            t=t,
            q=meas[:, 1 : n_joints + 1],
            loads=loads,
            start=np.asarray(start, dtype=float)[:n_joints],
            planned=np.asarray(d["planned"], dtype=float)[:, :n_joints],
            period_s=float(d["period_s"]),
            selftest=d.get("selftest"),
            robot=d.get("robot"),
        )

    @classmethod
    def load(cls, path: str | Path, n_joints: int) -> Episode:
        return cls.from_dict(json.loads(Path(path).read_text()), n_joints)
