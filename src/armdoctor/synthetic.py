"""Synthetic episodes from the perturbed plant, in parallel. Simulation only: for studies, demos and tests."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from .plant import Faults, Plant
from .robot import Robot, load
from .selftest import SelfTest

Job = tuple[int, str, int, float]  # seed, fault kind ("healthy" for none), joint (-1 for payload), magnitude

_W: dict[str, Any] = {}


def _init(robot_spec: str, test: dict[str, Any]) -> None:
    _W["robot"] = load(robot_spec)
    _W["test"] = SelfTest.from_dict(test)


def run_job(robot: Robot, test: SelfTest, job: Job) -> dict[str, Any]:
    seed, kind, joint, mag = job
    faults = None if kind == "healthy" else Faults.single(robot.n, kind, mag, max(joint, 0))
    return Plant(robot, seed, faults).run(test)


def _run(job: Job) -> dict[str, Any]:
    return run_job(_W["robot"], _W["test"], job)


def episodes(robot_spec: str, test: SelfTest, jobs: list[Job], workers: int | None = None) -> list[dict[str, Any]]:
    """Run the jobs; `robot_spec` must be loadable in a fresh process (preset name or file path)."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(jobs) < 4:
        robot = load(robot_spec)
        return [run_job(robot, test, j) for j in jobs]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(robot_spec, test.to_dict())) as pool:
        return list(pool.map(_run, jobs, chunksize=4))
