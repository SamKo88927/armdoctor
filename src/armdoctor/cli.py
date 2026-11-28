"""Command line: build and verify the self-test, fit a baseline, check an episode.

armdoctor robots
armdoctor selftest --robot ur5e -o selftest.json           # generate; refuses to write if mjguard rejects it
armdoctor verify selftest.json --robot ur5e
armdoctor baseline --robot ur5e --selftest selftest.json --healthy runs/*.json -o baseline.json
armdoctor baseline --robot ur5e --selftest selftest.json --simulate 60 --classifier -o baseline.json
armdoctor simulate --robot ur5e --selftest selftest.json --seed 7 --fault friction:elbow_joint:3 -o ep.json
armdoctor check ep.json --robot ur5e --baseline baseline.json -o report       # report.json + report.html
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import report as rep
from . import robot as R
from . import selftest as S
from . import synthetic
from .diagnose import Baseline, Classifier, Label, diagnose
from .episode import Episode
from .features import Extractor
from .plant import KINDS, Faults, Plant

SIM_GRID: dict[str, list[float]] = {
    "zero_offset": [0.5, 1.0, 2.0, 3.0],
    "friction": [1.5, 2.0, 3.0],
    "gain": [0.8, 0.6, 0.4],
    "backlash": [0.25, 0.5, 1.0],
}


def _load_test(path: str, robot: R.Robot) -> S.SelfTest:
    test = S.SelfTest.load(path)
    problems = S.verify(test, robot)
    if problems:
        sys.exit("self-test does not pass mjguard's checks:\n  " + "\n  ".join(problems))
    return test


def cmd_robots(_: argparse.Namespace) -> None:
    print("\n".join(R.available()))


def cmd_selftest(a: argparse.Namespace) -> None:
    robot = R.load(a.robot)
    test = S.build(robot, a.design)
    problems = S.verify(test, robot)
    if problems:
        sys.exit("generated self-test fails mjguard's checks (not written):\n  " + "\n  ".join(problems))
    test.save(a.output)
    kinds = {k: sum(1 for s in test.segments if s.kind == k) for k in ("move", "dwell", "sweep")}
    print(
        f"{a.output}: {robot.name} self-test {test.design}, {len(test.waypoints)} waypoints, "
        f"{test.duration_s:.1f} s, segments {kinds}; passes mjguard (limits of '{robot.name}')"
    )


def cmd_verify(a: argparse.Namespace) -> None:
    robot = R.load(a.robot)
    problems = S.verify(S.SelfTest.load(a.selftest), robot)
    if problems:
        sys.exit("FAIL\n  " + "\n  ".join(problems))
    print("OK: every waypoint passes mjguard; steps and speeds within its limits")


def _parse_fault(spec: str, robot: R.Robot) -> tuple[str, int, float]:
    try:
        kind, joint, mag = spec.split(":")
        mag_f = float(mag)
    except ValueError:
        sys.exit("--fault must be kind:joint:magnitude, e.g. friction:elbow:2 or payload:tcp:0.1")
    if kind not in KINDS:
        sys.exit(f"fault kind must be one of {', '.join(KINDS)}")
    j = -1 if kind == "payload" else (robot.joints.index(joint) if joint in robot.joints else int(joint))
    return kind, j, mag_f


def cmd_simulate(a: argparse.Namespace) -> None:
    robot = R.load(a.robot)
    test = _load_test(a.selftest, robot)
    faults = [_parse_fault(f, robot) for f in a.fault or []]
    ep = Plant(robot, a.seed, Faults.multi(robot.n, [(k, max(j, 0), m) for k, j, m in faults])).run(test)
    if a.no_loads:
        ep.pop("loads")
    Path(a.output).write_text(json.dumps(ep))
    print(f"{a.output}: synthetic episode, seed {a.seed}, {' + '.join(a.fault) if a.fault else 'healthy'}")


def cmd_baseline(a: argparse.Namespace) -> None:
    robot = R.load(a.robot)
    test = _load_test(a.selftest, robot)
    ex = Extractor(robot, test)
    if a.simulate:
        jobs = [(s, "healthy", -1, 0.0) for s in range(a.simulate)]
        fit = [Episode.from_dict(e, robot.n) for e in synthetic.episodes(a.robot, test, jobs, a.workers)]
        jobs = [(10_000 + s, "healthy", -1, 0.0) for s in range(a.simulate)]
        thr = [Episode.from_dict(e, robot.n) for e in synthetic.episodes(a.robot, test, jobs, a.workers)]
        source = f"synthetic plant: {a.simulate} healthy runs fit, {a.simulate} others set the threshold"
    else:
        if not a.healthy or not a.threshold_runs:
            sys.exit("give --healthy and --threshold-runs (disjoint healthy episodes), or --simulate N")
        fit = [Episode.load(p, robot.n) for p in a.healthy]
        thr = [Episode.load(p, robot.n) for p in a.threshold_runs]
        source = f"recorded episodes: {len(fit)} fit, {len(thr)} set the threshold"
    base = Baseline.fit(ex, fit, use_loads=not a.no_loads, provenance={"source": source})
    base.set_threshold(np.array([Baseline.score(base.z(base.features(ex, e))) for e in thr]), a.false_alarm)
    if a.classifier:
        jobs = []
        seed = 100_000
        pay = [0.05, 0.1, 0.2] if robot.name == "roarm_m3" else [0.25, 0.5, 1.0]
        cells = [("payload", -1, m) for m in pay]
        cells += [(k, j, m) for k, ms in SIM_GRID.items() for j in range(robot.n) for m in ms]
        for kind, j, m in cells:
            for _ in range(a.per_cell):
                jobs.append((seed, kind, j, m))
                seed += 1
        eps = synthetic.episodes(a.robot, test, jobs, a.workers)
        z = np.array([base.z(base.features(ex, Episode.from_dict(e, robot.n))) for e in eps])
        base.classifier = Classifier(z, [Label(k, j, m) for _, k, j, m in jobs], k=a.k).fit_magnitude()
        base.provenance["classifier_source"] = f"synthetic plant faults, {a.per_cell} runs per cell, {len(cells)} cells"
    base.save(a.output)
    print(
        f"{a.output}: {len(base.names)} features, threshold max|z| = {base.threshold:.2f} "
        f"({a.false_alarm:.0%} false alarms on the threshold runs); {source}"
    )


def cmd_check(a: argparse.Namespace) -> None:
    robot = R.load(a.robot)
    base = Baseline.load(a.baseline)
    if base.robot != robot.name:
        sys.exit(f"baseline is for {base.robot!r}, not {robot.name!r}")
    ep = Episode.load(a.episode, robot.n)
    try:
        diag = diagnose(base, robot, ep)
    except ValueError as exc:
        sys.exit(str(exc))
    report = rep.build(base, diag, Path(a.episode).name)
    stem = a.output.removesuffix(".json").removesuffix(".html")  # not with_suffix: "report_0.5" must stay whole
    json_path, html_path = Path(stem + ".json"), Path(stem + ".html")
    json_path.write_text(json.dumps(report, indent=1))
    html_path.write_text(rep.to_html(report))
    line = f"{report['status'].upper()}: score {diag.score:.1f} (threshold {diag.threshold:.1f})"
    if report["diagnosis"]:
        d = report["diagnosis"]
        line += f"; most similar: {d['fault']} on {d['joint']}, ~{d['magnitude']:.3g} {d['unit']}"
    print(line)
    print(f"wrote {json_path} and {html_path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="armdoctor", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("robots", help="list bundled robots and mjguard presets").set_defaults(fn=cmd_robots)

    p = sub.add_parser("selftest", help="generate the self-test trajectory (checked by mjguard)")
    p.add_argument("--robot", required=True)
    p.add_argument("--design", default="v2", choices=["v1", "v2"])
    p.add_argument("-o", "--output", default="selftest.json")
    p.set_defaults(fn=cmd_selftest)

    p = sub.add_parser("verify", help="re-check a stored self-test against mjguard")
    p.add_argument("selftest")
    p.add_argument("--robot", required=True)
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("simulate", help="synthetic episode from the perturbed plant (simulation only)")
    p.add_argument("--robot", required=True)
    p.add_argument("--selftest", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fault",
        action="append",
        help="kind:joint:magnitude, e.g. friction:elbow:2, zero_offset:shoulder:1.5, payload:tcp:0.1; repeat for "
        "simultaneous faults",
    )
    p.add_argument("--no-loads", action="store_true", help="drop the load channel")
    p.add_argument("-o", "--output", default="episode.json")
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("baseline", help="fit the healthy baseline (and optionally a classifier)")
    p.add_argument("--robot", required=True)
    p.add_argument("--selftest", required=True)
    p.add_argument("--healthy", nargs="*", help="healthy episodes that fit the statistics")
    p.add_argument("--threshold-runs", nargs="*", help="other healthy episodes that set the alarm threshold")
    p.add_argument("--simulate", type=int, default=0, help="use N + N synthetic healthy runs instead")
    p.add_argument("--classifier", action="store_true", help="train the fault classifier on synthetic faults")
    p.add_argument("--per-cell", type=int, default=4)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--false-alarm", type=float, default=0.05)
    p.add_argument("--no-loads", action="store_true", help="position features only")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("-o", "--output", default="baseline.json")
    p.set_defaults(fn=cmd_baseline)

    p = sub.add_parser("check", help="check an episode against a baseline; writes JSON + HTML")
    p.add_argument("episode")
    p.add_argument("--robot", required=True)
    p.add_argument("--baseline", required=True)
    p.add_argument("-o", "--output", default="report")
    p.set_defaults(fn=cmd_check)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
