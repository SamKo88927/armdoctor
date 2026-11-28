"""The study behind TECH_REPORT.md (simulation only): detection, false alarms, classification, continuous magnitude,
simultaneous faults, all on held-out seeds of the synthetic plant.

    uv run python scripts/run_study.py --robot roarm_m3             # ~4 min on 12 workers
    uv run python scripts/run_study.py --robot ur5e                 # ~15 min
    uv run python scripts/run_study.py --robot roarm_m3 --jitter 0.5 --no-extra   # jittered feedback times

Seed ranges never overlap, and every procedure (threshold rule, k, magnitude maps) is fixed on fit/thr/train seeds:
  healthy   0..199          fit the baseline (load calibration, feature mean/std)
            10000..10999    set the alarm threshold (split-conformal, 5% false alarms)
            30000..31999    measure the false-alarm rate (reported)
  faults    100000..        train the classifier and the magnitude maps (k by a 2-fold split of these seeds only)
            200000..        test, on the training grid of magnitudes
            400000..        test, magnitudes between the grid values (continuous magnitude estimate)
            500000..        test, two simultaneous faults
Healthy seeds 20000..20199 measured the 6.0% UR5e false-alarm rate of the earlier study; they are not used here.
Per-run features are cached in <out>/<name>/features.json (not tracked); --analyse-only re-reads them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from armdoctor import robot as R
from armdoctor import selftest as S
from armdoctor.diagnose import Baseline, Classifier, Label, conformal_threshold
from armdoctor.episode import Episode
from armdoctor.features import Extractor
from armdoctor.plant import KINDS, UNITS, Faults, Plant, SensorSpec

GRID: dict[str, list[float]] = {
    "zero_offset": [0.25, 0.5, 1.0, 2.0, 3.0],
    "friction": [1.25, 1.5, 2.0, 3.0],
    "gain": [0.9, 0.8, 0.6, 0.4],
    "backlash": [0.1, 0.25, 0.5, 1.0],
}
PAYLOAD = {"roarm_m3": [0.02, 0.05, 0.1, 0.2], "ur5e": [0.1, 0.25, 0.5, 1.0]}
# Between the grid values, inside the grid range (no extrapolation).
OFF_GRID: dict[str, list[float]] = {
    "zero_offset": [0.375, 0.75, 1.5, 2.5],
    "friction": [1.375, 1.75, 2.5],
    "gain": [0.85, 0.7, 0.5],
    "backlash": [0.175, 0.375, 0.75],
}
OFF_GRID_PAYLOAD = {"roarm_m3": [0.035, 0.075, 0.15], "ur5e": [0.175, 0.375, 0.75]}
# Simultaneous faults: one magnitude per kind, each detected >= 90% alone on most joints in the earlier study.
MULTI_MAG = {"zero_offset": 2.0, "friction": 3.0, "gain": 0.6, "backlash": 0.5}
MULTI_PAYLOAD = {"roarm_m3": 0.1, "ur5e": 0.5}
MULTI_RUNS = 24
ZERO_JOINT = 1  # zero offsets go on the second joint (shoulder / shoulder_lift), the one where 2 deg is visible
FALSE_ALARM = 0.05
DETECT_GOAL = 0.9
KS = (1, 3, 5, 9, 15)

Spec = list[tuple[str, int, float]]  # simultaneous faults: (kind, joint (-1 payload), magnitude)
Job = tuple[int, str, Spec]  # seed, group, faults

_W: dict[str, Any] = {}


def _init(robot: str, jitter: float, baseline: dict[str, Any] | None) -> None:
    r = R.load(robot)
    t = S.build(r, "v2")
    _W.update(robot=r, test=t, ex=Extractor(r, t), jitter=jitter)
    _W["baseline"] = Baseline.from_dict(baseline) if baseline else None


def _episode(job: Job) -> dict[str, Any]:
    seed, _, spec = job
    r = _W["robot"]
    faults = Faults.multi(r.n, [(k, max(j, 0), m) for k, j, m in spec])
    return Plant(r, seed, faults, SensorSpec(jitter=_W["jitter"])).run(_W["test"])


def _features(job: Job) -> dict[str, Any]:
    ep = Episode.from_dict(_episode(job), _W["robot"].n)
    seed, group, spec = job
    return {"seed": seed, "group": group, "faults": spec, "f": _W["ex"].features(ep, _W["baseline"].calib)}


def jobs_for(robot: R.Robot, extra: bool) -> list[Job]:
    jobs: list[Job] = []
    jobs += [(10_000 + i, "thr", []) for i in range(1000)]
    jobs += [(30_000 + i, "fa", []) for i in range(2000)]
    pay = PAYLOAD.get(robot.name, PAYLOAD["roarm_m3"])
    grid = [("payload", -1, m) for m in pay] + [(k, j, m) for k, ms in GRID.items() for j in range(robot.n) for m in ms]
    seed_train, seed_test = 100_000, 200_000
    for cell in grid:
        jobs += [(seed_train + i, "train", [cell]) for i in range(10)]
        jobs += [(seed_test + i, "test", [cell]) for i in range(12)]
        seed_train, seed_test = seed_train + 10, seed_test + 12
    if not extra:
        return jobs
    off = [("payload", -1, m) for m in OFF_GRID_PAYLOAD.get(robot.name, OFF_GRID_PAYLOAD["roarm_m3"])]
    off += [(k, j, m) for k, ms in OFF_GRID.items() for j in range(robot.n) for m in ms]
    seed = 400_000
    for cell in off:
        jobs += [(seed + i, "offgrid", [cell]) for i in range(12)]
        seed += 12
    rng = np.random.default_rng(12345)  # joint choices for the simultaneous-fault runs
    seed = 500_000
    mags = MULTI_MAG | {"payload": MULTI_PAYLOAD.get(robot.name, 0.1)}
    for a, b in itertools.combinations_with_replacement(KINDS, 2):
        if a == b == "payload":
            continue
        for _ in range(MULTI_RUNS):
            spec: Spec = []
            used: set[int] = set()
            for kind in (a, b):
                if kind == "payload":
                    j = -1
                elif kind == "zero_offset" and ZERO_JOINT not in used:
                    j = ZERO_JOINT
                elif kind == "zero_offset":
                    j = ZERO_JOINT + 1  # two offsets: shoulder and elbow
                else:
                    j = int(rng.choice([x for x in range(robot.n) if x not in used]))
                used.add(j)
                spec.append((kind, j, mags[kind]))
            jobs.append((seed, "multi", spec))
            seed += 1
    return jobs


def simulate(args: argparse.Namespace, out: Path) -> None:
    r = R.load(args.robot)
    t = S.build(r, "v2")
    problems = S.verify(t, r)
    if problems:
        raise SystemExit("self-test fails mjguard: " + "; ".join(problems))
    t0 = time.time()
    fit_jobs: list[Job] = [(s, "fit", []) for s in range(200)]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.robot, args.jitter, None)) as pool:
        eps = [Episode.from_dict(e, r.n) for e in pool.map(_episode, fit_jobs, chunksize=4)]
    ex = Extractor(r, t)
    base = Baseline.fit(ex, eps, provenance={"source": "synthetic plant (armdoctor.plant)", "jitter": args.jitter})
    print(f"baseline fitted on {len(eps)} healthy runs in {time.time() - t0:.0f}s", flush=True)
    jobs = fit_jobs + jobs_for(r, not args.no_extra)
    with ProcessPoolExecutor(
        args.workers, initializer=_init, initargs=(args.robot, args.jitter, base.to_dict())
    ) as pool:
        rows = list(pool.map(_features, jobs, chunksize=8))
    wall = time.time() - t0
    print(f"{len(rows)} runs in {wall:.0f}s", flush=True)
    meta = {
        "robot": r.name,
        "joints": list(r.joints),
        "jitter": args.jitter,
        "selftest_s": round(t.duration_s, 1),
        "selftest_fingerprint": t.fingerprint(),
        "wall_s": round(wall),
        "workers": args.workers,
        "baseline": base.to_dict(),
    }
    (out / "features.json").write_text(json.dumps({"meta": meta, "rows": rows}))


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def neutral(kind: str) -> float:
    return 1.0 if UNITS[kind] == "x" else 0.0


def analyse(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = data["meta"]
    joints: list[str] = meta["joints"]
    base = Baseline.from_dict(meta["baseline"])
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in data["rows"]:
        groups.setdefault(row["group"], []).append(row)

    def z(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.array([base.z(r["f"]) for r in rows])

    def score(zz: np.ndarray) -> np.ndarray:
        return np.max(np.abs(zz), axis=1)

    # ---------------------------------------------------------------- threshold and false alarms
    s_thr, s_fa = score(z(groups["thr"])), score(z(groups["fa"]))
    threshold = conformal_threshold(s_thr, FALSE_ALARM)
    fa = int(np.sum(s_fa > threshold))
    quantile_thr = float(np.quantile(s_thr, 1 - FALSE_ALARM))
    fa_q = int(np.sum(s_fa > quantile_thr))
    # How much the realised rate varies with the size of the threshold set: resample the 1000 threshold runs.
    rng = np.random.default_rng(0)
    spread = {}
    for n in (100, 300, 1000):
        rates_c, rates_q = [], []
        for _ in range(2000):
            sub = rng.choice(s_thr, n, replace=n > len(s_thr) // 2)
            rates_c.append(float(np.mean(s_fa > conformal_threshold(sub, FALSE_ALARM))))
            rates_q.append(float(np.mean(s_fa > np.quantile(sub, 1 - FALSE_ALARM))))
        spread[str(n)] = {
            rule: {
                "mean": round(float(np.mean(rr)), 4),
                "p05_p95": [round(float(np.quantile(rr, 0.05)), 4), round(float(np.quantile(rr, 0.95)), 4)],
                "share_above_6pct": round(float(np.mean(np.array(rr) >= 0.06)), 3),
            }
            for rule, rr in (("conformal", rates_c), ("np_quantile", rates_q))
        }

    # ---------------------------------------------------------------- classifier, k by 2-fold CV on train seeds
    train = groups["train"]

    def label(r: dict[str, Any]) -> Label:
        kind, joint, mag = r["faults"][0]
        return Label(kind, joint, mag)

    ztr, ltr = z(train), [label(r) for r in train]
    even = np.array([r["seed"] % 2 == 0 for r in train])
    best_k, best_acc = 1, -1.0
    for k in KS:
        acc: list[bool] = []
        for fold in (even, ~even):
            clf = Classifier(ztr[fold], [lab for lab, f in zip(ltr, fold, strict=True) if f], k)
            acc += [clf.predict(ztr[i])[0].key() == ltr[i].key() for i in np.flatnonzero(~fold)]
        if float(np.mean(acc)) > best_acc:
            best_k, best_acc = k, float(np.mean(acc))
    clf = Classifier(ztr, ltr, best_k).fit_magnitude()

    # ---------------------------------------------------------------- single faults on the grid
    test = groups["test"]
    zte = z(test)
    ste = score(zte)
    det = ste > threshold
    tests = [label(r) for r in test]
    preds = [clf.predict(zz) if d else None for zz, d in zip(zte, det, strict=True)]
    by_cell: dict[tuple[str, int, float], list[int]] = {}
    for i, lab in enumerate(tests):
        by_cell.setdefault((lab.kind, lab.joint, lab.magnitude), []).append(i)
    cells = []
    for (kind, joint, mag), idx in by_cell.items():
        nd = int(det[idx].sum())
        exact = [i for i in idx if preds[i] is not None and preds[i][0].key() == (kind, joint)]  # type: ignore[index]
        typed = [i for i in idx if preds[i] is not None and preds[i][0].kind == kind]  # type: ignore[index]
        cells.append(
            {
                "fault": kind,
                "joint": joints[joint] if joint >= 0 else None,
                "magnitude": mag,
                "unit": UNITS[kind],
                "n": len(idx),
                "detected": nd,
                "detection_rate": round(nd / len(idx), 3),
                "detection_ci95": wilson(nd, len(idx)),
                "type_correct": len(typed),
                "type_and_joint_correct": len(exact),
                "median_score": round(float(np.median(ste[idx])), 2),
            }
        )
    mdm: dict[str, Any] = {}
    for kind in KINDS:
        for joint in [-1] if kind == "payload" else range(len(joints)):
            jn = joints[joint] if joint >= 0 else None
            rows = sorted(
                (c for c in cells if c["fault"] == kind and c["joint"] == jn),
                key=lambda c: abs(c["magnitude"] - neutral(kind)),
            )
            best = None
            for c in reversed(rows):
                if c["detection_rate"] >= DETECT_GOAL:
                    best = c["magnitude"]
                else:
                    break
            mdm[f"{kind}@{jn or 'tcp'}"] = {
                "value": best,
                "unit": UNITS[kind],
                "smallest_tested": best is not None and best == rows[0]["magnitude"],
            }
    classes = ["healthy", *KINDS]
    conf = np.zeros((len(classes), len(classes)), dtype=int)
    for lab, p in zip(tests, preds, strict=True):
        conf[classes.index(lab.kind), classes.index(p[0].kind if p else "healthy")] += 1
    zfa = z(groups["fa"])
    for zz, s in zip(zfa, s_fa, strict=True):
        conf[0, classes.index(clf.predict(zz)[0].kind if s > threshold else "healthy")] += 1
    joint_ok = [
        p[0].joint == t.joint for p, t in zip(preds, tests, strict=True) if p is not None and p[0].kind == t.kind
    ]

    # ---------------------------------------------------------------- magnitude: grid snap vs continuous
    def magnitude_errors(rows: list[dict[str, Any]], zz: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        sc = score(zz)
        for kind in KINDS:
            idx = [i for i, r in enumerate(rows) if r["faults"][0][0] == kind]
            if not idx:
                continue
            oracle, e2e_cont, e2e_snap, rel_cont, rel_snap = [], [], [], [], []
            n_ok = 0
            for i in idx:
                _, joint, mag = rows[i]["faults"][0]
                mm = clf.magnitude_maps.get((kind, joint))
                if mm is not None:
                    oracle.append(abs(mm(zz[i]) - mag))
                if sc[i] <= threshold:
                    continue
                lab, neigh = clf.predict(zz[i])
                if lab.key() != (kind, joint):
                    continue
                n_ok += 1
                snap = Classifier.neighbour_magnitude(neigh, lab.key())
                e2e_cont.append(abs(lab.magnitude - mag))
                e2e_snap.append(abs(snap - mag))
                rel_cont.append(abs(lab.magnitude - mag) / abs(mag - neutral(kind)))
                rel_snap.append(abs(snap - mag) / abs(mag - neutral(kind)))

            def med(v: list[float]) -> float | None:
                return round(float(np.median(v)), 4) if v else None

            out[kind] = {
                "unit": UNITS[kind],
                "runs": len(idx),
                "detected_and_labelled_right": n_ok,
                "share_labelled_right": round(n_ok / len(idx), 3),
                "oracle_label_median_abs_error": med(oracle),
                "median_abs_error_continuous": med(e2e_cont),
                "median_abs_error_grid_snap": med(e2e_snap),
                "median_rel_error_continuous": med(rel_cont),
                "median_rel_error_grid_snap": med(rel_snap),
                "p90_abs_error_continuous": round(float(np.quantile(e2e_cont, 0.9)), 4) if e2e_cont else None,
                "p90_abs_error_grid_snap": round(float(np.quantile(e2e_snap, 0.9)), 4) if e2e_snap else None,
            }
        return out

    magnitude = {"on_grid_test": magnitude_errors(test, zte)}
    maps = [
        {
            "fault": k,
            "joint": joints[j] if j >= 0 else None,
            "feature": base.names[mm.feature],
            "grid": mm.y,
        }
        for (k, j), mm in clf.magnitude_maps.items()
    ]
    raw: dict[str, Any] = {
        "threshold": threshold,
        "fa_scores": np.round(s_fa, 3).tolist(),
        "test": [
            {"fault": t.kind, "joint": t.joint, "magnitude": t.magnitude, "score": round(float(s), 3)}
            for t, s in zip(tests, ste, strict=True)
        ],
    }
    if "offgrid" in groups:
        off = groups["offgrid"]
        zoff = z(off)
        magnitude["off_grid_test"] = magnitude_errors(off, zoff)
        pts = []
        for r, zz, s in zip(off, zoff, score(zoff), strict=True):
            kind, joint, mag = r["faults"][0]
            lab, neigh = clf.predict(zz)
            ok = bool(s > threshold and lab.key() == (kind, joint))
            pts.append(
                {
                    "fault": kind,
                    "joint": joint,
                    "true": mag,
                    "continuous": round(lab.magnitude, 4) if ok else None,
                    "snap": Classifier.neighbour_magnitude(neigh, lab.key()) if ok else None,
                }
            )
        raw["offgrid"] = pts

    # ---------------------------------------------------------------- simultaneous faults
    multi: dict[str, Any] | None = None
    if "multi" in groups:
        single_rate = {(c["fault"], c["joint"], c["magnitude"]): c["detection_rate"] for c in cells}
        mrows = groups["multi"]
        zm = z(mrows)
        sm = score(zm)
        per_pair: dict[str, dict[str, int]] = {}
        totals: dict[str, dict[str, int]] = {}
        for r, zz, s in zip(mrows, zm, sm, strict=True):
            (ka, ja, ma), (kb, jb, mb) = r["faults"]
            ra = single_rate.get((ka, joints[ja] if ja >= 0 else None, ma), 0.0)
            rb = single_rate.get((kb, joints[jb] if jb >= 0 else None, mb), 0.0)
            stratum = "both_visible_alone" if min(ra, rb) >= DETECT_GOAL else "one_or_both_weak_alone"
            pair = f"{ka}+{kb}"
            if s <= threshold:
                outcome = "missed"
            else:
                lab, neigh = clf.predict(zz)
                if lab.key() in ((ka, ja), (kb, jb)):
                    per_pair.setdefault(pair, {}).setdefault(f"named:{lab.kind}", 0)
                    per_pair[pair][f"named:{lab.kind}"] += 1
                    other = (kb, jb) if lab.key() == (ka, ja) else (ka, ja)
                    outcome = (
                        "one_named_other_in_neighbours" if any(n.key() == other for n, _ in neigh) else "one_named"
                    )
                elif lab.kind in (ka, kb):
                    outcome = "right_type_wrong_joint"
                else:
                    outcome = "neither"
            for d, key in ((per_pair, pair), (totals, stratum), (totals, "all")):
                d.setdefault(key, {}).setdefault(outcome, 0)
                d[key][outcome] += 1
                d[key]["n"] = d[key].get("n", 0) + 1
        multi = {
            "outcomes": [
                "missed",
                "one_named",
                "one_named_other_in_neighbours",
                "right_type_wrong_joint",
                "neither",
            ],
            "magnitudes": MULTI_MAG | {"payload": MULTI_PAYLOAD.get(meta["robot"], 0.1)},
            "runs_per_pair": MULTI_RUNS,
            "by_pair": per_pair,
            "totals": totals,
        }

    # ---------------------------------------------------------------- noise floor (fit runs)
    fit = groups["fit"]
    floor: dict[str, Any] = {}
    for jn in joints:
        floor[jn] = {}
        for key in ("pos_rms", "load_rms", "fric", "zero"):
            v = np.array([r["f"].get(f"{jn}.{key}", math.nan) for r in fit])
            floor[jn][key] = [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]

    res = {
        "note": "simulation only: synthetic perturbed plant vs nominal twin; not validated on hardware",
        "robot": meta["robot"],
        "joints": joints,
        "jitter": meta["jitter"],
        "selftest_s": meta["selftest_s"],
        "wall_s": meta["wall_s"],
        "workers": meta["workers"],
        "runs": {g: len(v) for g, v in groups.items()},
        "n_features": len(base.names),
        "threshold": {
            "rule": "split-conformal: ceil((n+1)(1-alpha))-th smallest of n threshold-run scores, alpha = 0.05",
            "value": round(threshold, 3),
            "threshold_runs": len(s_thr),
        },
        "false_alarm_test": {"rate": round(fa / len(s_fa), 4), "n": len(s_fa), "k": fa, "ci95": wilson(fa, len(s_fa))},
        "false_alarm_np_quantile_rule": {
            "threshold": round(quantile_thr, 3),
            "rate": round(fa_q / len(s_fa), 4),
            "ci95": wilson(fa_q, len(s_fa)),
        },
        "false_alarm_vs_threshold_set_size": spread,
        "classifier_k": best_k,
        "classifier_cv_accuracy_train": round(best_acc, 3),
        "detected_test_runs": int(det.sum()),
        "test_runs": len(test),
        "type_accuracy_of_detected": round(
            float(np.mean([p[0].kind == t.kind for p, t in zip(preds, tests, strict=True) if p is not None])), 4
        ),
        "joint_accuracy_when_type_right": round(float(np.mean(joint_ok)), 4) if joint_ok else None,
        "confusion": {"classes": classes, "counts": conf.tolist()},
        "min_detectable": mdm,
        "cells": cells,
        "magnitude": magnitude,
        "magnitude_maps": maps,
        "multi_fault": multi,
        "healthy_noise_floor_mean_std": floor,
    }
    return res, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="roarm_m3")
    ap.add_argument("--jitter", type=float, default=0.0, help="feedback-time jitter of the plant (0 = fixed rate)")
    ap.add_argument("--no-extra", action="store_true", help="skip off-grid and simultaneous-fault runs")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=Path("out/study"))
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    name = args.robot + (f"_jitter{args.jitter:g}" if args.jitter else "")
    out: Path = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    if not args.analyse_only:
        simulate(args, out)
    data = json.loads((out / "features.json").read_text())
    res, raw = analyse(data)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    (out / "scores.json").write_text(json.dumps(raw))
    print(
        f"{name}: thr={res['threshold']['value']} FA={res['false_alarm_test']} "
        f"(np.quantile rule: {res['false_alarm_np_quantile_rule']['rate']}) k={res['classifier_k']} "
        f"type_acc={res['type_accuracy_of_detected']} joint_acc={res['joint_accuracy_when_type_right']}"
    )
    print("min detectable:", {k: v["value"] for k, v in res["min_detectable"].items()})


if __name__ == "__main__":
    main()
