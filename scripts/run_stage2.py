"""Stage 2 study (simulation only): faults on every joint, detection, classification, minimum detectable magnitude.

    uv run python scripts/run_stage2.py --robot roarm_m3 --design v2
    uv run python scripts/run_stage2.py --robot roarm_m3 --design v1      # the stage-1 self-test, for comparison
    uv run python scripts/run_stage2.py --robot ur5e --design v2

Seed ranges never overlap:
  healthy      0..H1-1 fit the baseline (load calibration, feature mean/std)
               10000.. set the alarm threshold (5% false alarms)
               20000.. measure the false-alarm rate (reported)
  faults       100000.. train the classifier (k chosen by a 2-fold split of these seeds only)
               200000.. test: every reported detection rate, confusion matrix and magnitude error
Feature-set ablations ("stage1" = the stage-1 features only) reuse the same runs, refit from the fit set.
Per-run features are cached in <out>/<robot>_<design>/features.json; --analyse-only re-reads them.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from armdoctor import robot as R
from armdoctor import selftest as S
from armdoctor.diagnose import Baseline, Classifier, Label
from armdoctor.episode import Episode
from armdoctor.features import Extractor
from armdoctor.plant import KINDS, UNITS, Faults, Plant

GRID: dict[str, list[float]] = {
    "zero_offset": [0.25, 0.5, 1.0, 2.0, 3.0],
    "friction": [1.25, 1.5, 2.0, 3.0],
    "gain": [0.9, 0.8, 0.6, 0.4],
    "backlash": [0.1, 0.25, 0.5, 1.0],
}
PAYLOAD = {"roarm_m3": [0.02, 0.05, 0.1, 0.2], "ur5e": [0.1, 0.25, 0.5, 1.0]}
STAGE1_KEYS = ("pos_rms", "pos_bias", "pos_hyst", "load_rms", "load_bias")
DETECT_GOAL = 0.9

_W: dict[str, Any] = {}


def _init(robot: str, design: str, baseline: dict[str, Any] | None) -> None:
    r = R.load(robot)
    t = S.build(r, design)
    _W.update(robot=r, test=t, ex=Extractor(r, t), baseline=Baseline.from_dict(baseline) if baseline else None)


def _episode(job: tuple[int, str, int, float]) -> dict[str, Any]:
    seed, kind, joint, mag = job
    r = _W["robot"]
    faults = None if kind == "healthy" else Faults.single(r.n, kind, mag, max(joint, 0))
    return Plant(r, seed, faults).run(_W["test"])


def _features(job: tuple[int, str, int, float]) -> dict[str, Any]:
    ep = Episode.from_dict(_episode(job), _W["robot"].n)
    f = _W["ex"].features(ep, _W["baseline"].calib)
    seed, kind, joint, mag = job
    return {"seed": seed, "kind": kind, "joint": joint, "magnitude": mag, "f": f}


def cells(robot: R.Robot) -> list[tuple[str, int, float]]:
    out = [("payload", -1, m) for m in PAYLOAD.get(robot.name, [0.02, 0.05, 0.1, 0.2])]
    for kind, mags in GRID.items():
        for j in range(robot.n):
            out += [(kind, j, m) for m in mags]
    return out


def simulate(args: argparse.Namespace, out: Path) -> None:
    r = R.load(args.robot)
    t = S.build(r, args.design)
    problems = S.verify(t, r)
    if problems:
        raise SystemExit("self-test fails mjguard: " + "; ".join(problems))
    t0 = time.time()
    fit_jobs = [(s, "healthy", -1, 0.0) for s in range(args.healthy_fit)]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.robot, args.design, None)) as pool:
        eps = [Episode.from_dict(e, r.n) for e in pool.map(_episode, fit_jobs, chunksize=4)]
    ex = Extractor(r, t)
    base = Baseline.fit(ex, eps, provenance={"source": "synthetic plant (armdoctor.plant)"})
    print(f"baseline fitted on {len(eps)} healthy runs in {time.time() - t0:.0f}s")
    jobs: list[tuple[int, str, int, float]] = list(fit_jobs)
    jobs += [(10_000 + i, "healthy", -1, 0.0) for i in range(args.healthy_thr)]
    jobs += [(20_000 + i, "healthy", -1, 0.0) for i in range(args.healthy_test)]
    seed_train, seed_test = 100_000, 200_000
    for kind, joint, mag in cells(r):
        for _ in range(args.train):
            jobs.append((seed_train, kind, joint, mag))
            seed_train += 1
        for _ in range(args.test):
            jobs.append((seed_test, kind, joint, mag))
            seed_test += 1
    with ProcessPoolExecutor(
        args.workers, initializer=_init, initargs=(args.robot, args.design, base.to_dict())
    ) as pool:
        rows = list(pool.map(_features, jobs, chunksize=8))
    print(f"{len(rows)} runs in {time.time() - t0:.0f}s")
    meta = {
        "robot": r.name,
        "joints": list(r.joints),
        "design": args.design,
        "selftest_s": round(t.duration_s, 1),
        "selftest_fingerprint": t.fingerprint(),
        "baseline": base.to_dict(),
    }
    (out / "features.json").write_text(json.dumps({"meta": meta, "rows": rows}))


def split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    def pick(lo: int, hi: int) -> list[dict[str, Any]]:
        return [r for r in rows if lo <= r["seed"] < hi]

    return {
        "fit": pick(0, 10_000),
        "thr": pick(10_000, 20_000),
        "fa": pick(20_000, 100_000),
        "train": pick(100_000, 200_000),
        "test": pick(200_000, 10**9),
    }


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def analyse(data: dict[str, Any], feature_set: str) -> dict[str, Any]:
    meta, sp = data["meta"], split(data["rows"])
    joints: list[str] = meta["joints"]
    names = list(sp["fit"][0]["f"])
    if feature_set == "stage1":
        names = [n for n in names if n.split(".")[-1] in STAGE1_KEYS]
    elif feature_set == "position":
        names = [n for n in names if n.split(".")[-1].startswith("pos_")]

    def mat(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[r["f"][k] for k in names] for r in rows])

    xfit = mat(sp["fit"])
    mean, std = xfit.mean(0), xfit.std(0)
    floor_keys = ("pos_rms", "load_rms", "fric", "zero")
    noise_floor = {
        j: {
            k: [round(float(mean[names.index(f"{j}.{k}")]), 4), round(float(std[names.index(f"{j}.{k}")]), 4)]
            for k in floor_keys
            if f"{j}.{k}" in names
        }
        for j in joints
    }
    keep = std > 1e-6 * (np.abs(mean) + 1e-9)
    names = [n for n, k in zip(names, keep, strict=True) if k]
    mean, std = mean[keep], std[keep]

    def z(rows: list[dict[str, Any]]) -> np.ndarray:
        return (mat(rows) - mean) / std

    def score(zz: np.ndarray) -> np.ndarray:
        return np.max(np.abs(zz), axis=1)

    threshold = float(np.quantile(score(z(sp["thr"])), 0.95))
    fa_scores = score(z(sp["fa"]))
    fa = int(np.sum(fa_scores > threshold))

    def label(r: dict[str, Any]) -> Label:
        return Label(r["kind"], r["joint"], r["magnitude"])

    ztr, ltr = z(sp["train"]), [label(r) for r in sp["train"]]
    # k by 2-fold cross-validation on the training seeds only (type + joint accuracy among all train runs).
    best_k, best_acc = 1, -1.0
    even = np.array([r["seed"] % 2 == 0 for r in sp["train"]])
    for k in (1, 3, 5, 9, 15):
        acc = []
        for fold in (even, ~even):
            clf = Classifier(ztr[fold], [lab for lab, f in zip(ltr, fold, strict=True) if f], k)
            idx = np.flatnonzero(~fold)
            acc += [clf.predict(ztr[i])[0].key() == ltr[i].key() for i in idx]
        if float(np.mean(acc)) > best_acc:
            best_k, best_acc = k, float(np.mean(acc))
    clf = Classifier(ztr, ltr, best_k)

    zte = z(sp["test"])
    ste = score(zte)
    detected = ste > threshold
    preds = [clf.predict(zz)[0] if d else None for zz, d in zip(zte, detected, strict=True)]
    tests = [label(r) for r in sp["test"]]

    by_cell: dict[tuple[str, int, float], list[int]] = {}
    for i, lab in enumerate(tests):
        by_cell.setdefault((lab.kind, lab.joint, lab.magnitude), []).append(i)
    cell_rows = []
    for (kind, joint, mag), idx in by_cell.items():
        det = int(detected[idx].sum())
        typed = [i for i in idx if preds[i] is not None and preds[i].kind == kind]  # type: ignore[union-attr]
        exact = [i for i in typed if preds[i].joint == joint]  # type: ignore[union-attr]
        rel = [
            abs(preds[i].magnitude - mag) / abs(mag - (1.0 if UNITS[kind] == "x" else 0.0))  # type: ignore[union-attr]
            for i in exact
        ]
        cell_rows.append(
            {
                "fault": kind,
                "joint": joints[joint] if joint >= 0 else None,
                "magnitude": mag,
                "unit": UNITS[kind],
                "n": len(idx),
                "detection_rate": round(det / len(idx), 3),
                "detection_ci95": wilson(det, len(idx)),
                "type_correct_of_detected": round(len(typed) / det, 3) if det else None,
                "type_and_joint_correct_of_detected": round(len(exact) / det, 3) if det else None,
                "median_rel_magnitude_error": round(float(np.median(rel)), 2) if rel else None,
                "median_score": round(float(np.median(ste[idx])), 2),
            }
        )

    # Minimum detectable magnitude: smallest grid value from which detection >= 90% for every larger value.
    mdm: dict[str, dict[str, Any]] = {}
    for kind in KINDS:
        for joint in [-1] if kind == "payload" else range(len(joints)):
            rows = sorted(
                (c for c in cell_rows if c["fault"] == kind and c["joint"] == (joints[joint] if joint >= 0 else None)),
                key=lambda c: abs(c["magnitude"] - (1.0 if UNITS[kind] == "x" else 0.0)),
            )
            best = None
            for c in reversed(rows):
                if c["detection_rate"] >= DETECT_GOAL:
                    best = c["magnitude"]
                else:
                    break
            mdm[f"{kind}@{joints[joint] if joint >= 0 else 'tcp'}"] = {"value": best, "unit": UNITS[kind]}

    # Confusion, fault-kind level, all test runs (undetected = "healthy").
    classes = ["healthy", *KINDS]
    conf = np.zeros((len(KINDS) + 1, len(classes)), dtype=int)
    for lab, p in zip(tests, preds, strict=True):
        conf[1 + KINDS.index(lab.kind), classes.index(p.kind if p else "healthy")] += 1
    fa_preds = [clf.predict(zz)[0] if s > threshold else None for zz, s in zip(z(sp["fa"]), fa_scores, strict=True)]
    for p in fa_preds:  # healthy row: the false-alarm test runs
        conf[0, classes.index(p.kind if p else "healthy")] += 1
    det_mask = np.array([p is not None for p in preds])
    joint_ok = [p.joint == t.joint for p, t in zip(preds, tests, strict=True) if p is not None and p.kind == t.kind]
    return {
        "feature_set": feature_set,
        "n_features": len(names),
        "healthy_noise_floor_mean_std": noise_floor,
        "threshold_max_abs_z": round(threshold, 2),
        "false_alarm_test": {
            "rate": round(fa / len(fa_scores), 3),
            "n": len(fa_scores),
            "ci95": wilson(fa, len(fa_scores)),
        },
        "classifier_k": best_k,
        "classifier_cv_accuracy_train": round(best_acc, 3),
        "detected_test_runs": int(det_mask.sum()),
        "type_accuracy_of_detected": round(
            float(np.mean([p.kind == t.kind for p, t in zip(preds, tests, strict=True) if p is not None])), 3
        ),
        "joint_accuracy_when_type_right": round(float(np.mean(joint_ok)), 3) if joint_ok else None,
        "confusion": {"rows_true": classes, "cols_pred": classes, "counts": conf.tolist()},
        "min_detectable": mdm,
        "cells": cell_rows,
    }


def plots(res: dict[str, Any], meta: dict[str, Any], out: Path) -> None:
    joints = meta["joints"]
    # Detection heatmap per fault kind: joints x magnitudes.
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    for ax, kind in zip(axes, KINDS, strict=True):
        cs = [c for c in res["cells"] if c["fault"] == kind]
        mags = sorted({c["magnitude"] for c in cs}, key=lambda m: abs(m - (1.0 if UNITS[kind] == "x" else 0.0)))
        rows = [None] if kind == "payload" else joints
        grid = np.full((len(rows), len(mags)), np.nan)
        for c in cs:
            grid[rows.index(c["joint"]), mags.index(c["magnitude"])] = c["detection_rate"]
        ax.imshow(grid, vmin=0, vmax=1, cmap="Greys", aspect="auto")
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else "black")
        ax.set_xticks(range(len(mags)), [f"{m:g}" for m in mags], fontsize=7)
        ax.set_yticks(range(len(rows)), ["tcp"] if kind == "payload" else joints, fontsize=7)
        ax.set_title(f"{kind} ({UNITS[kind]})", fontsize=9)
    fig.suptitle(
        f"{meta['robot']} self-test {meta['design']}: detection rate at 5% false alarms "
        f"(held-out runs, simulation only)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "detection.png", dpi=120)
    plt.close(fig)
    conf = np.array(res["confusion"]["counts"], dtype=float)
    norm = conf / conf.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(norm, vmin=0, vmax=1, cmap="Greys")
    labels = res["confusion"]["rows_true"]
    for (i, j), v in np.ndenumerate(conf):
        ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=30, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("predicted (undetected = healthy)")
    ax.set_ylabel("true")
    ax.set_title(f"{meta['robot']} {meta['design']}: fault-type confusion (test runs, all magnitudes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="roarm_m3")
    ap.add_argument("--design", default="v2")
    ap.add_argument("--healthy-fit", type=int, default=100)
    ap.add_argument("--healthy-thr", type=int, default=100)
    ap.add_argument("--healthy-test", type=int, default=200)
    ap.add_argument("--train", type=int, default=10, help="runs per fault cell for the classifier")
    ap.add_argument("--test", type=int, default=12, help="held-out runs per fault cell")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("out/stage2"))
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    out: Path = args.out / f"{args.robot}_{args.design}"
    out.mkdir(parents=True, exist_ok=True)
    if not args.analyse_only:
        simulate(args, out)
    data = json.loads((out / "features.json").read_text())
    results = {fs: analyse(data, fs) for fs in ("all", "stage1", "position")}
    summary = {
        "note": "simulation only: synthetic perturbed plant vs nominal twin; not validated on hardware",
        "robot": data["meta"]["robot"],
        "design": data["meta"]["design"],
        "selftest_s": data["meta"]["selftest_s"],
        "runs": {k: len(v) for k, v in split(data["rows"]).items()},
        "results": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    plots(results["all"], data["meta"], out)
    for fs, res in results.items():
        print(
            f"[{fs}] features={res['n_features']} thr={res['threshold_max_abs_z']} FA={res['false_alarm_test']} "
            f"type_acc={res['type_accuracy_of_detected']} joint_acc={res['joint_accuracy_when_type_right']} "
            f"k={res['classifier_k']}"
        )
        print("   min detectable:", {k: v["value"] for k, v in res["min_detectable"].items()})
    print("confusion (all features):", json.dumps(results["all"]["confusion"]["counts"]))


if __name__ == "__main__":
    main()
