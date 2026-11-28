"""Figures for TECH_REPORT.md, from out/study/*/{summary,scores}.json (written by run_study.py).

uv run python scripts/figures.py        # -> docs/figures/*.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from armdoctor import robot as R
from armdoctor import selftest as S
from armdoctor.plant import KINDS, UNITS

STUDY = Path("out/study")
OUT = Path("docs/figures")
# Categorical slots (fixed order), sequential blue ramp, text inks.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e34948"]
# The five line colours pass the colour-vision checks for adjacent pairs only (blue/violet are close for deutan
# vision), so every multi-line plot also varies the line style and marker: identity never rests on colour alone.
LS = ["-", "--", "-.", ":", (0, (6, 2, 1, 2, 1, 2))]
MK = ["o", "s", "^", "D", "v"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#a9c8ef", "#2a78d6", "#123a6b"])
ROBOTS = {"roarm_m3": "RoArm-M3 (5 joints)", "ur5e": "UR5e (6 joints)"}
KIND_LABEL = {
    "payload": "payload",
    "zero_offset": "zero offset",
    "friction": "friction",
    "gain": "weak gain",
    "backlash": "backlash",
}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)


def load(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    d = STUDY / name
    return json.loads((d / "summary.json").read_text()), json.loads((d / "scores.json").read_text())


def neutral(kind: str) -> float:
    return 1.0 if UNITS[kind] == "x" else 0.0


def roc(summaries: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, len(summaries), figsize=(10, 4.8), sharey=True)
    for ax, (name, (s, raw)) in zip(axes, summaries.items(), strict=True):
        fa = np.sort(np.asarray(raw["fa_scores"]))
        thr = np.unique(np.concatenate([fa, [t["score"] for t in raw["test"]]]))[::-1]
        fpr = 1 - np.searchsorted(fa, thr, side="right") / len(fa)
        for i, kind in enumerate(KINDS):
            sc = np.sort([t["score"] for t in raw["test"] if t["fault"] == kind])
            tpr = 1 - np.searchsorted(sc, thr, side="right") / len(sc)
            auc = float(np.trapezoid(np.concatenate([[0], tpr, [1]]), np.concatenate([[0], fpr, [1]])))
            ax.plot(
                fpr * 100,
                tpr * 100,
                color=C[i],
                lw=2,
                ls=LS[i],
                marker=MK[i],
                markevery=0.12,
                ms=5,
                label=f"{KIND_LABEL[kind]} (AUC {auc:.2f})",
            )
        op = s["false_alarm_test"]["rate"] * 100
        ax.axvline(op, color=INK2, lw=1, ls="--")
        ax.text(op * 1.08, 3, f"operating point\n{op:.1f}% false alarms", color=INK2, fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(0.05, 100)
        ax.set_ylim(0, 101)
        ax.set_xlabel("false-alarm rate on held-out healthy runs (%, log scale)")
        ax.set_title(ROBOTS[name])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
    axes[0].set_ylabel("detection rate, all joints and magnitudes (%)")
    fig.suptitle("Detection vs false alarms (ROC), held-out test runs, simulation only", fontsize=10, color=INK)
    fig.savefig(OUT / "roc.png")
    plt.close(fig)


def detection(name: str, s: dict[str, Any]) -> None:
    joints = s["joints"]
    widths = [1] + [len(joints)] * 4
    fig, axes = plt.subplots(
        1, 5, figsize=(14, 2.2 + 0.32 * len(joints)), gridspec_kw={"width_ratios": [4, 5, 4, 4, 4]}
    )
    del widths
    for ax, kind in zip(axes, KINDS, strict=True):
        cs = [c for c in s["cells"] if c["fault"] == kind]
        mags = sorted({c["magnitude"] for c in cs}, key=lambda m: abs(m - neutral(kind)))
        rows = [None] if kind == "payload" else joints
        grid = np.full((len(rows), len(mags)), np.nan)
        for c in cs:
            grid[rows.index(c["joint"]), mags.index(c["magnitude"])] = c["detection_rate"]
        ax.imshow(grid * 100, vmin=0, vmax=100, cmap=SEQ, aspect="auto")
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(mags)), [f"{m:g}" for m in mags], fontsize=8)
        ax.set_yticks(range(len(rows)), ["tool point"] if kind == "payload" else joints, fontsize=8)
        ax.set_xlabel(f"magnitude ({UNITS[kind]})")
        ax.set_title(KIND_LABEL[kind])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle(
        f"{ROBOTS[name]}: detection rate per fault cell at {s['false_alarm_test']['rate']:.1%} measured false alarms "
        f"(12 held-out runs per cell, simulation only)",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"detection_{name}.png")
    plt.close(fig)


def confusion(summaries: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, len(summaries), figsize=(11, 4.4))
    for ax, (name, (s, _)) in zip(axes, summaries.items(), strict=True):
        conf = np.array(s["confusion"]["counts"], dtype=float)
        norm = conf / conf.sum(axis=1, keepdims=True)
        labels = [KIND_LABEL.get(c, c) for c in s["confusion"]["classes"]]
        ax.imshow(norm * 100, vmin=0, vmax=100, cmap=SEQ)
        for (i, j), v in np.ndenumerate(conf):
            ax.text(
                j, i, f"{int(v)}", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else INK
            )
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("predicted (not detected = healthy)")
        ax.set_ylabel("true fault type")
        ax.set_title(ROBOTS[name])
        ax.grid(False)
    fig.suptitle(
        "Fault-type confusion, held-out runs, all joints and magnitudes (counts; shade = row share)",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(OUT / "confusion.png")
    plt.close(fig)


def magnitude(summaries: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> None:
    fig, axes = plt.subplots(len(summaries), 5, figsize=(14, 5.6))
    rng = np.random.default_rng(0)
    for r, (name, (_, raw)) in enumerate(summaries.items()):
        for c, kind in enumerate(KINDS):
            ax = axes[r, c]
            pts = [p for p in raw["offgrid"] if p["fault"] == kind and p["continuous"] is not None]
            if pts:
                t = np.array([p["true"] for p in pts])
                w = 0.012 * (t.max() - t.min() + 1e-9)
                ax.scatter(
                    t - w + rng.normal(0, w / 2, len(t)),
                    [p["snap"] for p in pts],
                    s=14,
                    color=C[1],
                    alpha=0.6,
                    lw=0,
                    label="nearest-neighbour median (grid values)",
                )
                ax.scatter(
                    t + w + rng.normal(0, w / 2, len(t)),
                    [p["continuous"] for p in pts],
                    s=14,
                    color=C[0],
                    alpha=0.7,
                    lw=0,
                    label="continuous (interpolated feature)",
                )
                lo, hi = min(t.min(), neutral(kind)), t.max()
                lo, hi = (min(lo, *[p["snap"] for p in pts]), max(hi, *[p["snap"] for p in pts]))
                ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
            n_all = sum(1 for p in raw["offgrid"] if p["fault"] == kind)
            ax.set_title(f"{KIND_LABEL[kind]} ({len(pts)}/{n_all} runs)", fontsize=9)
            ax.set_xlabel(f"true ({UNITS[kind]})")
            if c == 0:
                ax.set_ylabel(f"{ROBOTS[name]}\nestimate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(
        "Magnitude estimate at magnitudes between the training grid values (held-out runs that were detected and "
        "given the right type and joint)",
        fontsize=10,
        color=INK,
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(OUT / "magnitude.png")
    plt.close(fig)


def false_alarms(summaries: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, len(summaries), figsize=(10, 3.4), sharey=True)
    for ax, (name, (s, _)) in zip(axes, summaries.items(), strict=True):
        sp = s["false_alarm_vs_threshold_set_size"]
        sizes = list(sp)
        for i, (rule, label) in enumerate(
            (("np_quantile", "interpolated 95% quantile"), ("conformal", "conformal rank"))
        ):
            x = np.arange(len(sizes)) + (i - 0.5) * 0.25
            mean = [sp[n][rule]["mean"] * 100 for n in sizes]
            lo = [sp[n][rule]["p05_p95"][0] * 100 for n in sizes]
            hi = [sp[n][rule]["p05_p95"][1] * 100 for n in sizes]
            ax.errorbar(
                x,
                mean,
                yerr=[np.subtract(mean, lo), np.subtract(hi, mean)],
                fmt="o",
                color=C[i],
                ms=7,
                capsize=4,
                lw=2,
                label=label,
            )
        ax.axhline(5, color=INK2, lw=1, ls="--")
        ax.text(-0.45, 5.15, "5% target", color=INK2, fontsize=8)
        ax.set_xticks(range(len(sizes)), [f"{n} runs" for n in sizes])
        ax.set_xlabel("healthy runs that set the threshold")
        ax.set_title(ROBOTS[name])
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("false alarms on 2000 held-out\nhealthy runs (%; mean, 5-95%)")
    fig.suptitle(
        "Realised false-alarm rate vs threshold-set size (2000 resamples of the threshold runs)", fontsize=10, color=INK
    )
    fig.tight_layout()
    fig.savefig(OUT / "false_alarms.png")
    plt.close(fig)


def multi(summaries: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> None:
    outcomes = [
        ("one_named_other_in_neighbours", "one fault named, the other among the neighbours"),
        ("one_named", "one fault named"),
        ("right_type_wrong_joint", "right type, wrong joint"),
        ("neither", "neither fault named"),
        ("missed", "not detected"),
    ]
    colours = [C[0], "#a9c8ef", C[3], C[1], "#b8b7b0"]
    rows = []
    for name, (s, _) in summaries.items():
        t = s["multi_fault"]["totals"]
        for stratum, label in (
            ("both_visible_alone", "both detectable alone"),
            ("one_or_both_weak_alone", "one or both weak alone"),
        ):
            if stratum in t:
                rows.append((f"{ROBOTS[name].split(' (')[0]}: {label} (n={t[stratum]['n']})", t[stratum]))
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.6))
    for i, (_, t) in enumerate(rows):
        left = 0.0
        for (key, _), col in zip(outcomes, colours, strict=True):
            v = 100 * t.get(key, 0) / t["n"]
            ax.barh(i, v, left=left, color=col, height=0.6, edgecolor="white", linewidth=2)
            if v >= 6:
                ax.text(
                    left + v / 2,
                    i,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if col in (C[0], C[1]) else INK,
                )
            left += v
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of runs with two simultaneous faults (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours],
        [o[1] for o in outcomes],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.28),
        fontsize=8,
    )
    ax.set_title("Two simultaneous faults: what the single-fault detector and classifier report")
    fig.savefig(OUT / "multi_fault.png")
    plt.close(fig)


def jitter(base: dict[str, Any], jit: dict[str, Any]) -> None:
    joints = base["joints"]
    mags = [1.25, 1.5, 2.0, 3.0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    w = 0.38
    for i, (s, label) in enumerate(((base, "fixed feedback rate"), (jit, "jittered feedback times (±50%)"))):
        std = [s["healthy_noise_floor_mean_std"][j]["fric"][1] for j in joints]
        ax.bar(np.arange(len(joints)) + (i - 0.5) * w, std, w * 0.95, color=C[i], label=label)
    ax.set_xticks(range(len(joints)), joints)
    ax.set_ylabel("healthy spread of the sweep-friction\nfeature (std over 200 runs, N·m)")
    ax.set_title("Healthy spread of sweep friction")
    ax.legend(fontsize=8)
    ax = axes[1]
    for i, (s, label) in enumerate(((base, "fixed"), (jit, "jittered"))):
        for k, j in enumerate(("base", "shoulder")):
            rate = [
                next(
                    c["detection_rate"]
                    for c in s["cells"]
                    if c["fault"] == "friction" and c["joint"] == j and c["magnitude"] == m
                )
                * 100
                for m in mags
            ]
            ax.plot(
                mags,
                rate,
                color=C[i],
                lw=2,
                ls="-" if k == 0 else ":",
                marker="o" if k == 0 else "s",
                ms=6,
                label=f"{j}, {label}",
            )
    ax.set_xlabel("friction multiplier (x nominal)")
    ax.set_ylabel("detection rate (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Friction detection, base and shoulder")
    ax.legend(fontsize=8)
    fig.suptitle("RoArm-M3: fixed vs jittered feedback sampling (simulation only)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "jitter.png")
    plt.close(fig)


def selftest_plot() -> None:
    r = R.load("roarm_m3")
    t = S.build(r, "v2")
    time = np.arange(1, len(t.waypoints) + 1) * t.period_s
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for s in t.segments:
        if s.kind == "dwell":
            ax.axvspan(s.start * t.period_s, s.end * t.period_s, color="#eef0f3", lw=0)
    for j, name in enumerate(r.joints):
        ax.plot(time, np.degrees(t.waypoints[:, j]), color=C[j], lw=1.6, ls=LS[j], label=name)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("commanded joint angle (deg)")
    ax.set_xlim(0, time[-1])
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    ax.set_title(f"RoArm-M3 self-test v2 ({t.duration_s:.1f} s): 8 dwell poses (shaded), then one slow sweep per joint")
    fig.savefig(OUT / "selftest_roarm_m3.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {n: load(n) for n in ROBOTS if (STUDY / n / "summary.json").exists()}
    roc(summaries)
    confusion(summaries)
    magnitude(summaries)
    false_alarms(summaries)
    multi(summaries)
    for n, (s, _) in summaries.items():
        detection(n, s)
    if (STUDY / "roarm_m3_jitter0.5" / "summary.json").exists():
        jitter(summaries["roarm_m3"][0], load("roarm_m3_jitter0.5")[0])
    selftest_plot()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
