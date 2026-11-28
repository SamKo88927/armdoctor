"""Markdown tables for TECH_REPORT.md, from out/study/*/summary.json (written by run_study.py).

uv run python scripts/report_tables.py > out/study/tables.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STUDY = Path("out/study")
ROBOTS = {"roarm_m3": "RoArm-M3", "ur5e": "UR5e"}
KINDS = ("payload", "zero_offset", "friction", "gain", "backlash")


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def ci(c: list[float]) -> str:
    return f"{100 * c[0]:.1f}–{100 * c[1]:.1f}%"


def load(name: str) -> dict[str, Any]:
    return json.loads((STUDY / name / "summary.json").read_text())


def headline(ss: dict[str, dict[str, Any]]) -> None:
    print("### Headline\n")
    print("| | " + " | ".join(ROBOTS[n] for n in ss) + " |")
    print("|---" * (len(ss) + 1) + "|")
    rows = [
        ("self-test duration", lambda s: f"{s['selftest_s']} s"),
        ("features", lambda s: str(s["n_features"])),
        ("threshold (max abs z), from 1000 healthy runs", lambda s: f"{s['threshold']['value']:.2f}"),
        (
            "false alarms, 2000 held-out healthy runs",
            lambda s: f"{pct(s['false_alarm_test']['rate'])} (95% CI {ci(s['false_alarm_test']['ci95'])})",
        ),
        (
            "detected, all single-fault test runs",
            lambda s: f"{s['detected_test_runs']}/{s['test_runs']} ({pct(s['detected_test_runs'] / s['test_runs'])})",
        ),
        ("fault type right, among detected", lambda s: pct(s["type_accuracy_of_detected"])),
        ("joint right, when the type is right", lambda s: pct(s["joint_accuracy_when_type_right"])),
        ("classifier k (2-fold CV on training seeds)", lambda s: str(s["classifier_k"])),
        ("simulation wall time", lambda s: f"{s['wall_s'] / 60:.1f} min on {s['workers']} workers"),
    ]
    for label, f in rows:
        print(f"| {label} | " + " | ".join(f(s) for s in ss.values()) + " |")
    print()


def false_alarm(ss: dict[str, dict[str, Any]]) -> None:
    print("### False alarms vs threshold rule and threshold-set size\n")
    print("Mean realised rate on the 2000 held-out healthy runs, and the share of threshold sets giving ≥ 6%, over")
    print("2000 resamples of the 1000 threshold runs (with replacement for n = 1000).\n")
    print("| robot | threshold runs | interpolated quantile: mean (5–95%) | ≥ 6% | conformal: mean (5–95%) | ≥ 6% |")
    print("|---|---|---|---|---|---|")
    for n, s in ss.items():
        for size, v in s["false_alarm_vs_threshold_set_size"].items():
            q, c = v["np_quantile"], v["conformal"]
            print(
                f"| {ROBOTS[n]} | {size} | {pct(q['mean'])} ({pct(q['p05_p95'][0])}–{pct(q['p05_p95'][1])}) | "
                f"{pct(q['share_above_6pct'])} | {pct(c['mean'])} ({pct(c['p05_p95'][0])}–{pct(c['p05_p95'][1])}) | "
                f"{pct(c['share_above_6pct'])} |"
            )
    print()


def min_detectable(ss: dict[str, dict[str, Any]]) -> None:
    print("### Minimum detectable magnitude\n")
    print("Smallest grid value from which ≥ 90% of 12 held-out runs are detected at every larger grid value.")
    print("'≤' = the smallest value tested; '—' = not reached within the grid.\n")
    for n, s in ss.items():
        joints = s["joints"]
        print(f"**{ROBOTS[n]}**\n")
        print("| fault | " + " | ".join(joints) + " |")
        print("|---" * (len(joints) + 1) + "|")
        for kind in KINDS:
            if kind == "payload":
                v = s["min_detectable"]["payload@tcp"]
                cell = "—" if v["value"] is None else f"{'≤ ' if v['smallest_tested'] else ''}{v['value']:g} kg"
                print(f"| payload (tool point) | {cell} |" + " |" * (len(joints) - 1))
                continue
            cells = []
            for j in joints:
                v = s["min_detectable"][f"{kind}@{j}"]
                u = "°" if v["unit"] == "deg" else ("×" if v["unit"] == "x" else v["unit"])
                cells.append("—" if v["value"] is None else f"{'≤ ' if v['smallest_tested'] else ''}{v['value']:g}{u}")
            print(f"| {kind.replace('_', ' ')} | " + " | ".join(cells) + " |")
        print()


def magnitude(ss: dict[str, dict[str, Any]]) -> None:
    print("### Magnitude error at magnitudes between the grid values\n")
    print("Held-out off-grid runs. 'labelled right' = detected and given the right type and joint; the errors are")
    print("medians over those runs. 'oracle' = the continuous map of the true (type, joint), every run.\n")
    print("| robot | fault | runs | labelled right | grid snap | continuous | continuous, rel. | oracle |")
    print("|---|---|---|---|---|---|---|---|")
    for n, s in ss.items():
        for kind, v in s["magnitude"]["off_grid_test"].items():
            u = {"deg": "°", "x": "×", "kg": " kg"}[v["unit"]]

            def f(x: float | None, u: str = u) -> str:
                return "—" if x is None else f"{x:.3g}{u}"

            print(
                f"| {ROBOTS[n]} | {kind.replace('_', ' ')} | {v['runs']} | {pct(v['share_labelled_right'])} | "
                f"{f(v['median_abs_error_grid_snap'])} | {f(v['median_abs_error_continuous'])} | "
                f"{pct(v['median_rel_error_continuous'])} | {f(v['oracle_label_median_abs_error'])} |"
            )
    print()
    print("On the training grid itself (single-fault test runs), median errors grid snap / continuous:\n")
    print("| robot | " + " | ".join(k.replace("_", " ") for k in KINDS) + " |")
    print("|---" * (len(KINDS) + 1) + "|")
    for n, s in ss.items():
        g = s["magnitude"]["on_grid_test"]
        print(
            f"| {ROBOTS[n]} | "
            + " | ".join(
                f"{g[k]['median_abs_error_grid_snap']:.3g} / {g[k]['median_abs_error_continuous']:.3g}" for k in KINDS
            )
            + " |"
        )
    print()


def multi(ss: dict[str, dict[str, Any]]) -> None:
    print("### Two simultaneous faults\n")
    keys = ["missed", "one_named_other_in_neighbours", "one_named", "right_type_wrong_joint", "neither"]
    names = ["not detected", "one named + other in neighbours", "one named only", "right type, wrong joint", "neither"]
    print("| robot | runs | " + " | ".join(names) + " |")
    print("|---" * (len(keys) + 2) + "|")
    for n, s in ss.items():
        for stratum, lab in (
            ("all", "all"),
            ("both_visible_alone", "both detectable alone"),
            ("one_or_both_weak_alone", "one or both weak alone"),
        ):
            t = s["multi_fault"]["totals"].get(stratum)
            if not t:
                continue
            print(f"| {ROBOTS[n]}, {lab} | {t['n']} | " + " | ".join(pct(t.get(k, 0) / t["n"]) for k in keys) + " |")
    print()
    print("Per pair: which fault the classifier named (counts of 24 runs), and in how many runs the other fault")
    print("appeared among the k nearest neighbours.\n")
    print("| pair | " + " | ".join(f"{ROBOTS[n]}: named | other in neighbours" for n in ss) + " |")
    print("|---" * (2 * len(ss) + 1) + "|")
    pairs = list(next(iter(ss.values()))["multi_fault"]["by_pair"])
    for p in pairs:
        cells = []
        for s in ss.values():
            t = s["multi_fault"]["by_pair"][p]
            named = ", ".join(
                f"{k.split(':')[1].replace('_', ' ')} {v}" for k, v in t.items() if k.startswith("named:")
            )
            cells.append(f"{named or '-'} | {t.get('one_named_other_in_neighbours', 0)}")
        print(f"| {p.replace('_', ' ').replace('+', ' + ')} | " + " | ".join(cells) + " |")
    print()


def jitter() -> None:
    if not (STUDY / "roarm_m3_jitter0.5" / "summary.json").exists():
        return
    a, b = load("roarm_m3"), load("roarm_m3_jitter0.5")
    print("### Jittered feedback times (RoArm-M3)\n")
    print("| | fixed rate | jittered (±50%) |")
    print("|---|---|---|")
    for s_lab, f in (
        (
            "false alarms (2000 held-out)",
            lambda s: f"{pct(s['false_alarm_test']['rate'])} ({ci(s['false_alarm_test']['ci95'])})",
        ),
        ("detected, all single-fault test runs", lambda s: f"{s['detected_test_runs']}/{s['test_runs']}"),
    ):
        print(f"| {s_lab} | {f(a)} | {f(b)} |")
    for j in a["joints"]:
        fa, fb = a["healthy_noise_floor_mean_std"][j]["fric"], b["healthy_noise_floor_mean_std"][j]["fric"]
        print(f"| {j}: healthy fric std (N·m) | {fa[1]:.4f} | {fb[1]:.4f} |")
    for j in a["joints"]:
        for m in (2.0, 3.0):
            ra = next(c for c in a["cells"] if c["fault"] == "friction" and c["joint"] == j and c["magnitude"] == m)
            rb = next(c for c in b["cells"] if c["fault"] == "friction" and c["joint"] == j and c["magnitude"] == m)
            print(f"| friction ×{m:g} on {j}: detected | {pct(ra['detection_rate'])} | {pct(rb['detection_rate'])} |")
    for kind in KINDS:
        ka = sum(c["detected"] for c in a["cells"] if c["fault"] == kind)
        kb = sum(c["detected"] for c in b["cells"] if c["fault"] == kind)
        n = sum(c["n"] for c in a["cells"] if c["fault"] == kind)
        print(f"| {kind.replace('_', ' ')}: detected, all cells | {ka}/{n} | {kb}/{n} |")
    print()


def main() -> None:
    ss = {n: load(n) for n in ROBOTS if (STUDY / n / "summary.json").exists()}
    headline(ss)
    false_alarm(ss)
    min_detectable(ss)
    magnitude(ss)
    multi(ss)
    jitter()


if __name__ == "__main__":
    main()
