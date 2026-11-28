"""Markdown tables from out/stage2/*/summary.json (written by run_stage2.py).

uv run python scripts/tables.py roarm_m3_v2 [feature_set]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

name = sys.argv[1]
fs = sys.argv[2] if len(sys.argv) > 2 else "all"
s = json.loads((Path("out/stage2") / name / "summary.json").read_text())
r = s["results"][fs]
print(f"### {name}, features: {fs}\n")
print(
    f"threshold max|z| {r['threshold_max_abs_z']}, false alarms on {r['false_alarm_test']['n']} held-out healthy "
    f"runs: {r['false_alarm_test']['rate']:.1%} (95% CI {r['false_alarm_test']['ci95'][0]:.1%}-"
    f"{r['false_alarm_test']['ci95'][1]:.1%})\n"
)
floor = r["healthy_noise_floor_mean_std"]
keys = list(dict.fromkeys(k for v in floor.values() for k in v))
units = {"pos_rms": "deg", "load_rms": "reading", "fric": "N*m", "zero": "deg"}
print("**healthy noise floor** (mean ± std over the 100 fit runs)\n")
print("| joint | " + " | ".join(f"{k} ({units[k]})" for k in keys) + " |")
print("|---" * (len(keys) + 1) + "|")
for j, v in floor.items():
    print(
        f"| {j} | "
        + " | ".join(
            ("unobservable" if v[k][1] == 0 else f"{v[k][0]:.3g} ± {v[k][1]:.2g}") if k in v else "n/a" for k in keys
        )
        + " |"
    )
print()
cells = r["cells"]
kinds = list(dict.fromkeys(c["fault"] for c in cells))
for kind in kinds:
    cs = [c for c in cells if c["fault"] == kind]
    mags = list(dict.fromkeys(c["magnitude"] for c in cs))
    joints = list(dict.fromkeys(c["joint"] for c in cs))
    unit = cs[0]["unit"]
    print(f"**{kind}** (detection rate, n = {cs[0]['n']} per cell)\n")
    print("| joint | " + " | ".join(f"{m:g} {unit}" for m in mags) + " |")
    print("|---" * (len(mags) + 1) + "|")
    for j in joints:
        row = {c["magnitude"]: c["detection_rate"] for c in cs if c["joint"] == j}
        print(f"| {j or 'tool point'} | " + " | ".join(f"{row[m]:.0%}" for m in mags) + " |")
    print()
conf = r["confusion"]
print("**fault-type confusion** (rows true, columns predicted; undetected = healthy; all test runs)\n")
print("| true \\ predicted | " + " | ".join(conf["cols_pred"]) + " |")
print("|---" * (len(conf["cols_pred"]) + 1) + "|")
for lab, row in zip(conf["rows_true"], conf["counts"], strict=True):
    print(f"| {lab} | " + " | ".join(str(v) for v in row) + " |")
print(
    f"\nType correct among detected faults: {r['type_accuracy_of_detected']:.1%}; joint correct when the type is "
    f"right: {r['joint_accuracy_when_type_right']:.1%}; classifier k = {r['classifier_k']} "
    "(2-fold CV on train seeds)."
)
