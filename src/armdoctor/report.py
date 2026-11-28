"""Health report: a JSON document and a static, self-contained HTML page."""

from __future__ import annotations

import html
import math
from typing import Any

from .diagnose import Baseline, Diagnosis
from .plant import UNITS

DISCLAIMER = (
    "armdoctor compares a recorded self-test with a nominal MuJoCo model. Its detector and classifier have been "
    "evaluated in simulation only, against a synthetic plant; they are not validated on hardware."
)
PER_JOINT_ESTIMATES = {"zero": ("zero offset estimate", "deg"), "fric": ("sweep friction", "N*m")}


def _magnitude_method(baseline: Baseline, key: tuple[str, int]) -> str:
    clf = baseline.classifier
    mm = clf.magnitude_maps.get(key) if clf else None
    if mm is None:
        return "median magnitude of the agreeing neighbours (training values only)"
    lo, hi = min(mm.y), max(mm.y)
    return f"interpolated on feature {baseline.names[mm.feature]} (training range {lo:g} to {hi:g}, clamped)"


def build(baseline: Baseline, diag: Diagnosis, episode_name: str) -> dict[str, Any]:
    thr = diag.threshold
    joints = []
    for name in baseline.joints:
        zs = {k.split(".", 1)[1]: v for k, v in diag.z.items() if k.startswith(name + ".")}
        top = sorted(zs.items(), key=lambda kv: -abs(kv[1]))[:3]
        est: dict[str, Any] = {}
        for key, (label, unit) in PER_JOINT_ESTIMATES.items():
            full = f"{name}.{key}"
            if full in diag.features and full in baseline.names:
                i = baseline.names.index(full)
                est[key] = {
                    "label": label,
                    "unit": unit,
                    "value": round(diag.features[full], 4),
                    "healthy_mean": round(float(baseline.mean[i]), 4),
                    "healthy_std": round(float(baseline.std[i]), 4),
                }
        joints.append(
            {
                "joint": name,
                "status": "attention" if any(abs(v) > thr for v in zs.values()) else "ok",
                "max_abs_z": round(max((abs(v) for v in zs.values()), default=0.0), 2),
                "top_features": [{"feature": k, "z": round(v, 2)} for k, v in top],
                "estimates": est,
            }
        )
    diagnosis = None
    if diag.label is not None:
        lab = diag.label
        diagnosis = {
            "fault": lab.kind,
            "joint": baseline.joints[lab.joint] if lab.joint >= 0 else "tool point",
            "magnitude": round(lab.magnitude, 4),
            "unit": UNITS.get(lab.kind, ""),
            "magnitude_method": _magnitude_method(baseline, lab.key()),
            "nearest_examples": [
                {
                    "fault": n.kind,
                    "joint": baseline.joints[n.joint] if n.joint >= 0 else "tool point",
                    "magnitude": n.magnitude,
                    "distance": round(d, 2),
                }
                for n, d in diag.neighbours
            ],
            "note": "nearest labelled examples in z-space; the examples come from "
            + str(baseline.provenance.get("classifier_source", "the baseline's training set")),
        }
    payload = None
    if "payload" in diag.features and "payload" in baseline.names:
        i = baseline.names.index("payload")
        payload = {
            "value_kg": round(diag.features["payload"], 4),
            "healthy_mean": round(float(baseline.mean[i]), 4),
            "healthy_std": round(float(baseline.std[i]), 4),
            "z": round(diag.z.get("payload", math.nan), 2),
        }
    return {
        "format": "armdoctor-report/1",
        "robot": baseline.robot,
        "episode": episode_name,
        "status": "attention" if diag.alarm else "ok",
        "score_max_abs_z": round(diag.score, 2),
        "threshold": round(thr, 2),
        "false_alarm_target": baseline.false_alarm,
        "feedback_lag_s": round(diag.lag_s, 3),
        "joints": joints,
        "payload_estimate": payload,
        "diagnosis": diagnosis,
        "warnings": diag.warnings,
        "baseline": baseline.provenance,
        "selftest": {"design": baseline.selftest.design, "fingerprint": baseline.selftest.fingerprint()},
        "disclaimer": DISCLAIMER,
    }


def _bar(z: float, thr: float) -> str:
    width = min(100.0, abs(z) / (2 * thr) * 100) if thr > 0 else 0.0
    colour = "#b3261e" if abs(z) > thr else "#5f6368"
    return (
        f'<div class="bar"><div style="width:{width:.0f}%;background:{colour}"></div>'
        f'<div class="tick" style="left:50%"></div></div>'
    )


def to_html(rep: dict[str, Any]) -> str:
    e = html.escape
    thr = float(rep["threshold"])
    rows = []
    for j in rep["joints"]:
        feats = ", ".join(f"{e(f['feature'])} z={f['z']:+.1f}" for f in j["top_features"])
        ests = "<br>".join(
            f"{e(v['label'])}: {v['value']:+.3g} {e(v['unit'])} "
            f"(healthy {v['healthy_mean']:+.3g} ± {v['healthy_std']:.2g})"
            for v in j["estimates"].values()
        )
        rows.append(
            f"<tr class='{e(j['status'])}'><td>{e(j['joint'])}</td><td>{e(j['status'])}</td>"
            f"<td>{j['max_abs_z']:.1f}{_bar(j['max_abs_z'], thr)}</td><td>{feats}</td><td>{ests}</td></tr>"
        )
    diag = rep["diagnosis"]
    if diag:
        neigh = "".join(
            f"<li>{e(n['fault'])} @ {e(n['joint'])}, {n['magnitude']:g} (distance {n['distance']:.1f})</li>"
            for n in diag["nearest_examples"]
        )
        diag_html = (
            f"<p class='diag'>Most similar fault: <b>{e(diag['fault'])}</b> on <b>{e(diag['joint'])}</b>, "
            f"about {diag['magnitude']:.3g} {e(diag['unit'])}.</p>"
            f"<p class='small'>Magnitude: {e(diag['magnitude_method'])}.</p><p>Nearest examples:</p><ul>{neigh}</ul>"
            f"<p class='small'>{e(diag['note'])}</p>"
        )
    elif rep["status"] == "attention":
        diag_html = "<p>No classifier in this baseline: detection only.</p>"
    else:
        diag_html = "<p>No fault indicated.</p>"
    pay = rep["payload_estimate"]
    pay_html = (
        (
            f"<p>Payload estimate at the tool point: {pay['value_kg']:+.3f} kg "
            f"(healthy {pay['healthy_mean']:+.3f} ± {pay['healthy_std']:.3f}).</p>"
        )
        if pay
        else ""
    )
    warn = "".join(f"<li>{e(w)}</li>" for w in rep["warnings"])
    status_class = "attention" if rep["status"] == "attention" else "ok"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>armdoctor report: {e(rep["robot"])}</title>
<style>
body{{font:14px/1.45 system-ui,-apple-system,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#202124}}
h1{{font-size:20px;margin:0 0 4px}} .small{{color:#5f6368;font-size:12px}}
.status{{display:inline-block;padding:2px 10px;border-radius:10px;font-weight:600}}
.status.ok{{background:#e6f4ea;color:#137333}} .status.attention{{background:#fce8e6;color:#b3261e}}
table{{border-collapse:collapse;width:100%;margin:12px 0}} td,th{{border-bottom:1px solid #e0e0e0;padding:6px 8px;
text-align:left;vertical-align:top}} tr.attention td:first-child{{color:#b3261e;font-weight:600}}
.bar{{position:relative;height:6px;background:#f1f3f4;margin-top:3px;width:120px}}
.bar div{{height:6px}} .bar .tick{{position:absolute;top:-2px;width:1px;height:10px;background:#202124}}
.diag{{font-size:15px}} .disclaimer{{border-left:3px solid #f9ab00;padding:6px 10px;background:#fef7e0}}
</style></head><body>
<h1>armdoctor health report</h1>
<p class="small">robot {e(rep["robot"])} · episode {e(rep["episode"])} · self-test {e(rep["selftest"]["design"])}
({e(rep["selftest"]["fingerprint"])}) · feedback lag {rep["feedback_lag_s"] * 1000:.0f} ms</p>
<p><span class="status {status_class}">{e(rep["status"])}</span>
anomaly score {rep["score_max_abs_z"]:.1f} (largest |z|), threshold {thr:.1f}
(set for {rep["false_alarm_target"]:.0%} false alarms on healthy runs)</p>
{diag_html}{pay_html}
<table><tr><th>joint</th><th>status</th><th>max |z| (tick = threshold)</th><th>top features</th>
<th>estimates</th></tr>{"".join(rows)}</table>
{f"<ul>{warn}</ul>" if warn else ""}
<p class="small">Baseline: {e(", ".join(f"{k}: {v}" for k, v in rep["baseline"].items()))}</p>
<p class="disclaimer">{e(rep["disclaimer"])}</p>
</body></html>
"""
