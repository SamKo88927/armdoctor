"""Side measurements quoted in docs/stage2_notes.md and TECH_REPORT.md, on the final code (simulation only).

    uv run python scripts/diagnostics.py            # ~2-3 min; needs out/stage2/roarm_m3_v2/features.json for (e)

(a) posterior std of the zero-offset estimates: self-test v1, v2 (8 poses), v2 with 16 poses
(b) sweep speed 20% vs 10% of the joint speed limit: healthy spread of the sweep friction feature
(c) aliasing: feedback rate fixed at 20.0 Hz (commensurate with 20 Hz commands) vs 17.3 Hz
(d) alarm threshold with and without trimming the last 0.2 s of each dwell / sweep leg
(e) from the stage-2 cache: sweep-friction medians, plain vs robust spread, robust z on the training seeds
(f) jittered feedback times (+-50%) at the commensurate 20.0 Hz and at 17.3 Hz: healthy spread of sweep friction
(g) gravity sag: settled error at the end of each dwell (deg, max over dwells), twin and healthy plant model,
    RoArm-M3 and UR5e (no sensor noise)
Healthy seeds 0..N fit; other healthy seeds 10000.. set thresholds. Fault test seeds are never used here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from armdoctor import features as F
from armdoctor import robot as R
from armdoctor import selftest as S
from armdoctor import synthetic
from armdoctor.diagnose import Baseline
from armdoctor.episode import Episode
from armdoctor.plant import Plant, SensorSpec

N = 40


def healthy(robot: R.Robot, test: S.SelfTest, seeds: range) -> list[Episode]:
    eps = synthetic.episodes(robot.name, test, [(s, "healthy", -1, 0.0) for s in seeds])
    return [Episode.from_dict(e, robot.n) for e in eps]


def fit(robot: R.Robot, test: S.SelfTest, eps: list[Episode]) -> tuple[F.Extractor, Baseline]:
    ex = F.Extractor(robot, test)
    return ex, Baseline.fit(ex, eps)


def fric_std(base: Baseline, robot: R.Robot) -> list[float]:
    return [round(float(base.std[base.names.index(f"{j}.fric")]), 4) for j in robot.joints]


def settled_error(robot: R.Robot, test: S.SelfTest, m: object) -> np.ndarray:
    """Max over dwell segments of |joint angle - command| at the end of the dwell, per joint (deg)."""
    import mujoco

    from armdoctor.sim import initial_state, no_contacts, stream

    no_contacts(m)
    d = mujoco.MjData(m)
    initial_state(robot, m, d, test.start)
    ids, qadr = robot.arm.actuator_ids, robot.arm.qadr
    qs: list[np.ndarray] = []

    def set_ctrl(wp: np.ndarray) -> None:
        d.ctrl[ids] = wp

    def log() -> None:
        qs.append(d.qpos[qadr].copy())

    steps = max(1, round(test.period_s / m.opt.timestep))  # type: ignore[attr-defined]
    stream(m, d, test.waypoints, test.period_s, set_ctrl, log, log_every=steps)
    q = np.asarray(qs)  # q[i] = state after waypoint i-1 was held for one period
    errs = [np.abs(q[s.end] - test.waypoints[s.end - 1]) for s in test.segments if s.kind == "dwell"]
    return np.degrees(np.max(errs, axis=0))


def main() -> None:
    r = R.load("roarm_m3")
    out: dict[str, object] = {}

    # (a)
    post = {}
    for label, test in (("v1", S.build(r, "v1")), ("v2", S.build(r, "v2")), ("v2_16poses", S.build_v2(r, n_poses=16))):
        ex, base = fit(r, test, healthy(r, test, range(N)))
        assert base.calib is not None
        stds = np.array([ex.zero_posterior_std(ex.align(e), base.calib) for e in healthy(r, test, range(N, N + 10))])
        post[label] = dict(zip(r.joints, np.degrees(np.median(stds, axis=0)).round(2).tolist(), strict=True))
    out["a_zero_posterior_std_deg"] = post

    # (b)
    speed = {}
    for frac in (0.2, 0.1):
        test = S.build_v2(r, sweep_speed=frac)
        _, base = fit(r, test, healthy(r, test, range(N)))
        speed[f"sweep_{frac:g}"] = dict(zip(r.joints, fric_std(base, r), strict=True))
    out["b_fric_std_nm_by_sweep_speed"] = speed

    # (c)
    test = S.build(r, "v2")
    alias = {}
    for hz in (20.0, 17.3):
        eps = [Episode.from_dict(Plant(r, s, sensor=SensorSpec(rate_hz=(hz, hz))).run(test), r.n) for s in range(N)]
        _, base = fit(r, test, eps)
        alias[f"{hz:g}Hz"] = dict(zip(r.joints, fric_std(base, r), strict=True))
    out["c_fric_std_nm_by_feedback_rate"] = alias

    # (d)
    fit_eps, thr_eps = healthy(r, test, range(N)), healthy(r, test, range(10_000, 10_000 + N))
    trim = {}
    for tail in (0.0, F.TAIL_S):
        saved, F.TAIL_S = F.TAIL_S, tail
        ex, base = fit(r, test, fit_eps)
        scores = [Baseline.score(base.z(base.features(ex, e))) for e in thr_eps]
        trim[f"tail_{tail:g}s"] = round(float(np.quantile(scores, 0.95)), 2)
        F.TAIL_S = saved
    out["d_threshold_max_abs_z_by_tail_trim"] = trim

    # (e)
    cache = Path("out/stage2/roarm_m3_v2/features.json")
    if cache.exists():
        rows = json.loads(cache.read_text())["rows"]
        fitr = [x for x in rows if x["seed"] < 10_000]
        thr = [x for x in rows if 10_000 <= x["seed"] < 20_000]
        dev = [x for x in rows if 100_000 <= x["seed"] < 200_000]
        joints = list(r.joints)
        e: dict[str, object] = {}
        for j in joints:
            k = f"{j}.fric"
            h = np.array([x["f"][k] for x in fitr])
            med = {"healthy_median": round(float(np.median(h)), 4)}
            for mag in (1.5, 2.0, 3.0):
                v = [
                    x["f"][k]
                    for x in dev
                    if x["kind"] == "friction" and joints[x["joint"]] == j and x["magnitude"] == mag
                ]
                med[f"x{mag:g}_median"] = round(float(np.median(v)), 4)
            iqr = float(np.percentile(h, 75) - np.percentile(h, 25)) / 1.349
            med["plain_std"], med["robust_std"] = round(float(h.std()), 4), round(iqr, 4)
            e[j] = med
        names = list(fitr[0]["f"])

        def mat(rr: list[dict[str, object]]) -> np.ndarray:
            return np.array([[x["f"][n] for n in names] for x in rr])  # type: ignore[index]

        xf = mat(fitr)
        robust = {}
        for mode in ("plain", "robust"):
            if mode == "plain":
                m, s = xf.mean(0), xf.std(0)
            else:
                m, s = np.median(xf, 0), (np.percentile(xf, 75, 0) - np.percentile(xf, 25, 0)) / 1.349
            keep = s > 1e-9

            def score(
                rr: list[dict[str, object]], m: np.ndarray = m, s: np.ndarray = s, keep: np.ndarray = keep
            ) -> np.ndarray:
                return np.max(np.abs((mat(rr)[:, keep] - m[keep]) / s[keep]), axis=1)

            t = float(np.quantile(score(thr), 0.95))
            det = score(dev) > t
            kinds = sorted({str(x["kind"]) for x in dev})
            robust[mode] = {"threshold": round(t, 2)} | {
                kd: round(float(np.mean([d for d, x in zip(det, dev, strict=True) if x["kind"] == kd])), 3)
                for kd in kinds
            }
        out["e_fric_from_cache_train_seeds"] = e
        out["e_detection_on_train_seeds_plain_vs_robust_z"] = robust
    # (f)
    jit = {}
    for hz in (20.0, 17.3):
        sensor = SensorSpec(rate_hz=(hz, hz), jitter=0.5)
        eps = [Episode.from_dict(Plant(r, s, sensor=sensor).run(test), r.n) for s in range(N)]
        _, base = fit(r, test, eps)
        jit[f"{hz:g}Hz_jitter0.5"] = dict(zip(r.joints, fric_std(base, r), strict=True))
    out["f_fric_std_nm_jittered_feedback"] = jit

    # (g)
    sag: dict[str, object] = {}
    for name in ("roarm_m3", "ur5e"):
        rr = R.load(name)
        tt = S.build(rr, "v2")
        res = {}
        for label, model in (("twin", rr.load_model()), ("plant_seed0", Plant(rr, 0).model)):
            res[label] = dict(zip(rr.joints, settled_error(rr, tt, model).round(3).tolist(), strict=True))
        sag[name] = res
    out["g_settled_dwell_error_deg"] = sag
    print(json.dumps(out, indent=1))
    Path("out/stage2/diagnostics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
