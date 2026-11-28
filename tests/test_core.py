import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from armdoctor import cli
from armdoctor import robot as R
from armdoctor import selftest as S
from armdoctor.diagnose import Baseline, Classifier, Label, MagnitudeMap, conformal_threshold, diagnose
from armdoctor.episode import Episode
from armdoctor.features import Extractor
from armdoctor.physics import GravityModel
from armdoctor.plant import Faults, Plant, SensorSpec
from armdoctor.report import build, to_html

MENAGERIE = Path.home() / ".cache" / "robot_descriptions" / "mujoco_menagerie" / "universal_robots_ur5e"
needs_ur5e = pytest.mark.skipif(not MENAGERIE.exists(), reason="MuJoCo Menagerie UR5e not cached")


@pytest.fixture(scope="module")
def roarm():
    return R.load("roarm_m3")


@pytest.fixture(scope="module")
def test_v2(roarm):
    return S.build(roarm, "v2")


@pytest.fixture(scope="module")
def baseline(roarm, test_v2):
    ex = Extractor(roarm, test_v2)
    fit = [Episode.from_dict(Plant(roarm, s).run(test_v2), roarm.n) for s in range(15)]
    thr = [Episode.from_dict(Plant(roarm, 10_000 + s).run(test_v2), roarm.n) for s in range(15)]
    base = Baseline.fit(ex, fit)
    base.set_threshold(np.array([Baseline.score(base.z(base.features(ex, e))) for e in thr]))
    return base, ex


def test_gravity_regressors_add_up(roarm):
    g = GravityModel(roarm)
    q = roarm.home() + 0.3
    dg, per_body, payload = g.regressors(q)
    np.testing.assert_allclose(per_body @ g.body_mass, g.torque(q)[0], atol=1e-9)
    # dG/dq against a plain finite difference
    e = np.zeros(roarm.n)
    e[1] = 1e-3
    np.testing.assert_allclose((g.torque(q + e)[0] - g.torque(q - e)[0]) / 2e-3, dg[:, 1], atol=1e-4)
    assert payload[0] == pytest.approx(0.0, abs=1e-12)  # vertical base axis carries no gravity


@pytest.mark.parametrize("design", ["v1", "v2"])
def test_selftest_passes_mjguard(roarm, design):
    t = S.build(roarm, design)
    assert S.verify(t, roarm) == []
    assert t.duration_s < 90


def test_selftest_v2_passes_roarm_mcp_governor(roarm, test_v2):
    safety = pytest.importorskip("roarm_mcp.safety")
    gov = safety.Governor()
    for i, wp in enumerate(test_v2.waypoints):
        bad, _ = gov.check_configuration(np.r_[wp, 1.2])
        assert bad is None, f"waypoint {i}: {bad}"


def test_verify_catches_unsafe_selftests(roarm, test_v2):
    t = S.SelfTest.from_dict(test_v2.to_dict())
    t.waypoints = t.waypoints.copy()
    t.waypoints[10, 2] = 3.1  # elbow beyond its range
    assert any("JOINT_LIMIT" in p for p in S.verify(t, roarm))
    t = S.SelfTest.from_dict(test_v2.to_dict())
    t.period_s /= 10  # same steps, ten times faster
    assert any("speed" in p for p in S.verify(t, roarm))


def test_selftest_roundtrip(tmp_path, test_v2):
    p = tmp_path / "t.json"
    test_v2.save(p)
    back = S.SelfTest.load(p)
    assert back.fingerprint() == test_v2.fingerprint()
    assert [s.kind for s in back.segments].count("sweep") == 15  # 5 joints x (up, down, back)


def test_selftest_dwell_poses_do_not_strain_servos(roarm, test_v2):
    g = GravityModel(roarm)
    limit = np.abs(roarm.arm.m.actuator_forcerange[roarm.arm.actuator_ids, 1]) * roarm.plant.force_scale
    dwell = np.array([test_v2.waypoints[s.start] for s in test_v2.segments if s.kind == "dwell"])
    assert np.all(np.abs(g.torque(dwell)) <= S.MAX_HOLD_FRAC * limit + 1e-9)


def test_plant_episode_format_and_determinism(roarm, test_v2):
    a, b, c = (Plant(roarm, s).run(test_v2) for s in (5, 5, 6))
    assert a == b and a["measured"] != c["measured"]
    assert a["format"] == "armdoctor-episode/1" and a["selftest"] == test_v2.fingerprint()
    assert len(a["loads"]) == len(a["measured"]) and len(a["measured"][0]) == roarm.n + 1
    assert a["truth"]["healthy"]


@pytest.mark.parametrize(
    ("kind", "mag", "joint", "field"),
    [
        ("payload", 0.2, -1, "loads"),
        ("zero_offset", 3.0, 1, "loads"),
        ("friction", 4.0, 3, "loads"),
        ("gain", 0.5, 2, "measured"),
        ("backlash", 2.0, 2, "measured"),
    ],
)
def test_fault_changes_plant_behaviour(roarm, test_v2, kind, mag, joint, field):
    healthy = np.asarray(Plant(roarm, 7).run(test_v2)[field])[:, 1:]
    faulty = np.asarray(Plant(roarm, 7, Faults.single(roarm.n, kind, mag, max(joint, 0))).run(test_v2)[field])[:, 1:]
    assert np.max(np.abs(healthy - faulty)) > (2.0 if field == "loads" else math.radians(0.3))


def test_twin_matches_healthy_plant_within_noise(roarm, test_v2):
    ex = Extractor(roarm, test_v2)
    a = ex.align(Episode.from_dict(Plant(roarm, 11).run(test_v2), roarm.n))
    assert 0.0 < a.lag_s < 0.2
    f = ex.position_features(a)
    for j in ("base", "wrist_roll"):
        assert 0.2 < f[f"{j}.pos_rms"] < 0.45  # the 0.3 deg sensor noise
    for j in ("shoulder", "elbow", "wrist_pitch"):
        assert f[f"{j}.pos_rms"] < 2.0  # plus gravity sag the gravcomp twin does not have


def test_roarm_mcp_episode_is_accepted(roarm, test_v2):
    ep = Plant(roarm, 3).run(test_v2)
    legacy = {
        "version": 1,
        "start_joints": [*ep["start"], 1.2],
        "planned": [[*w, 1.2] for w in ep["planned"]],
        "period_s": ep["period_s"],
        "measured": [[*row, 1.2] for row in ep["measured"]],
    }
    e = Episode.from_dict(legacy, roarm.n)
    assert e.q.shape[1] == roarm.n and e.loads is None


def test_baseline_detects_and_reports(roarm, test_v2, baseline):
    base, ex = baseline
    assert math.isfinite(base.threshold)
    healthy = Episode.from_dict(Plant(roarm, 30_000).run(test_v2), roarm.n)
    faulty = Episode.from_dict(Plant(roarm, 30_001, Faults.single(roarm.n, "payload", 0.2)).run(test_v2), roarm.n)
    d_h, d_f = diagnose(base, roarm, healthy, ex), diagnose(base, roarm, faulty, ex)
    assert d_f.alarm and d_f.score > d_h.score
    assert 0.1 < d_f.features["payload"] < 0.3  # the regression's payload estimate, kg
    rep = build(base, d_f, "faulty.json")
    assert rep["status"] == "attention"
    page = to_html(rep)
    assert "not validated on hardware" in page and "<script" not in page
    back = Baseline.from_dict(json.loads(json.dumps(base.to_dict())))
    assert back.threshold == base.threshold and back.names == base.names


def test_position_only_episode(roarm, test_v2, baseline):
    base, ex = baseline
    ep = Plant(roarm, 30_002, Faults.single(roarm.n, "backlash", 1.0, 2)).run(test_v2)
    ep.pop("loads")
    d = diagnose(base, roarm, Episode.from_dict(ep, roarm.n), ex)
    assert d.warnings and "no loads" in d.warnings[0]
    assert d.alarm  # 1 deg elbow play shows in positions alone


def test_selftest_mismatch_is_refused(roarm, test_v2, baseline):
    base, ex = baseline
    ep = Plant(roarm, 1).run(S.build(roarm, "v1"))
    with pytest.raises(ValueError, match="different self-test"):
        diagnose(base, roarm, Episode.from_dict(ep, roarm.n), ex)


def test_bare_mjcf_robot(tmp_path):
    xml = (R.BUNDLED / "roarm_m3.xml").read_text()
    p = tmp_path / "arm.xml"
    p.write_text(xml)
    r = R.load(p)
    assert r.joints == ("base", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper")
    m = mujoco.MjModel.from_xml_path(str(p))
    assert r.arm.m.nq == m.nq


def test_cli_end_to_end(tmp_path, capsys):
    st, ep, base, out = (str(tmp_path / n) for n in ("st.json", "ep.json", "base.json", "report"))
    cli.main(["selftest", "--robot", "roarm_m3", "-o", st])
    cli.main(["verify", st, "--robot", "roarm_m3"])
    cli.main(["baseline", "--robot", "roarm_m3", "--selftest", st, "--simulate", "8", "--workers", "1", "-o", base])
    cli.main(
        ["simulate", "--robot", "roarm_m3", "--selftest", st, "--seed", "99", "--fault", "gain:elbow:0.4", "-o", ep]
    )
    cli.main(["check", ep, "--robot", "roarm_m3", "--baseline", base, "-o", out])
    rep = json.loads(Path(out + ".json").read_text())
    assert rep["status"] == "attention"
    assert Path(out + ".html").exists()
    assert "ATTENTION" in capsys.readouterr().out


@needs_ur5e
def test_ur5e_selftest_and_detection():
    ur = R.load("ur5e")
    t = S.build(ur, "v2")
    assert S.verify(t, ur) == []
    ex = Extractor(ur, t)
    fit = [Episode.from_dict(Plant(ur, s).run(t), ur.n) for s in range(10)]
    thr = [Episode.from_dict(Plant(ur, 10_000 + s).run(t), ur.n) for s in range(10)]
    base = Baseline.fit(ex, fit)
    base.set_threshold(np.array([Baseline.score(base.z(base.features(ex, e))) for e in thr]))
    bad = Episode.from_dict(Plant(ur, 50, Faults.single(ur.n, "gain", 0.4, 1)).run(t), ur.n)
    assert diagnose(base, ur, bad, ex).alarm


@pytest.mark.slow
def test_v2_detects_one_degree_shoulder_offset():
    """Mini version of the stage-2 sweep: 40 + 40 healthy runs, 8 faulty runs, all disjoint seeds."""
    roarm = R.load("roarm_m3")
    t = S.build(roarm, "v2")
    ex = Extractor(roarm, t)
    fit = [Episode.from_dict(Plant(roarm, s).run(t), roarm.n) for s in range(40)]
    thr = [Episode.from_dict(Plant(roarm, 10_000 + s).run(t), roarm.n) for s in range(40)]
    base = Baseline.fit(ex, fit)
    base.set_threshold(np.array([Baseline.score(base.z(base.features(ex, e))) for e in thr]))
    hits = 0
    for s in range(8):
        f = Faults.single(roarm.n, "zero_offset", 1.0, 1)
        d = diagnose(base, roarm, Episode.from_dict(Plant(roarm, 40_000 + s, f).run(t), roarm.n), ex)
        hits += d.alarm
        assert abs(d.features["shoulder.zero"] - 1.0) < 1.0  # the regression's estimate, deg
    assert hits >= 6


def test_conformal_threshold():
    scores = np.arange(1.0, 101.0)  # 1..100
    assert conformal_threshold(scores, 0.05) == 96.0  # ceil(101 * 0.95) = 96th smallest
    assert conformal_threshold(scores[:10], 0.05) == 10.0  # too few runs: the largest
    rng = np.random.default_rng(1)
    # Marginal guarantee: averaged over threshold sets, a new healthy score exceeds it at most 5% of the time.
    rates = [np.mean(rng.normal(size=5000) > conformal_threshold(rng.normal(size=100), 0.05)) for _ in range(300)]
    assert 0.03 < float(np.mean(rates)) <= 0.055


def test_magnitude_map_interpolates_between_grid_values():
    rng = np.random.default_rng(0)
    mags = np.repeat([0.5, 1.0, 2.0, 3.0], 20)
    z = np.column_stack([rng.normal(size=len(mags)), -4.0 * mags + rng.normal(0, 0.1, len(mags))])
    mm = MagnitudeMap.fit(z, mags)
    assert mm is not None and mm.feature == 1 and mm.sign == -1.0
    assert abs(mm(np.array([0.0, -4.0 * 1.5])) - 1.5) < 0.05  # between grid values
    assert mm(np.array([0.0, -40.0])) == 3.0  # clamped to the training range
    clf = Classifier(z, [Label("friction", 2, float(m)) for m in mags], k=5).fit_magnitude()
    back = Classifier.from_dict(json.loads(json.dumps(clf.to_dict())))
    assert back.magnitude_maps.keys() == clf.magnitude_maps.keys()
    lab, neigh = back.predict(np.array([0.0, -4.0 * 2.5]))
    assert lab.key() == ("friction", 2) and 2.3 < lab.magnitude < 2.7
    assert Classifier.neighbour_magnitude(neigh, lab.key()) in (2.0, 3.0)


def test_simultaneous_faults_and_jittered_feedback(roarm, test_v2):
    f = Faults.multi(roarm.n, [("friction", 2, 3.0), ("payload", 0, 0.1)])
    assert f.friction[2] == 3.0 and f.payload_kg == 0.1 and not f.healthy
    assert Faults.multi(roarm.n, []).healthy
    ep = Plant(roarm, 4, sensor=SensorSpec(jitter=0.5)).run(test_v2)
    dt = np.diff(np.asarray(ep["measured"])[:, 0])
    rate = ep["truth"]["rate_hz"]
    assert dt.min() >= 0.5 / rate - 1e-3 and dt.max() <= 1.5 / rate + 1e-3 and np.std(dt) > 0.1 / rate
    assert Plant(roarm, 4).run(test_v2) == Plant(roarm, 4, sensor=SensorSpec(jitter=0.0)).run(test_v2)
