# Development notes: stage 2 study (simulation only)

> **Superseded by [TECH_REPORT.md](../TECH_REPORT.md).** These are the notes of the earlier study: 100 fit and 100
> threshold runs, an interpolated-quantile threshold, 200 false-alarm runs, grid-snapped magnitudes. They are kept
> for the side measurements (sweep speed, feedback aliasing, pose-count and robust-scaling trials) that the report
> cites. Re-running `scripts/run_stage2.py` with mjguard 0.5.0 reproduces every number here exactly. "Stage 1
> features" = per-joint position RMS, mean and loop area plus dwell load RMS and mean; "v1" = an earlier
> hand-written 20.7 s RoArm-M3 self-test, kept for comparison.

Everything here comes from a synthetic plant (perturbed MuJoCo model with sensor limits) compared against the
nominal model. Nothing is validated on hardware.

## Reproduce

    uv run python scripts/run_stage2.py --robot roarm_m3 --design v2   # ~1.5 min on 12 workers
    uv run python scripts/run_stage2.py --robot roarm_m3 --design v1   # the stage-1 self-test, for comparison
    uv run python scripts/run_stage2.py --robot ur5e --design v2       # ~5 min
    uv run python scripts/tables.py roarm_m3_v2     # the tables below; also ur5e_v2, roarm_m3_v1
    bash scripts/demo.sh                            # CLI end to end on both robots
    uv run python scripts/diagnostics.py            # side measurements (a)-(e) quoted below -> out/stage2/diagnostics.json

Outputs: `out/stage2/<robot>_<design>/{summary.json,detection.png,confusion.png}`, `out/demo/`.

## Setup

- **Plant ≠ twin.** Plant = nominal MJCF plus per-run link mass ×(1±5%), joint dry friction ×(1±20%), 0.3° position
  noise, 4096-tick quantisation, 11–20 Hz feedback, 30–80 ms latency, integer load readings with noise
  (8 per-mille). RoArm plant: servos carry gravity (the twin uses gravcomp) and force limits ×2. UR5e plant: the
  Menagerie model has no joint friction, so the plant **assumes** dry friction = 1% of each actuator's force limit.
  Faults exist only in the plant.
- **Seeds never overlap.** Healthy: 100 runs fit the baseline, 100 others set the threshold (5% false alarms),
  200 others measure the false-alarm rate. Faults: every joint × {zero offset, friction, gain, backlash} plus
  payload, 4–5 magnitudes each; 10 runs per cell train the classifier (k chosen by 2-fold CV on those seeds),
  12 other runs per cell are the test set. Every number below is from test seeds.
- **Detector:** largest |z| over all features against the healthy fit set. **Classifier:** k-nearest neighbours in
  z-space over the training fault runs; it names the fault type, the joint and a magnitude (median of agreeing
  neighbours, so it snaps to the training grid).
- **Minimum detectable** = smallest grid magnitude from which detection is ≥ 90% at every larger grid value
  (12 runs per cell, so 90% means ≥ 11/12; 95% CI for 12/12 is 76–100%). "≤ x" = the smallest value tested.
- **Self-test v2** (generated, any robot): 8 dwell poses chosen D-optimally for the gravity regression (holding
  torque ≤ 55% of each joint's effective force limit; for RoArm that is 2 × the model's limit, the plant's
  two-servo assumption), then a slow (10% of max speed) ±20° sweep of each joint with two reversals.
  RoArm 65.9 s, UR5e 140.1 s. Every waypoint passes mjguard; the RoArm test also passes roarm-mcp's Governor
  (tests/test_core.py). **v1** = the stage-1 hand-written RoArm test (20.7 s).

## Headline numbers

| | RoArm-M3, v2 | UR5e, v2 |
|---|---|---|
| false alarms, 200 held-out healthy runs | 2.5% (95% CI 1.1–5.7%) | 6.0% (3.5–10.2%) |
| fault type correct, among detected faults | 97.5% | 91.5% |
| joint correct, when the type is right | 99.0% | 97.1% |
| payload, min detectable | 0.02 kg (≤, smallest tested) | 0.25 kg |
| zero offset, min detectable | shoulder 1°; elbow 3° at 75%; others not within 3° | shoulder_lift 1°; elbow 3° at 75%; others not within 3° |
| friction, min detectable | elbow, wrist_pitch, wrist_roll ×3; base, shoulder not within ×3 | ×2 on every joint (with the assumed 1% nominal friction) |
| weak gain, min detectable | ×0.8 (base, wrist_pitch), ≤ ×0.9 others | ≤ ×0.9 (wrist_3 92% at ×0.9) |
| backlash, min detectable | base ≤ 0.1°, elbow 0.25°, others 0.5° | ≤ 0.1° (pan, wrist_1, wrist_2), 0.25° others |

The UR5e false-alarm rate (6.0%) is above the 5% target the threshold was set for; the CI includes 5%. Within
cells detected ≥ 90%, the classifier picks the right (type, joint) in ≥ 91.7% of detected runs (median 100%) and
its magnitude lands on the true grid value (median relative error 0) on RoArm.

## Friction

Stage 1 tested only the shoulder and found friction invisible. Stage 2 adds (a) a slow constant-velocity sweep of
each joint with reversals and (b) a `fric` feature: half the load difference between moving + and moving − at
matched angles, in N·m. Results on RoArm (test seeds; detection at 5% false alarms):

| friction | v1 + stage-1 features | v1 + all features | v2 + stage-1 features | v2 + all features |
|---|---|---|---|---|
| elbow ×3 | 42% | 42% | 100% | 100% |
| wrist_pitch ×2 | 92% | 92% | 75% | 75% |
| wrist_roll ×2 | 83% | 83% | 83% | 83% |
| shoulder ×3 | 25% | 25% | 42% | 33% |
| base ×3 | 50% | 50% | 17% | 50% |

Honest reading: the sweep makes elbow friction visible (×3: 42% → 100%), and the `fric` feature is a usable
physical estimate (medians on the training seeds, wrist_pitch: healthy 0.055 N·m, ×2 → 0.077, ×3 → 0.109;
diagnostics (e)). But wrist friction was already visible in the stage-1 test (stage 1 never tried those joints),
and base/shoulder friction stays near the noise. Two reasons, found without the test seeds:
1. **Aliasing (confirmed in a controlled run).** Commands stream at 20 Hz, so the servo moves in small steps.
   When the feedback rate is commensurate with the command rate, every sample sees the step response at the same
   phase, and that phase varies from run to run with the latency. With feedback fixed at 20.0 Hz the healthy
   spread of `fric` is 0.144 N·m on the shoulder and 0.072 on the elbow. At 17.3 Hz it is 0.007 and 0.005
   (40 healthy runs each; diagnostics (c)). The plant's 11–20 Hz range includes such rates. In the stage-2 fit
   set, the shoulder `fric` plain std is 0.020 N·m against a robust (IQR) std of 0.010. Robust (median/MAD)
   z-scaling was tried on the training seeds and lowered overall detection (friction 32% → 38%, backlash
   82% → 70%, zero offset 20% → 18%; diagnostics (e)), so it was not adopted.
2. **Small signal.** RoArm nominal friction is 0.025 N·m against a 4.8 N·m shoulder force limit, and the base
   and shoulder carry the whole arm's inertia, so step-response loads dominate.

Halving the sweep speed (20% → 10% of max, chosen on early development seeds, not the test set) cut the healthy
`fric` spread 2–5× (shoulder 0.146 → 0.028 N·m, elbow 0.035 → 0.011; diagnostics (b)). That speed is used in all
numbers above. A practical consequence for hardware: log feedback at a rate that is not a sub-multiple of the
command rate, or command at a finer rate during sweeps.

## Zero offset

A zero offset leaves positions untouched; it shows only as gravity load at the wrong angle, `−dG/dq · offset`. The
v2 self-test estimates all offsets jointly with link-mass errors, payload and dwell friction (weighted least
squares with weak priors), using dwell poses chosen to make that regression well conditioned, plus the
friction-cancelled (+/− averaged) loads along each sweep.

| zero offset | v1 + stage-1 features | v1 + all | v2 + stage-1 | v2 + all |
|---|---|---|---|---|
| shoulder 1° | 8% | 75% | 0% | **100%** |
| shoulder 2° | 83% | 100% | 83% | 100% |
| elbow 2° / 3° | 0% / 0% | 0% / 0% | 8% / 17% | 33% / **75%** |
| wrist_pitch 3° | 0% | 0% | 17% | 17% |

Posterior standard deviation of the offset estimate (design matrix with the healthy noise model, median over
10 runs; diagnostics (a)): shoulder 0.49° (v1) → 0.23° (v2), elbow 5.9° → 1.0°, wrist_pitch 6.5° → 2.3°.
Sixteen dwell poses instead of eight give a further ~20% (0.19°, 0.81°, 1.83°) for 15 s more test time. That
variant was not run through the detection sweep. So the pose set halves the shoulder threshold (2° → 1°) and makes
elbow offsets borderline-visible at 3°; wrist offsets stay out of reach with this load noise. **Unobservable by construction:**
offsets on vertical-axis joints (RoArm base, UR5e shoulder_pan, and wrist_3 at home) produce no gravity
signature; any detection there is the false-alarm rate. Wrist roll carries almost no gravity load either.

## Other observations

- Payload is the easiest fault (RoArm 0.02 kg: 92% detected); the report also gives the regression's kg estimate.
- Backlash and weak gain are mainly position-residual faults; the position-only feature set detects them almost
  as well (see `results.position` in summary.json), which matters for episodes without loads.
- Feature-set ablation (RoArm v2, test seeds): detected test faults 609 (all) vs 591 (stage-1 features) vs 541
  (position only), false alarms 2.5% / 4.0% / 6.0%.
- Loads react to a new command before positions do. The first 0.25 s and the last 0.2 s of each dwell are
  ignored. With 40 + 40 healthy runs, trimming the tail lowers the threshold from 4.76 to 4.37 (diagnostics (d)).
  In an early 30-run trial without it, a single motion-onset sample pushed the threshold to about 11.

## CLI demo (`bash scripts/demo.sh`)

Baseline per robot from 60 + 60 synthetic healthy runs, classifier from 4 synthetic runs per fault cell; then one
healthy and five faulty episodes with new seeds (900001-900006), faults chosen before running:

| robot | episode | result |
|---|---|---|
| roarm_m3 | healthy | OK, score 1.5 (threshold 3.5) |
| roarm_m3 | payload 0.1 kg | attention 37.2; payload at tool point, ~0.1 kg |
| roarm_m3 | friction ×3 wrist_pitch | attention 8.7; friction on wrist_pitch, ~×3 |
| roarm_m3 | zero offset 2° shoulder | attention 14.1; zero_offset on shoulder, ~2° |
| roarm_m3 | backlash 0.5° elbow | attention 16.3; backlash on elbow, ~0.5° |
| roarm_m3 | gain ×0.6 base | attention 46.9; gain on base, ~×0.6 |
| ur5e | healthy | OK, score 2.2 (threshold 3.4) |
| ur5e | payload 0.5 kg | attention 15.3; payload at tool point, ~0.5 kg |
| ur5e | friction ×3 elbow_joint | attention 17.0; friction on elbow_joint, ~×3 |
| ur5e | zero offset 2° shoulder_lift_joint | attention 13.3; zero_offset on shoulder_lift_joint, ~2° |
| ur5e | backlash 0.5° wrist_1_joint | attention 17.1; backlash on wrist_1_joint, ~0.5° |
| ur5e | gain ×0.6 shoulder_pan_joint | attention 32.8; gain on shoulder_pan_joint, ~×0.6 |

These are single, clearly visible faults; the sweep tables above are the measure of performance.
Reports: `out/demo/<robot>/report_*.html`.

## Limitations

- Same MJCF geometry in plant and twin; real arms differ more (cable forces, compliance, temperature, servo
  firmware). The sensor, friction, backlash and gain models are assumptions, not measurements.
- UR5e friction results depend on the assumed nominal friction (1% of the force limit).
- Only single faults; no combined faults, no drifting faults, one self-test per check.
- The classifier is trained on the same synthetic plant family it is tested on (different seeds). On real
  hardware it would need re-training or at least re-validation.
- Load units on a real servo are unknown; the per-joint calibration fits them on healthy runs, and joints without
  gravity load (vertical axes) assume per-mille of the force limit.

## Full tables

### roarm_m3_v2, features: all

threshold max|z| 3.84, false alarms on 200 held-out healthy runs: 2.5% (95% CI 1.1%-5.7%)

**healthy noise floor** (mean ± std over the 100 fit runs)

| joint | pos_rms (deg) | load_rms (reading) | fric (N*m) | zero (deg) |
|---|---|---|---|---|
| base | 0.3 ± 0.0062 | 7.96 ± 0.77 | 0.027 ± 0.0066 | unobservable |
| shoulder | 0.972 ± 0.018 | 9.96 ± 1.8 | 0.0571 ± 0.02 | 0.247 ± 0.13 |
| elbow | 0.883 ± 0.01 | 10.3 ± 1.3 | 0.0519 ± 0.012 | -0.114 ± 0.61 |
| wrist_pitch | 0.678 ± 0.018 | 12 ± 1.2 | 0.0544 ± 0.006 | 0.358 ± 1 |
| wrist_roll | 0.308 ± 0.0069 | 13.9 ± 1.4 | 0.0362 ± 0.0032 | 0.137 ± 0.95 |

**payload** (detection rate, n = 12 per cell)

| joint | 0.02 kg | 0.05 kg | 0.1 kg | 0.2 kg |
|---|---|---|---|---|
| tool point | 92% | 100% | 100% | 100% |

**zero_offset** (detection rate, n = 12 per cell)

| joint | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 3 deg |
|---|---|---|---|---|---|
| base | 8% | 0% | 8% | 0% | 8% |
| shoulder | 17% | 50% | 100% | 100% | 100% |
| elbow | 0% | 0% | 0% | 33% | 75% |
| wrist_pitch | 17% | 0% | 0% | 8% | 17% |
| wrist_roll | 0% | 0% | 8% | 8% | 0% |

**friction** (detection rate, n = 12 per cell)

| joint | 1.25 x | 1.5 x | 2 x | 3 x |
|---|---|---|---|---|
| base | 0% | 8% | 8% | 50% |
| shoulder | 0% | 8% | 0% | 33% |
| elbow | 0% | 0% | 17% | 100% |
| wrist_pitch | 0% | 8% | 75% | 100% |
| wrist_roll | 0% | 33% | 83% | 100% |

**gain** (detection rate, n = 12 per cell)

| joint | 0.9 x | 0.8 x | 0.6 x | 0.4 x |
|---|---|---|---|---|
| base | 83% | 100% | 100% | 100% |
| shoulder | 100% | 100% | 100% | 100% |
| elbow | 100% | 100% | 100% | 100% |
| wrist_pitch | 75% | 100% | 100% | 100% |
| wrist_roll | 100% | 100% | 100% | 100% |

**backlash** (detection rate, n = 12 per cell)

| joint | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg |
|---|---|---|---|---|
| base | 100% | 92% | 100% | 100% |
| shoulder | 0% | 42% | 100% | 100% |
| elbow | 50% | 100% | 100% | 100% |
| wrist_pitch | 0% | 83% | 100% | 100% |
| wrist_roll | 0% | 75% | 100% | 100% |

**fault-type confusion** (rows true, columns predicted; undetected = healthy; all test runs)

| true \ predicted | healthy | payload | zero_offset | friction | gain | backlash |
|---|---|---|---|---|---|---|
| healthy | 195 | 0 | 3 | 0 | 1 | 1 |
| payload | 1 | 47 | 0 | 0 | 0 | 0 |
| zero_offset | 233 | 0 | 61 | 6 | 0 | 0 |
| friction | 165 | 0 | 2 | 71 | 1 | 1 |
| gain | 5 | 0 | 1 | 0 | 233 | 1 |
| backlash | 55 | 0 | 3 | 0 | 0 | 182 |

Type correct among detected faults: 97.5%; joint correct when the type is right: 99.0%; classifier k = 15 (2-fold CV on train seeds).
### ur5e_v2, features: all

threshold max|z| 3.34, false alarms on 200 held-out healthy runs: 6.0% (95% CI 3.5%-10.2%)

**healthy noise floor** (mean ± std over the 100 fit runs)

| joint | pos_rms (deg) | load_rms (reading) | fric (N*m) | zero (deg) |
|---|---|---|---|---|
| shoulder_pan_joint | 0.3 ± 0.0048 | 11.3 ± 1.1 | 1.49 ± 0.2 | unobservable |
| shoulder_lift_joint | 0.302 ± 0.0045 | 10.4 ± 1.3 | 1.55 ± 0.25 | 0.18 ± 0.17 |
| elbow_joint | 0.301 ± 0.0047 | 10.8 ± 1.1 | 1.64 ± 0.23 | 0.794 ± 0.71 |
| wrist_1_joint | 0.3 ± 0.0042 | 10.5 ± 1.1 | 0.272 ± 0.042 | 0.229 ± 1.8 |
| wrist_2_joint | 0.302 ± 0.0046 | 10.2 ± 1.1 | 0.111 ± 0.018 | 1.12 ± 0.98 |
| wrist_3_joint | 0.3 ± 0.0041 | 7.99 ± 0.8 | 0.285 ± 0.045 | unobservable |

**payload** (detection rate, n = 12 per cell)

| joint | 0.1 kg | 0.25 kg | 0.5 kg | 1 kg |
|---|---|---|---|---|
| tool point | 25% | 100% | 100% | 100% |

**zero_offset** (detection rate, n = 12 per cell)

| joint | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 3 deg |
|---|---|---|---|---|---|
| shoulder_pan_joint | 8% | 17% | 0% | 0% | 17% |
| shoulder_lift_joint | 25% | 67% | 100% | 100% | 100% |
| elbow_joint | 17% | 8% | 25% | 42% | 75% |
| wrist_1_joint | 8% | 0% | 8% | 8% | 8% |
| wrist_2_joint | 0% | 0% | 8% | 0% | 0% |
| wrist_3_joint | 17% | 8% | 17% | 0% | 17% |

**friction** (detection rate, n = 12 per cell)

| joint | 1.25 x | 1.5 x | 2 x | 3 x |
|---|---|---|---|---|
| shoulder_pan_joint | 25% | 83% | 100% | 100% |
| shoulder_lift_joint | 25% | 33% | 100% | 100% |
| elbow_joint | 8% | 42% | 100% | 100% |
| wrist_1_joint | 25% | 58% | 100% | 100% |
| wrist_2_joint | 17% | 58% | 100% | 100% |
| wrist_3_joint | 8% | 50% | 100% | 100% |

**gain** (detection rate, n = 12 per cell)

| joint | 0.9 x | 0.8 x | 0.6 x | 0.4 x |
|---|---|---|---|---|
| shoulder_pan_joint | 100% | 100% | 100% | 100% |
| shoulder_lift_joint | 100% | 100% | 100% | 100% |
| elbow_joint | 100% | 100% | 100% | 100% |
| wrist_1_joint | 100% | 100% | 100% | 100% |
| wrist_2_joint | 100% | 100% | 100% | 100% |
| wrist_3_joint | 92% | 100% | 100% | 100% |

**backlash** (detection rate, n = 12 per cell)

| joint | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg |
|---|---|---|---|---|
| shoulder_pan_joint | 100% | 100% | 100% | 100% |
| shoulder_lift_joint | 42% | 100% | 100% | 100% |
| elbow_joint | 33% | 100% | 100% | 100% |
| wrist_1_joint | 92% | 100% | 100% | 100% |
| wrist_2_joint | 100% | 100% | 100% | 100% |
| wrist_3_joint | 50% | 92% | 100% | 100% |

**fault-type confusion** (rows true, columns predicted; undetected = healthy; all test runs)

| true \ predicted | healthy | payload | zero_offset | friction | gain | backlash |
|---|---|---|---|---|---|---|
| healthy | 188 | 0 | 10 | 1 | 0 | 1 |
| payload | 9 | 37 | 2 | 0 | 0 | 0 |
| zero_offset | 276 | 0 | 78 | 5 | 0 | 1 |
| friction | 92 | 0 | 28 | 168 | 0 | 0 |
| gain | 1 | 0 | 3 | 0 | 274 | 10 |
| backlash | 23 | 0 | 13 | 2 | 10 | 240 |

Type correct among detected faults: 91.5%; joint correct when the type is right: 97.1%; classifier k = 9 (2-fold CV on train seeds).
