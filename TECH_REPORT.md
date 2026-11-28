# armdoctor: locating joint faults in robot arms from a short self-test against a MuJoCo twin

**Technical report, simulation study. Not validated on hardware.**

## Abstract

A robot arm that has drifted out of calibration, picked up a load, or developed a weak or sticky joint often still
moves, so the fault goes unnoticed until a task fails. armdoctor is a small Python library and CLI that runs a
fixed, safety-checked self-test (about 1 to 2.5 minutes), compares the reported joint positions and actuator loads
with a nominal MuJoCo model of the arm (the *twin*), and reports whether the arm is healthy, which joint is affected,
which of five fault types is most likely (payload, encoder zero offset, joint friction, weak position gain,
backlash), and how large it is. We evaluate it on two arms, the low-cost RoArm-M3 (5 joints, hobby servos) and the
UR5e from MuJoCo Menagerie (6 joints), against a separate synthetic *plant*: the same geometry with per-run
mass and friction variation, servo-grade sensor noise, quantisation, low and variable feedback rates and latency,
and injected faults. All numbers are on held-out random seeds. At a split-conformal alarm threshold the measured
false-alarm rate is 4.7% (RoArm-M3) and 5.1% (UR5e) on 2000 held-out healthy runs each. Among detected
single faults the fault type is right in 96.5% / 92.0% of runs and the joint in 98.2% / 97.8% of those. Payload
(≤ 0.02 kg / 0.25 kg), weak gain (×0.8 to ×0.9) and backlash (0.1 to 0.5°) are detected on every joint. Zero offsets are
detected only on the main gravity-loaded joint (1°). Friction is detected at ×2 to ×3 on most joints, but not on
the RoArm-M3 shoulder. A continuous magnitude estimate cuts the median error at magnitudes midway between the training
values by 1.8 to 7× compared with nearest-neighbour voting (midpoints are the worst case for voting). With two simultaneous faults the alarm still fires every
time, but the classifier names only one of them. Everything here is a statement about the method under the
plant's stated assumptions, not about any real arm.

## 1. Problem

Given a robot arm with position-controlled joints and a MuJoCo model of it, decide from one short, known motion:

1. **Detection.** Is the arm different from a healthy arm of its type, at a chosen false-alarm rate (here 5%)?
2. **Isolation.** Which joint (or the tool point), and which fault type?
3. **Estimation.** How large is the fault, in physical units (kg, degrees, multiples of nominal)?

The inputs are what low-cost servos usually report: joint angles at 11 to 20 Hz with about 0.3° noise, and an
actuator load reading in unknown units. Joint torque sensors, current loops and high-rate encoders are not assumed.
The arm's safety envelope is checked by [mjguard](https://pypi.org/project/mjguard/) (joint margins, self-collision,
floor and obstacle clearance, speed and step limits). Every self-test waypoint must pass it.

## 2. Method

### 2.1 Twin and plant are different models (no circular evaluation)

Injecting a fault into a model and detecting it with the same model would only test the code. Here two different
models play two different roles:

- **Twin** (used by the detector): the nominal MJCF, replaying the planned waypoints. It never sees the plant's
  parameters, seeds or faults.
- **Plant** (stand-in for a real arm, `armdoctor.plant`): the same MJCF, changed on every run. The changes are:
  - Unit-to-unit variation: link masses ×(1 ± 5%), joint dry friction ×(1 ± 20%), both uniform.
  - Servos that carry gravity themselves. The RoArm-M3 twin uses MuJoCo gravity compensation; the plant does not,
    and its force limits are doubled because the shoulder is driven by two servos. This is an assumption.
  - The Menagerie UR5e has no joint friction, so the plant **assumes** dry friction = 1% of each actuator's
    force limit.
  - Sensing:
    - 0.3° Gaussian position noise and 4096-tick encoder quantisation.
    - Feedback at a per-run rate drawn uniformly from 11 to 20 Hz.
    - 30 to 80 ms latency.
    - Load readings: integer per-mille of the force limit, with 8 per-mille noise.
  - Commands are streamed at 20 Hz (one waypoint per 50 ms), as a host-side controller would.

Faults exist only in the plant:

| fault | plant model | unit |
|---|---|---|
| payload | point mass at the tool point | kg |
| zero offset | encoder zero shifted: the servo holds command − offset and reports the command | deg |
| friction | joint dry friction (MuJoCo `frictionloss`) multiplied | × nominal |
| weak gain | position gain kp multiplied (more sag, slower tracking) | × nominal |
| backlash | play operator of this full width between command and output | deg |

The plant and the twin share the MJCF geometry and the MuJoCo contact-free dynamics. Section 5 discusses what
that hides.

**mjguard 0.5.0.** mjguard 0.5.0 changed its own physics simulator: servos settle until still, and industrial
presets get gravity compensation. armdoctor does not use that simulator. It uses mjguard for robot configs, the
kinematic model and the safety checks, and runs its own twin and plant. After upgrading from 0.3.2 to 0.5.0, the
generated self-tests are byte-identical for both arms, and re-running the earlier study (`scripts/run_stage2.py`,
both arms) and its side measurements (`scripts/diagnostics.py`) reproduced every stored summary exactly
(`git diff` empty). armdoctor ignores the UR5e preset's new `gravity_compensation` flag: its plant servos carry
gravity, so gravity stays in the load signal that the gravity features need (Section 5).

### 2.2 Self-test

The self-test (design "v2", generated for any arm; Figure 1) has two parts:

1. **Eight dwell poses, 0.8 s each.** They are chosen greedily from 400 random candidates near home to maximise
   the log-determinant of the gravity-regression information matrix (D-optimal). Each pose keeps the gravity
   holding torque at or below 55% of every joint's effective force limit.
2. **One slow sweep per joint.** The joint moves at a constant 10% of its speed limit through ±20° with two
   reversals, so dry friction shows as a load step between the two directions.

Each segment is reached at 60% of the speed limit. A final 0.5 s hold at home ends the test (a ninth dwell segment). The test runs 65.9 s on the RoArm-M3 and
140.1 s on the UR5e.
Every waypoint passes mjguard, and on the RoArm-M3 also the arm's own motion governor (from roarm-mcp; checked in
the tests). `armdoctor verify` re-checks a stored test.

![RoArm-M3 self-test](docs/figures/selftest_roarm_m3.png)

*Figure 1. Commanded joint angles of the RoArm-M3 self-test. Shaded: dwell poses; then one sweep per joint.*

### 2.3 Features

**Alignment.** The twin replays the plan. The feedback lag is fitted per episode on a 5 ms grid (0 to 0.4 s). The
residual is r = reported − twin(t − lag). Each sample is mapped to its self-test segment.

**Position features**, per joint (deg):

- `pos_rms`, `pos_bias`: RMS and mean of r.
- `pos_hyst`: area of the (twin angle, r) loop; play opens the loop.
- `pos_dir`: in the joint's own sweep, half the difference of mean r between moving + and moving −.

**Load calibration**, per joint, fitted on healthy runs: reading ≈ scale · G(q) + offset. G is the twin's gravity
holding torque at the reported angles. A joint whose axis is vertical has no gravity variation; for it the scale
is assumed to be 1000 / force limit (true for this plant, an assumption for real servos).

**Load features**, per joint:

- `load_rms`, `load_bias`: RMS and mean of the dwell load residual. The first 0.25 s and the last 0.2 s of each
  dwell are skipped.
- `fric`: half the sweep load difference between moving + and moving − at matched angles, in N·m.
- `zero`: the zero-offset estimate (deg), from a regularised least-squares fit over all dwell poses and the
  friction-cancelled sweep means of

      residual(q) ≈ −dG/dq(q) · offset + Σ_b g_b(q) Δm_b + g_tcp(q) · payload + dwell friction.

  The priors are weak: offsets 10°, link masses 3%, payload 50% of the arm mass. The fit has no information about
  vertical-axis joints, so their `zero` feature is dropped.

**Global feature:** `payload` (kg), from the same regression.

The RoArm-M3 has 40 features and the UR5e 47.

### 2.4 Detector

z-score every feature with the mean and standard deviation of 200 healthy *fit* runs. The anomaly score is
max |z|. The alarm threshold comes from n separate healthy *threshold* runs: the ⌈(n + 1)(1 − α)⌉-th smallest
of their scores, with α = 0.05. This is a split-conformal threshold. If healthy runs are exchangeable, a new
healthy run exceeds it with probability at most α for any n. With n = 1000 the realised rate also concentrates near
α. The earlier version took `np.quantile` of 100 threshold runs, which interpolates and tends to under-cover.
Section 4.1 shows that its 6.0% UR5e rate is consistent with that small threshold set.

### 2.5 Classifier and magnitude

**Classifier.** k-nearest neighbours in z-space over labelled simulated faults (10 runs per cell). It names
the (type, joint) by majority vote. k is chosen from {1, 3, 5, 9, 15} by a 2-fold split of the training seeds.
The report lists the neighbours, so the answer can be checked.

**Magnitude.** The earlier version reported the median magnitude of the agreeing neighbours, which can only
return training values. The new estimate works per (type, joint), on the training runs only:

1. Pick the feature with the largest |Spearman ρ| against magnitude.
2. Take its median at each training magnitude and make the sequence monotone.
3. Interpolate it linearly, clamped at the ends of the training range.

The chosen feature is usually the physical one: `fric` for friction on 10 of 11 joints, `zero` for observable
zero offsets, and `payload` on the UR5e. For RoArm-M3 payload it is `elbow.load_bias`. The report names the
feature.

## 3. Experimental setup

| | RoArm-M3 | UR5e |
|---|---|---|
| model | primitive MJCF generated by roarm-mcp (bundled) | MuJoCo Menagerie via mjguard preset |
| joints | base, shoulder, elbow, wrist_pitch, wrist_roll | shoulder_pan, shoulder_lift, elbow, wrist_1..3 |
| self-test | 65.9 s | 140.1 s |
| fault grid | payload 0.02, 0.05, 0.1, 0.2 kg | payload 0.1, 0.25, 0.5, 1 kg |

Shared grid on every joint: zero offset 0.25, 0.5, 1, 2, 3°; friction ×1.25, 1.5, 2, 3; gain ×0.9, 0.8, 0.6,
0.4; backlash 0.1, 0.25, 0.5, 1°.

**Seeds** (disjoint ranges; every procedure is fixed on the first four):

| range | runs | use |
|---|---|---|
| 0–199 | 200 healthy | fit: load calibration, feature mean/std |
| 10000–10999 | 1000 healthy | set the threshold |
| 100000– | 10 per grid cell | train classifier, choose k, fit magnitude maps |
| 30000–31999 | 2000 healthy | **test**: false-alarm rate |
| 200000– | 12 per grid cell | **test**: detection, minimum detectable magnitude, confusion |
| 400000– | 12 per off-grid cell | **test**: magnitude between grid values (Section 4.4) |
| 500000– | 24 per fault pair | **test**: two simultaneous faults (Section 4.5) |

Healthy seeds 20000–20199 gave the earlier 6.0% UR5e figure and are not used. The threshold rule was chosen
before any of the new test seeds were run. The grid test seeds (200000–) are the same runs as the earlier study's
test set. Their results were known, but nothing here was tuned on them: the threshold rule, k and the magnitude
maps are all fitted on other seeds.

**Minimum detectable magnitude.** The smallest grid value from which ≥ 90% of the 12 test runs are detected, at
every larger grid value. With 12 runs, 12/12 has a 95% Wilson interval of 76–100%, so cell-level numbers are
coarse.

## 4. Results

All tables are generated from `out/study/*/summary.json` by `scripts/report_tables.py`, and all figures by
`scripts/figures.py`. The figure colours pass a colour-vision-deficiency check for adjacent pairs; blue and violet are close
for deuteranopes, so multi-line plots also differ in line style and marker.

| | RoArm-M3 | UR5e |
|---|---|---|
| threshold (max abs z), from 1000 healthy runs | 3.46 | 3.40 |
| false alarms, 2000 held-out healthy runs | **4.7%** (95% CI 3.9–5.7%) | **5.1%** (95% CI 4.2–6.1%) |
| detected, all single-fault test runs (every joint and magnitude) | 649/1068 (60.8%) | 850/1272 (66.8%) |
| fault type right, among detected | 96.5% | 92.0% |
| joint right, when the type is right | 98.2% | 97.8% |
| classifier k | 15 | 9 |

The overall detection rates include, by design, many faults below what any method could see. Examples are zero
offsets on vertical-axis joints and 0.25° offsets. The ROC and per-cell tables below are the informative view.

### 4.1 False alarms

The earlier study measured 6.0% (12/200) on the UR5e, against a 5% target. Two changes, fixed before testing:

1. 1000 threshold runs instead of 100.
2. The conformal rank instead of the interpolated quantile.

On 2000 fresh healthy runs the rate is 5.1% (101/2000, 95% CI 4.2–6.1%) on the UR5e and 4.7% (94/2000,
3.9–5.7%) on the RoArm-M3. The UR5e point estimate sits at the target rather than below it. The conformal
guarantee is on the expected rate, so a realised 5.1% is consistent with it, but it is not a margin.

Resampling the 1000 threshold runs (Figure 2 and the table below) shows that the earlier 6.0% is consistent with
the small threshold set. On the UR5e, 35% of 100-run interpolated-quantile thresholds give ≥ 6%; with 1000 runs
and the conformal rank, 2.6% do. On real hardware this means hundreds, not tens, of healthy self-test runs per arm before the 5% figure is
trustworthy.

| robot | threshold runs | interpolated quantile: mean (5–95%) | ≥ 6% | conformal: mean (5–95%) | ≥ 6% |
|---|---|---|---|---|---|
| RoArm-M3 | 100 | 5.7% (2.9–10.1%) | 30.4% | 4.8% (2.1–9.3%) | 18.1% |
| RoArm-M3 | 300 | 4.8% (3.5–6.5%) | 10.2% | 4.6% (3.5–6.2%) | 6.1% |
| RoArm-M3 | 1000 | 4.7% (3.9–5.5%) | 1.3% | 4.6% (3.8–5.5%) | 0.7% |
| UR5e | 100 | 5.9% (3.2–9.8%) | 35.3% | 5.1% (2.9–8.4%) | 21.3% |
| UR5e | 300 | 5.3% (4.2–7.0%) | 13.9% | 5.1% (3.5–6.4%) | 8.5% |
| UR5e | 1000 | 5.2% (4.5–5.9%) | 3.7% | 5.1% (4.5–5.9%) | 2.6% |

![False alarms vs threshold-set size](docs/figures/false_alarms.png)

*Figure 2. Realised false-alarm rate on the 2000 test runs when the threshold is set from a resample of n
threshold runs (2000 resamples; points = mean, bars = 5–95%).*

Most false alarms come from the zero-offset estimates of weakly observable wrist joints. The classifier calls
70/94 (RoArm-M3) and 77/101 (UR5e) of them a zero offset.

### 4.2 Detection (ROC) and minimum detectable magnitude

![ROC](docs/figures/roc.png)

*Figure 3. Detection rate per fault type (all joints and magnitudes pooled) against the false-alarm rate on the
held-out healthy runs, as the threshold varies. Dashed: the operating point.*

![Detection per cell, RoArm-M3](docs/figures/detection_roarm_m3.png)
![Detection per cell, UR5e](docs/figures/detection_ur5e.png)

*Figure 4. Detection rate per fault cell at the operating point (12 held-out runs per cell).*

**Minimum detectable magnitude** ('≤' = smallest value tested; '—' = not reached within the grid):

| RoArm-M3 | base | shoulder | elbow | wrist_pitch | wrist_roll |
|---|---|---|---|---|---|
| payload (tool point) | ≤ 0.02 kg | | | | |
| zero offset | — (unobservable) | 1° | — (83% at 3°) | — | — |
| friction | 3× | — (58% at 3×) | 3× | 3× | 2× |
| weak gain | 0.8× | ≤ 0.9× | ≤ 0.9× | 0.8× | ≤ 0.9× |
| backlash | ≤ 0.1° | 0.25° | 0.25° | 0.25° | 0.5° |

| UR5e | shoulder_pan | shoulder_lift | elbow | wrist_1 | wrist_2 | wrist_3 |
|---|---|---|---|---|---|---|
| payload (tool point) | 0.25 kg | | | | | |
| zero offset | — (unobservable) | 1° | — (75% at 3°) | — | — | — (unobservable at home) |
| friction | 2× | 2× | 2× | 2× | 2× | 2× |
| weak gain | ≤ 0.9× | ≤ 0.9× | ≤ 0.9× | ≤ 0.9× | ≤ 0.9× | ≤ 0.9× |
| backlash | ≤ 0.1° | 0.25° | 0.25° | 0.25° | ≤ 0.1° | 0.25° |

Reading:

- **Payload, weak gain and backlash** are visible on every joint of both arms at small magnitudes.
- **Zero offsets** appear only as gravity torque at the wrong angle (−dG/dq · offset). They are found at 1° on
  the joint that carries the most gravity (shoulder / shoulder_lift). On the elbow they reach 75 to 83% at 3°.
  On wrist joints they are below the load noise. On vertical-axis joints they cannot be observed at all: any
  detection there is the false-alarm rate.
- **Friction** on the UR5e is detected at ×2 on every joint, but that rests on the assumed 1% nominal friction.
  On the RoArm-M3 it is ×2 to ×3 on four joints. The shoulder is not reached at ×3 (58%): its sweep load is
  dominated by the servo's step response to 20 Hz commands while it carries the arm's inertia (Section 4.6).

### 4.3 Classification

![Confusion](docs/figures/confusion.png)

*Figure 5. Fault-type confusion over all test runs; undetected runs count as "healthy". The healthy row is the
2000 false-alarm runs.*

Among detected runs, the type is right 96.5% (RoArm-M3) and 92.0% (UR5e) of the time. The main confusions are
small friction and backlash faults called zero offsets (UR5e friction → zero offset 24 of 189 detected), and gain
↔ backlash on the UR5e (10 each way). The joint is right in ≥ 97.8% of runs when the type is right.

### 4.4 Continuous magnitude

Held-out runs at magnitudes midway between the training values (for example zero offset 0.375, 0.75, 1.5,
2.5°; friction ×1.375, 1.75, 2.5), 12 runs per cell. Midpoints are the worst case for an estimate that can only
return training values, so the comparison favours the continuous estimate. Columns:

- *labelled right*: share of runs detected and given the right type and joint.
- *grid snap*, *continuous*: median absolute error over those runs.
- *oracle*: the continuous map of the true (type, joint), applied to every run, detected or not.

| robot | fault | runs | labelled right | grid snap | continuous | continuous, rel. | oracle |
|---|---|---|---|---|---|---|---|
| RoArm-M3 | payload | 36 | 100% | 0.025 kg | **0.0034 kg** | 4.5% | 0.0034 kg |
| RoArm-M3 | zero offset | 240 | 21.7% | 0.5° | **0.079°** | 6.6% | 0.5° |
| RoArm-M3 | friction | 180 | 32.2% | 0.5× | **0.285×** | 25.6% | 0.175× |
| RoArm-M3 | weak gain | 180 | 100% | 0.1× | **0.019×** | 5.2% | 0.019× |
| RoArm-M3 | backlash | 180 | 87.8% | 0.125° | **0.046°** | 10.4% | 0.045° |
| UR5e | payload | 36 | 94.4% | 0.125 kg | **0.020 kg** | 3.9% | 0.021 kg |
| UR5e | zero offset | 288 | 15.3% | 0.5° | **0.121°** | 9.0% | 0.5° |
| UR5e | friction | 216 | 63.4% | 0.5× | **0.200×** | 16.0% | 0.129× |
| UR5e | weak gain | 216 | 88.0% | 0.1× | **0.022×** | 6.0% | 0.021× |
| UR5e | backlash | 216 | 90.7% | 0.125° | **0.029°** | 6.5% | 0.028° |

![Magnitude](docs/figures/magnitude.png)

*Figure 6. Estimated vs true magnitude at off-grid values, for runs detected and labelled right. Orange: median
of the agreeing neighbours (always a training value). Blue: continuous estimate.*

**What works.** At the midpoints between grid values the continuous estimate cuts the median error 1.8 to 7×. Payload, gain and
backlash are within about 5 to 10% relative error.

**What doesn't.**

- Friction estimates stay coarse (16 to 26% relative). The sweep friction feature is noisy compared with the
  ×1.25 to ×1.5 steps.
- The zero-offset oracle error is 0.5° because most joints cannot observe an offset. The good figure (0.08 to
  0.12°) holds only for the 15 to 22% of runs that are detected and labelled right, almost all on the shoulder.
- The estimate is clamped to the training range, so it cannot report a fault larger than anything simulated.
- On the grid values themselves, nearest-neighbour voting is exact by construction (median error 0), while the
  continuous estimate has small errors (for example 0.07° zero offset, ×0.10 friction on RoArm-M3).

### 4.5 Two simultaneous faults

Pairs of fault types, including two of the same type on different joints, 24 runs per pair, 336 runs per arm.

- Magnitudes: zero offset 2° (on shoulder / shoulder_lift; with two offsets also on the elbow), friction ×3, gain
  ×0.6, backlash 0.5°, payload 0.1 kg (RoArm-M3) or 0.5 kg (UR5e).
- The other joints were drawn at random before running, always different from each other. Two faults on the
  same joint were not tested, and the zero offset was always on the shoulder.
- Outcomes were defined before running: not detected / the named (type, joint) is one of the two faults (and
  whether the other one appears among the k neighbours) / right type, wrong joint / neither.
- Runs are split by whether both components are detected ≥ 90% alone (from the single-fault test cells).

| robot | runs | not detected | one named + other in neighbours | one named only | right type, wrong joint | neither |
|---|---|---|---|---|---|---|
| RoArm-M3, all | 336 | 0% | 28.3% | 71.7% | 0% | 0% |
| UR5e, all | 336 | 0% | 10.4% | 88.4% | 0.3% | 0.9% |

![Two faults](docs/figures/multi_fault.png)

*Figure 7. Outcomes with two simultaneous faults, split by whether each fault is detectable alone.*

**Result.**

- The alarm fired on all 672 runs.
- The classifier, trained on single faults, named one of the two faults in 100% (RoArm-M3) and 98.8% (UR5e)
  of runs. It never named both, because it can only return one label.
- Which fault wins is systematic. Gain is named in 23 or 24 of 24 runs of every pair that contains it, except
  payload + gain on RoArm-M3 (13 payload, 11 gain). Payload is always named over zero offset and friction.
- A dominated fault is hidden:
  - A 2° shoulder offset next to a weak-gain joint was never named.
  - Friction next to backlash was named 4 times in 48 runs (both arms).
- The second fault appears among the nearest neighbours in only 10 to 28% of runs. That is a weak hint, not a
  diagnosis.

So with combined faults the report is "something is wrong, and at least this", never "only this". Proper
multi-fault isolation needs either a multi-label classifier trained on combinations, or sequential explanation:
subtract the named fault's expected signature and test the residual again. Neither is implemented.

### 4.6 Feedback jitter against aliasing (RoArm-M3 friction)

The earlier side measurements (`scripts/diagnostics.py`, reproduced exactly with mjguard 0.5.0) traced weak
base/shoulder friction detection to aliasing. Commands step at 20 Hz. When feedback is sampled at a commensurate
rate, every sample sees the servo's step response at the same phase, and that phase changes from run to run. With
feedback fixed at 20.0 Hz the healthy spread of the shoulder `fric` feature is 0.144 N·m. At 17.3 Hz it is
0.007 N·m (40 healthy runs each).

We tried jittered sampling: each feedback interval drawn uniformly from (1 ± 0.5) / rate, with the whole study
re-fitted under that condition. The option is `SensorSpec(jitter=0.5)`, off by default.

| RoArm-M3 | fixed rate | jittered ±50% |
|---|---|---|
| false alarms (2000 held-out) | 4.7% | 4.8% |
| healthy `fric` std, shoulder / base (N·m) | 0.0178 / 0.0057 | 0.0162 / 0.0053 |
| friction ×3 on shoulder, detected | 58% | 83% |
| friction ×2 on base, detected | 8% | 25% |
| friction, all 20 cells | 90/240 | 103/240 |
| all single-fault test runs detected | 649/1068 | 669/1068 |

![Jitter](docs/figures/jitter.png)

*Figure 8. Healthy spread of sweep friction and base/shoulder friction detection, fixed vs jittered feedback
times.*

The honest reading is a small improvement, not a fix:

- The shoulder still does not reach 90% at ×3.
- The per-cell gains are within 12-run noise. Friction overall rose from 37.5% to 42.9% of runs.
- The healthy spread barely changes over the plant's 11–20 Hz range (−9% on the shoulder).

A controlled check explains why. With feedback fixed at exactly 20.0 Hz, jitter cuts the shoulder spread from
0.144 to 0.014 N·m (base 0.033 → 0.004; 40 healthy runs each, `scripts/diagnostics.py` (f)). That is close to the
17.3 Hz level with jitter (0.014). So jitter removes the aliasing when the rates are commensurate. Under the
plant's random 11–20 Hz rates, few runs are close enough to commensurate for this to matter, and the remaining
shoulder spread comes from elsewhere, most likely the step response under the arm's inertia.

The larger lever found earlier is the sweep speed: halving it from 20% to 10% of the speed limit cut the shoulder
spread 0.146 → 0.028 N·m. For hardware: log feedback at a rate that is not a sub-multiple of the command rate,
or stream finer commands during sweeps.

## 5. Limitations

- **Simulation only.** No real arm has been diagnosed. The plant is a perturbed copy of the twin's MJCF:
  - The same kinematics, link geometry and MuJoCo contact-free dynamics.
  - Its noise, rate, latency, friction, backlash and gain-loss models are assumptions, not measurements.
  - Real arms add effects the plant lacks:
    - Cable forces.
    - Link and gear compliance.
    - Temperature drift of friction and servo gain.
    - Firmware filtering and deadbands.
    - Load readings that are nonlinear in torque, or that saturate.
    - Model geometry errors larger than ±5% mass.

  Any of these widens the healthy spread, which raises minimum detectable magnitudes, or adds structure the
  classifier mistakes for a fault.
- **Gravity handling.** Both plants carry gravity through the servo's position loop, and the load reading
  includes it. On the UR5e the twin does too (Menagerie's model has no gravity compensation), so twin and plant
  sag alike: the settled dwell error is 1.30° (twin) vs 1.25° (plant, seed 0) on shoulder_lift and 0.53° vs 0.59°
  on the elbow (`scripts/diagnostics.py` (g)). A real UR5e controller feeds forward gravity (mjguard 0.5.0's
  `gravity_compensation`) and would not sag. Its reported torque is the same sum, so the load features should
  carry over, but the position features would see a different healthy baseline. On the RoArm-M3 the twin uses
  gravity compensation (shoulder 0.02°) and the plant does not (1.75°); the baseline learns that offset.
- **UR5e friction** results depend on the assumed nominal friction (1% of the force limit).
- **Unobservable faults.** Zero offsets on vertical-axis joints, and on wrists at this load noise, cannot be seen
  by a gravity-based test. A different excitation (an external reference, or a camera) would be needed.
- **Classifier scope.** It is trained on simulated single faults of the same plant family it is tested on
  (different seeds), and names one fault even when there are two. On hardware it needs re-training on that arm's
  data, or at least re-validation. Drifting faults and slow wear were not simulated.
- **Load units** of real servos are unknown. The calibration fits them from gravity. Joints with no gravity
  variation assume per-mille of the force limit.
- **Statistics.** Cell detection rates rest on 12 runs (95% CI for 12/12: 76–100%). Minimum detectable magnitudes
  are grid values, not interpolated thresholds.
- **False-alarm rate** is a property of the healthy population. On real hardware it must be re-measured on that
  arm's own runs that did not fit the baseline, and it will drift with temperature and wear.

## 6. Reproducibility

Environment of these runs:

- Python 3.12, mujoco 4.0.1, numpy 2.5.5, mjguard 0.5.0 (`uv.lock`).
- An Apple M5 Pro laptop, 14 worker processes, shared with other jobs (load average up to about 200), so the
  wall times are upper bounds.

    uv sync --locked
    uv run python scripts/run_study.py --robot roarm_m3                          # 6310 runs, 8.8 min
    uv run python scripts/run_study.py --robot ur5e                              # 6840 runs, 21.7 min
    uv run python scripts/run_study.py --robot roarm_m3 --jitter 0.5 --no-extra  # 5158 runs, 9.9 min
    uv run python scripts/report_tables.py > out/study/tables.md                 # every table in Section 4
    uv run python scripts/figures.py                                             # docs/figures/*.png
    uv run python scripts/run_stage2.py --robot roarm_m3 --design v2             # earlier study (docs/stage2_notes.md)
    uv run python scripts/run_stage2.py --robot ur5e --design v2
    uv run python scripts/diagnostics.py                                         # side measurements (a)-(g), ~4 min
    bash scripts/demo.sh                                                         # CLI end to end, 6.1 min

Every run is seeded (Section 3). The per-run feature caches (`out/study/*/features.json`, 10–16 MB) are not
tracked. Summaries, raw scores for the ROC (`scores.json`) and figures are. `--analyse-only` re-runs the
analysis from a cache. The first UR5e run downloads MuJoCo Menagerie through `robot_descriptions`.

## Appendix: CLI demo

`bash scripts/demo.sh` fits each baseline from 60 + 60 synthetic healthy runs. The threshold rank with 60 runs is
the 58th score, so the effective rate is about 5% but loosely estimated. The classifier uses 4 runs per fault
cell. The demo then checks one healthy and five faulty episodes with fresh seeds (900001–900006). These are
single, clearly visible faults; Section 4 is the measure of performance.

| robot | episode | result |
|---|---|---|
| RoArm-M3 | healthy | OK, score 1.5 (threshold 3.9) |
| RoArm-M3 | payload 0.1 kg | attention 37.2; payload at tool point, ~0.104 kg |
| RoArm-M3 | friction ×3 wrist_pitch | attention 8.7; friction on wrist_pitch, ~×2.92 |
| RoArm-M3 | zero offset 2° shoulder | attention 14.1; zero offset on shoulder, ~1.94° |
| RoArm-M3 | backlash 0.5° elbow | attention 16.3; backlash on elbow, ~0.568° |
| RoArm-M3 | gain ×0.6 base | attention 46.9; gain on base, ~×0.597 |
| UR5e | healthy | OK, score 2.2 (threshold 3.4) |
| UR5e | payload 0.5 kg | attention 15.3; payload at tool point, ~0.468 kg |
| UR5e | friction ×3 elbow_joint | attention 17.0; friction on elbow_joint, ~×3 (clamped at the top of the training range) |
| UR5e | zero offset 2° shoulder_lift_joint | attention 13.3; zero offset on shoulder_lift_joint, ~2.25° |
| UR5e | backlash 0.5° wrist_1_joint | attention 17.1; backlash on wrist_1_joint, ~0.496° |
| UR5e | gain ×0.6 shoulder_pan_joint | attention 32.8; gain on shoulder_pan_joint, ~×0.597 |
