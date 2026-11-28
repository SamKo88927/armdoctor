### Headline

| | RoArm-M3 | UR5e |
|---|---|---|
| self-test duration | 65.9 s | 140.1 s |
| features | 40 | 47 |
| threshold (max abs z), from 1000 healthy runs | 3.46 | 3.40 |
| false alarms, 2000 held-out healthy runs | 4.7% (95% CI 3.9–5.7%) | 5.1% (95% CI 4.2–6.1%) |
| detected, all single-fault test runs | 649/1068 (60.8%) | 850/1272 (66.8%) |
| fault type right, among detected | 96.5% | 92.0% |
| joint right, when the type is right | 98.2% | 97.8% |
| classifier k (2-fold CV on training seeds) | 15 | 9 |
| simulation wall time | 8.8 min on 14 workers | 21.6 min on 14 workers |

### False alarms vs threshold rule and threshold-set size

Mean realised rate on the 2000 held-out healthy runs, and the share of threshold sets giving ≥ 6%, over
2000 resamples of the 1000 threshold runs (with replacement for n = 1000).

| robot | threshold runs | interpolated quantile: mean (5–95%) | ≥ 6% | conformal: mean (5–95%) | ≥ 6% |
|---|---|---|---|---|---|
| RoArm-M3 | 100 | 5.7% (2.9%–10.1%) | 30.4% | 4.8% (2.1%–9.3%) | 18.1% |
| RoArm-M3 | 300 | 4.8% (3.5%–6.5%) | 10.2% | 4.6% (3.5%–6.2%) | 6.1% |
| RoArm-M3 | 1000 | 4.7% (3.9%–5.5%) | 1.3% | 4.6% (3.8%–5.5%) | 0.7% |
| UR5e | 100 | 5.9% (3.2%–9.8%) | 35.3% | 5.1% (2.9%–8.4%) | 21.3% |
| UR5e | 300 | 5.3% (4.2%–7.0%) | 13.9% | 5.1% (3.5%–6.4%) | 8.5% |
| UR5e | 1000 | 5.2% (4.5%–5.9%) | 3.7% | 5.1% (4.5%–5.9%) | 2.6% |

### Minimum detectable magnitude

Smallest grid value from which ≥ 90% of 12 held-out runs are detected at every larger grid value.
'≤' = the smallest value tested; '—' = not reached within the grid.

**RoArm-M3**

| fault | base | shoulder | elbow | wrist_pitch | wrist_roll |
|---|---|---|---|---|---|
| payload (tool point) | ≤ 0.02 kg | | | | |
| zero offset | — | 1° | — | — | — |
| friction | 3× | — | 3× | 3× | 2× |
| gain | 0.8× | ≤ 0.9× | ≤ 0.9× | 0.8× | ≤ 0.9× |
| backlash | ≤ 0.1° | 0.25° | 0.25° | 0.25° | 0.5° |

**UR5e**

| fault | shoulder_pan_joint | shoulder_lift_joint | elbow_joint | wrist_1_joint | wrist_2_joint | wrist_3_joint |
|---|---|---|---|---|---|---|
| payload (tool point) | 0.25 kg | | | | | |
| zero offset | — | 1° | — | — | — | — |
| friction | 2× | 2× | 2× | 2× | 2× | 2× |
| gain | ≤ 0.9× | ≤ 0.9× | ≤ 0.9× | ≤ 0.9× | ≤ 0.9× | ≤ 0.9× |
| backlash | ≤ 0.1° | 0.25° | 0.25° | 0.25° | ≤ 0.1° | 0.25° |

### Magnitude error at magnitudes between the grid values

Held-out off-grid runs. 'labelled right' = detected and given the right type and joint; the errors are
medians over those runs. 'oracle' = the continuous map of the true (type, joint), every run.

| robot | fault | runs | labelled right | grid snap | continuous | continuous, rel. | oracle |
|---|---|---|---|---|---|---|---|
| RoArm-M3 | payload | 36 | 100.0% | 0.025 kg | 0.0034 kg | 4.5% | 0.0034 kg |
| RoArm-M3 | zero offset | 240 | 21.7% | 0.5° | 0.0791° | 6.6% | 0.5° |
| RoArm-M3 | friction | 180 | 32.2% | 0.5× | 0.285× | 25.6% | 0.175× |
| RoArm-M3 | gain | 180 | 100.0% | 0.1× | 0.0188× | 5.2% | 0.0188× |
| RoArm-M3 | backlash | 180 | 87.8% | 0.125° | 0.0458° | 10.4% | 0.0452° |
| UR5e | payload | 36 | 94.4% | 0.125 kg | 0.02 kg | 3.9% | 0.0208 kg |
| UR5e | zero offset | 288 | 15.3% | 0.5° | 0.121° | 9.0% | 0.5° |
| UR5e | friction | 216 | 63.4% | 0.5× | 0.2× | 16.0% | 0.129× |
| UR5e | gain | 216 | 88.0% | 0.1× | 0.0222× | 6.0% | 0.0212× |
| UR5e | backlash | 216 | 90.7% | 0.125° | 0.029° | 6.5% | 0.028° |

On the training grid itself (single-fault test runs), median errors grid snap / continuous:

| robot | payload | zero offset | friction | gain | backlash |
|---|---|---|---|---|---|
| RoArm-M3 | 0 / 0.0027 | 0 / 0.0694 | 0 / 0.0963 | 0 / 0.0075 | 0 / 0.0336 |
| UR5e | 0 / 0.0189 | 0 / 0.0956 | 0 / 0.165 | 0 / 0.0061 | 0 / 0.0178 |

### Two simultaneous faults

| robot | runs | not detected | one named + other in neighbours | one named only | right type, wrong joint | neither |
|---|---|---|---|---|---|---|
| RoArm-M3, all | 336 | 0.0% | 28.3% | 71.7% | 0.0% | 0.0% |
| RoArm-M3, both detectable alone | 284 | 0.0% | 31.7% | 68.3% | 0.0% | 0.0% |
| RoArm-M3, one or both weak alone | 52 | 0.0% | 9.6% | 90.4% | 0.0% | 0.0% |
| UR5e, all | 336 | 0.0% | 10.4% | 88.4% | 0.3% | 0.9% |
| UR5e, both detectable alone | 312 | 0.0% | 11.2% | 87.5% | 0.3% | 1.0% |
| UR5e, one or both weak alone | 24 | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |

Per pair: which fault the classifier named (counts of 24 runs), and in how many runs the other fault
appeared among the k nearest neighbours.

| pair | RoArm-M3: named | other in neighbours | UR5e: named | other in neighbours |
|---|---|---|---|---|
| payload + zero offset | payload 24 | 0 | payload 24 | 0 |
| payload + friction | payload 24 | 0 | payload 24 | 0 |
| payload + gain | payload 13, gain 11 | 17 | gain 24 | 0 |
| payload + backlash | payload 24 | 0 | backlash 14, payload 10 | 6 |
| zero offset + zero offset | zero offset 24 | 0 | zero offset 24 | 0 |
| zero offset + friction | zero offset 23, friction 1 | 8 | friction 22, zero offset 2 | 9 |
| zero offset + gain | gain 24 | 0 | gain 24 | 0 |
| zero offset + backlash | zero offset 11, backlash 13 | 22 | backlash 24 | 0 |
| friction + friction | friction 24 | 9 | friction 24 | 11 |
| friction + gain | gain 24 | 0 | gain 24 | 0 |
| friction + backlash | backlash 20, friction 4 | 8 | backlash 21 | 0 |
| gain + gain | gain 24 | 15 | gain 24 | 1 |
| gain + backlash | gain 24 | 0 | gain 23 | 0 |
| backlash + backlash | backlash 24 | 16 | backlash 24 | 8 |

### Jittered feedback times (RoArm-M3)

| | fixed rate | jittered (±50%) |
|---|---|---|
| false alarms (2000 held-out) | 4.7% (3.9–5.7%) | 4.8% (4.0–5.8%) |
| detected, all single-fault test runs | 649/1068 | 669/1068 |
| base: healthy fric std (N·m) | 0.0057 | 0.0053 |
| shoulder: healthy fric std (N·m) | 0.0178 | 0.0162 |
| elbow: healthy fric std (N·m) | 0.0113 | 0.0113 |
| wrist_pitch: healthy fric std (N·m) | 0.0058 | 0.0054 |
| wrist_roll: healthy fric std (N·m) | 0.0031 | 0.0032 |
| friction ×2 on base: detected | 8.3% | 25.0% |
| friction ×3 on base: detected | 91.7% | 91.7% |
| friction ×2 on shoulder: detected | 0.0% | 8.3% |
| friction ×3 on shoulder: detected | 58.3% | 83.3% |
| friction ×2 on elbow: detected | 25.0% | 16.7% |
| friction ×3 on elbow: detected | 100.0% | 100.0% |
| friction ×2 on wrist_pitch: detected | 75.0% | 91.7% |
| friction ×3 on wrist_pitch: detected | 100.0% | 100.0% |
| friction ×2 on wrist_roll: detected | 100.0% | 100.0% |
| friction ×3 on wrist_roll: detected | 100.0% | 100.0% |
| payload: detected, all cells | 48/48 | 48/48 |
| zero offset: detected, all cells | 80/300 | 84/300 |
| friction: detected, all cells | 90/240 | 103/240 |
| gain: detected, all cells | 235/240 | 238/240 |
| backlash: detected, all cells | 196/240 | 196/240 |

