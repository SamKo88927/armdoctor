#!/usr/bin/env bash
# End-to-end CLI demo on two robots, simulation only: generate the self-test (checked by mjguard), fit a baseline
# and classifier on synthetic healthy/faulty runs, then check one healthy and five faulty synthetic episodes.
#   bash scripts/demo.sh            -> out/demo/<robot>/{selftest,baseline}.json, episodes, report_*.{json,html}
set -euo pipefail
cd "$(dirname "$0")/.."
AD="uv run armdoctor"

run() {
  local robot=$1; shift
  local d=out/demo/$robot
  mkdir -p "$d"
  $AD selftest --robot "$robot" -o "$d/selftest.json"
  $AD baseline --robot "$robot" --selftest "$d/selftest.json" --simulate 60 --classifier --per-cell 4 \
    -o "$d/baseline.json"
  local seed=900000
  for fault in healthy "$@"; do
    seed=$((seed + 1))
    local name=${fault//:/_}
    if [ "$fault" = healthy ]; then
      $AD simulate --robot "$robot" --selftest "$d/selftest.json" --seed $seed -o "$d/ep_$name.json"
    else
      $AD simulate --robot "$robot" --selftest "$d/selftest.json" --seed $seed --fault "$fault" -o "$d/ep_$name.json"
    fi
    echo "--- $robot $fault"
    $AD check "$d/ep_$name.json" --robot "$robot" --baseline "$d/baseline.json" -o "$d/report_$name"
  done
}

run roarm_m3 payload:tcp:0.1 friction:wrist_pitch:3 zero_offset:shoulder:2 backlash:elbow:0.5 gain:base:0.6
run ur5e payload:tcp:0.5 friction:elbow_joint:3 zero_offset:shoulder_lift_joint:2 backlash:wrist_1_joint:0.5 \
  gain:shoulder_pan_joint:0.6
