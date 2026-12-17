#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
if [[ ${1:-} == recompute ]]; then
  R=$(mktemp -d ./replay.XXXXXX)
  cp *.cpp *.py "$R"/
  cd "$R"
  flags=(-std=c++17 -O3 -ffp-contract=off -fno-fast-math)
  for src in study cast interior repeat native64 thermostat stages stage-repeat precision-test; do
    g++ "${flags[@]}" "$src.cpp" -o "$src"
  done
  ./cast
  ./study check
  ./study forecast > forecast.csv
  ./study target > target.csv
  ./interior forecast > interior.csv
  ./repeat forecast > hold.csv
  ./repeat target > hold-target.csv
  ./native64 forecast > n64-pred.csv
  ./native64 target > n64-out.csv
  ./thermostat >la.csv 2>la-test.log
  ./stages forecast >stagepred.csv
  ./stages target >stageout.csv
  for n in 8 32; do ./stage-repeat forecast "$n" >"sp$n.csv"; done
  for n in 8 32; do ./stage-repeat target "$n" >"st$n.csv"; done
  ./precision-test >prec.csv
  g++ -std=c++17 -O0 -ffp-contract=off audit.cpp -o audit
  ./audit >sample.txt
  ./study bench >time.csv
  ./interior bench >interior-time.csv
else
  R=$(mktemp -d ./analysis.XXXXXX)
  cp *.csv *.py sample.txt "$R"/
  cd "$R"
fi
python3 score.py >summary.txt
python3 extension.py >ext.txt
python3 repeat_score.py >repeat.txt
python3 native_score.py >native.txt
python3 audit.py >audit.log
cat audit.log
echo "New results under $PWD"
