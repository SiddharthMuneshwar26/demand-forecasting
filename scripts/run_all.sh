#!/usr/bin/env bash
# Full end-to-end run used to produce every number in RESULTS.md (Git Bash on Windows).
set -euo pipefail
CLI=.venv/Scripts/demand-forecast.exe
mkdir -p logs
for step in prepare tune backtest train forecast "forecast --inject-dq-failure" monitor retrain; do
  echo "=== $step ===" | tee -a logs/run_all.log
  start=$(date +%s)
  $CLI $step 2>&1 | grep -vE "cmdstanpy|^\s*$" >> logs/run_all.log
  echo "--- $step took $(( $(date +%s) - start ))s" | tee -a logs/run_all.log
done
