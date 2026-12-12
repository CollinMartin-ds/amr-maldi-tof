#!/usr/bin/env bash
# Runs everything after tuning, one step after the other, for data version v3.
# Start it from the repo root in a NEW terminal (same Python environment):   caffeinate -i bash run_all_v3.sh
# It waits until no `amr.tune` is running, finishes the MLP tuning if it is missing, then runs the rest.
# Every step resumes where it stopped, so the script can be started again after an error or a reboot.
# It does NOT touch the final test set (run `python -m amr.tune --evaluate-test` yourself, once, at the end).
cd "$(dirname "$0")"
export PYTHONPATH=src
LOG=results/v3/run_all_log.txt
mkdir -p results/v3
FAILED=()

step() {   # step "<name>" <command...>: run, log, and carry on even if it fails
  local name="$1"; shift
  echo "=== $(date '+%a %H:%M:%S') START $name: $*" | tee -a "$LOG"
  if "$@" >> "$LOG" 2>&1; then
    echo "=== $(date '+%a %H:%M:%S') DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date '+%a %H:%M:%S') FAILED $name (see $LOG)" | tee -a "$LOG"
    FAILED+=("$name")
  fi
}

echo "=== run_all_v3 started $(date)" | tee -a "$LOG"

# 1. does not depend on tuning, so it runs while tuning finishes
step "shortcut" python -m amr.shortcut --models logreg logreg_tic

# 2. wait until no tuning has been running for 2 minutes (a queued `amr.tune --models mlp` starts within seconds)
quiet=0
while [ $quiet -lt 120 ]; do
  if pgrep -f "amr.tune" > /dev/null; then quiet=0; else quiet=$((quiet + 30)); fi
  sleep 30
done
n_mlp=$(ls results/weis2022_v3/DRIAMS-A/folds/*_mlp_*.json 2>/dev/null | wc -l | tr -d ' ')
if [ "$n_mlp" -lt 15 ]; then
  step "tune (MLP and anything missing)" python -m amr.tune
else
  step "tune summary" python -m amr.tune --summary-only
fi

# 3. RQ (c): the three shifts in parallel, then the shared model under shift
echo "=== $(date '+%a %H:%M:%S') START rqc, 3 shifts in parallel" | tee -a "$LOG"
pids=()
for s in temporal cross_site combined; do
  python -m amr.rqc --quick --shifts "$s" > "results/v3/rqc_${s}_log.txt" 2>&1 &
  pids+=($!)
done
for i in 0 1 2; do
  if wait "${pids[$i]}"; then echo "    rqc shift $i done" | tee -a "$LOG"; else echo "    rqc shift $i FAILED" | tee -a "$LOG"; FAILED+=("rqc shift $i"); fi
done
step "rqc shared model + tables" python -m amr.rqc --quick --shared-only

# 4. RQ (b), peak overlap, calibration
step "rqb" python -m amr.rqb --quick
step "importance" python -m amr.importance
step "calibration" python -m amr.calibration

echo "=== run_all_v3 finished $(date)" | tee -a "$LOG"
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED steps: ${FAILED[*]}" | tee -a "$LOG"; else echo "all steps OK" | tee -a "$LOG"; fi
