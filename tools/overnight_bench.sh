#!/bin/bash
# Linux counterpart of tools/overnight_bench.ps1 (without the A/B jobs), meant to run inside one Slurm job:
# repeats the benchmark suites in rounds until a deadline, one JSON file per suite and round.
# Summarise with: python3 tools/overnight_summary.py <out dir> --md <file>
#
# usage: overnight_bench.sh <bite_bench> <out dir> <deadline, any `date -d` text> [suites]
# The single-thread parts are pinned to the first CPU the job may use.
EXE=$1
OUT=$2
END=$(date -d "$3" +%s) || exit 2
SUITES=${4:-"all mt contracted deriv scf"}
PIN=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}' | cut -d, -f1 | cut -d- -f1)
mkdir -p "$OUT"
LOG=$OUT/driver.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
load() { cut -d' ' -f1-3 /proc/loadavg; }
declare -A est=([all]=60 [mt]=40 [contracted]=30 [deriv]=50 [scf]=30)  # minutes, replaced by measured ones
say "driver on $(hostname): $EXE; until $(date -d @"$END" '+%F %T'); suites: $SUITES"
say "CPUs allowed: $(grep Cpus_allowed_list /proc/self/status | awk '{print $2}'); pin $PIN; node load $(load)"
round=0
while :; do
  round=$((round + 1))
  ran=0
  for s in $SUITES; do
    left=$((END - $(date +%s)))
    if ((left < ${est[$s]:-30} * 69)); then  # 69 s = 1.15 x one minute
      say "round $round $s: skipped, $((left / 60)) min left, needs about ${est[$s]:-30}"
      continue
    fi
    t0=$(date +%s)
    f=$(printf '%s/%s-r%02d' "$OUT" "$s" "$round")
    timeout "$left" "$EXE" --suite "$s" --json "$f.json" --pin "$PIN" > "$f.log" 2> "$f.log.err"
    rc=$?
    if ((rc == 124)); then
      rm -f "$f.json"
      say "round $round $s: KILLED at the deadline (partial result removed)"
      break 2
    fi
    est[$s]=$((($(date +%s) - t0 + 59) / 60))
    ran=1
    say "round $round $s: exit $rc, ${est[$s]} min, node load $(load)"
  done
  ((ran)) || break
done
say "finished after $((round - 1)) rounds"
date > "$OUT/DONE"
