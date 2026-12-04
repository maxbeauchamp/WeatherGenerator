#!/usr/bin/env bash
# xp_07: ice + ERA5 + ssrd/strd from scratch, train_encoder + AdaLN forcing conditioning.
# From a LOGIN node, at the root of WeatherGenerator:
#   SMOKE=1 bash slurm_submissions/submit_ice_era5_cond.sh   # S1 smoke, then S2 smoke (memory of the
#                                                             # 7-step rollouts with encoder gradients)
#   bash slurm_submissions/submit_ice_era5_cond.sh            # s1 -> s2 -> post
#   PHASES="s2 post" bash slurm_submissions/submit_ice_era5_cond.sh   # resume the chain
# Options (environment): S1_EPOCHS=8 S2_EPOCHS=3, ACCOUNT, PHASES.
# sbatch --dependency crashed on JUPITER (2026-11-26, runbook §7): if a job id comes back empty,
# the chain stops here and prints the command to submit the next phase by hand when the previous
# one has finished.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ACCOUNT=${ACCOUNT:-e-ext-2025e01-128}
LOGDIR=${LOGDIR:-/e/scratch/weatherai/shared_work/logs/ice_era5_cond}
mkdir -p "$LOGDIR"
declare -A TIME=([s1]=12:00:00 [s2]=12:00:00 [post]=03:00:00)

sb() {  # sb <phase> <time> [afterok job id] -> prints the job id (empty on failure)
  local dep=(); [[ -n "${3:-}" ]] && dep=(--dependency="afterok:$3")
  sbatch --parsable -A "$ACCOUNT" -J "ice_cond_$1" -t "$2" -o "$LOGDIR/%x_%j.out" -e "$LOGDIR/%x_%j.err" \
    "${dep[@]}" --export=ALL,PHASE="$1" "$HERE/ice_era5_cond.sbatch" 2>/dev/null | grep -E '^[0-9]+$'
}

if [[ "${SMOKE:-0}" == "1" ]]; then
  export SMOKE=1 S1_ID=ice_era5_cond_smoke S1_EPOCHS=1 S2_ID=ice_era5_cond_smoke_s2 S2_EPOCHS=1
  j1=$(sb s1 00:45:00)
  [[ -z "$j1" ]] && { echo "sbatch failed for the S1 smoke"; exit 1; }
  j2=$(sb s2 00:45:00 "$j1")
  echo "smoke: S1 job $j1, S2 job ${j2:-<not submitted: submit after $j1 with PHASES=s2 and the same SMOKE variables>}"
  echo "check: grep -E 'Forcing (re-injection|conditioning)|Forcing conditioning code|LossPhysical|s/sec|out of memory' $LOGDIR/ice_cond_s*_*.out"
  exit 0
fi

read -r -a todo <<< "${PHASES:-s1 s2 post}"
prev=""
for i in "${!todo[@]}"; do
  ph=${todo[$i]}
  j=$(sb "$ph" "${TIME[$ph]}" "$prev")
  if [[ -z "$j" ]]; then
    echo "sbatch failed for phase $ph${prev:+ (with a dependency on job $prev)}."
    [[ -n "$prev" ]] && echo "when job $prev has finished: PHASES=\"${todo[*]:$i}\" bash $0"
    exit 1
  fi
  echo "$ph: job $j"
  prev=$j
done
echo "follow: squeue -u \$USER ; tail -f $LOGDIR/ice_cond_s1_<jobid>.out"
