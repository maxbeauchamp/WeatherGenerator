#!/usr/bin/env bash
# xp_06: ice + ERA5 + surface radiation (ssrd, strd) from scratch, from a LOGIN node:
#   bash slurm_submissions/submit_ice_era5_rad.sh [account]
# Chain: s1 -> s2 -> infer ; eval after infer (and binfer if the base inference had to be made).
# Options (environment): S1_EPOCHS=16 S2_EPOCHS=6 (as the base), SMOKE=1 (one short S1 job: data + start).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ACCOUNT=${1:-e-ext-2025e01-128}
WD=/e/scratch/weatherai/shared_work
LOGDIR=${LOGDIR:-$WD/logs/ice_era5_rad}
BINF_ID=${BINF_ID:-inf_ice_era5_base}
mkdir -p "$LOGDIR"
sb() {  # sb <phase> <time> [dependency]
  local dep=(); [[ -n "${3:-}" ]] && dep=(--dependency="$3")
  sbatch --parsable -A "$ACCOUNT" -J "ice_rad_$1" -t "$2" \
    -o "$LOGDIR/%x_%j.out" -e "$LOGDIR/%x_%j.err" \
    "${dep[@]}" --export=ALL,PHASE="$1" "$HERE/ice_era5_rad.sbatch"
}
if [[ "${SMOKE:-0}" == "1" ]]; then
  # 1 mini-epoch of 64 samples, own run id: checks the 8 ERA5 channels and a finite loss
  j=$(S1_ID=ice_era5_rad_smoke S1_EPOCHS=1 sb s1 00:45:00)
  echo "smoke: job $j (run id ice_era5_rad_smoke). In the log: ERA5 source channels with ssrd, strd; finite loss."
  echo "follow: tail -f $LOGDIR/ice_rad_s1_$j.out"
  exit 0
fi
j1=$(sb s1    12:00:00)
j2=$(sb s2    12:00:00 afterok:$j1)
jf=$(sb infer 01:00:00 afterok:$j2)
dep_eval=afterok:$jf
if ! ls "$WD"/results/"$BINF_ID"/validation_chkpt*_rank0000.zip >/dev/null 2>&1; then
  jb=$(sb binfer 01:00:00)
  dep_eval=afterok:$jf:$jb
  echo "base inference $BINF_ID not found: binfer job $jb"
fi
je=$(sb eval 01:00:00 "$dep_eval")
echo "s1 $j1 -> s2 $j2 -> infer $jf -> eval $je (vs $BINF_ID)"
echo "follow: squeue -u $USER ; tail -f $LOGDIR/ice_rad_s1_$j1.out"
