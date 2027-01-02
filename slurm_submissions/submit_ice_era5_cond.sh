#!/usr/bin/env bash
# xp_07: ice + ERA5 + ssrd/strd from scratch, train_encoder + AdaLN forcing conditioning.
# From a LOGIN node, at the root of WeatherGenerator:
#   SMOKE=1 bash slurm_submissions/submit_ice_era5_cond.sh   # S1 smoke, then S2 smoke (memory of the
#                                                             # 7-step rollouts with encoder gradients)
#   bash slurm_submissions/submit_ice_era5_cond.sh            # s1 -> s2 -> post
#   PHASES="s2 post" bash slurm_submissions/submit_ice_era5_cond.sh   # resume the chain
# Options (environment): S1_EPOCHS=8 S2_EPOCHS=3, ACCOUNT, PHASES.
# Machine: SITE=jupiter (SLURM, default) | cassandra (LSF; detected from the host name). On CASSANDRA:
#   PROJECT=0732 (bsub -P), QUEUE=g_long (24 h; g_medium 6 h), NGPUS=4 (12 cores, 150 GB each),
#   WD=$WORK/shared_work; fewer GPUs start sooner (e.g. NGPUS=2 SMOKE=1);
#   LSF_EXTRA: extra bsub options (LSF_EXTRA="-m n181-ibc": run on that host only);
#   the job script runs through slurm_submissions/lsf/run_sbatch.sh (one process per GPU).
# sbatch --dependency crashed on JUPITER (2026-11-26, runbook §7): if a job id comes back empty,
# the chain stops here and prints the command to submit the next phase by hand when the previous
# one has finished.
set -uo pipefail
# VARIANT=AB (default: train_encoder + AdaLN conditioning) | A (train_encoder only, forcing_conditioning_A.yml)
#   | A40 (A, ERA5 north of 40N, xp_08) | A40dd (A40 + degree-day stream DD, xp_09)
#   | OS (xp_11: A40dd inputs, ONE-STEP training S1 only, inferences with the data-space rollout,
#     INF_EXTRA_CFG=data_rollout.yml; INF_EXTRA_CFG="" PHASES=long LONG_TAG=_latent: latent rollout)
#   | OSK (xp_12: S2 only = fine-tuning of ice_era5_os1_s1 chkpt 11 with the data-space rollout in
#     training, train_ice_era5_drollout.yml, then post with the data-space rollout):
# run ids ice_era5_<tag>_s1/_s2, inf_ice_era5_<tag> (tag cond, condA, condA40, condA40dd); logs in logs/ice_era5_<tag>
VARIANT=${VARIANT:-AB}
case "$VARIANT" in
  AB) TAG=cond; export COND_CFG=forcing_conditioning.yml XP07_LABEL="train_encoder + AdaLN forcing (xp_07)" ;;
  A)  TAG=condA; export COND_CFG=forcing_conditioning_A.yml XP07_LABEL="train_encoder only (xp_07 A)" ;;
  A40) TAG=condA40; export COND_CFG=forcing_conditioning_A.yml STREAMS_DIR=${STREAMS_DIR:-ice_era5_rad_n40} \
         XP07_LABEL="train_encoder only, ERA5 north of 40N (xp_08)" ;;
  A40dd) TAG=condA40dd; export COND_CFG=forcing_conditioning_A_dd.yml STREAMS_DIR=${STREAMS_DIR:-ice_era5_rad_n40_dd} \
         XP07_LABEL="train_encoder only, ERA5 north of 40N + degree days (xp_09)" ;;
  OS) TAG=os1; export COND_CFG=forcing_conditioning_A_dd.yml STREAMS_DIR=${STREAMS_DIR:-ice_era5_rad_n40_dd} \
         TRAIN_S1_CFG=train_ice_era5_onestep.yml INF_EXTRA_CFG=${INF_EXTRA_CFG-data_rollout.yml} \
         XP07_LABEL="one-step training, data-space rollout (xp_11)"
      export S1_EPOCHS=${S1_EPOCHS:-11}; PHASES=${PHASES:-"s1 post"}
      export S2_ID=${S2_ID:-ice_era5_${TAG}_s1} S2_EPOCHS=${S2_EPOCHS:-$S1_EPOCHS} ;;
  OSK) TAG=os1k; export COND_CFG=forcing_conditioning_A_dd.yml STREAMS_DIR=${STREAMS_DIR:-ice_era5_rad_n40_dd} \
         TRAIN_S2_CFG=train_ice_era5_drollout.yml INF_EXTRA_CFG=${INF_EXTRA_CFG-data_rollout.yml} \
         XP07_LABEL="one-step + K-step data-rollout fine-tuning (xp_12)"
      # S2 = fine-tuning of the one-step model (xp_11a) with the data-space rollout in training
      export S1_ID=${S1_ID:-ice_era5_os1_s1} S1_EPOCHS=${S1_EPOCHS:-11}; PHASES=${PHASES:-"s2 post"} ;;
  *) echo "unknown VARIANT=$VARIANT (AB | A | A40 | A40dd | OS | OSK)"; exit 1 ;;
esac
export S1_ID=${S1_ID:-ice_era5_${TAG}_s1} S2_ID=${S2_ID:-ice_era5_${TAG}_s2} INF_ID=${INF_ID:-inf_ice_era5_${TAG}}
HERE=$(cd "$(dirname "$0")" && pwd -P)   # physical path: ../WeatherGenerator-configs must be the real sibling
if [[ -z "${SITE:-}" ]]; then   # LSF (bsub) without SLURM (sbatch) -> CASSANDRA
  if command -v bsub > /dev/null && ! command -v sbatch > /dev/null; then SITE=cassandra
  elif [[ "$(hostname -f 2> /dev/null || hostname)" == *cassandra* ]]; then SITE=cassandra
  else SITE=jupiter; fi
fi
echo "site: $SITE (force with SITE=jupiter|cassandra)"
case "$SITE" in
  jupiter)
    ACCOUNT=${ACCOUNT:-e-ext-2025e01-128}
    export WD=${WD:-/e/scratch/weatherai/shared_work}
    declare -A TIME=([s1]=12:00:00 [s2]=12:00:00 [post]=03:00:00 [long]=03:00:00) ;;
  cassandra)
    PROJECT=${PROJECT:-0732}; QUEUE=${QUEUE:-g_long}; NGPUS=${NGPUS:-4}
    export WD=${WD:-${WORK:?WORK not set}/shared_work}
    export WG=${WG:-$(cd "$HERE/.." && pwd -P)}
    # g_long allows 24 h: S1 and S2 get more time than on JUPITER (12 h)
    declare -A TIME=([s1]=24:00 [s2]=24:00 [post]=03:00 [long]=03:00) ;;
  *) echo "unknown SITE=$SITE (jupiter | cassandra)"; exit 1 ;;
esac
LOGDIR=${LOGDIR:-$WD/logs/ice_era5_$TAG}
mkdir -p "$LOGDIR"
export SRUN_LOGDIR="$LOGDIR"   # CASSANDRA: live per-task logs lsf_<jobid>_task<i>.log (lsf/run_sbatch.sh)

sb() {  # sb <phase> <time> [job id it waits for] -> prints the job id (empty on failure)
  if [[ "$SITE" == cassandra ]]; then
    local t=$2; [[ "$t" == *:*:* ]] && t=${t%:*}   # LSF -W takes hh:mm (no seconds)
    local dep=(); [[ -n "${3:-}" ]] && dep=(-w "done($3)")
    local ncpu=$((12 * NGPUS))
    ( export PHASE="$1"
      # shellcheck disable=SC2086  # LSF_EXTRA: extra bsub options, e.g. LSF_EXTRA="-m n181-ibc"
      bsub -P "$PROJECT" -q "$QUEUE" -J "ice_${TAG}_$1" -W "$t" -n "$ncpu" -R "span[ptile=$ncpu]" ${LSF_EXTRA:-} \
        -gpu "num=$NGPUS:j_exclusive=yes" -M $((150 * NGPUS))G -o "$LOGDIR/ice_${TAG}_$1_%J.out" -e "$LOGDIR/ice_${TAG}_$1_%J.err" \
        "${dep[@]}" bash "$HERE/lsf/run_sbatch.sh" "$HERE/ice_era5_cond.sbatch" 2>&1 ) \
      | sed -n 's/^Job <\([0-9]*\)> is submitted.*/\1/p'
  else
    local dep=(); [[ -n "${3:-}" ]] && dep=(--dependency="afterok:$3")
    sbatch --parsable -A "$ACCOUNT" -J "ice_${TAG}_$1" -t "$2" -o "$LOGDIR/%x_%j.out" -e "$LOGDIR/%x_%j.err" \
      "${dep[@]}" --export=ALL,PHASE="$1" "$HERE/ice_era5_cond.sbatch" 2>/dev/null | grep -E '^[0-9]+$'
  fi
}

if [[ "${SMOKE:-0}" == "1" ]]; then
  export SMOKE=1 S1_ID=ice_era5_${TAG}_smoke S1_EPOCHS=1 S2_ID=ice_era5_${TAG}_smoke_s2 S2_EPOCHS=1
  [[ "$SITE" == cassandra ]] && QUEUE=${QUEUE_SMOKE:-g_short}   # 30 min max, highest GPU priority
  T=00:45:00; [[ "$SITE" == cassandra ]] && T=00:30:00
  if [[ "$VARIANT" == OSK ]]; then   # fine-tuning smoke: S2 from the real one-step model
    export S1_ID=ice_era5_os1_s1 S1_EPOCHS=11
    j1=$(sb s2 $T)
    [[ -z "$j1" ]] && { echo "submission failed for the S2 smoke"; exit 1; }
    export S2_ID=ice_era5_${TAG}_smoke_s2 S2_EPOCHS=1 LONG_STEPS=10 LONG_STARTS=2023-05-01 LONG_TAG=_smoke
    j2=$(sb long $T "$j1")
    echo "smoke: S2 job $j1, rollout job ${j2:-<not submitted>}; runs $S2_ID; logs $LOGDIR"
    exit 0
  fi
  j1=$(sb s1 $T)
  [[ -z "$j1" ]] && { echo "sbatch failed for the S1 smoke"; exit 1; }
  if [[ "$VARIANT" == OS ]]; then   # one-step: S1 smoke, then a short data-space rollout
    export S2_ID=$S1_ID S2_EPOCHS=1 LONG_STEPS=10 LONG_STARTS=2023-05-01 LONG_TAG=_smoke
    j2=$(sb long $T "$j1")
  else
    j2=$(sb s2 $T "$j1")
  fi
  echo "smoke: S1 job $j1, S2 job ${j2:-<not submitted: submit after $j1 with PHASES=s2 and the same SMOKE variables>}"
  echo "site $SITE, variant $VARIANT ($COND_CFG), runs $S1_ID $S2_ID $INF_ID, logs $LOGDIR"
  echo "check: grep -E 'Forcing (re-injection|conditioning)|Forcing conditioning code|LossPhysical|s/sec|out of memory' $LOGDIR/ice_${TAG}_s*_*.out"
  exit 0
fi

echo "variant $VARIANT ($COND_CFG): $S1_ID -> $S2_ID -> $INF_ID, logs $LOGDIR"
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
echo "follow: squeue -u \$USER ; tail -f $LOGDIR/ice_${TAG}_s1_<jobid>.out"
