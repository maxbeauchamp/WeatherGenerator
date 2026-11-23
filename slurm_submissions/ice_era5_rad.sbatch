#!/bin/bash -x
# xp_06: ice + ERA5 model WITH surface radiation (ssrd, strd: 8 ERA5 channels), trained FROM SCRATCH
# with the recipe of the base (S1 2-day rollouts, S2 7-day rollouts), WITHOUT the team launcher.
# One node, 4 GH200 GPUs (one task per GPU). Phases chained by submit_ice_era5_rad.sh:
#   s1 -> s2 -> infer (+ maps / GIFs) | eval (after infer, against the base inference)
#   binfer: inference of the base on the same dates, only if it does not exist yet
# Submit from a LOGIN node:  bash slurm_submissions/submit_ice_era5_rad.sh
# Logs: /e/scratch/weatherai/shared_work/logs/ice_era5_rad/<jobname>_<jobid>.out|.err
# Do not edit the code or the configs used here while the jobs run (no snapshot).
#SBATCH --job-name=ice_era5_rad
#SBATCH --account=e-ext-2025e01-128
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00

set -euo pipefail
PHASE=${PHASE:?PHASE = s1 | s2 | infer | binfer | eval}
WG=${WG:-/e/project1/weatherai/beauchamp1/WeatherGenerator}
CFG=../WeatherGenerator-configs/config
WD=/e/scratch/weatherai/shared_work
STREAMS=(streams_directory="$WG/../WeatherGenerator-configs/config/streams/ice_era5_rad/")
S1_ID=${S1_ID:-ice_era5_rad_s1};   S1_EPOCHS=${S1_EPOCHS:-16}   # as the base ice_era5_s1
S2_ID=${S2_ID:-ice_era5_rad_s2};   S2_EPOCHS=${S2_EPOCHS:-6}    # the base ice_era5_s2 is used at chkpt 6
INF_ID=${INF_ID:-inf_ice_era5_rad}
BASE_ID=${BASE_ID:-ice_era5_s2};   BASE_EPOCH=${BASE_EPOCH:-6}
BINF_ID=${BINF_ID:-inf_ice_era5_base}
# same 32 start dates of 2023 as the base inference (no shuffling)
SAME_DATES=(test_config.shuffle=False test_config.samples_per_mini_epoch=32 test_config.output.num_samples=32)
# SMOKE=1 (submit_ice_era5_rad.sh): a few samples only
SMOKE_OPTS=(); [[ "${SMOKE:-0}" == "1" ]] && SMOKE_OPTS=(training_config.samples_per_mini_epoch=64 validation_config.samples_per_mini_epoch=16)

cd "$WG"
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}
if [[ "$SLURM_JOB_NUM_NODES" == "1" ]]; then export MASTER_ADDR=127.0.0.1
else export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1); fi
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
run() {  # one task per GPU (Slurm binds one GPU per task -> it is cuda:0 for the task)
  srun bash -c '
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != *,* ]]; then export LOCAL_RANK=0
    else export LOCAL_RANK=$SLURM_LOCALID; fi
    export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS
    echo "task $SLURM_PROCID: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} LOCAL_RANK=$LOCAL_RANK"
    exec "$@"' _ "$@"
}
plots() {  # plots <inference run id>: maps days 1/4/7, extent series, GIF animations
  uv run --offline python scripts/plot_seaice.py "$WD"/results/"$1"/validation_chkpt*_rank*.zip \
    --samples 0 1 --vars aice hi --days 1 4 7 --animate --anim-format gif --timeseries \
    --label "$1" --out-dir "$WD/results/$1/figs_seaice" || echo ">> plots failed (inference outputs kept)"
}
echo "phase=$PHASE node=$SLURM_JOB_NODELIST tasks=$SLURM_NTASKS"

case "$PHASE" in
  s1)  # from scratch, 2-day rollouts, streams with ssrd / strd
    run uv run --offline train --run-id "$S1_ID" --config "$CFG/train_ice_era5_scratch.yml" \
      --options training_config.num_mini_epochs="$S1_EPOCHS" "${STREAMS[@]}" ${SMOKE_OPTS[@]+"${SMOKE_OPTS[@]}"}
    ;;
  s2)  # 7-day rollouts, from the final S1 model
    run uv run --offline train_continue --from-run-id "$S1_ID" --mini-epoch "$S1_EPOCHS" --run-id "$S2_ID" \
      --config "$CFG/train_ice_era5_long.yml" \
      --options training_config.num_mini_epochs="$S2_EPOCHS" "${STREAMS[@]}"
    ;;
  infer)  # final S2 model, same dates as the base inference
    rm -rf "$WD/results/$INF_ID"
    run uv run --offline inference --from-run-id "$S2_ID" --mini-epoch "$S2_EPOCHS" --run-id "$INF_ID" \
      --config "$CFG/inference_ice_era5.yml" --options "${SAME_DATES[@]}" "${STREAMS[@]}"
    plots "$INF_ID"
    ;;
  binfer)  # base model (its own streams, from its run json), same dates
    rm -rf "$WD/results/$BINF_ID"
    run uv run --offline inference --from-run-id "$BASE_ID" --mini-epoch "$BASE_EPOCH" --run-id "$BINF_ID" \
      --config "$CFG/inference_ice_era5.yml" --options "${SAME_DATES[@]}"
    plots "$BINF_ID"
    ;;
  eval)  # FastEval (single process): with radiation vs base, with persistence
    mkdir -p config/evaluate
    EV="config/evaluate/eval_${INF_ID}_vs_base.yml"
    uv run --offline python - "$CFG/evaluate/eval_ice_era5.yml" "$EV" "$WD" "$INF_ID" "$BINF_ID" <<'PY'
import sys, yaml
tpl, out, wd, rad, base = sys.argv[1:]
txt = open(tpl).read()
def cfg(rid): return yaml.safe_load(txt.replace("__RUN__", rid).replace("__WD__", wd))
c = cfg(rad)
c["run_ids"][rad]["label"] = "ice + ERA5 + ssrd/strd (from scratch)"
c["run_ids"][base] = cfg(base)["run_ids"][base]
c["run_ids"][base]["label"] = "ice + ERA5, base"
yaml.safe_dump(c, open(out, "w"), sort_keys=False)
print("eval config:", out, list(c["run_ids"]))
PY
    uv run --offline evaluate --config "$EV"
    echo ">> scores and figures in $WD/results/$INF_ID/plots/"
    ;;
  *) echo "unknown PHASE=$PHASE"; exit 1 ;;
esac
