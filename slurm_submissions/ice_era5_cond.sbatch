#!/bin/bash -x
# xp_07: ice + ERA5 (+ ssrd, strd) from scratch with a STRONGER FORCING PATH:
#   A. forcing_reinjection.train_encoder: True  (the encoder learns ERA5 as a forcing, at every step)
#   B. forcing_reinjection.conditioning: per-token AdaLN in every forecast block
#      (model/forcing_injection.py ForcingConditioner, model/engines.py ForecastingEngine dim_aux)
# Both come from the overlay config ../WeatherGenerator-configs/config/forcing_conditioning.yml,
# given after the train config in the same list: --config train.yml forcing_conditioning.yml.
# Short recipe (JUPITER instabilities): S1 8 mini-epochs (2-day rollouts), S2 3 (7-day rollouts).
# Phases: s1 | s2 | post (inference on the 32 dates + FastEval vs rad c2 and base c2 + 90-day rollouts)
# Submit from a LOGIN node: bash slurm_submissions/submit_ice_era5_cond.sh   (SMOKE=1 first)
# JUPITER (SLURM) or CASSANDRA (LSF, through slurm_submissions/lsf/run_sbatch.sh): see the submit script.
# Logs: /e/scratch/weatherai/shared_work/logs/ice_era5_cond/<jobname>_<jobid>.out|.err
# Do not edit the code or the configs used here while the jobs run (no snapshot).
#SBATCH --job-name=ice_era5_cond
#SBATCH --account=e-ext-2025e01-128
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00

set -euo pipefail
PHASE=${PHASE:?PHASE = s1 | s2 | post | long}
WG=${WG:-/e/project1/weatherai/beauchamp1/WeatherGenerator}
CFG=../WeatherGenerator-configs/config
WD=${WD:-/e/scratch/weatherai/shared_work}   # CASSANDRA: set by submit_ice_era5_cond.sh
# STREAMS_DIR: ice_era5_rad (default) | ice_era5_rad_n40 (ERA5 north of 40N, xp_08) | ice_era5_rad_n40_dd (+ degree days, xp_09)
STREAMS=(streams_directory="$WG/../WeatherGenerator-configs/config/streams/${STREAMS_DIR:-ice_era5_rad}/")
# overlay given in the SAME --config list (a second --config flag replaces the first one)
# COND_CFG: forcing_conditioning.yml (A + B, default) | forcing_conditioning_A.yml (A only)
COND=("$CFG/${COND_CFG:-forcing_conditioning.yml}")   # DDP static graph (also kept in the run config)
NOFSDP=(with_fsdp=False)   # inference of the DDP-trained model
# TRAIN_S1_CFG: train config of S1 (default train_ice_era5_scratch.yml; one-step: train_ice_era5_onestep.yml)
# TRAIN_S2_CFG: train config of S2 (default train_ice_era5_long.yml; xp_12: train_ice_era5_drollout.yml)
# INF_EXTRA_CFG: extra inference config, e.g. data_rollout.yml (xp_11: feed the predictions back)
INF_CFG=("$CFG/inference_ice_era5.yml")
[[ -n "${INF_EXTRA_CFG:-}" ]] && INF_CFG+=("$CFG/$INF_EXTRA_CFG")
S1_ID=${S1_ID:-ice_era5_cond_s1};  S1_EPOCHS=${S1_EPOCHS:-8}    # short recipe
S2_ID=${S2_ID:-ice_era5_cond_s2};  S2_EPOCHS=${S2_EPOCHS:-3}    # short recipe
INF_ID=${INF_ID:-inf_ice_era5_cond}
# same 32 start dates of 2023 as the base inference (no shuffling)
SAME_DATES=(test_config.shuffle=False test_config.samples_per_mini_epoch=32 test_config.output.num_samples=32)
# SMOKE=1 (submit_ice_era5_cond.sh): a few samples only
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
long_rollouts() {  # 90-day rollouts of $S2_ID, one GPU, one start after the other
  for start in ${LONG_STARTS:-2023-05-01 2023-09-01}; do   # 90-day rollouts, one GPU, one after the other
      end=$(date -d "$start + 100 days" +%Y-%m-%d); rid="${INF_ID}_long${LONG_TAG:-}_${start//-/}"
      rm -rf "${WD:?}/results/$rid"
      CUDA_VISIBLE_DEVICES=0 LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 MASTER_PORT=$((MASTER_PORT + 1)) \
        uv run --offline inference --from-run-id "$S2_ID" --mini-epoch "$S2_EPOCHS" --run-id "$rid" \
        --config "${INF_CFG[@]}" \
        --options test_config.start_date="${start}T00:00" test_config.end_date="${end}T00:00" \
                  test_config.shuffle=False test_config.samples_per_mini_epoch=1 \
                  test_config.output.num_samples=1 test_config.forecast.num_steps="${LONG_STEPS:-90}" \
                  data_loading.num_workers=1 "${STREAMS[@]}" "${NOFSDP[@]}" \
        && uv run --offline python scripts/plot_seaice.py "$WD"/results/"$rid"/validation_chkpt*_rank0000.zip \
             --samples 0 --vars aice hi --days 1 15 30 60 90 --animate --anim-format gif --timeseries \
             --label "$rid" --out-dir "$WD/results/$rid/figs_seaice" \
        && echo ">> $rid: done" || echo ">> $rid: FAILED"
  done
}
# LONG_TAG: suffix of the rollout run ids (e.g. _t2p5 for a perturbed-forcing run, xp_10)
plots() {  # plots <inference run id>: maps days 1/4/7, extent series, GIF animations
  uv run --offline python scripts/plot_seaice.py "$WD"/results/"$1"/validation_chkpt*_rank*.zip \
    --samples 0 1 --vars aice hi --days 1 4 7 --animate --anim-format gif --timeseries \
    --label "$1" --out-dir "$WD/results/$1/figs_seaice" || echo ">> plots failed (inference outputs kept)"
}
echo "phase=$PHASE node=$SLURM_JOB_NODELIST tasks=$SLURM_NTASKS commit=$(git rev-parse --short HEAD)"

case "$PHASE" in
  s1)  # from scratch, 2-day rollouts, streams with ssrd / strd, A + B
    run uv run --offline train --run-id "$S1_ID" --config "$CFG/${TRAIN_S1_CFG:-train_ice_era5_scratch.yml}" "${COND[@]}" \
      --options training_config.num_mini_epochs="$S1_EPOCHS" "${STREAMS[@]}" ${SMOKE_OPTS[@]+"${SMOKE_OPTS[@]}"}
    ;;
  s2)  # 7-day rollouts, from S1 chkpt S1_EPOCHS (the final S1 checkpoint)
    run uv run --offline train_continue --from-run-id "$S1_ID" --mini-epoch "$S1_EPOCHS" --run-id "$S2_ID" \
      --config "$CFG/${TRAIN_S2_CFG:-train_ice_era5_long.yml}" "${COND[@]}" \
      --options training_config.num_mini_epochs="$S2_EPOCHS" "${STREAMS[@]}" ${SMOKE_OPTS[@]+"${SMOKE_OPTS[@]}"}
    ;;
  post)  # inference (32 dates) + FastEval vs rad c2 and base c2 + 90-day rollouts, in one job
    rm -rf "${WD:?}/results/$INF_ID"
    run uv run --offline inference --from-run-id "$S2_ID" --mini-epoch "$S2_EPOCHS" --run-id "$INF_ID" \
      --config "${INF_CFG[@]}" --options "${SAME_DATES[@]}" "${STREAMS[@]}" "${NOFSDP[@]}"
    plots "$INF_ID"
    mkdir -p config/evaluate
    EV="config/evaluate/eval_${INF_ID}_vs_rad_base.yml"
    # EVAL_REFS: reference inferences "run_id=label;..." (each one only if present in $WD/results)
    EVAL_REFS=${EVAL_REFS:-"inf_ice_era5_rad_c2=ice + ERA5 + ssrd/strd (xp_06, S2 chkpt 2);inf_ice_era5_base_c2=ice + ERA5 base (S2 chkpt 2);inf_ice_era5_condA=ice + ERA5 + ssrd/strd, train_encoder only (xp_07 A)"}
    uv run --offline python - "$CFG/evaluate/eval_ice_era5.yml" "$EV" "$WD" "$INF_ID" "$EVAL_REFS" <<'PY'
import os, sys, yaml
tpl, out, wd, cond, refs = sys.argv[1:]
txt = open(tpl).read()
def cfg(rid): return yaml.safe_load(txt.replace("__RUN__", rid).replace("__WD__", wd))
c = cfg(cond)
c["run_ids"][cond]["label"] = "ice + ERA5 + ssrd/strd, " + os.environ.get("XP07_LABEL", "train_encoder + AdaLN forcing (xp_07)")
for ref in filter(None, refs.split(";")):
    rid, lab = ref.split("=", 1)
    if rid != cond and os.path.isdir(f"{wd}/results/{rid}"):
        c["run_ids"][rid] = cfg(rid)["run_ids"][rid]
        c["run_ids"][rid]["label"] = lab
yaml.safe_dump(c, open(out, "w"), sort_keys=False)
print("eval config:", out, list(c["run_ids"]))
PY
    uv run --offline evaluate --config "$EV" || echo ">> eval failed"
    long_rollouts
    echo ">> compare with inf_ice_era5_{rad_c2,base_c2,condA}_long_* (xp_06, xp_07)"
    ;;
  long)  # 90-day rollouts only (e.g. forcing sensitivity: STREAMS_DIR with `perturb`, LONG_TAG)
    long_rollouts
    ;;
  *) echo "unknown PHASE=$PHASE"; exit 2 ;;
esac
