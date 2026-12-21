#!/bin/bash -x
# Throughput profile of the ice + ERA5 (+ ssrd/strd) training (xp_08): short trainings, one after
# the other, of the xp_07 A recipe (train_ice_era5_scratch.yml + forcing_conditioning_A.yml) with
# cheaper ERA5 streams, logging samples/s (rank 0) and the GPU use (nvidia-smi).
#   base   streams/ice_era5_rad/        ERA5 global, every 6 h (as xp_06 / xp_07)
#   n40    streams/ice_era5_rad_n40/    ERA5 north of 40N only (stream `domain`)
#   n40d   streams/ice_era5_rad_n40d/   ERA5 north of 40N, one time per day (frequency 24 h)
#   n40dw  as n40d with data_loading.num_workers=NW_LOW (fewer loader workers than CPU cores)
# Options (environment): VARIANTS="base n40 n40d n40dw", SAMPLES=384 (per mini-epoch), FSTEPS=2
# (forecast steps: 2 = S1, 7 = S2), NW_LOW=10.
# CASSANDRA (from the WeatherGenerator root, on a login node):
#   bsub -P 0732 -q g_medium -J ice_prof -W 03:00 -n 24 -R "span[ptile=24]" -m n181-ibc \
#     -gpu "num=2:j_exclusive=yes" -M 300G -o $WORK/shared_work/logs/prof/prof_%J.out \
#     -e $WORK/shared_work/logs/prof/prof_%J.err \
#     env WD=$WORK/shared_work WG=$PWD SRUN_LOGDIR=$WORK/shared_work/logs/prof \
#     bash slurm_submissions/lsf/run_sbatch.sh slurm_submissions/profile_ice_era5.sbatch
# JUPITER: sbatch slurm_submissions/profile_ice_era5.sbatch
# Result: $WD/logs/prof/profile_<jobid>.txt (one line per variant).
#SBATCH --job-name=ice_prof
#SBATCH --account=e-ext-2025e01-128
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00

set -uo pipefail
WG=${WG:-/e/project1/weatherai/beauchamp1/WeatherGenerator}
WD=${WD:-/e/scratch/weatherai/shared_work}
CFG=../WeatherGenerator-configs/config
SD="$WG/../WeatherGenerator-configs/config/streams"
VARIANTS=${VARIANTS:-base n40 n40d n40dw}
SAMPLES=${SAMPLES:-384}; FSTEPS=${FSTEPS:-2}; NW_LOW=${NW_LOW:-10}
OUT="$WD/logs/prof"; mkdir -p "$OUT"
RES="$OUT/profile_${SLURM_JOB_ID}.txt"

cd "$WG"
if [[ "$SLURM_JOB_NUM_NODES" == "1" ]]; then export MASTER_ADDR=127.0.0.1
else export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1); fi
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
run() {  # one task per GPU, as in ice_era5_cond.sbatch
  srun bash -c '
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != *,* ]]; then export LOCAL_RANK=0
    else export LOCAL_RANK=$SLURM_LOCALID; fi
    export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS
    exec "$@"' _ "$@"
}
echo "profile: node=$SLURM_JOB_NODELIST tasks=$SLURM_NTASKS cpus/task=${SLURM_CPUS_PER_TASK:-?}" \
  "commit=$(git rev-parse --short HEAD) samples=$SAMPLES fsteps=$FSTEPS" | tee "$RES"
printf "%-6s %10s %10s %8s %8s %8s\n" variant "s/sec/gpu" "s/sec_all" "gpu%" "gpu_GB" "wall_s" | tee -a "$RES"

for v in $VARIANTS; do
  case "$v" in
    base)  streams=ice_era5_rad;      extra=() ;;
    n40)   streams=ice_era5_rad_n40;  extra=() ;;
    n40d)  streams=ice_era5_rad_n40d; extra=() ;;
    n40dw) streams=ice_era5_rad_n40d; extra=(data_loading.num_workers="$NW_LOW") ;;
    *) echo "unknown variant $v"; continue ;;
  esac
  rid="prof_${v}_${SLURM_JOB_ID}"; log="$OUT/${rid}.log"; smi="$OUT/${rid}_smi.csv"
  nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 > "$smi" &
  smi_pid=$!
  t0=$SECONDS
  run uv run --offline train --run-id "$rid" \
    --config "$CFG/train_ice_era5_scratch.yml" "$CFG/forcing_conditioning_A.yml" \
    --options training_config.num_mini_epochs=1 training_config.samples_per_mini_epoch="$SAMPLES" \
    validation_config.samples_per_mini_epoch=8 training_config.forecast.num_steps="$FSTEPS" \
    streams_directory="$SD/$streams/" ${extra[@]+"${extra[@]}"} > "$log" 2>&1
  rc=$?; wall=$((SECONDS - t0))
  kill "$smi_pid" 2>/dev/null
  # samples/s of rank 0 (per GPU), skipping the first 3 prints (start-up, compilation)
  sps=$(grep -o "s/sec=[0-9.]*" "$log" | cut -d= -f2 | tail -n +4 | awk '{s+=$1; n++} END {if (n) printf "%.3f", s/n; else print "nan"}')
  all=$(awk -v s="$sps" -v n="${SLURM_NTASKS:-1}" 'BEGIN {if (s == "nan") print "nan"; else printf "%.3f", s*n}')
  # GPU use: mean utilisation and max memory over the samples taken while training (util > 0)
  gpu=$(awk -F', ' '$2 > 0 {u+=$2; n++} END {if (n) printf "%.0f", u/n; else print "nan"}' "$smi")
  mem=$(awk -F', ' '$3 > m {m=$3} END {printf "%.0f", m/1024}' "$smi")
  printf "%-6s %10s %10s %8s %8s %8s%s\n" "$v" "$sps" "$all" "$gpu" "$mem" "$wall" \
    "$( ((rc)) && echo "  FAILED rc=$rc, see $log")" | tee -a "$RES"
  grep -m1 "ERA5: domain .* keeps" "$log" | sed 's/^/    /' | tee -a "$RES"
  rm -rf "${WD:?}/models/$rid" "${WD:?}/results/$rid"
done
echo "result: $RES"
