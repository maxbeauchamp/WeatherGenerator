#!/bin/bash
# Submit from a LOGIN node (no dependency: sbatch --dependency crashed on JUPITER, 2026-11-26):
#   sbatch -J ice_rad_c2long -t 04:00:00 -o $LOG/%x_%j.out -e $LOG/%x_%j.err slurm_submissions/ice_era5_rad_c2_long.sbatch
#   (LOG=/e/scratch/weatherai/shared_work/logs/ice_era5_rad ; SKIP_A=1 to run the 90-day rollouts only ; STARTS="2023-05-01 ...")
#SBATCH --account=e-ext-2025e01-128
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
# xp_06 at equal training stage + 90-day trends (one job, no dependency).
#  A. base ice_era5_s2 chkpt 2 on the 32 dates of 2023 -> inf_ice_era5_base_c2, then FastEval rad_c2 vs base_c2
#  B. 90-day rollouts (one GPU each, 4 at a time): rad chkpt 2, base chkpt 2, base chkpt 6 (final base)
WG=/e/project1/weatherai/beauchamp1/WeatherGenerator
WD=/e/scratch/weatherai/shared_work
CFG=../WeatherGenerator-configs/config
RAD_STREAMS="streams_directory=$WG/../WeatherGenerator-configs/config/streams/ice_era5_rad/"
STARTS=(${STARTS:-2023-05-01 2023-09-01 2023-03-01})
cd "$WG"

# ---- A. equal-stage comparison (re-uses the phases of ice_era5_rad.sbatch)
if [[ "${SKIP_A:-0}" != "1" ]]; then
  BASE_EPOCH=2 BINF_ID=inf_ice_era5_base_c2 PHASE=binfer bash slurm_submissions/ice_era5_rad.sbatch \
    && INF_ID=inf_ice_era5_rad_c2 BINF_ID=inf_ice_era5_base_c2 PHASE=eval bash slurm_submissions/ice_era5_rad.sbatch \
    || echo ">> A failed (see above), going on with B"
fi

# ---- B. 90-day rollouts, single process per GPU
long() {  # long <gpu> <run_id> <mini_epoch> <label> <start> [extra option]
  local gpu=$1 rid=$2 ep=$3 lab=$4 start=$5 extra=${6:-}
  local end; end=$(date -d "$start + 100 days" +%Y-%m-%d)
  local out="inf_${lab}_long_${start//-/}"
  if ls "$WD"/results/"$out"/validation_chkpt*_rank0000.zip >/dev/null 2>&1; then echo ">> $out exists, skipped"; return; fi
  rm -rf "$WD/results/$out"
  CUDA_VISIBLE_DEVICES=$gpu LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29600 + gpu + 10 * (SLURM_JOB_ID % 100))) \
    uv run --offline inference --from-run-id "$rid" --mini-epoch "$ep" --run-id "$out" \
      --config "$CFG/inference_ice_era5.yml" \
      --options test_config.start_date="${start}T00:00" test_config.end_date="${end}T00:00" \
                test_config.shuffle=False test_config.samples_per_mini_epoch=1 \
                test_config.output.num_samples=1 test_config.forecast.num_steps=90 \
                data_loading.num_workers=1 $extra > "$WD/logs/ice_era5_rad/${out}.log" 2>&1 \
    && uv run --offline python scripts/plot_seaice.py "$WD"/results/"$out"/validation_chkpt*_rank0000.zip \
         --samples 0 --vars aice hi --days 1 15 30 60 90 --animate --anim-format gif --timeseries \
         --label "$out" --out-dir "$WD/results/$out/figs_seaice" >> "$WD/logs/ice_era5_rad/${out}.log" 2>&1
  echo ">> $out: exit $?"
}
jobs_list=()
for s in "${STARTS[@]}"; do
  jobs_list+=("ice_era5_rad_s2 2 ice_era5_rad_c2 $s $RAD_STREAMS")
  jobs_list+=("ice_era5_s2 2 ice_era5_base_c2 $s")
  jobs_list+=("ice_era5_s2 6 ice_era5_base $s")
done
i=0
for j in "${jobs_list[@]}"; do
  read -r rid ep lab start extra <<< "$j"
  long $((i % 4)) "$rid" "$ep" "$lab" "$start" "$extra" &
  i=$((i + 1)); (( i % 4 == 0 )) && wait
done
wait
echo ">> done. Results: $WD/results/inf_*_long_YYYYMMDD/figs_seaice ; logs: $WD/logs/ice_era5_rad/inf_*_long_*.log"
