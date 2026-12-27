#!/bin/bash
# Run one of our SLURM job scripts (slurm_submissions/*.sbatch) inside an LSF job (CASSANDRA).
#   bsub ... bash slurm_submissions/lsf/run_sbatch.sh slurm_submissions/<script>.sbatch
# The job scripts only use a few SLURM pieces: SLURM_* variables and `srun` with one task per GPU.
# This wrapper sets the variables from LSF and defines `srun` as a bash function that starts one
# process per allocated GPU, each seeing only its own GPU (as srun does on JUPITER), and returns
# the first non-zero exit code. Single node only.
set -uo pipefail
SCRIPT=${1:?usage: run_sbatch.sh <script.sbatch>}

# GPUs given by LSF (-gpu "num=N"): CUDA_VISIBLE_DEVICES lists them; one task per GPU
IFS=',' read -r -a LSF_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
export LSF_GPU_LIST="${LSF_GPUS[*]}"
NT=${#LSF_GPUS[@]}
CPUS=${LSB_DJOB_NUMPROC:-$(nproc)}
export SLURM_JOB_ID=${LSB_JOBID:-$$} SLURM_JOB_NUM_NODES=1 SLURM_JOB_NODELIST=$(hostname -s)
export SLURM_NTASKS=$NT SLURM_CPUS_PER_TASK=$(( CPUS / NT > 0 ? CPUS / NT : 1 ))
export SLURM_JOB_NAME=${LSB_JOBNAME:-lsf}
# a rank that times out in NCCL tears down and exits instead of hanging
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
# CASSANDRA (H100 PCIe, no NVLink): NCCL peer-to-peer over PCIe gave random CUDA errors in NCCL
# (cudaErrorIllegalAddress in the NCCL watchdog; with CUDA_LAUNCH_BLOCKING=1 the failing call is
# NCCL's own: ncclUnhandledCudaError in all_reduce, job 113438). P2P off: NCCL goes through
# shared memory. NCCL_P2P_DISABLE=0 to try again; NCCL_DEBUG=WARN logs NCCL failures.
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
# No core dumps: a crashed CUDA process that writes its core can stay alive for hours holding
# its GPU, so the other ranks never see it end (CASSANDRA job 98521, n182).
ulimit -c 0
# Each task's output also goes to a live log (LSF writes -o/-e only at job end); unbuffered so
# the log shows progress, which the stall watchdog below uses.
export PYTHONUNBUFFERED=1
SRUN_LOGDIR=${SRUN_LOGDIR:-${LS_SUBCWD:-$PWD}}

srun() {  # srun [options ignored] cmd args...: one process per GPU, all must succeed
  # Each task runs in its own process group (setsid): on failure (or when the job is killed) the
  # whole group is killed, including the python child of `uv run` and its data-loader workers.
  # (Killing only the `uv run` pid left orphans holding the GPUs, CASSANDRA job 83979.)
  # The caller may run with `set -e` (ice_era5_cond.sbatch): a task exiting non-zero then made
  # `wait` abort the job script silently (CASSANDRA job 106344, exit 1, no message). Off here.
  local -
  set +e
  while [[ $# -gt 0 && "$1" == -* ]]; do shift; done
  local gpus pids=() logs=() rc=0 i
  read -r -a gpus <<< "$LSF_GPU_LIST"
  for i in "${!gpus[@]}"; do
    logs[$i]="$SRUN_LOGDIR/lsf_${SLURM_JOB_ID}_task$i.log"
    SLURM_PROCID=$i SLURM_LOCALID=$i CUDA_VISIBLE_DEVICES=${gpus[$i]} setsid "$@" \
      > >(tee -a "${logs[$i]}") 2> >(tee -a "${logs[$i]}" >&2) &
    pids+=($!)
  done
  echo "srun (LSF): live task logs ${logs[*]}" >&2
  _kill_tasks() { local p; for p in "${pids[@]}"; do kill -TERM -- "-$p" 2>/dev/null; done
                  sleep 20; for p in "${pids[@]}"; do kill -KILL -- "-$p" 2>/dev/null; done; }
  trap '_kill_tasks; exit 143' TERM INT
  # Poll the tasks. A failed task stops the others at once. A task that ends while the others
  # keep running also means trouble: WeatherGenerator catches a crash on one rank, prints it and
  # exits 0 when world_size > 1, while the other ranks wait for it in NCCL (job 95076). So after
  # the first task ends, the others get SRUN_GRACE seconds (default 900) to end too, else they
  # are killed and the job fails (rc 124).
  # Stall watchdog: when NO task log has changed for SRUN_STALL seconds (default 3600, 0 = off),
  # the job is hung (a rank stuck in the driver never ends, the others wait in NCCL): all tasks
  # are killed (rc 125). Only rank 0 prints training progress, so the newest log counts, not each
  # one (a per-task check killed the healthy job 100141).
  local grace=${SRUN_GRACE:-900} stall=${SRUN_STALL:-3600} t_first=-1 alive r p age newest
  local -A ended=()
  while true; do
    alive=0
    for i in "${!pids[@]}"; do
      [[ -n "${ended[$i]:-}" ]] && continue
      p=${pids[$i]}
      if kill -0 "$p" 2>/dev/null; then alive=$((alive + 1)); continue; fi
      wait "$p"; r=$?; ended[$i]=$r
      (( t_first < 0 )) && t_first=$SECONDS
      if (( r != 0 )); then
        rc=$r; echo "srun (LSF): task $i exited with $r, stopping the others" >&2
        _kill_tasks; wait 2>/dev/null; trap - TERM INT; return $rc
      fi
    done
    (( alive == 0 )) && break
    if (( stall > 0 )); then
      newest=$(stat -c %Y "${logs[@]}" 2>/dev/null | sort -n | tail -1)
      age=$(( $(date +%s) - ${newest:-$(date +%s)} ))
      if (( age > stall )); then
        echo "srun (LSF): no task printed anything for ${age} s: hung, killing all tasks" >&2
        _kill_tasks; wait 2>/dev/null; trap - TERM INT; return 125
      fi
    fi
    if (( t_first >= 0 && SECONDS - t_first > grace )); then
      echo "srun (LSF): $alive task(s) still running ${grace} s after another one ended: killing them" >&2
      _kill_tasks; wait 2>/dev/null; rc=124; break
    fi
    sleep 5
  done
  trap - TERM INT
  echo "srun (LSF): all tasks ended, exit codes ${ended[*]:-?}, rc=$rc" >&2
  return $rc
}
export -f srun
scontrol() { hostname -s; }   # only used for multi-node MASTER_ADDR
export -f scontrol

echo "LSF job ${LSB_JOBID:-?} on $(hostname -s): GPUs ${LSF_GPU_LIST} -> ${NT} tasks, ${SLURM_CPUS_PER_TASK} CPUs each, NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE}"
exec bash "$SCRIPT"
