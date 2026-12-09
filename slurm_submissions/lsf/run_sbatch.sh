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

srun() {  # srun [options ignored] cmd args...: one process per GPU, all must succeed
  while [[ $# -gt 0 && "$1" == -* ]]; do shift; done
  local gpus pids=() rc=0 i
  read -r -a gpus <<< "$LSF_GPU_LIST"
  for i in "${!gpus[@]}"; do
    SLURM_PROCID=$i SLURM_LOCALID=$i CUDA_VISIBLE_DEVICES=${gpus[$i]} "$@" &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { local r=$?; [[ $rc -eq 0 ]] && rc=$r; kill "${pids[@]}" 2>/dev/null; }
  done
  return $rc
}
export -f srun
scontrol() { hostname -s; }   # only used for multi-node MASTER_ADDR
export -f scontrol

echo "LSF job ${LSB_JOBID:-?} on $(hostname -s): GPUs ${LSF_GPU_LIST} -> ${NT} tasks, ${SLURM_CPUS_PER_TASK} CPUs each"
exec bash "$SCRIPT"
