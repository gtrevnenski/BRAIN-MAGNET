#!/bin/bash
#SBATCH --job-name=bm_benchmark
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/bm_benchmark-%A_%a.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source scripts/benchmark_env.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$BRAIN_MAGNET_PYTHON" -u scripts/benchmark.py worker --task "$SLURM_ARRAY_TASK_ID" "$@"
