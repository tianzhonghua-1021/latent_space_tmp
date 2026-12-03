#!/usr/bin/env bash
#SBATCH --partition=rtx5880
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --chdir=/home/zhonghuatian/polybench2026/stage2a_bcp

set -euo pipefail
: "${RUN_ID:?Submit with --export=ALL,RUN_ID=<unique_run_id>}"
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate polybench26_gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
echo "Job ${SLURM_JOB_ID} on ${SLURM_NODELIST}; run ${RUN_ID}"
python -u src/2_1_bcp_transfer.py --run-id "$RUN_ID"
