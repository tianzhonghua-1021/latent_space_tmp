#!/usr/bin/env bash
#SBATCH --job-name=polybench26
#SBATCH --partition=rtx5880
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --chdir=/home/zhonghuatian/polybench2026
#SBATCH --output=/home/zhonghuatian/polybench2026/logs/%x-%j.out
#SBATCH --error=/home/zhonghuatian/polybench2026/logs/%x-%j.err

set -euo pipefail
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate polybench26_gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python -u 1_2_transformer.py --data data/0_2_master.csv --device cuda --threads 8 --max-len 256
