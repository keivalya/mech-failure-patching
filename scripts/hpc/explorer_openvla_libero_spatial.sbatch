#!/bin/bash
#SBATCH --job-name=openvla_libero_spatial
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail

mkdir -p logs

# Load your Python environment
# Example:
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate openvla

# Run from repo root
python -m mechpatch.run.baseline --config configs/baseline/openvla_libero_spatial.yaml
