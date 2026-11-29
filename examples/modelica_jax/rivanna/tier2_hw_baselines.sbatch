#!/bin/bash
#SBATCH --job-name=mjax-t2-hw
#SBATCH --account=bii_dsc_community
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/%u/meshswarm/modelica_jax/logs/%x-%j.out

REPO=/scratch/$USER/meshswarm/repo
source "$REPO/examples/modelica_jax/rivanna/env.sh"
set -euo pipefail
trap 'rm -rf "$MESH_LOCAL"' EXIT

hostname
lscpu | grep -E "Model name|CPU\(s\):" || true
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
g++ --version | head -n 1

cd "$REPO"
python examples/modelica_jax/benchmarks/tier2_hardware_baselines.py \
  --out /scratch/$USER/meshswarm/modelica_jax/tier2_hardware_baselines.json
