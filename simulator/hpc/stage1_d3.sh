#!/bin/bash
# GPU job: d3 zero-shot behaviour baseline (loads the model in-process; no vLLM server needed).
# Needs stage1_data.sh finished and the devsim-d3 environment (simulator/requirements-d3.txt).
#   sbatch simulator/hpc/stage1_d3.sh                                 # d3-mini, 500 dev checkpoints
#   D3_MODEL=vllm-sr/d3-lite BASELINE_N=50 sbatch simulator/hpc/stage1_d3.sh
#SBATCH --job-name=sim-stage1-d3
#SBATCH --gres=gpu:1
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=stage1-d3-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load miniforge3
conda activate "${D3_CONDA_ENV:-devsim-d3}"
REQUESTED_MODEL="${D3_MODEL:-}"     # a model given to sbatch wins over .env
if [ -f .env ]; then set -a; source .env; set +a; fi
if [ -n "$REQUESTED_MODEL" ]; then export D3_MODEL="$REQUESTED_MODEL"; fi
export HF_HOME=/home/$USER/mg61_scratch/chunheng/huggingface

nvidia-smi --query-gpu=name,memory.total --format=csv
python simulator/src/data/migrate_data.py   # no-op once the data uses the current layout
python simulator/src/data/freeze.py --check   # baselines only on the frozen turn database
python simulator/src/data/d3_baseline.py --n "${BASELINE_N:-500}"
echo "stage1 d3 baseline done"
