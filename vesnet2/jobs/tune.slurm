#!/bin/bash
# sbatch --array=0-35 --export=ALL,RUNG=0 jobs/tune.slurm
#SBATCH -J vn2-tune
#SBATCH -p cuda
#SBATCH --gres=gpu:h200_nvl
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o vn2-tune-%A_%a.out
source "$VESNET2_CODE/jobs/env.sh"
$PY tune.py run --sweep "$VESNET2_WORK/sweep1" --rung "${RUNG:-0}" --index "$SLURM_ARRAY_TASK_ID" --data "$VESNET2_WORK/data"
