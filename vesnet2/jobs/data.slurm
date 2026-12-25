#!/bin/bash
#SBATCH -J vn2-data
#SBATCH -p shared
#SBATCH --array=0-15
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 02:00:00
#SBATCH -o vn2-data-%A_%a.out
source "$VESNET2_CODE/jobs/env.sh"
$PY make_data.py --out "$VESNET2_WORK/data" --shard "$SLURM_ARRAY_TASK_ID" --shapes 10000 --device cpu
