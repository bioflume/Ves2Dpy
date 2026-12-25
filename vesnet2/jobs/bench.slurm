#!/bin/bash
#SBATCH -J vn2-bench
#SBATCH -p cuda
#SBATCH --gres=gpu:h200_nvl
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o vn2-bench-%j.out
source "$VESNET2_CODE/jobs/env.sh"
$PY check.py
$PY bench_direct.py --vesicles 2000 ${NET:+--net "$NET"}
