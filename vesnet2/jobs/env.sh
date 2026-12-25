# Sourced by the jobs. Set VESNET2_PYTHON to a Python with torch, VESNET2_WORK to scratch.
cd "${VESNET2_CODE:?export VESNET2_CODE=<path to Ves2Dpy/vesnet2>}"
export VESNET2_WORK="${VESNET2_WORK:-/nobackup/$USER/vesnet2}"
export PY="${VESNET2_PYTHON:-python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$VESNET2_WORK"
