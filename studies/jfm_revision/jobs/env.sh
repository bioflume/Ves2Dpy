# shellcheck shell=bash
# Environment of the JFM revision jobs. Source it, do not run it:
#
#     source studies/jfm_revision/jobs/env.sh
#
# Every job script, submit.sh and submit_smoke.sh source this file. It sets
#
#   VES2D_ROOT       repository root, always the checkout this file is in
#   VES2D_RUNS       runs root                      (default $WORK/ves2d-jfm-runs)
#   VES2D_CACHE_DIR  trained-weights cache          (default $WORK/ves2d_cache;
#                    filled once by setup_assets.py on a login node)
#   VES2D_HF_REPO    Hugging Face repo of the weights (default shanzhong48/ves2d-trained)
#   HF_HUB_OFFLINE=1 jobs never download (compute nodes may have no internet)
#   OMP_NUM_THREADS  (default 8), PYTHONUNBUFFERED=1, MPLBACKEND (default Agg)
#
# then sources the file named by VES2D_ENV_SETUP (your module loads and Python
# environment; required) and prints python, torch and GPU information
# (VES2D_ENV_QUIET=1 skips the printout). Export any of the defaults above to
# override them. Returns non-zero, with a message, when something is missing.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "env.sh must be sourced, not run: source ${BASH_SOURCE[0]}" >&2
  exit 1
fi

_ves2d_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || return 1
VES2D_ROOT=$(cd "${_ves2d_here}/../../.." && pwd) || return 1
export VES2D_ROOT
unset _ves2d_here

if [[ -n "${WORK:-}" ]]; then
  _ves2d_base=${WORK}
else
  _ves2d_base=${HOME}
  if [[ -z "${VES2D_RUNS:-}" || -z "${VES2D_CACHE_DIR:-}" ]]; then
    echo "env.sh: \$WORK is not set (not on TACC?); default paths go under \$HOME" >&2
  fi
fi
export VES2D_RUNS=${VES2D_RUNS:-${_ves2d_base}/ves2d-jfm-runs}
export VES2D_CACHE_DIR=${VES2D_CACHE_DIR:-${_ves2d_base}/ves2d_cache}
unset _ves2d_base
export VES2D_HF_REPO=${VES2D_HF_REPO:-shanzhong48/ves2d-trained}
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTHONUNBUFFERED=1
export MPLBACKEND=${MPLBACKEND:-Agg}

if [[ -z "${VES2D_ENV_SETUP:-}" ]]; then
  cat >&2 <<'EOF'
env.sh: VES2D_ENV_SETUP is not set. Point it to a file that loads your modules and
activates your Python environment, for example $HOME/ves2d_env.sh containing

    module load gcc cuda          # whatever your torch/CuPy build needs
    source $WORK/venvs/ves2d/bin/activate

and export VES2D_ENV_SETUP=$HOME/ves2d_env.sh in ~/.bashrc (see studies/jfm_revision/README.md).
EOF
  return 1
fi
if [[ ! -r "${VES2D_ENV_SETUP}" ]]; then
  echo "env.sh: VES2D_ENV_SETUP=${VES2D_ENV_SETUP} is not a readable file" >&2
  return 1
fi

# Module and conda/venv scripts often break under 'set -u' or 'set -e': source the
# set-up file with both off, then restore the caller's shell options.
_ves2d_opts=$(set +o)
set +eu
# shellcheck disable=SC1090
source "${VES2D_ENV_SETUP}"
_ves2d_rc=$?
eval "${_ves2d_opts}"
unset _ves2d_opts
if (( _ves2d_rc != 0 )); then
  echo "env.sh: sourcing ${VES2D_ENV_SETUP} returned ${_ves2d_rc}" >&2
  unset _ves2d_rc
  return 1
fi
unset _ves2d_rc

if ! command -v python3 >/dev/null 2>&1; then
  echo "env.sh: python3 not found after sourcing ${VES2D_ENV_SETUP}" >&2
  return 1
fi

if [[ "${VES2D_ENV_QUIET:-0}" != 1 ]]; then
  echo "env.sh: VES2D_ROOT=${VES2D_ROOT}"
  echo "env.sh: VES2D_RUNS=${VES2D_RUNS}"
  echo "env.sh: VES2D_CACHE_DIR=${VES2D_CACHE_DIR}"
  echo "env.sh: python3=$(command -v python3)"
  python3 - <<'PY' 2>&1 || echo "env.sh: python3 failed to start" >&2
import sys
print("env.sh: python", sys.version.split()[0])
try:
    import torch
    print("env.sh: torch", torch.__version__, "CUDA", torch.version.cuda,
          "available", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"env.sh: GPU {p.name}, {p.total_memory / 2**30:.0f} GiB")
except Exception as exc:  # report, do not fail: check_env.py does the checking
    print("env.sh: torch import failed:", exc)
PY
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version \
      --format=csv,noheader 2>&1 | sed 's/^/env.sh: nvidia-smi: /' || true
  fi
fi
true  # status 0 for the caller (no top-level 'return': it would end the caller's script for shellcheck)
