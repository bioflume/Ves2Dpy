#!/bin/bash
# Submit the smoke job (jobs/smoke.slurm, queue gh-dev, 2 h).
#
#   submit_smoke.sh [--dry-run]
#
# Needs VES2D_ALLOCATION (the -A project) and VES2D_ENV_SETUP. The job log goes to
# $VES2D_RUNS/logs/ves2d-smoke_<job id>.out. VES2D_SBATCH_EXTRA adds sbatch options
# (split on blanks), as for submit.sh.
set -uo pipefail

JOBS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRY=0
case "${1:-}" in
  "") ;;
  --dry-run) DRY=1 ;;
  *) echo "usage: submit_smoke.sh [--dry-run]" >&2; exit 2 ;;
esac

export VES2D_ENV_QUIET=1
# shellcheck source=env.sh
source "${JOBS_DIR}/env.sh" || exit 1
unset VES2D_ENV_QUIET
if [[ -z "${VES2D_ALLOCATION:-}" ]] && (( ! DRY )); then
  echo "submit_smoke.sh: set VES2D_ALLOCATION to your TACC project (the -A of sbatch)" >&2
  exit 1
fi

vars=(VES2D_ROOT="${VES2D_ROOT}" VES2D_RUNS="${VES2D_RUNS}" VES2D_CACHE_DIR="${VES2D_CACHE_DIR}"
      VES2D_ENV_SETUP="${VES2D_ENV_SETUP}")
SBATCH_EXTRA=()
[[ -n "${VES2D_SBATCH_EXTRA:-}" ]] && read -r -a SBATCH_EXTRA <<< "${VES2D_SBATCH_EXTRA}"
cmd=(sbatch --parsable -A "${VES2D_ALLOCATION:-VES2D_ALLOCATION}" -o "${VES2D_RUNS}/logs/%x_%j.out"
     --export=ALL ${SBATCH_EXTRA[@]+"${SBATCH_EXTRA[@]}"} "${JOBS_DIR}/smoke.slurm")
if (( DRY )); then
  printf '%q ' env "${vars[@]}" "${cmd[@]}"
  echo
  exit 0
fi
mkdir -p "${VES2D_RUNS}/logs" || exit 1
out=$(env "${vars[@]}" "${cmd[@]}" 2>&1)
rc=$?
jobid=$(printf '%s\n' "${out}" | sed -n -e 's/^\([0-9][0-9]*\)\(;.*\)\{0,1\}$/\1/p' \
                                       -e 's/^Submitted batch job \([0-9][0-9]*\).*/\1/p' | tail -n 1)
if (( rc != 0 )) || [[ -z "${jobid}" ]]; then
  echo "submit_smoke.sh: sbatch failed (exit ${rc}):" >&2
  printf '%s\n' "${out}" >&2
  exit 1
fi
echo "submitted ${jobid}  ves2d-smoke  (log: ${VES2D_RUNS}/logs/ves2d-smoke_${jobid}.out)"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "${jobid}" ves2d-smoke smoke.slurm \
  smoke - 02:00:00 >> "${VES2D_RUNS}/logs/submissions.tsv"
