#!/bin/bash
#SBATCH -J ves2d
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH --signal=B:USR1@600
#SBATCH -o ves2d_%x_%j.out
#
# One GH200 node: runs the indices INDICES of sweep SWEEP of DRIVER, PARALLEL at a
# time, with jobs/run_indices.sh. Submit it with jobs/submit.sh, which passes -A
# (VES2D_ALLOCATION), -t, -J and -o $VES2D_RUNS/logs/%x_%j.out on the command line and
# DRIVER, SWEEP, INDICES, PARALLEL, EXTRA_ARGS, VES2D_ROOT and VES2D_TIME_LIMIT in the
# environment. (#SBATCH lines cannot expand variables, hence the defaults above.)
#
# Ten minutes before the time limit Slurm sends SIGUSR1 to this script
# (--signal=B:USR1@600); it is forwarded to run_indices.sh and from there to the
# drivers, which write a checkpoint and exit 99. Each driver also gets
# --max-wall-seconds (time left minus VES2D_WALL_MARGIN, default 900 s), so it
# normally stops before the signal.
#
# Exit code: that of run_indices.sh (0 all done, 99 some checkpointed: resubmit the
# same indices, 1 some failed). Optional: VES2D_RESUBMIT=1 resubmits the unfinished
# indices when the result is 99, at most VES2D_RESUBMIT_MAX times (default 3). It is
# off by default because it is not known whether TACC lets jobs submit jobs.
set -uo pipefail

# Slurm runs a copy of this file from its spool directory, so the file's own location
# does not lead back to the repository. Use $VES2D_ROOT (exported by submit.sh), else
# the path that was submitted (scontrol's Command=), else this file's directory.
find_jobs_dir() {
  local d cmd
  if [[ -n "${VES2D_ROOT:-}" && -f "${VES2D_ROOT}/studies/jfm_revision/jobs/env.sh" ]]; then
    echo "${VES2D_ROOT}/studies/jfm_revision/jobs"
    return 0
  fi
  if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v scontrol >/dev/null 2>&1; then
    cmd=$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null \
          | sed -n 's/^[[:space:]]*Command=\([^[:space:]]*\).*/\1/p' | head -n 1)
    if [[ -n "${cmd}" && "${cmd}" != /* ]]; then
      cmd=${SLURM_SUBMIT_DIR:-.}/${cmd}
    fi
    d=$(dirname "${cmd:-.}")
    if [[ -n "${cmd}" && -f "${d}/env.sh" ]]; then
      (cd "${d}" && pwd)
      return 0
    fi
  fi
  d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  if [[ -f "${d}/env.sh" ]]; then
    echo "${d}"
    return 0
  fi
  return 1
}

# Wait for a background child even when trapped signals interrupt 'wait'.
wait_for() {
  local pid=$1 rc rc2
  while :; do
    wait "${pid}"
    rc=$?
    (( rc <= 128 )) && break
    kill -0 "${pid}" 2>/dev/null && continue   # interrupted by a trap; still running
    wait "${pid}" 2>/dev/null                  # it may have exited meanwhile
    rc2=$?
    (( rc2 != 127 )) && rc=${rc2}
    break
  done
  return "${rc}"
}

if ! JOBS_DIR=$(find_jobs_dir); then
  echo "batch.slurm: cannot find studies/jfm_revision/jobs; submit with jobs/submit.sh" \
       "or export VES2D_ROOT" >&2
  exit 1
fi
# shellcheck source=env.sh
source "${JOBS_DIR}/env.sh" || { echo "batch.slurm: sourcing env.sh failed" >&2; exit 1; }

missing=()
for v in DRIVER SWEEP INDICES; do
  [[ -n "${!v:-}" ]] || missing+=("${v}")
done
if (( ${#missing[@]} > 0 )); then
  echo "batch.slurm: ${missing[*]} not set in the environment (submit with jobs/submit.sh)" >&2
  exit 1
fi
PARALLEL=${PARALLEL:-1}
export EXTRA_ARGS=${EXTRA_ARGS:-}

LOG_DIR=${VES2D_RUNS}/logs
mkdir -p "${LOG_DIR}" || { echo "batch.slurm: cannot create ${LOG_DIR}" >&2; exit 1; }
JOB_TAG=${SLURM_JOB_NAME:-batch}_${SLURM_JOB_ID:-local$$}
export VES2D_RESULTS_FILE=${LOG_DIR}/${JOB_TAG}.results.tsv

echo "batch.slurm: $(date '+%F %T') job ${SLURM_JOB_ID:-none} (${SLURM_JOB_NAME:-}) on $(hostname)"
echo "batch.slurm: ${DRIVER} --sweep ${SWEEP}, indices ${INDICES}, ${PARALLEL} at a time${EXTRA_ARGS:+, extra args: ${EXTRA_ARGS}}"
if [[ -n "${SLURM_JOB_END_TIME:-}" ]]; then
  echo "batch.slurm: the time limit ends at $(date -d "@${SLURM_JOB_END_TIME}" '+%F %T' 2>/dev/null || echo "${SLURM_JOB_END_TIME}")"
fi

# In the background, so that the traps run while it works.
bash "${JOBS_DIR}/run_indices.sh" "${DRIVER}" "${SWEEP}" "${INDICES}" "${PARALLEL}" &
CHILD=$!
# shellcheck disable=SC2329  # called from the traps below
on_signal() {
  echo "batch.slurm: $(date '+%F %T') got SIG$1, forwarding SIG$2 to run_indices.sh" >&2
  kill -s "$2" "${CHILD}" 2>/dev/null || true
}
trap 'on_signal USR1 USR1' USR1
trap 'on_signal TERM TERM' TERM
trap 'on_signal INT TERM' INT   # background children ignore SIGINT: send SIGTERM instead

wait_for "${CHILD}"
rc=$?
trap - USR1 TERM INT
echo "batch.slurm: $(date '+%F %T') run_indices.sh exited with ${rc}"

if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v sacct >/dev/null 2>&1; then
  sacct -j "${SLURM_JOB_ID}" -P \
    --format=JobID,JobName,Partition,Account,State,Elapsed,Timelimit,MaxRSS,ExitCode,NodeList \
    > "${LOG_DIR}/${JOB_TAG}.sacct" 2>&1 || true
  echo "batch.slurm: sacct (the job is still running, so its own line is not final):"
  sed 's/^/  /' "${LOG_DIR}/${JOB_TAG}.sacct"
fi

if (( rc == 99 )) && [[ "${VES2D_RESUBMIT:-0}" == 1 ]]; then
  count=${VES2D_RESUBMIT_COUNT:-0}
  max=${VES2D_RESUBMIT_MAX:-3}
  next=""
  if [[ -s "${VES2D_RESULTS_FILE}" ]]; then
    next=$(awk -F'\t' '$3 == "checkpointed" || $3 == "interrupted" || $3 == "not started" {print $1}' \
             "${VES2D_RESULTS_FILE}" | paste -sd, -)
  fi
  next=${next:-${INDICES}}
  account=${VES2D_ALLOCATION:-${SLURM_JOB_ACCOUNT:-}}
  if (( count >= max )); then
    echo "batch.slurm: not resubmitting: already resubmitted ${count} time(s) (VES2D_RESUBMIT_MAX=${max})"
  elif [[ -z "${account}" ]]; then
    echo "batch.slurm: not resubmitting: neither VES2D_ALLOCATION nor SLURM_JOB_ACCOUNT is set" >&2
  else
    cmd=(sbatch --parsable -A "${account}" -p "${SLURM_JOB_PARTITION:-gh}" -N 1 -n 1
         -J "${SLURM_JOB_NAME:-ves2d}" -o "${LOG_DIR}/%x_%j.out" --export=ALL)
    [[ -n "${VES2D_TIME_LIMIT:-}" ]] && cmd+=(-t "${VES2D_TIME_LIMIT}")
    if [[ -n "${VES2D_SBATCH_EXTRA:-}" ]]; then
      read -r -a extra <<< "${VES2D_SBATCH_EXTRA}"
      cmd+=("${extra[@]}")
    fi
    cmd+=("${JOBS_DIR}/batch.slurm")
    echo "batch.slurm: resubmitting indices ${next} ($((count + 1)) of at most ${max})"
    if out=$(env INDICES="${next}" VES2D_RESUBMIT_COUNT=$((count + 1)) VES2D_ROOT="${VES2D_ROOT}" \
               "${cmd[@]}" 2>&1); then
      echo "batch.slurm: resubmitted: ${out}"
    else
      echo "batch.slurm: resubmission failed: ${out}" >&2
    fi
  fi
fi
exit "${rc}"
