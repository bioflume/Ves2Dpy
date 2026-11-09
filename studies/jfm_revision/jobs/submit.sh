#!/bin/bash
# Submit a sweep as packed one-node batch jobs (batch.slurm) on Vista.
#
#   submit.sh DRIVER SWEEP [--parallel P] [--max-hours H] [--indices LIST]
#             [--queue gh] [--extra-args "ARGS"] [--dry-run]
#
#   DRIVER        run_dense.py or run_pair.py
#   SWEEP         dense, lift, templates, pair (or smoke)
#   --parallel P  runs at the same time on the node's GPU (default 1)
#   --max-hours H pack runs so that each job's estimate, max(sum(est_hours)/P,
#                 longest run), stays at or below H (default 20); 0 = one run per job
#   --indices L   only these indices, e.g. "0-4,7" (default: the whole sweep)
#   --queue Q     partition (default gh)
#   --extra-args  extra driver arguments for every run, e.g. "--nlayers 5"
#   --dry-run     print the plan and the sbatch commands, submit nothing
#
# Reads the runs and their est_hours from `DRIVER --sweep SWEEP --list`
# (jobs/plan_jobs.py), sets each job's -t to 2 x its estimate + 30 min (capped at the
# queue limit), refuses more jobs than the queue's per-user limit (40 on gh), and
# prints the job ids. Needs VES2D_ALLOCATION (the -A project) and VES2D_ENV_SETUP.
# VES2D_SBATCH_EXTRA adds sbatch options to every job (split on blanks), for example
# "--gres=gpu:1" if the GPU turns out to need it, or "--reservation=NAME".
set -uo pipefail

JOBS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
usage() {  # the comment block at the top of this file
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}" >&2
  exit 2
}

(( $# >= 2 )) || usage
DRIVER=$1
SWEEP=$2
shift 2
PARALLEL=1
MAX_HOURS=20
INDICES=""
QUEUE=gh
EXTRA=${EXTRA_ARGS:-}
DRY=0
while (( $# > 0 )); do
  case "$1" in
    --parallel) PARALLEL=${2:?--parallel needs a value}; shift 2 ;;
    --max-hours) MAX_HOURS=${2:?--max-hours needs a value}; shift 2 ;;
    --indices) INDICES=${2:?--indices needs a value}; shift 2 ;;
    --queue) QUEUE=${2:?--queue needs a value}; shift 2 ;;
    --extra-args) EXTRA=${2?--extra-args needs a value}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage ;;
    *) echo "submit.sh: unknown option $1" >&2; usage ;;
  esac
done
[[ "${PARALLEL}" =~ ^[1-9][0-9]*$ ]] || { echo "submit.sh: --parallel must be a positive integer" >&2; exit 2; }

export VES2D_ENV_QUIET=1
# shellcheck source=env.sh
source "${JOBS_DIR}/env.sh" || exit 1
unset VES2D_ENV_QUIET

if [[ -z "${VES2D_ALLOCATION:-}" ]]; then
  if (( DRY )); then
    echo "submit.sh: VES2D_ALLOCATION is not set (fine for --dry-run; needed to submit)" >&2
  else
    echo "submit.sh: set VES2D_ALLOCATION to your TACC project (the -A of sbatch)" >&2
    exit 1
  fi
fi
ACCOUNT=${VES2D_ALLOCATION:-VES2D_ALLOCATION}
SBATCH_EXTRA=()
[[ -n "${VES2D_SBATCH_EXTRA:-}" ]] && read -r -a SBATCH_EXTRA <<< "${VES2D_SBATCH_EXTRA}"

plan_args=(plan "${DRIVER}" "${SWEEP}" --parallel "${PARALLEL}" --max-hours "${MAX_HOURS}" --queue "${QUEUE}")
[[ -n "${INDICES}" ]] && plan_args+=(--indices "${INDICES}")
plan=$(python3 "${JOBS_DIR}/plan_jobs.py" "${plan_args[@]}")
rc=$?
if (( rc != 0 )); then
  echo "submit.sh: nothing submitted (plan_jobs.py exited with ${rc})" >&2
  exit "${rc}"
fi
mapfile -t JOBS <<< "${plan}"
n=${#JOBS[@]}

limit=40
[[ "${QUEUE}" == gh-dev ]] && limit=3
if command -v squeue >/dev/null 2>&1 && [[ -n "${USER:-}" ]]; then
  existing=$(squeue -h -u "${USER}" -p "${QUEUE}" 2>/dev/null | wc -l)
  if (( existing + n > limit )); then
    echo "submit.sh: ${existing} job(s) already in ${QUEUE} + ${n} new > ${limit} per user;" \
         "nothing submitted (wait, or pack more per job with --max-hours/--parallel)" >&2
    exit 3
  fi
fi

echo "submit.sh: ${DRIVER} --sweep ${SWEEP}: ${n} job(s) on ${QUEUE}, ${PARALLEL} run(s) at a time per job"
printf '  %-10s %5s %8s %11s  %s\n' job runs est_h time_limit indices
k=0
for line in "${JOBS[@]}"; do
  IFS=$'\t' read -r idx nruns est tlimit _sum capped tags <<< "${line}"
  k=$((k + 1))
  printf '  %-10s %5s %8s %11s  %s  (%s)\n' "${k}/${n}" "${nruns}" "${est}" "${tlimit}" "${idx}" "${tags}"
  if [[ "${capped}" == 1 ]]; then
    echo "  warning: job ${k} estimate needs more than the ${QUEUE} limit; it will checkpoint" \
         "and must be resubmitted (or set VES2D_RESUBMIT=1)" >&2
  fi
done

(( DRY )) || mkdir -p "${VES2D_RUNS}/logs" || exit 1
k=0
for line in "${JOBS[@]}"; do
  IFS=$'\t' read -r idx nruns est tlimit _sum capped tags <<< "${line}"
  k=$((k + 1))
  name="${SWEEP}-${k}of${n}"
  vars=(DRIVER="${DRIVER}" SWEEP="${SWEEP}" INDICES="${idx}" PARALLEL="${PARALLEL}"
        EXTRA_ARGS="${EXTRA}" VES2D_ROOT="${VES2D_ROOT}" VES2D_RUNS="${VES2D_RUNS}"
        VES2D_CACHE_DIR="${VES2D_CACHE_DIR}" VES2D_ENV_SETUP="${VES2D_ENV_SETUP}"
        VES2D_TIME_LIMIT="${tlimit}" VES2D_ALLOCATION="${ACCOUNT}")
  cmd=(sbatch --parsable -A "${ACCOUNT}" -p "${QUEUE}" -N 1 -n 1 -t "${tlimit}" -J "${name}"
       -o "${VES2D_RUNS}/logs/%x_%j.out" --export=ALL ${SBATCH_EXTRA[@]+"${SBATCH_EXTRA[@]}"}
       "${JOBS_DIR}/batch.slurm")
  if (( DRY )); then
    printf '%q ' env "${vars[@]}" "${cmd[@]}"
    echo
    continue
  fi
  out=$(env "${vars[@]}" "${cmd[@]}" 2>&1)
  rc=$?
  jobid=$(printf '%s\n' "${out}" | sed -n -e 's/^\([0-9][0-9]*\)\(;.*\)\{0,1\}$/\1/p' \
                                         -e 's/^Submitted batch job \([0-9][0-9]*\).*/\1/p' | tail -n 1)
  if (( rc != 0 )) || [[ -z "${jobid}" ]]; then
    echo "submit.sh: sbatch failed for job ${k}/${n} (exit ${rc}):" >&2
    printf '%s\n' "${out}" >&2
    echo "submit.sh: jobs 1..$((k - 1)) were submitted; rerun with --indices for the rest" >&2
    exit 1
  fi
  echo "submitted ${jobid}  ${name}  indices ${idx}  -t ${tlimit}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "${jobid}" "${name}" "${DRIVER}" \
    "${SWEEP}" "${idx}" "${tlimit}" >> "${VES2D_RUNS}/logs/submissions.tsv"
done
(( DRY )) && echo "submit.sh: dry run, nothing submitted"
exit 0
