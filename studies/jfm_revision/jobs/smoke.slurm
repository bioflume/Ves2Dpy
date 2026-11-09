#!/bin/bash
#SBATCH -J ves2d-smoke
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH --signal=B:USR1@600
#SBATCH -o ves2d_%x_%j.out
#
# The whole smoke stage (DESIGN.md section 3, FORMATS.md "Smoke details") in one
# gh-dev job. Submit it with jobs/submit_smoke.sh. Steps, in this order:
#
#  1 check_env.py                               -> $VES2D_RUNS/check_env.json
#  2 run_pair.py --sweep templates, all runs, 3 at a time (kept if already completed)
#  3 run_dense.py --sweep smoke, every run, fresh (--force):
#      a restart_b with --stop-at-step 100 (must exit 99)   b restart_b again (resume)
#      c restart_a, lift_* and any other tag, 4 at a time
#      d cost_M2000 alone (clean timing)    e stress_phi0.4_Ca4 alone (at most 45 min)
#  4 run_pair.py --sweep smoke, every run, fresh: smoke_vesnet and smoke_biem128 one
#    after the other (s/step without contention), then all others at once
#  5 python3 -m analysis.smoke_report --runs $VES2D_RUNS --out $VES2D_RUNS/smoke_report
#  6 jobs/pack.sh smoke templates dense_smoke pair_smoke smoke_report check_env.json
#
# Indices are looked up by tag in the drivers' --list output. A failed step does not
# stop the job (the other steps still tell us something), except that without a GPU
# the runs are skipped. After the time-limit signal no new run starts; the report and
# the tarball are still made. VES2D_SMOKE_FORCE=0 resumes the smoke runs instead of
# starting them afresh. Exit code 0 if every step did what it should, else 1.
set -uo pipefail

# Slurm runs a copy of this file from its spool directory: find the repository from
# $VES2D_ROOT (exported by submit_smoke.sh), else the submitted path, else this file.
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

wait_for() {  # wait for a background child even when trapped signals interrupt 'wait'
  local pid=$1 rc rc2
  while :; do
    wait "${pid}"
    rc=$?
    (( rc <= 128 )) && break
    kill -0 "${pid}" 2>/dev/null && continue
    wait "${pid}" 2>/dev/null
    rc2=$?
    (( rc2 != 127 )) && rc=${rc2}
    break
  done
  return "${rc}"
}

if ! JOBS_DIR=$(find_jobs_dir); then
  echo "smoke.slurm: cannot find studies/jfm_revision/jobs; submit with jobs/submit_smoke.sh" >&2
  exit 1
fi
# shellcheck source=env.sh
source "${JOBS_DIR}/env.sh" || { echo "smoke.slurm: sourcing env.sh failed" >&2; exit 1; }

STUDY_DIR=${VES2D_ROOT}/studies/jfm_revision
LOG_DIR=${VES2D_RUNS}/logs
mkdir -p "${LOG_DIR}" || exit 1
JOB=${SLURM_JOB_ID:-local$$}
STEPS=${LOG_DIR}/smoke_${JOB}.steps.tsv
ENV_JSON=${VES2D_RUNS}/check_env.json
REPORT_DIR=${VES2D_RUNS}/smoke_report
FORCE=(--force)
[[ "${VES2D_SMOKE_FORCE:-1}" == 1 ]] || FORCE=()
: > "${STEPS}"

STOP=""
CHILD=""
# shellcheck disable=SC2329  # called from the traps below
on_signal() {
  STOP=$1
  echo "smoke.slurm: $(date '+%F %T') got SIG$1: no new run will start" >&2
  if [[ -n "${CHILD}" ]]; then
    kill -s "$2" "${CHILD}" 2>/dev/null || true
  fi
}
trap 'on_signal USR1 USR1' USR1
trap 'on_signal TERM TERM' TERM
trap 'on_signal INT TERM' INT   # background children ignore SIGINT

FAILED=0
# step NAME EXPECTED CMD...: run CMD in the background (so that the traps run), wait,
# and record "NAME exit expected seconds" in $STEPS. EXPECTED is the exit code that
# counts as success. Steps are skipped after a stop signal unless SMOKE_ALWAYS=1.
# CMD must be a program, not a shell function: a function would run in a subshell,
# which would receive the forwarded signal instead of the program.
step() {
  local name=$1 expected=$2 t0 rc
  shift 2
  if [[ -n "${STOP}" && "${SMOKE_ALWAYS:-0}" != 1 ]]; then
    echo "=== smoke.slurm: skip ${name} (stopped by SIG${STOP})"
    printf '%s\t%s\t%s\t%s\n' "${name}" skipped "${expected}" 0 >> "${STEPS}"
    FAILED=1
    return 0
  fi
  echo
  echo "=== smoke.slurm: $(date '+%F %T') step ${name}: $*"
  t0=$(date +%s)
  "$@" &
  CHILD=$!
  wait_for "${CHILD}"
  rc=$?
  CHILD=""
  printf '%s\t%s\t%s\t%s\n' "${name}" "${rc}" "${expected}" $(( $(date +%s) - t0 )) >> "${STEPS}"
  echo "=== smoke.slurm: $(date '+%F %T') step ${name} exited with ${rc} (expected ${expected})"
  (( rc == expected )) || FAILED=1
  return 0
}
RI=${JOBS_DIR}/run_indices.sh

# tags of a sweep -> "TAG<TAB>INDEX" lines in the file $3
list_tags() {
  python3 "${JOBS_DIR}/plan_jobs.py" list "$1" "$2" | awk -F'\t' '{ n = split($2, p, "/"); print p[n] "\t" $1 }' > "$3"
}
idx_of() { awk -F'\t' -v t="$2" '$1 == t { print $2 }' "$1"; }
join_idx() { paste -sd, -; }

echo "smoke.slurm: $(date '+%F %T') job ${JOB} on $(hostname), runs root ${VES2D_RUNS}"

# 1 ------------------------------------------------------------------------------
step check_env 0 python3 "${STUDY_DIR}/check_env.py" --out "${ENV_JSON}"
gpu_ok() {  # from check_env's JSON; if that is missing, ask torch directly
  python3 - "${ENV_JSON}" <<'PY' 2>/dev/null
import json, sys
try:
    ok = json.load(open(sys.argv[1]))["gpu"]["available"]
except Exception:
    import torch
    ok = torch.cuda.is_available()
sys.exit(0 if ok else 1)
PY
}
if ! gpu_ok; then
  echo "smoke.slurm: no GPU visible (see ${ENV_JSON}); skipping the runs" >&2
  STOP=nogpu
fi

# 2 ------------------------------------------------------------------------------
TPL=${LOG_DIR}/smoke_${JOB}.templates.tags
DSM=${LOG_DIR}/smoke_${JOB}.dense_smoke.tags
PSM=${LOG_DIR}/smoke_${JOB}.pair_smoke.tags
if list_tags run_pair.py templates "${TPL}" && [[ -s "${TPL}" ]]; then
  step templates 0 bash "${RI}" run_pair.py templates "$(cut -f2 "${TPL}" | join_idx)" 3
else
  echo "smoke.slurm: run_pair.py --sweep templates --list failed" >&2
  printf 'templates\tlist-failed\t0\t0\n' >> "${STEPS}"; FAILED=1
fi

# 3 ------------------------------------------------------------------------------
if list_tags run_dense.py smoke "${DSM}" && [[ -s "${DSM}" ]]; then
  rb=$(idx_of "${DSM}" restart_b)
  cost=$(awk -F'\t' '$1 ~ /^cost_/ { print $2 }' "${DSM}" | join_idx)
  stress=$(awk -F'\t' '$1 ~ /^stress_/ { print $2 }' "${DSM}" | join_idx)
  rest=$(awk -F'\t' '$1 != "restart_b" && $1 !~ /^cost_/ && $1 !~ /^stress_/ { print $2 }' "${DSM}" | join_idx)
  if [[ -n "${rb}" ]]; then
    step dense_restart_b_stop100 99 bash "${RI}" run_dense.py smoke "${rb}" 1 -- ${FORCE[@]+"${FORCE[@]}"} --stop-at-step 100
    step dense_restart_b_resume 0 bash "${RI}" run_dense.py smoke "${rb}" 1
  else
    echo "smoke.slurm: no restart_b in run_dense.py --sweep smoke" >&2; FAILED=1
  fi
  [[ -n "${rest}" ]] && step dense_small 0 bash "${RI}" run_dense.py smoke "${rest}" 4 -- ${FORCE[@]+"${FORCE[@]}"}
  [[ -n "${cost}" ]] && step dense_cost 0 bash "${RI}" run_dense.py smoke "${cost}" 1 -- ${FORCE[@]+"${FORCE[@]}"}
  [[ -n "${stress}" ]] && step dense_stress 0 env VES2D_MAX_RUN_SECONDS="${VES2D_SMOKE_STRESS_SECONDS:-2700}" \
      bash "${RI}" run_dense.py smoke "${stress}" 1 -- ${FORCE[@]+"${FORCE[@]}"}
else
  echo "smoke.slurm: run_dense.py --sweep smoke --list failed" >&2
  printf 'dense_smoke\tlist-failed\t0\t0\n' >> "${STEPS}"; FAILED=1
fi

# 4 ------------------------------------------------------------------------------
if list_tags run_pair.py smoke "${PSM}" && [[ -s "${PSM}" ]]; then
  solo=$( { idx_of "${PSM}" smoke_vesnet; idx_of "${PSM}" smoke_biem128; } | join_idx)
  others=$(awk -F'\t' '$1 != "smoke_vesnet" && $1 != "smoke_biem128" { print $2 }' "${PSM}" | join_idx)
  n_others=$(awk -F'\t' '$1 != "smoke_vesnet" && $1 != "smoke_biem128"' "${PSM}" | wc -l)
  [[ -n "${solo}" ]] && step pair_solo 0 bash "${RI}" run_pair.py smoke "${solo}" 1 -- ${FORCE[@]+"${FORCE[@]}"}
  [[ -n "${others}" ]] && step pair_others 0 bash "${RI}" run_pair.py smoke "${others}" "${n_others}" -- ${FORCE[@]+"${FORCE[@]}"}
else
  echo "smoke.slurm: run_pair.py --sweep smoke --list failed" >&2
  printf 'pair_smoke\tlist-failed\t0\t0\n' >> "${STEPS}"; FAILED=1
fi

# 5, 6 ---------------------------------------------------------------------------
if [[ "${STOP}" != TERM ]]; then   # after SIGTERM only seconds are left: pack first
  # shellcheck disable=SC2016  # $1 is expanded by the inner bash
  SMOKE_ALWAYS=1 step smoke_report 0 bash -c 'cd "$1" && shift && exec "$@"' in_study "${STUDY_DIR}" \
      python3 -m analysis.smoke_report --runs "${VES2D_RUNS}" --out "${REPORT_DIR}"
fi
echo
echo "smoke.slurm: steps (name, exit, expected, seconds):"
column -t -s $'\t' "${STEPS}" 2>/dev/null | sed 's/^/  /' || sed 's/^/  /' "${STEPS}"
SMOKE_ALWAYS=1 step pack 0 bash "${JOBS_DIR}/pack.sh" smoke templates dense_smoke pair_smoke \
    smoke_report check_env.json

echo
if (( FAILED )); then
  echo "smoke.slurm: some steps did not do what they should (see the table above and ${LOG_DIR})"
else
  echo "smoke.slurm: all steps did what they should"
fi
echo "smoke.slurm: send back the tarball named by pack.sh above (it holds this log too)"
exit "${FAILED}"
