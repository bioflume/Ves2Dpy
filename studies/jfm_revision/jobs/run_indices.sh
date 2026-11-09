#!/bin/bash
# Run some indices of a sweep on this node, at most PARALLEL at a time.
#
#   run_indices.sh DRIVER SWEEP INDICES [PARALLEL] [--] [EXTRA...]
#
#   DRIVER    run_dense.py or run_pair.py (a file in studies/jfm_revision/, or a path)
#   SWEEP     sweep name (dense, lift, templates, pair, smoke)
#   INDICES   e.g. "0-4,7,9-10"; runs start in this order; duplicates are dropped
#   PARALLEL  number of runs at the same time (default 1)
#   EXTRA     arguments added to every run, after those in $EXTRA_ARGS
#
# Each run is
#   python3 $VES2D_ROOT/studies/jfm_revision/DRIVER --sweep SWEEP --index i \
#       --out $VES2D_RUNS [--max-wall-seconds B] $EXTRA_ARGS EXTRA...
# with stdout and stderr appended to $VES2D_LOG_DIR/<driver>_<sweep>_<i>_<job id>.log.
#
# Wall budget: B = job end - now - VES2D_WALL_MARGIN, computed when the run starts.
# The job end is VES2D_END_TIME (Unix seconds) if set, else SLURM_JOB_END_TIME, else
# now + the time left that squeue reports. If it is unknown, no budget is passed
# (VES2D_MAX_RUN_SECONDS, if set, still caps it). A run whose budget would be below
# VES2D_MIN_RUN_SECONDS is not started.
#
# Signals: SIGUSR1, SIGTERM and SIGINT are forwarded to every running driver, which
# writes a checkpoint and exits 99; after a signal no new run starts. A driver killed
# by the forwarded signal before it installed its handler counts as interrupted (99).
#
# Environment: VES2D_RUNS (required; env.sh sets it), VES2D_ROOT (default: the
# checkout of this script), EXTRA_ARGS (split on blanks), VES2D_WALL_MARGIN (s,
# default 900), VES2D_MIN_RUN_SECONDS (default 300), VES2D_MAX_RUN_SECONDS (optional),
# VES2D_LOG_DIR (default $VES2D_RUNS/logs), VES2D_RESULTS_FILE (optional TSV with one
# line per index: index, exit, state, seconds, tag, log), VES2D_POLL_SECONDS (default 2),
# VES2D_LIST_TAGS (default 1: look up the tags with --list for the table).
#
# Exit code: 0 if every run exited 0; 99 if some exited 99, were interrupted or were
# not started, and none failed; 1 if any run failed (any other exit code); 2 on a
# usage error.
set -uo pipefail

prog=run_indices
die_usage() {
  echo "${prog}: $*" >&2
  echo "usage: run_indices.sh DRIVER SWEEP INDICES [PARALLEL] [--] [EXTRA...]" >&2
  exit 2
}
is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }
now() { date +%s; }
stamp() { date '+%F %T'; }

(( $# >= 3 )) || die_usage "need DRIVER, SWEEP and INDICES"
DRIVER=$1
SWEEP=$2
INDICES=$3
shift 3
PARALLEL=1
if (( $# > 0 )) && is_uint "$1"; then
  PARALLEL=$((10#$1))
  shift
fi
if (( $# > 0 )) && [[ "$1" == -- ]]; then
  shift
fi
EXTRA=("$@")
ENV_EXTRA=()
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  read -r -a ENV_EXTRA <<< "${EXTRA_ARGS}"
fi
(( PARALLEL >= 1 )) || die_usage "PARALLEL must be at least 1"

MARGIN=${VES2D_WALL_MARGIN:-900}
MIN_RUN=${VES2D_MIN_RUN_SECONDS:-300}
MAX_RUN=${VES2D_MAX_RUN_SECONDS:-}
POLL=${VES2D_POLL_SECONDS:-2}
is_uint "${MARGIN}" || die_usage "VES2D_WALL_MARGIN must be an integer (s)"
is_uint "${MIN_RUN}" || die_usage "VES2D_MIN_RUN_SECONDS must be an integer (s)"
[[ -z "${MAX_RUN}" ]] || is_uint "${MAX_RUN}" || die_usage "VES2D_MAX_RUN_SECONDS must be an integer (s)"

[[ -n "${VES2D_RUNS:-}" ]] || die_usage "VES2D_RUNS is not set (source jobs/env.sh first)"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${VES2D_ROOT:-$(cd "${HERE}/../../.." && pwd)}
if [[ "${DRIVER}" == */* ]]; then
  DRIVER_PATH=${DRIVER}
else
  DRIVER_PATH=${ROOT}/studies/jfm_revision/${DRIVER}
fi
DRIVER_BASE=$(basename "${DRIVER_PATH}" .py)

# --- indices ------------------------------------------------------------------
LIST=()
declare -A SEEN=()
read -r -a TOKENS <<< "${INDICES//,/ }"
for tok in ${TOKENS[@]+"${TOKENS[@]}"}; do
  if [[ "${tok}" =~ ^([0-9]+)$ ]]; then
    lo=$((10#${BASH_REMATCH[1]})); hi=${lo}
  elif [[ "${tok}" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    lo=$((10#${BASH_REMATCH[1]})); hi=$((10#${BASH_REMATCH[2]}))
    (( lo <= hi )) || die_usage "bad range '${tok}' in INDICES='${INDICES}'"
  else
    die_usage "bad token '${tok}' in INDICES='${INDICES}'"
  fi
  for (( k = lo; k <= hi; k++ )); do
    [[ -n "${SEEN[$k]:-}" ]] && continue
    SEEN[$k]=1
    LIST+=("${k}")
  done
done
(( ${#LIST[@]} > 0 )) || die_usage "INDICES='${INDICES}' contains no index"

if [[ ! -f "${DRIVER_PATH}" ]]; then
  echo "${prog}: driver ${DRIVER_PATH} not found" >&2
  exit 1
fi

LOG_DIR=${VES2D_LOG_DIR:-${VES2D_RUNS}/logs}
mkdir -p "${LOG_DIR}" || { echo "${prog}: cannot create ${LOG_DIR}" >&2; exit 1; }
JOB=${SLURM_JOB_ID:-local}
log_of() { echo "${LOG_DIR}/${DRIVER_BASE}_${SWEEP}_$1_${JOB}.log"; }

# --- job end time ---------------------------------------------------------------
slurm_seconds() {  # "[d-]hh:mm:ss", "mm:ss", "[d-]hh" or "ss" -> seconds
  local t=$1 d=0 h=0 m=0 s=0
  if [[ "${t}" =~ ^([0-9]+)-(.+)$ ]]; then
    d=${BASH_REMATCH[1]}; t=${BASH_REMATCH[2]}
  fi
  if [[ "${t}" =~ ^([0-9]+):([0-9]+):([0-9]+)$ ]]; then
    h=${BASH_REMATCH[1]}; m=${BASH_REMATCH[2]}; s=${BASH_REMATCH[3]}
  elif [[ "${t}" =~ ^([0-9]+):([0-9]+)$ ]]; then
    if (( d > 0 )); then h=${BASH_REMATCH[1]}; m=${BASH_REMATCH[2]}
    else m=${BASH_REMATCH[1]}; s=${BASH_REMATCH[2]}; fi
  elif [[ "${t}" =~ ^([0-9]+)$ ]]; then
    if (( d > 0 )); then h=${BASH_REMATCH[1]}; else s=${BASH_REMATCH[1]}; fi
  else
    return 1
  fi
  echo $(( ((10#${d} * 24 + 10#${h}) * 60 + 10#${m}) * 60 + 10#${s} ))
}

END_TIME=""
END_SOURCE=""
if [[ -n "${VES2D_END_TIME:-}" ]]; then
  END_TIME=${VES2D_END_TIME}; END_SOURCE=VES2D_END_TIME
elif [[ -n "${SLURM_JOB_END_TIME:-}" ]]; then
  END_TIME=${SLURM_JOB_END_TIME}; END_SOURCE=SLURM_JOB_END_TIME
elif [[ -n "${SLURM_JOB_ID:-}" ]] && command -v squeue >/dev/null 2>&1; then
  left=$(squeue -h -j "${SLURM_JOB_ID}" -o %L 2>/dev/null | head -n 1)
  if secs=$(slurm_seconds "${left// /}"); then
    END_TIME=$(( $(now) + secs )); END_SOURCE="squeue (time left ${left// /})"
  fi
fi
if [[ -n "${END_TIME}" ]] && ! is_uint "${END_TIME}"; then
  echo "${prog}: ignoring job end time '${END_TIME}' from ${END_SOURCE} (not Unix seconds)" >&2
  END_TIME=""
fi

run_budget() {  # prints the wall budget of a run started now ("" = none); fails if too short
  local b=""
  if [[ -n "${END_TIME}" ]]; then
    b=$(( END_TIME - $(now) - MARGIN ))
    (( b >= MIN_RUN )) || return 1
  fi
  if [[ -n "${MAX_RUN}" ]] && { [[ -z "${b}" ]] || (( MAX_RUN < b )); }; then
    b=${MAX_RUN}
  fi
  echo "${b}"
}

# --- signals (installed before anything slow) -------------------------------------
declare -A RUNNING=() RC=() START=() SECS=()
declare -A FORWARDED=()   # signal numbers that were forwarded
STOP_SIGNAL=""
# shellcheck disable=SC2329  # called from the traps below
forward() {
  local sig=$1 i
  STOP_SIGNAL=${sig}
  FORWARDED[$(kill -l "${sig}")]=1
  echo "${prog}: $(stamp) got SIG${sig}: forwarding it to ${#RUNNING[@]} running run(s); no new run will start" >&2
  if (( ${#RUNNING[@]} > 0 )); then
    for i in "${!RUNNING[@]}"; do
      kill -s "${sig}" "${RUNNING[$i]}" 2>/dev/null || true
    done
  fi
}
trap 'forward USR1' USR1
trap 'forward TERM' TERM
trap 'forward INT' INT

# --- tags for the table (optional) ------------------------------------------------
declare -A TAG=()
if [[ "${VES2D_LIST_TAGS:-1}" == 1 ]]; then
  timeout_cmd=()
  command -v timeout >/dev/null 2>&1 && timeout_cmd=(timeout 600)
  if listing=$(${timeout_cmd[@]+"${timeout_cmd[@]}"} python3 "${DRIVER_PATH}" --sweep "${SWEEP}" --list 2>/dev/null); then
    while read -r a b _; do
      is_uint "${a:-x}" && TAG[$a]=${b}
    done <<< "${listing}"
  fi
fi

# --- launching and reaping ---------------------------------------------------------
child_alive() {  # false once the child has exited (gone, or a zombie not yet reaped)
  local pid=$1 st=""
  kill -0 "${pid}" 2>/dev/null || return 1
  if [[ -r "/proc/${pid}/stat" ]]; then
    { read -r st < "/proc/${pid}/stat"; } 2>/dev/null || return 1
    st=${st##*) }
    [[ "${st%% *}" == Z ]] && return 1
  fi
  return 0
}

launch() {
  local i=$1 log budget args
  log=$(log_of "${i}")
  if ! budget=$(run_budget); then
    echo "${prog}: $(stamp) index ${i} not started: less than ${MIN_RUN} s would be left before the job ends" >&2
    RC[$i]=-
    return
  fi
  args=(--sweep "${SWEEP}" --index "${i}" --out "${VES2D_RUNS}")
  [[ -n "${budget}" ]] && args+=(--max-wall-seconds "${budget}")
  args+=(${ENV_EXTRA[@]+"${ENV_EXTRA[@]}"} ${EXTRA[@]+"${EXTRA[@]}"})
  {
    echo "=== $(stamp) ${prog}: start index ${i} on $(hostname) (job ${SLURM_JOB_ID:-none})"
    echo "=== python3 ${DRIVER_PATH} ${args[*]}"
  } >> "${log}"
  python3 "${DRIVER_PATH}" "${args[@]}" >> "${log}" 2>&1 &
  RUNNING[$i]=$!
  START[$i]=$(now)
  # a signal that arrived between the check in the main loop and here
  if [[ -n "${STOP_SIGNAL}" ]]; then
    kill -s "${STOP_SIGNAL}" "${RUNNING[$i]}" 2>/dev/null || true
  fi
  echo "${prog}: $(stamp) started index ${i} (pid ${RUNNING[$i]}${budget:+, --max-wall-seconds ${budget}}) -> ${log}"
}

reap() {
  local i pid rc rc2
  (( ${#RUNNING[@]} > 0 )) || return 0
  for i in "${!RUNNING[@]}"; do
    pid=${RUNNING[$i]}
    child_alive "${pid}" && continue
    wait "${pid}"
    rc=$?
    if (( rc > 128 )); then  # maybe the wait itself was interrupted by a trapped signal
      wait "${pid}" 2>/dev/null
      rc2=$?
      (( rc2 != 127 )) && rc=${rc2}
    fi
    RC[$i]=${rc}
    SECS[$i]=$(( $(now) - START[$i] ))
    unset "RUNNING[$i]"
    echo "=== $(stamp) ${prog}: index ${i} exited with ${rc}" >> "$(log_of "${i}")"
    echo "${prog}: $(stamp) index ${i} exited with ${rc} after ${SECS[$i]} s"
  done
}

echo "${prog}: $(stamp) ${DRIVER_BASE}.py --sweep ${SWEEP}: ${#LIST[@]} run(s) [${LIST[*]}], ${PARALLEL} at a time"
if [[ -n "${END_TIME}" ]]; then
  echo "${prog}: job ends at $(date -d "@${END_TIME}" '+%F %T' 2>/dev/null || echo "${END_TIME}") (${END_SOURCE}); margin ${MARGIN} s"
else
  echo "${prog}: job end unknown: no --max-wall-seconds${MAX_RUN:+ beyond the cap of ${MAX_RUN} s}"
fi
T_BEGIN=$(now)

for i in "${LIST[@]}"; do
  while [[ -z "${STOP_SIGNAL}" ]] && (( ${#RUNNING[@]} >= PARALLEL )); do
    sleep "${POLL}"
    reap
  done
  if [[ -n "${STOP_SIGNAL}" ]]; then
    RC[$i]=-
    continue
  fi
  launch "${i}"
done
while (( ${#RUNNING[@]} > 0 )); do
  sleep "${POLL}"
  reap
done

# --- results -----------------------------------------------------------------------
hms() { local s=$1; printf '%d:%02d:%02d' $((s / 3600)) $((s % 3600 / 60)) $((s % 60)); }
n_done=0; n_ckpt=0; n_int=0; n_not=0; n_fail=0
results=()
for i in "${LIST[@]}"; do
  rc=${RC[$i]:--}
  if [[ "${rc}" == - ]]; then
    state="not started"; n_not=$((n_not + 1))
  elif (( rc == 0 )); then
    state="done"; n_done=$((n_done + 1))
  elif (( rc == 99 )); then
    state=checkpointed; n_ckpt=$((n_ckpt + 1))
  elif (( rc > 128 )) && [[ -n "${FORWARDED[$((rc - 128))]:-}" ]]; then
    state=interrupted; n_int=$((n_int + 1))
  else
    state=failed; n_fail=$((n_fail + 1))
  fi
  # no empty fields: tabs are IFS whitespace, so 'read' would merge them
  results+=("${i}"$'\t'"${rc}"$'\t'"${state}"$'\t'"${SECS[$i]:--}"$'\t'"${TAG[$i]:--}"$'\t'"$(log_of "${i}")")
done

echo
echo "${prog}: results of ${DRIVER_BASE}.py --sweep ${SWEEP} (job ${SLURM_JOB_ID:-none}, $(hms $(( $(now) - T_BEGIN ))) in total)"
printf '%7s %5s  %-13s %9s  %s\n' index exit state wall tag
for line in "${results[@]}"; do
  IFS=$'\t' read -r i rc state secs tag _ <<< "${line}"
  if is_uint "${secs}"; then secs=$(hms "${secs}"); fi
  printf '%7s %5s  %-13s %9s  %s\n' "${i}" "${rc}" "${state}" "${secs}" "${tag}"
done
if [[ -n "${VES2D_RESULTS_FILE:-}" ]]; then
  printf '%s\n' "${results[@]}" > "${VES2D_RESULTS_FILE}" \
    || echo "${prog}: cannot write ${VES2D_RESULTS_FILE}" >&2
fi

if (( n_fail > 0 )); then
  code=1
elif (( n_ckpt + n_int + n_not > 0 )); then
  code=99
else
  code=0
fi
echo "${prog}: ${n_done} done, ${n_ckpt} checkpointed, ${n_int} interrupted, ${n_not} not started, ${n_fail} failed -> exit ${code}"
exit "${code}"
