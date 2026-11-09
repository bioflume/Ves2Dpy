#!/bin/bash
# Pack results for the trip home.
#
#   pack.sh LABEL STUDY [STUDY...]
#
# Writes $VES2D_RUNS/../ves2d-jfm-LABEL-<date>.tar.gz with the given entries of
# $VES2D_RUNS (study directories such as dense, pair, dense_smoke, or single files),
# without checkpoint.pt and temporary files, plus $VES2D_RUNS/logs and, if sacct
# exists, the accounting of your jobs of the last 7 days (written into logs/ first).
# Paths inside the tarball are relative to the runs root, so unpacking several
# tarballs into one folder rebuilds one runs root. Prints the size and the scp line.
# VES2D_RUNS defaults to $WORK/ves2d-jfm-runs, as in env.sh.
set -uo pipefail

usage() {
  echo "usage: pack.sh LABEL STUDY [STUDY...]   (e.g. pack.sh dense dense)" >&2
  exit 2
}
(( $# >= 2 )) || usage
LABEL=$1
shift
[[ "${LABEL}" =~ ^[A-Za-z0-9._+-]+$ ]] || { echo "pack.sh: LABEL may contain only letters, digits and ._+-" >&2; exit 2; }

if [[ -z "${VES2D_RUNS:-}" ]]; then
  if [[ -z "${WORK:-}" ]]; then
    echo "pack.sh: set VES2D_RUNS (or source jobs/env.sh)" >&2
    exit 2
  fi
  VES2D_RUNS=${WORK}/ves2d-jfm-runs
fi
RUNS=$(cd "${VES2D_RUNS}" 2>/dev/null && pwd) || { echo "pack.sh: ${VES2D_RUNS} does not exist" >&2; exit 1; }
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$(dirname "${RUNS}")/ves2d-jfm-${LABEL}-${STAMP}.tar.gz

members=()
for s in "$@"; do
  s=${s%/}
  case "${s}" in
    ""|/*|..|../*|*/..|*/../*) echo "pack.sh: '${s}' must be a path inside ${RUNS}" >&2; exit 2 ;;
  esac
  if [[ -e "${RUNS}/${s}" ]]; then
    members+=("${s}")
  else
    echo "pack.sh: warning: ${RUNS}/${s} does not exist, skipped" >&2
  fi
done

mkdir -p "${RUNS}/logs" || exit 1
if command -v sacct >/dev/null 2>&1; then
  since=$(date -d '7 days ago' +%Y-%m-%d)
  if ! sacct -u "${USER:-$(id -un)}" -S "${since}" -P \
         --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode \
         > "${RUNS}/logs/sacct_${LABEL}_${STAMP}.txt" 2>&1; then
    echo "pack.sh: warning: sacct failed (see logs/sacct_${LABEL}_${STAMP}.txt)" >&2
  fi
fi
members+=(logs)

# GNU tar: exit 1 means some file changed while it was read (for example a job log
# still being written); the archive is complete otherwise. 2 is a real error.
tar -C "${RUNS}" -czf "${OUT}" \
    --exclude=checkpoint.pt --exclude='checkpoint.pt.tmp' --exclude='*.tmp' --exclude='*.tmp.npz' \
    "${members[@]}"
rc=$?
if (( rc == 1 )); then
  echo "pack.sh: note: tar says some files changed while they were read; that is not an error here" >&2
elif (( rc != 0 )); then
  echo "pack.sh: tar failed with exit code ${rc}" >&2
  exit 1
fi

size=$(du -h "${OUT}" | cut -f1)
echo "pack.sh: wrote ${OUT} (${size}): ${members[*]}"
echo "pack.sh: copy it to your machine with"
echo "    scp ${USER:-$(id -un)}@vista.tacc.utexas.edu:${OUT} ."
