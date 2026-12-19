#!/usr/bin/env bash
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "${PLANT_ROOT:-$here/..}"
source scripts/env.sh
umask 077
mkdir -p results/task_c
exec 9>results/task_c/queue.lock
flock -n 9 || exit 73
trap 'rc=$?; printf "%s %s\n" "$(date -Iseconds)" "$rc" > results/task_c/queue.exit' EXIT
echo $$ >results/task_c/queue.pid
date -Iseconds
.venv/bin/python "$here"/c_run.py all --winner-sha256 75d655c860a58084df2aea79d7650b3c9c4f4ae416f916ec28dcb8da8dbcf21d "$@"
date -Iseconds
