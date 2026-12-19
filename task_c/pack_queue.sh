#!/usr/bin/env bash
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "${PLANT_ROOT:-$here/..}"
source scripts/env.sh
umask 077
mkdir -p results/task_c
d=results/task_c
exec 8>"$d/pack.lock"
flock -n 8 || exit 73
trap 'rc=$?; printf "%s %s\n" "$(date -Iseconds)" "$rc" > results/task_c/pack.exit' EXIT
echo $$ > "$d/pack.pid"
for s in 0 1 2; do
  while ! test -s "$d/handoffs/full_seed$s.zip.sha256"; do
    if test -f "$d/queue.exit" || ! kill -0 "$(cat "$d/queue.pid")" 2>/dev/null; then
      echo "Missing Full seed $s. Check queue.log"
      exit 1
    fi
    if test "$s" = 0; then sleep 4; else sleep 30; fi
  done
  date -Iseconds
  .venv/bin/python "$here"/c_pair_bundle.py "$s"
  (cd "$d/for_BD" && sha256sum -c "full_seed$s.zip.sha256")
done
