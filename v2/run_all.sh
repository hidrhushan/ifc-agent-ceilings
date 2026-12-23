#!/bin/sh
# Runs every experiment of the v2 study. Two worker processes. Outputs under out/.
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)"
mkdir -p out/published out/attacks
python3 -m pytest -q tests > out/tests.log 2>&1
{
  for s in workspace travel slack banking; do
    echo "python3 run_attacks.py $s out/attacks/$s.csv > out/attacks/$s.log 2>&1"
  done
  for f in ${REPLAYCHECKS:-../ifc/published}/*_replaycheck.csv; do
    b=$(basename "$f" _replaycheck.csv)
    echo "python3 run_published2.py x $f out/published/$b.csv > out/published/$b.log 2>&1"
  done
} > out/jobs.txt
xargs -P 2 -I{} sh -c '{}' < out/jobs.txt
echo done
