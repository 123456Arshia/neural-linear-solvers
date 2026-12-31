#!/bin/bash
# trial5.sh name data updates args...
n=$1; d=$2; u=$3; shift 3
cd "$(dirname "$0")/../../.." || exit 1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. exec python -m composite.teach3 train --data /tmp/data/$d --judge-data /tmp/data/mixed --output /tmp/runs/$n --updates $u --judges 12 --seed 1 --logs --half --width 96 --coarse-width 96 --muon 0.02 "$@" >> /tmp/runs/$n.log 2>&1
