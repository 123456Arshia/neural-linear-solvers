#!/bin/bash
# two.sh seed : design 2 in full, both parts. Continues from last.pt after a stop.
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
form="--logs --half --width 96 --blocks 4 --coarse-width 96 --coarse-blocks 3 --own 2 --whole --alike 1 --hold --judge-data /tmp/data/mixed --judges 12 --workers 4 --seed $1"
grep -q '"update": 8000' /tmp/runs/two-$1-a.log 2>/dev/null || python -m composite.teach3 train --data /tmp/data/cubes --output /tmp/runs/two-$1-a --updates 8000 --every 250 --batch 16 --muon 0.02 $form >> /tmp/runs/two-$1-a.log 2>&1
grep -q '"update": 8000' /tmp/runs/two-$1-a.log && python -m composite.teach3 train --data /tmp/data/mixed --output /tmp/runs/two-$1-b --updates 600 --every 100 --batch 4 --muon 0.002 --rate 2e-4 --start /tmp/runs/two-$1-a/best.pt $form >> /tmp/runs/two-$1-b.log 2>&1
