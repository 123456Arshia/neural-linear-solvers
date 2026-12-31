#!/bin/bash
# control.sh seed : the same numbers for every material, trained like design 3 (first part only)
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python -m composite.teach3 train --data /tmp/data/cubes-late --output /tmp/runs/control-$1 --updates 1000 --every 100 --batch 16 --rate 0.01 --width 0 --coarse-width 0 --judge-data /tmp/data/mixed-late --judges 12 --workers 4 --seed $1 >> /tmp/runs/control-$1.log 2>&1
