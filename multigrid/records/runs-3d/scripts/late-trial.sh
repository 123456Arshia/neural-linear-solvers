# name data
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python -m composite.teach3 train --data $2 --output /tmp/runs/$1 --updates 400 --every 200 --batch 16 --muon 0.005 --rate 5e-4 --start /tmp/runs/two-0-b/best.pt --logs --half --width 96 --blocks 4 --coarse-width 96 --coarse-blocks 3 --own 2 --whole --alike 1 --hold --judge-data /tmp/data/mixed-late --judges 12 --workers 2 --seed 5 > /tmp/runs/$1.log 2>&1
