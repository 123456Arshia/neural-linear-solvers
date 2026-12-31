# Reproducing the study

Start at the repository root and stay in `multigrid/` after the first command. The 3D code uses one CPU thread per process.

```bash
cd multigrid
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Iteration counts should come out the same or very close on other machines. Times will differ, and the network is much slower on a processor without AMX.

## 1. Check the published numbers (seconds)

```bash
python analysis/tables_and_figures.py
```

This recomputes the main table, the room for a network and the comparison with hypre from the raw records. It also rewrites the PNG and PDF files in [analysis/figures/](analysis/figures/).

## 2. Run the tests (minutes)

```bash
python -m pytest composite heat
```

The tests of `win_test` need the packages in `win_test/requirements.txt`. Then run `python -m pytest win_test`.

## 3. Time the trained networks again

One material, one repeat:

```bash
python -m composite.compare3 run --split val --layouts 140:141 --repeats 1 --networks weights/design-3.pt --output check.json
python -m composite.compare3 table check.json
```

The full comparison uses `--layouts 140:160 --repeats 5` and should run alone on the machine.

## 4. Train a design again (hours)

The [training scripts](records/runs-3d/scripts/) use `two.sh` for design 2, `three.sh` for design 3 and `control.sh` for the constants. Prepare the data under `/tmp/data` using the options in `python -m composite.teach3 data --help` and create `/tmp/runs` for the logs. To train design 2 with seed 0, run `bash records/runs-3d/scripts/two.sh 0` from `multigrid/`.

The network files hold weights only. The much larger files for resuming a stopped training are not included.

## 5. Compare with hypre

```bash
mpicc -O3 -march=native -I/usr/include/hypre composite/hypre_reference.c -lHYPRE -lm -o hypre_reference
python -m composite.compare3 outside --program ./hypre_reference --split val --layouts 140:150 --steps 20
```

## Earlier stages

- The 2D study: the last section of [composite/RESULTS.md](composite/RESULTS.md). Its savings are withdrawn.
- The starting guess for heat equations: [heat/README.md](heat/README.md).
- The test with a nearly perfect guess: [win_test/README.md](win_test/README.md).
