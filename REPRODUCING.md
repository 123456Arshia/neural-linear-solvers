# Reproducing the studies

## Verify the recorded evidence

From the repository root, use Python 3.10 or later. The command uses the standard library and reads local files only.

```bash
python3 -I -B -S verify.py
```

- **Warm starts.** The audit checks the saved checkpoint, 2,640 timing trials, 216 initial diagnostic solves and 5,184 expanded diagnostic solves. It also checks the sensitivity analysis, report tables and offline results viewer.
- **Multigrid.** The audit checks the saved weights and timing records, then recalculates the three 3D design comparisons and the constant control over 20 validation materials. It uses the fastest paired setup and solve time for each method and material, matching the [protocol](multigrid/composite/PROTOCOL3.md).
- **Scope.** The check verifies the archived calculations. Repeating the numerical solves requires the environment below. Timing depends on the processor and numerical libraries.

## Run the numerical tests

The examples use Python 3.11 and a POSIX shell. Each subshell starts at the repository root so that the two studies can use their own module paths.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd warm-starts && python -m unittest discover -s tests)
(cd warm-starts && python validation/compare.py --check)
(cd multigrid && python -m pytest -q composite heat)
```

The separate [prediction budget experiment](multigrid/win_test/) has [pinned requirements](multigrid/win_test/requirements.txt) including ONNX Runtime and PyPardiso. Use a separate environment with a compatible Intel MKL runtime for its full solver comparison. The core tests above do not require it.

## Reproduce individual results

| Task | Where to start |
|---|---|
| Try the warm-start solver on three synthetic systems | `(cd warm-starts && python rerun.py check)` |
| Repeat the original CPU study or download the external matrices | [Warm-start reproduction guide](warm-starts/REPRODUCING.md) |
| Rebuild the technical report | [Report sources and build instructions](warm-starts/report/) |
| Recompute multigrid tables and figures | `(cd multigrid && python analysis/tables_and_figures.py)` rewrites the tracked figures |
| Load a trained network and time a single 3D validation material | [Multigrid reproduction guide](multigrid/REPRODUCING.md) or [Colab](https://colab.research.google.com/github/123456Arshia/neural-linear-solvers/blob/main/multigrid/notebooks/Reproduce_Colab.ipynb) |
| Inspect the older sequence study | [Archived revisions](HISTORY.md) |

The original warm-start model's exact training split is unavailable. The multigrid archive includes [inference weights](multigrid/weights/) and [run logs](multigrid/records/). Full training resume states and some exploratory tuning helpers were never included. The three full heat runs have a [summary table](multigrid/heat/results/full-run.md), while the bundled heat checkpoint belongs to the pilot.
