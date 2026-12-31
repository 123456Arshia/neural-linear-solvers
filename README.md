# Neural linear solvers

**Arshia Taghavinejad** · [Reproduce the results](REPRODUCING.md) · [Warm-start report (PDF)](warm-starts/report/report.pdf) · [3D multigrid results](multigrid/README.md) · [Study history](HISTORY.md)

**When does a neural network save more time than it takes to run?** These studies compare two ways to accelerate sparse linear solves. A warm start predicts an initial solution each time the right-hand side changes. A learned multigrid preconditioner uses the matrix once and reuses that work across 100 time steps.

| Approach | Comparison | Measured outcome |
|---|---|---|
| [Graph neural warm starts](warm-starts/) | A fixed model versus a Jacobi start for CG or restarted GMRES | **0 of 30** jointly solved systems ran faster in either CPU environment. Both methods failed on three more systems. |
| [Heat equation warm starts](multigrid/heat/results/full-run.md) | Three trained networks on 900 validation systems | All three reduced iteration counts. Computing the guess made the overall solve slower than starting from the previous temperature. |
| [Learned multigrid](multigrid/) | A network tunes smoothing and interpolation for 3D heat flow in composite materials | Design 3 reduced median iterations by **9.7%** and median total time by **1.8%** across 20 validation materials. |

## Where the time went

In the 3D study, design 3 was faster on 16 of the 20 materials. The extra setup took about 150 ms per simulation. The [protocol](multigrid/composite/PROTOCOL3.md) required at least a 10% reduction in **both** median iterations and median total time. None of the three designs met that threshold, so the test set remained unopened.

![Changes for each validation material and average reductions in iterations, solve time and total time for all three designs.](multigrid/analysis/figures/materials.png)

The right panel summarizes ratios for individual materials using geometric means. On that measure, design 3 saved 8.4% of total time. The decision above compares medians across materials. Each design used one training seed, one grid size and a single CPU thread for timing.

## Check the evidence

With Python 3.10 or later, run the following from the top of this repository.

```bash
python3 -I -B -S verify.py
```

This offline check reads the saved records and validates the main results for both studies. It requires no package installation, model loading or training. The [reproduction guide](REPRODUCING.md) covers numerical tests, new measurements and figure generation.

## Explore the studies

| Topic | Code and evidence |
|---|---|
| Warm-start benchmark | [Model and training history](warm-starts/docs/model.md) · [Paired timings](warm-starts/docs/paired_results.csv) · [CPU replay](warm-starts/validation/) |
| Residual direction and locality | [5,184 diagnostic solves](warm-starts/reports/direction_pairs/) · [Mathematical bounds](warm-starts/docs/theory.md) · [Phase 1 results](warm-starts/docs/phase1.md) |
| Prediction cost | [Time budget for synthetic guesses](multigrid/win_test/) · [Heat equation experiments](multigrid/heat/) |
| Multigrid | [Method](multigrid/docs/METHOD.md) · [Trained weights](multigrid/weights/) · [Raw measurements](multigrid/records/) · [Analysis](multigrid/analysis/tables_and_figures.py) |

The [2D comparison](multigrid/composite/RESULTS.md) is retained with its correction. Its baseline omitted important classical techniques, so the reported savings were withdrawn. The [sequence study](HISTORY.md#unfinished-sequence-study) is incomplete.

These studies have not been peer reviewed. See [citation information](CITATION.cff) for the combined repository and the individual [warm-start](warm-starts/CITATION.cff) and [multigrid](multigrid/CITATION.cff) records for study-specific attribution.
