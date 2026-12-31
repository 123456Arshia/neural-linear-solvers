# Study history

The two projects share a research question and use different experimental protocols. The main branch keeps each study in its own working directory. The tags below preserve the source layouts, experiments and results.

| Source project | Archived snapshot | Current location |
|---|---|---|
| NLA_NN | [archive/nla-main](https://github.com/123456Arshia/neural-linear-solvers/tree/archive/nla-main) | [warm-starts/](warm-starts/) |
| NLA_NN | [archive/research-plan](https://github.com/123456Arshia/neural-linear-solvers/tree/archive/research-plan) | [Evolving research plan](warm-starts/docs/research_plan.md) |
| NLA_NN | [archive/warm-start-budget](https://github.com/123456Arshia/neural-linear-solvers/tree/archive/warm-start-budget) | [multigrid/win_test/](multigrid/win_test/) |
| NLA_NN | [archive/multigrid-development](https://github.com/123456Arshia/neural-linear-solvers/tree/archive/multigrid-development) | [Heat](multigrid/heat/) and [composite materials](multigrid/composite/) |
| NLA_NN | [archive/sequence-warm-starts](https://github.com/123456Arshia/neural-linear-solvers/tree/archive/sequence-warm-starts) | Historical snapshot only |
| learned-multigrid-composites | [archive/multigrid-release](https://github.com/123456Arshia/neural-linear-solvers/tree/archive/multigrid-release) | [multigrid/](multigrid/) |

The multigrid release includes the solver code and measurements from the budget, heat and composite branches. It also includes trained weights, corrected documentation and records of the 3D runs. The original development commits document when the protocols changed. The archived [research plan](warm-starts/docs/research_plan.md) includes proposals and exploratory numbers. Consult the individual reports for completed measurements.

## Unfinished sequence study

The earlier sequence study explored reusing solutions across related systems. Its full held-out comparison was unfinished. No speedup over a cached factorization was established. The tagged snapshot includes the original manuscript, code and protocols. Its historical links and notebook paths refer to the original environment.

To inspect the snapshot without changing the active checkout, run the following in a full Git clone.

```bash
git fetch origin --tags
git worktree add --detach ../sequence-snapshot archive/sequence-warm-starts
cd ../sequence-snapshot
python3 -B -S scripts/verify_results.py --check
python3 -B -S paper/review.py --check
```

These commands check the archived benchmark and manuscript inputs. The [current report](warm-starts/report/report.pdf) and [reproduction guide](REPRODUCING.md) cover the completed experiments.
