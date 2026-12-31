# Raw records

| Folder | Content |
|:--|:--|
| `runs-3d/` | The deciding comparisons, with every repeat: `one-0/val-140-159.json` (design 1), `two-0.json` (design 2, first run), `three-0.json` (designs 2 and 3) and `control.json` (constants). Also the training logs, the fits to single materials (`whole.log` mixed, `wholeF.log` fibres), and the logs of all trials |
| `tuning-3d/` | The six rounds of tuning the standard method. Tables: `composite/results/three/tuning.md` |
| `plan-checks/` | The checks that showed that the first standard method was too weak |

The scripts are kept as they were run. They are exploratory, write to folders under `/tmp`, and are not covered by the tests. Some in `tuning-3d/scripts` import helper files that were not kept. Use the modules in `composite/` for new work.

In the timing files, `setup` and `solve` are milliseconds, one entry per repeat, and `counts` are CG iterations per time step.
