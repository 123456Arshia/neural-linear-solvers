# Trained networks

| File | What it is |
|:--|:--|
| `design-1.pt`, `design-2.pt`, `design-3.pt` | The three designs of the 3D study, each from random start 0 |
| `constants.pt` | The control without a network: the same numbers for every material |
| `trials/design-2-first-stage.pt`, `trials/design-3-first-stage.pt` | The same networks after training on 32³ cubes, before the stage on 64³. For design 3 the second stage brought no gain, so the weights are the same |
| `trials/c-hold.pt`, `trials/c-alike.pt` | Two short trials from the sixth round, see `composite/results/three/tuning.md` |
| `trials/first-3d-trial.pt` | A short trial with the first 3D network, `composite/network3.py` |
| `2d/` | Networks of the 2D study. `long-both-best.pt` is the one in the final 2D test |
| `heat/pilot-4-directions.pt` | The pilot network for starting guesses in `heat/` |

`composite.compare3.load` reads the files of the 3D designs.
