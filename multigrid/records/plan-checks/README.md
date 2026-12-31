# Checks behind the network plan, 2026-12-27

Short checks on training layouts 5000 to 5014, plus eight validation layouts for the hard fibre case (`hard.py`). No training, no test layout. 64 x 64 x 64, residual 1e-8, one CPU thread. Run from the `multigrid/` folder with `PYTHONPATH=.` (`bounds.py`, `timed.py`, `parts.py`, `sweeps.py`, `hard.py`, `coarse.py`, `two.py`; outputs in the .txt files: b, t-, s, h, c, two).

- Projection on earlier solutions, current test, 100 steps, 4 layouts: 616, 620, 630, 687 iterations fall to 203, 206, 218, 215. Python prototype, so its time is not meaningful.
- The same with a moving heat source: 894, 968, 1056, 822 fall only to 770, 943, 961, 768.
- Two smoothing passes on the finest grid instead of one: 27% to 33% fewer iterations on the current test, 32% to 43% with the moving source. One iteration costs 15.1 ms instead of 13.0 ms.
- Conditioner in float32: 9.6 ms instead of 13.0 ms (two passes). Iterations with it not checked yet.
- 2D: with exact earlier solutions, the projection on the last 12 already meets 1e-8 in 284 of 288 steps after step 12 (6 layouts).
- Room left with the moving source, after two passes (12 layouts, medians, no cost charged): exact coarse part 10%, four fine passes 16%, both 27% fewer iterations.
- Hard fibres (validation 1, 6, 11, 21): 19 to 29.5 iterations. Removing the 32 slowest patterns gives 9.5 to 20.5, an exact coarse part 12 to 19.
- `timed.py` replaced a first version that dropped the oldest basis vector and made the guess worse. Only the second version's numbers count.
