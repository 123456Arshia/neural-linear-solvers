"""Screen the standard options of composite.solver3 on training layouts.

    python -m composite.tune3 count --family mixed --layouts 6000 6001 --steps 50 --output counts.json
    python -m composite.tune3 clock --output clock.json

Iterations do not depend on what else the machine does, so they are counted with several processes side by side.
The time of a set-up, of a step and of an iteration is then measured alone, and the total time follows from both.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from composite.problems3 import make, moving_spot
from composite.solver3 import Options, Setup, simulate, solve

VARIANTS = {
    "1 pass, float64": dict(fine=1, single=False),
    "1 pass": dict(fine=1),
    "2 passes": dict(),
    "3 passes": dict(fine=3),
    "2 passes, relax 0.9": dict(relax=0.9),
    "2 passes, relax 1.1": dict(relax=1.1),
    "2 passes, relax 1.2": dict(relax=1.2),
    "2 passes, V-cycle": dict(cycles=1),
    "2 passes, W from grid 2": dict(twice_from=1),
    "2 passes, project on 2": dict(history=2),
    "2 passes, project on 4": dict(history=4),
    "2 passes, project on 8": dict(history=8),
    "2 passes, 8 coarse patterns": dict(coarse_patterns=8, dig=15),
    "2 passes, 16 coarse patterns": dict(coarse_patterns=16, dig=30),
    "2 passes, 32 coarse patterns": dict(coarse_patterns=32, dig=60),
    "2 passes, 8 learned patterns, 1 step": dict(patterns=8, learn=1),
    "2 passes, 8 learned patterns, 3 steps": dict(patterns=8, learn=3),
    "2 passes, 16 learned patterns, 2 steps": dict(patterns=16, learn=2),
    "2 passes, 16 learned patterns, 4 steps": dict(patterns=16, learn=4),
}


def count(job):
    family, number, name, options, steps = job
    p = make("train", number, family=family)
    record = simulate(p, Setup(p, Options(**options)), moving_spot("train", number, steps), steps)
    return family, number, name, record.counts.tolist(), float(record.residuals.max())


def clock(chosen: dict, rounds: int = 4, iterations: int = 12) -> dict:
    """Milliseconds of a set-up, of an iteration, of a step without its iterations, and of all learning steps on top of that.

    The variants take turns, and the fastest turn counts, so slow moments of the machine do not favour one of them.
    """
    p = make("train", 6001, family="fibres")
    spots, shape, found = moving_spot("train", 6000, 8), p.d.shape, {}
    f = p.start + p.loads[0]
    for turn in range(rounds + 1):
        for name, options in chosen.items():
            o = Options(**options)
            setup = Setup(p, o)
            work = (np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(p.d.size, np.float32))
            V, Z = np.zeros((o.patterns, p.d.size if o.patterns else 1), np.float32), np.zeros((1, 1))
            u, r = np.zeros(shape), f.copy()
            begin = time.perf_counter()
            solve(p.d, p.x, p.y, p.z, f, u, r, setup.data, np.zeros((0, 1)), V, V, 0.0, iterations, work, False, Z, Z, Z)
            each = 1e3 * (time.perf_counter() - begin) / iterations
            record = simulate(p, setup, spots, 8)
            if turn == 0:  # Compiles.
                continue
            now = found.setdefault(name, dict(setup=[], each=[], times=[], counts=record.counts, learn=o.learn if o.patterns else 0))
            now["setup"].append(record.setup), now["each"].append(each), now["times"].append(record.times)
    out = {}
    for name, now in found.items():
        each, best = min(now["each"]), np.min(now["times"], 0)
        rest = best - each * now["counts"]
        start = max(float(np.median(rest[now["learn"]:])), 0.0)
        out[name] = dict(setup=min(now["setup"]), each=each, start=start, learning=max(float((rest[:now["learn"]] - start).sum()), 0.0))
    return out


def total(counts, times: dict, steps: int) -> float:
    """Seconds for a simulation. Steps beyond the counted ones need as many iterations as the last half of them on average."""
    counts = np.asarray(counts, float)
    iterations = counts[:steps].sum() + max(steps - len(counts), 0) * counts[len(counts) // 2:].mean()
    return 1e-3 * (times["setup"] + times["learning"] + steps * times["start"] + iterations * times["each"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("count", "clock"))
    parser.add_argument("--family", default="mixed", choices=("mixed", "fibres"))
    parser.add_argument("--layouts", type=int, nargs="+", default=list(range(6000, 6010)))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--extra", type=json.loads, default={}, help="more variants, as a JSON object of options by name")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    chosen = args.extra or {name: VARIANTS[name] for name in args.variants}
    found = json.loads(args.output.read_text()) if args.output.exists() else {}
    if args.what == "clock":
        for name, times in clock(chosen).items():
            found[name] = times
            print(name, {k: round(v, 1) for k, v in times.items()})
        args.output.write_text(json.dumps(found))
        return
    jobs = [(args.family, number, name, options, args.steps) for number in args.layouts for name, options in chosen.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        for family, number, name, counts, worst in pool.map(count, jobs):
            found.setdefault(family, {}).setdefault(name, {})[str(number)] = dict(counts=counts, worst=worst)
            args.output.write_text(json.dumps(found))


if __name__ == "__main__":
    main()
