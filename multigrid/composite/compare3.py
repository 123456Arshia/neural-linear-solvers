"""Whole simulations with standard methods and with trained networks, timed alone on one CPU thread.

    python -m composite.compare3 run --split val --layouts 140:160 --networks runs/a/best.pt runs/b/best.pt --output found.json
    python -m composite.compare3 outside --program ./hypre_reference --split train --layouts 6000:6010 --steps 30
    python -m composite.compare3 table found.json

The methods take turns within every layout, and the fastest of the repeats counts for each of them. The time of a network is part
of its set-up. A run that was stopped goes on where it was when the same command is given again. The row "best standard method, chosen
afterwards" takes the fastest standard method of every layout, which nobody can do beforehand. The first entry of METHODS is the baseline of problem A in PROTOCOL3.md, the others show that it is a fair choice.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from composite.designer3 import SWING, Designer, design, settle
from composite.problems3 import INNER, make, moving_spot
from composite.solver3 import Options, Setup, add_spot, simulate

METHODS = {
    "standard": Options(swing=SWING),
    "standard, one relaxation": Options(),
    "standard, W-cycle": Options(swing=SWING, twice_from=1),
    "standard, grids that follow the material": Options(swing=SWING, follow=0.02),
}


def layouts(text: str) -> list[int]:
    a, b = map(int, text.split(":"))
    return list(range(a, b))


def once(p, spots, steps: int, options: Options, net) -> tuple[float, float, list[int], float]:
    record = simulate(p, Setup(p, options, **(design(net) if net else {})), spots, steps)
    return record.setup, float(record.times.sum()), record.counts.tolist(), float(record.residuals.max())


def load(path: Path) -> Designer:
    saved = torch.load(path, weights_only=False)
    net = Designer(**saved["settings"])
    net.load_state_dict(saved["state"])
    return settle(net)


def run(args) -> None:
    torch.set_num_threads(1)
    methods = {name: (METHODS[name], None) for name in args.methods}
    methods |= {str(path): (Options(), load(path)) for path in args.networks}
    warm = make("train", 0, args.n)
    for options, net in methods.values():  # Compile and touch everything once.
        once(warm, moving_spot("train", 0, 5, args.n), 5, options, net)
    found = dict(split=args.split, family=args.family, n=args.n, steps=args.steps, repeats=args.repeats, methods=list(methods), layouts={})
    if args.output.exists():
        before = json.loads(args.output.read_text())
        if {**before, "layouts": {}} != found:
            raise SystemExit(f"{args.output} belongs to other settings")
        found = before
    for number in args.layouts:
        if str(number) in found["layouts"]:
            continue
        p = make(args.split, number, args.n, family=args.family)
        spots, rows = moving_spot(args.split, number, args.steps, args.n), {}
        for turn in range(args.repeats):
            names = list(methods)
            for name in names[turn % len(names):] + names[:turn % len(names)]:
                setup, solve, counts, worst = once(p, spots, args.steps, *methods[name])
                row = rows.setdefault(name, dict(setup=[], solve=[], counts=counts, worst=worst))
                row["setup"].append(setup), row["solve"].append(solve)
        found["layouts"][str(number)] = rows
        args.output.write_text(json.dumps(found))


def whole(row: dict) -> float:
    return min(a + b for a, b in zip(row["setup"], row["solve"]))


AFTERWARDS = "best standard method, chosen afterwards"


def summary(found: dict, base: str = "standard") -> list[dict]:
    """For each method: medians, and the ratio to the baseline as a geometric mean over the layouts with a 95% interval."""
    rng, rows = np.random.default_rng(0), []
    names = list(next(iter(found["layouts"].values())))
    usual = [name for name in names if name in METHODS]
    if len(usual) > 1:
        found = {**found, "layouts": {k: {**l, AFTERWARDS: min((l[name] for name in usual), key=whole)} for k, l in found["layouts"].items()}}
        names.insert(len(usual), AFTERWARDS)
    for name in names:
        counts = np.array([[sum(l[m]["counts"]) for m in (name, base)] for l in found["layouts"].values()], float)
        times = np.array([[whole(l[m]) for m in (name, base)] for l in found["layouts"].values()])
        ratio = [np.log(v[:, 0] / v[:, 1]) for v in (counts, times)]
        pick = rng.integers(len(counts), size=(4000, len(counts)))
        rows.append(dict(
            name=name, iterations=float(np.median(counts[:, 0])), seconds=float(np.median(times[:, 0])) / 1e3,
            fewer=1 - float(np.median(counts[:, 0]) / np.median(counts[:, 1])), faster=1 - float(np.median(times[:, 0]) / np.median(times[:, 1])),
            ratios=[float(np.exp(r.mean())) for r in ratio], spread=[np.exp(np.percentile(r[pick].mean(1), (2.5, 97.5))).tolist() for r in ratio],
            setup=float(np.median([min(l[name]["setup"]) for l in found["layouts"].values()])),
            worst=max(l[name]["worst"] for l in found["layouts"].values()), wins=int((ratio[1] < 0).sum()), layouts=len(counts)))
    return rows


def table(found: dict) -> str:
    out = ["| Method | Iterations | Total s | Set-up ms | Fewer iterations | Less time | Ratio of iterations (95%) | Ratio of time (95%) | Faster on | Largest residual |",
           "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in summary(found):
        a, b = (f"{v:.3f} ({s[0]:.3f} to {s[1]:.3f})" for v, s in zip(r["ratios"], r["spread"]))
        out.append(f"| {r['name']} | {r['iterations']:.0f} | {r['seconds']:.2f} | {r['setup']:.0f} | {100 * r['fewer']:.1f}% | {100 * r['faster']:.1f}% | {a} | {b} "
                   f"| {r['wins']} of {r['layouts']} | {r['worst']:.1e} |")
    return "\n".join(out)


OUTSIDE = {"hypre PFMG": ("pfmg", "2"), "hypre BoomerAMG, 0.25": ("boomer", "25"), "hypre BoomerAMG, 0.5": ("boomer", "50")}


def outside(args) -> None:
    """hypre on the same time steps. It starts from the same guesses and stops at the same true residual."""
    rows, options = {name: [] for name in ("standard", *OUTSIDE)}, METHODS["standard"]
    warm = make("train", 0, args.n)
    once(warm, moving_spot("train", 0, 3, args.n), 3, options, None)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "steps.bin"
        for number in args.layouts:
            p = make(args.split, number, args.n, family=args.family)
            spots, past = moving_spot(args.split, number, args.steps, args.n), [p.start] * 3
            setup = Setup(p, options)
            with path.open("wb") as file:
                np.array([args.n, args.steps], np.int64).tofile(file)
                for part in (p.d, p.x, p.y, p.z):
                    np.ascontiguousarray(part[INNER]).tofile(file)
                record = simulate(p, setup, spots, args.steps, keep=lambda f, u: (np.ascontiguousarray(f[INNER]).tofile(file), np.ascontiguousarray(u[INNER]).tofile(file)))
            record = simulate(p, setup, spots, args.steps)
            rows["standard"].append([float(v) for v in (record.setup, record.times.sum(), record.counts.sum(), record.residuals.max())])
            for name, method in OUTSIDE.items():
                done = subprocess.run([args.program.resolve(), path, *method, "1e-8"], capture_output=True, text=True, check=True, env=os.environ | {"OMP_NUM_THREADS": "1"})
                rows[name].append([float(v) for v in done.stdout.split()[-4:]])
            if args.output:
                args.output.write_text(json.dumps(dict(split=args.split, family=args.family, n=args.n, steps=args.steps, rows=rows)))
    print(f"| Conditioner for CG, {args.family}, {args.steps} steps | Iterations per step | ms per iteration | Set-up ms | Seconds for 100 steps | Largest residual |\n|:--|--:|--:|--:|--:|--:|")
    for name, v in rows.items():
        a, b, c, worst = np.array(v).T
        print(f"| {name} | {np.median(c) / args.steps:.1f} | {np.median(b / c):.1f} | {np.median(a):.0f} | {np.median(a + b * 100 / args.steps) / 1e3:.1f} | {worst.max():.1e} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("run", "outside", "table"))
    parser.add_argument("found", type=Path, nargs="?")
    parser.add_argument("--split", default="val")
    parser.add_argument("--family", default="mixed")
    parser.add_argument("--layouts", type=layouts, default=[])
    parser.add_argument("--methods", nargs="*", default=["standard"])
    parser.add_argument("--networks", type=Path, nargs="*", default=[])
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--program", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.what == "table":
        print(table(json.loads(args.found.read_text())))
    else:
        (run if args.what == "run" else outside)(args)


if __name__ == "__main__":
    main()
