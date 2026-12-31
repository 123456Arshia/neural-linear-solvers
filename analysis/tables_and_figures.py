"""Recomputes the numbers of the main tables from the raw runs and draws both figures. No solver is run.

    python analysis/tables_and_figures.py

Needs numpy and matplotlib. A ratio below 1 means less than the standard method. The figures go to analysis/figures.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
runs, hypre, out = root / "records/runs-3d", root / "composite/results/three/hypre-val.json", root / "analysis/figures"
out.mkdir(exist_ok=True)
PATTERNS = ("spheres", "fibres", "laminate", "grains", "blobs")
FILES = {"Design 1": ("one-0/val-140-159.json", "one-0"), "Design 2": ("three-0.json", "two-0"), "Design 3": ("three-0.json", "three-0"),
         "Constants": ("control.json", "control-0")}


def pair(name):
    """Counts per step and (set-up, solve) ms of the fastest repeat, for the standard method and the named one."""
    file, key = FILES[name]
    layouts = json.loads((runs / file).read_text())["layouts"]
    numbers, found = sorted(layouts, key=int), []
    for wanted in ("standard", key):
        counts, times = [], []
        for k in numbers:
            row = next(v for m, v in layouts[k].items() if m == wanted or (wanted != "standard" and f"/{wanted}" in m))
            both = np.array([row["setup"], row["solve"]])
            counts.append(row["counts"]), times.append(both[:, both.sum(0).argmin()])
        found += [np.array(counts), np.array(times)]
    return [int(k) for k in numbers], *found


def mean(ratio, seed=0):
    """Geometric mean with a 95% bootstrap interval over the materials."""
    logs, rng = np.log(ratio), np.random.default_rng(seed)
    pick = rng.integers(len(logs), size=(20000, len(logs)))
    return np.exp([logs.mean(), *np.percentile(logs[pick].mean(1), (2.5, 97.5))])


def medians(new, old, seed=0):
    """The change of the medians, which the rule looks at, with the same kind of interval."""
    pick = np.random.default_rng(seed).integers(len(new), size=(20000, len(new)))
    change = 1 - np.median(new[pick], 1) / np.median(old[pick], 1)
    return 100 * np.array([1 - np.median(new) / np.median(old), *np.percentile(change, (2.5, 97.5))])


stages, curves = {}, {}
for name in FILES:
    numbers, c0, t0, c, t = pair(name)
    n0, n, s0, s = c0.sum(1), c.sum(1), t0.sum(1), t.sum(1)
    stages[name] = [mean(n / n0), mean(t[:, 1] / t0[:, 1]), mean(s / s0)]
    curves[name] = [mean(c[:, :k].sum(1) / c0[:, :k].sum(1))[0] for k in range(1, 101)]
    print(f"{name}: iterations {np.median(n0)} -> {np.median(n)}, seconds {np.median(s0) / 1e3:.2f} -> {np.median(s) / 1e3:.2f}")
    print("  change of medians, %, iterations", medians(n, n0).round(1), "time", medians(s, s0).round(1))
    for what, v in zip(("iterations", "solve time", "total time"), stages[name]):
        print("  geometric mean ratio,", what, v.round(3))
    extra, gain = t[:, 0] - t0[:, 0], (t0[:, 1] - t[:, 1]) / 100
    print("  faster on", (s < s0).sum(), "| extra set-up ms", np.median(extra).round(), "| break-even steps, median", np.median(np.where(gain > 0, extra / gain, np.inf)).round())
    if name == "Design 3":
        main = numbers, n / n0, s / s0
        print("  total time with a set-up of 690 ms (no AMX)", mean((t[:, 1] + 690) / s0).round(3))
        print("  first 30 steps", mean(c[:, :30].sum(1) / c0[:, :30].sum(1)).round(3), "last 70", mean(c[:, 30:].sum(1) / c0[:, 30:].sum(1)).round(3))
        print("  share of steps with 3 or 4 iterations after step 30, standard", np.isin(c0[:, 30:], (3, 4)).mean().round(2))
        print("  by pattern", {p: (mean((n / n0)[i::5])[0].round(3), mean((s / s0)[i::5])[0].round(3)) for i, p in enumerate(PATTERNS)})
fits = {}
for file in ("whole", "wholeF"):
    rows = [json.loads(line) for line in (runs / f"{file}.log").read_text().splitlines() if line.startswith("{")]
    fits[file] = {k: mean(np.array([r[k][1] / r[k][0] for r in rows])) for k in ("first30", "last70", "count")}
    print(file, len(rows), {k: v.round(3) for k, v in fits[file].items()})
rows = {k: np.array(v) for k, v in json.loads(hypre.read_text())["rows"].items()}
for name, v in rows.items():
    total, base = v[:, 0] + 5 * v[:, 1], rows["standard"][:, 0] + 5 * rows["standard"][:, 1]
    print(name, "iterations per step", np.median(v[:, 2] / 20).round(1), "s", np.median(total / 1e3).round(1), "ratio", mean(total / base).round(2))

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
BLUE, ORANGE, GREY = "#1F5FA8", "#C4570A", "#6B6B6B"

# Figure 1: every material, and where the saving goes.
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.7), layout="constrained", width_ratios=(1.25, 1))
numbers, it, ti = main
order = np.argsort(it)
y = np.arange(20)
a.hlines(y, 100 * (it[order] - 1), 100 * (ti[order] - 1), color="#BBBBBB", lw=1.2, zorder=1)
a.plot(100 * (it[order] - 1), y, "o", ms=5, color=BLUE, label="iterations")
a.plot(100 * (ti[order] - 1), y, "D", ms=4.5, mfc="white", mec=ORANGE, mew=1.3, label="total time")
a.axvline(0, color=GREY, lw=0.8)
a.axvline(-10, color=GREY, lw=0.8, ls=(0, (4, 3)))
a.set_yticks(y, [f"{PATTERNS[numbers[i] % 5]} {numbers[i]}" for i in order], fontsize=7)
a.set(xlabel="Change against the standard method (%)", ylim=(-0.8, 19.8))
a.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, handletextpad=0.2, columnspacing=1)
labels = ("fewer iterations", "less solve time", "less total time")
for j, (name, mark, colour) in enumerate((("Design 1", "s", GREY), ("Design 2", "^", ORANGE), ("Design 3", "o", BLUE))):
    v = 100 * (1 - np.array(stages[name]))
    x = np.arange(3) + 0.13 * (j - 1)
    b.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 2], v[:, 1] - v[:, 0]], fmt=mark, ms=5, color=colour, lw=1, capsize=2, label=name)
b.axhline(10, color=GREY, lw=0.8, ls=(0, (4, 3)))
b.set_xticks(range(3), [v.replace(" ", "\n", 1) for v in labels])
b.set(ylabel="Saving, geometric mean (%)", ylim=(0, 20), xlim=(-0.4, 2.4))
b.grid(axis="y", lw=0.4, color="#DDDDDD")
b.set_axisbelow(True)
b.legend(loc="lower left", bbox_to_anchor=(-0.1, 1), ncols=3, handletextpad=0.1, columnspacing=0.7)
for ax, letter in ((a, "a"), (b, "b")):
    ax.text(-0.02, 1.10, letter, transform=ax.transAxes, weight="bold", fontsize=10, ha="right")
fig.savefig(out / "materials.pdf"), fig.savefig(out / "materials.png", dpi=200)

# Figure 2: the saving depends on how many steps are looked at.
fig, ax = plt.subplots(figsize=(4.6, 2.7), layout="constrained")
steps = np.arange(1, 101)
for name, style, colour, dy in (("Design 1", ":", GREY, 0), ("Design 2", "--", ORANGE, -0.9), ("Design 3", "-", BLUE, 0.9)):
    v = 100 * (1 - np.array(curves[name]))
    ax.plot(steps, v, style, color=colour, lw=1.6)
    ax.text(102, v[-1] + dy, name, color=colour, va="center", fontsize=8)
for k, name in ((30, "first30"), (100, "count")):
    v = 100 * (1 - fits["whole"][name])
    ax.errorbar([k], v[:1], yerr=[[v[0] - v[2]], [v[1] - v[0]]], fmt="kD", ms=4.5, lw=1, capsize=2)
ax.text(32.5, 100 * (1 - fits["whole"]["first30"][0]) + 1.6, "fitted to each material\n(ten other materials)", fontsize=8, va="center")
ax.set(xlabel="Time steps counted", ylabel="Iterations saved so far (%)", xlim=(0, 101), ylim=(0, 30))
ax.grid(axis="y", lw=0.4, color="#DDDDDD")
ax.set_axisbelow(True)
fig.savefig(out / "horizon.pdf"), fig.savefig(out / "horizon.png", dpi=200)
