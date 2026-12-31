"""Verify the two archived studies offline with Python 3.10+ and its standard library."""

import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, median
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "multigrid" / "records" / "runs-3d"
LAYOUTS = {str(i) for i in range(140, 160)}

# Each comparison uses the standard method timed in the same session.
SESSIONS = {
    "Design 1": ("one-0/val-140-159.json", "one-0", 3),
    "Design 2": ("three-0.json", "two-0-b", 5),
    "Design 3": ("three-0.json", "three-0-b", 5),
    "Constants": ("control.json", "control-0", 3),
}
# Baseline seconds, median iterations and seconds, reductions (%), geometric ratios, wins.
EXPECTED = {
    "Design 1": (4.11, 412.5, 3.95, 7.4, 4.0, 0.904, 0.942, 17),
    "Design 2": (4.05, 404.5, 3.95, 9.2, 2.5, 0.847, 0.921, 18),
    "Design 3": (4.05, 402.5, 3.98, 9.7, 1.8, 0.844, 0.916, 16),
    "Constants": (4.01, 431.5, 3.97, 3.1, 1.0, 0.974, 0.993, 12),
}


def verify_warm_starts():
    for args in (
        ("-I", "verify.py"),
        ("-I", "scripts/sensitivity.py", "--check"),
        ("-I", "scripts/report_tables.py", "--check"),
        ("-E", "-m", "scripts.benchmark_view", "--check"),
    ):
        subprocess.run([sys.executable, "-B", "-S", *args], cwd=ROOT / "warm-starts", check=True)


def totals(layouts, method, repeats):
    iterations, times = [], []
    for layout, methods in layouts.items():
        row = methods[method]
        where = f"layout {layout}, {method}"
        counts, setup, solve = row["counts"], row["setup"], row["solve"]
        if len(counts) != 100 or any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError(f"{where}: invalid iteration counts")
        if not 0 <= row["worst"] <= 1e-8:
            raise ValueError(f"{where}: invalid residual or failure to converge")
        if len(setup) != repeats or len(solve) != repeats or any(
            not math.isfinite(t) or t <= 0 for t in setup + solve
        ):
            raise ValueError(f"{where}: invalid repeat timings")
        iterations.append(sum(counts))
        # Take both components from the same repeat.
        times.append(min(a + b for a, b in zip(setup, solve)) / 1000)
    return iterations, times


def verify_multigrid_files():
    folder = ROOT / "multigrid"
    entries = (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if not entries:
        raise ValueError("Empty multigrid checksum manifest")
    for line in entries:
        expected, path = line.split("  ", 1)
        if hashlib.sha256((folder / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Multigrid checksum mismatch for {path}")
    print(f"Verified {len(entries)} multigrid data files and checkpoints.")


def verify_multigrid():
    print("3D multigrid validation, 20 materials × 100 time steps")
    for name, (filename, key, repeats) in SESSIONS.items():
        run = json.loads((RUNS / filename).read_text(encoding="utf-8"))
        layouts = run["layouts"]
        if (run["split"], run["family"], run["n"], run["steps"]) != ("val", "mixed", 64, 100):
            raise ValueError(f"{filename}: wrong simulation settings")
        if layouts.keys() != LAYOUTS or run.get("repeats", repeats) != repeats:
            raise ValueError(f"{filename}: wrong validation materials or repeat count")

        n0, t0 = totals(layouts, "standard", repeats)
        n, t = totals(layouts, f"/tmp/runs/{key}/best.pt", repeats)
        fewer = 100 * (1 - median(n) / median(n0))
        faster = 100 * (1 - median(t) / median(t0))
        wins = sum(a < b for a, b in zip(t, t0))
        actual = (
            round(median(t0), 2), median(n), round(median(t), 2), round(fewer, 1), round(faster, 1),
            round(geometric_mean(a / b for a, b in zip(n, n0)), 3),
            round(geometric_mean(a / b for a, b in zip(t, t0)), 3), wins,
        )
        if median(n0) != 445.5 or actual != EXPECTED[name]:
            raise ValueError(f"{name}: expected baseline 445.5 and {EXPECTED[name]}, got {median(n0)} and {actual}")
        if fewer >= 10 and faster >= 10:
            raise ValueError(f"{name}: unexpected pass of both 10% thresholds")
        print(f"  {name}: median iterations down {fewer:.1f}%, median time down {faster:.1f}%, faster on {wins}/20")
    print("Verified both studies. No 3D design reached both 10% thresholds.")


if __name__ == "__main__":
    try:
        verify_warm_starts()
        verify_multigrid_files()
        verify_multigrid()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Verification failed: {error}")
