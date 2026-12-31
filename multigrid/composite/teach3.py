"""Train the network of composite.designer3 on one machine without a GPU.

    python -m composite.teach3 data --split train --first 20000 --count 600 --output data/starts
    python -m composite.teach3 train --data data/starts --output runs/first --updates 4000 --seed 0

data runs the first 25 time steps of a simulation for each material and keeps the residuals that four of the solves start from.
train runs CG from these residuals with the network's conditioner and makes the residual fall faster. The gradient goes through
the CG run and the whole conditioner. Four processes handle one material each per update.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from composite.designer3 import SWING, Designer, Hands
from composite.gradient3 import Gradient
from composite.problems3 import INNER, make, moving_spot
from composite.rollout3 import Matrix, crossing, fall, starts
from composite.solver3 import Options, Setup

RUN = 25


def prepare(job) -> None:
    split, number, family, n, window, folder, length = job
    path = Path(folder) / f"{split}-{family}-{number}.npz"
    if path.exists():
        return
    p, rng = make(split, number, n, window, family), np.random.default_rng(number)
    if len(np.unique(p.k)) == 1:  # A window that lies inside one material teaches nothing.
        return
    if length == RUN:  # As for designs 1 and 2, which only saw the first steps of a simulation.
        keep = [0, int(rng.integers(1, 5)), int(rng.integers(5, 13)), int(rng.integers(13, RUN))]
    else:  # Every quarter of these holds a similar share of the CG steps of a whole simulation.
        ends = [0, length // 10, 3 * length // 10, 13 * length // 20, length]
        keep = [int(rng.integers(a, b)) for a, b in zip(ends, ends[1:])]
    spots = moving_spot(split, number, length, window or n, n / (window or n))
    found = starts(p, Setup(p, Options(swing=SWING)), spots, keep[-1] + 1, keep)
    more = dict(matrix=np.stack([v[INNER] for v in (p.d, p.x, p.y, p.z)])) if window else {}
    np.savez_compressed(path, r=np.stack([r[INNER] for r, _, _ in found]).astype(np.float32), whole=[w for _, w, _ in found],
                        steps=[k for _, _, k in found], **more)


def load(path: Path):
    split, family, number = path.stem.split("-")
    saved = np.load(path)
    if "matrix" in saved:
        p = SimpleNamespace(**{name: np.pad(v, 1) for name, v in zip("dxyz", saved["matrix"])})
    else:
        p = make(split, int(number), saved["r"].shape[-1], family=family)
    return p, [(np.pad(r.astype(float), 1), float(w), int(k)) for r, w, k in zip(saved["r"], saved["whole"], saved["steps"])]


NET = None


def network(settings, state):
    """One network per process, with new numbers in every call."""
    global NET
    torch.set_num_threads(1)
    if NET is None or NET.settings != settings:
        NET = Designer(**settings)
    NET.load_state_dict(state)
    return NET


def slope(job):
    """The losses of some materials, with two solves of each, and the sum of their gradients."""
    settings, state, materials = job
    net, losses = network(settings, state), []
    net.zero_grad()
    for path, picks in materials:
        p, found = load(path)
        hands, matrix = Hands(net, learn=True), Matrix(p)
        run = Gradient(p, hands.passes, hands.choose)
        losses.append(0.0)
        for i in picks:
            start = found[i]
            steps = min(max(start[2] - 1, 3), 9)
            v = fall(run, matrix, start, steps)
            loss = -torch.log((v[0] - v[-2:].mean()) / (steps - 0.5)) / len(picks)  # The mean fall per CG step, on a log scale.
            loss.backward()
            losses[-1] += loss.item()
        hands.send_back(run.finish())
    return losses, [torch.zeros_like(q) if q.grad is None else q.grad.clone() for q in net.parameters()]  # Small cubes have fewer grids.


def measure(job):
    """CG steps with a fraction, for every stored solve of one material. Without settings, for the standard method."""
    settings, state, path = job
    torch.set_num_threads(1)
    p, found = load(path)
    hands = Hands(network(settings, state) if settings else Designer(width=0, coarse_width=None))
    run, matrix, out = Gradient(p, hands.passes, hands.choose), Matrix(p), []
    with torch.no_grad():
        for start in found:
            out.append(crossing(fall(run, matrix, start, start[2] + 3)))
            run.tape.clear()
    return out


class Muon(torch.optim.Optimizer):
    """The optimiser known as Muon, with steps of equal size in all directions of a layer: the averaged gradient, seen as a matrix, is replaced
    by the nearest matrix with orthonormal rows or columns. With hold, every layer keeps the size it started with. Without it,
    the noise of small batches makes the layers grow during a long training."""

    def __init__(self, params, lr, momentum=0.95, hold=False):
        super().__init__(params, dict(lr=lr, momentum=momentum, hold=hold))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for q in group["params"]:
                v = self.state[q].setdefault("average", torch.zeros_like(q))
                v.mul_(group["momentum"]).add_(q.grad)
                g = (q.grad + group["momentum"] * v).double()
                g = g.reshape(-1)[q.place].view(6 * len(q), -1) if hasattr(q, "place") else g.flatten(1)  # The full layer.
                size2, U = torch.linalg.eigh(g @ g.T)  # Layers have at least as many columns as rows.
                nearest = (U * size2.clamp_min(1e-12 * size2[-1] + 1e-60).rsqrt()) @ (U.T @ g)
                size = q.norm()
                q.sub_(group["lr"] * nearest[:len(q)].reshape(q.shape).to(q))
                if group["hold"]:
                    q.mul_(size / q.norm())


def optimisers(net, args):
    """Adam for everything, or Muon for the layers in the middle and Adam for the rest."""
    middle = [q for name, q in net.named_parameters() if args.muon and ".body." in name and name.endswith("weight")]
    ids = {id(q) for q in middle}
    found = [torch.optim.Adam([q for q in net.parameters() if id(q) not in ids], lr=args.rate)]
    return found + ([Muon(middle, args.muon, hold=args.hold)] if middle else [])


def train(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    settings = dict(width=args.width, blocks=args.blocks, coarse_width=args.coarse_width, coarse_blocks=args.coarse_blocks, spread=args.spread,
                    logs=args.logs, groups=args.groups, own=args.own, half=args.half, whole=args.whole, alike=args.alike)
    net = Designer(**settings)
    if args.start:
        net.load_state_dict(torch.load(args.start, weights_only=False)["state"])
    tools = optimisers(net, args)
    shape = lambda u: min(1, (u + 1) / 50) * 0.5 * (1 + math.cos(math.pi * u / args.updates))
    schedules = [torch.optim.lr_scheduler.LambdaLR(tool, shape) for tool in tools]
    files, judges = sorted(args.data.glob("train-*.npz")), sorted((args.judge_data or args.data).glob("val-*.npz"))[:args.judges]
    first, log, best, begin, average = 0, [], np.inf, time.time(), None
    last = args.output / "last.pt"
    if last.exists():
        saved = torch.load(last, weights_only=False)
        net.load_state_dict(saved["state"])
        for tool, state in zip(tools + schedules, saved["tools"]):
            tool.load_state_dict(state)
        first, log, best, rng = saved["update"], saved["log"], saved["best"], saved["rng"]
        average = saved["average"]
    with ProcessPoolExecutor(args.workers) as pool:
        plain = np.array([np.mean(v) for v in pool.map(measure, [(None, None, f) for f in judges])])
        losses = []
        for update in range(first, args.updates + 1):
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            keep = min(0.99, (1 + update) / (10 + update))  # A running average of the network, which removes much of the noise.
            average = {k: keep * average[k] + (1 - keep) * v for k, v in state.items()} if average else state
            if update % args.every == 0:
                ratios = []
                for which in (state, average):
                    now = np.array([np.mean(v) for v in pool.map(measure, [(settings, which, f) for f in judges])])
                    ratios.append(float(np.exp(np.log(now / plain).mean())))
                    if ratios[-1] < best:
                        best = ratios[-1]
                        torch.save(dict(settings=settings, state=which, update=update, ratio=best), args.output / "best.pt")
                log.append(dict(update=update, loss=float(np.mean(losses or [np.nan])), ratio=ratios[0], averaged=ratios[1], minutes=(time.time() - begin) / 60))
                print(json.dumps(log[-1]), flush=True)
                losses = []
                torch.save(dict(settings=settings, state=state, average=average, tools=[tool.state_dict() for tool in tools + schedules],
                                update=update, log=log, best=best, rng=rng), last)
                (args.output / "log.json").write_text(json.dumps(log))
            if update == args.updates:
                break
            batch = [(files[rng.integers(len(files))], rng.choice(4, 2, replace=False)) for _ in range(args.batch)]
            found = list(pool.map(slope, [(settings, state, batch[i::args.workers]) for i in range(min(args.workers, args.batch))]))
            losses.append(np.mean(sum([part for part, _ in found], [])))
            for q, *slopes in zip(net.parameters(), *[g for _, g in found]):
                q.grad = torch.stack(slopes).sum(0) / args.batch
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
            for tool in tools + schedules:
                tool.step()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("data", "train"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--family", default="mixed")
    parser.add_argument("--first", type=int, default=20000)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--n", type=int, default=64, help="cells per side of the materials that data makes")
    parser.add_argument("--window", type=int, help="cells per side of a cube that is cut out of each of them")
    parser.add_argument("--length", type=int, default=RUN, help="time steps of the simulations that the solves are taken from")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--judge-data", type=Path, help="where the watching layouts are, if not in --data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=Path, help="begin with the network of this file")
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--every", type=int, default=200)
    parser.add_argument("--judges", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--coarse-width", type=int, default=32)
    parser.add_argument("--coarse-blocks", type=int, default=2)
    parser.add_argument("--spread", action="store_true")
    parser.add_argument("--logs", action="store_true")
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--own", type=int, default=0, help="networks for the coarse grids, one each, that also see the grid above")
    parser.add_argument("--half", action="store_true", help="layers in bfloat16")
    parser.add_argument("--whole", action="store_true", help="a summary of the entire grid guides every block")
    parser.add_argument("--alike", type=int, default=0, help="treat the three axes alike: 1 on the finest grid, 2 on all grids")
    parser.add_argument("--muon", type=float, default=0.0, help="step size of Muon for the middle layers, 0 for Adam everywhere")
    parser.add_argument("--hold", action="store_true", help="keep the size of the middle layers")
    args = parser.parse_args()
    if args.what == "train":
        return train(args)
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, [(args.split, k, args.family, args.n, args.window, args.output, args.length) for k in range(args.first, args.first + args.count)]))


if __name__ == "__main__":
    main()
