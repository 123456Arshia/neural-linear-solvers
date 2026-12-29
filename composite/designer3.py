"""The network that sets the numbers of the conditioner in composite.solver3. It looks at each material once.

    net = Designer(width=32, blocks=2)
    setup = Setup(problem, options, **design(net))

Every grid is cut into blocks of 2 x 2 x 2 cells, the unit that interpolation works on. For every block of the finest grid the
network sees how strongly its cells are coupled to their neighbours and to their own heat capacity, and the standard
interpolation weights. It answers with two relaxations for each cell, one for each smoothing pass, and with factors on the
weights. A second network does the same for all coarser grids. With every answer at zero, the conditioner is the tuned standard
one. Relaxations stay between 0 and 2, so CG always gets a symmetric positive definite conditioner.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from heat.fast import jit

INNER = np.s_[1:-1, 1:-1, 1:-1]
SWING = (0.8, 1.15, 1.3, 0.9)  # The relaxations of the tuned standard method: first pass (first colour, second colour), second pass.
# The weights in use, as (cell of the block, corner). A cell that stays on the coarse grid has a fixed weight of one.
PAIRS = np.array([(cell, q) for cell in range(1, 8) for q in range(8) if q & ~cell == 0])
GROUPS = [[i for i, (c, _) in enumerate(PAIRS) if c == cell] for cell in range(1, 8)]
FINE_INPUTS, COARSE_INPUTS = 8 * 7 + len(PAIRS), 8 * 27 + len(PAIRS)


@jit
def root(v):
    return np.sqrt(np.sqrt(v)) if v > 0 else -np.sqrt(np.sqrt(-v))


@jit
def two_roots(row, target):
    for c in range(len(target)):
        target[c] = np.sqrt(np.sqrt(np.abs(row[c]))) * np.sign(row[c])


@jit
def fine_inputs(d, x, y, z, mass, W, pairs, out):
    """Goes channel by channel through a row of blocks, in float32, so that the roots of many cells are taken at once."""
    m = (d.shape[0] - 2) // 2
    rows = np.zeros((7, m), np.float32)
    for a in range(m):
        for b in range(m):
            e = 0
            for cell in range(8):
                i, j, h = 2 * a + 1 + (cell >> 2), 2 * b + 1 + (cell >> 1 & 1), 1 + (cell & 1)
                D, X, Y, Y0, Z, Z0, M = d[i, j], x[i, j], y[i, j], y[i, j - 1], z[i, j], z[i - 1, j], mass[i, j]
                for c in range(m):
                    k = 2 * c + h
                    s = 1 / D[k]
                    rows[0, c], rows[1, c], rows[2, c], rows[3, c] = s * X[k - 1], s * X[k], s * Y0[k], s * Y[k]
                    rows[4, c], rows[5, c], rows[6, c] = s * Z0[k], s * Z[k], s * M[k]
                for t in range(7):
                    two_roots(rows[t], out[e, a, b])
                    e += 1
            for p in range(len(pairs)):
                cell, q = pairs[p]
                i, j, h = 2 * a + 1 + (cell >> 2), 2 * b + 1 + (cell >> 1 & 1), 1 + (cell & 1)
                for c in range(m):
                    rows[0, c] = W[i, j, 2 * c + h, q]
                two_roots(rows[0], out[e + p, a, b])


@jit
def coarse_inputs(C, mass, W, pairs, out):
    m = (mass.shape[0] - 2) // 2
    for a in range(m):
        for b in range(m):
            for c in range(m):
                e = 0
                for cell in range(8):
                    i, j, k = 2 * a + 1 + (cell >> 2), 2 * b + 1 + (cell >> 1 & 1), 2 * c + 1 + (cell & 1)
                    s = 1 / C[i, j, k, 13]
                    for t in range(27):
                        out[e + t, a, b, c] = root(s * (mass[i, j, k] if t == 13 else C[i, j, k, t]))
                    e += 27
                for p in range(len(pairs)):
                    cell, q = pairs[p]
                    out[e + p, a, b, c] = root(W[2 * a + 1 + (cell >> 2), 2 * b + 1 + (cell >> 1 & 1), 2 * c + 1 + (cell & 1), q])


@jit
def take(W, pairs, out):
    m = (W.shape[0] - 2) // 2
    for a in range(m):
        for b in range(m):
            for p in range(len(pairs)):
                cell, q = pairs[p]
                line, h = W[2 * a + 1 + (cell >> 2), 2 * b + 1 + (cell >> 1 & 1)], 1 + (cell & 1)
                for c in range(m):
                    out[p, a, b, c] = line[2 * c + h, q]


@jit
def put(values, pairs, W):
    m = (W.shape[0] - 2) // 2
    for a in range(m):
        for b in range(m):
            for p in range(len(pairs)):
                cell, q = pairs[p]
                line, h = W[2 * a + 1 + (cell >> 2), 2 * b + 1 + (cell >> 1 & 1)], 1 + (cell & 1)
                for c in range(m):
                    line[2 * c + h, q] = values[p, a, b, c]


def join(v):
    """(8 * count, m, m, m) values of the cells of every block as (count, 2m, 2m, 2m) fields."""
    m = v.shape[-1]
    return v.reshape(-1, 2, 2, 2, m, m, m).permute(0, 4, 1, 5, 2, 6, 3).reshape(-1, 2 * m, 2 * m, 2 * m)


class Residual(nn.Module):
    def __init__(self, width: int, groups: int = 1):
        super().__init__()
        self.body = nn.Sequential(nn.ReLU(), nn.Conv3d(width, width, 3, padding=1, groups=groups), nn.ReLU(), nn.Conv3d(width, width, 1))

    def forward(self, x, guide=None):
        return x + self.body(x if guide is None else x * (1 + guide[0]) + guide[1])


class Constants(nn.Module):
    """The control without a network: the same answer for every block, tuned in the same training."""

    def __init__(self, outputs: int):
        super().__init__()
        self.values = nn.Parameter(torch.zeros(outputs))

    def forward(self, x):
        return self.values[None, :, None, None, None].expand(-1, -1, *x.shape[2:])


def stack(inputs: int, width: int, blocks: int, outputs: int, groups: int = 1) -> nn.Module:
    if width == 0:
        return Constants(outputs)
    net = nn.Sequential(nn.Conv3d(inputs, width, 1), *[Residual(width, groups) for _ in range(blocks)], nn.ReLU(), nn.Conv3d(width, outputs, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def guide(width: int, blocks: int) -> nn.Module:
    net = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, 2 * width * blocks))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Designer(nn.Module):
    """A width of 0 gives constants instead of a network. coarse_width None leaves the coarse grids standard.
        spread adds inputs on a log scale: how far heat spreads from each cell in one time step.
        logs adds all couplings on a log scale instead, so that small ones can be told apart. groups splits the wide layers.
        own gives each of the first own coarse grids a network of its own, and passes down what was learned about the grid above:
        a cell of a coarse grid is a block of the grid above. The later grids share the last of these networks.
        whole lets a summary of the entire grid scale and shift the features of every block.
        half computes the layers in bfloat16, which processors with matrix units (AMX) do several times faster."""

    def __init__(self, width: int = 32, blocks: int = 3, coarse_width: int | None = 32, coarse_blocks: int = 2,
                 spread: bool = False, logs: bool = False, groups: int = 1, own: int = 0,
                 half: bool = False, whole: bool = False):
        super().__init__()
        self.settings = dict(width=width, blocks=blocks, coarse_width=coarse_width, coarse_blocks=coarse_blocks, spread=spread,
                             logs=logs, groups=groups, own=own, half=half, whole=whole)
        more = [8 * 7, 8 * 27] if logs else [8 * spread] * 2
        self.fine = stack(FINE_INPUTS + more[0], width, blocks, 16 + len(PAIRS), groups)
        self.coarse, self.above = None, None
        coarse = lambda: stack(COARSE_INPUTS + more[1], coarse_width, coarse_blocks, 8 + len(PAIRS), 1 if own else groups)
        if own:
            self.coarse = nn.ModuleList([coarse() for _ in range(own)])
            self.down = nn.ModuleList([nn.Conv3d(coarse_width if k else width, coarse_width, 2, stride=2) for k in range(own)])
        elif coarse_width is not None:
            self.coarse = coarse()
        if whole:
            self.guide = nn.ModuleList([guide(width, blocks)] + [guide(coarse_width, coarse_blocks) for _ in range(max(own, 1))])
        if half:
            self.to(memory_format=torch.channels_last_3d)
        first = torch.tensor([bin(cell).count("1") % 2 == 0 for cell in range(8)])  # The colour that is smoothed first.
        base = [torch.where(first, SWING[2 * k], SWING[2 * k + 1]) for k in range(2)]
        self.register_buffer("base", torch.cat([torch.log(s / (2 - s)) for s in base])[:, None, None, None])

    def look(self, k: int, x):
        if not self.settings["half"]:
            return self.layers(k, x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            x = x.to(torch.bfloat16).to(memory_format=torch.channels_last_3d)  # One after the other is much faster.
            return self.layers(k, x).float().contiguous()

    def layers(self, k: int, x):
        own, whole = self.settings["own"], self.settings["whole"]
        here = min(k, max(own, 1))
        net = self.fine if k == 0 else self.coarse[here - 1] if own else self.coarse
        if isinstance(net, Constants):
            return net(x)
        x = net[0](x)
        if own and k:
            x = x + self.down[here - 1](self.above)
        guides = [None] * (len(net) - 3)
        if whole:
            with torch.autocast("cpu", enabled=False):
                found = torch.cat([x.mean((2, 3, 4)), x.amax((2, 3, 4)), x.amin((2, 3, 4))], 1).float()
                guides = self.guide[here](found).view(len(guides), 2, 1, -1, 1, 1, 1).to(x.dtype)
        for block, by in zip(net[1:-2], guides):
            x = block(x, by)
        self.above = net[-2](x)
        return net[-1](self.above)

    def forward(self, k: int, inputs, W):
        """inputs and standard weights of one grid, as (channels, m, m, m). Returns relaxations of the cells and new weights."""
        if self.settings["logs"]:  # The couplings were sent as fourth roots.
            own = inputs[:8 * (27 if k else 7)]
            inputs = torch.cat([inputs, -torch.log10(own.abs().clamp_min(1e-2))])  # 0 for the full diagonal, 2 for 1e-8 of it.
        elif self.settings["spread"]:  # The heat capacity of a cell over its diagonal was sent as a fourth root.
            own = inputs[13:8 * 27:27] if k else inputs[6:8 * 7:7]
            inputs = torch.cat([inputs, -1.2 * torch.log10(own.clamp_min(1e-3))])
        raw = self.look(k, inputs[None])[0]
        count = 8 if k else 16
        relax = 2 * torch.sigmoid(raw[:count] if k else raw[:count] + self.base)
        grow = W * torch.exp(3 * torch.tanh(raw[count:] / 3))
        parts = []
        for group in GROUPS:  # The weights of one cell keep the sum of their sizes.
            a, b = group[0], group[-1] + 1
            whole, size = W[a:b].abs().sum(0, keepdim=True), grow[a:b].abs().sum(0, keepdim=True)
            parts.append(grow[a:b] * (whole / size.clamp_min(1e-30)))
        return join(relax), torch.cat(parts)


class Hands:
    """Lets the network act on a set-up. choose and passes are what composite.solver3.Setup and composite.gradient3 expect.

    With learn, the network's answers are kept in self.answers, so that gradients can be sent back into it."""

    def __init__(self, net: Designer, learn: bool = False):
        self.net, self.learn, self.fields, self.answers = net, learn, None, {}

    def choose(self, k, matrix, mass, loss, W):
        ones = np.ones(tuple(n - 2 for n in mass.shape), np.float32)
        if k and self.net.coarse is None:
            return ones
        m = ones.shape[0] // 2
        inputs, old = np.empty((COARSE_INPUTS if k else FINE_INPUTS, m, m, m), np.float32), np.empty((len(PAIRS), m, m, m), np.float32)
        coarse_inputs(matrix, mass, W, PAIRS, inputs) if k else fine_inputs(*matrix, mass, W, PAIRS, inputs)
        take(W, PAIRS, old)
        with torch.set_grad_enabled(self.learn):
            relax, new = self.net(k, torch.from_numpy(inputs), torch.from_numpy(old))
        self.answers[k] = relax, new
        put(new.detach().numpy(), PAIRS, W)
        if k == 0:
            self.fields = relax.detach().numpy()
            return ones
        return relax.detach().numpy()[0]

    def passes(self):
        return self.fields

    def send_back(self, gradients):
        """gradients is what composite.gradient3.Gradient.finish returns."""
        passes, relax, weights = gradients
        outputs, slopes = [], []
        for k, (r, new) in self.answers.items():
            g = np.empty(new.shape, np.float32)
            take(np.pad(weights[k], ((1, 1), (1, 1), (1, 1), (0, 0))), PAIRS, g)
            outputs += [r, new]
            slopes += [torch.from_numpy(np.stack(passes) if k == 0 else relax[k][None]).float(), torch.from_numpy(g)]
        torch.autograd.backward(outputs, slopes)


def design(net: Designer) -> dict:
    """The arguments of composite.solver3.Setup that put the network to work."""
    hands = Hands(net)
    return dict(choose=hands.choose, passes=hands.passes)
