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

import itertools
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
    rows = np.zeros((27, m), np.float32)
    for a in range(m):
        for b in range(m):
            for cell in range(8):
                i, j, h = 2 * a + 1 + (cell >> 2), 2 * b + 1 + (cell >> 1 & 1), 1 + (cell & 1)
                for c in range(m):
                    line, s = C[i, j, 2 * c + h], 1 / C[i, j, 2 * c + h, 13]
                    for t in range(27):
                        rows[t, c] = s * line[t]
                    rows[13, c] = s * mass[i, j, 2 * c + h]
                for t in range(27):
                    two_roots(rows[t], out[27 * cell + t, a, b])
            for p in range(len(pairs)):
                cell, q = pairs[p]
                i, j, h = 2 * a + 1 + (cell >> 2), 2 * b + 1 + (cell >> 1 & 1), 1 + (cell & 1)
                for c in range(m):
                    rows[0, c] = W[i, j, 2 * c + h, q]
                two_roots(rows[0], out[216 + p, a, b])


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


# The three axes of space are alike: if a material is turned so that its axes trade places, the best numbers turn with it.
# TURNS lists the six ways to do that. Turn g moves the offset v to v[TURNS[g]].
TURNS = np.array(list(itertools.permutations(range(3))))


def turned(vectors, base: int, low: int = 0):
    """For every turn, where it moves each of the vectors, as numbers in the given base. vectors is (count, 3)."""
    return np.stack([(vectors[:, t] - low) @ np.array([base * base, base, 1]) for t in TURNS])


def bits(cells):
    return np.stack([cells >> 2, cells >> 1 & 1, cells & 1], -1)


# BACK[g, h] is the turn that g has to follow to make h.
BACK = np.array([[next(i for i, u in enumerate(TURNS) if (u[TURNS[g]] == h).all()) for h in TURNS] for g in range(6)])


def grid_turns(logs: bool, coarse: bool = False):
    """Where each turn moves the inputs and the outputs of the network of the finest grid, or of a coarse one, as (6, channels)."""
    cells = turned(bits(np.arange(8)), 2)
    if coarse:  # The couplings to all 27 neighbours, in the order of coarse_inputs.
        ways = np.stack(np.unravel_index(np.arange(27), (3, 3, 3)), -1) - 1
    else:  # The order of fine_inputs.
        ways = np.array([[0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 0]])
    code = turned(ways, 3, -1)
    entry = np.argsort(code[0])  # The first turn changes nothing.
    ways = entry[np.searchsorted(code[0][entry], code)]
    count = ways.shape[1]
    couplings = (cells[:, :, None] * count + ways[:, None]).reshape(6, -1)
    number = {tuple(pair): i for i, pair in enumerate(PAIRS)}
    pairs = np.array([[number[cells[g][c], cells[g][q]] for c, q in PAIRS] for g in range(6)])
    inputs = [couplings, 8 * count + pairs] + [8 * count + len(PAIRS) + couplings] * logs
    first = [cells] if coarse else [cells, 8 + cells]
    return np.concatenate(inputs, 1), np.concatenate([*first, 8 * len(first) + pairs], 1)


class Alike(nn.Module):
    """A layer that treats the three axes alike. Its features come in six copies, one for each turn, and a turn of the material
    only turns the copies and trades them. place says where every number of the full layer is found among the free ones."""

    def __init__(self, inputs: int, width: int, size: int = 1, moves=None, stride: int = 1):
        super().__init__()
        self.stride = stride
        self.shape = 6 * width, inputs, size, size, size
        self.weight = nn.Parameter(torch.empty(width, *self.shape[1:]))
        self.bias = nn.Parameter(torch.zeros(width))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        offsets = np.stack(np.unravel_index(np.arange(size**3), (size,) * 3), -1)
        places = []
        for g in range(6):  # The number for (g; h, offset) is the free number for (g^-1 h, g^-1 offset).
            offset = np.argsort(turned(offsets, size)[g])
            channel = (BACK[g][:, None] * (inputs // 6) + np.arange(inputs // 6)).ravel() if moves is None else np.argsort(moves[g])
            free = np.arange(width)[:, None, None] * inputs * size**3 + channel[None, :, None] * size**3 + offset
            places.append(free)
        self.register_buffer("place", torch.from_numpy(np.stack(places).ravel()), persistent=False)
        self.weight.place, self.ready = self.place, None

    def full(self):
        return self.weight.reshape(-1)[self.place].view(self.shape), self.bias.repeat(6)

    def forward(self, x):
        weight, bias = self.ready or self.full()
        return nn.functional.conv3d(x, weight, bias, self.stride, self.shape[-1] // 2 if self.stride == 1 else 0)


class Answer(nn.Module):
    """The last layer: from features in six copies to numbers that belong to cells and corners, which a turn moves along."""

    def __init__(self, width: int, outputs: int, moves):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.zeros(outputs, 6 * width, 1, 1, 1)), nn.Parameter(torch.zeros(outputs))
        back = np.stack([np.argsort(m) for m in moves])
        self.register_buffer("rows", torch.from_numpy(back), persistent=False)
        self.register_buffer("columns", torch.from_numpy((BACK[:, :, None] * width + np.arange(width)).reshape(6, -1)), persistent=False)
        self.ready = None

    def full(self):
        return sum(self.weight[r][:, c] for r, c in zip(self.rows, self.columns)) / 6, self.bias[self.rows].mean(0)

    def forward(self, x):
        return nn.functional.conv3d(x, *(self.ready or self.full()))


class Residual(nn.Module):
    def __init__(self, width: int, groups: int = 1, alike: bool = False):
        super().__init__()
        if alike:
            wide, mix = Alike(width, width // 6, 3), Alike(width, width // 6)
        else:
            wide, mix = nn.Conv3d(width, width, 3, padding=1, groups=groups), nn.Conv3d(width, width, 1)
        self.body = nn.Sequential(nn.ReLU(), wide, nn.ReLU(), mix)

    def forward(self, x, guide=None):
        if not torch.is_grad_enabled():  # The same, with less new memory.
            y = x.clone() if guide is None else torch.addcmul(guide[1], x, 1 + guide[0])
            return self.body[3](self.body[1](y.relu_()).relu_()).add_(x)
        return x + self.body(x if guide is None else torch.addcmul(guide[1], x, 1 + guide[0]))


class Constants(nn.Module):
    """The control without a network: the same answer for every block, tuned in the same training."""

    def __init__(self, outputs: int):
        super().__init__()
        self.values = nn.Parameter(torch.zeros(outputs))

    def forward(self, x):
        return self.values[None, :, None, None, None].expand(-1, -1, *x.shape[2:])


def stack(inputs: int, width: int, blocks: int, outputs: int, groups: int = 1, turns=None) -> nn.Module:
    """turns, from grid_turns, makes a network that treats the three axes alike."""
    if width == 0:
        return Constants(outputs)
    first = nn.Conv3d(inputs, width, 1) if turns is None else Alike(inputs, width // 6, moves=turns[0])
    last = nn.Conv3d(width, outputs, 1) if turns is None else Answer(width // 6, outputs, turns[1])
    net = nn.Sequential(first, *[Residual(width, groups, turns is not None) for _ in range(blocks)], nn.ReLU(), last)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Guide(nn.Module):
    """From a summary of the features on the whole grid to a scale and a shift of every feature in every block."""

    def __init__(self, width: int, blocks: int, alike: bool = False):
        super().__init__()
        self.shape = blocks, 2, (6 if alike else 1), width // (6 if alike else 1)
        inputs, hidden, outputs = 3 * width, width, 2 * width * blocks
        layer = (lambda a, b: Alike(a, b // 6)) if alike else (lambda a, b: nn.Conv3d(a, b, 1))
        self.net = nn.Sequential(layer(inputs, hidden), nn.ReLU(), layer(hidden, outputs))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        blocks, _, copies, width = self.shape
        with torch.autocast("cpu", enabled=False):
            flat = x.permute(0, 2, 3, 4, 1).reshape(-1, x.shape[1]).float()  # Much faster than to reduce x itself.
            found = torch.stack([flat.mean(0), flat.amax(0), flat.amin(0)]).to(x.dtype).float().view(3, copies, width)
            out = self.net(found.transpose(0, 1).reshape(1, -1, 1, 1, 1))
        return out.view(copies, blocks, 2, width).permute(1, 2, 0, 3).reshape(blocks, 2, 1, -1, 1, 1, 1).to(x.dtype)


class Designer(nn.Module):
    """A width of 0 gives constants instead of a network. coarse_width None leaves the coarse grids standard.
        spread adds inputs on a log scale: how far heat spreads from each cell in one time step.
        logs adds all couplings on a log scale instead, so that small ones can be told apart. groups splits the wide layers.
        own gives each of the first own coarse grids a network of its own, and passes down what was learned about the grid above:
        a cell of a coarse grid is a block of the grid above. The later grids share the last of these networks.
        whole lets a summary of the entire grid scale and shift the features of every block.
        alike = 1 makes the network of the finest grid treat the three axes alike, 2 those of the coarse grids too. This needs
        widths that are multiples of six.
        half computes the layers in bfloat16, which processors with matrix units (AMX) do several times faster."""

    def __init__(self, width: int = 32, blocks: int = 3, coarse_width: int | None = 32, coarse_blocks: int = 2,
                 spread: bool = False, logs: bool = False, groups: int = 1, own: int = 0,
                 half: bool = False, whole: bool = False, alike: int = 0):
        super().__init__()
        self.settings = dict(width=width, blocks=blocks, coarse_width=coarse_width, coarse_blocks=coarse_blocks, spread=spread,
                             logs=logs, groups=groups, own=own, half=half, whole=whole, alike=alike)
        more = [8 * 7, 8 * 27] if logs else [8 * spread] * 2
        self.fine = stack(FINE_INPUTS + more[0], width, blocks, 16 + len(PAIRS), groups, grid_turns(logs) if alike else None)
        self.coarse, self.above = None, None
        coarse = lambda: stack(COARSE_INPUTS + more[1], coarse_width, coarse_blocks, 8 + len(PAIRS), 1 if own else groups,
                               grid_turns(logs, True) if alike > 1 else None)
        if own:
            self.coarse = nn.ModuleList([coarse() for _ in range(own)])
            down = (lambda a, b: Alike(a, b // 6, 2, stride=2)) if alike > 1 else (lambda a, b: nn.Conv3d(a, b, 2, stride=2))
            self.down = nn.ModuleList([down(coarse_width if k else width, coarse_width) for k in range(own)])
        elif coarse_width is not None:
            self.coarse = coarse()
        if whole:
            self.guide = nn.ModuleList([Guide(width, blocks, alike > 0)] + [Guide(coarse_width, coarse_blocks, alike > 1) for _ in range(max(own, 1))])
        if half:
            self.to(memory_format=torch.channels_last_3d)
        first = torch.tensor([bin(cell).count("1") % 2 == 0 for cell in range(8)])  # The colour that is smoothed first.
        base = [torch.where(first, SWING[2 * k], SWING[2 * k + 1]) for k in range(2)]
        self.register_buffer("base", torch.cat([torch.log(s / (2 - s)) for s in base])[:, None, None, None])

    def look(self, k: int, x):
        if not self.settings["half"]:
            return self.layers(k, x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            count, shape = x.shape[1], x.shape[2:]  # The channels go last. Done with a flat matrix, this is much faster.
            x = x[0].reshape(count, -1).to(torch.bfloat16).t().contiguous().view(1, *shape, count).permute(0, 4, 1, 2, 3)
            return self.layers(k, x).contiguous().float()

    def layers(self, k: int, x):
        own, whole = self.settings["own"], self.settings["whole"]
        here = min(k, max(own, 1))
        net = self.fine if k == 0 else self.coarse[here - 1] if own else self.coarse
        if isinstance(net, Constants):
            return net(x)
        x = net[0](x)
        if own and k:
            x = x + self.down[here - 1](self.above)
        guides = self.guide[here](x) if whole else [None] * (len(net) - 3)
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


def settle(net: Designer) -> Designer:
    """Writes out the full layers once, for a network that is no longer trained."""
    with torch.no_grad():
        for layer in net.modules():
            if isinstance(layer, (Alike, Answer)):
                layer.ready = layer.full()
    return net.eval()


def design(net: Designer) -> dict:
    """The arguments of composite.solver3.Setup that put the network to work."""
    hands = Hands(net)
    return dict(choose=hands.choose, passes=hands.passes)
