"""Real CG runs that training can differentiate: how far the residual falls in the first steps of a solve.

starts(p, spots, steps) runs a simulation and keeps the residual that each solve starts from.
fall(run, p, start, steps) runs CG from such a residual with the conditioner of composite.gradient3 and returns
log10(|r_k| / (tol |b|)) for k = 0, 1, ... A solve is finished when this number is below zero.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn.functional import pad

from composite.kernels3 import advance, dot, residual, update
from composite.solver3 import Setup, add_spot, condition

INNER = np.s_[1:-1, 1:-1, 1:-1]
TOL = 1e-8


def starts(p, setup: Setup, spots, steps: int, keep=None) -> list:
    """(residual, size of the right-hand side, CG steps) of every time step, or of those in keep."""
    fine, shape = (p.d, p.x, p.y, p.z), p.d.shape
    past, out = [p.start.copy() for _ in range(3)], []
    for t in range(steps):
        f = past[2] + p.loads[0]
        add_spot(spots[t], f)
        u = 3 * (past[2] - past[1]) + past[0] if t > 1 else 2 * past[2] - past[1]
        r, h, q, a = (np.zeros(shape) for _ in range(4))
        residual(*fine, f, u, r)
        whole = float(np.sqrt(dot(f, f)))
        first = r.copy()
        rz = 0.0
        for k in range(500):
            if np.sqrt(dot(r, r)) <= TOL * whole:
                break
            condition(setup.data, r, h)
            old, rz = rz, dot(r, h)
            update(rz / advance(*fine, h, rz / old if k else 0.0, a, q), a, q, u, r)
        if keep is None or t in keep:
            out.append((first, whole, k))
        past = [past[1], past[2], u]
    return out


class Matrix:
    def __init__(self, p):
        self.d, self.x, self.y, self.z = (torch.from_numpy(v[INNER].copy()) for v in (p.d, p.x, p.y, p.z))
        self.x, self.y, self.z = self.x[:, :, :-1], self.y[:, :-1], self.z[:-1]

    def __call__(self, u):
        a, b, c = self.x * (u[:, :, 1:] - u[:, :, :-1]), self.y * (u[:, 1:] - u[:, :-1]), self.z * (u[1:] - u[:-1])
        out = self.rest * u - pad(a, (0, 1)) + pad(a, (1, 0)) - pad(b, (0, 0, 0, 1)) + pad(b, (0, 0, 1, 0))
        return out - pad(c, (0, 0, 0, 0, 0, 1)) + pad(c, (0, 0, 0, 0, 1, 0))

    @property
    def rest(self):
        if not hasattr(self, "_rest"):
            r = self.d - pad(self.x, (0, 1)) - pad(self.x, (1, 0)) - pad(self.y, (0, 0, 0, 1)) - pad(self.y, (0, 0, 1, 0))
            self._rest = r - pad(self.z, (0, 0, 0, 0, 0, 1)) - pad(self.z, (0, 0, 0, 0, 1, 0))
        return self._rest


class Use(torch.autograd.Function):
    """One use of the conditioner. The gradients of its numbers are added up inside run."""

    @staticmethod
    def forward(context, r, run):
        context.run = run
        return torch.from_numpy(run.apply(np.pad(r.detach().numpy(), 1))[INNER].copy())

    @staticmethod
    def backward(context, g):
        return torch.from_numpy(context.run.back(np.pad(g.numpy(), 1))[INNER].copy()), None


def fall(run, matrix: Matrix, start, steps: int):
    r, whole = torch.from_numpy(start[0][INNER].copy()).requires_grad_(), start[1]
    out, p, rz = [torch.log10(r.norm() / (TOL * whole))], None, None
    for _ in range(steps):
        h = Use.apply(r, run)
        old, rz = rz, (r * h).sum()
        p = h if p is None else h + rz / old * p
        q = matrix(p)
        r = r - rz / (p * q).sum() * q
        out.append(torch.log10(r.norm() / (TOL * whole)))
    return torch.stack(out)


def crossing(values) -> float:
    """The number of steps to the tolerance, with a fraction from the straight line between the last two values."""
    v = values.detach().numpy()
    for k in range(1, len(v)):
        if v[k] < 0:
            return k - 1 + v[k - 1] / (v[k - 1] - v[k])
    return len(v) - 1 + v[-1] / max(v[-2] - v[-1], 1e-3)
