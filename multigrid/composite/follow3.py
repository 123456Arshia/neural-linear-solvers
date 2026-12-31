"""Coarse grids that follow the material: smoothed aggregation on the second grid of composite.solver3.

Neighbouring cells with a strong coupling are gathered in groups. Every group gets one coarse unknown, and one Jacobi step
smooths the interpolation from it (Vanek, Mandel and Brezina, 1996). Thin fibres that a regular grid would mix up then keep
unknowns of their own. Nothing here is learned. All matrices are sparse rows (start, column, value).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from composite.local3 import exact_inverse
from heat.fast import jit

SMALL = 600  # Grids with at most this many unknowns are solved exactly.
MOST = 4


@jit
def sparse_rows(C):
    """The stencils of the second grid as sparse rows, with the diagonal first in every row."""
    n = C.shape[0] - 2
    start = np.zeros(n**3 + 1, np.int32)
    column, value, e, i = np.zeros(27 * n**3, np.int32), np.zeros(27 * n**3), 0, 0
    for a in range(n):
        for b in range(n):
            for c in range(n):
                s = C[a + 1, b + 1, c + 1]
                column[e], value[e] = i, s[13]
                e += 1
                for t in range(27):
                    if t != 13 and s[t] != 0.0:
                        column[e], value[e] = ((a + t // 9 - 1) * n + b + t // 3 % 3 - 1) * n + c + t % 3 - 1, -s[t]
                        e += 1
                i += 1
                start[i] = e
    return start, column[:e], value[:e]


@jit
def groups(start, column, value, bar: float):
    """The group of every cell, or -1 for a cell without strong couplings. Two cells are strongly coupled when
    |a_ij| >= bar * sqrt(a_ii a_jj). The three passes are the standard ones."""
    n = len(start) - 1
    strong, group, size, count = np.zeros(len(column), np.bool_), np.full(n, -2, np.int32), np.zeros(n), 0
    for i in range(n):
        size[i] = value[start[i]]
    for i in range(n):
        some = False
        for e in range(start[i] + 1, start[i + 1]):
            strong[e] = value[e] ** 2 >= bar * bar * size[i] * size[column[e]]
            some = some or strong[e]
        if not some:
            group[i] = -1
    for i in range(n):
        if group[i] != -2:
            continue
        free = True
        for e in range(start[i] + 1, start[i + 1]):
            if strong[e] and group[column[e]] >= 0:
                free = False
                break
        if free:
            group[i] = count
            for e in range(start[i] + 1, start[i + 1]):
                if strong[e]:
                    group[column[e]] = count
            count += 1
    late = np.full(n, -1, np.int32)
    for i in range(n):
        if group[i] == -2:
            for e in range(start[i] + 1, start[i + 1]):
                if strong[e] and group[column[e]] >= 0:
                    late[i] = group[column[e]]
                    break
    for i in range(n):
        if late[i] >= 0:
            group[i] = late[i]
    for i in range(n):
        if group[i] == -2:
            group[i] = count
            for e in range(start[i] + 1, start[i + 1]):
                if strong[e] and group[column[e]] == -2:
                    group[column[e]] = count
            count += 1
    return group, count


@jit
def smooth_groups(start, column, value, group, count: int, damp: float, drop: float):
    """The interpolation (I - damp D^-1 A) T, where T has a one for the group of each cell. Entries below drop times the
    largest of their row are left out, and the rest of the row is scaled to keep its sum."""
    n = len(start) - 1
    first = np.zeros(n + 1, np.int32)
    where, seen = np.zeros(count, np.int32), np.full(count, -1, np.int32)
    col, val, e = np.zeros(27 * n, np.int32), np.zeros(27 * n), 0
    for i in range(n):
        begin = e
        scale = damp / value[start[i]]
        for a in range(start[i], start[i + 1]):
            g = group[column[a]]
            if g < 0:
                continue
            v = -scale * value[a] + (1.0 if column[a] == i else 0.0)
            if seen[g] != i:
                seen[g], where[g] = i, e
                col[e], val[e] = g, v
                e += 1
            else:
                val[where[g]] += v
        if drop > 0 and e > begin:
            most, whole, left, q = 0.0, 0.0, 0.0, begin
            for a in range(begin, e):
                most, whole = max(most, abs(val[a])), whole + val[a]
            for a in range(begin, e):
                if abs(val[a]) >= drop * most:
                    col[q], val[q], left = col[a], val[a], left + val[a]
                    q += 1
            e = q
            for a in range(begin, e):
                val[a] *= whole / left
        first[i + 1] = e
    return first, col[:e].copy(), val[:e].copy()


@jit
def turned(first, col, val, count: int):
    """The transpose."""
    start = np.zeros(count + 1, np.int32)
    for g in col:
        start[g + 1] += 1
    start = np.cumsum(start).astype(np.int32)
    at, c, v = start.copy(), np.zeros(len(col), np.int32), np.zeros(len(col))
    for i in range(len(first) - 1):
        for e in range(first[i], first[i + 1]):
            g = col[e]
            c[at[g]], v[at[g]] = i, val[e]
            at[g] += 1
    return start, c, v


@jit
def product(s1, c1, v1, s2, c2, v2, width: int, room: int, square: bool):
    """The product of two sparse matrices. With square, the diagonal comes first in every row."""
    n = len(s1) - 1
    start, col, val, e = np.zeros(n + 1, np.int32), np.zeros(room, np.int32), np.zeros(room), 0
    seen, where = np.full(width, -1, np.int32), np.zeros(width, np.int32)
    for i in range(n):
        if e + width > len(col):
            more = 2 * len(col) + width
            old_c, old_v = col, val
            col, val = np.zeros(more, np.int32), np.zeros(more)
            col[:e], val[:e] = old_c[:e], old_v[:e]
        if square:
            seen[i], where[i], col[e], val[e] = i, e, i, 0.0
            e += 1
        for a in range(s1[i], s1[i + 1]):
            v, k = v1[a], c1[a]
            for b in range(s2[k], s2[k + 1]):
                j = c2[b]
                if seen[j] != i:
                    seen[j], where[j], col[e], val[e] = i, e, j, 0.0
                    e += 1
                val[where[j]] += v * v2[b]
        start[i + 1] = e
    return start, col[:e].copy(), val[:e].copy()


def fill(grids: list, kind) -> tuple:
    i, v = np.zeros(1, np.int32), np.zeros(1, kind)
    return tuple(grids + [(i, i, v, i, i, v, v, v, v)] * (MOST - len(grids)))


def hierarchy(C, bar: float, damp: float = 2 / 3, drop: float = 0.0, kind=np.float32):
    """The grids below the second one. Each is (P, A, 1 / diagonal) and two work vectors. The last is solved by a dense
    inverse. Returns the grids, filled up with empty ones to a fixed number, how many are real, and the inverse."""
    A, grids = sparse_rows(C), []
    while True:
        group, count = groups(*A, bar)
        P = smooth_groups(*A, group, count, damp, drop)
        AP = product(*A, *P, count, 8 * len(A[1]) // 5 + count, False)
        A = product(*turned(*P, count), *AP, count, 120 * count, True)
        grids.append((P[0], P[1], P[2].astype(kind), A[0], A[1], A[2].astype(kind), (1 / A[2][A[0][:-1]]).astype(kind),
                      np.zeros(count, kind), np.zeros(count, kind)))
        if count <= SMALL or len(grids) == MOST:
            break
    dense = np.zeros((count, count))
    dense[np.repeat(np.arange(count), np.diff(A[0])), A[1]] = A[2]
    return fill(grids, kind), len(grids), exact_inverse(dense).astype(kind)


@jit
def gather(first, col, val, r, out):
    """out = P'r for r on the inner cells of a grid with a border."""
    out[:] = 0
    n, i = r.shape[0] - 2, 0
    for a in range(1, n + 1):
        for b in range(1, n + 1):
            for c in range(1, n + 1):
                v = r[a, b, c]
                for e in range(first[i], first[i + 1]):
                    out[col[e]] += val[e] * v
                i += 1


@jit
def spread(first, col, val, x, u):
    """u += P x."""
    n, i = u.shape[0] - 2, 0
    for a in range(1, n + 1):
        for b in range(1, n + 1):
            for c in range(1, n + 1):
                v = u[a, b, c]
                for e in range(first[i], first[i + 1]):
                    v += val[e] * x[col[e]]
                u[a, b, c] = v
                i += 1


@jit
def descend(s, c, v, inverse, f, u, first, col, val, out):
    """A forward sweep from zero on f, then out = P'(f - A u) for the next grid. All unknowns after the sweep are known,
    so the residual needs only the couplings to later unknowns."""
    n = len(f)
    for i in range(n):
        x = f[i]
        for e in range(s[i] + 1, s[i + 1]):
            if c[e] < i:
                x -= v[e] * u[c[e]]
        u[i] = inverse[i] * x
    out[:] = 0
    for i in range(n):
        x = v.dtype.type(0)
        for e in range(s[i] + 1, s[i + 1]):
            if c[e] > i:
                x -= v[e] * u[c[e]]
        for e in range(first[i], first[i + 1]):
            out[col[e]] += val[e] * x


@jit
def ascend(s, c, v, inverse, f, u, first, col, val, x):
    """u += P x and a backward sweep."""
    n = len(f)
    for i in range(n):
        w = u[i]
        for e in range(first[i], first[i + 1]):
            w += val[e] * x[col[e]]
        u[i] = w
    for i in range(n - 1, -1, -1):
        w = f[i]
        for e in range(s[i] + 1, s[i + 1]):
            w -= v[e] * u[c[e]]
        u[i] = inverse[i] * w


@njit(fastmath=True)
def follow(grids, depth, inverse, r, u):
    """u += B r, one cycle on the grids that follow the material. Symmetric."""
    last = depth - 1
    gather(grids[0][0], grids[0][1], grids[0][2], r, grids[0][7])
    for k in range(last):
        _, _, _, s, c, v, w, f, x = grids[k]
        first, col, val = grids[k + 1][:3]
        descend(s, c, v, w, f, x, first, col, val, grids[k + 1][7])
    grids[last][8][:] = np.dot(inverse, grids[last][7])
    for k in range(last - 1, -1, -1):
        _, _, _, s, c, v, w, f, x = grids[k]
        first, col, val = grids[k + 1][:3]
        ascend(s, c, v, w, f, x, first, col, val, grids[k + 1][8])
    spread(grids[0][0], grids[0][1], grids[0][2], grids[0][8], u)
