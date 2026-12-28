"""The eight layers of the channel that removes flux loops, on random flux configurations.

Every edge is flipped (X_e) independently with probability p; the flux is the set of the plaquettes with an odd number
of flipped edges.  Cuts at multiples of A and at multiples of A shifted by A/2 give the eight tilings.  In each layer
the flux components all of whose unit cubes lie inside one box of the tiling are removed.
Output: the density of the flux after each layer, and a test of the statement that a component is removed if its
unit cubes fit into a box with at most A/2 vertices on each side.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import itertools
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

rng = np.random.default_rng(57)
NS = 5


def flux(L, p):
    x = rng.random((3, L, L, L)) < p
    B = np.empty_like(x)
    for m, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        B[m] = x[a] ^ np.roll(x[b], -1, axis=a) ^ np.roll(x[a], -1, axis=b) ^ x[b]
    return B


def extent(vals, L):
    """number of vertices of the smallest arc of Z/L that contains the given values and their successors"""
    v = np.unique(np.concatenate([vals, (vals + 1) % L]))
    if len(v) == L:
        return L
    gaps = np.diff(np.concatenate([v, [v[0] + L]]))
    return int(L - gaps.max() + 1)


def run(L, p, A):
    B = flux(L, p)
    m, x, y, z = np.nonzero(B)
    pos = np.stack([x, y, z])
    low = pos.copy()
    low[m, np.arange(len(m))] = (low[m, np.arange(len(m))] - 1) % L      # the two cubes at a plaquette
    idx = lambda q: q[0] * L * L + q[1] * L + q[2]
    i, j = idx(pos), idx(low)
    k, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(L ** 3, L ** 3)), directed=False)
    comp = lab[i]                                                        # component of each plaquette
    alive = np.ones(len(i), bool)
    dens = [len(i) / (3 * L ** 3)]
    for sh in itertools.product((0, A // 2), repeat=3):
        inside = np.ones(len(i), bool)
        tile = np.zeros(len(i), np.int64)
        same = np.ones(len(i), bool)
        for d in range(3):
            for q, first in ((pos, True), (low, False)):
                c = (q[d] - sh[d]) % L
                inside &= (c % A) != A - 1                               # the cube does not cross a cut
                if first:
                    t0 = c // A
                else:
                    same &= t0 == c // A
            tile = tile * L + t0
        ok = np.ones(k, bool)
        ok[comp[~(inside & same)]] = False
        lo, hi = np.full(k, 1 << 60), np.full(k, -1)
        np.minimum.at(lo, comp, tile)
        np.maximum.at(hi, comp, tile)
        ok &= lo == hi
        alive &= ~ok[comp]
        dens.append(alive.sum() / (3 * L ** 3))
    bad = 0                                                              # components that should have been removed
    for c in np.unique(comp[alive]):
        s = comp == c
        if max(extent(np.concatenate([pos[d][s], low[d][s]]), L) for d in range(3)) <= A // 2:
            bad += 1
    return dens, bad


if __name__ == "__main__":
    out = []
    for p in (0.01, 0.02, 0.03):
        for A in (4, 6, 8, 12, 16, 24):
            L, D, bad, flat = 48, [], 0, 0
            for _ in range(NS):
                d, b = run(L, p, A)
                D.append(d)
                bad += b
                flat += int(d[-1] == 0)
            out.append(dict(L=L, p=p, A=A, density=np.mean(D, 0).tolist(), violations=bad, flat=flat, samples=NS))
            print(p, A, "before %.5f after %.6f" % (out[-1]["density"][0], out[-1]["density"][-1]), "violations", bad,
                  "flat", flat, "of", NS, flush=True)
            json.dump(out, open("cleaning.json", "w"), indent=1)
