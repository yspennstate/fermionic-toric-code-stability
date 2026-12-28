"""Quantum Monte Carlo for H = sum_v (1-A_v)/2 + sum_p (1-B_p)/2 - h sum_e X_e on a periodic cubic lattice.

X_e commutes with the stars and flips the four plaquettes at e, in the bosonic and in the fermionic code.
Path integral with time step dt; the stars are conserved and enter through one vertex variable per site
in the periodic condition in time.  Heat bath on two sublattices for each direction.
Output: law of the size of the connected components of the excited plaquettes.
"""
import json
import math
import sys
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

rng = np.random.default_rng(20261225)


def components(B, L):
    """sizes and extents of the components of excited plaquettes; B has shape (3, L, L, L), True = excited"""
    pl = np.argwhere(B)
    if len(pl) == 0:
        return []
    cub = {}
    rows, cols = [], []
    for i, (m, x, y, z) in enumerate(pl):
        v = [x, y, z]
        w = list(v)
        w[m] = (w[m] - 1) % L
        for c in (tuple(v), tuple(w)):
            if c in cub:
                rows.append(i)
                cols.append(cub[c])
            else:
                cub[c] = i
    k, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(pl),) * 2), directed=False)
    return np.bincount(lab).tolist()


def plaquettes(s):
    """products of the spins around the plaquettes; s has shape (3, L, L, L, M); normal direction first"""
    out = np.empty_like(s)
    for m, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        out[m] = s[a] * np.roll(s[b], -1, axis=a) * np.roll(s[a], -1, axis=b) * s[b]
    return out


def simulate(L, h, beta, dt, sweeps, therm, tmax):
    M = max(4, 2 * int(round(beta / dt / 2)))
    dt = beta / M
    Ks, Kt = dt / 2, -0.5 * math.log(math.tanh(h * dt))
    s = np.ones((3, L, L, L, M), np.int8)
    n = np.ones((L, L, L), np.int8)
    g = np.indices((L, L, L, M)).sum(0) % 2
    field = math.log((1 + math.exp(-beta)) / (1 - math.exp(-beta)))
    gv = np.indices((L, L, L)).sum(0) % 2
    hist, dens, slices, t0, done = {}, [], 0, time.time(), 0
    for sw in range(sweeps + therm):
        for d in range(3):
            tw = n * np.roll(n, -1, axis=d)          # sign in the periodic condition in time
            a, b = [q for q in range(3) if q != d]
            for col in (0, 1):
                loc = np.zeros((L, L, L, M), np.int16)
                for q in (a, b):
                    up = s[q] * np.roll(s[d], -1, axis=q) * np.roll(s[q], -1, axis=d)
                    loc += up + np.roll(s[q] * s[d] * np.roll(s[q], -1, axis=d), 1, axis=q)
                f = np.roll(s[d], -1, axis=3)
                bk = np.roll(s[d], 1, axis=3)
                f[..., -1] = f[..., -1] * tw
                bk[..., 0] = bk[..., 0] * tw
                w = 2 * (Ks * loc + Kt * (f.astype(np.int16) + bk))
                new = np.where(rng.random((L, L, L, M)) < 1 / (1 + np.exp(-w)), 1, -1).astype(np.int8)
                s[d] = np.where(g == col, new, s[d])
        # vertex variables
        for col in (0, 1):
            loc = np.zeros((L, L, L))
            for d in range(3):
                r = s[d][..., -1] * s[d][..., 0]
                loc += r * np.roll(n, -1, axis=d) + np.roll(r * n, 1, axis=d)
            p = 1 / (1 + np.exp(-(2 * Kt * loc + field)))
            n = np.where(gv == col, np.where(rng.random((L, L, L)) < p, 1, -1), n).astype(np.int8)
        if sw >= therm and sw % 3 == 0:
            B = plaquettes(s) < 0
            dens.append(float(B.mean()))
            for t in range(0, M, max(1, M // 8)):
                slices += 1
                for k in components(B[..., t], L):
                    hist[k] = hist.get(k, 0) + 1
        done = sw
        if time.time() - t0 > tmax:
            break
    return dict(L=L, h=h, beta=beta, M=M, sweeps=done + 1, slices=slices, density=float(np.mean(dens)),
                err=float(np.std([np.mean(q) for q in np.array_split(dens, 10)]) / 3) if len(dens) >= 20 else None,
                hist={str(k): hist[k] for k in sorted(hist)})


if __name__ == "__main__":
    # python flux_clusters.py L h beta sweeps          one point, written to clusters_L_h_beta.json
    L, h, beta, sweeps = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    rng = np.random.default_rng([20261225, L, int(1000 * h), int(1000 * beta)])
    r = simulate(L, h, beta, 0.1, sweeps, max(200, sweeps // 10), 1e9)
    json.dump(r, open(f"clusters_{L}_{h}_{beta}.json", "w"), indent=1)
    print(L, h, beta, r["sweeps"], r["density"], r["err"], "h^2/4 =", h * h / 4, r["hist"], flush=True)
