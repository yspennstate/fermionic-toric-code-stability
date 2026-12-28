"""Free energy of flux loops when the perturbation moves the charges: V = h * sum_e S_e.

The plaquettes are then conserved, and for fixed plaquettes the charges are free fermions:
S_e = u_e * i g_s g_t,  A_v = i g_v g'_v (up to the choice of signs).  With T the hopping matrix
(hermitian, entries i*u_e) and tau_j its eigenvalues, the excitation energies are
omega_j = (h tau_j + sqrt(h^2 tau_j^2 + 1)) / 2 and Z(c) = sum over the parity +1 part of
prod_j 2 cosh(beta omega_j) * exp(-beta V/2 - beta E(c)).
"""
import json
import math
import sys
import numpy as np


def hopping(L, sheets):
    """T for the flux that bounds the given sheets; a sheet (s, x0, y0, z0) flips the z-edges over an s x s square"""
    n = L ** 3
    idx = lambda x, y, z: ((x % L) * L + y % L) * L + z % L
    T = np.zeros((n, n), complex)
    flip = set()
    for (s, x0, y0, z0) in sheets:
        for a in range(s):
            for b in range(s):
                flip ^= {(x0 + a, y0 + b, z0)}
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for d, w in enumerate(((x + 1, y, z), (x, y + 1, z), (x, y, z + 1))):
                    u = -1.0 if d == 2 and (x, y, z) in flip else 1.0
                    i, j = idx(x, y, z), idx(*w)
                    T[i, j] += 1j * u
                    T[j, i] += -1j * u
    return T


def logZ(tau, h, beta):
    """log of the trace over the charges at fixed plaquettes, divided by exp(-beta E(c))"""
    w = 0.5 * (h * tau + np.sqrt((h * tau) ** 2 + 1))
    if beta is None:
        return -(0.5 - w).sum()          # minus the ground state energy
    lc = (np.logaddexp(beta * w, -beta * w)).sum()
    lt = np.log(np.tanh(beta * w)).sum()
    return lc + math.log((1 + math.exp(lt)) / 2) - beta * len(tau) / 2


def main():
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    betas = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128]
    hs = [0.05, 0.1, 0.15, 0.2, 0.25]
    tau0 = np.linalg.eigvalsh(hopping(L, []))
    out = dict(L=L, betas=betas, hs=hs, loops={}, pairs={})
    for s in range(1, L // 2 + 1):
        t = np.linalg.eigvalsh(hopping(L, [(s, 2, 2, 2)]))
        out["loops"][s] = {str(h): dict(finite=[(logZ(t, h, b) - logZ(tau0, h, b)) / b for b in betas],
                                         zero=logZ(t, h, None) - logZ(tau0, h, None)) for h in hs}
        print(s, 4 * s, out["loops"][s]["0.2"]["zero"], flush=True)
    s = 2
    one = np.linalg.eigvalsh(hopping(L, [(s, 2, 2, 1)]))
    for d in range(1, L // 2 + 1):
        t = np.linalg.eigvalsh(hopping(L, [(s, 2, 2, 1), (s, 2, 2, 1 + d)]))
        out["pairs"][d] = {str(h): {str(b): (logZ(t, h, b) - 2 * logZ(one, h, b) + logZ(tau0, h, b)) / b for b in (2, 8, 64)} for h in hs}
        print("pair", d, out["pairs"][d]["0.2"], flush=True)
    json.dump(out, open("flux_energy.json", "w"), indent=1)


if __name__ == "__main__":
    main()
