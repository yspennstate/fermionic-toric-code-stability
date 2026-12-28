"""Pauli algebra of the bosonic and the fermionic toric code on the edges of a periodic cubic lattice.

Checks, by exact arithmetic over the field with two elements:
  commutation of the string operators S_e, of the stars and of the plaquettes,
  the relations (all stars, the faces of a cube, a coordinate plane) with their signs,
  the rank of the stabilizer group, local generation in a box,
  the sign of three strings that leave a common vertex.
"""
import itertools
import numpy as np


class Code:
    def __init__(self, L, fermionic=True):
        self.L, self.n = L, 3 * L ** 3
        self.fermionic = fermionic
        self.F = {}
        for e in range(self.n):
            self.F[e] = []
        if fermionic:
            # at each vertex order the six edges; of two edges the later one carries an X on the earlier one
            for v in itertools.product(range(L), repeat=3):
                es = self.star(v)
                for i in range(6):
                    for j in range(i):
                        self.F[es[i]].append(es[j])

    def edge(self, v, d):
        L = self.L
        return 3 * ((v[0] % L) * L * L + (v[1] % L) * L + v[2] % L) + d

    def star(self, v):
        out = [self.edge(v, d) for d in range(3)]
        for d in range(3):
            w = list(v)
            w[d] -= 1
            out.append(self.edge(w, d))
        return out

    # a Pauli is (x, z, k): i^k X^x Z^z with bit vectors x, z
    def one(self):
        return np.zeros(self.n, np.uint8), np.zeros(self.n, np.uint8), 0

    def mul(self, a, b):
        k = (a[2] + b[2] + 2 * int(np.dot(a[1].astype(int), b[0].astype(int)))) % 4
        return a[0] ^ b[0], a[1] ^ b[1], k

    def commute(self, a, b):
        return (int(np.dot(a[0].astype(int), b[1].astype(int))) + int(np.dot(a[1].astype(int), b[0].astype(int)))) % 2 == 0

    def S(self, e):
        x, z, k = self.one()
        z[e] = 1
        for f in self.F[e]:
            x[f] ^= 1
        return x, z, 0

    def A(self, v):
        x, z, k = self.one()
        for e in self.star(v):
            x[e] ^= 1
        return x, z, 0

    def face_edges(self, v, mu, nu):
        a, b = list(v), list(v)
        a[mu] += 1
        b[nu] += 1
        return [self.edge(v, mu), self.edge(a, nu), self.edge(b, mu), self.edge(v, nu)]

    def B(self, v, mu, nu):
        p = self.one()
        for e in self.face_edges(v, mu, nu):
            p = self.mul(p, self.S(e))
        return p

    def path(self, v, steps):
        """product of the S_e along a path; steps is a list of (direction, sign)"""
        p, v = self.one(), list(v)
        for d, s in steps:
            if s < 0:
                v[d] -= 1
            p = self.mul(p, self.S(self.edge(v, d)))
            if s > 0:
                v[d] += 1
        return p


def rank2(rows):
    """rank over F_2 of a list of python integers"""
    piv = {}
    r = 0
    for x in rows:
        while x:
            h = x.bit_length() - 1
            if h in piv:
                x ^= piv[h]
            else:
                piv[h] = x
                r += 1
                break
    return r


def as_int(p):
    return int("".join(map(str, np.concatenate([p[0], p[1]]))), 2)


def run(L=5):
    out = {}
    for ferm in (False, True):
        c = Code(L, ferm)
        V = list(itertools.product(range(L), repeat=3))
        S = [c.S(e) for e in range(c.n)]
        A = [c.A(v) for v in V]
        P = {(v, m): c.B(v, *((1, 2), (2, 0), (0, 1))[m]) for v in V for m in range(3)}
        ends = {}
        for v in V:
            for d in range(3):
                w = list(v)
                w[d] = (w[d] + 1) % L
                ends[c.edge(v, d)] = {tuple(v), tuple(w)}
        ok = True
        for e in range(0, c.n, 7):
            for f in range(c.n):
                share = len(ends[e] & ends[f])
                ok &= c.commute(S[e], S[f]) == (not (ferm and share == 1))
            for i, v in enumerate(V):
                ok &= c.commute(S[e], A[i]) == (v not in ends[e])
            for k in P:
                ok &= c.commute(S[e], P[k])
        sq = all(c.mul(P[k], P[k])[2] == 0 and not c.mul(P[k], P[k])[0].any() for k in P)
        # faces of a cube, coordinate planes, all stars
        def total(ps):
            q = c.one()
            for p in ps:
                q = c.mul(q, p)
            return (not q[0].any()) and (not q[1].any()) and q[2] == 0
        cube = True
        for v in V:
            fs = []
            for m in range(3):
                w = list(v)
                w[m] = (w[m] + 1) % L
                fs += [P[(v, m)], P[(tuple(w), m)]]
            cube &= total(fs)
        planes = all(total([P[(v, m)] for v in V if v[m] == 0]) for m in range(3))
        stars = total(A)
        rk = rank2([as_int(p) for p in A] + [as_int(p) for p in P.values()])
        # three strings from a common vertex
        g = [c.path((0, 0, 0), [(d, 1)] * 2) for d in range(3)]
        u, w = c.mul(c.mul(g[0], g[1]), g[2]), c.mul(c.mul(g[2], g[1]), g[0])
        sign = 1 if u[2] == w[2] else -1
        # X_e flips exactly the four plaquettes at e
        flips = set()
        for e in range(c.n):
            x, z, k = c.one()
            x[e] = 1
            flips.add(sum(not c.commute((x, z, 0), P[q]) for q in P))
        size = sorted({int((p[0] | p[1]).sum()) for p in P.values()})
        out["fermionic" if ferm else "bosonic"] = dict(L=L, commutation=ok, squares=sq, cubes=cube, planes=planes, stars=stars,
            rank=rk, expected_rank=3 * L ** 3 - 3, three_strings_sign=sign, plaquettes_flipped_by_X=sorted(flips), plaquette_weights=size)
    return out


def local_generation(side=2, L=7):
    """Paulis on the edges inside a box that commute with all checks are products of checks near the box."""
    c = Code(L, True)
    lo = 2
    rng = range(lo, lo + side + 1)
    inside = [c.edge(v, d) for v in itertools.product(rng, repeat=3) for d in range(3) if v[d] < lo + side]
    big = range(lo - 1, lo + side + 2)
    checks = [c.A(v) for v in itertools.product(range(L), repeat=3)]
    checks += [c.B(v, *((1, 2), (2, 0), (0, 1))[m]) for v in itertools.product(range(L), repeat=3) for m in range(3)]
    near = [c.A(v) for v in itertools.product(big, repeat=3)]
    near += [c.B(v, a, b) for v in itertools.product(rng, repeat=3) for a, b in ((1, 2), (2, 0), (0, 1)) if v[a] < lo + side and v[b] < lo + side]
    # dimension of the commutant of all checks inside the box
    k = len(inside)
    rows = []
    for p in checks:
        r = np.concatenate([p[1][inside], p[0][inside]])   # x-part of the candidate meets z of the check
        if r.any():
            rows.append(int("".join(map(str, r)), 2))
    dim_comm = 2 * k - rank2(rows)
    # products of near checks supported inside the box: kernel dimension of the restriction to the outside
    out_e = [e for e in range(c.n) if e not in set(inside)]
    R = [np.concatenate([p[0][out_e], p[1][out_e]]) for p in near]
    ro = rank2([int("".join(map(str, r)), 2) for r in R])
    rt = rank2([as_int(p) for p in near])
    return dict(side=side, L=L, edges=k, commutant=dim_comm, generated=rt - ro)


if __name__ == "__main__":
    import json
    r = run(5)
    r["local_generation"] = [local_generation(1), local_generation(2), local_generation(3)]
    print(json.dumps(r, indent=1))
