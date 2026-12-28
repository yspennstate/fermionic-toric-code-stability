"""The short strings W_e of Zhou, Cheng, Rakovszky, von Keyserlingk and Ellison (their Figure 1):
after multiplication by the star at the end of e they have the form Z_e prod_{f in F(e)} X_f
with exactly one of e in F(f), f in F(e) for each pair of edges that share one vertex."""
import itertools
import json
from lattice import Code

L = 4
c = Code(L, False)
sh = lambda v, *d: tuple((v[i] + sum(x[i] for x in d)) % L for i in range(3))
x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
mx, my = (-1, 0, 0), (0, -1, 0)
V = list(itertools.product(range(L), repeat=3))
F, ends = {}, {}
for v in V:
    W = {0: [(v, 1), (v, 2)], 1: [(v, 2), (sh(v, mx, y), 0)], 2: [(sh(v, mx, z), 0), (sh(v, my, z), 1)]}
    for d, t in enumerate((x, y, z)):
        e = c.edge(v, d)
        s = set(c.edge(*q) for q in W[d]) ^ set(c.star(sh(v, t)))
        s.discard(e)   # X_e Z_e is Y_e up to a phase: see the next line
        F[e] = s
        ends[e] = {v, sh(v, t)}
one = all((f in F[e]) + (e in F[f]) == 1 if len(ends[e] & ends[f]) == 1 else not (f in F[e]) and not (e in F[f])
          for e in F for f in F if e < f)
print(json.dumps(dict(L=L, exactly_one_for_adjacent_edges=one, sizes=sorted({len(s) for s in F.values()}))))
