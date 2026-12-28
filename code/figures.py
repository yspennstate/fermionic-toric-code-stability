"""Writes the four data figures as pgfplots files from the output of the other programs.

    python figures.py OUTDIR
"""
import glob
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
STYLES = ["blue!75!black,mark=*", "red!80!black,mark=square*", "green!45!black,mark=triangle*",
          "orange!90!black,mark=diamond*", "violet,mark=o", "black,mark=x"]


def plot(name, opts, curves):
    """curves: list of (style, points, legend)"""
    s = ["\\begin{tikzpicture}", "\\begin{axis}[width=0.72\\textwidth,height=0.42\\textwidth," + opts
         + ",tick label style={font=\\small},label style={font=\\small},legend style={font=\\small,draw=none,fill=none},legend cell align=left]"]
    for st, pts, leg in curves:
        s.append("\\addplot[%s,mark size=1.6pt,thick] coordinates {%s};" % (st, " ".join("(%.6g,%.6g)" % q for q in pts)))
        s.append("\\addlegendentry{%s}" % leg)
    s += ["\\end{axis}", "\\end{tikzpicture}"]
    open(os.path.join(OUT, name + ".tex"), "w", newline="\n").write("\n".join(s) + "\n")


def energy():
    d = json.load(open("flux_energy.json"))
    curves = []
    marks = {"0.1": "blue!75!black", "0.2": "red!80!black", "0.25": "green!45!black"}
    for h, col in marks.items():
        for s, mk in (("2", "mark=*"), ("3", "mark=square*"), ("4", "mark=triangle*")):
            pts = [(b, x / (4 * int(s))) for b, x in zip(d["betas"], d["loops"][s][h]["finite"]) if x > 1e-9]
            curves.append((col + "," + mk, pts, "$h=%s$, $s=%s$" % (h, s)))
    plot("num_energy", "xmode=log,ymode=log,xlabel={$\\beta$},ylabel={$-\\delta_\\beta(\\Gamma)/(4s)$},legend pos=outer north east", curves)
    c = []
    for (b, st) in (("2", STYLES[0]), ("8", STYLES[1]), ("64", STYLES[2])):
        c.append((st, [(int(k), abs(v["0.2"][b])) for k, v in d["pairs"].items()], "$\\beta=%s$" % b))
    plot("num_pair", "ymode=log,xlabel={$d$},ylabel={interaction},xtick={1,2,3,4,5}", c)


def clusters():
    files = sorted(glob.glob("clusters_*.json"))
    runs = [json.load(open(f)) for f in files]
    runs.sort(key=lambda r: (r["h"], r["beta"]))
    col = {}
    curves = []
    for r in runs:
        N = 3 * r["L"] ** 3 * r["slices"]
        ks = sorted(int(k) for k in r["hist"])
        pts, tail = [], 0
        for k in reversed(ks):
            tail += k * r["hist"][str(k)]
            if r["hist"][str(k)] >= 3 or tail / k >= 10:
                pts.append((k, tail / N))
        i = col.setdefault(r["h"], len(col))
        j = sum(1 for q in runs if q["h"] == r["h"] and q["beta"] < r["beta"])
        curves.append((STYLES[i].split(",")[0] + ",mark=" + ["*", "square*", "triangle*", "diamond*"][j % 4], pts[::-1],
                       "$h=%g$, $\\beta=%g$" % (r["h"], r["beta"])))
    if curves:
        plot("num_clusters", "ymode=log,xlabel={$m$},ylabel={probability},legend pos=outer north east", curves)


def cleaning():
    d = json.load(open("cleaning.json"))
    curves = []
    for i, p in enumerate(sorted({r["p"] for r in d})):
        rs = sorted((r for r in d if r["p"] == p), key=lambda r: r["A"])
        pts = [(0, rs[0]["density"][0])] + [(r["A"], r["density"][-1]) for r in rs if r["density"][-1] > 0]
        curves.append((STYLES[i], pts, "$p=%g$" % p))
    plot("num_cleaning", "ymode=log,xlabel={$A$},ylabel={density of the flux}", curves)


def order4():
    d = json.load(open("flux_energy.json"))
    c = []
    for i, s in enumerate(("1", "2", "3", "4")):
        pts = [(h, d["loops"][s][str(h)]["zero"] / (4 * int(s) * h ** 4)) for h in d["hs"]]
        c.append((STYLES[i], pts, "$s=%s$" % s))
        print("s", s, ["%.4f" % y for _, y in pts])
    plot("num_order4", "xmin=0,xmax=0.27,ymin=0,ymax=1.1,xticklabel style={/pgf/number format/fixed},xlabel={$h$},ylabel={$-\\delta_\\infty(\\Gamma)/(4sh^4)$},legend pos=south west", c)


def layers():
    d = json.load(open("cleaning.json"))
    c = []
    for i, (p, A) in enumerate(((0.01, 4), (0.01, 6), (0.01, 8), (0.03, 8), (0.03, 12))):
        r = next(q for q in d if q["p"] == p and q["A"] == A)
        c.append((STYLES[i], [(k, v) for k, v in enumerate(r["density"]) if v > 0], "$p=%g$, $A=%d$" % (p, A)))
    plot("num_layers", "ymode=log,xlabel={number of layers},ylabel={density of the flux},xtick={0,...,8},legend pos=outer north east", c)


for f in (energy, clusters, cleaning, order4, layers):
    try:
        f()
    except FileNotFoundError as e:
        print("missing:", e.filename)
