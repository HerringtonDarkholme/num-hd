"""Write numpy.polynomial reference values for the poly package's tests.

Run from the repository root:

    uv run --no-project --with numpy --with mpmath python reference/poly_fixtures.py

It writes poly/tests/data/numpy.json, which poly/tests/numpy.hd reads.
`hd test` never runs this script; the JSON is committed.

Each basis has a list of cases per operation, under the names hd uses
(Power, Chebyshev, Legendre, Laguerre, Hermite, HermiteE). Complex
numbers are `[re, im]` pairs. Roots are sorted by real part, then
imaginary part, as NumPy returns them.

Gauss rules are exact, not NumPy's: Golub-Welsch in mpmath at 50 digits,
rounded to f64. NumPy's own Legendre weights at 60 points are off by up
to 2.3e-12 relative.
"""

import json
from pathlib import Path

import mpmath as mp
import numpy as np
import numpy.polynomial as P

mp.mp.dps = 50

rng = np.random.default_rng(20261210)
OUT = Path(__file__).resolve().parent.parent / "poly" / "tests" / "data" / "numpy.json"

KINDS = {
    "Power": (P.Polynomial, P.polynomial),
    "Chebyshev": (P.Chebyshev, P.chebyshev),
    "Legendre": (P.Legendre, P.legendre),
    "Laguerre": (P.Laguerre, P.laguerre),
    "Hermite": (P.Hermite, P.hermite),
    "HermiteE": (P.HermiteE, P.hermite_e),
}
VANDER = {"Power": "polyvander", "Chebyshev": "chebvander", "Legendre": "legvander", "Laguerre": "lagvander",
          "Hermite": "hermvander", "HermiteE": "hermevander"}
# The symmetric Jacobi matrix of each weight (diagonal a_k, off-diagonal
# b_k for k >= 1) and the integral of the weight.
JACOBI = {
    "Chebyshev": (lambda k: 0, lambda k: mp.sqrt(mp.mpf(1) / 2) if k == 1 else mp.mpf(1) / 2, mp.pi),
    "Legendre": (lambda k: 0, lambda k: k / mp.sqrt(4 * k * k - 1), mp.mpf(2)),
    "Laguerre": (lambda k: 2 * k + 1, lambda k: mp.mpf(k), mp.mpf(1)),
    "Hermite": (lambda k: 0, lambda k: mp.sqrt(mp.mpf(k) / 2), mp.sqrt(mp.pi)),
    "HermiteE": (lambda k: 0, lambda k: mp.sqrt(mp.mpf(k)), mp.sqrt(2 * mp.pi)),
}


def exact_gauss(name, n):
    a, b, total = JACOBI[name]
    j = mp.matrix(n, n)
    for k in range(n):
        j[k, k] = a(k)
        if k + 1 < n:
            j[k, k + 1] = j[k + 1, k] = b(k + 1)
    e, q = mp.eigsy(j)
    rule = sorted((e[i], total * q[0, i] ** 2) for i in range(n))
    return [float(x) for x, _ in rule], [float(w) for _, w in rule]


def v(a):
    return [float(x) for x in a]


def cv(a):
    return [[float(z.real), float(z.imag)] for z in np.asarray(a, dtype=complex)]


def coef(n):
    return rng.uniform(-2, 2, n)


data = {}
for name, (cls, mod) in KINDS.items():
    d = {}
    xs = np.linspace(-1.5, 1.5, 7) if name != "Laguerre" else np.linspace(0, 4, 7)
    d["eval"] = []
    for n in (1, 2, 6, 12):
        c = coef(n)
        d["eval"].append({"coef": v(c), "x": v(xs), "y": v(cls(c)(xs))})
    d["mul"] = []
    for n1, n2 in ((1, 3), (4, 5), (7, 2)):
        a, b = coef(n1), coef(n2)
        d["mul"].append({"a": v(a), "b": v(b), "product": v((cls(a) * cls(b)).coef)})
    d["divmod"] = []
    for n1, n2 in ((7, 3), (3, 5), (5, 1), (6, 6)):
        a, b = coef(n1), coef(n2)
        q, r = divmod(cls(a), cls(b))
        d["divmod"].append({"a": v(a), "b": v(b), "quo": v(q.coef), "rem": v(r.coef)})
    c = coef(6)
    d["deriv"] = [{"coef": v(c), "m": m, "out": v(cls(c).deriv(m).coef)} for m in (1, 2, 5)]
    d["integ"] = [
        {"coef": v(c), "m": 1, "k": [0.5], "lbnd": 0.3, "out": v(cls(c).integ(1, [0.5], 0.3).coef)},
        {"coef": v(c), "m": 2, "k": [1.0, -1.0], "lbnd": 0.0, "out": v(cls(c).integ(2, [1.0, -1.0], 0.0).coef)},
        {"coef": [0.0], "m": 1, "k": [2.0], "lbnd": 0.0, "out": v(cls([0.0]).integ(1, [2.0]).coef)},
    ]
    d["roots"] = []
    for c in (coef(2), coef(3), coef(6), coef(9), np.array([1.0, 2.0, 3.0, 0.0])):
        d["roots"].append({"coef": v(c), "roots": cv(cls(c).roots())})
    real_roots = np.array([-1.0, 0.25, 0.5, 2.0])
    d["fromroots"] = {"roots": v(real_roots), "coef": v(cls.fromroots(real_roots).coef)}
    c = coef(7)
    d["to_power"] = {"coef": v(c), "out": v(cls(c).convert(kind=P.Polynomial).coef)}
    d["from_power"] = {"coef": v(c), "out": v(P.Polynomial(c).convert(kind=cls).coef)}
    x = np.linspace(-3.0, 5.0, 40)
    y = np.sin(x) + 0.1 * x * x + 0.05 * np.cos(7 * x)
    w = 1.0 + 0.5 * np.cos(x)
    fit = cls.fit(x, y, 5)
    wfit = cls.fit(x, y, 4, w=w)
    d["fit"] = {"x": v(x), "y": v(y), "w": v(w), "coef": v(fit.coef), "domain": v(fit.domain),
                "weighted": v(wfit.coef)}
    d["vander"] = {"x": v(xs), "deg": 4, "matrix": [v(r) for r in getattr(mod, VANDER[name])(xs, 4)]}
    mapped = cls(coef(5), domain=[2.0, 7.0])
    pts = np.linspace(2.0, 7.0, 6)
    d["domain"] = {"coef": v(mapped.coef), "domain": v(mapped.domain), "window": v(mapped.window), "x": v(pts),
                   "y": v(mapped(pts)), "deriv": v(mapped.deriv().coef), "integ": v(mapped.integ(1, [0.0], 3.0).coef),
                   "roots": cv(mapped.roots()), "converted": v(mapped.convert().coef)}
    if name in JACOBI:
        d["gauss"] = []
        for n in (1, 2, 5, 20, 60):
            x, w = exact_gauss(name, n)
            d["gauss"].append({"n": n, "x": x, "w": w})
    data[name] = d

data["chebpts1"] = [{"n": n, "x": v(P.chebyshev.chebpts1(n))} for n in (1, 2, 5, 8)]
data["chebpts2"] = [{"n": n, "x": v(P.chebyshev.chebpts2(n))} for n in (2, 3, 5, 8)]
data["chebinterpolate_exp"] = [{"deg": d, "coef": v(P.chebyshev.chebinterpolate(np.exp, d))} for d in (0, 3, 10)]
zs = np.array([1 + 2j, 1 - 2j, 3.0, -0.5 + 0.25j])
data["from_complex_roots"] = {"roots": cv(zs), "coef": cv(np.poly(zs)[::-1])}
data["versions"] = {"numpy": np.__version__}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, indent=1) + "\n")
print(f"wrote {OUT}")
