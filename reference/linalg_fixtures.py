"""Write NumPy and SciPy reference values for the linalg package's tests.

Run from the repository root:

    uv run --no-project --with numpy --with scipy python reference/linalg_fixtures.py

It writes linalg/tests/data/numpy.json, which linalg/tests/numpy.hd reads.
`hd test` never runs this script; the JSON is committed.

Matrices are nested lists of rows. Eigenvalues of general matrices are
`[re, im]` pairs sorted by real part, then imaginary part; the tests sort
theirs the same way. Singular vectors and eigenvectors are unique only up
to sign, so the tests check their defining equations instead.
"""

import json
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg as sl

rng = np.random.default_rng(20261210)
OUT = Path(__file__).resolve().parent.parent / "linalg" / "tests" / "data" / "numpy.json"


def m(a):
    return [[float(v) for v in row] for row in np.atleast_2d(a)]


def v(a):
    return [float(x) for x in a]


def normal(r, c):
    return rng.standard_normal((r, c))


def sorted_eigs(w):
    w = sorted(w, key=lambda z: (round(z.real, 9), z.imag))
    return [[float(z.real), float(z.imag)] for z in w]


def spd(n):
    a = normal(n, n)
    return a @ a.T + n * np.eye(n)


squares = [normal(n, n) for n in (1, 2, 3, 5, 8, 17)]
# A row swap is needed at the first step, and a matrix with an exact zero
# pivot that is still nonsingular.
squares.append(np.array([[0.0, 2.0, 1.0], [3.0, 1.0, 0.0], [1.0, 0.0, 4.0]]))
singular = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

cases = {"solve": [], "det": [], "inv": [], "lu": [], "cholesky": [], "qr": [], "eigh": [], "eigvals": [],
         "svd": [], "lstsq": [], "pinv": [], "rank": [], "norms": [], "power": []}

for a in squares:
    b = rng.standard_normal(a.shape[0])
    cases["solve"].append({"a": m(a), "b": v(b), "x": v(np.linalg.solve(a, b))})
    cases["det"].append({"a": m(a), "det": float(np.linalg.det(a))})
    cases["inv"].append({"a": m(a), "inv": m(np.linalg.inv(a))})
    p, l, u = sl.lu(a)
    cases["lu"].append({"a": m(a), "p": m(p), "l": m(l), "u": m(u)})
cases["det"].append({"a": m(singular), "det": float(np.linalg.det(singular))})

for n in (1, 2, 4, 9):
    a = spd(n)
    cases["cholesky"].append({"a": m(a), "l": m(np.linalg.cholesky(a))})

for r, c in ((1, 1), (4, 4), (6, 3), (3, 6), (7, 1), (1, 5), (5, 5)):
    a = normal(r, c)
    if (r, c) == (5, 5):
        a[:, 2] = a[:, 0] + a[:, 1]  # rank-deficient
    q, rr = np.linalg.qr(a)
    cases["qr"].append({"a": m(a), "q": m(q), "r": m(rr)})

for n in (1, 2, 3, 6, 12):
    a = normal(n, n)
    a = a + a.T
    cases["eigh"].append({"a": m(a), "values": v(np.linalg.eigvalsh(a))})
# Repeated eigenvalues.
cases["eigh"].append({"a": m(np.diag([2.0, 1.0, 2.0, 1.0])), "values": [1.0, 1.0, 2.0, 2.0]})

generals = [normal(n, n) for n in (1, 2, 3, 4, 7, 10)]
generals.append(np.array([[0.0, -1.0], [1.0, 0.0]]))  # rotation: ±i
generals.append(np.array([[2.0, 1.0], [0.0, 2.0]]))  # defective
# The companion matrix of (x − 1)(x − 2)(x − 3)(x + 0.5)(x² + 1), as
# numpy.roots builds it.
coeffs = np.poly([1.0, 2.0, 3.0, -0.5, 1j, -1j]).real
comp = np.diag(np.ones(len(coeffs) - 2), -1)
comp[0, :] = -coeffs[1:] / coeffs[0]
generals.append(comp)
# Badly scaled: balancing matters.
generals.append(np.array([[1.0, 1e6, 0.0], [1e-6, 2.0, 1e6], [0.0, 1e-6, 3.0]]))
for a in generals:
    cases["eigvals"].append({"a": m(a), "values": sorted_eigs(np.linalg.eigvals(a))})

for r, c in ((1, 1), (3, 3), (6, 4), (4, 6), (10, 3), (1, 4), (5, 5)):
    a = normal(r, c)
    if (r, c) == (5, 5):
        a[:, 3] = 2 * a[:, 1] - a[:, 0]
    cases["svd"].append({"a": m(a), "s": v(np.linalg.svd(a, compute_uv=False))})
cases["svd"].append({"a": m(np.zeros((3, 2))), "s": [0.0, 0.0]})

for r, c, deficient in ((6, 3, False), (3, 6, False), (5, 4, True), (4, 4, False)):
    a = normal(r, c)
    if deficient:
        a[:, 2] = a[:, 0] - 3 * a[:, 1]
    b = rng.standard_normal(r)
    x, res, rank, s = np.linalg.lstsq(a, b)
    cases["lstsq"].append({"a": m(a), "b": v(b), "x": v(x), "rank": int(rank), "s": v(s),
                           "residual": float(np.sum((a @ x - b) ** 2))})

for r, c, deficient in ((4, 6, False), (6, 4, True), (3, 3, False)):
    a = normal(r, c)
    if deficient:
        a[:, 1] = 0.5 * a[:, 0]
    cases["pinv"].append({"a": m(a), "pinv": m(np.linalg.pinv(a))})

for a in [normal(4, 4), singular, normal(3, 5), np.outer([1.0, 2.0, 3.0], [1.0, -1.0]), np.zeros((2, 3))]:
    cases["rank"].append({"a": m(a), "rank": int(np.linalg.matrix_rank(a))})

for a in [normal(3, 3), normal(4, 2), normal(1, 5), squares[4]]:
    entry = {"a": m(a), "fro": float(np.linalg.norm(a, "fro")), "one": float(np.linalg.norm(a, 1)),
             "inf": float(np.linalg.norm(a, np.inf)), "two": float(np.linalg.norm(a, 2))}
    if a.shape[0] == a.shape[1]:
        entry["cond"] = float(np.linalg.cond(a))
    cases["norms"].append(entry)

for k in (0, 1, 2, 5, -1, -3):
    a = normal(4, 4)
    cases["power"].append({"a": m(a), "k": k, "power": m(np.linalg.matrix_power(a, k))})

cases["versions"] = {"numpy": np.__version__, "scipy": scipy.__version__}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(cases, indent=1) + "\n")
print(f"wrote {sum(len(c) for k, c in cases.items() if k != 'versions')} cases to {OUT}")
