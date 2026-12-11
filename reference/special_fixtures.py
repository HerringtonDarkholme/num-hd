"""Write reference values for the special package's tests.

Run from the repository root:

    uv run --no-project --with numpy --with scipy --with mpmath python reference/special_fixtures.py

It writes special/tests/data/scipy.json, which special/tests/scipy.hd
reads. `hd test` never runs this script; the JSON is committed.

Each function has a list of `[args..., value]` rows. The value is the
exact one, from mpmath at 50 digits, rounded to f64. Where mpmath has no
finite value (a pole, a domain edge), SciPy's convention is used: NaN or
±inf. SciPy itself is off by up to 1e-11 relative in places (`betaln`
with one tiny and one huge argument), and returns inf for `i0(713)`,
which is finite; the exact values are what the package matches.

Non-finite values are written as the strings "nan", "inf" and "-inf".
"""

import json
import pathlib

import mpmath as mp
import numpy as np
import scipy
import scipy.special as sp

mp.mp.dps = 50

rng = np.random.default_rng(20261210)


def enc(v):
    v = float(v)
    if v != v:
        return "nan"
    if v == float("inf"):
        return "inf"
    if v == float("-inf"):
        return "-inf"
    return v


def exact(m, args):
    """mpmath's value as a float, or None where it has no finite one."""
    try:
        v = m(*[mp.mpf(a) for a in args])
    except (ValueError, ZeroDivisionError, mp.libmp.libhyper.NoConvergence):
        return None
    if isinstance(v, mp.mpc):
        if v.imag != 0:
            return None
        v = v.real
    if not mp.isfinite(v):
        return None
    f = float(v)
    return f if f == f and abs(f) != float("inf") else None


def rows(f, m, *grids):
    out = []
    for args in zip(*grids):
        with np.errstate(all="ignore"):
            convention = float(f(*args))
        value = exact(m, args)
        out.append([enc(a) for a in args] + [enc(convention if value is None else value)])
    return out


def ln_abs_gamma(x):
    return mp.re(mp.loggamma(x))


def ln_abs_beta(a, b):
    return mp.re(mp.loggamma(a)) + mp.re(mp.loggamma(b)) - mp.re(mp.loggamma(a + b))


def erfcinv_exact(q):
    with mp.workdps(700):
        return mp.erfinv(1 - q)


def scaled(order):
    return lambda x: mp.exp(-abs(x)) * mp.besseli(order, x)


def mix(*parts):
    return [float(x) for p in parts for x in p]


# Arguments: edges, integers, a dense range, random points over decades.
g = mix([0.0, -0.0, 1.0, 2.0, 3.0, 0.5, 1.5, -0.5, -1.5, -1.0, -2.0, 1e-300, 1e-20, 1e-8, 170.0, 171.6, 171.7, -170.5],
        np.linspace(-10.25, 10.25, 83), np.linspace(0.9, 2.1, 25), 10 ** rng.uniform(-3, 2.2, 60), -(10 ** rng.uniform(-3, 2, 30)) + 0.37)
lg = mix(g, [1e5, 1e10, 1e100, 1e300], 10 ** rng.uniform(2, 6, 20))
dg = mix([1.4616321449683623, 1.0, 2.0, 0.5, -0.5, 1e-10, 1e3, 1e8], np.linspace(-6.3, 9.7, 60), 10 ** rng.uniform(-3, 4, 40))
e = mix([0.0, -0.0, 1e-300, 1e-10, 0.5, 1.0, 2.0, 3.0, 5.0, 6.0, 10.0, 26.0, 27.0, 30.0, -1.0, -5.0, -27.0],
        np.linspace(-6, 6, 97), 10 ** rng.uniform(-8, 1.4, 50))
ei = mix([0.0, 0.5, -0.5, 0.9, 0.99, 0.999999, -0.999999, 1e-10, 1.0 - 1e-15, 1.0, -1.0], np.linspace(-0.999, 0.999, 81))
eci = mix([1.0, 0.5, 1.5, 1e-10, 1e-100, 1e-300, 2.0 - 1e-12, 0.0, 2.0], 10 ** rng.uniform(-300, 0.3, 50))
a_inc = mix([0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 1000.0], 10 ** rng.uniform(-2, 3, 40))
x_inc = mix([0.1, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 1000.0], 10 ** rng.uniform(-3, 3, 40))
ab = 10 ** rng.uniform(-1, 2.5, 80)
ab2 = 10 ** rng.uniform(-1, 2.5, 80)
xb = rng.uniform(0, 1, 80)
bes = mix([0.0, 1e-10, 0.5, 1.0, 2.0, 5.0, 8.0, 10.0, 25.0, 29.9, 30.0, 30.1, 50.0, 100.0, 500.0, 700.0, 713.0, -1.0, -3.5, -30.5],
          np.linspace(0, 40, 81), 10 ** rng.uniform(-3, 2.8, 40))
lse_inputs = [list(rng.normal(0, 30, n)) for n in (1, 2, 5, 50)] + [[1000.0, 1000.0], [-1000.0, -1000.0, -999.0], [0.0]]

# Added with `stats`; a second generator keeps the rows above unchanged.
rng2 = np.random.default_rng(20261211)
nd = mix([0.0, 0.5, -0.5, 0.7, -0.7, 0.75, -0.75, 1.0, -1.0, 5.0, -5.0, -10.0, -20.0, -37.0, -38.4, 8.0, 8.3, 9.0, 40.0],
         np.linspace(-38, 8.5, 95), rng2.uniform(-38, 8, 40))
lnd = mix(nd, [-19.99, -20.0, -20.01, -25.0, -100.0, -1e3, -1e10, -1e100, 6.0, 6.01, 10.0, 30.0, 1e5])
# 150 and 300: the far upper tail once started past the root and stopped
# where Q underflowed (gammainccinv(150, 1e-300) was 6% high).
inv_a = [(a,) for a in (0.01, 0.1, 0.5, 1.0, 2.5, 10.0, 100.0, 150.0, 300.0, 1e4, 1e5)]
inv_p = [0.0, 1e-300, 1e-50, 1e-10, 1e-3, 0.1, 0.5, 0.9, 0.999, 1.0 - 1e-10, 1.0]
inv_ab = [(0.05, 0.5), (0.5, 0.5), (1.0, 1.0), (2.0, 3.0), (0.5, 20.0), (20.0, 0.5), (30.0, 40.0), (1000.0, 0.7), (2000.0, 3000.0)]
inv_bp = [0.0, 1e-200, 1e-30, 1e-6, 0.05, 0.5, 0.8, 0.999, 1.0 - 1e-12, 1.0]
ndp = mix([0.0, 1.0, 0.5, 1e-300, 1e-100, 1e-10, 0.025, 0.975, 1.0 - 1e-16, 1.0 - 1e-10, 0.3, 0.7], 10 ** rng2.uniform(-300, 0, 40), rng2.uniform(0, 1, 40))


def P(a, x):
    return mp.gammainc(a, 0, x, regularized=True)


def Q(a, x):
    return mp.gammainc(a, x, mp.inf, regularized=True)


def I(a, b, x):
    return mp.betainc(a, b, 0, x, regularized=True)


def log_ndtr_exact(x):
    x = mp.mpf(x)
    if x > 0:
        with mp.workdps(400):
            return mp.log1p(-mp.ncdf(-x))
    return mp.log(mp.ncdf(x))


def ndtri_exact(p):
    with mp.workdps(700):
        return mp.sqrt(2) * mp.erfinv(2 * mp.mpf(p) - 1)


def P_wide(a, x):
    """P(a, x), through 1 − Q where mpmath's lower series gives up."""
    try:
        return mp.gammainc(a, 0, x, regularized=True)
    except mp.libmp.libhyper.NoConvergence:
        with mp.workdps(400):
            return 1 - mp.gammainc(a, x, mp.inf, regularized=True)


def Q_wide(a, x):
    try:
        return mp.gammainc(a, x, mp.inf, regularized=True)
    except mp.libmp.libhyper.NoConvergence:
        with mp.workdps(400):
            return 1 - mp.gammainc(a, 0, x, regularized=True)


def Ic(a, b, x):
    """1 − I_x(a, b) without cancellation: I_(1−x)(b, a) when x ≥ 1/2,
    where 1 − x is exact, and 1 − I_x(a, b) with spare digits below, where
    1 − x might round to 1."""
    if x >= mp.mpf(0.5):
        return mp.betainc(b, a, 0, 1 - x, regularized=True)
    with mp.workdps(mp.mp.dps + 30):
        return 1 - mp.betainc(a, b, 0, x, regularized=True)


def solve(f, target, t0, to_x, lo, hi):
    """The x = to_x(t) with f(x) = target, f monotone in t: bisection,
    from a narrow bracket around t0 when it holds, else from [lo, hi]."""
    def side(t):
        return f(to_x(t)) - target > 0
    a, b = mp.mpf(t0) - mp.mpf("1e-3"), mp.mpf(t0) + mp.mpf("1e-3")
    if side(a) == side(b):
        a, b = mp.mpf(lo), mp.mpf(hi)
    sa = side(a)
    for _ in range(160):
        m = (a + b) / 2
        if side(m) == sa:
            a = m
        else:
            b = m
    return to_x((a + b) / 2)


def logit_x(t):
    return 1 / (1 + mp.exp(-t))


def inverse_rows(sf, f, kind, pairs, ps):
    """Rows [args..., x]: x solves f(args, x) = p exactly; SciPy's value
    seeds the bracket and supplies the convention at p = 0 and p = 1."""
    out = []
    for args in pairs:
        for p in ps:
            conv = float(sf(*args, p))
            if p in (0.0, 1.0) or conv != conv:
                out.append([enc(v) for v in (*args, p, conv)])
                continue
            g = lambda x: f(*[mp.mpf(v) for v in args], x)
            if kind == "gamma":
                t0 = mp.log(conv) if 0 < conv < float("inf") else mp.mpf(0)
                top = mp.log(args[0] + 60 * mp.sqrt(args[0]) + 800)
                x = solve(g, mp.mpf(p), t0, mp.exp, -10**5, top)
            else:
                c = min(max(conv, 1e-300), 1 - 1e-16)
                t0 = mp.log(c) - mp.log1p(-c)
                x = solve(g, mp.mpf(p), t0, logit_x, -10**6, 10**6)
            out.append([enc(v) for v in (*args, p, float(x))])
    return out


def lse(xs):
    return float(mp.log(mp.fsum(mp.exp(mp.mpf(x)) for x in xs)))


data = {
    "scipy": scipy.__version__,
    "gamma": rows(sp.gamma, mp.gamma, g),
    "ln_gamma": rows(sp.gammaln, ln_abs_gamma, lg),
    "digamma": rows(sp.digamma, mp.digamma, dg),
    "beta": rows(sp.beta, mp.beta, ab, ab2) + rows(sp.beta, mp.beta, [0.5, 1.0, 2.5, -0.5, -1.5, 1e-5], [0.5, 3.0, 2.5, 2.0, 0.25, 1e-5]),
    "ln_beta": rows(sp.betaln, ln_abs_beta, ab, ab2) + rows(sp.betaln, ln_abs_beta, [1e5, 1e-5, 300.0], [1e5, 1e5, 2.0]),
    "erf": rows(sp.erf, mp.erf, e),
    "erfc": rows(sp.erfc, mp.erfc, e),
    "erfinv": rows(sp.erfinv, mp.erfinv, ei),
    "erfcinv": rows(sp.erfcinv, erfcinv_exact, eci),
    "gammainc": rows(sp.gammainc, P, a_inc, x_inc) + rows(sp.gammainc, P, [1.0, 2.0, 0.5], [0.0, 0.0, 1e-10]),
    "gammaincc": rows(sp.gammaincc, Q, a_inc, x_inc) + rows(sp.gammaincc, Q, [1.0, 50.0, 0.5], [0.0, 1e3, 40.0]),
    "betainc": rows(sp.betainc, I, ab, ab2, xb) + rows(sp.betainc, I, [1.0, 2.0, 0.5, 5.0], [1.0, 3.0, 0.5, 5.0], [0.0, 1.0, 0.5, 0.5]),
    "i0": rows(sp.i0, lambda x: mp.besseli(0, x), bes),
    "i0e": rows(sp.i0e, scaled(0), bes),
    "i1": rows(sp.i1, lambda x: mp.besseli(1, x), bes),
    "i1e": rows(sp.i1e, scaled(1), bes),
    "j0": rows(sp.j0, lambda x: mp.besselj(0, x), bes),
    "j1": rows(sp.j1, lambda x: mp.besselj(1, x), bes),
    "expit": rows(sp.expit, lambda x: 1 / (1 + mp.exp(-x)), e + [-800.0, 800.0, -40.0, 40.0]),
    "logit": rows(sp.logit, lambda p: mp.log(p / (1 - p)), mix(xb, [0.0, 1.0, 0.5, 1e-300, 1.0 - 1e-16])),
    "factorial": rows(lambda n: sp.factorial(n, exact=False), lambda n: mp.gamma(n + 1), [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 170.0, 171.0]),
    "binom": rows(sp.binom, mp.binomial, [5.0, 10.0, 50.0, 100.0, 1000.0, 5.5, 3.0, 60.0], [2.0, 3.0, 25.0, 50.0, 3.0, 2.0, 5.0, 30.0]),
    "logsumexp": [[[enc(v) for v in xs], enc(lse(xs))] for xs in lse_inputs],
    "betaincc": rows(sp.betaincc, Ic, ab, ab2, xb) + rows(sp.betaincc, Ic, [1.0, 2.0, 0.5, 5.0, 30.0], [1.0, 3.0, 0.5, 5.0, 2.0], [0.0, 1.0, 0.5, 0.5, 0.999]),
    "ndtr": rows(sp.ndtr, mp.ncdf, nd),
    "log_ndtr": rows(sp.log_ndtr, log_ndtr_exact, lnd),
    "ndtri": rows(sp.ndtri, ndtri_exact, ndp),
    "gammaincinv": inverse_rows(sp.gammaincinv, P_wide, "gamma", inv_a, inv_p),
    "gammainccinv": inverse_rows(sp.gammainccinv, Q_wide, "gamma", inv_a, inv_p),
    "betaincinv": inverse_rows(sp.betaincinv, I, "beta", inv_ab, inv_bp),
    "betainccinv": inverse_rows(sp.betainccinv, Ic, "beta", inv_ab, inv_bp),
}
out = pathlib.Path(__file__).resolve().parent.parent / "special" / "tests" / "data" / "scipy.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, allow_nan=False) + "\n")
print(f"wrote {sum(len(v) for v in data.values() if isinstance(v, list))} rows to {out}")
