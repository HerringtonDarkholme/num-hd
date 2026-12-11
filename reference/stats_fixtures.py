"""Write reference values for the stats package's tests.

Run from the repository root:

    uv run --no-project --with numpy==2.5.5 --with scipy==1.18.1 --with mpmath python reference/stats_fixtures.py

It writes stats/tests/data/scipy.json, which stats/tests/scipy.hd reads.
`hd test` never runs this script; the JSON is committed.

- Distributions: pdf, cdf, sf and their logs are exact (mpmath, 50
  digits, closed forms), as are the quantiles, solved by bisection at 50
  digits; discrete quantiles are found on the exact cdf. Moments, medians
  and entropies are SciPy's closed forms.
- Descriptive statistics and tests are defined by NumPy and SciPy, so
  their values are the reference.

Non-finite values are written as the strings "nan", "inf" and "-inf".
"""

import json
import math
import pathlib

import mpmath as mp
import numpy as np
import scipy
from scipy import stats

mp.mp.dps = 50
rng = np.random.default_rng(20261212)


def enc(v):
    v = float(v)
    if v != v:
        return "nan"
    if v == math.inf:
        return "inf"
    if v == -math.inf:
        return "-inf"
    return v


def encl(vs):
    return [enc(v) for v in vs]


M = mp.mpf

# ---- continuous distributions ----
# Each: hd name, parameters, SciPy frozen distribution, support kind, and
# mpmath pdf, cdf, sf of an mpf x.


def normal(mu, s):
    z = lambda x: (x - mu) / s
    return dict(pdf=lambda x: mp.npdf(z(x)) / s, cdf=lambda x: mp.ncdf(z(x)), sf=lambda x: mp.ncdf(-z(x)))


def uniform(lo, hi):
    w = M(hi) - lo
    return dict(pdf=lambda x: 1 / w if lo <= x <= hi else M(0),
                cdf=lambda x: min(max((x - lo) / w, M(0)), M(1)),
                sf=lambda x: min(max((hi - x) / w, M(0)), M(1)))


def exponential(s):
    return dict(pdf=lambda x: mp.exp(-x / s) / s if x >= 0 else M(0),
                cdf=lambda x: -mp.expm1(-x / s) if x > 0 else M(0),
                sf=lambda x: mp.exp(-x / s) if x > 0 else M(1))


def gamma_(a, s):
    a, s = M(a), M(s)
    return dict(pdf=lambda x: mp.exp((a - 1) * mp.log(x / s) - x / s - mp.loggamma(a)) / s if x > 0 else M(0),
                cdf=lambda x: mp.gammainc(a, 0, x / s, regularized=True) if x > 0 else M(0),
                sf=lambda x: mp.gammainc(a, x / s, mp.inf, regularized=True) if x > 0 else M(1))


def beta_(a, b):
    a, b = M(a), M(b)
    lb = mp.log(mp.beta(a, b))

    def sf(x):
        if x <= 0:
            return M(1)
        if x >= 1:
            return M(0)
        with mp.workdps(400):
            return mp.betainc(b, a, 0, 1 - x, regularized=True)
    return dict(pdf=lambda x: mp.exp((a - 1) * mp.log(x) + (b - 1) * mp.log1p(-x) - lb) if 0 < x < 1 else M(0),
                cdf=lambda x: mp.betainc(a, b, 0, x, regularized=True) if 0 < x < 1 else M(0 if x <= 0 else 1),
                sf=sf)


def student_t(n):
    n = M(n)
    c = mp.exp(mp.loggamma((n + 1) / 2) - mp.loggamma(n / 2)) / mp.sqrt(n * mp.pi)

    def lower(x):  # Pr(T ≤ x) for x ≤ 0; 300 digits, or it cancels to 0 for large n
        with mp.workdps(300):
            return mp.betainc(n / 2, M(1) / 2, 0, n / (n + x * x), regularized=True) / 2

    def cdf(x):
        if abs(x) < 1:
            # Near 0, n/(n + x²) ≈ 1 − x² would cancel: the other form.
            # Only there: ½ − half cancels when the tail is tiny.
            with mp.workdps(300):
                half = mp.betainc(M(1) / 2, n / 2, 0, x * x / (n + x * x), regularized=True) / 2
                return M(1) / 2 + (half if x > 0 else -half)
        return lower(x) if x <= 0 else 1 - lower(-x)
    return dict(pdf=lambda x: c * (1 + x * x / n) ** (-(n + 1) / 2), cdf=cdf, sf=lambda x: cdf(-x))


def fisher(m, n):
    m, n = M(m), M(n)
    lb = mp.log(mp.beta(m / 2, n / 2))
    return dict(pdf=lambda x: mp.exp((m / 2) * mp.log(m / n) + (m / 2 - 1) * mp.log(x) - (m + n) / 2 * mp.log1p(m * x / n) - lb) if x > 0 else M(0),
                cdf=lambda x: mp.betainc(m / 2, n / 2, 0, m * x / (m * x + n), regularized=True) if x > 0 else M(0),
                sf=lambda x: mp.betainc(n / 2, m / 2, 0, n / (m * x + n), regularized=True) if x > 0 else M(1))


def lognormal(mu, s):
    z = lambda x: (mp.log(x) - mu) / s
    return dict(pdf=lambda x: mp.npdf(z(x)) / (x * s) if x > 0 else M(0),
                cdf=lambda x: mp.ncdf(z(x)) if x > 0 else M(0),
                sf=lambda x: mp.ncdf(-z(x)) if x > 0 else M(1))


def cauchy(loc, s):
    z = lambda x: (x - loc) / s
    return dict(pdf=lambda x: 1 / (mp.pi * s * (1 + z(x) ** 2)),
                cdf=lambda x: mp.atan2(1, -z(x)) / mp.pi, sf=lambda x: mp.atan2(1, z(x)) / mp.pi)


def laplace(loc, s):
    z = lambda x: (x - loc) / s
    return dict(pdf=lambda x: mp.exp(-abs(z(x))) / (2 * s),
                cdf=lambda x: mp.exp(z(x)) / 2 if z(x) < 0 else 1 - mp.exp(-z(x)) / 2,
                sf=lambda x: mp.exp(-z(x)) / 2 if z(x) > 0 else 1 - mp.exp(z(x)) / 2)


def logistic(loc, s):
    z = lambda x: (x - loc) / s
    return dict(pdf=lambda x: mp.exp(-z(x)) / (s * (1 + mp.exp(-z(x))) ** 2),
                cdf=lambda x: 1 / (1 + mp.exp(-z(x))), sf=lambda x: 1 / (1 + mp.exp(z(x))))


def gumbel(loc, s):
    z = lambda x: (x - loc) / s
    return dict(pdf=lambda x: mp.exp(-z(x) - mp.exp(-z(x))) / s,
                cdf=lambda x: mp.exp(-mp.exp(-z(x))), sf=lambda x: -mp.expm1(-mp.exp(-z(x))))


def weibull(k, lam):
    k, lam = M(k), M(lam)
    y = lambda x: x / lam
    return dict(pdf=lambda x: (k / lam) * y(x) ** (k - 1) * mp.exp(-y(x) ** k) if x > 0 else M(0),
                cdf=lambda x: -mp.expm1(-y(x) ** k) if x > 0 else M(0),
                sf=lambda x: mp.exp(-y(x) ** k) if x > 0 else M(1))


def pareto(b, xm):
    b, xm = M(b), M(xm)
    return dict(pdf=lambda x: b * xm ** b / x ** (b + 1) if x >= xm else M(0),
                cdf=lambda x: -mp.expm1(b * mp.log(xm / x)) if x > xm else M(0),
                sf=lambda x: (xm / x) ** b if x > xm else M(1))


def rayleigh(s):
    y = lambda x: x / s
    return dict(pdf=lambda x: y(x) / s * mp.exp(-y(x) ** 2 / 2) if x > 0 else M(0),
                cdf=lambda x: -mp.expm1(-y(x) ** 2 / 2) if x > 0 else M(0),
                sf=lambda x: mp.exp(-y(x) ** 2 / 2) if x > 0 else M(1))


CONTINUOUS = [
    ("normal", [0.0, 1.0], stats.norm(0, 1), "real", normal(0, 1)),
    ("normal", [3.0, 0.5], stats.norm(3, 0.5), "real", normal(3, 0.5)),
    ("normal", [-2.0, 7.0], stats.norm(-2, 7), "real", normal(-2, 7)),
    ("uniform", [0.0, 1.0], stats.uniform(0, 1), "unit", uniform(0, 1)),
    ("uniform", [-3.0, 5.0], stats.uniform(-3, 8), "box", uniform(-3, 5)),
    ("exponential", [1.0], stats.expon(scale=1), "positive", exponential(1)),
    ("exponential", [0.25], stats.expon(scale=0.25), "positive", exponential(0.25)),
    ("gamma", [0.5, 1.0], stats.gamma(0.5, scale=1), "positive", gamma_(0.5, 1)),
    ("gamma", [3.0, 2.0], stats.gamma(3, scale=2), "positive", gamma_(3, 2)),
    ("gamma", [0.01, 1.0], stats.gamma(0.01, scale=1), "positive", gamma_(0.01, 1)),
    ("gamma", [150.0, 0.1], stats.gamma(150, scale=0.1), "positive", gamma_(150, 0.1)),
    ("chi2", [1.0], stats.chi2(1), "positive", gamma_(0.5, 2)),
    ("chi2", [4.5], stats.chi2(4.5), "positive", gamma_(2.25, 2)),
    ("chi2", [100.0], stats.chi2(100), "positive", gamma_(50, 2)),
    ("beta", [0.5, 0.5], stats.beta(0.5, 0.5), "unit", beta_(0.5, 0.5)),
    ("beta", [2.0, 5.0], stats.beta(2, 5), "unit", beta_(2, 5)),
    ("beta", [30.0, 3.0], stats.beta(30, 3), "unit", beta_(30, 3)),
    ("beta", [0.1, 4.0], stats.beta(0.1, 4), "unit", beta_(0.1, 4)),
    ("t", [1.0], stats.t(1), "real", student_t(1)),
    ("t", [2.5], stats.t(2.5), "real", student_t(2.5)),
    ("t", [30.0], stats.t(30), "real", student_t(30)),
    ("t", [10000.0], stats.t(10000), "real", student_t(10000)),
    ("f", [1.0, 1.0], stats.f(1, 1), "positive", fisher(1, 1)),
    ("f", [5.0, 12.0], stats.f(5, 12), "positive", fisher(5, 12)),
    ("f", [30.0, 2.5], stats.f(30, 2.5), "positive", fisher(30, 2.5)),
    ("lognormal", [0.0, 1.0], stats.lognorm(1.0, scale=1.0), "positive", lognormal(0, 1)),
    ("lognormal", [1.5, 0.3], stats.lognorm(0.3, scale=math.exp(1.5)), "positive", lognormal(1.5, 0.3)),
    ("cauchy", [0.0, 1.0], stats.cauchy(0, 1), "real", cauchy(0, 1)),
    ("cauchy", [2.0, 3.0], stats.cauchy(2, 3), "real", cauchy(2, 3)),
    ("laplace", [0.0, 1.0], stats.laplace(0, 1), "real", laplace(0, 1)),
    ("laplace", [-1.0, 2.0], stats.laplace(-1, 2), "real", laplace(-1, 2)),
    ("logistic", [0.0, 1.0], stats.logistic(0, 1), "real", logistic(0, 1)),
    ("logistic", [3.0, 0.5], stats.logistic(3, 0.5), "real", logistic(3, 0.5)),
    ("gumbel", [0.0, 1.0], stats.gumbel_r(0, 1), "real", gumbel(0, 1)),
    ("gumbel", [1.0, 2.0], stats.gumbel_r(1, 2), "real", gumbel(1, 2)),
    ("weibull", [0.5, 1.0], stats.weibull_min(0.5, scale=1), "positive", weibull(0.5, 1)),
    ("weibull", [2.0, 3.0], stats.weibull_min(2, scale=3), "positive", weibull(2, 3)),
    ("weibull", [7.0, 1.0], stats.weibull_min(7, scale=1), "positive", weibull(7, 1)),
    ("pareto", [1.5, 1.0], stats.pareto(1.5, scale=1), "above", pareto(1.5, 1)),
    ("pareto", [4.0, 2.0], stats.pareto(4, scale=2), "above", pareto(4, 2)),
    ("rayleigh", [1.0], stats.rayleigh(scale=1), "positive", rayleigh(1)),
    ("rayleigh", [2.5], stats.rayleigh(scale=2.5), "positive", rayleigh(2.5)),
]

PROBS = [1e-300, 1e-100, 1e-20, 1e-6, 0.01, 0.25, 0.5, 0.75, 0.99, 1 - 1e-10]
POINT_PROBS = [1e-200, 1e-12, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-12]


def log_tail(f, g, x):
    """ln f(x) where f + g = 1, from whichever side keeps its digits."""
    v = f(x)
    if v > 0.5:
        return mp.log1p(-g(x))
    return mp.log(v) if v > 0 else -mp.inf


def transform(kind):
    """x(t) increasing onto the support, and its inverse."""
    if kind == "real":
        return (lambda t: t), (lambda x: x)
    if kind in ("positive", "above"):
        return mp.exp, mp.log
    if kind == "unit":
        return (lambda t: 1 / (1 + mp.exp(-t))), (lambda x: mp.log(x / (1 - x)))
    if kind == "box":
        return (lambda t: M(-3) + 8 / (1 + mp.exp(-t))), (lambda x: mp.log((x + 3) / (5 - x)))
    raise ValueError(kind)


def quantile(fn, target, kind, guess):
    """The x with fn(x) = target (fn increasing), bracketed by stepping
    out from SciPy's answer and then bisected at 50 digits."""
    x_of, t_of = transform(kind)
    t0 = M(0)
    if math.isfinite(guess):
        try:
            t0 = t_of(M(guess))
        except (ValueError, ZeroDivisionError):
            pass
        if not mp.isfinite(t0):
            t0 = M(0)
    g = lambda t: fn(x_of(t)) - target
    step = M(1e-6) * (1 + abs(t0))
    lo = hi = t0
    if g(t0) < 0:
        while g(hi) < 0:
            lo, hi, step = hi, hi + step, step * 2
    else:
        while g(lo) >= 0:
            hi, lo, step = lo, lo - step, step * 2
    for _ in range(400):
        m = (lo + hi) / 2
        if g(m) < 0:
            lo = m
        else:
            hi = m
        if hi - lo <= M(10) ** -45 * max(1, abs(lo)):
            break
    return x_of((lo + hi) / 2)


def log_pdf(f, x):
    """ln pdf(x) at 400 digits: at 50, exp(-1e-200) is exactly 1."""
    with mp.workdps(400):
        v = f["pdf"](x)
        return mp.log(v) if v > 0 else -mp.inf


def continuous_case(name, params, frozen, kind, f):
    print(name, params, flush=True)
    xs = set()
    for p in POINT_PROBS:
        for v in (frozen.ppf(p), frozen.isf(p)):
            if math.isfinite(v):
                xs.add(float(v))
    lo, hi = frozen.support()
    for extra in (lo - 1.0, hi + 1.0, frozen.mean(), frozen.median() * 1.5 + 0.1):
        if math.isfinite(extra):
            xs.add(float(extra))
    xs = sorted(xs)
    row = {"name": name, "params": params, "x": encl(xs)}
    # At an end of the support the density is a convention (∞ for
    # gamma(½) at 0, say): SciPy's. Elsewhere it is exact.
    edge = lambda x: x == lo or x == hi
    row["pdf"] = encl(frozen.pdf(x) if edge(x) else f["pdf"](M(x)) for x in xs)
    row["logpdf"] = encl(frozen.logpdf(x) if edge(x) else log_pdf(f, M(x)) for x in xs)
    row["cdf"] = encl(f["cdf"](M(x)) for x in xs)
    row["sf"] = encl(f["sf"](M(x)) for x in xs)
    row["logcdf"] = encl(log_tail(f["cdf"], f["sf"], M(x)) for x in xs)
    row["logsf"] = encl(log_tail(f["sf"], f["cdf"], M(x)) for x in xs)
    row["p"] = PROBS
    row["ppf"] = encl(quantile(f["cdf"], M(p), kind, float(frozen.ppf(p))) for p in PROBS)
    row["isf"] = encl(quantile(lambda x: -f["sf"](x), -M(p), kind, float(frozen.isf(p))) for p in PROBS)
    m, v = frozen.stats("mv")
    row["mean"] = enc(m)
    row["var"] = enc(v)
    # SciPy's median is its ppf(0.5), off by 1e-13 for gamma(0.01).
    row["median"] = enc(quantile(f["cdf"], M(0.5), kind, float(frozen.median())))
    row["entropy"] = enc(frozen.entropy())
    return row


# ---- discrete distributions ----


def binom_f(n, p):
    n, p = int(n), M(p)
    with mp.workdps(100):
        q = 1 - p
    pmf = lambda k: mp.binomial(n, k) * p ** k * q ** (n - k) if 0 <= k <= n else M(0)

    def below(k):
        """Pr(X ≤ k) summed down from k until the terms vanish."""
        if k < 0:
            return M(0)
        if k >= n:
            return M(1)
        term, total, j = pmf(k), M(0), k
        while j >= 0 and term > total * M(10) ** -60:
            total += term
            term = term * j / (n - j + 1) * q / p
            j -= 1
        return total

    def above(k):
        """Pr(X > k) summed up from k + 1."""
        if k < 0:
            return M(1)
        if k >= n:
            return M(0)
        term, total, j = pmf(k + 1), M(0), k + 1
        while j <= n and term > total * M(10) ** -60:
            total += term
            term = term * (n - j) / (j + 1) * p / q
            j += 1
        return total

    mean = n * p
    return dict(pmf=pmf,
                cdf=lambda k: below(k) if k < mean else 1 - above(k),
                sf=lambda k: above(k) if k >= mean else 1 - below(k))


def poisson_f(mu):
    mu = M(mu)
    return dict(pmf=lambda k: mp.exp(-mu + k * mp.log(mu) - mp.loggamma(k + 1)) if k >= 0 else M(0),
                cdf=lambda k: mp.gammainc(k + 1, mu, mp.inf, regularized=True) if k >= 0 else M(0),
                sf=lambda k: mp.gammainc(k + 1, 0, mu, regularized=True) if k >= 0 else M(1))


def geom_f(p):
    p = M(p)
    return dict(pmf=lambda k: mp.exp((k - 1) * mp.log1p(-p)) * p if k >= 1 else M(0),
                cdf=lambda k: -mp.expm1(k * mp.log1p(-p)) if k >= 1 else M(0),
                sf=lambda k: mp.exp(k * mp.log1p(-p)) if k >= 1 else M(1))


def nbinom_f(n, p):
    n, p = M(n), M(p)
    with mp.workdps(100):
        q = 1 - p
    return dict(pmf=lambda k: mp.exp(mp.loggamma(k + n) - mp.loggamma(n) - mp.loggamma(k + 1) + n * mp.log(p) + k * mp.log(q)) if k >= 0 else M(0),
                cdf=lambda k: mp.betainc(n, k + 1, 0, p, regularized=True) if k >= 0 else M(0),
                sf=lambda k: mp.betainc(k + 1, n, 0, q, regularized=True) if k >= 0 else M(1))


def hyper_f(good, bad, draws):
    total = mp.binomial(good + bad, draws)
    pmf = lambda k: mp.binomial(good, k) * mp.binomial(bad, draws - k) / total if max(0, draws - bad) <= k <= min(draws, good) else M(0)
    lo, hi = max(0, draws - bad), min(draws, good)
    return dict(pmf=pmf, cdf=lambda k: mp.fsum(pmf(j) for j in range(lo, min(k, hi) + 1)),
                sf=lambda k: mp.fsum(pmf(j) for j in range(max(k + 1, lo), hi + 1)))


def duniform_f(lo, hi):
    n = M(hi - lo + 1)
    return dict(pmf=lambda k: 1 / n if lo <= k <= hi else M(0),
                cdf=lambda k: M(0) if k < lo else (M(1) if k >= hi else (k - lo + 1) / n),
                sf=lambda k: M(1) if k < lo else (M(0) if k >= hi else (hi - k) / n))


DISCRETE = [
    ("bernoulli", [0.3], stats.bernoulli(0.3), binom_f(1, 0.3)),
    ("binomial", [10, 0.3], stats.binom(10, 0.3), binom_f(10, 0.3)),
    ("binomial", [1000, 0.02], stats.binom(1000, 0.02), binom_f(1000, 0.02)),
    ("binomial", [100000, 0.6], stats.binom(100000, 0.6), binom_f(100000, 0.6)),
    ("poisson", [3.0], stats.poisson(3), poisson_f(3)),
    ("poisson", [0.01], stats.poisson(0.01), poisson_f(0.01)),
    ("poisson", [2000.0], stats.poisson(2000), poisson_f(2000)),
    ("geometric", [0.3], stats.geom(0.3), geom_f(0.3)),
    ("geometric", [0.001], stats.geom(0.001), geom_f(0.001)),
    ("negative_binomial", [5.0, 0.4], stats.nbinom(5, 0.4), nbinom_f(5, 0.4)),
    ("negative_binomial", [0.7, 0.05], stats.nbinom(0.7, 0.05), nbinom_f(0.7, 0.05)),
    ("hypergeometric", [20, 30, 12], stats.hypergeom(50, 20, 12), hyper_f(20, 30, 12)),
    ("hypergeometric", [300, 700, 400], stats.hypergeom(1000, 300, 400), hyper_f(300, 700, 400)),
    ("discrete_uniform", [-3, 7], stats.randint(-3, 8), duniform_f(-3, 7)),
]

DPROBS = [1e-12, 1e-4, 0.01, 0.1, 0.3, 0.5, 0.77, 0.95, 0.999]


def discrete_quantile(f, p, start, upper):
    """The smallest k with cdf(k) ≥ p (upper: sf(k) ≤ p), near `start`."""
    done = (lambda k: f["sf"](k) <= p) if upper else (lambda k: f["cdf"](k) >= p)
    k = int(start)
    while not done(k):
        k += 1
    while done(k - 1):
        k -= 1
    return k


def discrete_case(name, params, frozen, f):
    print(name, params, flush=True)
    lo, hi = frozen.support()
    ks = set()
    for p in DPROBS + [1 - 1e-12]:
        for v in (frozen.ppf(p), frozen.isf(p)):
            if math.isfinite(v):
                ks.update(int(v) + d for d in (-1, 0, 1))
    ks.update([int(lo) - 1, int(lo)])
    if math.isfinite(hi):
        ks.update([int(hi), int(hi) + 1])
    ks = sorted(ks)
    row = {"name": name, "params": params, "k": ks}
    row["pmf"] = encl(f["pmf"](k) for k in ks)
    row["logpmf"] = encl(mp.log(f["pmf"](k)) if f["pmf"](k) > 0 else -math.inf for k in ks)
    row["cdf"] = encl(f["cdf"](k) for k in ks)
    row["sf"] = encl(f["sf"](k) for k in ks)
    row["p"] = DPROBS
    row["ppf"] = [discrete_quantile(f, M(p), frozen.ppf(p), False) for p in DPROBS]
    row["isf"] = [discrete_quantile(f, M(p), frozen.isf(p), True) for p in DPROBS]
    # Where the tail one step down equals p to 1e-14, the answer turns on
    # digits a double cannot hold (geometric(0.001): sf(1) = 1 − 0.001
    # against p = 0.999), so k − 1 is accepted too.
    tie = lambda v, p: abs(v - p) <= M(1e-14) * p
    row["ppf_tie"] = [tie(f["cdf"](k - 1), M(p)) for k, p in zip(row["ppf"], DPROBS)]
    row["isf_tie"] = [tie(f["sf"](k - 1), M(p)) for k, p in zip(row["isf"], DPROBS)]
    m, v = frozen.stats("mv")
    row["mean"] = enc(m)
    row["var"] = enc(v)
    row["support"] = [int(lo), int(hi) if math.isfinite(hi) else None]
    return row


# ---- descriptive statistics ----

samples = {
    "normal50": rng.normal(3.0, 2.0, 50),
    "skewed200": rng.gamma(0.7, 3.0, 200),
    "big1000": rng.normal(-1e3, 1e-2, 1000),
    "ties": np.array([3.0, 1.0, 2.0, 3.0, 3.0, 5.0, 1.0, 4.0, 4.0, 2.0, 3.0]),
    "one": np.array([7.5]),
    "two": np.array([2.0, -1.0]),
    "positive": rng.uniform(0.5, 9.0, 37),
}
METHODS = ["inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf",
           "hazen", "weibull", "linear", "median_unbiased", "normal_unbiased"]
QS = [0.0, 0.01, 0.1, 0.25, 0.3, 0.5, 0.7, 0.75, 0.9, 0.99, 1.0]
RANKS = ["average", "min", "max", "dense", "ordinal"]


def describe_case(name, x):
    n = len(x)
    row = {"name": name, "x": encl(x), "sum": enc(np.sum(x)), "mean": enc(np.mean(x)),
           "var0": enc(np.var(x)), "var1": enc(np.var(x, ddof=1)) if n > 1 else "nan",
           "std0": enc(np.std(x)), "median": enc(np.median(x))}
    row["quantiles"] = {m: encl(np.quantile(x, QS, method=m)) for m in METHODS}
    row["ranks"] = {m: encl(stats.rankdata(x, method=m)) for m in RANKS}
    mode = stats.mode(x)
    row["mode"] = [enc(mode.mode), int(mode.count)]
    if n >= 3:
        row["sem"] = enc(stats.sem(x))
        row["skew"] = enc(stats.skew(x))
        row["skew_unbiased"] = enc(stats.skew(x, bias=False))
        row["kurtosis"] = enc(stats.kurtosis(x))
        row["kurtosis_pearson"] = enc(stats.kurtosis(x, fisher=False))
        row["kurtosis_unbiased"] = enc(stats.kurtosis(x, bias=False))
        row["moments"] = encl(stats.moment(x, order=k) for k in (2, 3, 4, 5, 7))
        row["zscore"] = encl(stats.zscore(x))
        row["trim_mean"] = enc(stats.trim_mean(x, 0.1))
        row["iqr"] = enc(stats.iqr(x))
        row["variation"] = enc(stats.variation(x))
        d = stats.describe(x)
        row["describe"] = [d.nobs, enc(d.minmax[0]), enc(d.minmax[1]), enc(d.mean), enc(d.variance), enc(d.skewness), enc(d.kurtosis)]
    if np.all(x > 0):
        row["gmean"] = enc(stats.gmean(x))
        row["hmean"] = enc(stats.hmean(x))
    return row


# ---- tests ----

a = rng.normal(0.3, 1.0, 25)
b = rng.normal(0.0, 2.0, 31)
c = rng.normal(0.1, 1.5, 18)
paired = a + rng.normal(0.2, 0.5, 25)
tied_x = np.round(rng.normal(0, 2, 40))
tied_y = np.round(tied_x * 0.5 + rng.normal(0, 2, 40))
small_x = np.array([1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30])
small_y = np.array([0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29])
ALTS = ["two-sided", "less", "greater"]


def res(r):
    return [enc(r.statistic), enc(r.pvalue)]


tests = {}
tests["ttest_1samp"] = [[alt, *res(r), enc(r.df), *encl(r.confidence_interval(0.9))] for alt in ALTS for r in [stats.ttest_1samp(a, 0.1, alternative=alt)]]
tests["ttest_ind"] = [[alt, ev, *res(r), enc(r.df), *encl(r.confidence_interval(0.95))] for alt in ALTS for ev in (True, False) for r in [stats.ttest_ind(a, b, equal_var=ev, alternative=alt)]]
tests["ttest_rel"] = [[alt, *res(r), enc(r.df)] for alt in ALTS for r in [stats.ttest_rel(paired, a, alternative=alt)]]
tests["pearsonr"] = [[alt, *res(stats.pearsonr(tied_x, tied_y, alternative=alt))] for alt in ALTS] + [["two-sided", *res(stats.pearsonr(a, paired))]]
tests["spearmanr"] = [[alt, *res(stats.spearmanr(tied_x, tied_y, alternative=alt))] for alt in ALTS] + [["two-sided", *res(stats.spearmanr(small_x, small_y))]]
kt = []
for alt in ALTS:
    kt.append(["ties", alt, "auto", *res(stats.kendalltau(tied_x, tied_y, alternative=alt))])
    kt.append(["small", alt, "auto", *res(stats.kendalltau(small_x, small_y, alternative=alt))])
    kt.append(["small", alt, "asymptotic", *res(stats.kendalltau(small_x, small_y, alternative=alt, method="asymptotic"))])
    kt.append(["a", alt, "auto", *res(stats.kendalltau(a, paired, alternative=alt))])
tests["kendalltau"] = kt
lr = stats.linregress(a, paired)
tests["linregress"] = encl([lr.slope, lr.intercept, lr.rvalue, lr.pvalue, lr.stderr, lr.intercept_stderr])
obs = np.array([16.0, 18.0, 16.0, 14.0, 12.0, 12.0])
exp_ = np.array([16.0, 16.0, 16.0, 16.0, 16.0, 8.0])
tests["chisquare"] = [res(stats.chisquare(obs)), res(stats.chisquare(obs, ddof=1)), res(stats.chisquare(obs, exp_))]
tables = [[[12.0, 5.0], [7.0, 9.0]], [[3.0, 9.0, 4.0], [11.0, 2.0, 7.0]], [[30.0, 0.4], [0.2, 50.0]]]
tests["chi2_contingency"] = [[t, corr, *res(r), r.dof, [encl(e) for e in r.expected_freq]] for t in tables for corr in (True, False) for r in [stats.chi2_contingency(t, correction=corr)]]
ftables = [[8, 2, 1, 5], [3, 1, 1, 3], [10, 0, 0, 10], [1, 9, 11, 3], [0, 5, 0, 7], [20, 15, 30, 70], [100, 95, 110, 90]]
tests["fisher_exact"] = [[t, alt, *res(stats.fisher_exact([[t[0], t[1]], [t[2], t[3]]], alternative=alt))] for t in ftables for alt in ALTS]
bcases = [(7, 20, 0.5), (3, 15, 0.1), (682, 925, 0.75), (0, 10, 0.3), (10, 10, 0.3), (51, 235, 1 / 6), (5, 9, 0.5)]
# At p = 1/2 the mirrored outcome ties k exactly, and rounding may split
# the tie by an ulp: what binomtest's 1 + 1e-7 tolerance is for.
bcases += [(k, n, 0.5) for (k, n) in ((40, 100), (45, 100), (230, 501), (461, 1000), (4990, 10000), (13, 50))]
# Exact ties at p ≠ 1/2, where pmf(k + 1)/pmf(k) = (n − k)p/((k + 1)q) = 1:
# 1/3 and its rounding make the computed pmfs differ in the last bits.
bcases += [(1, 5, 1 / 3), (2, 5, 1 / 3), (2, 8, 1 / 3), (3, 8, 1 / 3), (1, 7, 0.25), (2, 7, 0.25), (5, 23, 0.25), (6, 23, 0.25)]
tests["binomtest"] = [[k, n, p, alt, *res(stats.binomtest(k, n, p, alternative=alt))] for (k, n, p) in bcases for alt in ALTS]
mw = []
for alt in ALTS:
    mw.append(["small", alt, "auto", True, *res(stats.mannwhitneyu(small_x, small_y[:7], alternative=alt))])
    mw.append(["ab", alt, "auto", True, *res(stats.mannwhitneyu(a, b, alternative=alt))])
    mw.append(["ab", alt, "auto", False, *res(stats.mannwhitneyu(a, b, alternative=alt, use_continuity=False))])
    mw.append(["ab", alt, "exact", True, *res(stats.mannwhitneyu(a, b, alternative=alt, method="exact"))])
    mw.append(["ties", alt, "auto", True, *res(stats.mannwhitneyu(tied_x[:20], tied_y[:25], alternative=alt))])
tests["mannwhitneyu"] = mw
d_small = small_x - small_y
d_ties = np.array([1.5, -0.5, 2.0, 1.5, 0.0, 3.0, -1.0, 1.5, 2.5, -2.0, 0.5])
d_big = rng.normal(0.2, 1.0, 60)
d_mid = rng.normal(0.4, 1.0, 30)
wx = []
for alt in ALTS:
    wx.append(["small", "wilcox", False, alt, "auto", *res(stats.wilcoxon(d_small, alternative=alt))])
    wx.append(["mid", "wilcox", False, alt, "auto", *res(stats.wilcoxon(d_mid, alternative=alt))])
    wx.append(["mid", "wilcox", True, alt, "asymptotic", *res(stats.wilcoxon(d_mid, alternative=alt, method="asymptotic", correction=True))])
    wx.append(["big", "wilcox", False, alt, "auto", *res(stats.wilcoxon(d_big, alternative=alt))])
    wx.append(["ties", "wilcox", False, alt, "auto", *res(stats.wilcoxon(d_ties, alternative=alt))])
    wx.append(["ties", "pratt", False, alt, "asymptotic", *res(stats.wilcoxon(d_ties, zero_method="pratt", alternative=alt, method="asymptotic"))])
    wx.append(["ties", "zsplit", False, alt, "asymptotic", *res(stats.wilcoxon(d_ties, zero_method="zsplit", alternative=alt, method="asymptotic"))])
    wx.append(["ties", "wilcox", False, alt, "exact", *res(stats.wilcoxon(d_ties, alternative=alt, method="exact"))])
tests["wilcoxon"] = wx
tests["wilcoxon_data"] = {"small": encl(d_small), "mid": encl(d_mid), "big": encl(d_big), "ties": encl(d_ties)}
groups = [a, b, c]
tied_groups = [tied_x[:12], tied_x[12:30], tied_y[:15]]
tests["kruskal"] = [res(stats.kruskal(*groups)), res(stats.kruskal(*tied_groups))]
tests["f_oneway"] = [res(stats.f_oneway(*groups)), res(stats.f_oneway(*tied_groups))]
tests["levene"] = [[center, *res(stats.levene(*groups, center=center))] for center in ("median", "mean", "trimmed")]
tests["bartlett"] = res(stats.bartlett(*groups))
tests["skewtest"] = [[alt, *res(stats.skewtest(samples["skewed200"], alternative=alt))] for alt in ALTS]
tests["kurtosistest"] = [[alt, *res(stats.kurtosistest(samples["skewed200"], alternative=alt))] for alt in ALTS]
tests["normaltest"] = [res(stats.normaltest(samples["skewed200"])), res(stats.normaltest(samples["normal50"]))]

# NumPy's reductions along an axis, on 2-D and 3-D arrays whose lanes are
# long enough (9 to 17) for NumPy's order of addition to matter: pairwise
# along the last axis, whole rows in order along the others. Each array
# also appears transposed. Own generator, so the cases above don't move.
axis_rng = np.random.default_rng(20261213)


def axes_case(shape, transposed):
    base = axis_rng.normal(3.0, 10.0, size=shape)
    x = base.T if transposed else base
    rows = []
    for axis in range(x.ndim):
        rows.append({
            "axis": axis,
            "mean": encl(np.mean(x, axis=axis).ravel()),
            "var0": encl(np.var(x, axis=axis).ravel()),
            "var1": encl(np.var(x, axis=axis, ddof=1).ravel()),
            "std0": encl(np.std(x, axis=axis).ravel()),
        })
    return {"shape": list(shape), "data": encl(base.ravel()), "transposed": transposed, "axes": rows}


axes = [axes_case(s, t) for s in [(13, 4), (4, 13), (3, 11, 9), (2, 3, 17)] for t in (False, True)]

data = {
    "scipy": scipy.__version__,
    "numpy": np.__version__,
    "continuous": [continuous_case(*c) for c in CONTINUOUS],
    "discrete": [discrete_case(*c) for c in DISCRETE],
    "describe": [describe_case(k, v) for k, v in samples.items()],
    "quantile_qs": QS,
    "samples": {"a": encl(a), "b": encl(b), "c": encl(c), "paired": encl(paired), "tied_x": encl(tied_x),
                "tied_y": encl(tied_y), "small_x": encl(small_x), "small_y": encl(small_y)},
    "tests": tests,
    "axes": axes,
}
out = pathlib.Path(__file__).resolve().parent.parent / "stats" / "tests" / "data" / "scipy.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, allow_nan=False, default=lambda o: enc(o) if isinstance(o, np.floating) else o.item()) + "\n")
print(f"wrote {out} ({out.stat().st_size // 1024} KiB)")
