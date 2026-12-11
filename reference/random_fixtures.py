"""Write NumPy reference streams for the random package's tests.

Run from the repository root:

    uv run --no-project --with numpy python reference/random_fixtures.py

It writes random/tests/data/numpy.json, which random/tests/numpy.hd
reads. Every case starts a fresh `default_rng(seed)` (PCG64) and draws
`size` values, so hd must reproduce NumPy's stream exactly: integers
compare equal, floats to a few ulps (the libm functions may differ).
"""

import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "random" / "tests" / "data" / "numpy.json"
SEED = 20261210


def ints(a):
    return [int(x) for x in np.asarray(a).ravel()]


def floats(a):
    return [float(x) for x in np.asarray(a, dtype=np.float64).ravel()]


def state(bg):
    s = bg.state
    st, inc = s["state"]["state"], s["state"]["inc"]
    return {"state": [st >> 64, st & (2**64 - 1)], "inc": [inc >> 64, inc & (2**64 - 1)],
            "has_uint32": int(s["has_uint32"]), "uinteger": int(s["uinteger"])}


def binomial_ieee(rng, n, p):
    """NumPy's random_binomial, operation by operation, on rng's uniforms."""
    if n == 0 or p == 0.0:
        return 0
    if p <= 0.5:
        return inversion(rng, n, p) if p * n <= 30.0 else btpe(rng, n, p)
    q = 1.0 - p
    return n - (inversion(rng, n, q) if q * n <= 30.0 else btpe(rng, n, q))


def inversion(rng, n, p):
    q = 1.0 - p
    qn = math.exp(n * math.log1p(-p))
    np_ = n * p
    bound = int(min(n, np_ + 10.0 * math.sqrt(np_ * q + 1)))
    x, px, u = 0, qn, rng.random()
    while u > px:
        x += 1
        if x > bound:
            x, px, u = 0, qn, rng.random()
        else:
            u -= px
            px = ((n - x + 1) * p * px) / (x * q)
    return x


def stirling_tail(x):
    x2 = x * x
    return (13860. - (462. - (132. - (99. - 140. / x2) / x2) / x2) / x2) / x / 166320.


def btpe(rng, n, p):
    r = min(p, 1.0 - p); q = 1.0 - r; fm = n * r + r; m = math.floor(fm)
    p1 = math.floor(2.195 * math.sqrt(n * r * q) - 4.6 * q) + 0.5
    xm = m + 0.5; xl = xm - p1; xr = xm + p1; c = 0.134 + 20.5 / (15.3 + m)
    a = (fm - xl) / (fm - xl * r); laml = a * (1.0 + a / 2.0)
    a = (xr - fm) / (xr * q); lamr = a * (1.0 + a / 2.0)
    p2 = p1 * (1.0 + 2.0 * c); p3 = p2 + c / laml; p4 = p3 + c / lamr
    nrq = n * r * q
    while True:
        u = rng.random() * p4
        v = rng.random()
        if u <= p1:
            return math.floor(xm - p1 * v + u)
        if u <= p2:
            x = xl + (u - p1) / c
            v = v * c + 1.0 - abs(m - x + 0.5) / p1
            if v > 1.0:
                continue
            y = math.floor(x)
        elif u <= p3:
            if v == 0.0:
                continue
            y = math.floor(xl + math.log(v) / laml)
            if y < 0:
                continue
            v = v * (u - p2) * laml
        else:
            if v == 0.0:
                continue
            y = math.floor(xr - math.log(v) / lamr)
            if y > n:
                continue
            v = v * (u - p3) * lamr
        k = abs(y - m)
        if not (k > 20 and k < nrq / 2.0 - 1):
            s = r / q; aa = s * (n + 1); f = 1.0
            for i in range(m + 1, y + 1):
                f *= aa / i - s
            for i in range(y + 1, m + 1):
                f /= aa / i - s
            if v > f:
                continue
            return y
        rho = (k / nrq) * ((k * (k / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5)
        t = -k * k / (2 * nrq)
        big_a = math.log(v)
        if big_a < t - rho:
            return y
        if big_a > t + rho:
            continue
        x1 = y + 1.0; f1 = m + 1.0; z = n + 1.0 - m; w = n - y + 1.0
        if big_a > (xm * math.log(f1 / x1) + (n - m + 0.5) * math.log(z / w) + (y - m) * math.log(w * r / (x1 * q))
                    + stirling_tail(f1) + stirling_tail(z) - stirling_tail(x1) - stirling_tail(w)):
            continue
        return y


def multinomial_ieee(rng, n, pvals):
    out = [0] * len(pvals)
    remaining, dn = 1.0, n
    for j in range(len(pvals) - 1):
        out[j] = binomial_ieee(rng, dn, pvals[j] / remaining)
        dn -= out[j]
        if dn <= 0:
            break
        remaining -= pvals[j]
    if dn > 0:
        out[-1] = dn
    return out


data = {"seed": SEED, "numpy": np.__version__}

# SeedSequence: pools from integer seeds, word lists and spawn keys.
seqs = []
for entropy in (0, 1, 12345, 2**32, 2**64 - 1):
    seqs.append({"kind": "int", "entropy": [entropy], "state": ints(np.random.SeedSequence(entropy).generate_state(8))})
for entropy in ([1, 2, 3], [2**40, 7]):
    seqs.append({"kind": "seeds", "entropy": entropy, "state": ints(np.random.SeedSequence(entropy).generate_state(8))})
words = [3, 1, 4, 1, 5, 9, 2, 6]
seqs.append({"kind": "words", "entropy": words,
             "state": ints(np.random.SeedSequence(np.array(words, dtype=np.uint32)).generate_state(8))})
parent = np.random.SeedSequence(SEED)
kids = parent.spawn(3)
grand = kids[1].spawn(2)
data["spawned"] = [{"key": list(s.spawn_key), "state": ints(s.generate_state(4))} for s in kids + grand]
data["seq64"] = ints(np.random.SeedSequence(SEED).generate_state(4, np.uint64))
data["seqs"] = seqs

# Bit generators: seeded state, raw draws, 32-bit halves, advance, jumped.
bits = []
for name, cls in (("pcg64", np.random.PCG64), ("dxsm", np.random.PCG64DXSM)):
    for seed in (0, SEED):
        bg = cls(seed)
        entry = {"name": name, "seed": seed, "start": state(bg), "raw": ints(bg.random_raw(6))}
        g = np.random.Generator(cls(seed))
        entry["u32"] = ints(g.integers(0, 2**32, size=7, dtype=np.uint64))
        entry["after_u32"] = state(g.bit_generator)
        adv = cls(seed)
        adv.advance(2**70 + 12345)
        entry["advanced"] = state(adv)
        entry["jumped"] = state(cls(seed).jumped(3))
        bits.append(entry)
data["bits"] = bits

# Distributions: (name, args, size). Each runs on a fresh generator.
CASES = [
    ("random", [], 200), ("uniform", [-2.0, 5.0], 50),
    ("integers", [0, 10, False], 200), ("integers", [-5, 5, True], 200), ("integers", [0, 2**32, False], 50),
    ("integers", [0, 2**33, False], 50), ("integers", [-2**63, 2**63 - 1, True], 50), ("integers", [5, 6, False], 10),
    ("integers", [-7, 3**30, False], 50),
    ("standard_normal", [], 6000), ("normal", [1.5, 2.0], 50),
    ("standard_exponential", [], 6000), ("exponential", [3.0], 50),
    ("standard_gamma", [0.3], 500), ("standard_gamma", [1.0], 50), ("standard_gamma", [2.5], 500),
    ("standard_gamma", [0.0], 5), ("gamma", [2.0, 3.0], 50),
    ("beta", [0.5, 0.7], 300), ("beta", [2.0, 3.0], 100), ("beta", [1e-200, 1e-200], 20), ("beta", [0.01, 0.02], 200),
    ("chisquare", [3.0], 50), ("noncentral_chisquare", [3.0, 2.0], 100), ("noncentral_chisquare", [0.5, 2.0], 100),
    ("f", [5.0, 7.0], 50), ("noncentral_f", [5.0, 7.0, 2.0], 50), ("standard_t", [4.0], 50),
    ("standard_cauchy", [], 50), ("lognormal", [0.5, 0.8], 50), ("laplace", [1.0, 2.0], 100),
    ("logistic", [1.0, 2.0], 50), ("gumbel", [1.0, 2.0], 50), ("weibull", [1.5], 50), ("weibull", [0.0], 5),
    ("pareto", [3.0], 50), ("power", [2.0], 50), ("rayleigh", [2.0], 50), ("wald", [1.0, 3.0], 100),
    ("vonmises", [0.5, 4.0], 200), ("vonmises", [0.0, 1e-9], 20), ("vonmises", [1.0, 1e-6], 50),
    ("vonmises", [1.0, 1e7], 50), ("triangular", [-1.0, 0.5, 2.0], 100),
    ("poisson", [0.5], 200), ("poisson", [5.0], 200), ("poisson", [30.0], 300), ("poisson", [1e6], 200),
    ("binomial", [10, 0.3], 200), ("binomial", [100, 0.2], 200), ("binomial", [1000, 0.4], 500),
    ("binomial", [1000, 0.7], 300), ("binomial", [10**6, 0.5], 300), ("binomial", [40, 0.9], 100),
    ("negative_binomial", [5.0, 0.4], 200), ("negative_binomial", [0.7, 0.2], 200),
    ("geometric", [0.5], 100), ("geometric", [0.05], 100),
    ("hypergeometric", [10, 15, 5], 100), ("hypergeometric", [100, 200, 50], 300),
    ("hypergeometric", [1000, 500, 900], 300), ("hypergeometric", [20, 30, 45], 100),
    # Many HRUA draws, so a small change to the hat's width shows up.
    ("hypergeometric", [5000, 3000, 2000], 20000),
    ("zipf", [1.5], 200), ("zipf", [3.0], 200), ("logseries", [0.3], 100), ("logseries", [0.9], 200),
]
dists = []
for name, args, size in CASES:
    rng = np.random.default_rng(SEED)
    if name == "integers":
        vals = rng.integers(args[0], args[1], size=size, endpoint=args[2], dtype=np.int64)
    else:
        vals = getattr(rng, name)(*args, size=size)
    integral = np.issubdtype(np.asarray(vals).dtype, np.integer)
    dists.append({"name": name, "args": [float(a) if isinstance(a, float) else int(a) for a in args],
                  "integral": bool(integral), "values": ints(vals) if integral else floats(vals)})
rng = np.random.default_rng(SEED)
dists.append({"name": "random_f32", "args": [], "integral": False,
              "values": floats(rng.random(100, dtype=np.float32))})
data["dists"] = dists

rng = np.random.default_rng(SEED)
data["bytes"] = list(rng.bytes(13))

multi = {}
rng = np.random.default_rng(SEED)
multi["multinomial_small"] = [ints(rng.multinomial(20, [0.2, 0.3, 0.5])) for _ in range(50)]
# NumPy's arm64 macOS wheels let clang fuse a*b + c into one FMA, which
# rounds differently: BTPE's `n*r + r` for n = 692, r = 1/7 is 99.0 fused
# and 98.99999999999999 unfused, so the mode, and the draw, change. hd
# rounds every operation, as NumPy's C source reads. So the rows come from
# `multinomial_ieee`, a port of that source, run on a generator of NumPy's
# with the same seed; rows where NumPy's own build disagrees are recorded.
rng = np.random.default_rng(SEED)
ieee_rng = np.random.default_rng(SEED)
big, fused = [], []
for i in range(20):
    row = ints(rng.multinomial(1000, [0.1] * 10))
    ieee = multinomial_ieee(ieee_rng, 1000, [0.1] * 10)
    if ieee != row:
        fused.append({"row": i, "numpy": row, "ieee": ieee})
    big.append(ieee)
multi["multinomial_big"] = big
multi["multinomial_fused"] = fused
rng = np.random.default_rng(SEED)
multi["dirichlet"] = [floats(rng.dirichlet([0.5, 1.0, 2.0])) for _ in range(50)]
rng = np.random.default_rng(SEED)
multi["dirichlet_small"] = [floats(rng.dirichlet([0.05, 0.02, 0.08])) for _ in range(50)]
cov = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, -0.4], [0.5, -0.4, 2.0]])
rng = np.random.default_rng(SEED)
multi["mvn_cov"] = floats(cov)
multi["mvn"] = [floats(rng.multivariate_normal([1.0, 2.0, 3.0], cov, method="cholesky")) for _ in range(30)]
data["multi"] = multi

perm = {}
rng = np.random.default_rng(SEED)
x = np.arange(20)
rng.shuffle(x)
perm["shuffle20"] = ints(x)
rng = np.random.default_rng(SEED)
perm["permutation30"] = ints(rng.permutation(30))
for key, kwargs in (("choice_replace", dict(a=100, size=10)),
                    ("choice_noreplace", dict(a=100, size=10, replace=False)),
                    ("choice_noshuffle", dict(a=100, size=10, replace=False, shuffle=False)),
                    ("choice_big", dict(a=20000, size=1000, replace=False)),
                    ("choice_all", dict(a=50, size=50, replace=False))):
    rng = np.random.default_rng(SEED)
    perm[key] = ints(rng.choice(**kwargs))
p = np.array([0.1, 0.0, 0.25, 0.05, 0.3, 0.2, 0.1])
perm["weights"] = floats(p)
rng = np.random.default_rng(SEED)
perm["weighted_replace"] = ints(rng.choice(7, size=40, p=p))
rng = np.random.default_rng(SEED)
perm["weighted_noreplace"] = ints(rng.choice(7, size=5, p=p, replace=False))
data["perm"] = perm

rng = np.random.default_rng(SEED)
children = rng.spawn(2)
more = rng.spawn(1)
data["gen_spawn"] = [floats(c.random(5)) for c in children + more]
data["gen_dxsm"] = floats(np.random.Generator(np.random.PCG64DXSM(SEED)).standard_normal(20))

# Shaped draws: NumPy's `size=` with array parameters that broadcast to
# it. Each case has its own seed; values are in C order, and `after` and
# `next` record where the stream is left.
def param(x):
    a = np.asarray(x, dtype=np.float64)
    return {"shape": list(a.shape), "data": floats(a)}


row3 = [0.0, 10.0, -5.0]
mat23 = [[1.0, 2.0, 0.5], [3.0, 0.25, 4.0]]
col3 = [[1.0], [2.0], [3.0]]
SHAPED = [
    ("random", [], [], {}),
    ("standard_normal", [7], [], {}),
    ("standard_exponential", [3, 4], [], {}),
    ("random", [2, 3, 4], [], {}),
    ("normal", [], [1.5, 2.0], {}),
    # A row of means over a 2 × 3 matrix of scales.
    ("normal", [2, 3], [row3, mat23], {}),
    # Rows against a column, in three axes.
    ("normal", [4, 3, 3], [row3, col3], {}),
    ("uniform", [2, 3], [row3, [[20.0, 30.0, 40.0], [11.0, 12.0, 13.0]]], {}),
    ("uniform", [5, 3], [-1.0, [1.0, 2.0, 3.0]], {}),
    ("exponential", [3, 2, 5], [[[0.5], [4.0]]], {}),
    ("normal", [0, 3], [row3, 1.0], {}),
    ("standard_normal", [4, 0, 2], [], {}),
    ("integers", [2, 3, 4], [-7, 3**30], {"endpoint": False}),
    ("integers", [5, 2], [0, 10], {"endpoint": True}),
    ("integers", [3], [0, 2**32], {"endpoint": False}),
    ("integers", [], [-5, 5], {"endpoint": False}),
    ("integers", [2, 0], [0, 10], {"endpoint": False}),
]
shaped = []
for i, (name, size, args, kw) in enumerate(SHAPED):
    seed = SEED + 1000 + i
    rng = np.random.default_rng(seed)
    if name == "integers":
        vals = rng.integers(args[0], args[1], size=tuple(size), dtype=np.int64, **kw)
        entry_args = [int(a) for a in args] + [int(kw["endpoint"])]
    else:
        vals = getattr(rng, name)(*args, size=tuple(size))
        entry_args = [param(a) for a in args]
    assert list(np.shape(vals)) == size
    # The same stream as scalar draws in C order with each element's
    # parameters.
    check = np.random.default_rng(seed)
    count = int(np.prod(size))
    if name == "integers":
        want = [check.integers(args[0], args[1], dtype=np.int64, **kw) for _ in range(count)]
    else:
        spread = [np.broadcast_to(np.asarray(a, dtype=np.float64), size).ravel() for a in args]
        want = [getattr(check, name)(*[p[k] for p in spread]) for k in range(count)]
    assert np.array_equal(np.ravel(vals), want), (name, size)
    assert check.bit_generator.state == rng.bit_generator.state, (name, size)
    integral = name == "integers"
    shaped.append({"name": name, "seed": seed, "size": size, "args": entry_args,
                   "values": ints(vals) if integral else floats(vals),
                   "after": state(rng.bit_generator), "next": int(rng.bit_generator.random_raw())})
data["shaped"] = shaped

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data) + "\n")
print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KiB)")
