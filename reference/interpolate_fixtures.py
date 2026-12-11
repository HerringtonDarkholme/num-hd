"""Write NumPy reference outputs for the interpolate package's tests.

Run from the repository root:

    uv run --no-project --with numpy==2.5.5 python reference/interpolate_fixtures.py

It writes interpolate/tests/data/numpy.json, which interpolate/tests/numpy.hd
reads. `hd test` never runs this script; the JSON is committed.

Every float is the decimal string of its IEEE bits, so the test can demand
numpy.interp's exact bits, −0 and ±inf included. `left`, `right` and
`period` are null when not given.
"""

import json
import math
import pathlib

import numpy as np

rng = np.random.default_rng(20261211)
inf = math.inf
nan = math.nan


def bits(v):
    return str(int(np.float64(v).view(np.uint64)))


def bit_list(vs):
    return [bits(v) for v in np.asarray(vs, dtype=np.float64).ravel()]


cases = []


def case(name, x, xp, fp, left=None, right=None, period=None):
    x = np.asarray(x, dtype=np.float64)
    xp = np.asarray(xp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    with np.errstate(all="ignore"):
        out = np.interp(x, xp, fp, left=left, right=right, period=period)
    cases.append({
        "name": name,
        "x": bit_list(x),
        "xp": bit_list(xp),
        "fp": bit_list(fp),
        "left": None if left is None else bits(left),
        "right": None if right is None else bits(right),
        "period": None if period is None else bits(period),
        "out": bit_list(out),
    })


def queries(xp, n):
    """Points inside and outside [xp[0], xp[-1]], on every xp, and NaN/±inf."""
    lo, hi = float(np.min(xp)), float(np.max(xp))
    span = max(hi - lo, 1.0)
    inside = rng.uniform(lo, hi, n)
    outside = rng.uniform(lo - span, hi + span, n // 2)
    return np.concatenate([inside, outside, np.asarray(xp, dtype=np.float64), [nan, inf, -inf, lo, hi]])


# Increasing xp of every length the search treats differently (1, the
# linear search up to 4, then bisection with a guess), with fewer and more
# query points than xp (NumPy precomputes slopes only when len(xp) <= len(x)).
for n in [1, 2, 3, 4, 5, 9, 17, 100]:
    xp = np.sort(rng.uniform(-5, 5, n))
    fp = rng.normal(0, 10, n)
    for m in [3, 40, 400]:
        x = queries(xp, m)
        case(f"{n} points, {len(x)} queries", x, xp, fp)
    case(f"{n} points, left and right", queries(xp, 30), xp, fp, left=-99.5, right=1e300)
    case(f"{n} points, NaN left and right", queries(xp, 30), xp, fp, left=nan, right=-0.0)

# Queries in a random order: the guess carried from the last query is
# wrong more often.
xp = np.sort(rng.uniform(0, 100, 50))
x = rng.permutation(queries(xp, 300))
case("50 points, unsorted queries", x, xp, rng.normal(0, 1, 50))
case("50 points, descending queries", np.sort(queries(xp, 300))[::-1], xp, rng.normal(0, 1, 50))

# Repeated xp: the last of equal xp wins at the point, and the slope across a
# zero-width step is ±inf or NaN.
rep_xp = [0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0]
rep_fp = [0.0, 1.0, 7.0, -2.0, 4.0, 9.0, 3.0, 3.0, 8.0, -1.0, 6.0]
case("repeated xp", queries(rep_xp, 80), rep_xp, rep_fp)
case("repeated xp, few queries", [1.0, 2.0, 1.5, 5.0, 4.999, 3.0], rep_xp, rep_fp)
case("all xp equal", [-1.0, 0.0, 0.5, 1.0, 2.0, nan], [1.0, 1.0, 1.0], [5.0, 6.0, 7.0])
case("two equal xp", [0.5, 1.0, 1.5], [1.0, 1.0], [2.0, 3.0])

# Infinite and NaN data: the retry from the right end, then the flat case.
case("infinite fp", [0.5, 1.5, 2.5, 3.5, 1.0, 2.0], [0.0, 1.0, 2.0, 3.0, 4.0], [0.0, inf, inf, -inf, 1.0])
case("infinite xp", [-1e300, 0.0, 1.0, 1e300, -inf, inf], [-inf, 0.0, 1.0, inf], [1.0, 2.0, 3.0, 4.0])
case("NaN in fp", [0.5, 1.5, 2.5, 1.0], [0.0, 1.0, 2.0, 3.0], [0.0, nan, 2.0, 3.0])
case("signed zeros", [-0.0, 0.0, -1.0, 1.0], [-0.0, 0.0, 1.0], [-0.0, 0.0, -0.0])
case("tiny and huge steps", [1e-300, 2e-300, 1e300], [0.0, 3e-300, 1e308], [1.0, -1.0, 1e308])
case("no queries", [], [0.0, 1.0], [1.0, 2.0])

# period: angles wrapped into [0, period), xp sorted after wrapping and
# extended by one point on each side; left and right are ignored.
xp = rng.uniform(-400, 400, 12)
fp = rng.normal(0, 5, 12)
case("period 360", rng.uniform(-1000, 1000, 200), xp, fp, period=360.0)
case("period 360, left and right ignored", rng.uniform(-1000, 1000, 20), xp, fp, left=1.0, right=2.0, period=360.0)
case("period -2π", rng.uniform(-20, 20, 100), rng.uniform(0, 7, 6), rng.normal(0, 1, 6), period=-2 * math.pi)
case("period, x on multiples", [0.0, -0.0, 360.0, -360.0, 720.0, 180.0, nan, inf], [0.0, 90.0, 180.0, 270.0], [1.0, 2.0, 3.0, 4.0], period=360.0)
case("period, one point", [0.0, 50.0, 400.0], [10.0], [3.0], period=360.0)
case("period, duplicates after wrapping", [5.0, 10.0, 355.0], [10.0, 370.0, 100.0], [1.0, 2.0, 3.0], period=360.0)

out = pathlib.Path(__file__).resolve().parent.parent / "interpolate" / "tests" / "data" / "numpy.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"numpy": np.__version__, "cases": cases}) + "\n")
print(f"wrote {len(cases)} cases to {out}")
