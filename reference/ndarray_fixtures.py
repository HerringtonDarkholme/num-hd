"""Write NumPy reference outputs for the ndarray package's tests.

Run from the repository root:

    uv run --no-project --with numpy==2.5.5 --with mpmath python reference/ndarray_fixtures.py

It writes ndarray/tests/data/numpy.json, which ndarray/tests/numpy.hd
reads, and ndarray/tests/data/ufunc.json, which ndarray/tests/ufunc.hd
reads. `hd test` never runs this script; the JSON is committed.

Each case starts from `np.arange(prod(shape)).reshape(shape)` (or from
`values` when given), applies `ops` in order, and records the result's
shape and its elements in row-major order.
"""

import json
import pathlib

import numpy as np

rng = np.random.default_rng(20261210)
cases = []


def record(name, arr, ops, values=None):
    arr = np.asarray(arr)
    cases.append({
        "name": name,
        "ops": ops,
        "values": values,
        "shape": list(arr.shape),
        "out": [float(v) for v in arr.ravel()],
    })


def start(shape, values=None):
    if values is not None:
        return np.array(values, dtype=float).reshape(shape)
    return np.arange(int(np.prod(shape)), dtype=float).reshape(shape)


# ops: [kind, args...]. kind is one of
#   slice axis from to step | flip axis | index axis i | transpose
#   sum_axis axis | min_axis axis | max_axis axis | mean_axis axis
#   add_shape shape (adds arange(prod(shape)).reshape(shape) * 100)
def apply(a, ops):
    for op in ops:
        kind = op[0]
        if kind == "slice":
            _, axis, lo, hi, step = op
            idx = [slice(None)] * a.ndim
            idx[axis] = slice(lo, hi, step)
            a = a[tuple(idx)]
        elif kind == "flip":
            a = np.flip(a, op[1])
        elif kind == "index":
            a = np.take(a, op[2], axis=op[1])
        elif kind == "transpose":
            a = a.T
        elif kind == "sum_axis":
            a = a.sum(axis=op[1])
        elif kind == "min_axis":
            a = a.min(axis=op[1])
        elif kind == "max_axis":
            a = a.max(axis=op[1])
        elif kind == "mean_axis":
            a = a.mean(axis=op[1])
        elif kind == "add_shape":
            a = a + np.arange(int(np.prod(op[1])), dtype=float).reshape(op[1]) * 100
        else:
            raise ValueError(kind)
    return a


def case(name, shape, ops, values=None):
    record(name, apply(start(shape, values), ops), [list(map(lambda x: x, o)) for o in ops], values)
    cases[-1]["start"] = list(shape)


case("negative step slice", [10], [["flip", 0], ["slice", 0, 1, 9, 3]])
case("a[::-1, 1::2] on 4x5", [4, 5], [["flip", 0], ["slice", 1, 1, 5, 2]])
case("index then transpose", [2, 3, 4], [["index", 1, 2], ["transpose"]])
case("broadcast (3,1) + (4,)", [3, 1], [["add_shape", [4]]])
case("broadcast (2,1,3) + (4,1)", [2, 1, 3], [["add_shape", [4, 1]]])
case("broadcast () + (2,3)", [], [["add_shape", [2, 3]]])
case("sum along each axis of 2x3x4", [2, 3, 4], [["sum_axis", 1]])
case("sum along a flipped axis", [3, 4], [["flip", 1], ["sum_axis", 0]])
case("mean along axis 1", [3, 5], [["mean_axis", 1]])
case("max along axis 0 of a transpose", [3, 4], [["transpose"], ["max_axis", 0]])

# Rounding: NumPy sums contiguous float data pairwise. 1000 values whose
# naive left-to-right sum rounds differently.
vals = [float(v) for v in rng.uniform(-1, 1, 1000) * 1e3]
case("pairwise sum of 1000 values", [1000], [["sum_axis", 0]], vals)
case("pairwise sum of 1000 values, rows", [10, 100], [["sum_axis", 1]], vals)

# NumPy sums a C-contiguous array along a leading axis row by row.
vals2 = [float(v) for v in rng.uniform(-1, 1, 10000) * 1e3]
case("row-wise sum along axis 0 of 200x50", [200, 50], [["sum_axis", 0]], vals2)
case("row-wise sum along axis 1 of 20x25x20", [20, 25, 20], [["sum_axis", 1]], vals2)

nan = float("nan")
with np.errstate(invalid="ignore"):
    case("min with a NaN", [4], [["min_axis", 0]], [1.0, nan, -2.0, 3.0])
    case("max along axis with a NaN", [2, 3], [["max_axis", 1]], [1.0, 2.0, nan, 4.0, 5.0, 6.0])

record("argmax with a NaN", np.argmax(np.array([1.0, 3.0, nan, 3.0, nan])), [["argmax"]], [1.0, 3.0, nan, 3.0, nan])
cases[-1]["start"] = [5]
record("argmin first of ties", np.argmin(np.array([2.0, -1.0, 5.0, -1.0])), [["argmin"]], [2.0, -1.0, 5.0, -1.0])
cases[-1]["start"] = [4]
for n in [1, 2, 7, 50]:
    record(f"linspace(-1.5, 2.25, {n})", np.linspace(-1.5, 2.25, n), [["linspace", -1.5, 2.25, n]])
    cases[-1]["start"] = []

def encode(v):
    # JSON has no NaN; write it as a string the test maps back.
    return "nan" if isinstance(v, float) and v != v else v

for c in cases:
    c["out"] = [encode(v) for v in c["out"]]
    if c["values"] is not None:
        c["values"] = [encode(v) for v in c["values"]]

out = pathlib.Path(__file__).resolve().parent.parent / "ndarray" / "tests" / "data" / "numpy.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"numpy": np.__version__, "cases": cases}, allow_nan=False) + "\n")
print(f"wrote {len(cases)} cases to {out}")


# ---- element-wise functions and running sums: ufunc.json ----
#
# Every float is written as the decimal string of its IEEE bits, so −0,
# ±inf, NaN and every last ulp survive JSON. sin, cos, exp, log and tanh
# also get the correctly rounded value (mpmath at 2000 bits): NumPy calls
# the platform's libm for these, whose last bit differs between macOS,
# glibc and SVML, so the test holds hd to 1 ulp of the exact value and
# 2 ulp of NumPy, and to NumPy's bits wherever the result is not a
# finite nonzero number.
import math

import mpmath as mp


def bits(v):
    return str(int(np.float64(v).view(np.uint64)))


def bit_list(vs):
    return [bits(v) for v in np.asarray(vs, dtype=np.float64).ravel()]


inputs = [
    0.0, -0.0, math.inf, -math.inf, math.nan, 5e-324, -5e-324, 2.2250738585072014e-308,
    1.7976931348623157e308, -1.7976931348623157e308, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -2.5,
    math.pi, -math.pi, math.pi / 2, 2 * math.pi, 1e22, 1e300, -1e300, 709.782712893384, 709.79,
    -745.1332191019411, -745.14, -708.4, 1e-300, 0.49999999999999994, 4503599627370495.5,
    4503599627370497.0, 19.0, 20.0, -20.0, 1e-8, 3.0e-9, 0.45, 1.005, 2.675, -0.04, 1234.5678,
    -15.0, 25.0, -0.4, 0.05, 0.15, 0.25, 0.35,
]
inputs += [float(v) for v in rng.uniform(-10, 10, 300)]
inputs += [float(v) for v in (10 ** rng.uniform(-20, 20, 100)) * rng.choice([-1, 1], 100)]
inputs += [float(v) for v in rng.uniform(-750, 750, 100)]
inputs += [float(k) * 0.5 for k in range(-12, 13)]
x = np.array(inputs, dtype=np.float64)

exact_fns = {"sin": mp.sin, "cos": mp.cos, "exp": mp.exp, "log": mp.log, "tanh": mp.tanh}
np_fns = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log, "tanh": np.tanh}
transcendental = {}
with np.errstate(all="ignore"):
    for name, f in np_fns.items():
        got = f(x)
        exact = []
        for v, g in zip(inputs, got):
            if not math.isfinite(v) or not math.isfinite(g) or g == 0.0 or (name == "log" and v <= 0):
                exact.append(bits(g))
                continue
            with mp.workprec(2000):
                exact.append(bits(float(exact_fns[name](mp.mpf(v)))))
        transcendental[name] = {"numpy": bit_list(got), "exact": exact}

    exact_ops = {"abs": bit_list(np.abs(x)), "sign": bit_list(np.sign(x))}
    rounds = [{"decimals": d, "out": bit_list(np.round(x, d))} for d in [0, 1, 2, 3, 5, 10, -1, -2, -5]]
    clips = []
    for lo, hi in [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (math.nan, 1.0), (1.0, math.nan), (3.0, -3.0),
                   (-math.inf, math.inf), (-1.5, 2.0), (-100.0, 1e-8)]:
        clips.append({"lo": bits(lo), "hi": bits(hi), "out": bit_list(np.clip(x, lo, hi))})

running = []
grid = rng.uniform(-3, 3, 24)
grid[5] = math.nan
grid[17] = math.inf
grid[18] = -math.inf
positive = rng.uniform(0.5, 1.5, 60)
with np.errstate(all="ignore"):
    for label, values, shape in [("mixed", grid, [2, 3, 4]), ("positive", positive, [3, 4, 5])]:
        a = np.asarray(values, dtype=np.float64).reshape(shape)
        for transpose in [False, True]:
            b = a.T if transpose else a
            for axis in [None] + list(range(b.ndim)):
                for op in ["cumsum", "cumprod"]:
                    out = getattr(np, op)(b, axis=axis)
                    running.append({"name": f"{op} {label}{' transposed' if transpose else ''} axis={axis}",
                                    "values": bit_list(a), "shape": shape, "transpose": transpose,
                                    "axis": -1 if axis is None else axis, "op": op,
                                    "out_shape": list(out.shape), "out": bit_list(out)})
ints = np.arange(-6, 6, dtype=np.int64).reshape(3, 4) * 3
int_running = [{"axis": ax, "op": op, "out": [int(v) for v in getattr(np, op)(ints, axis=None if ax < 0 else ax).ravel()]}
               for ax in [-1, 0, 1] for op in ["cumsum", "cumprod"]]

ufunc = {"numpy": np.__version__, "inputs": bit_list(x), "transcendental": transcendental, "exact": exact_ops,
         "round": rounds, "clip": clips, "running": running,
         "int_values": [int(v) for v in ints.ravel()], "int_shape": [3, 4], "int_running": int_running}
out = pathlib.Path(__file__).resolve().parent.parent / "ndarray" / "tests" / "data" / "ufunc.json"
out.write_text(json.dumps(ufunc) + "\n")
print(f"wrote {len(inputs)} inputs, {len(running)} running cases to {out}")
