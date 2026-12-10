"""Write NumPy reference outputs for the ndarray package's tests.

Run from the repository root:

    uv run --no-project --with numpy python reference/ndarray_fixtures.py

It writes ndarray/tests/data/numpy.json, which ndarray/tests/numpy.hd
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
