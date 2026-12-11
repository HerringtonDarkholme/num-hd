"""Write SciPy reference outputs for the ndimage package's tests.

Run from the repository root:

    uv run --no-project --with numpy==2.5.5 --with scipy==1.18.1 python reference/ndimage_fixtures.py

It writes ndimage/tests/data/scipy.json, which ndimage/tests/scipy.hd
reads. `hd test` never runs this script; the JSON is committed.

Floats are the decimal strings of their IEEE bits. Index kinds: "all"
(SciPy's index=None), "one" (a scalar) and "many" (a list).

`minimum` and `maximum` over a list of labels pick from NumPy's argsort,
which is not stable, so when −0 and +0 tie in one region SciPy's answer
can have either sign. The measurement inputs below never put both zeros
in one region.
"""

import json
import pathlib

import numpy as np
import scipy
from scipy import ndimage

rng = np.random.default_rng(20261211)


def bits(v):
    return str(int(np.float64(v).view(np.uint64)))


def bit_list(vs):
    return [bits(v) for v in np.asarray(vs, dtype=np.float64).ravel()]


def flat_bools(a):
    return [bool(v) for v in np.asarray(a, dtype=bool).ravel()]


labels_cases = []


def label_case(name, a, structure=None):
    a = np.asarray(a, dtype=bool)
    out, n = ndimage.label(a, structure)
    assert out.dtype == np.int32
    labels_cases.append({
        "name": name,
        "shape": list(a.shape),
        "input": flat_bools(a),
        "structure": None if structure is None else flat_bools(structure),
        "labels": [int(v) for v in out.ravel()],
        "count": int(n),
    })


# Random masks of every rank from 1 to 4, at several densities, with the
# default (cross) structure and every connectivity up to full.
for trial in range(40):
    rank = 1 + trial % 4
    shape = tuple(int(v) for v in rng.integers(1, [40, 12, 7, 5][rank - 1] + 1, rank))
    a = rng.random(shape) < rng.uniform(0.15, 0.75)
    label_case(f"random rank {rank} {shape}, default", a)
    for connectivity in range(1, rank + 1):
        s = ndimage.generate_binary_structure(rank, connectivity)
        label_case(f"random rank {rank} {shape}, connectivity {connectivity}", a, s)

# Shapes that differ only by connectivity, and spirals and combs whose
# components merge late in a raster scan.
diag = np.eye(6, dtype=bool) | np.eye(6, k=3, dtype=bool)
label_case("diagonals, cross", diag)
label_case("diagonals, full", diag, np.ones((3, 3), dtype=bool))
spiral = np.array([
    [1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 1],
    [1, 0, 1, 1, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1],
])
label_case("spiral", spiral)
comb = np.zeros((6, 11), dtype=bool)
comb[:, ::2] = True
comb[5, :] = True
label_case("comb joined at the bottom", comb)
label_case("checkerboard, cross", np.indices((7, 8)).sum(axis=0) % 2 == 0)
label_case("checkerboard, full", np.indices((7, 8)).sum(axis=0) % 2 == 0, np.ones((3, 3), dtype=bool))

# Structures other than the generated ones: rows only, one diagonal, and
# one without its centre.
rows = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=bool)
anti = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
no_centre = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
blob = rng.random((9, 10)) < 0.55
label_case("rows only", blob, rows)
label_case("main diagonal only", blob, anti)
label_case("cross without its centre", blob, no_centre)
label_case("nothing connects", blob, np.zeros((3, 3), dtype=bool))
three = rng.random((4, 5, 6)) < 0.5
label_case("3-D, planes only", three, np.array([np.zeros((3, 3)), np.ones((3, 3)), np.zeros((3, 3))], dtype=bool))

# Edge shapes.
label_case("all false", np.zeros((4, 5), dtype=bool))
label_case("all true", np.ones((4, 5), dtype=bool))
label_case("empty", np.zeros((0, 3), dtype=bool))
label_case("one pixel", np.ones((1, 1), dtype=bool))
label_case("one row", rng.random((1, 30)) < 0.5)
label_case("one column", rng.random((30, 1)) < 0.5, np.ones((3, 3), dtype=bool))

# ---- find_objects ----
objects_cases = []


def objects_case(name, labels, max_label=0):
    labels = np.asarray(labels, dtype=np.int32)
    boxes = ndimage.find_objects(labels, max_label=max_label)
    objects_cases.append({
        "name": name,
        "shape": list(labels.shape),
        "labels": [int(v) for v in labels.ravel()],
        "max_label": max_label,
        "boxes": [None if b is None else [[sl.start, sl.stop] for sl in b] for b in boxes],
    })


# The labels of every tenth label case, then hand-made ones with gaps,
# negative labels, and max_label below and above the largest label.
for c in labels_cases[::10]:
    objects_case(f"boxes of {c['name']}", np.asarray(c["labels"]).reshape(c["shape"]))
gaps = [[0, 2, 2, 0], [-1, 0, 5, 5], [0, 0, 0, 2]]
objects_case("gaps and a negative label", gaps)
objects_case("max_label below the largest", gaps, 3)
objects_case("max_label above the largest", gaps, 7)
objects_case("no labels", np.zeros((2, 2)))
# A generator of their own, so the measurement fixtures below keep their
# draws.
box_rng = np.random.default_rng(20261212)
objects_case("3-D random", box_rng.integers(-1, 6, (4, 5, 6)))
objects_case("1-D random", box_rng.integers(0, 9, 40))

# ---- measurements ----
measure_cases = []


def kinds(labels):
    present = sorted({int(v) for v in np.asarray(labels).ravel()})
    many = present + [present[-1] + 1, -7, 0, present[0], 123456]
    yield "all", None
    for v in [present[0], present[-1], 0, 99]:
        yield "one", v
    yield "many", many
    yield "many", []


def measure_case(name, values, labels):
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    queries = []
    for kind, index in kinds(labels):
        idx = None if index is None else (np.asarray(index, dtype=np.int64) if kind == "many" else index)
        with np.errstate(all="ignore"):
            if kind == "many":
                count = ndimage.sum_labels(np.ones_like(values), labels, idx)
            else:
                mask = labels > 0 if kind == "all" else labels == index
                count = [mask.sum()]
            out = {
                "count": [int(v) for v in np.atleast_1d(count)],
                "sum": bit_list(np.atleast_1d(ndimage.sum_labels(values, labels, idx))),
                "mean": bit_list(np.atleast_1d(ndimage.mean(values, labels, idx))),
            }
            for f in ["minimum", "maximum"]:
                try:
                    out[f] = bit_list(np.atleast_1d(getattr(ndimage, f)(values, labels, idx)))
                except ValueError:
                    out[f] = None  # an empty region with a scalar index
        queries.append({"kind": kind, "index": index, **out})
    measure_cases.append({
        "name": name,
        "shape": list(values.shape),
        "values": bit_list(values),
        "labels": [int(v) for v in labels.ravel()],
        "queries": queries,
    })


# Labels from `label`, values with NaN, ±inf, and sums whose order matters:
# a list index sums one value at a time (bincount), a scalar index sums
# pairwise (NumPy's sum), and the two disagree on these.
img = rng.normal(0, 1, (30, 40))
mask = img > 0.2
lab, _ = ndimage.label(mask)
measure_case("labelled blobs", img, lab)
img2 = img.copy()
img2[3, 4] = np.nan
img2[lab == lab.max()] = np.inf
measure_case("NaN and inf", img2, lab)
order = np.concatenate([np.full(300, 0.1), [1e16, 1.0, -1e16], rng.normal(0, 1e8, 97)])
measure_case("order of summation", order.reshape(20, 20), np.where(np.arange(400).reshape(20, 20) % 3 == 0, 1, 2))
measure_case("negative zeros", [-0.0, -0.0, 3.0, -0.0, 5.0, 1.0], [1, 1, 2, 1, 2, 3])
measure_case("all NaN region", [np.nan, np.nan, 1.0, 2.0, np.nan, 4.0], [1, 1, 2, 2, 3, 3])
measure_case("negative and large labels", rng.normal(0, 1, 12), [-3, -3, 7, 1000, 1000, 0, 0, 5, -3, 7, 7, 1000])
measure_case("3-D", rng.normal(0, 1, (3, 4, 5)), rng.integers(0, 6, (3, 4, 5)))

out = pathlib.Path(__file__).resolve().parent.parent / "ndimage" / "tests" / "data" / "scipy.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"scipy": scipy.__version__, "numpy": np.__version__,
                           "label": labels_cases, "objects": objects_cases, "measure": measure_cases}) + "\n")
print(f"wrote {len(labels_cases)} label, {len(objects_cases)} find_objects and {len(measure_cases)} measurement cases to {out}")
