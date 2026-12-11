"""Write reference values for the frame package's tests.

Run from the repository root:

    uv run --no-project --with polars==2.2.0 --with numpy python reference/frame_fixtures.py

It writes frame/tests/data/polars.json, which frame/tests/polars.hd reads.
`hd test` never runs this script; the JSON is committed.

Every expected value is what Polars computes. Group-bys use
`maintain_order=True`, sorts `maintain_order=True`, and inner, left and
full joins `maintain_order="left_right"`: the orders frame promises.

A frame is written as a list of columns, each {"name", "dtype", "values"};
a missing value is null, and floats are strings (repr, so "nan", "inf",
"-0.0" survive JSON).
"""

import io
import json
import math
import pathlib

import numpy as np
import polars as pl

rng = np.random.default_rng(20261210)

DTYPES = {pl.Int64: "i64", pl.Float64: "f64", pl.String: "str", pl.Boolean: "bool"}


def enc_value(v, dtype):
    if v is None:
        return None
    if dtype == "f64":
        return repr(float(v))
    return v


def enc(df):
    out = []
    for s in df.iter_columns():
        dtype = DTYPES[s.dtype]
        out.append({"name": s.name, "dtype": dtype, "values": [enc_value(v, dtype) for v in s.to_list()]})
    return out


def pick(values, n, null_rate):
    out = []
    for _ in range(n):
        if rng.random() < null_rate:
            out.append(None)
        else:
            out.append(values[rng.integers(len(values))])
    return out


def floats(n, null_rate, specials=True):
    pool = [float(x) for x in np.round(rng.normal(0, 10, 12), 3)] + [0.0, -0.0, 1.5, 1.5, -2.25]
    if specials:
        pool += [math.nan, math.inf, -math.inf]
    return pick(pool, n, null_rate)


N = 60
base = pl.DataFrame(
    {
        "k1": pick(["a", "b", "c", "d"], N, 0.1),
        "k2": pick([1, 2, 3], N, 0.1),
        "i": pick(list(range(-20, 21)), N, 0.15),
        "f": floats(N, 0.15),
        "g": floats(N, 0.15, specials=False),
        "s": pick(["x", "y", "zz", "", "Ä", "a,b", 'q"t', "line\nbreak"], N, 0.15),
        "b": pick([True, False], N, 0.15),
    },
    schema={"k1": pl.String, "k2": pl.Int64, "i": pl.Int64, "f": pl.Float64, "g": pl.Float64, "s": pl.String, "b": pl.Boolean},
)

fixtures = {"base": enc(base)}


def scalar(v, dtype):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, int) and dtype != "f64":
        return v
    if isinstance(v, (int, float)):
        return repr(float(v))
    return v


# ---- whole-column reductions ----
reductions = []
for name in ["i", "f", "g"]:
    s = base[name]
    for op, v, dt in [
        ("sum", s.sum(), DTYPES[s.dtype]),
        ("mean", s.mean(), "f64"),
        ("median", s.median(), "f64"),
        ("min", s.min(), DTYPES[s.dtype]),
        ("max", s.max(), DTYPES[s.dtype]),
        ("std", s.std(), "f64"),
        ("var", s.var(), "f64"),
        ("quantile25", s.quantile(0.25, interpolation="linear"), "f64"),
        ("count", s.count(), "i64"),
        ("null_count", s.null_count(), "i64"),
        ("n_unique", s.n_unique(), "i64"),
        ("first", s[0], DTYPES[s.dtype]),
        ("last", s[-1], DTYPES[s.dtype]),
    ]:
        reductions.append({"column": name, "op": op, "dtype": dt, "value": scalar(v, dt)})
for name in ["k1", "s", "b"]:
    s = base[name]
    for op, v, dt in [
        ("min", s.min(), DTYPES[s.dtype]),
        ("max", s.max(), DTYPES[s.dtype]),
        ("count", s.count(), "i64"),
        ("n_unique", s.n_unique(), "i64"),
    ]:
        reductions.append({"column": name, "op": op, "dtype": dt, "value": scalar(v, dt)})
# NaN handling in reductions.
for vals in [[2.0, math.nan, -1.0], [math.nan, math.nan], [math.nan, None], [None, None], []]:
    s = pl.Series("x", vals, dtype=pl.Float64)
    for op, v in [("sum", s.sum()), ("mean", s.mean()), ("median", s.median()), ("min", s.min()), ("max", s.max()), ("var", s.var())]:
        reductions.append({"values": [enc_value(x, "f64") for x in vals], "op": op, "dtype": "f64", "value": scalar(v, "f64")})
fixtures["reductions"] = reductions

# ---- sorting ----
sorts = []
for by, desc, nulls_last in [
    (["i"], [False], False),
    (["i"], [True], False),
    (["f"], [False], False),
    (["f"], [True], True),
    (["s"], [False], True),
    (["b"], [True], False),
    (["k1", "f"], [False, True], False),
    (["k2", "k1", "i"], [True, False, True], True),
]:
    out = base.sort(by, descending=desc, nulls_last=nulls_last, maintain_order=True)
    sorts.append({"by": by, "descending": desc, "nulls_last": nulls_last, "frame": enc(out)})
fixtures["sorts"] = sorts

# ---- group-by ----
AGGS = [
    ("i", "sum"), ("i", "mean"), ("i", "median"), ("i", "min"), ("i", "max"), ("i", "std"), ("i", "var"),
    ("i", "count"), ("i", "first"), ("i", "last"), ("i", "n_unique"), ("i", "null_count"),
    ("f", "sum"), ("f", "mean"), ("f", "min"), ("f", "max"), ("f", "median"),
    ("g", "sum"), ("g", "mean"), ("g", "std"),
    ("s", "min"), ("s", "max"), ("s", "first"), ("b", "max"), ("b", "n_unique"),
]


def agg_expr(column, op):
    c = pl.col(column)
    e = getattr(c, op)()
    if op in ("count", "n_unique", "null_count"):
        e = e.cast(pl.Int64)
    return e.alias(f"{column}_{op}")


groupbys = []
for keys in [["k1"], ["k2"], ["k1", "k2"], ["b"], ["f"], ["s", "b"]]:
    out = base.group_by(keys, maintain_order=True).agg(
        [agg_expr(c, op) for c, op in AGGS] + [pl.len().cast(pl.Int64).alias("len")]
    )
    groupbys.append({"keys": keys, "aggs": [[c, op] for c, op in AGGS], "frame": enc(out)})
fixtures["group_by"] = groupbys

# ---- joins ----
L = pl.DataFrame(
    {
        "id": pick([1, 2, 3, 4, 5], 25, 0.15),
        "k": pick(["p", "q"], 25, 0.1),
        "a": [float(x) for x in np.round(rng.normal(0, 1, 25), 4)],
        "v": list(range(25)),
    },
    schema={"id": pl.Int64, "k": pl.String, "a": pl.Float64, "v": pl.Int64},
)
R = pl.DataFrame(
    {
        "id": pick([2, 3, 4, 6, 7], 20, 0.15),
        "k": pick(["p", "q"], 20, 0.1),
        "v": list(range(100, 120)),
        "w": pick(["r", "s", "t"], 20, 0.2),
    },
    schema={"id": pl.Int64, "k": pl.String, "v": pl.Int64, "w": pl.String},
)
joins = []
for on in [["id"], ["id", "k"]]:
    for how in ["inner", "left", "full", "semi", "anti"]:
        for nulls_equal in [False, True]:
            for coalesce in ([False, True] if how == "full" else [False]):
                kw = {"maintain_order": "left_right"} if how in ("inner", "left", "full") else {}
                if how == "full":
                    kw["coalesce"] = coalesce
                out = L.join(R, on=on, how=how, nulls_equal=nulls_equal, **kw)
                joins.append({"on": on, "how": how, "nulls_equal": nulls_equal, "coalesce": coalesce, "frame": enc(out)})
fixtures["join_left"] = enc(L)
fixtures["join_right"] = enc(R)
fixtures["joins"] = joins

# ---- pivot and unpivot ----
P = base.select("k1", "k2", "b", "i", "g").rename({"b": "flag"})
pivots = []
for on, index in [("k2", ["k1"]), ("k1", ["k2", "flag"]), ("flag", ["k1"])]:
    for values, fn in [("i", "first"), ("i", "sum"), ("g", "mean"), ("i", "len"), ("g", "max"), ("i", "last"), ("g", "median")]:
        out = P.pivot(on=on, index=index, values=values, aggregate_function=fn)
        if fn == "len":
            out = out.with_columns(pl.exclude(index).cast(pl.Int64))
        pivots.append({"on": on, "index": index, "values": values, "op": fn, "frame": enc(out)})
fixtures["pivots"] = pivots
unpivots = []
for index, on in [(["k1"], ["i", "g"]), (["k1", "k2"], ["s"]), ([], ["f", "g"])]:
    out = base.unpivot(index=index, on=on)
    unpivots.append({"index": index, "on": on, "frame": enc(out)})
fixtures["unpivots"] = unpivots

# ---- windows ----
windows = []
for name in ["i", "g"]:
    s = base[name]
    for w, ms in [(1, None), (3, None), (3, 1), (5, 2)]:
        kw = {} if ms is None else {"min_samples": ms}
        for op in ["sum", "mean", "min", "max", "std", "var"]:
            out = getattr(s, f"rolling_{op}")(w, **kw)
            windows.append({"column": name, "op": f"rolling_{op}", "window": w, "min_samples": ms or 0, "values": enc(out.to_frame())[0]})
    for op in ["cum_sum", "cum_min", "cum_max"]:
        windows.append({"column": name, "op": op, "window": 0, "min_samples": 0, "values": enc(getattr(s, op)().to_frame())[0]})
    for n in [1, 2]:
        windows.append({"column": name, "op": "diff", "window": n, "min_samples": 0, "values": enc(s.diff(n).to_frame())[0]})
for name in ["f"]:
    s = base[name]
    for op in ["cum_min", "cum_max"]:
        windows.append({"column": name, "op": op, "window": 0, "min_samples": 0, "values": enc(getattr(s, op)().to_frame())[0]})
# A leading NaN stays until the first number, then NaN is passed over.
lead = pl.Series("lead", [math.nan, 1.0, math.nan, 0.5, None, 2.0, math.nan])
for op in ["cum_min", "cum_max"]:
    windows.append({"column": "lead", "input": enc(lead.to_frame())[0], "op": op, "window": 0, "min_samples": 0, "values": enc(getattr(lead, op)().to_frame())[0]})
for name in ["i", "s"]:
    s = base[name]
    for n in [1, -2, 0]:
        windows.append({"column": name, "op": "shift", "window": n, "min_samples": 0, "values": enc(s.shift(n).to_frame())[0]})
    windows.append({"column": name, "op": "fill_forward", "window": 0, "min_samples": 0, "values": enc(s.fill_null(strategy="forward").to_frame())[0]})
    windows.append({"column": name, "op": "fill_backward", "window": 0, "min_samples": 0, "values": enc(s.fill_null(strategy="backward").to_frame())[0]})
fixtures["windows"] = windows

# ---- unique ----
uniques = []
for subset in [None, ["k1"], ["k1", "k2"], ["f"], ["b", "k2"]]:
    out = base.unique(subset=subset, keep="first", maintain_order=True)
    uniques.append({"subset": subset or [], "frame": enc(out)})
fixtures["uniques"] = uniques

# ---- CSV ----
csv_reads = []
for text in [
    'a,b,c,d,e\n1,2.5,true,"x, y",\n2,,false,"he said ""hi""",7\n,3,,plain,8\n',
    "x,y,z\r\n-0,+3.5,TRUE\r\n007,.5,False\r\n12,5.,true",
    "n,f,s\n1,1e5,inf\n2,-NaN,nan\n3,+inf,Infinity\n",
    'p,q\n"3",""\n4,a\n',
    "a,b\n,\n,\n",
    "h1,h2\n1,\"multi\nline\"\n2,x\n",
    "big,neg\n99999999999999999999,-5\n1,-6\n",
    "x\n+3\n2.5\n",
    "x\n-3\n+4\n",
]:
    df = pl.read_csv(io.StringIO(text))
    df = df.with_columns([pl.col(c).cast(pl.Float64) for c, t in df.schema.items() if t == pl.Int128])
    csv_reads.append({"text": text, "frame": enc(df)})
fixtures["csv_reads"] = csv_reads
fixtures["csv_write"] = base.write_csv()
FLOATS = [
    0.1, 1e-300, 1e20, 3.0, 1e16, 1e15, 123456789.0, 1e-5, 1e-4, -0.0, 2.5e-7, 1e21, 5e-324,
    1.5e16, 1e17, 123456789012345680.0, 0.001, 1e-6, 1e-7, 12345.678, 9999999999999998.0,
    0.000015, 0.0000099, -1.2345e-5, 1.7976931348623157e308, 2.2250738585072014e-308,
    0.30000000000000004, -7.0, 100.0, 4.35, 1e100, 6.02214076e23,
]
fixtures["float_texts"] = {"values": [repr(x) for x in FLOATS], "csv": pl.DataFrame({"x": FLOATS}).write_csv()}

# ---- JSON ----
fixtures["json_write"] = base.write_json()
json_reads = []
for text in [
    '[{"a":1,"b":"x"},{"a":null,"b":"y","c":2.5}]',
    '[{"a":1},{"a":2.0}]',
    '[{"t":true,"s":"é\\n"},{"t":false},{"s":null}]',
]:
    df = pl.read_json(io.StringIO(text))
    json_reads.append({"text": text, "frame": enc(df)})
fixtures["json_reads"] = json_reads

out = pathlib.Path("frame/tests/data/polars.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(fixtures, indent=None, separators=(",", ":"), ensure_ascii=False) + "\n")
print(f"wrote {out} ({out.stat().st_size // 1024} KiB), polars {pl.__version__}")
