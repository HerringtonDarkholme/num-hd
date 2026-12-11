# Research: `frame`

`frame` is pandas' role (named, typed columns and the operations on
them) built on Polars' design. These notes record what Polars does, as
measured with Polars 2.2.0, and what `frame` does instead where it
differs.

## The data model

- **Columns, not rows.** Polars and Apache Arrow store a column as a
  values buffer plus a validity bitmap. A missing value is a cleared
  validity bit, not a sentinel, so an integer column with a gap stays
  integer. pandas' old model (NaN for missing, which turns integers into
  floats; `object` columns) is what pandas itself has been moving away
  from, with nullable extension types, Arrow-backed strings and
  copy-on-write in 3.0.
- **Null and NaN are different.** In Polars, NaN is a float value: it
  sorts above every other value, `n_unique` counts it, and `max` skips
  it (`max([2, NaN, −1]) = 2`). Null is the absence of a value.
- **No row index.** Polars has none; rows are positions. Alignment and
  joins are explicit.
- **Dtypes.** Polars has many; the core four cover most tables:
  Int64, Float64, String, Boolean. Dates and times are i64 with a unit
  in Polars and Arrow; `frame` leaves them for later.

## Null semantics (Polars 2.2.0)

| operation | result |
|---|---|
| `sum` | skips nulls; all-null or empty is 0 (an integer column's sum stays integer) |
| `mean`, `median`, `min`, `max` | skip nulls; all-null is null |
| `std`, `var` | ddof = 1, skip nulls; fewer than two values is null |
| `count` | non-null values; `len` counts rows |
| `n_unique` | null counts as a value; −0.0 and 0.0 are one value; NaN is one value |
| `first`, `last` | the first or last row, null or not |
| `cum_sum` | null stays null; the running sum continues past it |
| `shift(1)` | null shifted in |
| `diff` | null where either side is null |
| `fill_null(strategy="forward")` | the last non-null value |
| `rolling_mean(w)` | null unless `min_samples` (default w) non-null values are in the window; the mean of the non-null ones otherwise |

## Sorting

- Default: ascending, **nulls first** (`nulls_last=False`), NaN above
  every number.
- Descending reverses values, but nulls stay first unless `nulls_last`.
- Ties keep their input order, −0.0 and 0.0 tie. Polars' `sort` is
  documented as not guaranteeing stability without `maintain_order`,
  but in practice it was stable on every input tried; `frame` makes
  stability a promise.
- Multi-column sorts compare column by column, each with its own
  direction.

## Group-by

- `group_by(keys, maintain_order=True)` orders groups by first
  appearance; without it the order is unspecified. `frame` always uses
  first appearance.
- Null keys form a group of their own.
- Aggregation dtypes: `sum` keeps an integer column integer; `mean`,
  `median`, `std`, `var` are Float64; `min`, `max`, `first`, `last` keep
  the column's dtype; `count`, `len`, `n_unique` are counts (Polars
  uses u32; `frame` uses i64, its only integer type).

## Joins

- `how`: inner, left, full, semi, anti (and cross, not needed).
- Null keys never match unless `nulls_equal=True`.
- Row order: Polars defaults to `maintain_order="none"`. With
  `"left_right"`, rows follow the left table, and a left row's matches
  follow the right table's order. A full join then appends the
  unmatched right rows in right order. `frame` always produces that
  order.
- Columns: inner and left joins keep the left key columns only; a full
  join keeps both (`id`, `id_right`) unless `coalesce=True`. Other name
  clashes take the suffix `_right`. Semi and anti return left columns
  only.

## Reshaping

- `pivot(on, index, values, aggregate_function)`: one row per index
  value, one column per `on` value, both in first-appearance order,
  column names the values as text. Missing cells are null for `first`,
  `mean`, `min`, `max`; **0 for `sum`**; 0 for `len` and `count`.
- `unpivot(index, on)` (pandas' `melt`): columns `index…, variable,
  value`, every row of the first `on` column, then every row of the
  next.

## CSV (RFC 4180 and Polars' reader and writer)

- Fields separated by commas, records by `\n` or `\r\n`; a field in
  double quotes may hold commas, quotes (doubled) and newlines.
- An empty unquoted field is null; `""` is the empty string.
- Type inference: every non-null field matching `-?[0-9]+` → Int64;
  else every one parsing as a float (including `NaN`, `inf`) → Float64;
  else every one `true`/`false` in any case → Boolean; else String.
  `+3` is a string. Polars infers from the first 100 rows by default
  and errors later if a value doesn't fit; `frame` infers from all rows.
- Writing: nulls are empty; strings are quoted when they contain the
  separator, a quote or a line break, or are empty; booleans are
  `true`/`false`; floats are the shortest round-trip digits, written
  plainly for 1e-5 ≤ |x| < 1e16 (`3.0`, `0.00001`) and in exponent form
  outside (`1e+20`, `1e-6`), with `NaN`, `inf` and `-inf`.

## JSON

- `write_json` writes rows: an array of objects, keys in column order;
  NaN and ±∞ become null.
- `read_json` of such an array: columns are the union of keys in first
  appearance, absent keys are null, integers and floats mixed in one
  column make Float64.

## Decisions

1. `Column[T]` holds a `List[T]` and a validity `List[bool]` (empty when
   every value is present). Typed: a `Column[i64]` is never a float.
2. A frame column is a `Series`: a name and one of four typed columns
   (`Data`: Int, Float, Str, Bool), an enum, not `*dyn`, so dispatch is
   a `match`. `frame.column::[f64]("x")` gives the typed column back,
   checked.
3. Polars' null semantics, sort order and join order as measured above,
   with first-appearance group order and stable sorts promised.
4. Group keys, join keys, `unique` and `pivot` all go through one
   factorizer: each key column to dense codes (−0.0 = 0.0, one NaN,
   null its own code), combined across columns pairwise.
5. Operations are eager functions and methods on values, not a lazy
   expression engine. A lazy plan is Polars' answer to query
   optimization; it is out of scope until measurements ask for it.
6. CSV and JSON parse from and write to strings. The library has no
   effects: the caller reads and writes files.
7. Rolling windows are computed window by window (O(n·w)), exact per
   window, rather than with running sums that drift.

## Not built

Dates and times, categoricals, nested types (lists, structs), lazy
queries and expression optimization, cross and as-of joins, window
functions over groups (`over`), string operations beyond what `map`
gives, Parquet and Arrow IPC, `@derive` row mapping.

## Sources

1. Polars user guide, "Data types and structures", "Missing data",
   "Joins", "Pivots", "Unpivots": https://docs.pola.rs/user-guide/
2. Polars Python API reference: `DataFrame.sort`, `group_by`, `join`,
   `pivot`, `unpivot`, `Series.rolling_mean`, `read_csv`, `write_csv`,
   `write_json`: https://docs.pola.rs/api/python/stable/reference/
3. Apache Arrow columnar format, validity bitmaps:
   https://arrow.apache.org/docs/format/Columnar.html
4. RFC 4180, Common Format and MIME Type for CSV Files.
5. pandas: "Copy-on-Write" (pandas 3.0), nullable integer data types,
   PDEP-10 (PyArrow as a required dependency):
   https://pandas.pydata.org/docs/
6. Ritchie Vink, "I wrote one of the fastest DataFrame libraries"
   (Polars' design rationale), 2021.
7. Hadley Wickham, "Tidy Data", Journal of Statistical Software 59(10),
   2014 (the melt/pivot vocabulary).
