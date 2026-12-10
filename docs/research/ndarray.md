# n-dimensional arrays: how NumPy, Rust's ndarray and Julia do them

Notes behind the `ndarray` package. The question: what an array type in hd
should be, given that hd values copy on write and the numeric kernels in
this workspace take plain lists.

## The shared core: a buffer, a shape, strides and an offset

All three describe an array the same way:

- a flat buffer of elements;
- a **shape**, the length of each axis;
- **strides**, how far to move in the buffer for a step along each axis;
- an **offset** of the first element.

Element `(i0, i1, …)` lives at `offset + Σ ik·stride[k]`. Everything that
looks like a reshaping without arithmetic is a change to these numbers,
with no copy:

| Operation | What changes |
|---|---|
| transpose, permute axes | strides and shape reordered |
| slice `a[2:8:3]` | offset moves to element 2, stride times 3, length 2 |
| reverse `a[::-1]` | offset moves to the last element, stride negated |
| pick one index `a[:, 4]` | offset moves, that axis is dropped |
| broadcast a length-1 axis | stride 0 |
| insert an axis | a length-1 axis with any stride |

NumPy counts strides in bytes, because one buffer may be viewed as another
dtype. Rust's ndarray and Julia count elements. A typed `List[T]` has no
reason to count bytes.

A **standard layout** (C order, row-major: the last axis varies fastest,
strides `[…, n2·n3, n3, 1]`) lets element-wise work run over the buffer
as one flat loop. NumPy and Rust's ndarray both check for it and take that
path. Julia is column-major (first axis fastest), as Fortran and BLAS are.
NumPy and Rust default to row-major and allow both.

## Broadcasting

NumPy's rule, which Rust's ndarray and Julia's dot syntax (`a .+ b`)
follow too: align the shapes from the right. Two lengths are compatible
when they are equal or one of them is 1. A missing axis counts as 1. The
result takes the larger length on each axis. A length-1 axis stretched
this way gets stride 0, so nothing is copied.

Shape `(3, 1)` plus shape `(4,)` gives shape `(3, 4)`.

## Views, copies, and who may write

This is where the three differ most, and where NumPy has regrets.

- **NumPy**: a basic slice is a view, and writing to it writes the parent.
  Fancy indexing (an index array or a mask) gives a copy. So the same
  bracket syntax sometimes aliases and sometimes doesn't. pandas inherited
  this as `SettingWithCopyWarning`, and pandas 3.0 made copy-on-write the
  default to end it.
- **Rust's ndarray**: the type says it. `Array` owns, `ArrayView` borrows
  for reading, `ArrayViewMut` borrows for writing, and `ArcArray` shares
  with copy-on-write. Five storage kinds behind one generic `ArrayBase`.
  The borrow checker keeps writes through a view sound. The cost is an API
  where most functions are generic over the storage kind.
- **Julia**: `a[2:5]` copies. `@view a[2:5]` gives a `SubArray`, which
  writes through to the parent.

hd lists already copy on write. An array value that shares its parent's
buffer is free to make, and writing to it copies the buffer first. So in
hd every slice is cheap to take, and none writes back. That is what
pandas 3.0 moved to, and it needs no view types.

The cost: writing a region of a large array means writing through the
parent, with an `assign`-style method, not through a slice of it.

## Rank in the type, or not

- NumPy: rank is a runtime value. A wrong rank is a runtime error.
- Rust's ndarray: the dimension is a type parameter, `Ix1` … `Ix6`, or
  `IxDyn` for a runtime rank. Indexing a 2-d array with three indices
  doesn't compile. Every function is generic over the dimension type,
  which is much of why the crate's signatures are hard to read.
- Julia: rank is a type parameter, `Array{T, N}`, inferred and specialised
  by the compiler.

hd has no const generics, so a rank in the type would mean one type per
rank. A runtime rank, as NumPy and `IxDyn` have, with a wrong rank as a
precondition failure, matches the rest of this workspace (`require`, not
`Result`).

## Applying a 1-d kernel along an axis

NumPy's `apply_along_axis` calls a Python function per lane, and is slow
for that reason. Its ufuncs and `np.fft.fft(a, axis=k)` instead loop over
lanes in C. Rust's ndarray has `lanes(axis)` and `map_axis(axis, f)`, which
hand each lane to `f` as a 1-d view with a stride.

A kernel in this workspace takes a `List[T]`, and an hd list can't be a
strided window on another list. So applying `fft` along axis 0 of a
row-major array has to gather each lane into a buffer, run the kernel, and
scatter the result back. One reusable buffer per call keeps that to one
copy per element and no allocation per lane. NumPy's pocketfft does the
same: it copies each lane into a contiguous buffer before transforming it,
for speed.

## What NumPy users trip on, and what to leave out

- **The `matrix` class**: `*` meant matrix product, and it is now
  deprecated. Element-wise `*` only. Matrix products belong in `linalg`.
- **Implicit type promotion**: `int8 + int64` gives `int64`, and before
  NumPy 2's NEP 50 a Python scalar could change the result type by its
  value. An `Array[T]` has one element type. Converting is an explicit
  `map`.
- **0-d arrays vs scalars**: NumPy has both and they behave differently. A
  full reduction here returns a plain `T`. An axis reduction returns an
  array with one axis fewer.
- **Fancy and boolean indexing**: useful but large. Left out of the first
  version. `select` by index list and `filter` by mask come later, as
  copies, when a user needs them.
- **Silent `nan` propagation in `min`/`max`**: NumPy's `min` returns `nan`
  when any element is `nan`. `nanmin` skips them. With `PartialOrd`, a
  comparison with `nan` is false. The first version should say which it
  does, and test it.

## Sources

- NumPy: "The N-dimensional array (ndarray)", "Broadcasting" and "Copies
  and views" in the NumPy user guide and reference (numpy.org/doc).
- NEP 50, "Promotion rules for Python scalars" (numpy.org/neps).
- pandas 3.0 release notes and the "Copy-on-Write" user guide page
  (pandas.pydata.org).
- Rust `ndarray` crate documentation: `ArrayBase`, "Array views",
  `Dimension`, `lanes`, `map_axis` (docs.rs/ndarray).
- Julia manual: "Multi-dimensional Arrays", "Views (SubArrays)", "Dot
  syntax for vectorizing functions" (docs.julialang.org).
- pocketfft C++ source, as vendored by NumPy and SciPy: its multi-axis
  driver copies each lane into a contiguous buffer.
