# num-hd design

Numeric and data libraries for hd: the jobs NumPy, SciPy and pandas do in
Python, as one workspace of small packages that each stand alone and are
released on their own.

Research behind it, with sources: [research/fft.md](research/fft.md) (how
rustfft, realfft, gonum, numpy/scipy and JS libraries design FFTs) and
[research/dsp.md](research/dsp.md) (filters, convolution, resampling,
loudness across the same ecosystems). The other packages have no research
notes yet; each gets them before its design is settled.

## Packages

No package is called `numpy`, `scipy` or `pandas`, and the packages are not
grouped by Python library. NumPy's boundary is partly history: `numpy.fft`,
`numpy.linalg` and `numpy.random` exist because NumPy's predecessor,
Numeric, shipped them, and SciPy has the complete `fft` and `linalg`. Python's
split says where a module happened to land, not what depends on what. So the
packages are grouped by dependency tier, with the Python counterpart as a
column, and where NumPy and SciPy both have a module for a job, hd has one
package.

| Tier | Package | Job | Python counterpart | Status |
|---|---|---|---|---|
| Foundation | `complex` | `Complex[T]`, `Real` | built-in `complex` | done; meant to move into std ([hd-lang#3013](https://github.com/HerringtonDarkholme/hd-lang/issues/3013)) |
| Foundation | `ndarray` | n-d array: shape, strides, views, broadcasting, element-wise ops, reductions, apply a kernel along an axis | `numpy.ndarray` | not started |
| Foundation | `random` | seeded generators (PCG64), distribution sampling; state is a value | `numpy.random` | not started |
| Foundation | `special` | gamma, beta, erf, Bessel, incomplete gamma/beta, ... | `scipy.special` | not started |
| Foundation | `fft` | complex and real FFT, plans; later DCT/DST | `scipy.fft`, `numpy.fft` | reference DFT only |
| Foundation | `linalg` | dense linear algebra on buffers with shape and stride | `scipy.linalg`, `numpy.linalg` | not started |
| Algorithms | `poly` | polynomials in several bases: evaluate, fit, roots | `numpy.polynomial` | not started |
| Algorithms | `signal` | filter design and filtering, convolution, windows, resampling, STFT | `scipy.signal` | not started; first after `fft` |
| Algorithms | `stats` | descriptive statistics, distributions, tests | `scipy.stats` | not started |
| Algorithms | `optimize` | roots, minimization, least squares, curve fitting | `scipy.optimize` | not started |
| Algorithms | `integrate` | quadrature, ODE solvers, numerical differentiation | `scipy.integrate`, `scipy.differentiate` | not started |
| Algorithms | `interpolate` | 1-D interpolation, splines, scattered n-D | `scipy.interpolate` | not started |
| Algorithms | `ndimage` | n-d filters, morphology, labelling, transforms | `scipy.ndimage` | not started |
| Algorithms | `spatial` | KD-tree, distances, rotations, hulls, Delaunay | `scipy.spatial` | not started |
| Algorithms | `sparse` | sparse matrices, iterative solvers, graph algorithms | `scipy.sparse` | not started |
| Algorithms | `cluster` | k-means, hierarchical clustering | `scipy.cluster` | not started |
| Data | `frame` | typed columns with missing values, `DataFrame`, select/filter/sort/group-by/join/pivot, rolling windows, CSV and JSON at the edge | pandas, designed after Polars | not started |

The tier rule: a foundation package depends on nothing or only on other
foundation packages, and many packages use it. An algorithm package builds on
the foundation, and may use other algorithm packages. `frame` stands alone.

Left out: `scipy.io` (audio and image files belong to the media libraries),
`scipy.constants` and `scipy.datasets` (small, and better as plain
constants or test fixtures), `scipy.odr` (niche).

### Dependencies

Every member's `hd.toml` already declares these, so hd checks the graph
has no cycles. Arrows point at what a package uses.

```
complex   ndarray   random   special          (no dependencies)
fft ─→ complex
linalg ─→ complex
poly ─→ complex, linalg
signal ─→ complex, fft, linalg, poly, special
optimize, integrate, interpolate, spatial, sparse ─→ linalg
stats ─→ special, random, optimize, linalg
cluster ─→ spatial, linalg, random
ndimage ─→ ndarray, fft, linalg
frame                                          (no dependencies)
```

**Kernels don't depend on `ndarray`.** In Python everything takes an
`ndarray`. Here the kernel packages take plain lists, or a buffer with a
shape and stride, and `ndarray` wraps them: `apply_along(axis, kernel)`
runs any list kernel along any axis without copying. So `fft` or `signal`
are usable without the array package, and `ndarray` can change without
breaking them. `ndimage` is the exception: n dimensions are its job.

**`frame` is its own island.** pandas is built on NumPy arrays; `frame` is
built on typed columns (`Column[T]` with a validity mask), as Polars and
Apache Arrow are. Statistics over a column are plain-list calls into
`stats`, made by the user or by a later adapter, not a dependency.

### `frame`: Polars' design, not pandas'

pandas' own regrets, and what `frame` does instead:

| pandas | `frame` |
|---|---|
| `NaN` doubles as "missing", so integer columns with a gap become floats | every column has an explicit validity mask; `Column[i64]` stays `i64` |
| the `object` dtype holds anything, slowly | columns are typed; a mixed column is an enum the user declares |
| a row index on every frame, with implicit alignment on every operation | no row index; joins and alignment are explicit |
| years of "view or copy?" warnings until copy-on-write became the default in pandas 3.0 | hd values already copy on write: a selection is never a view that writes back |
| eager evaluation only | eager first; a lazy query plan, as Polars has, only if measurements call for it |

`@derive` can map a struct of rows to columns and back, which gives typed
access that pandas can't: `frame.rows::[Trade]()`.

### Other repositories

Media libraries (audio, codecs, images) are a separate repository that
depends on these by version. Audio-specific processing, such as loudness
meters and processors over whole audio buffers, lives there, as thin
wrappers that run `signal` kernels per channel.

## Principles

**One API per job.** Python has three FFT modules (`numpy.fft`,
`scipy.fftpack` with an incompatible real format, `scipy.fft`) and spent
fifteen years steering users between them. There is one `fft` package and
`signal` builds on it; nothing re-implements a "basic" version.

**Plain buffers are the interchange format.** Every kernel takes and returns
`List[T]` or `Span[T]`, plus explicit length, shape or stride where needed,
never a private container. `ndarray` and `frame` wrap these buffers; they are
not a prerequisite for using a kernel.

**Generic over `f32` and `f64`.** Bound on `Real`. NumPy 2.0 had to add native
float32 computation after years of silently upcasting.

**Plans for anything with setup cost.** FFT plans, filter state, resamplers
and convolvers are built once, then run without allocating. Repeated work
writes into a caller's `&mut` buffer with caller scratch; a returning
convenience function wraps it.

**Contract violations are preconditions.** A wrong buffer length or scratch
size is a caller bug: `require`, not a `Result`.

**No effects in computation.** Every kernel is pure and runs unchanged on
Wasmtime, Node and in the browser. The only I/O is `frame` reading and
writing files, and it lives in one `io` module over pure parsers, so CSV
from a string needs no capability.

## Where `complex` belongs

Complex numbers are in the language or standard library of Python, Go,
Julia, Fortran, C and C++. Rust keeps them in a crate, and rustfft shipped
three major versions only because num-complex did. `complex` is here until
std has a `Complex[T]` and float math (`sqrt`, `sin`, `cos`, `atan2`, ...)
reachable from a generic bound; std's `Float` today has arithmetic and
ordering only, which is why `Real` exists. When std has both, `complex`
re-exports std and is retired.

## Performance: where hd can beat NumPy

Measured 2026-12-10 on an Apple M3 Max: hd 0.0.11 `--release` against NumPy
2.5.5 and SciPy 1.18.1, best of several runs, 10 million f64 unless noted.
Reproduce with `cd bench && hd run --release` and
`uv run --no-project --with numpy --with scipy python bench/vs_numpy.py`.

| Work | NumPy / SciPy | hd, plain loop | hd, tuned | Result |
|---|---|---|---|---|
| `0.5x² + 2x + 1` | 8.9 ms (makes temporaries) | 12.8–17 ms (list comprehension); 8.5 ms (into a buffer) | 5.9 ms (`Simd[f64, 2]`) | hd wins by 1.5x when tuned |
| `sin(x)` | 20.5 ms (vectorized) | 32–39 ms (scalar) | — | NumPy 1.6–1.9x faster |
| sum | 1.5 ms (pairwise, unrolled) | 6.9–8 ms | 2.3–2.6 ms (4 SIMD accumulators) | NumPy 1.5–1.7x faster |
| one-pole IIR filter | 34.7 ms (`scipy.signal.lfilter`, C); 461 ms (pure Python) | 20–24 ms | — | hd 1.4–1.7x faster than SciPy, 20x faster than Python |
| 64-element op, 100 000 times | 82 ms (per-call overhead) | 6.4–6.8 ms | — | hd 12x faster |
| 256×256 matrix multiply | 0.09 ms (BLAS / Apple Accelerate) | 13–16 ms (naive triple loop) | — | NumPy about 150x faster |

What this says:

- **hd wins whenever NumPy has to go through Python:** small arrays, many
  calls, and sequential algorithms that can't be vectorized (recursive filters,
  state machines, loops with branches). That is most of the code in
  `signal`, and most of the Python a user would otherwise hand-write around
  NumPy.
- **hd wins on chains of element-wise math** once the loop writes into a
  buffer: one pass, no temporaries. NumPy allocates a full array for every
  operator in `a*x*x + b*x + c`.
- **NumPy wins on its own hand-tuned kernels:** vectorized transcendental
  functions, unrolled reductions, and above all BLAS. Wasm SIMD is 128-bit
  (two f64 lanes), against NEON/AVX/AMX in NumPy's native kernels. Matrix
  multiply is out of reach without binding a native BLAS.
- **The library rule follows:** hot kernels take `&mut` output buffers and
  get a `Simd` path after the scalar one is correct and tested. Building a new
  list with a comprehension is 1.5–2x slower than filling an existing one,
  so the returning convenience forms are for convenience only.

## Repository layout

```
num-hd/
  hd.toml            workspace: the members above; bench excluded
  docs/              this file, research notes
  bench/             hd vs NumPy benchmarks; not a member
  reference/         (later) Python that writes test fixtures; never run by hd test
  complex/  ndarray/  fft/  ...  frame/   one folder per package
```

Each package has `hd.toml`, `src/lib.hd` (the public interface, as
`pub use self.x.{...}`), private modules for internals, and `tests/` with
property tests and committed fixture data. A module `lib.hd` doesn't re-export
stays internal.

## Dependencies and releases

- Siblings by path and version: `complex = { path = "../complex", version = "0.1.0" }`.
  The path is used in this checkout; consumers get the version from this
  repository. `hd release` refuses a bare path.
- `cd fft && hd release 0.1.0` tags `fft/v0.1.0`; push the tag to publish.
- Consumers: `hd add OWNER/num-hd/fft@0.1`.
- Other repositories (the media libraries) depend on these by version only:
  a released package can't use a path outside its repository.

## Testing

- `it_prop` carries the weight: the fast FFT matches the reference DFT;
  inverse(forward(x)) ≈ n·x; Parseval; linearity; batches equal separate
  transforms; real FFT equals complex FFT on real input.
- Filter designs and filter outputs match SciPy fixtures committed under
  `tests/data/`, written by `reference/`.
- Every SIMD path equals its scalar path.

## Build order

1. `fft`, then `signal` (what the media libraries need first).
2. `special`, `linalg`, `poly`: what `signal`'s filter design and window functions lean on.
3. `ndarray`, `random`, `stats`, `frame`.
4. The rest on demand. LAPACK-grade decompositions, stiff ODE solvers, sparse direct solvers and computational geometry are decades of tuned native code: start with the simple, well-understood algorithms, and bind a native library through `@host` where hd can't compete.
