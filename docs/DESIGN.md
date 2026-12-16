# num-hd design

Numeric and data libraries for hd: the jobs NumPy, SciPy and pandas do in
Python, as one workspace of small packages that each stand alone and are
released on their own.

Research behind it, with sources: [research/fft.md](research/fft.md) (how
rustfft, realfft, gonum, numpy/scipy and JS libraries design FFTs),
[research/dsp.md](research/dsp.md) (filters, convolution, resampling,
loudness across the same ecosystems),
[research/ndarray.md](research/ndarray.md) (NumPy, Rust's ndarray and
Julia's arrays), [research/special.md](research/special.md) (Cephes,
Boost.Math, SciPy and statrs) and [research/linalg.md](research/linalg.md)
(LAPACK through NumPy and SciPy, nalgebra, faer, gonum, JAMA) and
[research/poly.md](research/poly.md) (numpy.polynomial, Chebfun, Boost) and
[research/random.md](research/random.md) (NumPy, Rust's rand, Julia, Go,
JAX and C++ random numbers). The other
packages have no research notes yet; each gets them before its design is
settled.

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
| Foundation | `ndarray` | n-d array: shape, strides, views, broadcasting, element-wise ops, reductions, apply a kernel along an axis | `numpy.ndarray` | done: views, broadcasting, operators, reductions, lane kernels, NumPy's float ufuncs, `clip`, `cumsum`/`cumprod`, `matmul`, `where`, masks, `tile`, `crop`; no fancy indexing yet |
| Foundation | `random` | seeded generators (PCG64), distribution sampling; state is a value | `numpy.random` | done: NumPy's streams exactly: `SeedSequence`, PCG64 and PCG64DXSM, 31 scalar distributions, multinomial, Dirichlet, multivariate normal, shuffle and `choice`; many draws come as `Array`s, and `shuffle` permutes an `Array`'s rows |
| Foundation | `special` | gamma, beta, erf, Bessel, incomplete gamma/beta, ... | `scipy.special` | done: gamma family, erf and inverses, incomplete gamma/beta, I₀ I₁ J₀ J₁, logistic; f64 only |
| Foundation | `fft` | complex and real FFT, plans; later DCT/DST | `scipy.fft`, `numpy.fft` | done: takes and returns `Array`s, along any axis; plans, mixed radix 2/3/4/5, Bluestein, real FFT, norms; no SIMD path yet |
| Foundation | `linalg` | dense linear algebra on buffers with shape and stride | `scipy.linalg`, `numpy.linalg` | done: takes 2-D `Array`s; LU, Cholesky, QR, least squares, symmetric eigen, general eigenvalues, SVD, pinv, norms; real matrices only |
| Algorithms | `poly` | polynomials in several bases: evaluate, fit, roots | `numpy.polynomial` | done: takes and returns `Array`s; six bases as one `Series`, evaluation on any shape, arithmetic, calculus, fit, roots, conversion, Gauss rules |
| Algorithms | `signal` | filter design and filtering, convolution, windows, resampling, STFT | `scipy.signal` | done, on `Array`s along an axis: 14 windows, convolution (direct and FFT, 1-D), `lfilter`/`sosfilt`/`filtfilt` and a streaming `SosFilter`, Butterworth/Chebyshev/Bessel design, `firwin`, cookbook biquads, resampling, Welch; no STFT or elliptic design yet |
| Algorithms | `stats` | descriptive statistics, distributions, tests | `scipy.stats` | done: takes `Array`s; reductions over every element or along an axis, 23 distributions (scalar methods, applied with `map`), SciPy's tests |
| Algorithms | `optimize` | roots, minimization, least squares, curve fitting | `scipy.optimize` | not started |
| Algorithms | `integrate` | quadrature, ODE solvers, numerical differentiation | `scipy.integrate`, `scipy.differentiate` | not started |
| Algorithms | `interpolate` | 1-D interpolation, splines, scattered n-D | `numpy.interp`, `scipy.interpolate` | started: `interp`, bit-exact with `numpy.interp`; no splines or n-D yet |
| Algorithms | `ndimage` | n-d filters, morphology, labelling, transforms | `scipy.ndimage` | started: `label`, `find_objects`, and count/sum/mean/minimum/maximum over labels as `Array`s shaped like the index, as SciPy numbers and computes them; no filters, morphology or transforms yet |
| Algorithms | `spatial` | KD-tree, distances, rotations, hulls, Delaunay | `scipy.spatial` | not started |
| Algorithms | `sparse` | sparse matrices, iterative solvers, graph algorithms | `scipy.sparse` | not started |
| Algorithms | `cluster` | k-means, hierarchical clustering | `scipy.cluster` | not started |
| Data | `frame` | typed columns with missing values, `DataFrame`, select/filter/sort/group-by/join/pivot, rolling windows, CSV and JSON at the edge | pandas, designed after Polars | done |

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
complex   special                             (no dependencies)
ndarray ─→ complex
fft ─→ complex, ndarray
linalg ─→ complex
random ─→ linalg, ndarray
poly ─→ complex, linalg, ndarray
signal ─→ complex, fft, linalg, ndarray, poly, special
optimize, integrate, interpolate, spatial, sparse ─→ linalg
stats ─→ ndarray, special, random
cluster ─→ spatial, linalg, random
ndimage ─→ ndarray, fft, linalg
frame                                          (no dependencies)
```

**Every package speaks `Array`, as NumPy's do.** Each public function
takes `&Array[T]` and returns `Array[T]` for anything that is a sequence of
numbers: a signal, a set of coefficients, a matrix, an image, a batch of
draws. That is what NumPy and SciPy do (every function returns an
`ndarray`; a Python list is accepted only because a literal is the only way
to type data, and is converted on entry), and it is what lets the output
of one package go straight into the next. The first design here had the
kernel packages take plain lists so that they would not depend on
`ndarray`; users then converted back and forth, or avoided `ndarray`
altogether. That was the wrong trade, and is gone. See
[Arrays everywhere](#arrays-everywhere) for the rules.

**`frame` is its own island.** pandas is built on NumPy arrays; `frame` is
built on typed columns (`Column[T]` with a validity mask), as Polars and
Apache Arrow are. Statistics over a column are calls into `stats` on an
`Array` of its values, made by the user or by a later adapter, not a
dependency.

### `frame`: Polars' design, not pandas'

pandas' own regrets, and what `frame` does instead:

| pandas | `frame` |
|---|---|
| `NaN` doubles as "missing", so integer columns with a gap become floats | every column has an explicit validity mask; `Column[i64]` stays `i64` |
| the `object` dtype holds anything, slowly | columns are typed; a mixed column is an enum the user declares |
| a row index on every frame, with implicit alignment on every operation | no row index; joins and alignment are explicit |
| years of "view or copy?" warnings until copy-on-write became the default in pandas 3.0 | a column's buffers are shared and never written: a selection shares them and is never a view that writes back |
| eager evaluation only | eager first; a lazy query plan, as Polars has, only if measurements call for it |

`@derive` could map a struct of rows to columns and back, which would give
typed access that pandas can't: `frame.rows::[Trade]()`. Not built yet.

### Other repositories

Media libraries (audio, codecs, images) are a separate repository that
depends on these by version. Audio-specific processing, such as loudness
meters and processors over whole audio buffers, lives there, as thin
wrappers that run `signal` kernels per channel.

### `fft`: what was built

The rules below, applied to one package. Signatures are in `fft/src/lib.hd`
and `hd doc`; this is the shape and the reasons.

```
Planner[T]::new()                       -> Planner[T]
planner.plan(len, Direction)            -> *dyn Fft[T]        (also plan_forward, plan_inverse)
planner.plan_real(len)                  -> *dyn RealFft[T]
Fft[T]:     len, direction, scratch_len, make_scratch -> Array[Complex[T]],
            process(&mut Array[Complex[T]], &mut scratch),
            process_into(&Array[Complex[T]], &mut Array[Complex[T]], &mut scratch)
RealFft[T]: len, spectrum_len, scratch_len, make_scratch,
            forward(&Array[T] -> &mut Array[Complex[T]], &mut scratch)
            inverse(&Array[Complex[T]] -> &mut Array[T], &mut scratch)
Norm (Backward, Ortho, Forward); norm_scale, normalize(&mut Array), normalize_real
fft, ifft(&Array[Complex[T]], axis=, norm=)      -> Array[Complex[T]]
rfft(&Array[T], axis=, norm=)                    -> Array[Complex[T]]
irfft(&Array[Complex[T]], n, axis=, norm=)       -> Array[T]
dft(&Array[Complex[T]], axis=)                   the O(n²) reference
fftfreq, rfftfreq(n, d) -> Array[T]; fftshift, ifftshift(&Array[X], axes=); zeros(n) -> Array[Complex[T]]
next_fast_len(n) -> usize
```

- **Arrays in, arrays out.** Every signal and spectrum is an `ndarray`
  `Array`, as in `numpy.fft`. The one-call forms run along `axis`
  (`.None` is the last, SciPy's `axis=-1`) and keep the other axes; a
  transposed or sliced input gives its contiguous copy's numbers.
  `fftshift` and `ifftshift` shift every axis by default, as NumPy's do,
  or the ones in `axes`. Internally a one-call transform moves the axis
  last (`permute_axes`, then one `to_list`), runs the whole array as one
  plan batch, and moves it back; for the last axis of a standard-layout
  array neither step copies.
- **Plans write in place through `&mut Array`.** Plan buffers are
  one-axis arrays. A plan reaches the caller's buffer through
  `ndarray`'s `Array.as_list_mut()`, which hands over the array's own
  list when the array owns a standard-layout buffer: no copy, no
  allocation, so `process` still allocates nothing. A view is first
  copied into a buffer of its own, once; a buffer shared with another
  array is copied on write, so the other array never sees the change.
  A closure-taking form, measured first, cost about 25 ns per call
  against 3 ns for the returned reference.

- **Algorithms** (private, `src/algo/`): an in-place decimation-in-time
  mixed radix for lengths whose prime factors are 2, 3 and 5 (radix 4,
  then 2, 3, 5). The digit-reversal permutation is computed once per plan
  and applied by cycles in place, or folded into the copy by
  `process_into`. So smooth lengths need **no scratch at all**
  (`scratch_len() == 0`). Every other length, large primes included, uses
  Bluestein over the next smooth length `>= 2n − 1`, with one flat scratch
  region of that length.
- **Scratch is one plain list.** Bluestein reads its input from one list,
  convolves in the scratch list, and writes to a third, so no algorithm
  needs two mutable regions of one list. hd has no `split_at_mut`, and this
  layout needs none. The real inverse uses the same trick, so it takes its
  input by `&` and leaves it alone: realfft clobbers it.
- **Real FFT.** Even `n` packs sample pairs into a complex transform of
  `n/2`; odd `n` runs a complex transform of `n` in scratch. The plan keeps
  `n`, so `inverse` never confuses odd and even, and `irfft` takes `n` as a
  required argument for the same reason. The inverse ignores the imaginary
  part of bin 0 and of bin `n/2`, as NumPy does.
- **Batches**: a buffer whose length is a multiple of the plan's is
  transformed chunk by chunk, as in rustfft.
- **Plan sharing.** A plan is immutable once made: every method takes
  `&self` and works only in caller buffers. The planner returns it boxed,
  as `*dyn Fft[T]`, and caches it by `(len, direction)`. Copying the box
  shares the plan, so the cache, a convolver and an STFT can hold the
  same one. The planner also caches the engines under the plans: the
  complex plan of length `n` and the real plan of length `2n` share one
  set of twiddles, and Bluestein's inner transform is an ordinary cached
  mixed-radix plan. Building a plan is cheap: every twiddle is a root of
  unity of the plan's length, taken from one table built as pocketfft
  builds it (two tables of about √n roots from `cos`/`sin`, one complex
  product per root), the digit-reversal order is built without a
  division per element, and the inverse engine reuses the forward one's
  order and cycles with conjugate twiddles. A 65 536-point real plan
  went from 1.6 to 0.6 ms, and one-call transforms of 1024 points from
  33 to 19 µs (complex) and 36 to 15 µs (real). At 8 points the extra
  lists cost about 10% (1.5 to 1.65 µs). `dyn` is there so later backends (a SIMD engine, DCT
  plans over the real engine) can come back from the same planner calls.
  It costs one indirect call per `process`, not per element: a whole call
  at n = 1 is about 0.08 µs, under 2% of a 1024-point transform.
- **Not shareable across threads.** hd's `List` is not `Sync`, so a
  `*dyn Fft[T]` is not `Send`: each thread makes its own planner. rustfft
  needed `Arc<dyn Fft + Send + Sync>` for this; hd has no equivalent yet.
- **Leaves room for DCT/DST.** They would be `Planner.plan_dct(len, kind)`
  returning a trait object of their own, built on the real engine, with
  `Norm` reused. Nothing about them is built.

Where it departs from the rules below:

- `process` and friends take one-axis `Array`s, not `Span`: the
  internals index lists, reached through `as_list_mut` / `to_list`, and
  a span would add a type without a use yet.
- `require` checks read buffer lengths into locals first. A `require` that
  reads a buffer directly makes a later write through it panic with a
  false `borrow-conflict` when the caller's list is boxed or captured by a
  closure ([hd-lang#3017](https://github.com/HerringtonDarkholme/hd-lang/issues/3017)).
- No `Simd[f64, 2]` path yet. `Simd` loads and stores `UniqList` only,
  so the route is: copy the `List[Complex[f64]]` into a `UniqList[f64]`
  in scratch, run the passes on lanes, copy back. Measured on a 1024-point
  radix-4 pass set, that route took 10.3 µs against 5.2 µs scalar. The
  two copies cost 2.5 µs, and the SIMD passes alone were slower than the
  scalar ones. `UniqList` indexing and `Simd::load`/`store` reload the
  list's pointer and length on every access
  ([hd-lang#3019](https://github.com/HerringtonDarkholme/hd-lang/issues/3019)).
  Once that is fixed, the SIMD path goes behind the same plans, and a
  property test checks it against the scalar path.

### `ndarray`: what was built

Research: [research/ndarray.md](research/ndarray.md). Signatures are in
`ndarray/src/array.hd` and `hd doc`.

```
Array[T]: from_list(data, shape), vector, scalar (0-d), full, from_fn(shape, f);
          Array::from(list) and list.into() (IntoArray)
          shape, ndim, len, strides, is_standard_layout, get, set, fill, fill_where
          a[i], a[(i, j)], a[(i, j, k)] (no allocation), a[[i, j]]
          to_list, to_standard, to_memory_list, memory_axes
  views:  transpose, permute_axes, swap_axes, slice_axis(axis, a..b, step),
          index_axis, flip, expand_dims, squeeze, broadcast_to, reshape, flatten
  copies: crop(ranges), extract(mask), tile(reps)
  math:   map, map_in_place, zip_with (broadcasting); + - * / with an array
          (broadcasting) or a scalar on the right; unary -
          sin, cos, exp, log, tanh, abs, sign, round(decimals), clip(lo, hi)
  running: cumsum, cumprod, each with an _axis form
  reduce: fold, fold_axis; sum, product, min, max, argmin, argmax, mean,
          each with an _axis form
  lanes:  map_lanes(axis, kernel), update_lanes(axis, kernel);
          as_list_mut (the whole buffer, row-major, for a list kernel; no copy when owned)
zeros, ones, arange, linspace, eye, concatenate, stack, broadcast_shape
matmul, inner, trace
where(cond, a, b), nonzero(mask), maximum, minimum
ArrayLike: to_array, for Array, List, numbers and Complex (NumPy's array_like)
```

- **One type.** `Array[T]` is a `List[T]` buffer, a shape, strides in
  elements (`i64`, negative when flipped, 0 when broadcast) and an
  offset. Rank is a runtime value, as in NumPy. hd has no const generics,
  so a rank in the type would mean a type per rank. A wrong rank or index
  is a `require` failure.
- **Views without view types.** Every view, and `clone`, shares the
  buffer and copies nothing: the buffer is an `Arc[List[T]]`. Writing to
  any array first gives it a buffer of its own: an array that is the
  buffer's only owner writes in place, and `set` on a view, a broadcast
  array or a shared buffer copies just that array's elements. No write
  shows through to another array. This is pandas 3.0's copy-on-write
  rule. Rust's ndarray needs five storage types for the same.
- **Reading and taking the elements.** `to_list()` copies the elements
  into a list of their own. A kernel that only reads takes
  `a.to_standard()`, which shares a standard-layout buffer and copies a
  view once, then borrows its `as_list()`. `into_list()` takes the
  buffer without a copy when the array is its only owner.
- **The cost of that rule:** writing one region of a large array goes
  through the parent (`set`, `fill`, `update_lanes`), not through a
  slice of it. An `assign(region, values)` is the next addition if users
  need it.
- **Element types.** Structure works for any `T`. Operators need only that
  operator on `T`, so `Array[Complex[f64]]` adds and multiplies.
  Reductions need `std.num.Num`, and `mean` needs `Float`. One element
  type per array: a conversion is an explicit `map`, never a promotion.
- **NumPy's numbers, exactly.** `sum` is pairwise over contiguous data.
  Along a leading axis it adds whole rows in memory order. These are
  NumPy's two methods, so sums match NumPy bit for bit, which the
  fixtures check. Like NumPy's iterator, both follow the buffer, not the
  axis order: `a.transpose().sum()` adds the buffer as it lies, so it
  equals `a.sum()` bit for bit, and `sum_axis` on a transposed view
  reduces in memory order and permutes the result back. Length-1 axes
  are dropped first, as NumPy drops them, so summing axis 1 of a
  2 × 8 × 1 array is pairwise. `memory_axes` gives the axes from
  outermost to innermost in the buffer, and `to_memory_list` is NumPy's
  `ravel(order='K')`. Not matched: views with a negative stride (from
  `flip`). A reversed vector sums as NumPy's does, but a flipped
  matrix's `sum` above about 4000 elements, and its `sum_axis`, can
  differ in the last bits. NumPy's iterator buffers such views in chunks
  sized by the shape, and no simple rule reproduced its results
  (checked on four shapes, five flips each). `min` and `max` return NaN when any element is NaN, as
  NumPy's do. `argmin`/`argmax` give the first NaN, then the first
  extreme. `linspace` uses NumPy's `start + i·step`.
- **Kernels along an axis.** `update_lanes(axis, kernel)` runs a list
  kernel, such as an FFT plan's `process`, on every lane in place. It
  reuses one lane list, so a kernel that doesn't allocate keeps the loop
  allocation-free. A leading axis is first moved last by one transposed
  copy, then moved back by a second, because two copies cost less than
  gathering every lane across the buffer. `map_lanes` does the same for
  a kernel that returns a new list, of any fixed length.
- **Element-wise functions.** `sin`, `cos`, `exp`, `log`, `tanh`, `abs`,
  `sign` and `round` need `complex`'s `Real` (f32 or f64), which gained
  `tanh` and `rint` for this. `clip` and the running sums need `Num`.
  - `abs`, `sign`, `round`, `clip`, `cumsum` and `cumprod` equal NumPy
    bit for bit, including NaN, ±inf and −0, which the fixtures check.
    `round` uses NumPy's arithmetic, so `round(1.005, 2)` is 1.0.
    `clip` uses NumPy's NaN-aware `maximum`/`minimum`, so a NaN bound
    gives NaN and `lo > hi` gives `hi`. `cumsum` adds one element at a
    time, as NumPy does. Property tests run all of these on random chains
    of views. They check that the last running value is the reduction,
    that differences give the input back, and that each float function
    equals the scalar function element by element.
  - `sin`, `cos`, `exp`, `log` and `tanh` can't equal NumPy's bits
    everywhere, because NumPy takes them from the platform's libm. hd
    matches NumPy wherever the result is NaN, infinite or zero. Elsewhere
    it stays within 1 ulp of the correctly rounded value and 2 ulp of
    NumPy, and in the cases measured it was correctly rounded more often
    than NumPy ([research](research/ndarray.md)).
- **Indexing without allocation.** `a[i]`, `a[(i, j)]` and
  `a[(i, j, k)]` read an element from integer keys; `a[[i, j]]` and
  `get(&[..])` take a list of any length and allocate it. An index
  computed from an unannotated integer (`n := 10` then `a[n - 1]`)
  needs a type, `let n: usize = 10`: with several `Index` impls, hd
  0.0.11 picks none for it
  ([hd-lang#3049](https://github.com/HerringtonDarkholme/hd-lang/issues/3049)).
- **Not built:** index arrays and `a[mask]` syntax ("fancy indexing";
  masks go through `where`, `extract` and `fill_where`),
  `assign` to a region, batched (3-D) `matmul`, sorting,
  printing with NumPy's line wrapping and `...` elision. Of the ufuncs,
  only the ones above: no `tan`, `arcsin`, `log10`, `expm1`, `power` or
  `floor` yet, no `out=`/`where=`, and `clip` takes scalar bounds only.

### `special`: what was built

```
gamma, ln_gamma, digamma, beta, ln_beta, factorial, binom
erf, erfc, erfinv, erfcinv
gammainc, gammaincc, betainc, betaincc         (regularized)
gammaincinv, gammainccinv, betaincinv, betainccinv
ndtr, log_ndtr, ndtri
stirlerr, bd0, ln_binom_raw, ln_pois_raw   (Loader's saddle-point terms)
i0, i0e, i1, i1e, j0, j1
expit, logit, logsumexp(&Array), logsumexp_axis
```

- **f64 only**, a departure from "generic over f32 and f64". The
  algorithms' constants and stopping rules are tuned for f64. SciPy also
  computes most of these in double and rounds. An f32 caller converts.
  `special` has no dependencies, so it can't use `complex`'s `Real`
  either.
- **Exact values, SciPy's conventions.** The fixtures hold mpmath's
  50-digit values, and use SciPy's answer only where there is no finite
  value: NaN at negative integers for `gamma`, ±∞ at `erfinv(±1)`, and so
  on. SciPy itself is off by up to 6e-12 in places (`betaln(1e-5, 1e5)`),
  and returns ∞ for `i0(713)`, about 6.7e307. Here those are the exact
  values.
- **Accuracy**, measured against mpmath over 2500 points: within a few
  ulps (2e-16 to 3e-15 relative) for the gamma family, erf, the inverses,
  Bessel and the logistic functions. Up to 1e-13 for `beta`, `gammainc`
  and `betainc` with large arguments, where `exp` of a large log
  multiplies its last-bit error. `ln_gamma` and `ln_beta` are accurate to
  about 4e-15 absolute near their zeros, where two logs cancel.
- **Methods**, all textbook:
  - `gamma`: Lanczos below 10, Stirling above with the exact x in the
    power, and the reflection written as (−x)Γ(−x) so that 1 − x is
    never rounded.
  - `ln_gamma`: Taylor series in ζ(k) around 1 and 2.
  - `erf`/`erfc`: Cephes' rational approximations, the ones SciPy's
    `erf`, `erfc` and `ndtr` use (x·T(x²)/U(x²) below 1; e^(−x²)·P/Q below
    8 and R/S above). Cephes rounds x² inside e^(−x²), its 5.7e-14
    peak; here x² is carried exactly, so against 50-digit mpmath on
    2000 points each the worst errors are 2.9e-16 (`erf`), 9.0e-16
    (`erfc`, normal-range results) and 1.2e-15 (`ndtr`). This replaced
    a series and a continued fraction that were 7× slower and less
    accurate (7.7e-16, 4.1e-15, 5.0e-15); `norm.cdf` on 1M values went
    from 102 ms to 14 ms, level with SciPy's 14.7.
  - The inverses: Halley's method.
  - Incomplete gamma and beta: series and Lentz continued fractions.
  - Bessel: series, Miller's backward recurrence, and Hankel's
    asymptotics.
- **Not built:** Y₀/Y₁, K₀/K₁, Bessel of any order, zeta and polygamma,
  elliptic integrals and orthogonal polynomials.
- **Added for `stats`:** each incomplete integral's upper tail as an
  upper tail (`betaincc`, never 1 − I), the inverses of both tails, and
  the normal cdf with its log and inverse.
  - `ndtr` evaluates x/√2 as a double-double, and `erfc` squares its
    argument exactly (Veltkamp split), so the tail is accurate to
    3e-15 relative down to Φ(−38), where SciPy's `ndtr` returns 0.
  - `log_ndtr` switches to an 11-term asymptotic series below −20.
  - `ndtri` is Wichura's AS241: rational approximations, no iteration.
  - The other inverses start from Numerical Recipes' guesses (§6.2,
    §6.4), or from the root of the tail's leading term, which lies
    below the answer, in the far tails. They use Halley's method, or
    Newton in log space when the tail is below 1e-8. They solve on
    whichever tail is smaller.
  - `betainc` and `betaincc` compute their front factor xᵃ(1−x)ᵇ/B(a,b)
    with Loader's saddle-point terms when a + b ≥ 30. As a plain
    difference of logs it lost 1e-11 at a, b ≈ 5e4.
  - Worst relative errors against 50-digit mpmath, with SciPy 1.18's in
    brackets: `betaincc` 4.8e-14 (1.7e-14), `ndtr` 1.2e-15, `log_ndtr` under
    1e-14 (5.7e-14), `gammaincinv` 2e-13 at a = 0.01 (5e-14), `betaincinv`
    5e-14 (4.6e-15). At a = 0.01, P's own last-bit error is amplified
    100×, so the gamma inverse's tolerance is 5e-13.

### `linalg`: what was built

```
lu → Lu (l, u, p, order, det, slogdet, solve, is_singular)
solve, det, slogdet, inv, cholesky, solve_triangular
qr → Qr (q, r)                         reduced, NumPy's signs
eigh → Eigh (values, vectors), eigvalsh, eigvals → Array[Complex[T]]
svd → Svd (u, s, vt), svdvals, lstsq → Lstsq, pinv, matrix_rank
norm_fro, norm_1, norm_inf, norm_2, cond, matrix_power, epsilon
```

- **Takes `ndarray`'s `Array`,** as NumPy's linalg takes ndarrays: a
  matrix is an `&Array[T]` of two axes, a vector one of one axis, and
  every result and struct field is an `Array`. Generic over `Real` (f32
  and f64). `solve`, `Lu::solve` and `solve_triangular` take a `b` of
  one axis or two (one system per column), as NumPy's `solve` does.
  Products, the identity and the trace are `ndarray`'s `matmul`, `eye`
  and `trace`; linalg has no matrix type of its own.
- **Any layout.** Each function reads its input once as
  `to_standard()` and borrows its `as_list()` (free for a
  standard-layout array), or copies it with `to_list()` when the kernel
  works in place, and runs a private row-major list kernel, so a transposed or sliced view gives the same bits as its
  contiguous copy. A property test checks every function on
  `a.transpose()` against `a.transpose().to_standard()`.
- **Same answers as NumPy and SciPy where they are unique.** LU pivots
  as `getrf` does, so `P`, `L` and `U` match SciPy's `lu`. QR reflects as
  `geqrf` does, so `Q` and `R` match NumPy's up to the rank. Eigenvalues
  and singular values match to 1e-13–1e-14. Vectors that are unique only
  up to sign are tested by `A·V = V·Λ`, `U·S·Vᵀ = A` and
  orthonormality, on 450 random shapes in f32 and f64, rank-deficient
  ones included.
- **Errors:** a wrong shape fails a `require`. `Singular`,
  `NotPositiveDefinite` and `NoConvergence` come back as `LinalgError`.
  `lu` never fails: `is_singular()` reports a zero pivot, as `getrf`'s
  `info` does.
- **Algorithms are the textbook unblocked ones**, because hd's
  per-element cost, not memory traffic, is the limit. They are LAPACK's
  LU and Householder QR; EISPACK's `tred2`/`tql2` and
  `balanc`/`orthes`/`hqr` by way of JAMA; and one-sided Jacobi for the
  SVD, chosen for accuracy and simplicity over speed. The property tests
  found two bugs in the transcribed `hqr`: one is JAMA's, one came from
  the transcription. Both are written up in research/linalg.md.
- **One cutoff** for rank, `lstsq` and `pinv`: `max(m, n)·ε·σ_max`,
  NumPy's for the first two. NumPy's `pinv` defaults to `1e-15·σ_max`,
  which means nothing in f32.
- **Not built:** complex matrices, eigenvectors of general matrices,
  Schur/QZ, `expm`/`sqrtm`, banded and structured solvers, LDLᵀ, stacks
  of matrices, blocked or SIMD kernels. `poly`'s roots need only
  `eigvals`.

### `poly`: what was built

```
Basis: Power Chebyshev Legendre Laguerre Hermite HermiteE
Series[T]: new, with_domain, from_roots, fit, fit_weighted, eval,
           eval_array, eval_complex, + − × ÷ (divmod), pow, deriv, integ,
           roots, convert, trim, cutdeg, mapparms
vander, mulx, from_complex_roots, gauss, chebpts1, chebpts2,
chebinterpolate
```

- **Arrays at the edge, lists inside.** Coefficients, roots, points,
  fit data, integration constants, Gauss nodes and weights go in and
  come out as one-axis `Array`s; `Series` keeps a private coefficient
  list. `eval_array` is NumPy's `p(x)`: any shape and layout, the result
  in `x`'s shape, each element equal to the scalar `eval`. `vander`
  takes any shape too and appends an axis of length `deg + 1`, as
  NumPy's `polyvander` does.

- **One type for NumPy's six classes.** The basis is a value. Every
  operation except differentiation and integration is written once, from
  the basis's three-term recurrence: Clenshaw for evaluation,
  multiplication and conversion; the comrade matrix for roots;
  Golub–Welsch for Gauss rules.
- **NumPy's semantics:** low-to-high coefficients, domain and window,
  `fit` on the data's range with scaled Vandermonde columns, `convert`
  to the default domain, roots sorted by real then imaginary part. The
  results match NumPy to 1e-14 for evaluation, arithmetic and calculus,
  and to 1e-11 for roots.
- **Gauss rules are checked against exact values** (mpmath), not
  NumPy's, which are 2.3e-12 off at 60 Legendre points. These come
  within 1e-13.
- **Tests that scale with conditioning.** Laguerre and Hermite
  coefficients can be large and cancel. The property tests bound the
  error by `Σ |cₖ|·|Pₖ(x)|`, not by `|p(x)|`.
- **Not built:** NumPy's legacy highest-first API (`polyfit`, `poly1d`),
  printing, and companion-matrix scaling. Balancing in `eigvals` does
  that job. No benchmark yet: `signal` will time the paths it uses.

### `signal`: what was built

```
Window (14 kinds), get_window, hanning, hamming, blackman, bartlett -> Array[f64]
convolve, correlate, fftconvolve(&Array[T], &Array[T], Mode, Method) -> Array[T]   (1-D)
lfilter(&b, &a, &x, axis=) -> Array[T]; lfilter_with(.., &zi, axis=) -> (y, zf); lfilter_zi
filtfilt(&b, &a, &x, padlen=, axis=) -> Result[Array[T], _]
sosfilt, sosfilt_with, sosfilt_zi (sections × 2), sosfiltfilt (axis=)
SosFilter: process(&mut Array[T]), reset, state, set_state     (state: sections × 2)
Ba { b, a: Array[f64] }, Zpk { zeros, poles: Array[Complex[f64]], gain }, Sos, Section
  to_zpk, to_ba, to_sos, response(&Array[f64], fs), analog_response(&Array[f64])
  Sos::from_array, to_array (n × 6); Section::to_array (6); freqz_grid -> Array[f64]
iirfilter, butter, cheby1, cheby2, bessel, prototype, lp2lp, lp2hp, lp2bp, lp2bs, bilinear
firwin(numtaps, &Array[f64], fs, ..) -> Array[f64]; kaiser_beta, kaiser_atten, kaiserord, sinc
cookbook (RBJ: lowpass, highpass, bandpass, notch, allpass, peaking, shelves)
upfirdn, resample_poly, resample (axis=)
welch, periodogram (axis=) -> (Array[f64], Array[f64]); hilbert, detrend (axis=)
```

- **Arrays along an axis.** Filters, resamplers and spectral functions
  take `axis: usize? = .None` (the last axis) and keep the others: a
  channels × samples array is filtered channel by channel, and `welch`'s
  spectrum keeps the channel axis. States are shaped as SciPy's:
  `lfilter_with`'s `zi` is `x`'s shape with the axis `max(len a, len b) − 1`
  long; `sosfilt_with`'s is `(sections, …)` with the axis 2 long, so
  `(sections, 2)` for one channel. Internally the axis moves last, one
  `to_list` gives the lanes back to back, and the DF2T and section loops
  run on that list; on a standard-layout array along the last axis
  nothing is copied. Property tests check, bit for bit, that filtering
  along either axis of a matrix equals filtering each lane alone, and
  that a transposed input gives its contiguous copy's numbers.
- **SciPy's defaults, including the odd one.** `resample` and
  `resample_poly` take `axis: usize = 0`, the first axis, as SciPy's
  do; every other function's `.None` is the last axis (SciPy's
  `axis=-1`).
- **Not n-D: convolution.** `convolve`, `correlate` and `fftconvolve`
  take one-axis arrays (`require`d); SciPy's convolve every axis of
  n-D inputs. `Window.GeneralCosine` keeps its coefficients as a
  `List[f64]`: a window is a parameter, like `Mode`, and keeps `Debug`.
- **Design in f64, filter in the signal's type.** Coefficients are
  always f64; `lfilter`, `sosfilt`, `SosFilter` and the resamplers are
  generic over `T < Real`, so f32 audio stays f32.
- **Zeros, poles and gain are the design form; sections are the filter
  form.** `iirfilter` returns a `Zpk`. `to_sos` ports SciPy's
  `zpk2sos` pairing (`'nearest'`) step by step, so the sections equal
  SciPy's section for section, to 1e-9.
- **A stateful filter for streams.** `SosFilter` keeps its state and
  processes a one-axis block in place: an array that owns its buffer is
  filtered in it (`as_list_mut`), without copying or allocating. A
  property test checks that any split into blocks equals one `sosfilt`
  call, bit for bit. `Ba` and `Zpk` hold arrays, so they derive `Eq`
  but no longer `Debug`.
- **SciPy's edge handling.** `filtfilt` and `sosfiltfilt` use odd
  extension and steady-state initial conditions with SciPy's default
  padding. `resample_poly` uses SciPy's Kaiser (β = 5) filter, length
  and alignment. `resample` splits the unpaired Nyquist bin as SciPy
  1.18 does.
- **Accuracy:** windows, `lfilter`, `firwin`, `upfirdn`, `hilbert` and
  the resamplers match SciPy to 1e-13 or better. Designs match to 1e-10
  over four kinds, four bands and orders 1 to 8. Bessel poles get two
  Newton steps after the companion-matrix eigenvalues, which alone are
  1e-13 off at order 7.
- **Wasm32 indices.** `usize` is 32 bits, so `upfirdn` counts upsampled
  positions in u64. Resampling 1M samples by 5000/4999 passes 2³² and
  is a test.
- **Speed** (ms, 1M samples unless noted; hd release vs SciPy 1.18 on
  the same machine, 2026-12-11): `lfilter` order 4 6.0 vs 6.7;
  `filtfilt` 14.8 vs 13.5; `sosfilt` order 8 11.4 vs 6.7;
  `resample_poly` 160/147 24 vs 10.6; `welch` 49 vs 75; convolution
  100k ⊗ 1k by FFT 2.0 vs 1.4 (`fftconvolve`; `oaconvolve` 0.86), direct
  54 vs 17 (`np.convolve`).
- **Convolution methods.** The FFT method switches to overlap-add, as
  SciPy's `oaconvolve` does, once the output is more than twice a block
  of `next_fast_len(8·m)` samples for an m-sample kernel: small
  transforms, one cheap plan, the kernel's spectrum computed once. The
  direct method computes each output as one dot product with four
  partial sums, as NumPy's `dot` does, at about 0.5 ns per multiply-add
  against NumPy's 0.17 (its SIMD). `.Auto` picks direct when
  n·m < 25·(n + m) + 9000, which chose the faster method at every
  size measured, from 200 × 16 to 100 000 × 256.
- **Not built:** elliptic design and the order-selection helpers
  (`ellip`, `buttord`, ...), `remez` and `firwin2`, `iirnotch` and
  `iirpeak` (the cookbook covers both), STFT, spectrogram, `csd` and
  `coherence`, a public `oaconvolve` (the FFT method uses overlap-add
  itself), `decimate`, `savgol_filter`, `medfilt`,
  `find_peaks`, waveforms, and loudness (BS.1770), which belongs with
  the media libraries.

### `random`: what was built

Research: [research/random.md](research/random.md).

```
SeedSequence: new, from_seeds, from_words, generate_state, generate_state64, spawn
BitGenerator (trait): next_u64, next_u32, from_sequence, spawn_sequences
Pcg64, Pcg64Dxsm: from_seed, new, state, advance, jumped
Generator[B < BitGenerator], default_rng: random, random_f32, uniform,
  integers, bytes, spawn
  random_array, uniform_array, integers_array, standard_normal_array,
  normal_array, standard_exponential_array, exponential_array
  normal, standard_normal, exponential, standard_exponential, gamma,
  standard_gamma, beta, chisquare, noncentral_chisquare, f, noncentral_f,
  standard_t, standard_cauchy, lognormal, laplace, logistic, gumbel,
  weibull, pareto, power, rayleigh, wald, vonmises, triangular
  poisson, binomial, negative_binomial, geometric, hypergeometric, zipf,
  logseries
  multinomial, dirichlet, multivariate_normal
  shuffle, permutation, choice, choice_weighted
```

- **NumPy's numbers, from the same seed.** The seeding, both bit
  generators and every sampler are ports of NumPy 2.5.5's C, tables
  included (generated from NumPy's sources by
  `reference/random_tables.py`). Integer results equal NumPy's; floats
  agree to 4 ulps, except von Mises, where `acos` near ±1 turns a
  one-ulp `cos` difference into 1e-14.
- **NumPy's own arm64 build rounds differently.** Its wheel fuses
  `n*r + r` in BTPE into an FMA, which moves the binomial's mode for
  some (n, p). hd follows the C source, one rounding per operation. The
  fixture script checks those rows against a Python port of that source
  and records where NumPy's build differs (2 of 20 multinomial rows).
- **State is a value.** No globals and no effects: copy a generator to
  replay it, `spawn` for independent children (NumPy's spawn tree).
  `Generator` is generic over its bit generator, so draws dispatch
  statically.
- **`size=` is an `*_array` method.** NumPy's
  `rng.normal(loc, scale, size=(2, 3))` is
  `rng.normal_array([2, 3], &loc, &scale)`: `size` comes first and is a
  shape (`[]` is one 0-d draw), the parameters are array-like (an
  `Array`, a list or a number) and must broadcast to `size`, as NumPy
  raises otherwise. Element k, in row-major order, is the scalar draw
  with the parameters at k, so the call draws exactly what those scalar
  calls draw and leaves the stream where they leave it (checked against
  NumPy 2.5.5 for 0- to 3-axis sizes, a row of means over a matrix of
  scales, and sizes with a 0, which draw nothing). The forms:
  `random_array`, `standard_normal_array` and
  `standard_exponential_array` (size only), `uniform_array(size, low,
  high)`, `normal_array(size, loc, scale)`, `exponential_array(size,
  scale)`, and `integers_array(size, low, high, endpoint)`.
  - `size` is required. NumPy's `size=None` with array parameters means
    their broadcast shape; hd has no defaulted parameter before required
    ones, so write `broadcast_shape(&loc.shape(), &scale.shape())`.
  - `integers_array` takes number bounds; array bounds are not built.
    NumPy's int64 path for them draws, per element, what the scalar
    `integers` draws (checked on 300 broadcast cases across the 32/64-bit
    switch, buffered half included), so an `ArrayLike[i64]` form would be
    the same loop.
  - Other distributions build the list with a comprehension and
    `Array::from_list`.
- **Arrays in, arrays out.** Every array input is array-like (`&X` with
  `X < ArrayLike[f64]`, converted once on entry), so
  `rng.dirichlet(&[1.0, 2.0])` works. `multinomial(n, pvals)` and
  `dirichlet(alpha)` take one axis and return one;
  `multivariate_normal` takes `mean` of one axis and `cov` of two and
  returns one axis; `choice_weighted` takes `p` of one axis. Any layout:
  a strided view draws what its contiguous copy draws. `shuffle` takes
  `&mut Array[T]` and permutes along the first axis as NumPy's does, so
  the rows of a matrix move as wholes; it draws what `permutation` of
  the row count draws, and nothing for an empty array. `permutation`
  and `choice` return `Array[usize]`: NumPy's int64 there is its index
  type, and hd's is `usize`, as `ndarray`'s `argmax` returns.
- **Key material stays `List`.** `SeedSequence`'s words (`from_seeds`,
  `from_words`, `spawn_key`, `generate_state`, `generate_state64`),
  `spawn`'s generators and `bytes` are seeds and raw bytes, not data to
  compute with, so the `Array` rule does not cover them.
- **Tests:** NumPy fixtures for seeding, both bit generators (including
  advance and jumped), each distribution over its algorithm's branches
  (BTPE, PTRS, HRUA, the gamma and beta paths), and the multivariate and
  permutation methods; shaped draws with broadcast parameters, bit for
  bit, stream position included. Properties check jump-ahead against
  stepping, integer bounds at the 32/64-bit switch, distinctness without
  replacement, `shuffle` on matrices and transposed views against
  `permutation`, every shaped draw against its scalar draws (and a row
  of parameters over a matrix against element-wise draws), strided
  weights against their contiguous copies, and 27 sample means within
  five standard errors.
- **Speed** (ms per 1M draws, hd release vs NumPy 2.5.5): raw PCG64
  4.9 vs 4.0; `random` 6.2 vs 3.9; `standard_normal` 14.2 vs 4.4;
  `standard_exponential` 8.6 vs 4.5; gamma(2.5) 34 vs 11; `integers`
  19.8 vs 2.1; poisson(30) 80 vs 34; binomial 59 vs 28. NumPy fills a
  buffer in one C loop; hd pays a call per draw. Two hd costs dominate:
  the emulated 64×64 high multiply, 5.0 ns of a 5.3 ns draw
  ([hd-lang#3023](https://github.com/HerringtonDarkholme/hd-lang/issues/3023)),
  and `require`, which allocates its closure even in release builds
  ([hd-lang#3022](https://github.com/HerringtonDarkholme/hd-lang/issues/3022))
  and is 14 of `integers`' 19.8 ns.
- **Not built:** the legacy `RandomState` and MT19937, Philox and
  SFC64, `multivariate_hypergeometric`, `permuted`, the `out=` and
  `dtype=` variants, f32 ziggurats, `integers` with array bounds, and
  `size=` forms of the other distributions.

### `stats`: what was built

Research: [research/stats.md](research/stats.md).

```
Continuous (trait): pdf, logpdf, cdf, sf, logcdf, logsf, ppf, isf, mean,
  var, std, median, entropy, interval, sample
  Normal, Uniform, Exponential, Gamma, ChiSquared, Beta, StudentT,
  FisherF, LogNormal, Cauchy, Laplace, Logistic, Gumbel, Weibull,
  Pareto, Rayleigh
Discrete (trait): pmf, logpmf, cdf, sf, logcdf, logsf, ppf, isf,
  support, mean, var, std, median, sample
  Bernoulli, Binomial, Poisson, Geometric, NegativeBinomial,
  Hypergeometric, DiscreteUniform
sum, mean, var, std, sem, moment, skew, kurtosis, gmean, hmean,
  variation, zscore, trim_mean, mode, sorted, cov, describe
quantile, quantiles, quantile_sorted, median, iqr (QuantileMethod: NumPy's nine)
mean_axis, var_axis, std_axis, median_axis, quantile_axis
rankdata (RankMethod)
ttest_1samp, ttest_ind, ttest_rel (+ confidence_interval)
pearsonr, spearmanr, kendalltau, linregress
chisquare, chisquare_expected, chi2_contingency, fisher_exact, binomtest
mannwhitneyu, wilcoxon, kruskal, f_oneway, levene, bartlett
skewtest, kurtosistest, normaltest
```

- **Natural parameters, not loc/scale.** `Gamma::new(shape, scale)`,
  `StudentT::new(df)`: each family takes the parameters its literature
  uses, and constructors `require` valid ones. SciPy's `loc`/`scale` on
  everything is a wrapper a caller can write.
- **Every tail is computed as a tail.** `sf` never returns `1 - cdf`,
  and `logcdf`/`logsf` take the log of whichever tail is small. Normal
  tails reach Φ(−38) at full relative accuracy, and `logsf(100)` is
  exact where `sf` has underflowed.
- **Densities by Loader's saddle point.** Gamma, beta, t, F, binomial,
  Poisson, negative binomial and hypergeometric densities follow R's
  nmath (`dbinom_raw`, `dpois_raw`), so they keep relative accuracy at
  large counts. The same terms, moved into `special`, now give
  `betainc` its front factor for a + b ≥ 30. That cut the binomial tail
  error at n = 1e5 from 1.6e-11 to 8e-14; SciPy's is 2.6e-12 there.
- **Discrete quantiles** are the smallest k with cdf(k) ≥ p, found by a
  normal guess, doubling and bisection. `ppf(0)` is one below the
  support, and `ppf(1)` is its top (`i64` max when unbounded, where
  SciPy says ∞). An invalid p is a contract failure, because an integer
  has no NaN.
- **On `Array`s.** A reduction takes any shape and layout and reduces
  every element (SciPy's `axis=None`). `zscore` keeps the shape;
  `rankdata` and `sorted` flatten, as SciPy's and NumPy's do with
  `axis=None`. `mean_axis`, `var_axis`, `std_axis`, `median_axis` and
  `quantile_axis` drop the axis (SciPy's `axis=k`): the mean and
  variance through `ndarray`'s `sum_axis`, the median and quantiles by
  running the scalar reduction on every lane. Tests
  take one-axis samples (a contract failure otherwise, since SciPy
  would test along an axis), groups as `List[Array]`, and
  `chi2_contingency` a two-axis table; `Contingency.expected` is an
  `Array` of the table's shape. Distributions keep scalar methods.
- **Descriptive statistics are NumPy's, bit for bit.** `sum` is
  `ndarray`'s `Array.sum`, NumPy's pairwise summation (blocks of 128,
  eight accumulators); `mean` and `var` sum through it, and the axis
  forms through `sum_axis`. Like NumPy's, both add in memory order: a
  transposed view sums its buffer as it lies, so `mean(&a.transpose())`
  equals `mean(&a)` bit for bit, not the mean of the transposed copy.
  Along an axis other than the innermost, whole rows are added in
  order, and length-1 axes are dropped first, as NumPy does. Fixtures
  check `mean_axis`, `var_axis` and `std_axis` against NumPy 2.5.5 bit
  for bit on 2- and 3-axis arrays, transposed views included. Order-free
  results (`median`, `quantile`, `rankdata`) don't depend on the
  layout. `quantile` reproduces NumPy's nine methods, including its
  special case for `linear`. A single quantile selects in O(n) rather
  than sorting. NaN propagates; `mode` counts NaN as one more value, as
  SciPy does.
- **Tests follow SciPy 1.18's definitions**, read from its source:
  - the `auto` rules for choosing exact or asymptotic p-values;
  - the two-sided minimum-likelihood sums for `binomtest` (relative
    tolerance 1e-7) and `fisher_exact` (1e-14);
  - Wilcoxon's exact and sign-flip permutation nulls;
  - Kendall's exact recurrence and tie-corrected variance.

  `Method` is binding when given, and the result reports which method
  ran.
- **Accuracy.** Distributions are checked against 50-digit mpmath
  values: closed forms, or quantiles found by bisection. That covers 16
  continuous families (42 parameter sets) from 1e-300 tails to
  1 − 1e-10, and 7 discrete families (14 sets). Values are within 1e-13
  and quantiles within 1e-12, with two exceptions at 2e-13:
  - t(1e4), where SciPy's 2.7e-14 is better;
  - binomial(1e5), where SciPy's 1e-12 is worse.

  Statistics match SciPy to 1e-13 and p-values to 1e-12. Properties
  check the exact Mann–Whitney, Wilcoxon and Kendall nulls against
  brute-force enumeration. They also check quantile and tail identities
  across all families, and that selection and sorting give the same
  quantile.
- **Bugs fixed along the way.** In `stats`:
  - `kendalltau` split ties containing −0.0;
  - `chi2_contingency` overflowed on a one-row table;
  - Student's t returned 0 or ∞ past |t| = 1e154.

  In `special`:
  - `gammainccinv(150, 1e-300)` was 6% high;
  - `betaincinv(30, 3, 1e-300)` stalled where the density underflows;
  - `betaincinv(5000, ½, 2e-300)` crawled.

  The inverses now start below the root in the far tails and run Newton
  in log space. `ndtri` is now Wichura's AS241, with no iteration.
- **Speed** (ms, hd release vs SciPy 1.18.1 / NumPy 2.5.5):

  | Benchmark | hd | SciPy / NumPy |
  |---|---|---|
  | normal ppf ×1M | 8.9 | 14.5 |
  | normal cdf ×1M | 104 | 14.5 |
  | t cdf ×1M | 189 | 131 |
  | gamma ppf ×100k | 72 | 33 |
  | var 1M | 1.2 | 0.5 |
  | median 1M | 9.2 | 7.1 |
  | rankdata 1M | 235 | 114 |
  | ttest_ind 2×1M | 3.4 | 3.6 |
  | mannwhitneyu 2×1M | 532 | 261 |
  | kendalltau 1M | 745 | 227 |

  The normal cdf runs `erfc`'s continued fraction, where SciPy uses
  rational approximations. The rank tests are bound by sorting: hd's
  stable sort takes 2× NumPy's
  ([hd-lang#3030](https://github.com/HerringtonDarkholme/hd-lang/issues/3030)).
- **Not built:** Kolmogorov–Smirnov and its distributions, Shapiro–Wilk,
  Anderson–Darling, `fit`, `nan_policy`, multivariate distributions,
  axis arguments (statistics take 1-d lists), weighted statistics,
  bootstrap and general permutation tests.

### `frame`: what was built

Research: [research/frame.md](research/frame.md).

```
Column[T]   values + validity flags; get, present, take, filter, slice,
            append, gather (−1 = missing), map, zip_with, shift,
            fill_null/forward/backward, sort, arg_sort, ranks, unique,
            n_unique, equals; sum, mean, median, quantile, var, std, min,
            max, count, first, last; rolling_{sum,mean,min,max,var,std},
            cum_{sum,min,max}, diff
Element     i64, f64, string, bool    Numeric: i64, f64
Series      a name and Data (Int | Float | Str | Bool)
DataFrame   new, column, get::[T], with_column, select, drop, rename,
            filter, take, gather, slice, head, tail, sort (multi-key),
            unique, vstack, hstack, equals, group_by, join, pivot,
            unpivot, to_csv, to_json, to_table (and Display)
GroupBy     agg([Agg::sum("v"), Agg::mean("v").alias("m"), Agg::len(), ...])
Agg         sum mean median min max std var count len first last
            n_unique null_count
JoinHow     Inner Left Full Semi Anti; nulls_equal, coalesce, suffix
read_csv, write_csv, read_json, write_json, format_float
```

Decisions:

- **Missing is a flag, not a value.** A `Column[i64]` with gaps stays
  `i64`. NaN is an ordinary float that sorts above every number, and
  −0 equals 0 in sorting, grouping and `unique`. Both follow Polars.
- **Four element types behind one enum.** `Data` is a plain enum, so
  every column operation is a `match` with no `*dyn`. Typed code gets
  its column back with `df.get::[f64]("x")`, which checks the type.
  Integer literals default to `i32`, so a literal column is written
  `Column::new([1i64, 2])`.
- **Polars' semantics, as measured.** Reductions skip missing values;
  sums of nothing are 0, other reductions of nothing are missing.
  `max` passes over NaN, while `median` counts it as the largest value.
  Rolling windows need `min_samples` present values. Sorts put missing
  values first unless `nulls_last`.
- **Orders are promises.** Sorts are stable. Groups, `unique`, pivot
  rows and pivot columns come in order of first appearance. Joins
  follow the left frame, then each row's matches in right order. In
  Polars these orders need `maintain_order`; here they're always on.
- **One factorizer.** Group-by, joins, `unique` and `pivot` all turn key
  columns into dense codes in order of first appearance. Codes come
  from a hash map per column, and are combined pairwise across columns.
  Joins bucket the right frame's rows by code with a counting sort.
- **Sorting** uses integer keys for numbers and booleans. A float's bits
  are flipped into an order-preserving integer, and columns longer than
  512 rows go through a stable 16-bit radix sort. Text sorts by
  comparison.
- **Text at the edge, no effects.** CSV and JSON read from and write to
  strings; the caller does the file I/O. CSV types are inferred from
  every field, not the first 100 rows as in Polars. Floats are written
  as Polars writes them: the shortest round-trip digits, with an
  exponent outside 1e-5 ≤ |x| < 1e16.
- **Eager only.** There's no lazy query plan or expression language.
  Columns are combined with `map` and `zip_with` on typed columns.

Accuracy: every operation is checked against Polars 2.2.0
(reference/frame_fixtures.py):
- 81 whole-column reductions;
- 8 sorts and 6 group-bys of 26 reductions;
- 24 joins (single and double keys, every `how`, `nulls_equal` and
  `coalesce`);
- 21 pivots and 3 unpivots;
- 72 window results;
- `unique`, CSV reading and writing, JSON reading and writing;
- float text for 32 boundary values.

Names, types and missing values must match exactly, floats to 1e-12.
The test frames include missing values, NaN, ±∞, −0, duplicate keys,
quotes, separators and line breaks in text. Property tests check:
- sorts are stable permutations;
- inner and left joins equal a nested loop;
- group counts and sums equal per-key loops;
- radix and comparison sorts agree on 513–3000 rows with extreme keys;
- CSV and JSON read back what they write.

All 18 mutations tried were caught. Two of them were only caught after
adding fixtures for a leading NaN in running extremes and for `+3` in
CSV inference.

Speed (ms, hd release on one thread vs Polars 2.2.0 on 14 cores; 1M
rows):

| Benchmark | hd | Polars |
|---|---|---|
| group-by int key, sum + mean | 13.8 | 6.4 |
| group-by text key, sum | 17.0 | 8.3 |
| sort by f64 | 65 | 21 |
| inner join with 1k-row table | 29 | 3.3 |
| filter | 18.8 | 0.8 |
| write CSV (2 columns) | 113 | 11.5 |
| read CSV (2 columns) | 237 | 17 |

The first versions of sort, write_csv and read_csv took 520, 436 and
802 ms. They sorted through rank lists with comparison closures,
formatted cell by cell, and parsed text as a list of characters.

hd problems found while building it:
- `hd fmt` turned a keyword-argument closure into code that no longer
  parses ([hd-lang#3032](https://github.com/HerringtonDarkholme/hd-lang/issues/3032)).
- Release builds crashed the compiler on closures in two match arms of
  a generic method
  ([hd-lang#3033](https://github.com/HerringtonDarkholme/hd-lang/issues/3033)).
  The sort helpers are free functions as a workaround.

Not built:
- dates and times, categoricals, nested types (lists, structs);
- lazy queries;
- cross and as-of joins;
- window functions over groups (`over`);
- string functions beyond `map`;
- Parquet and Arrow IPC;
- `@derive` row mapping;
- multithreading.

### `interpolate`: what was built

Research: [research/interpolate.md](research/interpolate.md). Signatures
are in `interpolate/src/interp.hd`.

```
interp(x, xp, fp, left=.None, right=.None, period=.None) -> List[f64]
remainder(a, b)                    NumPy's floor modulo, used by period
```

- **NumPy's loop, transcribed.** It uses the same search with a guess,
  the same exact-hit and last-point shortcuts, the same retry from the
  right end when the result is NaN, and the same `period` setup. So
  clamping, `left`/`right`, repeated `xp` (the last `fp` wins), and
  infinite `xp` or `fp` give NumPy's bits. 58 fixture cases (8,455
  results) check them bit for bit. Property tests check that `interp`
  gives `fp` at each `xp` (the last at a repeat), clamps outside, stays
  between neighbouring `fp` inside, and gives each point the same answer
  alone as in a list. With integer data they also check that `period`
  repeats exactly. One quirk is kept: with a single `xp`, a NaN `x`
  gives `fp[0]`, as in NumPy.
- **The bits are arm64 NumPy's.** NumPy's arm64 wheels fuse the final
  `slope·(x − xp) + fp` into one `fma`; the x86-64 wheels don't, and
  differ from arm64 in about 15% of results, by 1 ulp. hd uses
  `mul_add`, so it matches arm64. The unfused version matched x86-64
  NumPy (under Rosetta) on all 8,455.
- **Plain lists, f64.** `interp` takes `&List[f64]`, like the other
  kernels, so it needs no `ndarray`. NumPy computes in float64 too.
- **Not built:** everything in `scipy.interpolate`: `interp1d` and its
  kinds, cubic splines, PCHIP, Akima, B-splines (`make_interp_spline`,
  `splrep`), smoothing splines, `RegularGridInterpolator`, scattered n-D
  (`griddata`, RBF). Complex `fp` is also missing.

### `ndimage`: what was built

Research: [research/ndimage.md](research/ndimage.md). Signatures are in
`ndimage/src/label.hd`, `ndimage/src/objects.hd` and
`ndimage/src/measure.hd`.

```
label(input: &Array[bool], structure=.None) -> (Array[i32], usize)
generate_binary_structure(rank, connectivity) -> Array[bool]
find_objects(labels: &Array[i32], max_label=0) -> List[List[Range[usize]]?]
Regions: All | Label(i32) | Labels(Array[i32])       SciPy's index argument
count(input: &Array[f64], labels: &Array[i32], index=&.All) -> Array[usize]
sum, mean, minimum, maximum(input, labels, index=&.All) -> Array[f64]
```

- **SciPy's numbers.** Components are numbered in the order of their
  first element in row-major order, which is how SciPy's numbers come
  out. `structure` must be 3 wide along each axis and symmetric, as in
  SciPy. Union-find keeps each component's first element as its root.
  157 fixture cases check the labels: ranks 1 to 4, every connectivity,
  other structures, and empty arrays. A property test compares `label`
  with a flood fill run in row-major order on random masks at random
  connectivity. Another compares the measurements with direct loops,
  including labels spread far apart, which take the map path. Others
  check that transposed input, labels and index give their contiguous
  copies' bits, and that a 2-D index gives a 2-D result whose elements
  are each label measured alone.
- **`index` changes the arithmetic, as in SciPy.** `.Labels` sums one
  element at a time from +0 (SciPy's `bincount`). A single label or
  `.All` sums pairwise (NumPy's `sum`). An absent label gives 0 for
  `sum`, `minimum` and `maximum` and NaN for `mean`. For `.Labels`, NaN
  sorts last, so `minimum` is NaN only when a whole region is NaN. With
  one label, any NaN gives NaN, and an empty region is a `require`
  failure where SciPy raises. The fixtures check every measurement bit
  for bit.
- **Results are `Array`s shaped like the index.** `.Labels(a)` gives
  one result per element of `a`, in `a`'s shape, as SciPy 1.18.1 does
  for an array index: `mean(img, lbl, index=np.array([[1, 2], [3, 4]]))`
  is (2, 2). A 0-d `a` (`Array::scalar(l)`) gives a 0-d result with the
  list path's arithmetic, as SciPy's `minimum` and `maximum` do; SciPy's
  `sum_labels` and `mean` raise `TypeError` there. `.All` and `.Label`
  give a one-element 1-D array where SciPy returns a scalar, so every
  measurement has one return type and `r[0]` reads it; there is no
  scalar twin. Input, labels and index may have any layout: kernels
  read `to_standard()`'s borrowed `as_list()`, so a transposed view
  gives its contiguous copy's bits.
- **`count`** is not in SciPy. It is the divisor of `mean`, equal to
  `sum_labels(ones_like(input), labels, index)`. It is `Array[usize]`:
  SciPy counts with `bincount`, whose `intp` is NumPy's index type, and
  `usize` is hd's (`len`, `argmax`). `sum_labels` of ones would be
  float64, but a count is a whole number.
- **`find_objects` returns a list,** not an `Array`: SciPy returns a
  Python list of slice tuples, and a box is ranges, not numbers. Each
  box is one `Range[usize]` per axis, `.None` for an absent label, and
  `image.crop(&box)` cuts it out.
- **`Regions`, not `Index`,** so the type isn't confused with std's
  `Index` trait. Variants are written `Regions.All` or, where the type is
  known, `.All`.
- **Not built:** filters (convolve, correlate, Gaussian, uniform, median,
  rank, Sobel, Laplace), morphology (binary and grey erosion, dilation,
  opening, closing, fill holes, distance transforms), geometric
  transforms (shift, zoom, rotate, affine, `map_coordinates`, spline
  filters), and the other measurements: variance, standard deviation,
  median, extrema positions, center of mass, `histogram`,
  `labeled_comprehension`, watershed. Also missing: labels of other
  integer types, `labels` broadcasting against `input`, and an
  `output` argument.

## Principles

**One API per job.** Python has three FFT modules (`numpy.fft`,
`scipy.fftpack` with an incompatible real format, `scipy.fft`) and spent
fifteen years steering users between them. There is one `fft` package and
`signal` builds on it; nothing re-implements a "basic" version.

**One array type.** Numbers cross package boundaries as `ndarray`'s
`Array[T]`; no package has its own container for them (`linalg`'s
`Matrix` is gone). Inside a package, a kernel loops over the array's
contiguous buffer, as NumPy's C loops do.

**Generic over `f32` and `f64`.** Bound on `Real`. NumPy 2.0 had to add native
float32 computation after years of silently upcasting.

**Plans for anything with setup cost.** FFT plans, filter state, resamplers
and convolvers are built once, then run without allocating. Repeated work
writes into a caller's `&mut Array` with caller scratch; a returning
convenience function wraps it.

**Contract violations are preconditions.** A wrong buffer length or scratch
size is a caller bug: `require`, not a `Result`.

**No effects in computation.** Every kernel is pure and runs unchanged on
Wasmtime, Node and in the browser. The only I/O is `frame` reading and
writing files, and it lives in one `io` module over pure parsers, so CSV
from a string needs no capability.

## Arrays everywhere

Adopted on 2026-12-11, replacing list-based APIs in every package; each
package's next release (0.0.2) carries the change.

**The rules.**

1. **Numbers in, numbers out, as `Array`.** A public parameter or result
   that is a sequence of numbers is `&Array[T]` / `Array[T]`. This includes
   struct fields (`Ba.b`, `Zpk.poles`, `Svd.s`), tuple results
   (`welch` returns `(Array[f64], Array[f64])`) and matrices (two axes).
   Shapes, axes and `reps` stay `List[usize]`, as in `ndarray`; a scalar
   stays a scalar.
2. **n dimensions where NumPy has them.** A function SciPy runs along an
   axis takes `axis: usize? = .None`, where `.None` is the last axis
   (SciPy's `axis=-1`), and keeps every other axis: `lfilter` on a
   channels × samples array filters each channel. Where SciPy's default
   is another axis, the default follows it: `resample` and
   `resample_poly` take `axis: usize = 0`. Element-wise functions
   keep the input's shape (`interp`'s `x`). `special`'s functions take
   and return one number and apply to an array as `x.map(gamma)`;
   reductions follow `ndarray`'s `sum` / `sum_axis` pair (`logsumexp`,
   `logsumexp_axis`).
3. **Any layout.** A transposed or sliced view is a valid input and
   gives the same numbers as its contiguous copy. Kernels read
   `x.to_standard()` and borrow its `as_list()`, which costs nothing for
   a standard-layout array and copies once otherwise, and build results
   with `Array::from_list`.
4. **Writing in place goes through `&mut Array`.** Writing into an array
   held by one owner does not copy (copy-on-write copies only shared
   buffers; measured: 20 passes over a million elements in place, 22 ms).
5. **Inputs are array-like.** An input array parameter is `x: &X` with
   `X < ArrayLike[T]` (one type parameter per array, named after it:
   `xp: &Xp`), rebound once on entry as `x := &x.to_array()`, as NumPy
   calls `asarray`. So a list literal or a single number is accepted
   directly: `interp(&0.5, &xp, &fp)`, `solve(&a, &[1.0, 2.0])`,
   `logsumexp(&[1.0, 2.0])`, `Series::new(Basis.Power, [1.0, 2.0])`.
   A list is one axis (copied once into the array's buffer), a number
   is 0-d, and an `Array` passes through sharing its buffer. Outputs (`&mut Array`), `self` and results stay
   `Array`. To build an `Array` value, `[1.0, -0.5].into()` with
   `use dep.ndarray.{IntoArray}`, or `Array::from([...])` with
   `use std.convert.{From}` (hd's std has `From` but no `Into`, so
   `ndarray` supplies the `into` method itself). hd 0.0.11 infers a
   literal's element type from a concrete parameter but not through the
   trait bound: integer literals default to `usize`, and an empty
   literal has no type ([hd-lang#3052](https://github.com/HerringtonDarkholme/hd-lang/issues/3052)). So `ndimage`'s `labels: &Array[i32]` and
   `stats`' `mean_axis` / `median_axis` (called with
   `Array::from_list([], ...)`) stay `&Array`.
6. **Kernels can stay private list functions.** A loop that is easiest
   on a `List` lives as a private `fn …_list` inside its package; the
   public function converts once at the boundary. No public list twin.

**Not changed.** `frame`'s typed columns (`Column[T]` with a validity
mask) are their own design; joining them to `Array` is a later adapter.
`random`'s seed words (`SeedSequence`), `spawn` and `bytes` stay `List`:
they are key material, not data.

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
`uv run --no-project --with numpy --with scipy --with polars python bench/vs_numpy.py`.

| Work | NumPy / SciPy | hd, plain loop | hd, tuned | Result |
|---|---|---|---|---|
| `0.5x² + 2x + 1` | 8.9 ms (makes temporaries) | 12.8–17 ms (list comprehension); 8.5 ms (into a buffer) | 5.9 ms (`Simd[f64, 2]`) | hd wins by 1.5x when tuned |
| `sin(x)` | 20.5 ms (vectorized) | 32–39 ms (scalar) | — | NumPy 1.6–1.9x faster |
| sum | 1.5 ms (pairwise, unrolled) | 6.9–8 ms | 2.3–2.6 ms (4 SIMD accumulators) | NumPy 1.5–1.7x faster |
| one-pole IIR filter | 34.7 ms (`scipy.signal.lfilter`, C); 461 ms (pure Python) | 20–24 ms | — | hd 1.4–1.7x faster than SciPy, 20x faster than Python |
| 64-element op, 100 000 times | 82 ms (per-call overhead) | 6.4–6.8 ms | — | hd 12x faster |
| 256×256 matrix multiply | 0.09 ms (BLAS / Apple Accelerate) | 13–16 ms (naive triple loop) | — | NumPy about 150x faster |

FFT of complex f64, µs per transform: one call, input to a new output
(`process_into` for hd, `numpy.fft.fft` / `scipy.fft.fft`); and a batch of
1000 in one call (`process` on 1000 chunks, `fft(b, axis=1)`), which leaves
out Python's per-call cost.

| Transform | NumPy | SciPy | hd (`fft` plans) | Result |
|---|---|---|---|---|
| 1024 points, one call | 6.5 | 5.4 | 6.5 | level with NumPy, SciPy 1.2x faster |
| 1024 points, batch of 1000 | 2.7 | 2.8 | 5.6 | pocketfft 2x faster |
| 4096 points, one call | 22.7 (70 in a noisier run) | 18.3 | 31.0 | SciPy 1.7x faster |
| 4096 points, batch of 1000 | 17.2 | 13.2 | 30.5 | pocketfft 1.8–2.3x faster |
| real, 1024 samples | 4.8 | 4.3 | 4.3 | level |
| real, 4096 samples | 13.1 | 12.0 | 19.3 | pocketfft 1.5–1.6x faster |
| 4099 points (prime, Bluestein) | 155 | 85 | 180 | SciPy 2.1x faster |

The first version was 2–5x slower than these numbers. Its radix-4 pass wrote
outputs through a `&mut List` handed to an inlined helper, which leaves the
copy-on-write check, the length reload and the bounds checks inside the loop
([hd-lang#3018](https://github.com/HerringtonDarkholme/hd-lang/issues/3018)).
Returning the outputs and storing them in the loop gave 2.4x. What remains
is scalar complex arithmetic against pocketfft's vectorized kernels.

`ndarray` on 1000 × 1000 f64 (ms per call), then an FFT along each axis of
a 1000 × 1024 complex array: `fft(&z, axis)` against
`numpy.fft.fft(z, axis=k)` / `scipy.fft.fft`. Remeasured 2026-12-11 after
the move to `Array` everywhere, with both sides run back to back at load
5–6 from other work. Every hd row is within 10% of its list-era number;
the FFT rows went from 9.4 and 19.4 ms.

| Operation | NumPy | hd (`ndarray`) | Result |
|---|---|---|---|
| `a + b` | 0.24 | 1.40 | NumPy 5.8x faster |
| `a + row` (broadcast) | 0.40 | 2.03 | NumPy 5x faster |
| `a * 2.0` | 0.15 | 1.14 | NumPy 7.6x faster |
| `a.T + b` | 0.83 | 2.13 | NumPy 2.6x faster |
| `a.sum()` | 0.13 | 0.29 | NumPy 2.3x faster |
| sum along axis 0 / 1 | 0.14 / 0.13 | 0.74 / 0.28 | NumPy 5.2x / 2.1x faster |
| `a.T` copied | 0.55 | 0.92 | NumPy 1.7x faster |
| FFT along axis 1 | 3.0 (SciPy 2.9) | 8.1 | pocketfft 2.7x faster |
| FFT along axis 0 | 8.1 (SciPy 7.6) | 19.2 | pocketfft 2.4–2.5x faster |

`linalg` on a 200 × 200 f64 matrix, a 2-axis `Array` (ms per call,
remeasured 2026-12-11 as above). NumPy calls Apple Accelerate's LAPACK; the
times are the same with one thread.

| Operation | NumPy | hd (`linalg`) | Result |
|---|---|---|---|
| `a @ a` | 0.05 | 6.1 | BLAS 120x faster |
| `solve` | 0.12 | 3.3 | 28x |
| `inv` | 0.22 | 9.6 | 44x |
| `qr` | 0.58 | 9.5 | 16x |
| `eigh` (values and vectors) | 1.4 | 8.3 | 6x |
| `eigvals` | 1.9 | 10.3 | 5x |
| `svd` | 2.5 | 130 | 50x: Jacobi does several times LAPACK's flops |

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
- **ndarray:** element-wise operations run 4–8x slower than NumPy, at
  about 1 ns per element against NumPy's 0.15–0.35. The loops reload
  their inputs' headers and store the output length on every element
  ([hd-lang#3020](https://github.com/HerringtonDarkholme/hd-lang/issues/3020)),
  and wasm SIMD has two lanes. Reductions are 2–5x slower. In code that
  calls NumPy from Python per small array, hd wins, as the 64-element row
  shows. Small arrays pay a fixed cost per call instead: every `Array`
  carries its shape and strides as lists, and each small list costs
  about 15 ns to allocate, even one that never escapes
  ([hd-lang#3053](https://github.com/HerringtonDarkholme/hd-lang/issues/3053)).
  Against the earlier list-based code, that made a 4 × 4 `solve`
  194 → 419 ns and an 8-point FFT 0.8 → 1.5 µs; from about 1000
  elements up the two are level.
- **linalg:** hd runs about 0.8 ns per multiply-add, the same generic or
  hand-written for f64. That is 4–6x behind LAPACK on the iterative
  eigenvalue codes and 15–125x behind on the BLAS-3-shaped ones (matmul,
  inverse, LU). A faster SVD needs Golub–Kahan bidiagonalization. For
  real speed, the plan in "Build order" stands: bind a native LAPACK.
- **FFT:** per call, hd is level with NumPy at 1024 points, because NumPy
  pays Python's call overhead. Kernel against kernel, pocketfft is about 2x
  faster, from SIMD. In a loop of many small transforms driven from Python,
  hd wins, as in the 64-element row above.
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
  reference/         Python that writes test fixtures; never run by hd test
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
- Fixtures from NumPy and SciPy are committed under `tests/data/`, written
  by `reference/` (`fft` has them: norms, `irfft`, frequency axes). A test
  reads them with `FsRead` granted to `tests/data` in `[dev-capabilities]`
  only. Filter designs and outputs will follow the same way.
- A property test may draw at most 256 values per case. Past that,
  std.testing drops the case without a word and draws another
  ([hd-lang#3016](https://github.com/HerringtonDarkholme/hd-lang/issues/3016)).
  Long inputs draw a seed and expand it, as `fft/tests/props.hd` does.
- Every SIMD path equals its scalar path.

## Build order

1. `fft`, then `signal` (what the media libraries need first).
2. `special`, `linalg`, `poly`: what `signal`'s filter design and window functions lean on.
3. `ndarray`, `random`, `stats`, `frame`.
4. The rest on demand. LAPACK-grade decompositions, stiff ODE solvers, sparse direct solvers and computational geometry are decades of tuned native code: start with the simple, well-understood algorithms, and bind a native library through `@host` where hd can't compete.
