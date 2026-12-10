# num-hd design

Numeric libraries for hd: the role NumPy's numeric core plays in Python,
plus the parts of SciPy that people actually need, as small packages that
each stand alone.

Research behind it, with sources: [research/fft.md](research/fft.md) (how
rustfft, realfft, gonum, numpy/scipy and JS libraries design FFTs) and
[research/dsp.md](research/dsp.md) (filters, convolution, resampling,
loudness across the same ecosystems).

## Packages

```
complex ← fft ← signal
```

| Package | Owns | Modelled on | Status |
|---|---|---|---|
| `complex` | `Complex[T]`, `Real` | num-complex, Python/Go/Julia built-ins | done; meant to move into std (below) |
| `fft` | `Planner[T]`, `Fft[T]`, `RealFft[T]`, `Direction`, `Norm`, `next_fast_len`; later DCT/DST | rustfft 6, realfft, `scipy.fft` | reference DFT only |
| `signal` | filter design to SOS, `sosfilt`/`lfilter` with state, `convolve`/`fftconvolve` + streaming convolver, windows, resampling, STFT | `scipy.signal`, rubato, fft-convolver | empty |

Media libraries (audio, codecs, images) are a separate repository that
depends on these by version. Audio-specific processing, such as loudness
meters and processors over whole audio buffers, lives there, as thin
wrappers that run `signal` kernels per channel.

## Principles

**One API per job.** Python has three FFT modules (`numpy.fft`,
`scipy.fftpack` with an incompatible real format, `scipy.fft`) and spent
fifteen years steering users between them. There is one `fft` package and
`signal` builds on it; nothing re-implements a "basic" version.

**Plain buffers are the interchange format.** NumPy's real contribution is
the shared `ndarray`; hd has none. Every public function takes and returns
`List[T]` or `Span[T]`, plus explicit length, shape or stride where needed,
never a private container. A future n-dimensional array package can then
wrap these functions without copying.

**Generic over `f32` and `f64`.** Bound on `Real`. NumPy 2.0 had to add native
float32 computation after years of silently upcasting.

**Plans for anything with setup cost.** FFT plans, filter state, resamplers
and convolvers are built once, then run without allocating. Repeated work
writes into a caller's `&mut` buffer with caller scratch; a returning
convenience function wraps it.

**Contract violations are preconditions.** A wrong buffer length or scratch
size is a caller bug: `require`, not a `Result`.

**No effects.** Everything here is pure computation and runs unchanged on
Wasmtime, Node and in the browser.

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
  hd.toml            workspace: complex, fft, signal; bench excluded
  docs/              this file, research notes
  bench/             hd vs NumPy benchmarks; not a member
  reference/         (later) Python that writes test fixtures; never run by hd test
  complex/  fft/  signal/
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

## Beyond `signal`

Ported on demand, not up front, as separate packages:
special functions (gamma, erf, log-gamma), 1-D interpolation and splines,
descriptive statistics and a few distributions, scalar root finding and
minimization. LAPACK-grade linear algebra, sparse solvers, stiff ODE solvers,
linear programming and computational geometry are decades of tuned native
code; bind them through `@host` if ever needed rather than port them.

Most of SciPy assumes an n-dimensional array with broadcasting. Whether hd
should have one is a separate, larger decision; nothing above needs it.
