# FFT library design across Rust, Go, Python and JavaScript (API and architecture case studies)

Scope note: findings come from primary docs, READMEs and changelogs fetched on 2026-12-10. Versions seen: rustfft 6.4.1, realfft 3.5.1, gonum v0.17.0, go-dsp pseudo-version dated 2026-01-28, SciPy 1.18.0 docs, NumPy 2.x docs. Claims I could not confirm in a fetched source are in the Gaps sections.

## 1. Core abstraction: free function, plan object, planner cache, or trait? How are plans reused and shared across threads?

### Takeaway
There are three shapes. (a) Planner, then plan, then execute: FFTW, rustfft, realfft, pyFFTW.FFTW, KissFFT's `cfg`. (b) A per-length object that holds its own work arrays: gonum `NewFFT(n)`, fft.js `new FFT(size)`, webfft `new webfft(size)`. (c) Stateless free functions that cache plans internally: numpy.fft, scipy.fft, go-dsp. The plan object is the reusable core in every serious library. Free functions are a convenience layer on top. Thread sharing works when the plan is immutable during execution, with scratch passed in or allocated per call. Planning itself is the part that needs locking.

### Cited Findings
- **FFTW is where the planner idea comes from.** Plans are built under effort flags. `FFTW_ESTIMATE` plans quickly but gives slower transforms. `FFTW_MEASURE`, `FFTW_PATIENT` and `FFTW_EXHAUSTIVE` time candidate plans and can take a long time. — [FFTW: Words of Wisdom](https://www.fftw.org/fftw3_doc/Words-of-Wisdom_002dSaving-Plans.html)
- **FFTW "wisdom" persists planning results.** Docs: "Whenever you create a plan, the FFTW planner accumulates wisdom, which is information sufficient to reconstruct the plan." Wisdom is cumulative and lives in a global private structure. It is saved and loaded with `fftw_export_wisdom_to_filename` / `fftw_import_wisdom_from_filename` and cleared with `fftw_forget_wisdom`. Wisdom made under a given flag can be reused only by planners that are not more patient. For example, MEASURE wisdom serves ESTIMATE or MEASURE but not PATIENT. — [FFTW: Words of Wisdom](https://www.fftw.org/fftw3_doc/Words-of-Wisdom_002dSaving-Plans.html)
- **FFTW threading.** "the only thread-safe routine in FFTW is `fftw_execute`", plus its new-array variants. "The FFTW planner is intended to be called from a single thread." A plan can run in parallel on several threads because execute does not modify it. Each thread must use the new-array execute functions so it works on its own data. `fftw_make_planner_thread_safe` wraps every planner call in one global lock, and the docs say "Do not use … unless there is no other choice." — [FFTW: Thread safety](https://www.fftw.org/fftw3_doc/Thread-safety.html)
- **rustfft.** "The recommended way to use RustFFT is to create a FftPlanner instance and then call its plan_fft method." The planner returns `Arc<dyn Fft<T>>` trait objects, "allowing for FFT sizes that aren't known until runtime." — [docs.rs rustfft](https://docs.rs/rustfft/latest/rustfft/)
- **rustfft trait.** The definition is `pub trait Fft<T: FftNum>: Length + Direction + Sync + Send`, so every plan can be shared across threads. Execution takes `&self` and gets scratch from the caller or allocates it per call. — [docs.rs Fft trait](https://docs.rs/rustfft/latest/rustfft/trait.Fft.html)
- **rustfft 6.3 (17 Apr 2025) fixed "`FftPlanner` not being `Sync`".** Thread-safety of the planner cache was a late fix. — [RustFFT CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md)
- **realfft.** `RealFftPlanner` caches results, so "it is advisable to reuse the same planner" when making more than one FFT. — [docs.rs realfft](https://docs.rs/realfft/latest/realfft/)
- **The rustfft planner's history.** `FFTPlanner` arrived in 2.0.0 (May 2017). In 5.0 (Jan 2021) the planner constructor stopped taking a direction, and direction moved to `plan_fft(len, direction)`. Convenience methods `plan_fft_forward/inverse` were added. The guide says: "a single planner can be used to plan both forward and inverse FFTs." — [CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md), [UpgradeGuide4to5](https://github.com/ejmahler/RustFFT/blob/master/UpgradeGuide4to5.md)
- **gonum.** A per-length object holds its state. `NewFFT(n) *FFT` and `NewCmplxFFT(n) *CmplxFFT` provide `Coefficients(dst, seq)` (forward), `Sequence(dst, coeff)` (inverse), `Freq(i)`, `Len()` and `Reset(n)`. `Reset` reuses the object for a new length. The fetched doc page has no thread-safety statement. — [pkg.go.dev gonum fourier](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier)
- **go-dsp.** Uses free functions only: `FFT(x []complex128) []complex128`, `IFFT`, `FFTReal`, `IFFTReal`, `FFT2`, `FFTN`, `Convolve`. Two global knobs exist: `EnsureRadix2Factors(n)` ("used to precompute needed factors for known sizes… Generally should only be used for benchmarks") and `SetWorkerPoolSize(n)`. — [pkg.go.dev go-dsp/fft](https://pkg.go.dev/github.com/mjibson/go-dsp/fft)
- **KissFFT.** Uses a C plan-object pattern: `cfg = kiss_fft_alloc(nfft, is_inverse_fft, 0, 0)`, then `kiss_fft(cfg, in, out)`, then `kiss_fft_free(cfg)`. Direction is fixed when the cfg is allocated. "No static data is used. The core routines of kiss_fft are thread-safe." — [KissFFT README](https://github.com/mborgerding/kissfft)
- **scipy.fft.** Uses free functions (`fft(x, n, axis, norm, overwrite_x, workers, *, plan)`). The `plan` parameter is "Reserved for passing in a precomputed plan provided by downstream FFT vendors. It is currently not used in SciPy." It was added in 1.5.0. — [scipy.fft.fft](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html)
- **pyFFTW has two layers.** The low-level `pyfftw.FFTW` plan object is bound to arrays. The `pyfftw.interfaces` modules (`numpy_fft`, `scipy_fft`, `scipy_fftpack`, `dask_fft`) are drop-in replacements that each build an FFTW object per call. "There is therefore a potentially substantial overhead when a new plan needs to be created." An opt-in cache (`pyfftw.interfaces.cache.enable()`, off by default) keeps interim FFTW objects with a default keepalive of 0.1 s (`set_keepalive_time`). Even with the cache, "very small transforms may suffer a significant relative slow-down not present when accessing pyfftw.FFTW directly." Wisdom is exposed via `pyfftw.export_wisdom()` / `import_wisdom()`. — [pyFFTW interfaces](https://pyfftw.readthedocs.io/en/latest/source/pyfftw/interfaces/interfaces.html)
- **fft.js.** `new FFT(size)` precomputes tables for one power-of-two size. The object also owns its array helpers (`createComplexArray`, `toComplexArray`, `fromComplexArray`, `completeSpectrum`). — [fft.js README](https://github.com/indutny/fft.js)
- **webfft.** `new webfft(size)`, then `fft(input)`. `dispose()` is needed to "release Wasm memory", so resources are explicitly owned. — [WebFFT README](https://github.com/IQEngine/WebFFT)

### Inferences
- The layering that converges across ecosystems has three levels. At the bottom is an immutable, Send+Sync plan with an `execute(buffers…)` method. Above it sits a planner that caches plans by (length, direction, precision) and is internally synchronized. On top go optional one-shot convenience functions that use a global or per-thread planner. pyFFTW's measured overhead for its free-function layer shows why that layer should not be the only path.
- Making direction a parameter of `plan()`, not of the planner, lets one cache serve both directions. rustfft paid a breaking change (4→5) to get there.
- When a language has explicit resource disposal (Wasm memory in webfft, `kiss_fft_free`), the plan type must expose it. In a GC'd or RAII language this happens automatically.

### Gaps
- I found no explicit concurrency statement for gonum's `FFT`/`CmplxFFT` on the fetched page. Because they hold internal work arrays, they are probably not safe for concurrent use, but this is unverified.
- How scipy.fft/pocketfft caches plans internally (LRU size, keys) was not in the fetched docs.
- go-dsp's internal factor/Bluestein caches and locking are not documented on pkg.go.dev.

## 2. Generic numeric types (f32/f64) and the complex number type

### Takeaway
Rust uses a bound trait (`FftNum`, implemented for f32 and f64) with a shared ecosystem complex type (`num_complex::Complex<T>`). That shared type is part of rustfft's public API, so every num-complex major bump was a rustfft major bump. Go uses built-in `complex128`/`float64` only. KissFFT picks one scalar type at build time. NumPy computed only in double until 2.0. JS libraries use interleaved `Float32Array`/`Float64Array`/plain arrays and define no complex type.

### Cited Findings
- **rustfft.** `FftNum` is "a generic floating-point trait implemented for f32 and f64". Version 4.1.0 added a blanket `FftNum` impl. `num_complex` (0.4.x) and `num_traits` are re-exported. — [docs.rs rustfft](https://docs.rs/rustfft/latest/rustfft/), [CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md)
- **rustfft majors driven by num-complex.** 3.0.0 (num-complex 0.2), 4.0.0 (0.3) and 6.0.0 (0.4) were all breaking releases caused by the num-complex bump. The 6.0 entry says the bump is breaking because num-complex is part of RustFFT's public API, and that most users need no changes. — [RustFFT CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md)
- **gonum.** Signatures are fixed to `[]float64` and `[]complex128`, for example `Coefficients(dst []complex128, seq []float64) []complex128`. There is no f32 variant. — [pkg.go.dev gonum fourier](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier)
- **go-dsp.** Also `float64`/`complex128` only. — [pkg.go.dev go-dsp/fft](https://pkg.go.dev/github.com/mjibson/go-dsp/fft)
- **KissFFT.** "The core fft and most tools/ code can be compiled to use float, double, Q15 short or Q31 samples." The build option `KISSFFT_DATATYPE` is one of float, double, int16_t, int32_t or simd. All code in a program must share the same `kiss_fft_scalar`/`FIXED_POINT` definitions. — [KissFFT README](https://github.com/mborgerding/kissfft)
- **NumPy 2.0** highlights "Support for `float32` and `longdouble` in all `numpy.fft` functions." The routines "now do their calculations natively in float, double, or long double precision, depending on the input precision, instead of always calculating in double precision… less precise for single and more precise for long double" (gh-25536). — [NumPy 2.0.0 release notes](https://numpy.org/doc/2.0/release/2.0.0-notes.html). The current numpy.fft routines page still says "`numpy.fft` promotes `float32` and `complex64` arrays to `float64` and `complex128`… For an FFT implementation that does not promote input arrays, see `scipy.fftpack`." That contradicts the 2.0 release notes and looks like a stale paragraph. — [numpy.fft docs](https://numpy.org/doc/stable/reference/routines.fft.html)
- **NumPy 2.0 moved to the C++ pocketfft**, using only its 1D transforms. — [numpy PR #25711](https://github.com/numpy/numpy/pull/25711) (from search-result snippet; PR body not fetched)
- **scipy.fft** supports single, double and extended (long double) precision. Half-precision input becomes single, and non-float input becomes double. — [scipy.fft.fft](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html)
- **fft.js** has no complex type. `createComplexArray()` returns an array of length `size*2` laid out "[ real0, imaginary0, real1, imaginary1, ... ]". — [fft.js README](https://github.com/indutny/fft.js)
- **webfft** input is an "interleaved complex array (IQIQIQIQ...), so it's twice the size". — [WebFFT README](https://github.com/IQEngine/WebFFT)

### Inferences
- If the language's standard library has no complex type, defining one inside the FFT library binds every downstream DSP crate to the FFT library's versioning. rustfft's three num-complex-driven majors show the cost. Prefer a stdlib or tiny standalone `Complex<T>` with a guaranteed interleaved layout of re then im, which also allows zero-copy views over `[T]` buffers as used in JS and C.
- A numeric-trait bound (f32/f64) plus monomorphization gives one API for both precisions. Go's float64-only API and NumPy's double-only history were both later felt as limits. NumPy fixed this in 2.0.

### Gaps
- I did not verify that `num_complex::Complex<T>` is `#[repr(C)]` (layout guarantee) in this session.
- I found no source quantifying user complaints about gonum's lack of float32.

## 3. In-place vs out-of-place, scratch buffers, allocation policy, and length constraints

### Takeaway
rustfft's 5.0 API is the most explicit design. In-place `process` allocates scratch per call. Other entry points take caller-supplied scratch, and the plan reports the scratch length needed (`get_*_scratch_len`). Input-clobbering is documented per method, and an immutable-input variant came only in 6.4 (2025). Go uses the `dst` convention: nil means allocate, and dst may alias src. Python always allocates (plus `out=` in NumPy 2.0 and `overwrite_x` in SciPy). Length policy splits into "any length" (rustfft, scipy/numpy, gonum's FFT types, KissFFT mixed-radix, go-dsp via Bluestein) and "power of two only" (fft.js, webfft, AnalyserNode, gonum's Radix2/4 helpers).

### Cited Findings
- **rustfft methods.** `process(&self, buffer)` computes in place and "allocates a `Vec` for the scratch space". Use `process_with_scratch` to reuse that allocation. `process_with_scratch(buffer, scratch)`: "the contents of `scratch` should be considered garbage after calling." `process_outofplace_with_scratch(input: &mut, output, scratch)`: input and scratch are garbage afterward. `process_immutable_with_scratch(input: &[_], output, scratch)` leaves input unchanged. — [docs.rs Fft trait](https://docs.rs/rustfft/latest/rustfft/trait.Fft.html)
- **rustfft scratch sizes.** `get_inplace_scratch_len` is "usually `self.len()`", 0 for some small sizes, and larger for Bluestein sizes. `get_outofplace_scratch_len` is usually 0. `get_immutable_scratch_len` is between len and 2·len. All of these "may change between RustFFT versions". Undersized scratch panics. — [docs.rs Fft trait](https://docs.rs/rustfft/latest/rustfft/trait.Fft.html)
- **rustfft 6.4 (12 Jun 2025)** "Added `Fft::process_immutable_with_scratch` for out-of-place FFTs with immutable input". This shows a const-input path was missing for about four years after 5.0. — [CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md)
- **rustfft 2.0 (2017)**: "The API now takes the signal as mutable and uses it as scratch space." Clobbering inputs goes back a long way. — [CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md)
- **rustfft 4.x** had out-of-place `process(input, output)` plus `process_multi()`. 5.0 replaced these with in-place by default plus explicit scratch variants. — [UpgradeGuide4to5](https://github.com/ejmahler/RustFFT/blob/master/UpgradeGuide4to5.md)
- **realfft** provides `make_input_vec()` and `make_output_vec()` to allocate correctly sized buffers. — [docs.rs realfft](https://docs.rs/realfft/latest/realfft/)
- **gonum.** "If dst is nil, a new slice is allocated and returned." "It is safe to use the same slice for dst and seq." Wrong lengths panic: "If the length of seq is not t.Len(), Coefficients will panic." The free `CoefficientsRadix2` "does not allocate, requiring that FFT twiddle factors be calculated lazily". The docs say "If accuracy is needed, the FFT or CmplxFFT types should be used." Radix2 panics on non-power-of-2 input. `PadRadix2`/`TrimRadix2` helpers exist. — [pkg.go.dev gonum fourier](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier)
- **NumPy 2.0**: "all FFT routines have gained an `out` argument that can be used for in-place calculations" (gh-25536). — [NumPy 2.0.0 notes](https://numpy.org/doc/2.0/release/2.0.0-notes.html)
- **scipy.fft** `overwrite_x`: if True, `x` may be destroyed, and callers should not rely on its contents. For poorly factorizable sizes SciPy uses Bluestein's algorithm, so cost is never worse than O(n log n). `next_fast_len` gives a good padding size, and `prev_fast_len` exists too. — [scipy.fft.fft](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html), [scipy.fft reference](https://docs.scipy.org/doc/scipy/reference/fft.html)
- **pyFFTW interfaces** default `auto_align_input=True` and `auto_contiguous=True`, to "Correctly byte align the input array for optimal usage of vector instructions". `overwrite_input` defaults to False. — [pyFFTW interfaces](https://pyfftw.readthedocs.io/en/latest/source/pyfftw/interfaces/interfaces.html)
- **KissFFT** is "a time decimation, mixed-radix, out-of-place FFT" with "Optimized butterflies… for factors 2,3,4, and 5". It uses malloc/free by default, with a `KISSFFT_USE_ALLOCA=1` option. — [KissFFT README](https://github.com/mborgerding/kissfft)
- **fft.js**: "size MUST be a power of two and MUST be bigger than 1". `toComplexArray(input, storage)` takes an optional `storage` buffer, which is recommended for performance. — [fft.js README](https://github.com/indutny/fft.js)
- **webfft** size "must be power of 2". — [WebFFT README](https://github.com/IQEngine/WebFFT)

### Inferences
- A design for a young language could take rustfft's split with one addition: make the immutable-input path first-class from day one. The split is a convenience call that allocates, plus `*_with_scratch` variants and queryable scratch sizes. Go's "nil dst means allocate, else write into dst" is a lighter convention that maps well to optional out-parameters.
- Any-length support (via Bluestein, and Rader for primes) is now expected in general libraries. Power-of-two-only survives in minimal JS and platform APIs. Expose `next_fast_len` so callers can pad deliberately.
- Panicking on length mismatch is universal (rustfft, gonum). A typed-error alternative is possible, but no surveyed library uses one for length checks.

### Gaps
- realfft's docs page did not confirm whether `process` clobbers the input buffer as scratch. I recall it does, but this is unverified here.

## 4. Real-input transforms (r2c/c2r), output layout, and normalization

### Takeaway
The n/2+1 half-spectrum layout of complex bins (DC through Nyquist) is universal: numpy/scipy `rfft`, realfft, gonum `FFT`, KissFFT `kiss_fftr`, webfft `fftr`. fft.js is the outlier: it fills only the left half of a full-length interleaved array and offers `completeSpectrum`. On normalization, low-level libraries (FFTW, rustfft, realfft, KissFFT float, gonum) never scale. Python defaults to "backward" (1/n on the inverse) and since `norm=` lets callers choose backward, ortho or forward. c2r needs the original length `n`, because even and odd lengths both give n/2+1 bins.

### Cited Findings
- **NumPy rfft**: "`n` input points produce `n/2+1` complex output points." The inverse "for an output of `n` points uses `n/2+1` input points". The `hfft` family covers Hermitian time-domain input. Normalization: "backward" (default) leaves forward unscaled and scales the inverse by 1/n. "ortho" uses 1/√n both ways. "forward" is "exactly opposite to the default". "None is an alias of the default option 'backward' for backward compatibility." — [numpy.fft docs](https://numpy.org/doc/stable/reference/routines.fft.html)
- **scipy.fft `norm`** has the same three modes and was "Added in 1.6.0". — [scipy.fft.fft](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html)
- **SciPy tutorial.** Even and odd lengths can give identical `rfft` output (example N=4 vs N=5), so `irfft` needs the original length passed as `n`. — [SciPy FFT tutorial](https://docs.scipy.org/doc/scipy/tutorial/fft.html)
- **rustfft**: "RustFFT does not normalize outputs. Callers must manually normalize the results by scaling each element by `1/len().sqrt()`." Forward plus inverse can be merged into one `1/len()` scaling. Output is "ordered by ascending frequency, with the first element corresponding to frequency 0." — [docs.rs rustfft](https://docs.rs/rustfft/latest/rustfft/)
- **realfft** (wrapper over rustfft): `RealToComplex` maps N reals to N/2+1 complex values, and `ComplexToReal` goes back. There are separate Even/Odd impl structs. For even N it packs the signal into an N/2 complex FFT and post-processes, for "faster computations by using a complex FFT of half the length". It does not normalize, matching RustFFT. Errors come back as an `FftError` enum. 3.3.0 cleaned up "numerical noise in the zero imaginary components." — [docs.rs realfft](https://docs.rs/realfft/latest/realfft/)
- **gonum `FFT.Coefficients`** panics "if dst is not nil and the length of dst does not equal t.Len()/2+1". The complex transform is "unnormalized": a round trip multiplies by n. A DCT round trip multiplies by 2(n−1), and QuarterWaveFFT by 4n. — [pkg.go.dev gonum fourier](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier)
- **KissFFT** `kiss_fftr` returns nfft/2+1 bins and "only works for even length ffts". "For floating-point builds… neither direction is normalized". "Fixed-point builds scale internally in both directions to prevent overflow." — [KissFFT README](https://github.com/mborgerding/kissfft)
- **fft.js `realTransform(output, input)`** fills "the left half of the `output`". `completeSpectrum(spectrum)` mirrors conjugates into the right half. The README states the speedup as both "25% faster" and "about 40% faster". It does not state whether the inverse is normalized. — [fft.js README](https://github.com/indutny/fft.js)
- **webfft `fftr()`** returns complex output for positive frequencies only. — [WebFFT README](https://github.com/IQEngine/WebFFT)
- **go-dsp `IFFTReal(x []float64) []complex128`** is an inverse of real input that returns complex output, not a true c2r. — [pkg.go.dev go-dsp/fft](https://pkg.go.dev/github.com/mjibson/go-dsp/fft)

### Inferences
- Use a separate real-FFT plan type (realfft's RealToComplex/ComplexToReal, gonum's FFT vs CmplxFFT) with the output length in the type contract (n/2+1) and the logical length `n` stored in the plan. That design avoids SciPy's "pass n to irfft" problem.
- Normalization splits into two cultures. A new library should state in the API which one it follows: either an explicit `Norm` enum on the plan, or unnormalized plus a documented scale helper. Python's `norm=None` alias shows that changing the default later costs a compatibility shim.
- Validating Hermitian constraints (imaginary DC/Nyquist must be zero) in c2r is a design choice. realfft surfaces it through `FftError`. Most others silently ignore it.

### Gaps
- I did not confirm realfft's exact `FftError` variants (for example, an error for nonzero imaginary DC/Nyquist) from fetched docs.
- fft.js inverse scaling is not stated in its README.

## 5. Multi-dimensional transforms, batching, and strides

### Takeaway
Python handles ND and batching through ndarray `axes`/`s` arguments and runs batches in parallel with `workers=`. rustfft batches implicitly: any buffer whose length is a multiple of `len()` is processed chunk by chunk. rustfft has no strides and no ND API. Go offers `FFT2`/`FFTN` free functions (go-dsp) or nothing (gonum). KissFFT has `kiss_fftnd`. JS libraries are 1D only, apart from webfft's `fft2d`.

### Cited Findings
- **rustfft `process_with_scratch`** "Divides `buffer` into chunks of size `self.len()`, and computes a FFT on each chunk". It panics if `buffer.len() % self.len() > 0`. — [docs.rs Fft trait](https://docs.rs/rustfft/latest/rustfft/trait.Fft.html)
- **rustfft 4.x** had a separate `process_multi()`. In 5.0, "single and multi-FFT methods are merged". — [UpgradeGuide4to5](https://github.com/ejmahler/RustFFT/blob/master/UpgradeGuide4to5.md)
- **NumPy** signatures are `fft2(a, s, axes, norm, out)`, `fftn(…)` and `rfftn(…)`. NumPy 2.0 deprecated `s` without `axes` and `None` inside `s`, "in line with the array API standard". `s[i] == -1` now means "use the whole input along that axis" (gh-25495). — [numpy.fft docs](https://numpy.org/doc/stable/reference/routines.fft.html), [NumPy 2.0.0 notes](https://numpy.org/doc/2.0/release/2.0.0-notes.html)
- **scipy.fft `workers`** is the maximum number of parallel jobs. "If negative, the value wraps around from `os.cpu_count()`". Parallelism needs `x` to be at least 2-D, so parallelism is across batch rows. The `set_workers`/`get_workers` context manager sets the default. — [scipy.fft.fft](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html), [SciPy FFT tutorial](https://docs.scipy.org/doc/scipy/tutorial/fft.html)
- **scipy.fft** includes `fft2/fftn`, the `rfft*`, `hfft*` and `dct/dst(n)` families, and `fht`. — [scipy.fft reference](https://docs.scipy.org/doc/scipy/reference/fft.html)
- **go-dsp** has `FFT2(x [][]complex128)`, `FFT2Real`, and `FFTN(m *dsputils.Matrix)`. `SetWorkerPoolSize(n)` defaults to GOMAXPROCS workers. — [pkg.go.dev go-dsp/fft](https://pkg.go.dev/github.com/mjibson/go-dsp/fft)
- **gonum fourier** lists only 1D types (FFT, CmplxFFT, DCT, DST, QuarterWaveFFT). — [pkg.go.dev gonum fourier](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier)
- **KissFFT** has `kiss_fftnd` and tools for multi-dimensional FFTs. — [KissFFT README](https://github.com/mborgerding/kissfft)
- **webfft** has `fft2d()` taking an array of arrays. — [WebFFT README](https://github.com/IQEngine/WebFFT)

### Inferences
- A standalone library for a young language without an ndarray type can follow rustfft: contiguous batching by length-multiple, and no strides. ND can then be built on top as row passes plus a transpose. Strided or axis APIs belong to whatever array library exists later, which is how NumPy's array-API-driven `s`/`axes` cleanup shows that layer evolving separately.
- Thread-level parallelism over batches (scipy `workers`) is a natural extension once plans are Sync.

### Gaps
- No fetched source documented rustfft's internal multithreading, and I believe it has none. FFTW's guru/advanced interfaces for strided batching (`fftw_plan_many_dft`) were not fetched.

## 6. Convolution: in the FFT library or a DSP library?

### Takeaway
Mostly outside. SciPy keeps convolution in `scipy.signal`, and `scipy.fft` lists no convolve function. rustfft, realfft, gonum's fourier package, numpy.fft and fft.js expose none. The exceptions are the small all-in-one libraries: go-dsp's `fft.Convolve` and KissFFT's `tools/` fast-convolution FIR filter.

### Cited Findings
- **scipy.fft** exports transforms, shift/freq helpers, fast-length helpers, workers and backend control. It has no convolution routine. — [scipy.fft reference](https://docs.scipy.org/doc/scipy/reference/fft.html)
- **SciPy's FFT convolution** functions are `scipy.signal.fftconvolve` and `oaconvolve`, in `scipy.signal`. — [scipy.signal.fftconvolve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.fftconvolve.html) (URL from general knowledge, not fetched this session)
- **go-dsp/fft** has `Convolve(x, y []complex128)`, which "returns the convolution of x ∗ y". — [pkg.go.dev go-dsp/fft](https://pkg.go.dev/github.com/mjibson/go-dsp/fft)
- **KissFFT** `tools/` provides "fast convolution FIR filtering" alongside multi-dimensional and real FFTs. The core is thread-safe but "not all of the tools directory" is. — [KissFFT README](https://github.com/mborgerding/kissfft)
- **gonum fourier** API has no convolution. — [pkg.go.dev gonum fourier](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier)

### Inferences
- The cleaner split puts transforms plus helpers (freq, shift, next_fast_len) in the FFT library, and convolution, overlap-add/save, windows and spectrograms in a DSP library built on it. KissFFT's tools directory has weaker guarantees than its core, which supports keeping them separate.

### Gaps
- I did not fetch the scipy.signal fftconvolve/oaconvolve pages to quote them.

## 7. Performance strategy (SIMD dispatch, per-length algorithm choice) and its effect on the API

### Takeaway
Performance strategy shapes the API mainly through the planner. rustfft hides SIMD backends (AVX, SSE4.1, NEON, WASM SIMD) and algorithm choice (mixed radix, Good-Thomas, Rader, Bluestein, prime butterflies) behind `FftPlanner`. Bypassing the planner silently loses SIMD. FFTW and pyFFTW expose planning effort and wisdom. webfft benchmarks several sub-libraries at runtime and picks the fastest. Python hides everything and exposes only `next_fast_len` and `workers`.

### Cited Findings
- **rustfft planners.** `FftPlanner` auto-picks a backend. Explicit planners also exist: `FftPlannerAvx`, `FftPlannerSse` (needs SSE4.1), `FftPlannerNeon` (AArch64), `FftPlannerWasmSimd` and `FftPlannerScalar`. Cargo features `avx`, `sse` and `neon` are on by default. `wasm_simd` is off by default, and "target runtimes must support fixed-width SIMD, or execution traps". "Users should beware, however, that bypassing the planner will disable all AVX, SSE, Neon, and WASM SIMD optimizations." — [docs.rs rustfft](https://docs.rs/rustfft/latest/rustfft/)
- **rustfft speed by size.** Sizes of form 2^n·3^m are fastest. Sizes whose prime factors are all ≤11 are "also very fast". Large primes are noticeably slower. — [docs.rs rustfft](https://docs.rs/rustfft/latest/rustfft/)
- **rustfft algorithm and SIMD timeline.** 2.0 added Good-Thomas, Rader's and radix-2. 4.1 added Bluestein and prime butterflies up to 31. 5.0 added AVX ("5x–10x" via the planner) and a new architecture with fewer internal copies. 5.1 added SSE4.1 (2–3x vs scalar). 6.1 (Nov 2022) added NEON. 6.2 (Jan 2024) added WASM SIMD. 6.3 (Apr 2025) improved non-power-of-two performance. — [RustFFT CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md)
- **SciPy** is most efficient at powers of 2. For poorly factorizable n it uses Bluestein (never worse than O(n log n)). `next_fast_len`/`prev_fast_len` exist for padding. A real-input FFT path is used automatically, which roughly halves time. — [scipy.fft.fft](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html), [SciPy FFT tutorial](https://docs.scipy.org/doc/scipy/tutorial/fft.html)
- **FFTW** trades planning time for speed through ESTIMATE/MEASURE/PATIENT/EXHAUSTIVE flags, and wisdom persists the result. pyFFTW's interfaces default to `planner_effort='FFTW_ESTIMATE'` per the docs. That passage says both "The default is 'FFTW_MEASURE'" and "the default is to use 'FFTW_ESTIMATE'", so the doc is internally inconsistent. — [FFTW wisdom](https://www.fftw.org/fftw3_doc/Words-of-Wisdom_002dSaving-Plans.html), [pyFFTW interfaces](https://pyfftw.readthedocs.io/en/latest/source/pyfftw/interfaces/interfaces.html)
- **webfft** `profile()` will "benchmark them all and use the best one for future calls", with an optional argument for seconds to spend. It checks WebAssembly support on import to choose the candidate pool. — [WebFFT README](https://github.com/IQEngine/WebFFT)
- **fft.js** claims "the fastest JS Radix-4/Radix-2 FFT implementation". Its benchmark at size 4096 shows about 15,676 ops/s vs dsp.js at 7,905, with hardware unspecified. — [fft.js README](https://github.com/indutny/fft.js)
- **KissFFT** offers SIMD only as a compile-time datatype (`simd`, SSE). The README says it does not try to beat other libraries: "Sometimes simpler is better, even if it's not better." — [KissFFT README](https://github.com/mborgerding/kissfft)

### Inferences
- The planner pattern is what makes runtime CPU dispatch invisible. Returning a trait object or interface lets the planner pick the backend and algorithm per length. A young language should start with a scalar planner behind the same interface and add SIMD backends later without breaking the API. rustfft did exactly this over 5.0 → 6.2.
- rustfft's warning that direct algorithm construction drops SIMD suggests not making raw algorithm structs a primary public API, or making them backend-aware.
- Exposing planning effort (FFTW-style) only pays off with measured planning. Heuristic planners (rustfft, pocketfft) do not need it.

### Gaps
- No fetched source detailed pocketfft's internal algorithm selection or SIMD use within NumPy/SciPy.

## 8. Lessons, regrets, breaking changes, and common user complaints

### Takeaway
The documented churn falls into five groups. (1) rustfft 4→5 reshaped the core trait to in-place plus scratch, moved direction to plan time, and renamed acronyms. Its other majors were all forced by the shared complex type. (2) rustfft needed until 2025 to make the planner `Sync` and to add an immutable-input method. (3) NumPy 2.0 changed numerical precision semantics, added `out=`, moved to C++ pocketfft, and tightened ND argument rules for the array API. (4) Python split into numpy.fft (basic), scipy.fftpack (legacy) and scipy.fft (superset with backends). (5) Normalization conventions differ across every layer.

### Cited Findings
- **rustfft 5.0 upgrade guide.** The old `process(input, output)`/`process_multi` and boolean-direction constructors became `process(buffer)`, `process_with_scratch` and `process_outofplace_with_scratch`. Constructors now take an `FftDirection` enum, and `is_inverse()` became `fft_direction()`. `FFTplanner` was renamed `FftPlanner` "to follow the Rust API guidlines regarding acronyms". — [UpgradeGuide4to5](https://github.com/ejmahler/RustFFT/blob/master/UpgradeGuide4to5.md)
- **rustfft majors 3.0, 4.0 and 6.0** were caused by num-complex bumps. MSRV rose in 3.0 (1.26), 4.0 (1.31) and 6.2 (1.61). — [RustFFT CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md)
- **rustfft 6.3** fixed "`FftPlanner` not being `Sync`". 6.4 added `process_immutable_with_scratch`. 6.4.1 fixed u64 usage in Rader twiddle calculations. — [RustFFT CHANGELOG](https://github.com/ejmahler/RustFFT/blob/master/CHANGELOG.md)
- **rustfft scratch-length values** "may change between RustFFT versions", so callers must query them, not hard-code them. — [docs.rs Fft trait](https://docs.rs/rustfft/latest/rustfft/trait.Fft.html)
- **NumPy 2.0** computes natively in the input precision, so single precision is now less precise and long double more precise. All routines gained `out`. ND `s`/`axes` behaviour was deprecated or changed for the array API (gh-25495, gh-25536). The C++ pocketfft switch came in PR #25711. — [NumPy 2.0.0 notes](https://numpy.org/doc/2.0/release/2.0.0-notes.html), [numpy PR #25711](https://github.com/numpy/numpy/pull/25711)
- **NumPy docs** call `scipy.fft` "a more comprehensive superset of `numpy.fft`, which includes only a basic set of routines". The numpy page's stale "promotes float32" paragraph conflicts with the 2.0 notes. — [numpy.fft docs](https://numpy.org/doc/stable/reference/routines.fft.html)
- **SciPy backend system.** `set_backend(backend, coerce=False, only=False)` accepts "a `str`… {'scipy'}" or "an object that implements the uarray protocol". `skip_backend`, `set_global_backend` and `register_backend` complete it. The Notes say `set_backend` "is not in-scope for support of Python Array API Standard compatible backends other than NumPy". This pluggable-dispatch layer lets pyFFTW and others take over scipy.fft calls ("some third-party FFT libraries provide SciPy backends, which can be activated by utilizing set_backend"). — [scipy.fft.set_backend](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.set_backend.html), [SciPy FFT tutorial](https://docs.scipy.org/doc/scipy/tutorial/fft.html), [pyFFTW interfaces](https://pyfftw.readthedocs.io/en/latest/source/pyfftw/interfaces/interfaces.html)
- **Normalization varies by layer.** NumPy/SciPy default to 1/n on the inverse, and kept `None` as an alias "for backward compatibility". rustfft, realfft, KissFFT (float) and gonum leave scaling to the caller. gonum documents a different round-trip factor per transform (n, 2(n−1), 4n). KissFFT fixed-point scales in both directions. — [numpy.fft docs](https://numpy.org/doc/stable/reference/routines.fft.html), [docs.rs rustfft](https://docs.rs/rustfft/latest/rustfft/), [KissFFT README](https://github.com/mborgerding/kissfft), [gonum fourier](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier)
- **Doc-quality issues.** gonum: "NewDCT will panic is n is not greater than 1" (typo in source). go-dsp's `IFFTN` doc says "forward". rustfft's immutable method doc has a typo in its panic condition. pyFFTW contradicts itself on the default planner effort. fft.js states two different real-transform speedups. — [gonum fourier](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier), [go-dsp/fft](https://pkg.go.dev/github.com/mjibson/go-dsp/fft), [docs.rs Fft trait](https://docs.rs/rustfft/latest/rustfft/trait.Fft.html), [pyFFTW interfaces](https://pyfftw.readthedocs.io/en/latest/source/pyfftw/interfaces/interfaces.html), [fft.js README](https://github.com/indutny/fft.js)
- **go-dsp** is effectively unmaintained as a module. pkg.go.dev warns that the package "is not in the latest version of its module", and the latest pseudo-version is dated 2026-01-28. — [pkg.go.dev go-dsp/fft](https://pkg.go.dev/github.com/mjibson/go-dsp/fft)
- **Web platform.** `AnalyserNode` is the browser's only built-in FFT. It is a visualization tap on an audio stream: `fftSize`, `frequencyBinCount` ("half that of the FFT size"), `getFloatFrequencyData`/`getByteFrequencyData`, time-domain getters, `smoothingTimeConstant` ("averaging constant with the last analysis frame") and `minDecibels`/`maxDecibels` for byte scaling. It "passes the audio stream unchanged from the input to the output". It gives no complex output and no inverse, which is why JS projects ship fft.js, KissFFT-wasm or webfft. — [MDN AnalyserNode](https://developer.mozilla.org/en-US/docs/Web/API/AnalyserNode)

### Inferences
- For a young language, these lessons translate into design rules:
  - Fix the core trait early. It should be in-place plus scratch-aware, with an immutable-input variant and direction as an enum at plan time.
  - Make plans and the planner thread-safe from v1.
  - Do not re-export a third-party complex type that will force majors.
  - Return scratch sizes from the plan.
  - Keep normalization explicit and documented per transform.
  - Keep convolution, windows and spectral analysis in a separate DSP package.
  - Provide a pluggable backend point (SciPy's uarray) only if third-party accelerated implementations are expected.
- AnalyserNode is a cautionary case. A platform FFT designed for one use case (dB-scaled magnitude for visualization) did not remove the need for a general library.

### Gaps
- I found no first-hand ejmahler design discussion (GitHub issue) explaining why in-place became the default in 5.0, beyond the upgrade guide. Issue threads were not fetched.
- I did not fetch AnalyserNode's spec-level details from the Web Audio spec (Blackman window, dB conversion, fftSize range 32–32768, default 2048). MDN's main page did not state them.
- kissfft-js (the npm port) README was not fetched separately. webfft's README names `'kissWasm'` as a sub-library.
- I did not fetch any scipy.fftpack deprecation or "legacy" statement, so the legacy status of fftpack is not sourced here.
