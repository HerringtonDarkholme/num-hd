# num-hd

Numeric and data libraries for [hd](https://github.com/HerringtonDarkholme/hd-lang):
the jobs NumPy, SciPy and pandas do in Python, one package each.

| Tier | Packages | Python counterparts | Status |
|---|---|---|---|
| Foundation | `complex`, `ndarray`, `random`, `special`, `fft`, `linalg` | `complex`, `numpy.ndarray`, `numpy.random`, `scipy.special`, `scipy.fft`, `scipy.linalg` | `complex` done; `fft` done (on `Array`s along any axis, as `numpy.fft`: plans that write in place, mixed radix and Bluestein, real FFT, norms); `ndarray` done (views, broadcasting, reductions, lane kernels, NumPy's float ufuncs, `clip`, `cumsum`/`cumprod`, `matmul`, `trace`, `where`, masks, `tile`, `crop`; inputs across the packages take anything array-like, as NumPy's do); `special` done (gamma family, erf, incomplete gamma/beta and their inverses, normal cdf, Bessel I and J); `linalg` done (on 2-D `Array`s in any layout: LU, Cholesky, QR, least squares, eigenvalues, SVD); `random` done (NumPy's PCG64 streams, 34 distributions; shaped draws as NumPy's `size=`, with array-like parameters broadcast to the shape; `shuffle`, `choice` and the multivariate draws on `Array`s, array-like inputs) |
| Algorithms | `poly`, `signal`, `stats`, `optimize`, `integrate`, `interpolate`, `ndimage`, `spatial`, `sparse`, `cluster` | `numpy.polynomial` and the matching `scipy.*` modules | `poly` done (on `Array`s, evaluation keeping `x`'s shape: six bases, fit, roots, Gauss rules); `signal` done (on `Array`s, filtering, resampling and spectra along an axis: windows, 1-D convolution, IIR and FIR design, filtering, resampling, Welch); `stats` done (on `Array`s: 23 distributions, NumPy-exact descriptive statistics over all elements or along an axis, SciPy's tests); `interpolate` started (`interp`, bit-exact with `numpy.interp`); `ndimage` started (`label`, `find_objects`, and measurements over labels returning `Array`s shaped like SciPy's; no filters, morphology or transforms); the rest not started |
| Data | `frame` | pandas (designed after Polars) | `frame` done (typed columns with missing values, group-by, joins, pivot, windows, CSV and JSON) |

Grouped by what depends on what, not by Python library. Where NumPy and SciPy
overlap (`fft`, `linalg`) there is one package.

Design, principles and measurements against NumPy: [docs/DESIGN.md](docs/DESIGN.md).

## Work on it

```sh
hd check --tests              # every member
hd test
cd bench && hd run --release  # hd side of the NumPy comparison
```

## Use a package

```sh
hd add OWNER/num-hd/fft@0.1
```

## Release a package

```sh
cd fft
hd release 0.1.0              # tags fft/v0.1.0; push the tag to publish
```
