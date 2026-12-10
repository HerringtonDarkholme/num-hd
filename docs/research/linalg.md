# Dense linear algebra: how NumPy, SciPy, nalgebra, faer, gonum and JAMA do it

Notes behind the `linalg` package. The questions: what a matrix is, how a
factorization is returned, how failure is reported, and which algorithms a
library without native BLAS should use.

## Who computes what

| Library | Storage | Kernels | Returns |
|---|---|---|---|
| NumPy `numpy.linalg` | any strided array, stacks of matrices over leading axes | LAPACK (`gesv`, `getrf`, `potrf`, `geqrf`/`orgqr`, `syevd`, `geev`, `gesdd`, `gelsd`) through a bundled or system BLAS | plain arrays and tuples; raises `LinAlgError` |
| SciPy `scipy.linalg` | same | LAPACK, with more of it exposed (`lu_factor`/`lu_solve`, `cho_factor`, `solve_triangular`, `schur`, `qz`, `expm`, `sqrtm`) | `lu` returns `P, L, U` with `A = P·L·U`; `check_finite` scans the input first |
| nalgebra (Rust) | column-major, sizes static or dynamic | its own Rust ports: partial-pivoting LU, Householder QR, Golub–Kahan SVD, symmetric QR eigen | a struct per decomposition (`LU`, `QR`, `SVD`, `SymmetricEigen`) with `solve`, `determinant`, `try_inverse` methods; failure is `Option` |
| faer (Rust) | column-major views with any stride | blocked, SIMD, multithreaded; matches LAPACK speed | decomposition structs, like nalgebra |
| gonum (Go) | row-major `mat.Dense` | gonum's own pure-Go LAPACK port with assembly BLAS kernels | `mat.LU`, `mat.QR`, `mat.SVD`, `mat.EigenSym` types: `Factorize`, then `SolveTo`, `Det`; failure is a `bool` or `error` |
| JAMA (Java, public domain) | row-major `double[][]` | unblocked textbook code: EISPACK's `tred2`/`tql2`, `orthes`/`hqr2`; Golub–Kahan SVD | decomposition classes (`LUDecomposition`, `QRDecomposition`, …) |

## What they agree on

- **A factorization is a value.** Every library except NumPy returns an
  object you can reuse: factor once, solve many right-hand sides, read the
  determinant for free. NumPy's one-shot functions are wrappers that
  throw the factorization away. SciPy added `lu_factor`/`lu_solve` and
  `cho_factor`/`cho_solve` for this.
- **Partial pivoting for LU**, choosing the largest element in the column
  (LAPACK's `idamax` picks the first one on a tie). A zero pivot doesn't
  stop `getrf`: it reports `info > 0` and finishes, so the caller still
  gets `L` and `U`.
- **Householder QR with LAPACK's sign convention**: the reflection maps
  `x` to `β·e₁` with `β = −sign(x₁)·‖x‖`, so `R`'s diagonal has the
  opposite sign to the column's leading entry. Any library that wants to
  match NumPy element for element follows `dlarfg`.
- **Eigenvectors and singular vectors are unique only up to sign** (and
  only up to rotation inside a repeated eigenvalue). No library promises
  NumPy's signs; tests check `A·v = λ·v` and orthonormality instead.
- **NumPy's default cutoffs**: `matrix_rank` drops singular values at
  or below `max(m, n)·ε·σ_max`, and `lstsq` (via `gelsd`) uses
  `ε·max(m, n)` relative to `σ_max` too. `pinv` is the odd one out: its
  default is `1e-15·σ_max`, a constant meant for f64, and
  `pinv(a, rtol=None)` gives the `max(m, n)·ε` form, as the array API
  standard specifies.

## Where they differ

- **Errors.** NumPy raises one `LinAlgError` for everything: a singular
  matrix, a matrix that isn't positive definite, an SVD that didn't
  converge, and a wrong shape. nalgebra and gonum separate a caller's
  mistake (wrong shape: panic) from a property of the numbers (singular:
  `None` or an error value).
- **Column- or row-major.** LAPACK, nalgebra and faer are column-major,
  so the inner loops of column operations are contiguous. gonum and JAMA
  are row-major and pay for it in column-oriented loops (QL's rotations,
  Householder updates), or transpose first.
- **Algorithm for the SVD.** LAPACK's `gesdd` bidiagonalizes, then
  divides and conquers; `gesvd` and JAMA use implicit-shift QR on the
  bidiagonal. One-sided Jacobi (Hestenes; LAPACK's `gesvj`) is simpler
  and accurate to high *relative* precision for the small singular values
  too, at several times the flops: about 6–10 sweeps of `2mn²` each.

## What it costs without native code

hd's scalar loop floor is about 0.8–1 ns per element touched
([hd-lang#3020](https://github.com/HerringtonDarkholme/hd-lang/issues/3020)).
A 200 × 200 matmul is 8 million multiply-adds: 6.4 ms in hd, 0.05 ms
through Accelerate's BLAS. Blocking for cache doesn't change a per-element
cost that isn't memory-bound. So the choice here is simple, unblocked,
well-understood algorithms, correct and accurate, with the native route
(`@host` binding to LAPACK) left for when speed matters, as DESIGN.md's
build-order note says.

## Decisions for hd

- **`Matrix[T]`: row-major, contiguous, generic over `Real`** (f32 and
  f64). It is not `ndarray`, because kernels don't depend on `ndarray`.
  An `Array` reaches it through `to_standard()` and `to_list()`. Strided
  input is a later addition, if copying ever shows up in a profile.
- **Free functions for one-shot use** (`solve`, `det`, `inv`, `eigh`,
  `svd`, `lstsq`, …), and **factorization values** where reuse pays
  (`Lu` with `solve`, `solve_matrix`, `det`, `slogdet`).
- **One cutoff, `max(m, n)·ε·σ_max`,** for rank, least squares and the
  pseudo-inverse, so all three agree in f32 too.
- **Errors split as nalgebra and gonum do it**: a shape mismatch is a
  `require` failure; `Singular`, `NotPositiveDefinite` and
  `NoConvergence` are a `LinalgError`.
- **Algorithms:** LAPACK-convention LU and Householder QR, so `P`, `L`,
  `U`, `Q` and `R` match SciPy's and NumPy's element for element;
  EISPACK's `tred2`/`tql2` for symmetric eigen and
  `balanc`/`orthes`/`hqr` for general eigenvalues (JAMA's code, which
  needed two fixes); one-sided Jacobi for the SVD.
- **Not yet:** complex matrices, eigenvectors of general matrices, Schur
  and QZ, matrix functions (`expm`, `sqrtm`), banded and structured
  solvers, LDLᵀ, stacks of matrices, and blocked or SIMD kernels.

## Two bugs found in the transcribed `hqr`

Both turned up in this package's property tests. The first is in JAMA,
the second was introduced while transcribing it:

1. JAMA's deflation test `|h[l][l−1]| < ε·s` never holds for an
   all-zero block, where `s = 0`. EISPACK's original test
   (`tst1 + |h| == tst1`) does hold there, and `<=` restores it. Before
   the fix, a zero 3 × 3 matrix ran to the iteration limit.
2. The exceptional shifts must subtract `x` from rows `low..n`, and
   JAMA's `low` (the balancing bound) is 0 here. The transcription used
   the active block's `l` instead. That's wrong, because `exshift` is
   added back to every eigenvalue deflated later, including rows above
   `l`. In f32 a rank-6 12 × 12 matrix needed the shift, and its largest
   eigenvalue came out 2.0 too high.

## Sources

- E. Anderson et al., *LAPACK Users' Guide*, 3rd ed., SIAM 1999;
  reference implementations of `dgetrf`, `dgeqrf`, `dlarfg`, `dorgqr`,
  `dgelsd`.
- J. H. Wilkinson and C. Reinsch, *Handbook for Automatic Computation,
  Vol. II: Linear Algebra*, Springer 1971 (the Algol behind EISPACK's
  `tred2`, `tql2`, `orthes`, `hqr`, `balanc`).
- JAMA: A Java Matrix Package, NIST and MathWorks, 1998 (public domain).
- J. Demmel and K. Veselić, "Jacobi's method is more accurate than QR",
  *SIAM J. Matrix Anal. Appl.* 13(4), 1992.
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., 2013.
- numpy.linalg and scipy.linalg documentation; nalgebra, faer and gonum
  API documentation.
