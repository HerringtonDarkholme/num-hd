# Special functions: how Cephes, Boost.Math, SciPy and statrs do them

Notes behind the `special` package. The questions: which algorithms reach
full double precision with little code, what to return at poles and
domain edges, and what to test against.

## Who computes what

| Library | Language | How | Notes |
|---|---|---|---|
| Cephes (Moshier, 1984–2000) | C | rational minimax approximations on fixed intervals, reduced by recurrence and reflection; Stirling for large arguments | the basis of most of `scipy.special` for decades |
| SciPy `scipy.special` | C, C++ (`xsf`), Cython | Cephes, now moved into the `xsf` header library; some functions (the incomplete beta among them) from Boost.Math | ufuncs over arrays; NaN or ±∞ and a warning flag instead of exceptions |
| Boost.Math | C++ | Lanczos approximations with per-precision tuned coefficients; minimax rationals per interval for `erf`; Temme's and DiDonato–Morris's methods for the incomplete gamma and beta | generic over precision; policies decide whether a domain error throws or returns NaN |
| statrs | Rust | Lanczos `gamma`; `erf` ported from Boost | the special functions behind its distributions |
| mpmath | Python | arbitrary precision: series, continued fractions and asymptotic expansions at whatever working precision | slow; the usual reference for testing the others |

## What they agree on

- **Reduce, then approximate.** Every library maps the argument into a
  small interval (reflection `Γ(x)Γ(1−x) = π/sin(πx)`, recurrence
  `Γ(x+1) = xΓ(x)`, symmetry `erf(−x) = −erf(x)`), and approximates
  there.
- **Never form `1 − x` or `1 − P` when it is close to zero.** `erfc`,
  `gammaincc`, `ln_1p`, `exp_m1` and `logit` exist for that reason. Each
  computes the small quantity directly.
- **Poles and edges return values, not errors.** SciPy: `gamma(0) = +∞`,
  `gamma(−0) = −∞`, `gamma(−1) = NaN`, `erfinv(1) = +∞`, `logit(0) = −∞`,
  `gammaln(−1) = +∞`. Boost's default policy throws instead, and statrs
  returns NaN.
- **Error is measured in ulps, against high precision.** Boost publishes
  tables of maximum and mean error against values computed at 50+ digits.

## Where they differ

- **Approximation.** Cephes and Boost's `erf` use fitted rationals, few
  operations and no loops, but with coefficient tables that can't be
  checked by reading them. Lanczos (Boost, statrs) needs one table of
  about 10 coefficients and gets 1e-15 relative on the positive axis.
  Series and continued fractions (Numerical Recipes, mpmath) need no
  tables and converge on predictable intervals, at the cost of a loop.
- **Large arguments to `gamma`.** Lanczos computes `(x + g − ½)^(x−½)`,
  and `x + g − ½` is rounded before it is raised to a power near 170.
  That costs up to about 170 ulps unless the power is split, which is why
  Boost uses Stirling past a threshold.
- **SciPy has its own rounding errors.** Checked against mpmath at 50
  digits:
  - `betaln(1e-5, 1e5)` is off by 6.8e-11 absolute (6e-12 relative).
  - `beta(0.318, 256.08)` is off in the 13th digit.
  - `i0(713)` returns ∞, but the value is 6.7e307 and finite.

## Decisions for hd

- **Exact values as the reference, SciPy for conventions.** The
  fixtures hold mpmath's 50-digit values rounded to f64. Where there is
  no finite value, they hold SciPy's answer: its NaN or its signed ∞.
  Matching SciPy's own last bits would have meant copying its errors.
- **f64 only.** Constants and stopping rules are tuned for f64, as
  SciPy's are. `special` has no dependencies, so it can't use
  `complex`'s `Real` trait anyway.
- **Textbook methods, no fitted tables:**
  - Lanczos (g = 7, 9 terms) for `gamma` below 10, and Stirling above
    with the exact `x` in the power. The reflection is written as
    `(−x)·Γ(−x)` so `1 − x` is never rounded.
  - `ln_gamma` by Taylor series in ζ(k) within 0.2 of 1 and 2, where
    `ln Γ` is near zero and relative error matters.
  - `erf` by its all-positive series below 1.25; `erfc` above, as
    Q(½, x²) by a continued fraction.
  - `erfinv` and `erfcinv` by Halley's method from Winitzki's estimate.
  - The incomplete gamma and beta functions by series and Lentz
    continued fractions, the Numerical Recipes methods, with the
    prefactor `e^(−x)·x^a/Γ(a)` rearranged around `x = a` for large `a`.
  - Bessel I₀ and I₁ by series, then asymptotic expansion. J₀ and J₁
    by series, then Miller's backward recurrence, then Hankel's
    asymptotics.
- **Accuracy is what the tests check:** 2500 points over many decades,
  edges included. Most functions are within a few ulps. `beta` and the
  incomplete integrals are within 1e-13 at large arguments, where `exp`
  of a large logarithm multiplies its last-bit error.

## Sources

- S. L. Moshier, *Methods and Programs for Mathematical Functions*,
  Prentice Hall 1989 (Cephes).
- Boost.Math documentation: "Gamma Functions", "Error Functions",
  "Incomplete Gamma Functions" and their error tables.
- W. H. Press et al., *Numerical Recipes*, 3rd ed., 2007, §6.1–6.6
  (`gammp`/`gammq`, `betai`/`betacf`, Bessel functions).
- C. Lanczos, "A precision approximation of the gamma function",
  *SIAM J. Numer. Anal.* B 1, 1964; P. Godfrey's coefficient notes.
- S. Winitzki, "A handy approximation for the error function and its
  inverse", 2008.
- M. Abramowitz and I. Stegun, *Handbook of Mathematical Functions*,
  §6, §7, §9.2 (Hankel's expansions), §9.7.
- F. Johansson et al., mpmath.
