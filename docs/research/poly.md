# Polynomials: how numpy.polynomial, Chebfun and Boost do them

Notes behind the `poly` package. The questions: how to represent a
polynomial so fitting and evaluation stay accurate, which bases to offer,
and how much code six bases need.

## numpy.polynomial

NumPy has two polynomial APIs:

- **The legacy `np.poly1d`, `polyfit`, `polyval` and `roots`**, which use
  power-basis coefficients from highest degree to lowest. NumPy's docs
  recommend against them for new code.
- **`numpy.polynomial`** (since 1.4), with six classes: `Polynomial`,
  `Chebyshev`, `Legendre`, `Laguerre`, `Hermite` and `HermiteE`.
  Coefficients go from low degree to high, and each module also has
  functions on plain coefficient arrays (`chebval`, `chebmul`,
  `chebfit`, `chebroots`, `chebgauss`, …).

What the classes add over the functions:

- **Domain and window.** A series is `Σ cₖ·Pₖ(m(x))`, where `m` maps the
  domain linearly onto the window. `fit` sets the domain to the data's
  range, so fitting happens on [−1, 1], where the Vandermonde matrix is
  well conditioned. `convert()` changes to the default domain, for
  coefficients in plain `x`.
- **Conversion by evaluation.** `convert(kind=...)` evaluates the series
  at the identity series of the target kind, so no conversion matrix is
  stored.
- **Fitting** scales the Vandermonde columns to unit norm, then calls
  `lstsq` with `rcond = len(x)·ε`.
- **Roots** are the eigenvalues of a companion matrix, scaled to be
  symmetric for the orthogonal bases, then sorted.
- **Gauss rules** (`leggauss` and the others) use the companion
  eigenvalues, one Newton step, and weights from the derivative,
  rescaled to the known total.

Each basis has its own code for `mul`, `der`, `int`, `val`, `mulx`,
`companion` and `gauss`: about 1,500 lines per module, mostly the same
shape repeated.

## Chebfun and Boost

- **Chebfun** (MATLAB) represents functions, not polynomials: adaptive
  Chebyshev interpolants on intervals, with roots from a colleague matrix
  split by recursive subdivision. Its lesson for this package is that
  Chebyshev interpolation at Chebyshev points is near-best and stable.
  `chebinterpolate` is the one-shot version of that.
- **Boost.Math** has `polynomial<T>` (power basis, arithmetic, division),
  `evaluate_polynomial` (Horner, with second-order variants for
  instruction-level parallelism), and Legendre, Laguerre and Hermite as
  special functions with their recurrences.

## The observation that shrinks the code

All six bases satisfy one three-term recurrence,
`P₍ₖ₊₁₎ = (αₖ·x + βₖ)·Pₖ − γₖ·Pₖ₋₁`, with `P₀ = 1`. Given `(αₖ, βₖ, γₖ)`:

- **evaluation** is Clenshaw's recurrence, which reduces to Horner's rule
  for the power basis;
- **`x·p`** is `x·Pₖ = (P₍ₖ₊₁₎ − βₖPₖ + γₖPₖ₋₁)/αₖ`;
- **multiplication and basis conversion** are Clenshaw's recurrence with
  series in place of numbers, which is NumPy's own trick for `legmul` and
  for `convert`;
- **the companion matrix** is the tridiagonal matrix of `x·Pₖ`, with the
  last row corrected by `Pₙ = −Σ (cⱼ/cₙ)·Pⱼ`;
- **the Jacobi matrix for Gauss rules** is the symmetrized version, with
  off-diagonal `√(γₖ/(αₖ₋₁·αₖ))` (Golub–Welsch).

Only differentiation and integration need per-basis formulas, and those
are short.

## Decisions for hd

- **One `Series[T]`** with the basis as an enum value, in place of six
  classes. NumPy's domain and window are kept, along with its fit, its
  conversion and its coefficient order. Arithmetic requires equal basis,
  domain and window, as NumPy does.
- **Everything else written once, from the recurrence.** Differentiation
  and integration copy NumPy's per-basis formulas, so their results match
  NumPy's to the last bits.
- **Gauss rules by Golub–Welsch**, via `linalg.eigvalsh`. Then one
  Newton step, as NumPy does, and weights from the Christoffel function
  `1/Σ p̃ₖ(xᵢ)²` of the orthonormal polynomials. Those keep tiny outer
  weights accurate in relative terms. The weights come within 1e-13 of
  exact (mpmath). NumPy's 60-point Legendre weights are 2.3e-12 off.
- **Roots return complex numbers**, sorted as NumPy sorts them.
  `from_complex_roots` gives the monic power-basis coefficients that
  `signal` needs for zeros and poles.
- **Generic over `Real`**: f32 and f64.

## Sources

- numpy.polynomial documentation and source (`polyutils._div`,
  `_fit`, `chebyshev.chebmul`, `legendre.legmul`, the `*gauss` routines).
- L. N. Trefethen, *Approximation Theory and Approximation Practice*,
  SIAM 2013 (Chebyshev points, interpolation, colleague matrices).
- G. H. Golub and J. H. Welsch, "Calculation of Gauss quadrature rules",
  *Math. Comp.* 23, 1969.
- C. W. Clenshaw, "A note on the summation of Chebyshev series",
  *Math. Comp.* 9, 1955.
- Boost.Math documentation: "Polynomials", "Legendre (and Associated)
  Polynomials".
