# Statistics: how SciPy, R, Julia, statrs and Boost do it

Notes behind the `stats` package: descriptive statistics, distributions
(density, cdf, tails, quantiles, moments, sampling) and hypothesis tests.
Checked against SciPy 1.18, R trunk, Distributions.jl and
HypothesisTests.jl master, statrs 0.19.1 and Boost.Math, December 2026.

## SciPy `scipy.stats`

**The original design** (`rv_continuous`, `rv_discrete`) has one shared
object per distribution, built at import, with the parameters passed on
every call [1][6].

- **Every distribution takes `loc` and `scale`.** `pdf(x, loc, scale)` is
  `_pdf((x-loc)/scale)/scale` [2]. So the usual parameters need
  translating: an exponential with rate λ is `expon(scale=1/lambda)`, a
  gamma with rate β is `gamma(a, scale=1/beta)`, and a log-normal is
  `lognorm(s=sigma, scale=exp(mu))` [7]. Users keep asking for other
  parameterizations, and the old design can't offer them [6].
- **Generic fallbacks fill in what a distribution leaves out** [3]:
  - `sf = 1 - cdf`, which the docs warn loses precision near 1 [2];
  - `ppf` by `brentq` after a bracket search;
  - `cdf` by integrating the pdf with `quad`;
  - moments by `quad`, "correct, but potentially slow" [2].
  SciPy 1.15 improved `logcdf` and `logsf` "for many distributions that
  use the generic implementation" [4].

**The new design** came out of RFC gh-15928 [6] and shipped in 1.15
(`ContinuousDistribution`, `Normal`, `Uniform`, `make_distribution`),
with discrete support and `Binomial` in 1.16 [1][4][5].

- Distributions are classes with keyword parameters, and the instance
  is the random variable.
- `loc` and `scale` are gone: shift and scale with arithmetic,
  `2*X + 1` [1].
- Methods are renamed: `ppf→icdf`, `sf→ccdf`, `isf→iccdf`, `rvs→sample`.
  `ilogcdf` and `ilogccdf` are new.
- A `method=` argument chooses the algorithm, and `cdf(a, b)` gives the
  mass of an interval without subtracting.
- A scalar `pdf` costs 3.6 µs, against 22.7 µs in the old design. There
  is no `fit` yet, and the old design is not deprecated [1].

**Hypothesis tests** [9][10][11]:

- They return result objects, such as `TtestResult(statistic, pvalue,
  df)` with `confidence_interval()`.
- `alternative=` takes `'two-sided'`, `'less'` or `'greater'`.
- `nan_policy=` takes `propagate`, `omit` or `raise`.
- One decorator adds `axis` and `keepdims` to code written for 1-d
  input.
- `method=PermutationMethod(...)` swaps in a resampling p-value.

**Exact against asymptotic p-values** [12]–[20]:

- **`mannwhitneyu`**: `auto` is exact when a sample has at most 8
  values and there are no ties. Exact uses Löffler's recurrence and
  ignores ties.
- **`wilcoxon`**:
  - zeros are dropped by default;
  - `auto` is asymptotic above n = 50, exact without ties or zeros,
    exhaustive permutation with ties at n ≤ 13, and asymptotic
    otherwise;
  - 1.15 made a requested method binding, where `exact` used to turn
    into `approx` silently [4].
- **`kendalltau`**: exact when there are no ties and n ≤ 33. `exact`
  with ties is an error.
- **`ks_1samp`**: always exact (`kstwo.sf`), by Simard and L'Ecuyer's
  dispatch over Durbin's matrix, Pomeranz, Miller and Pelz–Good.

**Known bugs and changes** [24]–[33]:

- `beta.ppf` is wrong for small q (gh-26531).
- `t.ppf` returns ∞ for p below about 1e-238 (gh-25968).
- `binom.ppf` has had edge bugs since its move to Boost. `ppf(0)` is
  now documented as the support minimum − 1 (1.17).
- `ncx2.sf` used to level off above 0.
- `mode` changed its default to `keepdims=False`.
- `skew` and `kurtosis` warn about cancellation on nearly constant data.

## R

- **Every `p*` and `q*` function takes `lower.tail` and `log.p`**,
  because "much more precise results" come from the far tail asked for
  directly [34][39].
- **Algorithms** [35]–[39]:
  - `qnorm`: Wichura's AS 241, with asymptotic expansions for extreme
    log tails since R 4.3;
  - `qgamma`: AS 91 plus Newton;
  - `pbeta`: TOMS 708;
  - `qbeta`: AS 109 with later remarks and log-scale Newton;
  - `qt`: Hill's Algorithm 396;
  - `pbinom` and `ppois`: through `pbeta` and `pgamma`;
  - discrete quantiles: a Cornish–Fisher start, then a search.
- **`quantile()` types 1–9** follow Hyndman and Fan (1996). The default
  is type 7, though the paper recommended type 8 [40]. NumPy names the
  same nine methods, from `inverted_cdf` to `normal_unbiased`, with
  `linear` (type 7) as its default [41].
- **Two-sided exact p-values**: `binom.test` and `fisher.test` use
  "minlike", summing the outcomes no more likely than the observed one,
  with a relative tolerance of 1 + 1e-7. SciPy's `fisher_exact` uses
  1 + 1e-14 [17][42].

## Julia

- **Distributions.jl uses natural parameters** [43][44]:
  `Gamma(α, θ)` (shape, scale), `Exponential(θ)`, `LogNormal(μ, σ)`.
  Location and scale come from `AffineDistribution`. Constructors check
  their arguments once.
- **Every tail has a function**: `cdf`, `ccdf`, `logcdf`, `logccdf`,
  `quantile`, `cquantile`, `invlogcdf`, `invlogccdf`. The generic
  fallbacks are still `1 - cdf`.
- **HypothesisTests.jl returns test objects**, queried with
  `pvalue(t; tail=:both)` and `confint(t)` [47]. Its Fisher test uses the
  "central" two-sided p-value by default, unlike R and SciPy.
  `MannWhitneyUTest` refuses rather than enumerating without bound [48].

## Rust statrs and Boost.Math

- **statrs** defaults to `sf = 1 - cdf` and a bisection inverse
  [49][50]. Its open bugs are the predictable ones [51]:
  - gamma quantiles stop at an absolute 2⁻³⁰ (#485);
  - Cauchy tails collapse to 0 (#473);
  - F's cdf and sf don't sum to 1 (#462).
- **Boost.Math** asks for upper tails explicitly with
  `cdf(complement(d, x))`. `quantile(students_t(10000), 1-1e-9f)`
  overflows, while the complement form gives 6.00336 [52][53].
  - Discrete quantiles round outwards by policy, so the tails never hold
    more than asked [54].
  - `gamma_p_inv` starts from DiDonato and Morris and polishes with
    Halley; `ibeta_inv` uses Temme's inversions [56][57].

## Algorithms

- **Variance.** NumPy subtracts the mean, then sums squares (two passes),
  pairwise along contiguous memory [58]–[60]. Welford's update is the
  one-pass alternative [61].
- **Inverse incomplete gamma and beta.** A start from DiDonato and Morris,
  or Abramowitz and Stegun, then Halley (Boost, Numerical Recipes); or
  AS 91 and AS 109 with Newton (R).
- **Exact null distributions:**
  - Wilcoxon signed rank: the generating function ∏(1 + z^k)/2 [16];
  - Mann–Whitney U: Löffler's recurrence or the counting recurrence
    [13];
  - Kendall's τ: a cumulative-sum recurrence [18];
  - Kolmogorov–Smirnov: Simard and L'Ecuyer [19].

## What we found building it

- **`special` had no inverses.** `stats` needed `gammaincinv`,
  `betaincinv` and their complements for every gamma, χ², beta, t and F
  quantile, so `special` gained them, along with `betaincc`, `ndtr`,
  `log_ndtr` and `ndtri`. Each inverse solves on the smaller tail, as
  Boost's complements do.
- **`ndtr`'s far tail.** Φ(x) = erfc(−x/√2)/2 loses relative accuracy
  as x² times the rounding of x/√2, about 1.5e-13 at x = −37. Carrying
  x/√2 as a double-double, with a first-order correction, removes that
  loss.

## Decisions for hd

1. **Natural parameters, no loc/scale.** `Normal::new(mu, sigma)`,
   `Gamma::new(shape, scale)`, `Exponential::new(scale)`,
   `LogNormal::new(mu, sigma)`. These are NumPy's `random`
   parameterizations, so `sample` maps onto `random` directly. The
   SciPy equivalent of each is in its doc comment. Parameters are
   checked once, in the constructor.
2. **SciPy's classic method names, with every tail**: `pdf`, `logpdf`,
   `cdf`, `logcdf`, `sf`, `logsf`, `ppf`, `isf`. These are the names
   most users know. `sf` and `isf` are computed from the upper tail
   itself, never as `1 - cdf`.
3. **Discrete quantiles.** `ppf(p)` is the smallest k with
   cdf(k) ≥ p, as SciPy gives, and `ppf(0)` is the support minimum − 1,
   as documented in SciPy 1.17.
4. **Tests return a result value** (statistic, p-value, and the method
   actually used). `Alternative` is an enum. `Method` is `Auto`,
   `Exact` or `Asymptotic`, and a requested method is binding.
   SciPy's `auto` rules are copied and documented.
5. **NaN propagates.** There is no `nan_policy`; a caller filters NaNs.
6. **1-d lists.** Functions take `&List[f64]`. n-d data goes through
   `ndarray`'s lane kernels, which run any list function along an axis.
7. **Quantile methods by NumPy's names**, linear by default.
8. **The minlike two-sided p-value**, with SciPy's tolerances, for
   `binomtest` and `fisher_exact`.

## Sources

1. https://docs.scipy.org/doc/scipy/tutorial/stats/rv_infrastructure.html
2. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_continuous.html
3. https://github.com/scipy/scipy/blob/main/scipy/stats/_distn_infrastructure.py
4. https://docs.scipy.org/doc/scipy/release/1.15.0-notes.html
5. https://docs.scipy.org/doc/scipy/release/1.16.0-notes.html
6. https://github.com/scipy/scipy/issues/15928
7. https://github.com/scipy/scipy/blob/main/scipy/stats/_continuous_distns.py
8. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.make_distribution.html
9. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html
10. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.PermutationMethod.html
11. https://github.com/scipy/scipy/blob/main/scipy/stats/_axis_nan_policy.py
12. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html
13. https://github.com/scipy/scipy/blob/main/scipy/stats/_mannwhitneyu.py
14. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html
15. https://github.com/scipy/scipy/blob/main/scipy/stats/_wilcoxon.py
16. https://github.com/scipy/scipy/blob/main/scipy/stats/_hypotests.py
17. https://github.com/scipy/scipy/blob/main/scipy/stats/_stats_py.py
18. https://github.com/scipy/scipy/blob/main/scipy/stats/_mstats_basic.py
19. https://github.com/scipy/scipy/blob/main/scipy/stats/_ksstats.py
20. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html
21. https://github.com/scipy/scipy/blob/main/scipy/stats/_binomtest.py
22. https://github.com/scipy/scipy/blob/main/scipy/special/boost_special_functions.h
23. https://github.com/scipy/scipy/blob/main/scipy/stats/_discrete_distns.py
24. https://github.com/scipy/scipy/issues/26531
25. https://github.com/scipy/scipy/issues/25968
26. https://github.com/scipy/scipy/issues/17388
27. https://github.com/scipy/scipy/issues/19518
28. https://github.com/scipy/scipy/issues/8665
29. https://docs.scipy.org/doc/scipy/release/1.11.0-notes.html
30. https://docs.scipy.org/doc/scipy/release/1.13.0-notes.html
31. https://docs.scipy.org/doc/scipy/release/1.14.0-notes.html
32. https://docs.scipy.org/doc/scipy/release/1.17.0-notes.html
33. https://github.com/scipy/scipy/pull/15905
34. https://github.com/wch/r-source/blob/trunk/src/library/stats/man/Normal.Rd
35. https://github.com/wch/r-source/blob/trunk/src/nmath/qnorm.c
36. https://github.com/wch/r-source/blob/trunk/src/nmath/qgamma.c
37. https://github.com/wch/r-source/blob/trunk/src/nmath/qbeta.c
38. https://github.com/wch/r-source/blob/trunk/src/nmath/qt.c
39. https://github.com/wch/r-source/blob/trunk/src/library/stats/man/Binomial.Rd
40. https://github.com/wch/r-source/blob/trunk/src/library/stats/man/quantile.Rd
41. https://numpy.org/doc/stable/reference/generated/numpy.quantile.html
42. https://github.com/wch/r-source/blob/trunk/src/library/stats/R/binom.test.R
43. https://juliastats.org/Distributions.jl/stable/univariate/
44. https://github.com/JuliaStats/Distributions.jl/tree/master/src
45. https://juliastats.org/Distributions.jl/stable/fit/
46. https://github.com/JuliaStats/StatsFuns.jl
47. https://juliastats.org/HypothesisTests.jl/stable/methods/
48. https://juliastats.org/HypothesisTests.jl/stable/nonparametric/
49. https://docs.rs/statrs/latest/statrs/distribution/trait.ContinuousCDF.html
50. https://github.com/statrs-dev/statrs/blob/master/src/distribution/mod.rs
51. https://github.com/statrs-dev/statrs/issues
52. https://www.boost.org/doc/libs/release/libs/math/doc/html/math_toolkit/stat_tut/overview/generic.html
53. https://www.boost.org/doc/libs/release/libs/math/doc/html/math_toolkit/stat_tut/overview/complements.html
54. https://www.boost.org/doc/libs/release/libs/math/doc/html/math_toolkit/pol_tutorial/understand_dis_quant.html
55. https://www.boost.org/doc/libs/release/libs/math/doc/html/math_toolkit/pol_ref/error_handling_policies.html
56. https://www.boost.org/doc/libs/release/libs/math/doc/html/math_toolkit/sf_gamma/igamma_inv.html
57. https://www.boost.org/doc/libs/release/libs/math/doc/html/math_toolkit/sf_beta/ibeta_inv_function.html
58. https://numpy.org/doc/stable/reference/generated/numpy.var.html
59. https://github.com/numpy/numpy/blob/main/numpy/_core/_methods.py
60. https://numpy.org/doc/stable/reference/generated/numpy.sum.html
61. https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
