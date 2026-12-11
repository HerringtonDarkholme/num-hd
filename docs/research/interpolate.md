# `numpy.interp`: what bit-exact means

Notes behind `interpolate.interp`. The question: can a port match
`numpy.interp` bit for bit, and what does NumPy actually compute?

## The C loop

`numpy.interp` is a thin Python wrapper over `arr_interp` in
`numpy/_core/src/multiarray/compiled_base.c` (NumPy 2.5.5). For each `x`:

1. NaN `x` gives NaN.
2. `binary_search_with_guess(x, xp, guess)` finds `j` with
   `xp[j] <= x < xp[j+1]`. It gives −1 below `xp[0]`, `len−1` at the last
   point and `len` above it. With `len(xp) <= 4` it searches linearly.
   Otherwise it tries the last answer and its neighbours, then bisects
   (narrowed to 8 elements around the guess when that holds the key).
   Every path takes the last of equal `xp`, so at a repeated `xp` the last
   `fp` wins.
3. −1 gives `left` (default `fp[0]`), `len` gives `right` (default the last
   `fp`), and `len−1` or an exact hit `xp[j] == x` gives `fp[j]`.
4. Otherwise `slope = (fp[j+1] − fp[j]) / (xp[j+1] − xp[j])` and the result
   is `slope·(x − xp[j]) + fp[j]`. If that is NaN (∞·0, ∞ − ∞), it tries
   `slope·(x − xp[j+1]) + fp[j+1]`. If that is NaN too and
   `fp[j] == fp[j+1]`, it uses `fp[j]`.

Slopes are precomputed when `len(xp) <= len(x)`. The arithmetic is the
same either way, so this changes speed only. A single `xp` is a step:
`left`, `fp[0]` or `right`. That branch has no NaN test, so a NaN `x`
gets `fp[0]` there, where every longer `xp` gives NaN.

`xp` is not checked for being increasing. An unsorted `xp` gives
meaningless results without an error, in NumPy and here.

## `period`

The Python wrapper does this before the C loop:

- `x` and `xp` are taken modulo `|period|`. This is NumPy's `%`, a floor
  modulo whose result has the divisor's sign; −0 becomes +0.
- `xp` is argsorted and `fp` reordered to match.
- One point is added at each end: `xp[-1] − period` before the start and
  `xp[0] + period` after the end, with their `fp`.
- `left` and `right` are ignored.

`argsort` is not stable, so the order of two `xp` that are equal after
wrapping is unspecified in NumPy. hd sorts stably.

## The multiply-add

The first hd version computed `slope*(x − xp[j]) + fp[j]` as written and
was 1 ulp off on some inputs. NumPy's arm64 builds (clang, `-ffp-contract`
on) fuse that line into one `fma`. The x86-64 wheels don't fuse it. Run
under Rosetta on the same fixtures, x86-64 NumPy 2.5.5 differs from arm64
NumPy 2.5.5 in 1,282 of 8,455 results, each by an ulp.

So `numpy.interp` itself differs between platforms. hd uses `mul_add` and
matches the arm64 bits; the plain version matches the x86-64 bits on all
8,455. The tests check the arm64 bits.

## Sources

- NumPy 2.5.5, `numpy/_core/src/multiarray/compiled_base.c`
  (`binary_search_with_guess`, `arr_interp`) and
  `numpy/lib/_function_base_impl.py` (`interp`).
