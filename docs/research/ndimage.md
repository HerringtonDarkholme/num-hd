# `scipy.ndimage.label` and the label measurements

Notes behind the first part of `ndimage`. The question: what SciPy's label
numbers and region statistics depend on, so a port gives the same answer.

## Labelling

`label(input, structure=None)` finds the connected components of the
nonzero elements. `structure` is a 3×3×… array (one axis per input axis)
marking which neighbours touch. The default is
`generate_binary_structure(rank, 1)`, the cross (faces only);
`generate_binary_structure(rank, rank)` is the full cube. SciPy rejects a
structure that is not symmetric about its centre and ignores the centre.

**Numbering.** SciPy numbers components 1, 2, … in the order their first
element comes in row-major order. This was checked on 300 random masks of
rank 1 to 3 at every connectivity. So the numbering doesn't depend on the
algorithm: any correct component search, numbered by first element,
agrees. hd uses union-find over the neighbours that come before each
element in row-major order. A symmetric structure sees each touching pair
once that way. Joining always keeps the earlier element as the root, so
the root of a component is its first element, where its number is given
out.

Labels are `int32`, as SciPy returns them.

## Measurements

`sum_labels`, `mean`, `minimum` and `maximum` take `(input, labels,
index)`. They are in `scipy/ndimage/_measurements.py` (SciPy 1.18.1).
`index` decides more than which regions are measured; it changes the
arithmetic:

| `index` | regions | sum | min / max |
|---|---|---|---|
| `None` | all labels > 0, as one | NumPy's `sum` (pairwise) | `min()` / `max()`: NaN if any NaN; empty raises |
| a scalar | that label | NumPy's `sum` (pairwise) | as above |
| a sequence | one result each | `bincount`: one at a time, row-major, from +0 | argsort, then the first / last of each label |

What follows from the sequence path:

- **Sums differ from the scalar path.** 300 × 0.1, then 1e16, 1, −1e16:
  `bincount` gives 100.0 and NumPy's `sum` gives 101.6. A region of
  only −0 sums to +0 on both paths.
- **An absent label** gives count 0, sum 0, mean NaN (0/0), and minimum
  and maximum 0 (the arrays start as zeros).
- **NaN sorts last.** So the minimum is NaN only when the whole region is
  NaN, while the maximum is NaN when any element is.
- **Ties between −0 and +0** in one region are unspecified: `argsort`
  isn't stable. The fixtures don't put both zeros in one region.
- Labels may be negative or larger than the image. SciPy switches to
  `np.unique` then, with the same results. hd uses a dense table when the
  labels span less than the image plus 1024, and a map otherwise.

`mean` is `sum / count` on either path. SciPy has no `count`; hd's is
`sum_labels(ones_like(input), labels, index)`, the divisor of `mean`.

## Sources

- SciPy 1.18.1, `scipy/ndimage/_measurements.py` (`label`,
  `_stats`, `_select`, `sum_labels`, `mean`, `minimum`, `maximum`).
