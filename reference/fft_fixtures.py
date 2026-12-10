"""Write NumPy/SciPy reference outputs for the fft package's tests.

Run from the repository root:

    uv run --no-project --with numpy --with scipy python reference/fft_fixtures.py

It writes fft/tests/data/numpy.json, which fft/tests/numpy.hd reads.
`hd test` never runs this script; the JSON is committed.

Each case is one call: `op` names the NumPy or SciPy function, `n` the
transform length, `norm` NumPy's norm argument. Complex arrays are split
into `*_re` and `*_im`.
"""

import json
import pathlib

import numpy as np
import scipy
import scipy.fft

LENGTHS = [1, 2, 3, 5, 7, 8, 12, 16, 17, 30, 64, 97, 100, 128]
NORM_LENGTHS = [12, 17]  # one even, one odd: also run under ortho and forward

rng = np.random.default_rng(20261210)


def split(a):
    a = np.asarray(a, dtype=complex)
    return [float(v) for v in a.real], [float(v) for v in a.imag]


def case(op, n, norm, x, y):
    in_re, in_im = split(x)
    out_re, out_im = split(y)
    return {"op": op, "n": n, "norm": norm, "in_re": in_re, "in_im": in_im, "out_re": out_re, "out_im": out_im}


cases = []
for n in LENGTHS:
    norms = ["backward", "ortho", "forward"] if n in NORM_LENGTHS else ["backward"]
    for norm in norms:
        z = rng.uniform(-1, 1, n) + 1j * rng.uniform(-1, 1, n)
        cases.append(case("fft", n, norm, z, np.fft.fft(z, norm=norm)))
        cases.append(case("ifft", n, norm, z, np.fft.ifft(z, norm=norm)))
        x = rng.uniform(-1, 1, n)
        cases.append(case("rfft", n, norm, x, np.fft.rfft(x, norm=norm)))
        # Bins with nonzero imaginary parts at DC and, for even n, Nyquist:
        # NumPy ignores them, and so must irfft.
        bins = rng.uniform(-1, 1, n // 2 + 1) + 1j * rng.uniform(-1, 1, n // 2 + 1)
        cases.append(case("irfft", n, norm, bins, np.fft.irfft(bins, n=n, norm=norm)))

for n, d in [(1, 1.0), (4, 1.0), (5, 0.1), (8, 0.25), (9, 2.0)]:
    cases.append(case("fftfreq", n, "", [d], np.fft.fftfreq(n, d)))
    cases.append(case("rfftfreq", n, "", [d], np.fft.rfftfreq(n, d)))

# fft's next_fast_len gives 5-smooth lengths: SciPy's `real=True`. SciPy's
# default also allows 7 and 11, for which pocketfft has butterflies.
for n in [1, 7, 11, 13, 97, 1000, 1001, 4097, 10007]:
    cases.append(case("next_fast_len", n, "", [], [scipy.fft.next_fast_len(n, real=True)]))

out = pathlib.Path(__file__).resolve().parent.parent / "fft" / "tests" / "data" / "numpy.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"numpy": np.__version__, "scipy": scipy.__version__, "cases": cases}) + "\n")
print(f"wrote {len(cases)} cases to {out}")
