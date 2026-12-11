"""Write scipy.signal reference values for the signal package's tests.

Run from the repository root:

    uv run --no-project --with numpy --with scipy python reference/signal_fixtures.py

It writes signal/tests/data/scipy.json, which signal/tests/scipy.hd reads.
`hd test` never runs this script; the JSON is committed.

Complex numbers are `[re, im]` pairs. Second-order sections are rows of
`[b0, b1, b2, a0, a1, a2]`. Zeros and poles keep SciPy's order, but the
tests compare them as sets.
"""

import json
from pathlib import Path

import numpy as np
import scipy
import scipy.signal as sg

rng = np.random.default_rng(20261210)
OUT = Path(__file__).resolve().parent.parent / "signal" / "tests" / "data" / "scipy.json"


def v(a):
    return [float(x) for x in np.asarray(a).ravel()]


def cv(a):
    return [[float(z.real), float(z.imag)] for z in np.atleast_1d(np.asarray(a, dtype=complex))]


def zpk(z, p, k):
    return {"zeros": cv(z), "poles": cv(p), "gain": float(k)}


data = {}

# Windows: name, SciPy spec, hd parameter.
WINDOWS = [("Boxcar", "boxcar", None), ("Triang", "triang", None), ("Bartlett", "bartlett", None),
           ("Hann", "hann", None), ("Hamming", "hamming", None), ("Blackman", "blackman", None),
           ("BlackmanHarris", "blackmanharris", None), ("Nuttall", "nuttall", None), ("Flattop", "flattop", None),
           ("Cosine", "cosine", None), ("Kaiser", ("kaiser", 8.6), 8.6), ("Gaussian", ("gaussian", 2.5), 2.5),
           ("Tukey", ("tukey", 0.3), 0.3)]
data["windows"] = []
for name, spec, param in WINDOWS:
    for n in (1, 2, 7, 16):
        for periodic in (False, True):
            data["windows"].append({"name": name, "param": param, "n": n, "periodic": periodic,
                                    "w": v(sg.get_window(spec, n, fftbins=periodic))})

# NumPy's legacy windows, which use their own arithmetic, not SciPy's.
data["numpy_windows"] = []
for name in ["hanning", "hamming", "blackman", "bartlett"]:
    for m in list(range(0, 70)) + [100, 127, 128, 255, 256]:
        # The cosines NumPy took from the platform's libm, whose last bit
        # varies by system: the test needs NumPy's bits only where hd's
        # cos gives the same cosines.
        n = np.arange(1 - m, m, 2.0) if m > 1 else np.zeros(0)
        d = max(m - 1, 1)
        data["numpy_windows"].append({"name": name, "m": m, "w": v(getattr(np, name)(m)),
                                      "cos": [] if name == "bartlett" else v(np.cos(np.pi * n / d)),
                                      "cos2": v(np.cos(2.0 * np.pi * n / d)) if name == "blackman" else []})

data["convolve"] = []
for na, nb in ((5, 3), (3, 5), (1, 4), (60, 200), (200, 60)):
    a, b = rng.standard_normal(na), rng.standard_normal(nb)
    entry = {"a": v(a), "b": v(b)}
    for mode in ("full", "same", "valid"):
        entry["conv_" + mode] = v(sg.convolve(a, b, mode=mode, method="direct"))
        entry["corr_" + mode] = v(sg.correlate(a, b, mode=mode, method="direct"))
    data["convolve"].append(entry)

x = rng.standard_normal(200)
data["x"] = v(x)
b, a = sg.butter(4, 0.2)
b2, a2 = np.array([0.5, -0.2, 0.1]), np.array([1.0, -0.6, 0.25, -0.05])
zi = rng.standard_normal(3)
y, zf = sg.lfilter(b2, a2, x, zi=zi)
data["lfilter"] = {"b": v(b), "a": v(a), "y": v(sg.lfilter(b, a, x)), "zi": v(sg.lfilter_zi(b, a)),
                   "b2": v(b2), "a2": v(a2), "zi2": v(zi), "y2": v(y), "zf2": v(zf),
                   "fir": v(sg.lfilter([0.25, 0.5, 0.25], [1.0], x)),
                   "filtfilt": v(sg.filtfilt(b, a, x)), "filtfilt_pad10": v(sg.filtfilt(b, a, x, padlen=10))}
sos = sg.ellip(6, 0.5, 60, [0.1, 0.3], btype="bandpass", output="sos")
data["sosfilt"] = {"sos": [v(r) for r in sos], "y": v(sg.sosfilt(sos, x)), "zi": [v(r) for r in sg.sosfilt_zi(sos)],
                   "filtfilt": v(sg.sosfiltfilt(sos, x))}

designs = []
for kind, fn in (("Butterworth", lambda n, w, bt: sg.butter(n, w, bt, output="zpk", fs=1000.0)),
                 ("Chebyshev1", lambda n, w, bt: sg.cheby1(n, 1.0, w, bt, output="zpk", fs=1000.0)),
                 ("Chebyshev2", lambda n, w, bt: sg.cheby2(n, 40.0, w, bt, output="zpk", fs=1000.0)),
                 ("Bessel", lambda n, w, bt: sg.bessel(n, w, bt, output="zpk", fs=1000.0))):
    for band, w in (("lowpass", 120.0), ("highpass", 75.0), ("bandpass", [60.0, 210.0]), ("bandstop", [90.0, 140.0])):
        for n in (1, 2, 3, 5, 8):
            z, p, k = fn(n, w, band)
            s = sg.zpk2sos(z, p, k)
            freqs = np.linspace(0.0, 499.0, 9)
            designs.append({"kind": kind, "band": band, "edges": v(np.atleast_1d(w)), "order": n,
                            "zpk": zpk(z, p, k), "sos": [v(r) for r in s],
                            "freqs": v(freqs), "h": cv(sg.freqz_zpk(z, p, k, worN=freqs, fs=1000.0)[1])})
data["designs"] = designs

protos = []
for n in (1, 2, 3, 4, 7):
    protos.append({"kind": "Butterworth", "order": n, "zpk": zpk(*sg.buttap(n))})
    protos.append({"kind": "Chebyshev1", "order": n, "zpk": zpk(*sg.cheb1ap(n, 0.5))})
    protos.append({"kind": "Chebyshev2", "order": n, "zpk": zpk(*sg.cheb2ap(n, 30.0))})
    protos.append({"kind": "Bessel", "order": n, "zpk": zpk(*sg.besselap(n))})
data["prototypes"] = protos
z, p, k = sg.cheby1(4, 1.0, [2.0, 5.0], "bandstop", analog=True, output="zpk")
w = np.linspace(0.5, 8.0, 7)
data["analog"] = {"zpk": zpk(z, p, k), "w": v(w), "h": cv(sg.freqs_zpk(z, p, k, worN=w)[1])}

freqs = np.linspace(0.0, 3.0, 11)
ba_b, ba_a = sg.cheby2(5, 30, 0.3)
data["conversions"] = {
    "b": v(ba_b), "a": v(ba_a), "freqs": v(freqs), "h": cv(sg.freqz(ba_b, ba_a, worN=freqs)[1]),
    "tf2zpk": zpk(*sg.tf2zpk(ba_b, ba_a)),
    "sos": [v(r) for r in sos], "sos2tf_b": v(sg.sos2tf(sos)[0]), "sos2tf_a": v(sg.sos2tf(sos)[1]),
    "sos2zpk": zpk(*sg.sos2zpk(sos)), "sos_h": cv(sg.freqz_sos(sos, worN=freqs)[1]),
    "grid": v(sg.freqz(ba_b, ba_a, worN=16, fs=48000.0)[0]),
}

data["firwin"] = []
for numtaps, cutoff, kwargs in ((31, [100.0], {}), (31, [100.0], {"pass_zero": False}),
                                (41, [80.0, 220.0], {"pass_zero": False}), (41, [80.0, 220.0], {}),
                                (51, [50.0, 150.0, 300.0, 400.0], {}), (33, [125.0], {"window": ("kaiser", 6.0)}),
                                (30, [200.0], {"scale": False})):
    h = sg.firwin(numtaps, cutoff, fs=1000.0, **kwargs)
    entry = {"numtaps": numtaps, "cutoff": cutoff, "pass_zero": kwargs.get("pass_zero", True),
             "scale": kwargs.get("scale", True), "kaiser": kwargs.get("window", (None, None))[1], "h": v(h)}
    data["firwin"].append(entry)
data["kaiser"] = {"beta": [[a, float(sg.kaiser_beta(a))] for a in (10.0, 21.0, 30.0, 50.0, 80.0)],
                  "atten": [[n, w, float(sg.kaiser_atten(n, w))] for n, w in ((31, 0.1), (101, 0.02))],
                  "ord": [[r, w, *map(float, sg.kaiserord(r, w))] for r, w in ((60.0, 0.05), (40.0, 0.1), (100.0, 0.01))]}

xs = rng.standard_normal(37)
data["resample"] = {"x": v(xs),
                    "upfirdn": [{"h": v(h), "up": u, "down": d, "y": v(sg.upfirdn(h, xs, u, d))}
                                for h, u, d in ((rng.standard_normal(7), 1, 1), (rng.standard_normal(9), 3, 1),
                                                (rng.standard_normal(12), 1, 4), (rng.standard_normal(10), 5, 3))],
                    "poly": [{"up": u, "down": d, "y": v(sg.resample_poly(xs, u, d))}
                             for u, d in ((2, 1), (1, 2), (3, 2), (2, 3), (160, 147), (4, 4))],
                    "fft": [{"num": n, "y": v(sg.resample(xs, n))} for n in (37, 50, 51, 20, 21, 74)]}

xw = np.sin(2 * np.pi * 50.0 * np.arange(1000) / 1000.0) + 0.3 * rng.standard_normal(1000) + 0.2
f, pxx = sg.welch(xw, fs=1000.0)
f2, pxx2 = sg.welch(xw, fs=1000.0, window="hamming", nperseg=100, noverlap=25, detrend="linear", scaling="spectrum")
f3, pxx3 = sg.periodogram(xw[:257], fs=1000.0)
data["spectral"] = {"x": v(xw), "welch_f": v(f), "welch": v(pxx), "welch2_f": v(f2), "welch2": v(pxx2),
                    "periodogram_f": v(f3), "periodogram": v(pxx3),
                    "hilbert": cv(sg.hilbert(xw[:64])), "hilbert_odd": cv(sg.hilbert(xw[:63])),
                    "detrend_linear": v(sg.detrend(xw[:50])), "detrend_constant": v(sg.detrend(xw[:50], type="constant"))}

data["versions"] = {"numpy": np.__version__, "scipy": scipy.__version__}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data) + "\n")
print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KiB)")
