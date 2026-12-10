# num-hd

Numeric libraries for [hd](https://github.com/HerringtonDarkholme/hd-lang):
complex numbers, FFT and signal processing, one package each.

| Package | Status |
|---|---|
| [`complex`](complex) | `Complex[T]` and `Real` over `f32`/`f64` |
| [`fft`](fft) | reference DFT only; the planner is next |
| [`signal`](signal) | empty; filters, convolution, resampling planned |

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
