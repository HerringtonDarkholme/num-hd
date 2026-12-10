# num-hd

Numeric and data libraries for [hd](https://github.com/HerringtonDarkholme/hd-lang):
the jobs NumPy, SciPy and pandas do in Python, one package each.

| Layer | Packages | Status |
|---|---|---|
| NumPy | `complex`, `ndarray`, `random`, `fft`, `linalg`, `poly` | `complex` done; `fft` has the reference DFT; the rest not started |
| SciPy | `special`, `signal`, `stats`, `optimize`, `integrate`, `interpolate`, `ndimage`, `spatial`, `sparse`, `cluster` | not started |
| pandas | `frame` | not started |

Where NumPy and SciPy overlap (`fft`, `linalg`) there is one package.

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
