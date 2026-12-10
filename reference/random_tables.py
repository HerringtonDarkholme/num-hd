"""Write random/src/tables.hd from NumPy's C sources.

The ziggurat tables and the log-factorial table are NumPy's own numbers,
so that random's normal, exponential, Poisson and hypergeometric draws
match NumPy's bit for bit. Fetch the two files from the NumPy release the
fixtures use, then run from the repository root:

    V=2.5.5
    for f in numpy/random/src/distributions/ziggurat_constants.h \\
             numpy/random/src/distributions/logfactorial.c; do
      gh api -H "Accept: application/vnd.github.raw" \\
        "repos/numpy/numpy/contents/$f?ref=v$V" > "$(basename $f)"
    done
    python3 reference/random_tables.py ziggurat_constants.h logfactorial.c

Floats are written as Python's shortest round-trip repr of the C
literal's double, so hd reads back the same bits.
"""

import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "random" / "src" / "tables.hd"


def arr(src, name):
    body = re.search(r"%s\[\]\s*=\s*\{(.*?)\};" % name, src, re.S).group(1)
    return [t.strip() for t in body.replace("\n", " ").split(",") if t.strip()]


def rows(vals, fmt):
    lines = []
    for i in range(0, len(vals), 4):
        lines.append("    " + ", ".join(fmt(x) for x in vals[i:i + 4]) + ",")
    return "[\n" + "\n".join(lines) + "\n]\n"


def main(zig_path, logfact_path):
    z = Path(zig_path).read_text()
    lf = Path(logfact_path).read_text()

    def scalar(name):
        return float(re.search(r"%s =\s*([0-9.e+-]+);" % name, z).group(1))

    out = [
        "## Tables for the ziggurat samplers and the log-factorial, copied from\n",
        "## NumPy 2.5.5 (numpy/random/src/distributions/ziggurat_constants.h and\n",
        "## logfactorial.c, BSD-3-Clause) so that draws match NumPy's bit for bit.\n",
        "## Written by reference/random_tables.py; do not edit by hand.\n\n",
        "use std.meta.inline\n\n",
        "# The normal ziggurat's base strip edge r, and 1/r.\n",
        "NOR_R := %r\n" % scalar("ziggurat_nor_r"),
        "NOR_INV_R := %r\n" % scalar("ziggurat_nor_inv_r"),
        "# The exponential ziggurat's base strip edge.\n",
        "EXP_R := %r\n\n" % scalar("ziggurat_exp_r"),
    ]
    tables = [("KI", "ki_double", "u64"), ("WI", "wi_double", "f64"), ("FI", "fi_double", "f64"),
              ("KE", "ke_double", "u64"), ("WE", "we_double", "f64"), ("FE", "fe_double", "f64")]
    for hd_name, c_name, ty in tables:
        raw = arr(z, c_name)
        assert len(raw) == 256, c_name
        if ty == "u64":
            vals = [int(t.rstrip("UL"), 16) for t in raw]
            out.append("%s := " % hd_name + rows(vals, lambda x: "u64(0x%016X)" % x) + "\n")
        else:
            out.append("%s := " % hd_name + rows([float(t) for t in raw], repr) + "\n")
    logfact = [float(t) for t in arr(lf, "logfact")]
    out.append("# log(k!) for k < %d.\n" % len(logfact))
    out.append("LOGFACT := " + rows(logfact, repr) + "\n")
    # Constants are private to their file: the samplers read them here.
    accessors = [("nor_r", "f64", "NOR_R"), ("nor_inv_r", "f64", "NOR_INV_R"), ("exp_r", "f64", "EXP_R")]
    for name, ty, const in accessors:
        out.append("@inline\npub fn %s() -> %s:\n    %s\n\n" % (name, ty, const))
    for hd_name, _, ty in tables:
        out.append("@inline\npub fn %s(i: usize) -> %s:\n    %s[i]\n\n" % (hd_name.lower(), ty, hd_name))
    out.append("pub fn logfact_len() -> usize:\n    LOGFACT.len()\n\n")
    out.append("@inline\npub fn logfact(k: usize) -> f64:\n    LOGFACT[k]\n")
    OUT.write_text("".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
