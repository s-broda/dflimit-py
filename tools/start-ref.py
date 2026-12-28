#!/usr/bin/env python3
"""tools/start-ref.py: copy a subset of the reference values of the starts into the package's tests.

    python tools/start-ref.py /path/to/dflimit-matlab

The script only reads the dflimit-matlab checkout.  Its file c/test/start_ref.txt (the values of DFLimit.jl for every
start with each of the three t-ratios, with and without regimes, for GLS detrending with the first observation weighted
and for the point-optimal statistic, written by c/test/start_ref.jl, and the test of the C engine, c/dfl_test_start.c)
is copied line by line, unchanged, into tests/ref/start_ref.txt: every design (D) and path of regimes (V), every line of
the companions (all tags but F, f and T), and of the distribution function and the density (F, f) the first line of
every combination of the design, the start, GLS or least squares, regimes or none, c0 zero or not, and the outcome (a
value, NaN, or a refusal by the beginning of its message), without the starts above MAXG (NaN after a long
computation in the engine of before).  The lines T (the switching point t*, a layer that the
package does not reach) are left out, and so are the refusals of the engines of before ('other'), which are errors of
the Julia functions behind the formula and not refusals of a case.
"""
import os
import re
import subprocess
import sys

MAXG = 50.0


def key(line):
    """The combination of an F or f line."""
    head, _, text = line.partition(" | ")
    v = head.split()
    out = re.sub(r"[-0-9.]+", "#", text)[:60] if text else ("NaN" if v[-1] == "NaN" else "")
    return v[0], v[1], v[2] != "0", v[3], v[5] != "NaN", float(v[6]) != 0, out


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python tools/start-ref.py /path/to/dflimit-matlab")
    up = os.path.abspath(sys.argv[1])
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dst = os.path.join(pkg, "tests", "ref", "start_ref.txt")
    try:
        commit = subprocess.run(["git", "--no-optional-locks", "-C", up, "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    out, seen, total, kept = [], set(), 0, 0
    with open(os.path.join(up, "c", "test", "start_ref.txt")) as fh:
        for line in fh:
            tag = line.split(" ", 1)[0]
            if tag.strip() in ("", "#", "T"):
                continue
            if tag in ("D", "V"):
                out.append(line)
                continue
            total += 1
            if tag in ("F", "f"):
                k = key(line)
                if k in seen or k[-1].startswith("other") or abs(float(line.split()[4])) > MAXG:
                    continue
                seen.add(k)
            kept += 1
            out.append(line)
    head = [f"# a subset of c/test/start_ref.txt of dflimit-matlab (commit {commit}): values of DFLimit.jl, copied unchanged by\n",
            f"# tools/start-ref.py: {kept} of {total} lines; the tags are explained in the header of c/test/start_ref.jl there\n"]
    with open(dst, "w", newline="\n") as fh:
        fh.writelines(head + out)
    print(f"wrote {dst}: {kept} of {total} lines")


if __name__ == "__main__":
    main()
