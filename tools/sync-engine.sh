#!/bin/sh
# tools/sync-engine.sh: copy the C engine from a checkout of dflimit-matlab, the repository of the MATLAB package that
# holds the C engine, into csrc/ of this package.
#
#   sh tools/sync-engine.sh /path/to/dflimit-matlab
#
# The script only reads the dflimit-matlab checkout.  It
#   1. copies the engine sources of c/ (and c/faddeeva/, flattened into csrc/) into csrc/,
#   2. converts them to LF line endings (a Windows checkout with core.autocrlf=true has CRLF),
#   3. applies the patches in tools/patches/*.patch, if there are any, in name order (a patch is a change that the
#      Python package requires and that should go upstream into c/ of dflimit-matlab; once it is upstream, delete the patch
#      file; there are none at present),
#   4. records the upstream commit in src/dflimit/UPSTREAM (installed with the package).
# Left out: the test programs (dfl_test_*.c), dfl_probe.c, gen_tables.jl, gen_det_tables.jl, the MEX gateway (c/mex/) and
# c/test/ (tools/det-ref.py copies a subset of c/test/det_ref.txt into tests/ref/).
# The Python gateway, src/dflimit/_engine.c, is not part of the copy.  Do not edit the files of csrc/ by hand.
# (The same script as tools/sync-engine.sh of the R package dflimit, with the paths of this package.)
set -e

if [ $# -ne 1 ]; then echo "usage: sh tools/sync-engine.sh /path/to/dflimit-matlab" >&2; exit 2; fi
UP=$(cd "$1" && pwd)
PKG=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$UP/c/dflimit.h" ] || { echo "$UP does not look like a dflimit-matlab checkout (no c/dflimit.h)" >&2; exit 1; }
[ -f "$PKG/pyproject.toml" ] && [ -d "$PKG/src/dflimit" ] || { echo "$PKG is not the package root" >&2; exit 1; }

ENGINE="dflimit.h dfl_lock.h dfl_vmath.h dfl_api.c dfl_double.c dfl_gen.c dfl_gilpelaez.c dfl_mgf.c dfl_moments.c
        dfl_single.c dfl_batch.c dfl_special.c dfl_threads.c tables.c"
# the general engine (any deterministic terms) and the router over the two engines (dfl_det_step.c: the transform under
# regimes by two sweeps and the variance profile of a series; dfl_det_tree.c with its header dfl_det_tree.h: the same
# transform by merged blocks of regimes, several arguments at a time)
GENERAL="dfl_det_int.h dfl_det_api.c dfl_det_design.c dfl_det_inner.c dfl_det_la.c dfl_det_mgf.c dfl_det_paper2.c
         dfl_det_path.c dfl_det_route.c dfl_det_line.c dfl_det_tables.c dfl_det_ext.c dfl_det_step.c
         dfl_det_tree.h dfl_det_tree.c"
# the devices of Bao and Kan (dfl_kan.c includes the templates dfl_kan_jet.h and dfl_kan_logcf.h; dfl_det_kan.c for the
# general engine's transform)
KAN="dfl_kan_int.h dfl_kan.c dfl_kan_jet.h dfl_kan_logcf.h dfl_det_kan.c"
# the t-ratio's distribution by the formula along parabolas (dfl_par.c with the internal header dfl_par_int.h; dfl_par_api.c,
# its user-level functions, the cache of laws and the calls for many laws; dfl_par_batch.c with its header dfl_par_batch.h,
# the parabolic transform at sixteen arguments at a time; dfl_par_nodes.h, its sums over sixteen nodes at a time where the
# parabola turns and above the unit root; dfl_par_short.c with its fixed coefficients dfl_par_coefs.h, the
# shortcuts)
PAR="dfl_par_int.h dfl_par.c dfl_par_batch.h dfl_par_batch.c dfl_par_nodes.h dfl_par_api.c dfl_par_short.c dfl_par_coefs.h"
FADDEEVA="Faddeeva.cc Faddeeva.h faddeeva_shim.cpp"

mkdir -p "$PKG/csrc"
lf() { tr -d '\r' < "$1" > "$2"; }
for f in $ENGINE $GENERAL $KAN $PAR; do lf "$UP/c/$f" "$PKG/csrc/$f"; done
for f in $FADDEEVA; do lf "$UP/c/faddeeva/$f" "$PKG/csrc/$f"; done

# the patches (unified diffs relative to the package root, paths csrc/...)
PATCHES=""
for p in "$PKG"/tools/patches/*.patch; do
    [ -f "$p" ] || continue
    patch -p1 -s --forward --no-backup-if-mismatch -d "$PKG" < "$p"
    PATCHES="$PATCHES $(basename "$p")"
done

# the upstream commit (read-only git commands: --no-optional-locks keeps git from refreshing the index of the checkout)
G="git --no-optional-locks -C $UP"
COMMIT=$($G rev-parse HEAD 2>/dev/null || echo unknown)
CDATE=$($G log -1 --format=%cI 2>/dev/null || echo unknown)
if $G diff --quiet HEAD -- c 2>/dev/null; then DIRTY=no; else DIRTY=yes; fi
{
    echo "# The C engine in csrc/ was copied from dflimit-matlab (its directory c/) by tools/sync-engine.sh"
    echo "upstream_commit: $COMMIT"
    echo "upstream_commit_date: $CDATE"
    echo "upstream_c_modified: $DIRTY"
    echo "patches:$PATCHES"
} > "$PKG/src/dflimit/UPSTREAM"
echo "synced the engine from $UP at $COMMIT (c/ modified: $DIRTY); patches:${PATCHES:- none}"
