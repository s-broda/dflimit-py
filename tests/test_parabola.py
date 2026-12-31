"""The t-ratio's distribution functions on the formula along parabolas (the C engine's dfl_par.c, a port of src/DFPar.jl
of DFLimit.jl): the reference values of the Julia branch (ref/par_ref.txt, a subset of c/test/par_ref.txt of
dflimit-matlab), the refusals above c = 12 and of a fixed start above c = 4, the removed keywords, verified=True, a vector c, the point x*, a vector of
points against the scalar calls, and the cache of laws (test/parabola.jl of DFLimit.jl)."""
import math
import os
import warnings

import numpy as np
import pytest

from dflimit import (detrend_first, dist_cdf, dist_pdf, dist_quantile, empty_caches, ltratio_cdf, ltratio_icdf, ltratio_pdf,
                     perron, trend, volpath)
from dflimit._general import _dist_cdf_old as dist_cdf_old, _dist_pdf_old as dist_pdf_old  # (the old functions)
from dflimit._ltratio import _ltratio_cdf_old as ltratio_cdf_old  # (the old functions)

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref", "par_ref.txt")
STARTS = ("zero", "fixed", "stationary")


def _design(tok):
    if tok.startswith("first:"):
        return detrend_first(_design(tok[6:]))
    if tok.startswith("trend:"):
        return trend(int(tok[6:]))
    p = tok.split(":")
    lam = [float(v) for v in p[2:]]
    return perron(p[0][6], lam[0] if len(lam) == 1 else lam)


def _cases():
    cases, vals, guard = {}, {}, set()
    with open(REF) as f:
        for line in f:
            if line.startswith("#"):
                continue
            s = line.split()
            if s[0] == "K":
                cases[s[1]] = dict(K=True, cas=s[2], c=float(s[3]), c0=float(s[4]), g0=float(s[5]))
            elif s[0] == "C":
                r = dict(K=False, D=_design(s[2]), c=float(s[3]), c0=float(s[4]), start=STARTS[int(s[5])], gamma0=float(s[6]),
                         gls=None if s[7] == "NaN" else float(s[7]), vol=None)
                nreg = int(s[8])
                if nreg > 0:
                    v = [float(t) for t in s[9:]]
                    br, om = v[:nreg - 1], v[nreg - 1:2 * nreg - 1]
                    r["vol"] = volpath(br, om)
                    if v[2 * nreg - 1] == 1:
                        r["c"] = v[2 * nreg:3 * nreg]
                cases[s[1]] = r
            elif s[0] in ("F", "f", "Q"):
                vals.setdefault((s[1], s[0]), []).append((float(s[2]), float(s[3])))
            elif s[0] == "N" and int(s[2]) > 0:        # (a law on which the guard hands values to the old engines)
                guard.add(s[1])
    return cases, vals, guard


def _eval(r, kind, x):
    if r["K"]:
        f = {"F": ltratio_cdf, "f": ltratio_pdf, "Q": ltratio_icdf}[kind]
        return f(x, r["cas"], r["c"], r["c0"], r["g0"])
    kw = dict(c0=r["c0"], start=r["start"], gamma0=r["gamma0"], gls=r["gls"], vol=r["vol"])
    if kind == "Q":
        return dist_quantile(r["D"], x, r["c"], **kw)
    return (dist_cdf if kind == "F" else dist_pdf)(r["D"], x, r["c"], **kw)


def test_reference_values_of_dflimit_jl():
    cases, vals, guard = _cases()
    worst = {"F": 0.0, "f": 0.0, "Q": 0.0}
    bad = []
    for (cid, kind), xv in vals.items():
        r = cases[cid]
        x = np.array([a for a, _ in xv]); v = np.array([b for _, b in xv])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = np.atleast_1d(_eval(r, kind, x))
        inf = np.isinf(v) | np.isinf(out)
        with np.errstate(invalid="ignore"):
            d = np.where(inf, np.where(v == out, 0.0, np.inf), np.abs(out - v) / (1.0 if kind == "F" else np.maximum(1.0, np.abs(np.where(inf, 0, v)))))
        tol = np.full(d.shape, 1e-9 if kind == "Q" else 1e-10)
        # (the density in the gap |x| < 0.1 of a fixed start with |c gamma0| >= 25: noise of order 1e-8 in both engines)
        if kind == "f" and not r["K"] and r["start"] == "fixed" and abs(np.ravel(r["c"])[0] * r["gamma0"]) >= 25:
            tol[np.abs(x) < 0.1] = 1e-9
        # (a law on which the guard hands values to the old engines: those values differ between platforms by more than
        # 1e-10, 1.5e-10 for an intercept with c = -150, gamma0 = 1 on Linux and on Intel; the old engines' tolerances)
        if cid in guard:
            tol[:] = 1e-6 if kind == "Q" else 1e-8
        # (a fixed start with |c gamma0| >= 750: the rounding of the transform is amplified by a factor of order 1e7, and
        # where the density is zero to that accuracy the values are noise of order 1e-9 that differs with the platform's
        # library, by up to 1.5e-9 on Windows; the same tolerances)
        if not r["K"] and r["start"] == "fixed" and abs(np.ravel(r["c"])[0] * r["gamma0"]) >= 750:
            tol[:] = 1e-6 if kind == "Q" else 1e-8
        if np.any(tol < 1e-9):
            worst[kind] = max(worst[kind], float(np.max(d[tol < 1e-9])))
        for k in np.nonzero(~(d <= tol))[0]:
            # (an error in a quantile is the error in F divided by the density, so in the far tails, where the density is tiny,
            # rounding in F alone moves q by more than 1e-9: such a quantile passes if |dq| f(q) is within F's tolerance)
            if kind == "Q" and abs(out[k] - v[k]) * _eval(r, "f", v[k]) <= 1e-10:
                continue
            bad.append((cid, kind, x[k], d[k]))
    assert not bad, bad[:10]
    assert worst["F"] < 1e-10


SREF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref", "shift_ref.txt")


def test_shift_reference_values_of_dflimit_jl():
    """A normal component by the shift of the argument (ref/shift_ref.txt: 30 laws of rho tau_c0 + sqrt(1 - rho^2) Z, F
    and f on 14 points and four quantiles), by dist_* with rho, whose method "auto" takes the shift on every one of them,
    and by ltratio_* with the design: F within 1e-10, f within 1e-10 max(1, |f|), quantiles within 1e-9 max(1, |q|)."""
    cases, vals, rho = {}, {}, {}
    with open(SREF) as f:
        for line in f:
            if line.startswith("#"):
                continue
            s = line.split()
            if s[0] == "C":
                cases[s[1]] = dict(D=_design(s[2]), c=float(s[3]), c0=float(s[4]), start=STARTS[int(s[5])], gamma0=float(s[6]))
            elif s[0] == "H":
                rho[s[1]] = float(s[2])
            elif s[0] in ("F", "f", "Q"):
                vals.setdefault((s[1], s[0]), []).append((float(s[2]), float(s[3])))
    worst = {"F": 0.0, "f": 0.0, "Q": 0.0}
    bad = []
    for (cid, kind), xv in vals.items():
        r = cases[cid]
        x = np.array([a for a, _ in xv]); v = np.array([b for _, b in xv])
        kw = dict(c0=r["c0"], start=r["start"], gamma0=r["gamma0"], rho=rho[cid])
        empty_caches()
        a = (dist_quantile if kind == "Q" else dist_cdf if kind == "F" else dist_pdf)(r["D"], x, r["c"], **kw)
        lf = {"F": ltratio_cdf, "f": ltratio_pdf, "Q": ltratio_icdf}[kind]
        b = lf(x, r["D"], r["c"], r["c0"], r["gamma0"], start=r["start"], rho=rho[cid])
        for out in (np.atleast_1d(a), np.atleast_1d(b)):
            d = np.abs(out - v) / (1.0 if kind == "F" else np.maximum(1.0, np.abs(v)))
            worst[kind] = max(worst[kind], float(np.max(d)))
            for k in np.nonzero(~(d <= (1e-9 if kind == "Q" else 1e-10)))[0]:
                bad.append((cid, kind, x[k], d[k]))
    assert not bad, bad[:10]
    assert worst["F"] < 1e-10


def test_shift_rule_and_the_parabola_region():
    """method "auto" takes the shift of the argument (the values of "shift" by name), a vector against the scalar calls,
    the quantile, verified=True the rule of before (the lines here), "shift" refused outside the formula's range, the
    reflection, small rho against the normal average; the parabola region on the formula."""
    from dflimit import cadf_c0, ltratio_region
    D = trend(1); c0 = cadf_c0(-10, 0.7); xs = np.linspace(-5, 2, 40)
    Fa = dist_cdf(D, xs, -10, c0=c0, rho=0.7)
    assert np.array_equal(Fa, dist_cdf(D, xs, -10, c0=c0, rho=0.7, method="shift"))
    assert np.array_equal(Fa, np.array([dist_cdf(D, y, -10, c0=c0, rho=0.7) for y in xs]))
    assert np.max(np.abs(Fa[::5] - dist_cdf(D, xs[::5], -10, c0=c0, rho=0.7, method="lines"))) < 1e-10
    q = dist_quantile(D, 0.05, -10, c0=c0, rho=0.7)
    assert abs(dist_cdf(D, q, -10, c0=c0, rho=0.7) - 0.05) < 1e-10
    x3 = np.array([-3.0, -1.5, 0.5])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Fv = dist_cdf(trend(0), x3, -5, rho=0.7, verified=True)
    assert np.array_equal(Fv, dist_cdf(trend(0), x3, -5, rho=0.7, method="lines"))
    for f in (lambda: dist_cdf(trend(0), -2, 13, rho=0.5, method="shift"),
              lambda: dist_cdf(trend(0), -2, 4.5, start="fixed", gamma0=1, rho=0.5, method="shift"),
              lambda: dist_quantile(trend(0), 0.05, -1e-5, start="stationary", rho=0.5, method="shift")):
        with pytest.raises(ValueError, match="method = 'shift'"):
            f()
    assert np.array_equal(ltratio_cdf(x3, "DU", -5, rho=0.5), ltratio_cdf(x3, "DU", -5, rho=0.5, method="shift"))
    assert np.max(np.abs(dist_cdf(D, x3, -5, c0=2, rho=-0.7) - (1 - dist_cdf(D, -x3, -5, c0=2, rho=0.7)))) < 1e-15
    assert np.max(np.abs(dist_cdf(trend(0), x3, 0, rho=0.01) - dist_cdf(trend(0), x3, 0, rho=0.01, method="mixture"))) < 1e-9
    P1 = ltratio_region({"type": "parabola", "x": -3.0}, trend(0), -5)
    assert P1 == dist_cdf(trend(0), -3.0, -5)
    P2 = ltratio_region({"type": "parabola", "x": -1.0, "c0": 3.0}, trend(0), -5, start="stationary")
    assert P2 == dist_cdf(trend(0), -1.0, -5, c0=3.0, start="stationary")
    assert abs(P1 - dist_cdf_old(trend(0), -3.0, -5)) < 1e-10


def test_refusal_above_12_and_the_removed_keywords():
    msg = "the distribution is computed for c <= 12"
    for f in (lambda: dist_cdf(trend(0), -2, 12.5), lambda: dist_pdf(trend(1), 0, 13, c0=13), lambda: dist_quantile(trend(-1), 0.5, 20),
              lambda: ltratio_cdf(0, "DK", 16), lambda: ltratio_pdf(0, perron("C", 0.5), 14), lambda: ltratio_icdf(0.05, "DU", 30),
              lambda: dist_cdf(trend(0), -2, [0, 13], vol=volpath([0.5], [1, 2]))):
        with pytest.raises(ValueError, match=msg):
            f()
    assert math.isfinite(ltratio_cdf(0.5, "DK", 12, c0=12))
    for k, v in (("method", "single"), ("engine", "classical")):
        for f in (lambda: ltratio_cdf(-2, "DU", -5, **{k: v}), lambda: ltratio_icdf(0.05, "DU", **{k: v}),
                  lambda: ltratio_pdf(-2, trend(2), -5, **{k: v})):
            with pytest.raises(ValueError, match=f"the keyword {k} was removed"):
                f()
    with pytest.raises(ValueError, match="the keyword method was removed"):
        dist_cdf(trend(0), -2, -5, method="paths")
    with pytest.raises(TypeError, match="engine"):
        dist_cdf(trend(0), -2, -5, engine="general")
    with pytest.raises(ValueError, match="verified = 1 only"):
        dist_cdf(trend(0), -2, -5, rule="present")
    # (a normal component: the old engines with their method)
    x = np.array([-2.0, 0.5])
    assert np.array_equal(ltratio_cdf(x, "DU", -5, rho=0.5, method="mixture"), ltratio_cdf_old(x, "DU", -5, rho=0.5, method="mixture"))


def test_fixed_start_above_4_is_refused():
    msg = "with a fixed start the distribution is computed for c <= 4"
    for f in (lambda: dist_cdf(trend(0), -2, 4.5, start="fixed", gamma0=0.5), lambda: dist_pdf(trend(1), 0, 9, start="fixed", gamma0=-1),
              lambda: dist_quantile(trend(-1), 0.5, 4.5, start="fixed", gamma0=2), lambda: ltratio_cdf(0, "DK", 5, g0=1),
              lambda: ltratio_pdf(0, perron("C", 0.5), 6, g0=0.3), lambda: ltratio_icdf(0.05, "DT", 4.01, g0=1.5),
              lambda: dist_cdf(trend(0), -2, [-2, 5], start="fixed", gamma0=1, vol=volpath([0.5], [1, 2]))):
        with pytest.raises(ValueError, match=msg):
            f()
    assert math.isfinite(ltratio_cdf(0.5, "DU", 4, g0=1.5))
    x = np.array([-2.0, 0.5])
    assert np.array_equal(dist_cdf(trend(0), x, 9, start="fixed", gamma0=0), dist_cdf(trend(0), x, 9))
    # (the old functions keep their range; the old engine's own warning that it may be off by 1e-5 there is expected)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert math.isfinite(dist_cdf_old(trend(0), -2, 5, start="fixed", gamma0=1))


def test_verified():
    x = np.array([-3.0, -2.0, -1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F = ltratio_cdf(x, "DU", -5, verified=True)
        G = dist_cdf(perron("C", 0.5), x, -5, verified=True)
        q = dist_quantile(trend(1), 0.05, -5, verified=True)
        q2 = ltratio_icdf(0.05, "DT", -5, verified=True)
    assert np.array_equal(F, ltratio_cdf(x, "DU", -5))
    assert np.max(np.abs(F - ltratio_cdf_old(x, "DU", -5, verified=True, engine="classical"))) < 1e-9
    assert np.array_equal(G, dist_cdf(perron("C", 0.5), x, -5))
    assert abs(dist_cdf_old(trend(1), q, -5) - 0.05) < 1e-9 and q2 == q
    with pytest.raises(ValueError, match="no second evaluation"):
        ltratio_cdf(-2, "DK", 0, g0=2.5, verified=True)
    assert math.isfinite(ltratio_cdf(-2, "DK", 0, g0=2.5))


def test_vector_c_xstar_threads_and_cache():
    V = volpath([0.3, 0.7], [1, 2, 0.5]); cv = [-5.0, 0.0, -20.0]; xs = np.array([-4.0, -2.5, -1.0, 0.5])
    for D in (trend(0), trend(1), perron("C", 0.5)):
        assert np.max(np.abs(dist_cdf(D, xs, cv, vol=V) - dist_cdf_old(D, xs, cv, vol=V))) < 1e-10
        assert np.max(np.abs(dist_pdf(D, xs, cv, vol=V) - dist_pdf_old(D, xs, cv, vol=V))) < 1e-9
    assert np.array_equal(ltratio_cdf(xs, "DU", cv, vol=V), dist_cdf(trend(0), xs, cv, vol=V))
    xx = np.array([-2 * (1 - 1e-3), -2.0, -2 * (1 + 1e-3), -4.0, -1.0, -0.05])
    F = dist_cdf(trend(-1), xx, 0, c0=2); f = dist_pdf(trend(-1), xx, 0, c0=2)
    Fc = np.array([ltratio_cdf_old(x, "DK", 0, c0=2, engine="classical") for x in xx])
    assert np.max(np.abs(F - Fc)) < 1e-10
    assert f[1] == math.inf and np.all(np.isfinite(np.delete(f, 1)))
    assert ltratio_pdf(-2 * math.sqrt(2), "DK", 0, c0=2, g0=1) == math.inf
    x200 = np.linspace(-4, 1, 200)
    for D, c, c0, st in ((trend(0), -5, 0, None), (trend(-1), 0, 2, None), (trend(1), -10, 0, "stationary")):
        empty_caches()
        Fv = dist_cdf(D, x200, c, c0=c0, start=st)
        assert np.array_equal(Fv, np.array([dist_cdf(D, x, c, c0=c0, start=st) for x in x200]))
    a = ltratio_cdf(-2, "DT", -7)
    for c in range(-1, -13, -1):
        ltratio_cdf(-2, "DT", c)
    empty_caches()
    assert ltratio_cdf(-2, "DT", -7) == a == ltratio_cdf(-2, trend(1), -7)
