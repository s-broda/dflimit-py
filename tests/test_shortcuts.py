"""The two shortcuts of the t-ratio's distribution and their switch (c/dfl_test_short.c of dflimit-matlab and
test/extensions/shortcuts.jl of DFLimit.jl): fixed coefficients for the three laws without a parameter, against 110-bit values
(ref/classical_D?.txt: q, and F(q) for q < 0, 1 - F(q) for q > 0) and against the method; polynomials in q for many arguments
of any other law, against the method; and the switch, for one call and for all."""
import threading
import warnings

import numpy as np
import pytest

import dflimit
from dflimit import (dist_cdf, dist_cdf_each, dist_pdf, dist_quantile, dist_quantile_each, empty_caches, ltratio_cdf,
                     ltratio_icdf, ltratio_pdf, ltratio_threads, perron, trend, volpath)
from helpers import read_ref

eq = np.testing.assert_array_equal
T0, T1 = trend(0), trend(1)


@pytest.fixture(autouse=True)
def on():
    """The shortcuts on, whatever the setting is, and the setting restored."""
    old = dflimit.shortcuts()
    dflimit.shortcuts(True)
    yield
    dflimit.shortcuts(old)


def quantiles_close(a, b, f, tolF):
    """Within 1e-9 in q, or within tolF in F where the density is small."""
    d = np.abs(a - b)
    assert np.all((d <= 1e-9) | (d * f <= tolF)), (d.max(), (d * f).max())


# ---------- the three laws without a parameter ----------
CLASSICAL = [("DK", trend(-1)), ("DU", T0), ("DT", T1)]


@pytest.mark.parametrize("cas, D", CLASSICAL, ids=["DK", "DU", "DT"])
def test_classical(cas, D):
    r = read_ref(f"classical_{cas}.txt")
    q, v = r[:, 0], r[:, 1]
    assert q.size >= 200
    F = dist_cdf(D, q)
    lo = q < 0
    assert np.max(np.abs(np.where(lo, F, 1 - F) - v)) < 1e-15
    assert np.max(np.abs(F[lo] / v[lo] - 1)) < 2e-14                 # (relative, down to 1e-20)
    G = dist_cdf(D, q, shortcuts=False)
    assert np.max(np.abs(F - G)) < 1e-13 and np.any(F != G)
    x = np.concatenate([q, np.random.default_rng(1).uniform(-9, 5, 500)])
    f = dist_pdf(D, x)
    assert np.max(np.abs(f - dist_pdf(D, x, shortcuts=False))) < 2e-11 and np.all(f >= 0)
    assert np.all(np.diff(dist_cdf(D, np.linspace(-45, 45, 90001))) >= 0)
    eq(dist_cdf(D, [-np.inf, np.inf, -1e300, 1e300, np.nan]), [0, 1, 0, 1, np.nan])
    eq(dist_pdf(D, [-np.inf, np.inf, -1e300, 1e300, np.nan]), [0, 0, 0, 0, np.nan])
    F = dist_cdf(D, x)
    eq(F, [dist_cdf(D, y) for y in x])                               # (a vector: the scalar calls)
    p = np.array([1e-10, 1e-8, 1e-5, 0.001, 0.01, 0.05, 0.1, 0.5, 0.9, 0.99, 0.9999, 1 - 1e-7, 1 - 1e-10])
    z = dist_quantile(D, p)
    fz = dist_pdf(D, z)
    assert np.all(np.abs(dist_cdf(D, z) - p) <= 1e-10 * fz + 4e-16)
    quantiles_close(z[2:-2], dist_quantile(D, p[2:-2], shortcuts=False), fz[2:-2], 1e-12)
    # many laws in one call, and the classical names
    eq(dist_cdf_each([D] * x.size, x), F)
    eq(dist_quantile_each([D] * p.size, p), z)
    eq(ltratio_cdf(x, cas), F)
    eq(ltratio_pdf(x, cas), f)
    eq(ltratio_icdf(p, cas), z)
    s = ltratio_icdf(p, cas, info=True)
    eq(s.F, dist_cdf(D, z))


@pytest.mark.parametrize("c, kw", [(-1e-9, {}), (0, dict(c0=1e-9)), (0, dict(gamma0=1e-9)), (0, dict(gls=-7.0)),
                                   (0, dict(vol=volpath([0.5], [1.0, 2.0])))], ids=["c", "c0", "gamma0", "gls", "vol"])
def test_classical_only_without_a_parameter(c, kw):
    """A law with a parameter: few arguments by the method."""
    x = [-3.0, -1.0, 0.7]
    eq(dist_cdf(T0, x, c, **kw), dist_cdf(T0, x, c, shortcuts=False, **kw))
    eq(dist_quantile(T0, 0.05, c, **kw), dist_quantile(T0, 0.05, c, shortcuts=False, **kw))


# ---------- one law by polynomials in q, for many arguments ----------
LAWS = {
    "c = -10": (T1, -10, {}),
    "break": (perron("C", 0.3), -20, {}),
    "level break": (perron("A", 0.5), 0, {}),
    "c0 = 5": (T1, 0, dict(c0=5)),
    "c0 = c": (T0, -5, dict(c0=-5)),
    "fixed start": (T1, -5, dict(gamma0=1)),
    "no terms, c0 = 2": (trend(-1), 1, dict(c0=2)),
    "GLS": (T1, 0, dict(gls=-13.5)),
    "two regimes": (T1, 0, dict(vol=volpath([0.4], [1, 3]))),
}
X = np.concatenate([np.linspace(-9, 5, 3000), [np.nan, np.inf, -np.inf, -2, -60]])


@pytest.mark.parametrize("name", LAWS)
def test_many_arguments(name):
    D, c, kw = LAWS[name]
    G, g = dist_cdf(D, X, c, shortcuts=False, **kw), dist_pdf(D, X, c, shortcuts=False, **kw)
    empty_caches()
    F, f = dist_cdf(D, X, c, **kw), dist_pdf(D, X, c, **kw)
    eq(F[3000:3003], [np.nan, 1, 0])
    assert np.any(F != G) and np.nanmax(np.abs(F - G)) < 2e-12
    ok = np.isfinite(g)
    eq(np.isfinite(f), ok)
    assert np.max(np.abs(f[ok] - g[ok])) < 2e-11
    # few arguments: the method, also after a fit
    u = X[:3000:50]
    a = dist_cdf(D, u, c, **kw)
    eq(a, dist_cdf(D, u, c, shortcuts=False, **kw))
    eq(a, [dist_cdf(D, y, c, **kw) for y in u])
    p = np.linspace(0.001, 0.999, 60)
    q, r = dist_quantile(D, p, c, **kw), dist_quantile(D, p, c, shortcuts=False, **kw)
    quantiles_close(q, r, dist_pdf(D, r, c, shortcuts=False, **kw), 2e-12)
    # the same call again, from empty caches and on other numbers of threads: the same bits
    old = ltratio_threads()
    try:
        for n in (1, 4):
            ltratio_threads(n)
            empty_caches()
            eq(dist_quantile(D, p, c, **kw), q)
            eq(dist_cdf(D, X, c, **kw), F)
            eq(dist_cdf(D, X, c, shortcuts=False, **kw), G)
    finally:
        ltratio_threads(old)
    eq(dist_cdf_each([D], [X], c, **kw)[0], F)
    eq(dist_cdf_each([D], [X], c, shortcuts=False, **kw)[0], G)


# ---------- the switch ----------
P60 = np.linspace(0.01, 0.99, 60)
CALLS = {
    "dist_cdf": lambda **k: dist_cdf(T0, X[:3000], **k),
    "dist_pdf": lambda **k: dist_pdf(T0, X[:3000], **k),
    "dist_quantile": lambda **k: dist_quantile(T0, P60, **k),
    "dist_cdf_each": lambda **k: dist_cdf_each([T0] * 3000, X[:3000], **k),
    "dist_quantile_each": lambda **k: dist_quantile_each([T0] * 60, P60, **k),
    "ltratio_cdf": lambda **k: ltratio_cdf(X[:3000], "DU", **k),
    "ltratio_pdf": lambda **k: ltratio_pdf(X[:3000], "DU", **k),
    "ltratio_icdf": lambda **k: ltratio_icdf(P60, "DU", **k),
    "ltratio_cdf, c = -5": lambda **k: ltratio_cdf(X[:3000], "DU", -5, **k),
    "ltratio_cdf, vol": lambda **k: ltratio_cdf(X[:3000], "DU", vol=volpath([0.4], [1, 3]), **k),
    "ltratio_icdf, vol": lambda **k: ltratio_icdf(P60, "DU", vol=volpath([0.4], [1, 3]), **k),
}


@pytest.mark.parametrize("name", CALLS)
def test_switch(name):
    call = CALLS[name]
    a, b = call(shortcuts=True), call(shortcuts=False)
    assert np.any(a != b)
    eq(call(), a)
    eq(call(shortcuts=None), a)
    assert dflimit.shortcuts() is True                               # (a call's own setting is gone with the call)
    assert dflimit.shortcuts(False) is False and dflimit.shortcuts() is False
    eq(call(), b)
    eq(call(shortcuts=True), a)
    eq(call(), b)
    assert dflimit.shortcuts(True) is True
    eq(call(), a)
    eq(call(shortcuts=np.False_), b)


@pytest.mark.parametrize("setting", [True, False])
def test_an_error_leaves_the_switch(setting):
    dflimit.shortcuts(setting)
    ref = {k: f() for k, f in CALLS.items()}
    sf = volpath([0.4], [1, 3])
    bad = [lambda **k: ltratio_cdf(-2, "DU", 13, **k),                 # (refused by the engine)
           lambda **k: ltratio_cdf(-2, "DU", 13, vol=sf, **k),
           lambda **k: ltratio_icdf(0.05, "DU", 13, **k),
           lambda **k: ltratio_icdf(0.05, "DU", 13, vol=sf, **k),
           lambda **k: ltratio_icdf([0.05, 1.5], "DU", **k),
           lambda **k: dist_cdf(T0, -2, 13, **k),
           lambda **k: dist_quantile(T0, 1.5, **k),
           lambda **k: dist_cdf_each(T0, -2, [0, 13], **k),
           lambda **k: dist_quantile_each(T0, [0.05, 1.5], **k)]
    for f in bad:
        for s in (True, False):
            with pytest.raises(ValueError):
                f(shortcuts=s)
            assert dflimit.shortcuts() is setting
    # (a warning turned into an exception: the guard's, of a fixed start under regimes with NaN returned)
    for s in (True, False):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises((RuntimeWarning, ValueError)):
                ltratio_cdf(-2, "DU", -5, g0=1, vol=sf, verified=True, shortcuts=s)
        assert dflimit.shortcuts() is setting
    for k, f in CALLS.items():
        eq(f(), ref[k])


def test_types():
    for bad in (1, 0, "off", np.array([True])):
        with pytest.raises(TypeError, match="shortcuts"):
            dflimit.shortcuts(bad)
        for f in CALLS.values():
            with pytest.raises(TypeError, match="shortcuts"):
                f(shortcuts=bad)
    assert dflimit.shortcuts() is True


def test_calls_that_take_the_method():
    """verified=True, a quantile with another start or tolerance, and a normal component."""
    b = dist_cdf(T0, -2.86, shortcuts=False)
    assert b != dist_cdf(T0, -2.86)
    assert dist_cdf(T0, -2.86, verified=True) == b == ltratio_cdf(-2.86, "DU", verified=True)
    assert dist_quantile(T0, 0.05, x0=-2) == dist_quantile(T0, 0.05, x0=-2, shortcuts=False)
    assert dist_quantile(T0, 0.05, tol=1e-9) == dist_quantile(T0, 0.05, tol=1e-9, shortcuts=False)
    assert ltratio_icdf(0.05, "DU", tol=1e-9) == ltratio_icdf(0.05, "DU", tol=1e-9, shortcuts=False)
    x = np.linspace(-5, 0, 300)
    eq(dist_cdf(T0, x, rho=0.5, shortcuts=True), dist_cdf(T0, x, rho=0.5, shortcuts=False))
    eq(ltratio_cdf(x, "DU", rho=0.5, shortcuts=True), ltratio_cdf(x, "DU", rho=0.5, shortcuts=False))


def test_threads_with_different_settings():
    """Calls from several Python threads, each with its own setting or none, while another one changes the global setting."""
    ref = {(k, s): f(shortcuts=s) for k, f in CALLS.items() for s in (True, False)}
    wrong, stop = [], threading.Event()

    def explicit(s):
        for _ in range(3):
            for k, f in CALLS.items():
                if not np.array_equal(f(shortcuts=s), ref[k, s]):
                    wrong.append((k, s))

    def unsaid():
        for _ in range(3):
            for k, f in CALLS.items():
                v = f()
                if not (np.array_equal(v, ref[k, True]) or np.array_equal(v, ref[k, False])):
                    wrong.append((k, None))

    def turn():
        s = False
        while not stop.is_set():
            dflimit.shortcuts(s)
            s = not s

    old = ltratio_threads()
    ltratio_threads(4)
    try:
        # (first with the global setting untouched: a call without the keyword follows it, not another thread's keyword)
        ts = [threading.Thread(target=explicit, args=(s,)) for s in (True, False, False)]
        for t in ts:
            t.start()
        for k, f in CALLS.items():
            eq(f(), ref[k, True])
        for t in ts:
            t.join()
        ts = [threading.Thread(target=explicit, args=(s,)) for s in (True, False)] + [threading.Thread(target=unsaid)]
        tt = threading.Thread(target=turn)
        for t in ts + [tt]:
            t.start()
        for t in ts:
            t.join()
        stop.set()
        tt.join()
    finally:
        stop.set()
        ltratio_threads(old)
    assert not wrong
