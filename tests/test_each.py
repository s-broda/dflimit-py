"""Many laws in one call, dist_cdf_each and dist_quantile_each, against the calls one law at a time (the testset "many laws
in one call" of test/extensions/tree.jl of DFLimit.jl, and the arguments of the Python functions)."""
import math
import threading
import warnings

import numpy as np
import pytest

import dflimit
from dflimit import (detrend_first, dist_cdf, dist_cdf_each, dist_quantile, dist_quantile_each, empty_caches,
                     ltratio_threads, perron, trend, variance_profile, volpath)

T1 = trend(1)
S = np.arange(1, 151)
PATHS = [variance_profile(np.cumsum((1 + S / 50) * np.sin(S ** 2.0 + s)), T1, lags=1) for s in range(1, 13)]
X12 = np.linspace(-4, -1.5, 12)
eq = np.testing.assert_array_equal


@pytest.fixture(params=[1, 4], ids=["one thread", "four threads"])
def threads(request):
    old = ltratio_threads()
    ltratio_threads(request.param)
    empty_caches()
    yield request.param
    ltratio_threads(old)


def test_variance_paths(threads):
    """New laws, more than the cache holds, on cold and warm caches."""
    v = [dist_cdf(T1, x, 0, vol=V) for x, V in zip(X12, PATHS)]
    empty_caches()
    for _ in range(2):
        r = dist_cdf_each(T1, X12, 0, vol=PATHS)
        assert isinstance(r, np.ndarray) and r.dtype == np.float64 and r.shape == (12,)
        eq(r, v)
    q = [dist_quantile(T1, 0.05, 0, vol=V) for V in PATHS[:3]]
    empty_caches()
    eq(dist_quantile_each(T1, 0.05, 0, vol=PATHS[:3]), q)


def test_power_curve(threads):
    cs = np.arange(-10.0, 1.0)
    w = [dist_cdf(T1, -3, c) for c in cs]
    empty_caches()
    eq(dist_cdf_each(T1, -3, cs), w)
    eq(dist_cdf_each(T1, -3, range(-10, 1)), w)
    eq(dist_cdf_each(T1, -3, tuple(cs)), w)


def test_every_argument_a_sequence(threads):
    """Laws that differ in everything: designs, c0, starts, GLS detrending, paths, one c per regime."""
    V = volpath([0.3, 0.6], [1, 3, 0.7])
    C = perron("C", 0.3)
    laws = [(trend(-1), -1.5, 0, 0, 0, None, None), (T1, -3.0, -5, -5, 0, None, None), (T1, -2.5, -7, 0, 1.5, None, None),
            (T1, -2.5, -7, 0, 0, -13.5, None), (C, -4.0, [-3, 0, -10], 0, 0, None, V), (C, -4.0, -3, 0, 0, None, V),
            (detrend_first(perron("B", 0.4)), -3.5, 0, 0, 0, None, PATHS[0]), (C, -4.0, -3, 0, 0, None, V),
            (trend(0), 0.5, 0, 5, 0, None, None), (trend(0), -2.0, -3, 0, 0.5, None, V)]
    D, x, c, c0, g0, gls, vol = map(list, zip(*laws))
    F = [dist_cdf(a, b, e, c0=f, gamma0=g, gls=h, vol=i) for a, b, e, f, g, h, i in laws]
    p = np.linspace(0.05, 0.9, len(laws))
    q = [dist_quantile(a, b, e, c0=f, gamma0=g, gls=h, vol=i) for (a, _, e, f, g, h, i), b in zip(laws, p)]
    empty_caches()
    eq(dist_cdf_each(D, x, c, c0=c0, gamma0=g0, gls=gls, vol=vol), F)
    empty_caches()
    eq(dist_quantile_each(D, p, c, c0=c0, gamma0=g0, gls=gls, vol=vol), q)
    eq(dist_cdf_each(T1, -2.0, [-10, -5], start="stationary"),
       [dist_cdf(T1, -2.0, c, start="stationary") for c in (-10, -5)])
    # (one c for each regime, for two paths; rows of an array)
    cc = np.array([[-3.0, 0, -10], [0, -5, -5]])
    eq(dist_cdf_each(C, -4.0, cc, vol=V), [dist_cdf(C, -4.0, c, vol=V) for c in cc])


def test_equal_laws_and_points(threads):
    a = dist_cdf_each([trend(0), T1, trend(1)], [-2.0, -3.0, -3.5])
    eq(a, np.append(dist_cdf(trend(0), [-2.0]), dist_cdf(T1, [-3.0, -3.5])))
    eq(dist_cdf_each(T1, [-math.inf, math.inf, math.nan, -2.0]), [0, 1, math.nan, dist_cdf(T1, -2.0)])
    eq(dist_cdf_each(T1, X12), dist_cdf(T1, X12))


def test_vector_of_points_for_each_law(threads):
    xs = [-3.0, -2.0]
    r = dist_cdf_each(T1, [xs] * 2, [-5, 0])
    assert isinstance(r, list) and len(r) == 2
    for a, c in zip(r, (-5, 0)):
        eq(a, dist_cdf(T1, xs, c))
    r = dist_cdf_each(T1, [[-3.0], [], [-2.5, -2.0, -1.0]], [-5, 0, 0])                # vectors of several lengths
    assert [a.shape for a in r] == [(1,), (0,), (3,)]
    eq(r[2], dist_cdf(T1, [-2.5, -2.0, -1.0], 0))
    A = np.linspace(-4, -1, 6).reshape(2, 3)
    r = dist_cdf_each(T1, A, [-5, 0])
    assert isinstance(r, np.ndarray) and r.shape == (2, 3)
    eq(r[1], dist_cdf(T1, A[1], 0))


def test_empty():
    assert dist_cdf_each(T1, -3, []).shape == (0,)
    assert dist_quantile_each(T1, [], 0).shape == (0,)
    assert dist_cdf_each([], np.empty(0), 0).dtype == np.float64


def test_warnings_as_the_single_calls():
    """A law that the engine warns about, among others: the warning of the single call, once."""
    kw = dict(c0=-250, gamma0=5)
    with warnings.catch_warnings(record=True) as w1:
        warnings.simplefilter("always")
        a = [dist_cdf(trend(0), -2.0, c, **kw) for c in (-250, -200)]
    empty_caches()
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        b = dist_cdf_each(trend(0), -2.0, [-250, -200], **kw)
    eq(a, b)
    assert {str(w.message) for w in w1} == {str(w.message) for w in w2}
    assert all(w.category is RuntimeWarning and w.filename == __file__ for w in w2)


def test_threads_of_the_caller():
    """Calls from several Python threads (they wait for one another without the GIL)."""
    want = [dist_cdf(T1, x, 0, vol=V) for x, V in zip(X12, PATHS)]
    empty_caches()
    got = [None] * 4

    def run(k):
        got[k] = dist_cdf_each(T1, X12, 0, vol=PATHS)
    ts = [threading.Thread(target=run, args=(k,)) for k in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for g in got:
        eq(g, want)


@pytest.mark.parametrize("call, exc, frag", [
    (lambda: dist_cdf_each(T1, -3, 0), ValueError, "dist_cdf_each: at least one argument must be a sequence"),
    (lambda: dist_quantile_each(T1, 0.05), ValueError, "dist_quantile_each: at least one argument must be a sequence"),
    (lambda: dist_cdf_each(T1, [-3, -2], [0, -1, -2]), ValueError, "there are lengths 2 and 3"),
    (lambda: dist_cdf_each([T1], -3, [0, -1]), ValueError, "there are lengths 1 and 2"),
    (lambda: dist_quantile_each(T1, 1.5, [0, -1]), ValueError, "p must lie in (0, 1)"),
    (lambda: dist_quantile_each(T1, [0.1, math.nan]), ValueError, "p must lie in (0, 1) (law 2 of 2)"),
    (lambda: dist_quantile_each(T1, [[0.1, 0.2]], [0]), ValueError, "the elements of p must be numbers"),
    (lambda: dist_cdf_each(T1, [[-3.0, -2.0], [-1.0]], [0, 13]), ValueError, "(law 2 of 2)"),
    (lambda: dist_cdf_each(T1, [[-3.0, -2.0], -1.0], [0, 1]), ValueError, "all be numbers or all be vectors"),
    (lambda: dist_cdf_each(T1, -3, [[0, -1], [0, 0]]), ValueError, "dist_cdf_each: c is a vector (one value per regime)"),
    (lambda: dist_cdf_each(T1, -3, [[0, -1]], vol=volpath([0.2, 0.3])), ValueError, "one value per regime"),
    (lambda: dist_cdf_each(T1, -3, [0, 1], start="stationary"), ValueError, "stationary"),
    (lambda: dist_cdf_each(T1, -3, [0, -1], gls=[3, None]), ValueError, "GLS detrending needs cbar < 0"),
    (lambda: dist_cdf_each([T1, "DT"], -3), TypeError, "D must be a Design"),
    (lambda: dist_cdf_each("DT", [-3, -2]), TypeError, "D must be a Design"),
    (lambda: dist_cdf_each(T1, ["a", "b"]), TypeError, "x must be numeric"),
    (lambda: dist_cdf_each(T1, -3, [0, None]), TypeError, "c must be a single number"),
    (lambda: dist_cdf_each(T1, -3, 0, vol=[PATHS[0], 1.0]), TypeError, "vol must be a volatility path"),
    (lambda: dist_cdf_each(T1, -3, [0, 1], start=["zero", "zero"]), TypeError, "start must be"),
    (lambda: dist_cdf_each(T1, -3, [0, 1], verified=True), TypeError, "verified"),
])
def test_arguments(call, exc, frag):
    with pytest.raises(exc) as e:
        call()
    assert frag in str(e.value)


def test_exported():
    assert {"dist_cdf_each", "dist_quantile_each"} <= set(dflimit.__all__)
