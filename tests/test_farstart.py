"""Fixed starts near zero and far from it: the t-ratio's distribution against values computed apart from the engine
(ref/farstart_ref.txt), NaN with a warning where the formula does not reach, and no value from the old engines."""
import collections
import os
import warnings

import numpy as np
import pytest

import dflimit
from dflimit import detrend_first, dist_cdf, dist_cdf_each, dist_pdf, dist_quantile, ltratio_cdf, ltratio_pdf, perron, trend, volpath

V3 = volpath([0.3, 0.7], [1, 2, 0.5])


def design(s):
    if s.startswith("first"):
        return detrend_first(design(s[5:]))
    if s[0] in "ABC":
        return perron(s[0], int(s[1:]) / 10)
    return trend({"none": -1, "mu": 0, "trend": 1, "quad": 2}[s])


def _laws():
    laws = collections.OrderedDict()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref", "farstart_ref.txt")) as fh:
        for line in fh:
            if not line.startswith("#"):
                key, x, F = line.rsplit(None, 2)
                laws.setdefault(key, []).append((float(x), float(F)))
    return laws


LAWS = _laws()


@pytest.fixture(scope="module", autouse=True)
def _caches():
    yield
    dflimit.empty_caches()


def test_number_of_laws():
    assert len(LAWS) == 48


@pytest.mark.parametrize("key", LAWS)
def test_reference(key):
    s, c, g, c0, reg, cbar = key.split()
    D = design(s)
    x, F = np.array(LAWS[key]).T
    kw = dict(c0=float(c0), gamma0=float(g), vol=V3 if reg == "1" else None, gls=float(cbar) or None, shortcuts=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.max(np.abs(dist_cdf(D, x, float(c), **kw) - F)) < 1e-9
        assert abs(dist_quantile(D, F[1], float(c), **kw) - x[1]) < 1e-7 * max(1, abs(x[1]))
        # (the density against the difference quotient of the distribution function, away from its peak at x*)
        y, h = x[0] if key == "none -10 3 10 0 0" else x[1], 1e-3
        G = dist_cdf(D, [y - 2 * h, y - h, y + h, y + 2 * h], float(c), **kw)
        f = (8 * (G[2] - G[1]) - (G[3] - G[0])) / (12 * h)
        assert abs(dist_pdf(D, y, float(c), **kw) / f - 1) < 1e-6


@pytest.mark.parametrize("p,c,c0,g0,x", [(-1, 2.26, 2.26, 34.9, 26), (1, 3.9, 2, 25, 9)])
def test_nan_with_a_warning(p, c, c0, g0, x):
    dflimit.empty_caches()
    for f in (dist_cdf, dist_pdf):
        with pytest.warns(RuntimeWarning, match=rf"gamma0 = {g0}.*NaN is returned"):
            assert np.isnan(f(trend(p), x, c, c0=c0, gamma0=g0))
    cas = {-1: "DK", 1: "DT"}[p]
    for f in (ltratio_cdf, ltratio_pdf):
        with pytest.warns(RuntimeWarning, match="NaN is returned"):
            assert np.isnan(f(x, cas, c, c0, g0))


def test_many_laws():
    """Near and far starts in one call: the values of the calls one at a time."""
    D, g = trend(0), [0, 1, 5, 20, 60]
    x = [dist_quantile(D, 0.3, -10, gamma0=v) for v in g]
    np.testing.assert_array_equal(dist_cdf_each(D, x, -10, gamma0=g), [dist_cdf(D, a, -10, gamma0=v) for a, v in zip(x, g)])


def test_no_longer_refused():
    # (at c = 0.5 and gamma0 = 40 the start's factor overflowed, and no longer does)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = dist_cdf(trend(-1), 26, 0.5, gamma0=40, shortcuts=False)
    assert abs(v - 0.43734164136) < 1e-10


def _startgrid():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref", "startgrid_ref.txt")) as fh:
        return [line.split() for line in fh if not line.startswith("#")]


@pytest.mark.parametrize("s", [s for s in _startgrid() if s[0] != "I"], ids=lambda s: " ".join(s[:7]))
def test_above_the_unit_root(s):
    """The values of DFLimit.jl (a line: tag, design, c, c0, gamma0, cbar, regimes, tolerance, n, n arguments and n values; I: c above
    the limit of the public functions; R: refused at once)."""
    c, c0, g0, cbar, reg, tol, n = map(float, s[2:9])
    D = trend(int(s[1][1:])) if s[1][0] == "t" else perron(s[1][0], float(s[1][2:]))
    kw = dict(c0=c0, gamma0=g0, gls=cbar or None, vol=volpath(0.35, [3, 1]) if reg else None, shortcuts=False)
    c = [c, 2 * c] if reg else c
    dflimit.empty_caches()
    if s[0] == "R":
        with pytest.warns(RuntimeWarning, match="range of double precision"):
            assert np.all(np.isnan(dist_cdf(D, [-1, 0, 2], c, **kw)))
        return
    v = np.array(s[9:], float)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.max(np.abs(dist_cdf(D, v[:int(n)], c, **kw) - v[int(n):])) < tol
        if s[0] == "M":
            F = dist_cdf(D, np.linspace(-8, 8, 161), c, **kw)
            assert np.max(np.maximum.accumulate(F) - F) < 1e-9


def test_number_of_lines():
    t = [s[0] for s in _startgrid()]
    assert len(t) >= 24 and t.count("R") >= 4
