"""The law depends on the span of the trend functions alone: polynomial trends of high order against stored values from
coefficients made in 256 bits (ref/spans_ref.txt); and laws above the unit root, with many trend functions and on the side on
which the parabola turns against the values of DFLimit.jl (ref/nodes_ref.txt)."""
import collections
import os
import warnings

import numpy as np
import pytest

import dflimit
from dflimit import detrend_first, dist_cdf, dist_pdf, fdesign, ltrend, perron, trend, volpath


def _laws(name, n):
    laws = collections.OrderedDict()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref", name)) as fh:
        for line in fh:
            if not line.startswith("#"):
                w = line.split()
                laws.setdefault(tuple(w[:n]), []).append([float(v) for v in w[n:]])
    return laws


SPANS = _laws("spans_ref.txt", 6)
NODES = _laws("nodes_ref.txt", 7)


@pytest.fixture(scope="module", autouse=True)
def _caches():
    yield
    dflimit.empty_caches()


@pytest.mark.parametrize("key", SPANS, ids=" ".join)
def test_orders_3_to_12(key):
    w = key[0]
    p, c, reg, cbar, g0 = map(float, key[1:])
    x, v = np.array(SPANS[key]).T
    kw = dict(gamma0=g0, gls=cbar if cbar else None, vol=volpath([0.4], [1, 2.5]) if reg else None, shortcuts=False)
    for make in (trend,) if w == "first" else (trend, ltrend):
        D = make(int(p))
        D = detrend_first(D) if w == "first" else D
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            G = (dist_pdf if w == "f" else dist_cdf)(D, x, c, **kw)
        assert np.max(np.abs(G - v)) < (1e-8 if w == "f" else 1e-9)


def test_dependent_and_zero_functions():
    def f(D):
        return dist_cdf(D, [-3, -2], -5, shortcuts=False)

    assert abs(dist_cdf(trend(8), -4) - 0.7051) < 5e-5
    a = fdesign(lambda r: [1, np.sin(8 * np.pi * r) ** 2, np.cos(8 * np.pi * r) ** 2])
    assert np.max(np.abs(f(a) - f(fdesign(lambda r: [1, np.cos(16 * np.pi * r)])))) < 1e-11
    assert np.max(np.abs(f(fdesign(lambda r: [1, r, 0])) - f(trend(1)))) < 1e-11


def test_warning_from_order_14():
    dflimit.empty_caches()
    with pytest.warns(RuntimeWarning, match="nearly linearly dependent"):
        v = dist_cdf(trend(15), [-6, -5])
    assert np.max(np.abs(v - dist_cdf(ltrend(15), [-6, -5]))) < 1e-9


def _design(s):
    if s[0] in "tL":
        return (trend if s[0] == "t" else ltrend)(int(s[1:]))
    return perron(s[0], [float(v) for v in s[2:].split(",")])


@pytest.mark.parametrize("key", NODES, ids=" ".join)
def test_against_julia(key):
    c, start, g0, c0, cbar, reg = map(float, key[1:])
    x, F, f = np.array(NODES[key]).T
    kw = dict(start=("zero", "fixed", "stationary")[int(start)], gamma0=g0, gls=cbar if cbar else None,
              vol=volpath([0.3, 0.7], [1, 2, 0.6]) if reg else None, shortcuts=False)
    D = _design(key[0])
    assert np.max(np.abs(dist_cdf(D, x, c, c0=c0, **kw) - F)) < 1e-9
    assert np.max(np.abs(dist_pdf(D, x, c, c0=c0, **kw) - f)) < 1e-9
