"""Quantiles at c0 > 0, where the density of a law with a numerator of rank one is infinite at the turning point
x* = -2 sqrt(lam c0), lam = 1/2 or (1 + gamma0^2)/2 with a fixed start: Newton's step is zero there, which is not
convergence, and a search that takes it for one stops at a wrong point."""
import numpy as np
import pytest

from dflimit import dist_cdf, dist_pdf, dist_quantile, dist_quantile_each, perron, trend, volpath

V3 = volpath([0.3, 0.6], [1, 3, 0.7])
DESIGNS = {
    "no terms": (trend(-1), {}),
    "intercept": (trend(0), {}),
    "trend": (trend(1), {}),
    "break": (perron("C", 0.3), {}),
    "GLS": (trend(1), dict(gls=-13.5)),
    "fixed start": (trend(-1), dict(gamma0=1)),
    "no terms, three regimes": (trend(-1), dict(vol=V3)),
    "break, three regimes": (perron("C", 0.3), dict(vol=V3)),
}
RANK_ONE = ["no terms", "GLS", "fixed start", "no terms, three regimes"]
P = np.concatenate([np.geomspace(1e-4, 0.05, 25), np.linspace(0.06, 0.94, 60), 1 - np.geomspace(0.05, 1e-4, 25)])


def check(D, q, p, c, kw):
    """p between the distribution function at q - dq and q + dq, dq = 1e-10 max(1, |q|), to 1e-10."""
    dq = 1e-10 * np.maximum(1, np.abs(q))
    lo, hi = (dist_cdf(D, x, c, shortcuts=False, **kw) for x in (q - dq, q + dq))
    e = np.maximum(lo - p, p - hi)
    j = int(np.argmax(e))
    assert np.all(e <= 1e-10), f"p = {p[j]!r}, q = {q[j]!r}: off by {e[j]:.2g} in F"


def searches(D, p, c, kw):
    for s in (False, True):
        yield dist_quantile(D, p, c, shortcuts=s, **kw)
        yield np.array([dist_quantile(D, float(t), c, shortcuts=s, **kw) for t in p])
        yield dist_quantile_each(D, p, c, shortcuts=s, **kw)


@pytest.mark.parametrize("c", [0, -5])
@pytest.mark.parametrize("c0", [0.5, 1, 2, 5])
@pytest.mark.parametrize("name", DESIGNS)
def test_quantiles(name, c0, c):
    D, kw = DESIGNS[name]
    kw = dict(kw, c0=c0)
    for q in searches(D, P, c, kw):
        check(D, q, P, c, kw)


@pytest.mark.parametrize("c", [0, -5])
@pytest.mark.parametrize("xs", [-0.5, -1.25, -1.5, -2.0, -2.5, -3.0])
@pytest.mark.parametrize("name", RANK_ONE)
def test_the_search_meets_the_turning_point(name, xs, c):
    """c0 such that x* is the start of the search (-1.5) or a point that its bracket tries, and p at and beside F(x*)."""
    D, kw = DESIGNS[name]
    kw = dict(kw, c0=xs ** 2 / (4 if name == "fixed start" else 2))
    assert dist_pdf(D, xs, c, **kw) == np.inf
    ps = dist_cdf(D, xs, c, shortcuts=False, **kw)
    d = 10.0 ** np.arange(-15, -1, 2)
    p = np.concatenate([P, [ps], ps - d, ps + d])
    p = p[(p > 0) & (p < 1)]
    for q in searches(D, p, c, kw):
        check(D, q, p, c, kw)
    check(D, dist_quantile(D, p, c, x0=xs, **kw), p, c, kw)            # (the search begins at x*)
