"""A value of the t-ratio's distribution depends on the law and the argument only: the same bits from fresh caches, after
many other evaluations of the same law, from several threads, and after the caches were emptied."""
import threading

import numpy as np
import pytest

from dflimit import (detrend_first, dist_cdf, dist_pdf, dist_quantile, empty_caches, ltratio_threads, perron, trend,
                     volpath)

V3 = volpath([0.3, 0.6], [1, 3, 0.7])
V60 = volpath(np.arange(1, 60) / 60, np.exp(np.sin(1.7 * np.arange(60))))
LAWS = {
    "no terms": (trend(-1), 0, {}),
    "trend": (trend(1), 0, {}),
    "trend, c0 = c": (trend(1), -10, dict(c0=-10)),
    "trend, c0 > 0": (trend(1), -3, dict(c0=5)),
    "trend, GLS": (trend(1), -5, dict(gls=-13.5)),
    "trend, fixed start": (trend(1), -10, dict(gamma0=1.5)),
    "intercept, stationary start": (trend(0), -5, dict(start="stationary")),
    "break, three regimes": (perron("C", 0.3), -3, dict(vol=V3)),
    "break, 60 regimes": (perron("C", 0.3), 0, dict(vol=V60)),
    "break, detrended first": (detrend_first(perron("B", 0.4)), 0, {}),
}
F, f, Q = (0, 1, 2)
FUNS = {F: dist_cdf, f: dist_pdf, Q: dist_quantile}
X = [-5.0, -3.41, -2.5, -0.7, 0.0, 1.3]
P = [0.001, 0.05, 0.5, 0.95]
CHECKS = [(k, x) for k in (F, f) for x in X] + [(Q, p) for p in P]


@pytest.mark.parametrize("workers", [1, 4], ids=["one worker", "four workers"])
@pytest.mark.parametrize("name", LAWS)
def test_same_bits_whatever_was_computed_before(name, workers):
    D, c, kw = LAWS[name]

    def value(k, x):
        return FUNS[k](D, x, c, **kw)

    old = ltratio_threads()
    ltratio_threads(workers)
    try:
        ref = {}
        for ch in CHECKS:                            # each value alone, from fresh caches
            empty_caches()
            ref[ch] = value(*ch)
        rng = np.random.default_rng(20261231)
        differ = []

        def compare(when, order):
            for j in order:
                v = value(*CHECKS[j])
                if v != ref[CHECKS[j]]:
                    differ.append((when, "FfQ"[CHECKS[j][0]], CHECKS[j][1], v - ref[CHECKS[j]]))

        # after many other values of the same law, scalars and vectors, in a shuffled order
        empty_caches()
        others = [(F, x) for x in rng.uniform(-9, 4, 70)] + [(f, x) for x in rng.uniform(-9, 4, 70)]
        others += [(Q, p) for p in rng.uniform(0.001, 0.999, 40)]
        others += [(F, rng.uniform(-9, 4, 300)), (f, rng.uniform(-9, 4, 300))]
        for j in rng.permutation(len(others)):
            value(*others[j])
        compare("after other values", rng.permutation(len(CHECKS)))
        # the points in one vector, on the cached law and from fresh caches
        for when in ("in a vector, cached", "in a vector, fresh"):
            for k, pts in ((F, X), (f, X), (Q, P)):
                differ += [(when, "FfQ"[k], x, v - ref[k, x]) for x, v in zip(pts, value(k, pts)) if v != ref[k, x]]
            empty_caches()
        # from several threads of the caller, beginning with a new law
        orders = [rng.permutation(len(CHECKS)) for _ in range(4)]
        ts = [threading.Thread(target=compare, args=("from threads", o)) for o in orders]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        # and after the caches were emptied
        empty_caches()
        compare("after emptying", rng.permutation(len(CHECKS)))
        assert not differ, f"{len(differ)} values differ: {differ[:6]}"
    finally:
        ltratio_threads(old)
        empty_caches()


# laws of which a part of the values is handed on to the old engines: the design, c, c0, gamma0, a point that is handed on, and
# the ends of a stretch of arguments that is not (c gamma0 below 100, the shortcuts' polynomials are taken there)
HANDED = {
    "level break": (perron("A", 0.5), 3.2861705049872398, 13.299029264599085, -29.609855579017719, -6.0, (5, 7)),
    "intercept": (trend(0), 3.25, 11.92, 27.19, -6.0, (3, 5)),
    "trend": (trend(1), 2.654, 14.62, -36.45, -6.0, (29, 31)),
}


@pytest.mark.parametrize("name", HANDED)
def test_a_long_vector_after_a_value_handed_on(name):
    D, c, c0, g0, z, ends = HANDED[name]
    x = np.linspace(*ends, 450)
    kw = dict(c0=c0, gamma0=g0, shortcuts=True)
    ref = {}
    for fun in (dist_cdf, dist_pdf):
        empty_caches()
        ref[fun] = fun(D, x, c, **kw)
    assert np.any(ref[dist_cdf] != dist_cdf(D, x, c, **dict(kw, shortcuts=False)))         # (the polynomials are taken)
    empty_caches()
    with pytest.warns(RuntimeWarning):                                                      # (handed on)
        dist_cdf(D, z, c, **kw)
    for fun in (dist_cdf, dist_pdf):
        np.testing.assert_array_equal(fun(D, x, c, **kw), ref[fun])
    empty_caches()
