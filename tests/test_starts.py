"""Every start (zero, stationary, fixed) for each of the three t-ratios (one-step, detrend first, GLS), with and without
regimes, GLS detrending with the first observation weighted (Elliott, 1999) and the point-optimal statistic under a
stationary start: the reference values of DFLimit.jl (ref/start_ref.txt, a subset of the file of the C engine's test),
its refusals, the values of the lead paper's tables, and exact relations."""
import collections
import pickle
import re
import warnings

import numpy as np
import pytest

import dflimit
from dflimit import (Design, coef_cdf, detrend_first, dist_cdf, dist_moments, dist_pdf, dist_quantile,
                     lin_cdf, local_power, ltratio_cdf, ltratio_icdf, ltratio_mom, ltratio_pdf, msb_cdf, msb_quantile,
                     mza_cdf, mza_quantile, perron, power_envelope, pt_cdf, pt_envelope, pt_pdf, pt_power, pt_quantile, trend, v_cdf,
                     volpath, weight_first)
from helpers import start_dev, start_file, start_value

D, V, LINES = start_file()
GROUPS = collections.OrderedDict()
for _r in LINES:
    GROUPS.setdefault((_r["tag"], _r["id"]), []).append(_r)

EARLY = Design([0, 0.5, 1], [[[1, 0], [0, 1]], [[0, 0], [0, 1]]], name="a level before the break")
R = Design([0, 1], [[[0.0], [1.0]]], name="r")
ONER = Design([0, 1], [[[1.0], [1.0]]], name="1 + r")
VP = volpath([0.35], [3, 1])
CS = (-5.0, -10.0, -15.0, -20.0)


@pytest.fixture(scope="module", autouse=True)
def _caches():
    yield
    dflimit.empty_caches()


def _words(text):
    """The beginning of a message of the Julia functions, up to the first option or number, which each language writes in
    its own way."""
    text = re.sub(r"^parab: ", "", text)
    return re.split(r" start = |[:;,=|(] ?(?=start|gamma0|\d|\||:|gls|c = )|\d| = ", text)[0].rstrip(" :;,(=")


@pytest.mark.parametrize("k", GROUPS, ids=lambda k: f"{k[0]}-{k[1]}")
def test_reference(k):
    """the values, the NaNs (with a warning) and the refusals of DFLimit.jl"""
    for r in GROUPS[k]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if r["text"] is not None:
                with pytest.raises(ValueError) as e:
                    start_value(r, D, V)
                assert _words(r["text"]) in str(e.value), (r["line"], r["text"], str(e.value))
                continue
            got, want = start_value(r, D, V)
        dev, ok = start_dev(got, want, r["tag"])
        assert ok, f"{r['line']}: {got}, reference {want} (deviation {dev:.2e})"
        if np.isnan(want).any():
            assert any(issubclass(x.category, RuntimeWarning) for x in w), f"{r['line']}: NaN without a warning"


def test_reference_coverage():
    assert len(D) == 42 and len(V) == 5
    val = {(r["id"] // 20, r["start"], r["gls"] is not None, r["vid"] > 0) for r in LINES if r["tag"] == "F" and r["text"] is None}
    for vol in (False, True):
        for start in ("zero", "fixed", "stationary"):
            if vol or start != "zero":                                                 # (one-step, detrend first)
                assert (0, start, False, vol) in val and (1, start, False, vol) in val
            assert (0, start, True, vol) in val or not vol and start == "zero"          # (GLS; ref/det_ref.txt has the zero start)
        assert (2, "stationary", True, vol) in val and (2, "zero", True, vol) in val    # (the first observation weighted)
    assert {r["tag"] for r in LINES} == set("F f Q C L M S s Z z PF Pf PQ PW PE".split())


def close(a, b, tol=6e-5):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


# ------------------------------------------------------------------ the values of the tables, to four digits
def test_power_of_dfgls_under_a_stationary_start():
    q = dist_quantile(trend(0), 0.05, gls=-7)
    close([dist_cdf(trend(0), q, c, gls=-7, start="stationary") for c in CS], [0.1859, 0.4301, 0.6371, 0.7623])
    for G, want in ((trend(1), 0.6884), (perron("C", 0.6), 0.5112)):
        q = dist_quantile(G, 0.05, gls=-13.5)
        close(dist_cdf(G, q, -20, gls=-13.5, start="stationary"), want)


def test_weighted_first_observation():
    for G, cbar, want in ((trend(0), -10, -2.7367), (trend(1), -10, -3.1725), (trend(0), -15, -2.7796), (trend(1), -15, -3.2395),
                          (perron("B", 0.4), -10, -3.5654), (perron("A", 0.5), -10, -3.1725), (perron("C", 0.6), -10, -3.5894)):
        close(dist_quantile(weight_first(G), 0.05, gls=cbar), want)
        close(ltratio_icdf(0.05, weight_first(G), gls=cbar), want)
    for G, want in ((trend(0), [0.1467, 0.3842, 0.6935, 0.9068]), (trend(1), [0.0972, 0.2378, 0.4759, 0.7334])):
        E = weight_first(G); q = dist_quantile(E, 0.05, gls=-10)
        close([dist_cdf(E, q, c, gls=-10, start="stationary") for c in CS], want)
    for G, want in ((perron("B", 0.4), 0.1610), (perron("A", 0.5), 0.2378), (perron("C", 0.6), 0.1598)):
        E = weight_first(G); q = dist_quantile(E, 0.05, gls=-10)
        close(dist_cdf(E, q, -10, gls=-10, start="stationary"), want)


POINTS = {"DU": [1.3105, 4.6452, 9.8667, 16.9439], "DT": [0.7649, 2.8476, 6.1543, 10.6588], "B": [0.5787, 2.1500, 4.6515, 8.0674]}
ENVELOPE = {"DU": [0.1963, 0.5147, 0.8296, 0.9699], "DT": [0.1007, 0.2498, 0.4969, 0.7547], "B": [0.0779, 0.1626, 0.3214, 0.5397]}


@pytest.mark.parametrize("G,k", [(trend(0), "DU"), (trend(1), "DT"), (perron("A", 0.5), "DT"), (perron("B", 0.4), "B"),
                                 (perron("C", 0.6), "B")], ids=["DU", "DT", "A", "B", "C"])
def test_point_optimal_under_a_stationary_start(G, k):
    E = weight_first(G)
    close([pt_quantile(E, 0.05, c) for c in CS], POINTS[k])
    close(pt_envelope(E, CS, start="stationary"), ENVELOPE[k])
    close(power_envelope(CS, E, start="stationary"), ENVELOPE[k])
    b, power = pt_power(E, -10, -10, start="stationary")
    close((b, power), (POINTS[k][1], ENVELOPE[k][1]))


def test_point_optimal_test_against_one_alternative():
    E = weight_first(trend(0))
    close([pt_power(E, -10, c, start="stationary")[1] for c in (-5, -15, -20)], [0.1949, 0.8263, 0.9648])


# ------------------------------------------------------------------ exact relations
def test_exact_relations():
    x = np.array([-3.2, -1.7, -0.4])
    one = volpath([0.35], [1, 1])
    for G, kw in ((trend(1), dict(gls=-10)), (detrend_first(perron("B", 0.4)), {}), (weight_first(trend(1)), dict(gls=-10)), (trend(0), {})):
        for st in (dict(start="stationary"), dict(start="fixed", gamma0=0.5)):
            if G.weighted and st["start"] == "fixed":
                continue
            a = dist_cdf(G, x, -10, **kw, **st)
            close(dist_cdf(G, x, -10, vol=one, **kw, **st), a, 1e-9)                    # (equal variances: no regimes)
            if st["start"] == "fixed":
                close(dist_cdf(G, x, -10, start="fixed", gamma0=-0.5, **kw), a, 1e-9)   # (the sign of the start)
                close(dist_cdf(G, x, -10, gamma0=0.5, **kw), a, 0)                      # (start=None with gamma0: fixed)
            close(ltratio_cdf(x, G, -10, g0=st.get("gamma0", 0), start=st["start"], **kw), a, 0)
    # with an intercept a fixed start drops out at the unit root under GLS detrending; not without one
    a = dist_cdf(trend(1), x, 0, gls=-13.5)
    close(dist_cdf(trend(1), x, 0, gls=-13.5, gamma0=1.5), a, 1e-9)
    assert np.max(np.abs(dist_cdf(R, x, 0, gls=-13.5, gamma0=1.5) - dist_cdf(R, x, 0, gls=-13.5))) > 1e-3
    # Perron's model A under GLS detrending has the law of the linear trend
    close(dist_cdf(perron("A", 0.5), x, -10, gls=-13.5, start="stationary"), dist_cdf(trend(1), x, -10, gls=-13.5, start="stationary"), 1e-9)
    # trend functions that vanish at the origin and a zero start: the weight does not matter
    close(dist_cdf(weight_first(R), x, -10, gls=-10), dist_cdf(R, x, -10, gls=-10), 1e-9)
    # the coefficient statistic: MZ_alpha is n(phi^ - 1) of the GLS detrended series
    for kw in (dict(start="stationary"), dict(gamma0=1.0)):
        g = {("g0" if k == "gamma0" else k): v for k, v in kw.items()}
        close(mza_cdf(trend(1), [-12.0, -5.0], -5, gls=-13.5, **kw), coef_cdf([-12.0, -5.0], trend(1), -5, gls=-13.5, **g), 1e-10)
        q = msb_quantile(trend(1), 0.05, -5, **kw)
        close(msb_cdf(trend(1), q, -5, **kw), 0.05, 1e-8)
        close(msb_cdf(trend(1), q, -5, **kw), v_cdf(trend(1), q * q, -5, gls=-13.5, **kw), 1e-8)
        close(mza_cdf(trend(1), mza_quantile(trend(1), 0.05, -5, **kw), -5, **kw), 0.05, 1e-8)


def test_formula_and_paths_agree():
    """the second evaluation (verified=True, the inversion on paths) where it exists"""
    x = np.array([-3.2, -1.7])
    for G, kw in ((trend(1), dict(gls=-10, start="stationary")), (R, dict(gls=-10, gamma0=1.0)), (detrend_first(trend(1)), dict(gamma0=1.0)),
                  (weight_first(trend(1)), dict(gls=-10, start="stationary")), (trend(1), dict(gls=-10, start="stationary", vol=VP)),
                  (detrend_first(trend(0)), dict(start="stationary", vol=VP))):
        close(dist_cdf(G, x, -5, verified=True, **kw), dist_cdf(G, x, -5, **kw), 1e-9)


# ------------------------------------------------------------------ the design
def test_weight_first_is_not_detrend_first():
    """the statistic is carried to the engine as 0, 1 or 2: a weighted design is not read as one that detrends first"""
    for G in (trend(0), trend(1), perron("B", 0.4)):
        E, F = weight_first(G), detrend_first(G)
        assert (G.first, G.weighted, G._tuple()[-1]) == (False, False, 0)
        assert (F.first, F.weighted, F._tuple()[-1]) == (True, False, 1)
        assert (E.first, E.weighted, E._tuple()[-1]) == (False, True, 2)
        assert len({E, F, G}) == 3
        assert weight_first(E) is E
        assert E.name.endswith("(first observation weighted)") and "the first observation weighted" in repr(E)
        for o in (E, F, G):
            assert pickle.loads(pickle.dumps(o)) == o
        # with gls the weighted design is computed, and the one that detrends first refused; without gls the reverse
        assert abs(dist_cdf(E, -2, gls=-10) - dist_cdf(G, -2, gls=-10)) > 1e-3
        with pytest.raises(ValueError, match="detrends first already"):
            dist_cdf(F, -2, gls=-10)
        with pytest.raises(ValueError, match="give gls = cbar"):
            dist_cdf(E, -2)
        assert 0 < dist_cdf(F, -2) < 1
        assert Design(E.br, E.coef, weighted=True) == E and Design(F.br, F.coef, first=True) == F
    with pytest.raises(ValueError, match="exclude each other"):
        Design([0, 1], [[[1.0]]], first=True, weighted=True)
    with pytest.raises(TypeError):
        Design([0, 1], [[[1.0]]], weighted=2)
    with pytest.raises(TypeError, match="must be a Design"):
        weight_first("DU")
    with pytest.raises(ValueError, match="detrends first already"):
        weight_first(detrend_first(trend(0)))
    with pytest.raises(ValueError, match="has no such regression"):
        detrend_first(weight_first(trend(0)))
    t = trend(0)._tuple()
    for bad in (-1, 3):
        with pytest.raises(ValueError, match="must be 0, 1 or 2"):
            dflimit._engine.design_weight(t[:-1] + (bad,))


# ------------------------------------------------------------------ the refusals
E1 = weight_first(trend(1))
REFUSED = [
    (lambda: dist_cdf(E1, -2, -5), "give gls = cbar"),
    (lambda: ltratio_cdf(-2, E1, -5), "give gls = cbar"),
    (lambda: ltratio_mom(2, E1, -5), "give gls = cbar"),
    (lambda: coef_cdf(-5, E1, -5), "give gls = cbar"),
    (lambda: dist_moments(E1, -5), "give gls = cbar"),
    (lambda: lin_cdf(E1, 0, -2, -5), "give gls = cbar"),
    (lambda: dist_cdf(E1, -2, -5, gls=-10, gamma0=1), "a fixed start that is not zero is not implemented"),
    (lambda: dist_cdf(E1, -2, -5, gls=-10, gamma0=1, vol=VP), "a fixed start that is not zero is not implemented"),
    (lambda: dist_cdf(EARLY, -2, -5, gls=-10, start="stationary"), "the design a level before the break is such a design"),
    (lambda: ltratio_pdf(-2, EARLY, -5, gls=-10, g0=1), "but not for a level that is present only before a break"),
    (lambda: dist_moments(EARLY, -5, gls=-10, start="stationary"), "the design a level before the break is such a design"),
    (lambda: dist_cdf(trend(1), -2, 0, gls=-10, start="stationary"), "needs c < 0"),
    (lambda: dist_cdf(trend(1), -2, -20, gls=-10, gamma0=11), "must be at most 200"),
    (lambda: dist_cdf(trend(1), -2, -20, gls=-10, gamma0=3, c0=-1), "and 50 with c0 != 0"),
    (lambda: dist_cdf(trend(1), -2, -20, gamma0=100, vol=VP), "must be at most 500"),
    (lambda: dist_cdf(trend(1), -2, -5, gamma0=1, vol=VP, verified=True), "does not compute the distribution with a fixed start"),
    (lambda: local_power(trend(1), [-5.0], gls=-10, start="stationary"), "a stationary start needs c < 0"),
    (lambda: msb_cdf(trend(1), 0.2, 0, start="stationary"), "msb_cdf: the stationary start needs c < 0"),
    (lambda: msb_quantile(E1, 0.05, -5, gamma0=1), "a fixed start that is not zero is not implemented"),
    (lambda: pt_cdf(trend(1), 4, -10, -5, start="stationary"), "implemented for the zero start only"),
    (lambda: pt_pdf(trend(1), 4, -10, -5, gamma0=1), "implemented for the zero start only"),
    (lambda: pt_quantile(trend(1), 0.05, -10, start="stationary"), "implemented for the zero start only"),
    (lambda: pt_power(trend(1), -10, -5, start="stationary"), "implemented for the zero start only"),
    (lambda: pt_envelope(trend(1), -5, start="stationary"), "implemented for the zero start only"),
    (lambda: pt_cdf(E1, 4, -10, -5, gamma0=1), "not a fixed start that is not zero"),
    (lambda: pt_cdf(E1, 4, -10, 0, start="stationary"), "the stationary start needs c < 0"),
    (lambda: pt_envelope(E1, -5), 'give start="stationary"'),
    (lambda: pt_quantile(weight_first(EARLY), 0.05, -10), "needs a constant in the span"),
    (lambda: pt_quantile(weight_first(R), 0.05, -10), "needs a constant in the span"),
    (lambda: power_envelope(-5, E1), 'give start="stationary"'),
    (lambda: power_envelope(-5, trend(1), start="stationary"), "implemented for the zero start only"),
    (lambda: power_envelope(-5, "DG", start="stationary"), "apply to a design"),
]


@pytest.mark.parametrize("f,msg", REFUSED)
def test_refused(f, msg):
    with pytest.raises(ValueError, match=re.escape(msg)):
        f()


def test_nan_with_a_warning_where_the_guard_trips():
    # (a law of ref/start_ref.txt: no second method, so NaN and not a value of the engines of before)
    r = next(r for r in LINES if r["tag"] in "Ff" and r["text"] is None and np.isnan(r["a"]).any())
    with pytest.warns(RuntimeWarning, match="NaN"):
        got, _ = start_value(r, D, V)
    assert np.isnan(got).any()


def test_defaults_are_those_of_before():
    """start and gamma0 left out, or the zero start named: the same values"""
    G = trend(1)
    for f in (lambda **k: pt_cdf(G, 5.0, -13.5, -5, **k), lambda **k: pt_quantile(G, 0.05, -13.5, **k), lambda **k: pt_envelope(G, [-5.0], **k)[0],
              lambda **k: pt_power(G, -13.5, -5, **k)[1], lambda **k: mza_cdf(G, -10, -5, **k), lambda **k: mza_quantile(G, 0.05, **k),
              lambda **k: msb_cdf(G, 0.2, -5, **k), lambda **k: msb_quantile(G, 0.05, **k), lambda **k: power_envelope(-5.0, G, **k)):
        a = f()
        assert f(start="zero") == a and f(start="fixed", gamma0=0) == a
    close(pt_quantile(G, 0.05, -13.5), 5.704481449372031, 1e-9)
    close(mza_quantile(G, 0.05), -16.591095285246947, 1e-7)
