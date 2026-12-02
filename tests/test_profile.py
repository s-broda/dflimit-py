"""The regimes by two sweeps (the C engine's transform under volatility and persistence regimes whose cost is linear in
the number of regimes, taken from six regimes on) and `variance_profile`, the variance path estimated from a series with
one regime per observation, against the values of the Julia engine DFLimit.jl (ref/step_ref.txt, a subset of
c/test/step_ref.txt of dflimit-matlab, written by its c/test/step_ref.jl; the cases of test/extensions/order_n.jl and
test/extensions/profile.jl of DFLimit.jl) and against a hand computation of the rule (tests/testthat/test-profile.R of
the R package). The Treasury bill rate of the lead paper's illustration is ref/tb3ms.txt (681 observations). The tags
sdval, sdlit and ststar of the reference file (the transform and t_*) are layers of the engine that the package does not
reach and are not copied."""
import math
import os

import numpy as np
import pytest
from dflimit._general import _dist_cdf_old as dist_cdf_old, _dist_pdf_old as dist_pdf_old  # (the old functions)
from dflimit._general import _dist_quantile_old as dist_quantile_old  # (the old functions)

import dflimit
from dflimit import (VolPath, detrend_first, dist_cdf, dist_pdf, dist_quantile, perron, trend, variance_profile,
                     volpath)

REFDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref")


def _tb3ms():
    with open(os.path.join(REFDIR, "tb3ms.txt")) as f:
        return np.array([float(ln) for ln in f if ln.strip() and not ln.startswith("#")])


def _lines():
    with open(os.path.join(REFDIR, "step_ref.txt")) as f:
        return [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]


LINES = _lines()
DESIGNS, PATHS, SERIES = {}, {}, {2: _tb3ms()}
for w in LINES:
    if w[0] == "design":
        DESIGNS[int(w[1])] = trend(int(w[3])) if w[2] == "trend" else perron(w[3], [float(v) for v in w[5:5 + int(w[4])]])
    elif w[0] == "path":
        B = int(w[2])
        PATHS[int(w[1])] = volpath(np.arange(1, B) / B, [float(v) for v in w[3:3 + B]])
    elif w[0] == "series":
        SERIES[int(w[1])] = np.array([float(v) for v in w[3:3 + int(w[2])]])
REGIME = [w for w in LINES if w[0] in ("sval", "squant")]
PROF = [w for w in LINES if w[0] == "prof"]
PVAL = [w for w in LINES if w[0] in ("pval", "pquant")]


@pytest.fixture(scope="module", autouse=True)
def _caches():
    yield
    dflimit.empty_caches()


def _design(did, first):
    return detrend_first(DESIGNS[did]) if first else DESIGNS[did]


def _res(code):
    return "null" if code == "0" else "level"


def test_reference_file():
    # (every tag of the file is checked: a new tag of c/test/step_ref.jl is noticed)
    assert {w[0] for w in LINES} == {"design", "path", "series", "sval", "squant", "prof", "pval", "pquant"}
    assert (len(REGIME), len(PROF), len(PVAL)) == (39, 25, 12)
    assert sorted(p.nregimes for p in PATHS.values()) == [18, 55]


@pytest.mark.parametrize("w", REGIME, ids=lambda w: " ".join(w[:5]))
def test_regimes(w):
    """The regime calls at 18 and 55 regimes (<var> = did pid nc c_1..c_nc start gls first)."""
    k = 2 if w[0] == "sval" else 1
    did, pid, nc = int(w[k]), int(w[k + 1]), int(w[k + 2])
    c = [float(v) for v in w[k + 3:k + 3 + nc]]
    j = k + 3 + nc
    st, g, first = w[j], float(w[j + 1]), w[j + 2] == "1"
    D = _design(did, first)
    kw = {"vol": PATHS[pid], "start": "stationary" if st == "2" else "zero"}
    if not math.isnan(g):
        kw["gls"] = g
    r = [float(v) for v in w[j + 3:]]
    if w[0] == "sval":
        nx = int(r[1]); x = np.array(r[2:2 + nx]); ref = np.array(r[3 + nx:3 + 2 * nx]); tol = r[-1]
        f = dist_cdf_old if w[1] == "cdf" else dist_pdf_old
        got = f(D, x, c, c0=r[0], **kw)
    else:
        got = dist_quantile_old(D, r[1], c, c0=r[0], x0=r[2], tol=1e-10, **kw); ref = r[3]; tol = r[4]
    assert np.max(np.abs(np.asarray(got) - ref)) < tol


def test_many_regimes():
    """No cap on the number of regimes: regimes of equal variance are the engine without regimes; a path with every
    regime cut in two is the same path."""
    T1, C5 = trend(1), perron("C", 0.4871)
    B = 661
    V = volpath(np.arange(1, B) / B)
    assert abs(dist_cdf(T1, -3.41, 0, vol=V) - dist_cdf(T1, -3.41, 0)) < 1e-10
    assert abs(dist_cdf(T1, -3.41, -7, start="stationary", vol=V) - dist_cdf(T1, -3.41, -7, start="stationary")) < 1e-10
    assert abs(dist_quantile(T1, 0.05, 0, vol=V, x0=-3.4, tol=1e-10) - dist_quantile(T1, 0.05, 0, x0=-3.4, tol=1e-10)) < 1e-8
    k = np.arange(1, 401)
    om = np.exp(1.3 * np.sin(1.7 * k) + 0.6 * np.cos(0.37 * k * k))
    V1 = volpath(np.arange(1, 400) / 400, om); V2 = volpath(np.arange(1, 800) / 800, np.repeat(om, 2))
    for D, x in ((T1, [-4.6, -3.6, -2.6]), (C5, [-6.0, -5.0, -4.0])):
        F1 = dist_cdf(D, x, 0, vol=V1)
        assert np.max(np.abs(F1 - dist_cdf(D, x, 0, vol=V2))) < 1e-11
        assert np.all(np.diff(F1) > 0) and F1[0] > 0 and F1[-1] < 1


LAM = 342 / 681
CBAR = -17.786784140969
# statistic, design, GLS, p-value at the profile (residuals "null"), 5% point, p-value with residuals "level"
TB = [(-2.499932750929, lambda: trend(1), None, 0.3923450517, -3.86927356, 0.3966617779),
      (-5.263227741431, lambda: perron("C", LAM), None, 0.2174982635, -6.67741169, 0.2028635445),
      (-4.821229928648, lambda: detrend_first(perron("B", LAM)), None, 0.0214146390, -4.38783748, 0.0217446875),
      (-4.526852214234, lambda: perron("B", LAM), CBAR, 0.0192581862, -4.04902412, 0.0197593149)]


@pytest.mark.parametrize("case", TB, ids=["trend(1)", "perron C", "perron B, detrended first", "perron B, GLS"])
def test_treasury_bill(case):
    """The Treasury bill rate of the paper's illustration, 19 lags: the p-values, the 5% points and the p-values with
    residuals "level" at the profile, to 1e-7."""
    tau, Df, g, p, q, pl = case
    y = SERIES[2]; D = Df(); kw = {} if g is None else {"gls": g}
    assert len(y) == 681 and y[0] == 1.47 and y[-1] == 3.0
    V = variance_profile(y, D, lags=19)
    assert isinstance(V, VolPath) and V.nregimes == 681
    assert abs(dist_cdf(D, tau, 0, vol=V, **kw) - p) < 1e-7
    assert abs(dist_quantile(D, 0.05, 0, vol=V, x0=-4, tol=1e-10, **kw) - q) < 1e-7
    assert abs(dist_cdf(D, tau, 0, vol=variance_profile(y, D, lags=19, residuals="level"), **kw) - pl) < 1e-7
    e2 = V.om ** 2
    assert 0.48 < e2[342:378].sum() / e2.sum() < 0.52                     # the 36 months from October 1979


def test_treasury_bill_rule():
    y = SERIES[2]
    Vc = variance_profile(y, perron("C", LAM), lags=19)
    assert Vc.om[342] == Vc.om[343] and np.all(Vc.om[:20] == Vc.om[0])
    assert abs(variance_profile(y, trend(1), lags=19).om[342] - 2.572141545798) < 1e-9
    np.testing.assert_array_equal(Vc.breaks, np.arange(1, 681) / 681)
    assert abs(np.sum(Vc.om ** 2) / 681 - 1) < 1e-13


@pytest.mark.parametrize("w", PVAL, ids=lambda w: " ".join(w[:7]))
def test_treasury_bill_julia(w):
    """The lines pval and pquant: the values of the Julia engine to their tolerances (1e-9 and 1e-8)."""
    D = _design(int(w[2]), w[3] == "1"); g = float(w[4]); kw = {} if math.isnan(g) else {"gls": g}
    r = [float(v) for v in w[7:]]
    V = variance_profile(SERIES[int(w[1])], D, lags=int(w[5]), residuals=_res(w[6]))
    got = dist_cdf(D, r[0], 0, vol=V, **kw) if w[0] == "pval" else dist_quantile(D, r[0], 0, vol=V, x0=r[1], tol=1e-10, **kw)
    assert abs(got - r[-2]) < r[-1]


@pytest.mark.parametrize("w", PROF, ids=lambda w: " ".join(w[:7]))
def test_profile_julia(w):
    """The lines prof: the profile against the values of the Julia engine (the tolerance relative to max |om|)."""
    D = _design(int(w[2]), w[3] == "1")
    m = int(w[6]); om = np.array([float(v) for v in w[7:7 + m]]); tol = float(w[7 + m])
    V = variance_profile(SERIES[int(w[1])], D, lags=int(w[4]), residuals=_res(w[5]))
    assert np.max(np.abs(V.om - om)) < tol * np.max(np.abs(om))


def _resid(X, v):
    """The residuals of the least squares regression of v on the columns of X."""
    return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]


def _byhand(y, X, k, jump):
    """The rule by hand (test/extensions/profile.jl of DFLimit.jl): X the trend functions at t = 1..n (columns), jump the
    observation (from 1) that follows a jump of d (0: none); the squared residuals."""
    n = len(y); dy = np.diff(y); dX = X[1:] - X[:-1]
    dX = dX[:, np.any(dX != 0, axis=0)]
    u = _resid(dX, dy) if dX.shape[1] else dy                         # u[i] belongs to t = i + 2 (from 1)
    e2 = np.zeros(n)
    if k == 0:
        e2[1:] = u ** 2
    else:
        Z = np.column_stack([u[k - j:n - 1 - j] for j in range(1, k + 1)])
        e2[k + 1:] = _resid(Z, u[k:]) ** 2
    if jump > 0:
        e2[jump - 1] = e2[jump]
    e2[:k + 1] = e2[k + 1:2 * k + 2].sum() / (k + 1)
    return e2


def _scaled(e2):
    return np.sqrt(e2 / (e2.sum() / len(e2)))


def _rel(a, b):
    return np.max(np.abs(np.asarray(a) - b)) / np.max(np.abs(b))


def test_known_answer():
    n = 30; t = np.arange(2, n + 1); s = (-1.0) ** t * (1 + t / 10); s -= s.mean()       # increments about their mean
    y = np.cumsum(np.concatenate(([2.0], 0.3 + s)))
    V = variance_profile(y, trend(1))
    assert V.nregimes == n
    np.testing.assert_allclose(V.lam, np.arange(n + 1) / n, rtol=0, atol=1e-15)
    assert _rel(V.om, _scaled(np.concatenate(([s[0] ** 2], s ** 2)))) < 1e-10
    assert abs(np.sum(V.om ** 2) / n - 1) < 1e-13
    # (an intercept alone: the differences themselves)
    assert _rel(variance_profile(y, trend(0)).om, _scaled(np.concatenate(([(0.3 + s[0]) ** 2], (0.3 + s) ** 2)))) < 1e-10
    assert _rel(variance_profile(y, trend(-1)).om, variance_profile(y, trend(0)).om) < 1e-14


@pytest.mark.parametrize("k", [0, 2])
def test_rule_by_hand(k):
    n = 50; t = np.arange(1, n + 1, dtype=float); lam = 0.4; T1 = 20
    y = np.cumsum(np.sin(3.1 * t) + 0.4 * np.cos(0.7 * t * t) + 0.02 * t); y[T1:] += 5.0      # a level shift after 20
    Xt = np.column_stack([np.ones(n), t / n])
    Xc = np.column_stack([np.ones(n), t / n, (t > T1).astype(float), np.maximum(t / n - lam, 0.0)])
    assert _rel(variance_profile(y, trend(1), lags=k).om, _scaled(_byhand(y, Xt, k, 0))) < 1e-9
    Vc = variance_profile(y, perron("C", lam), lags=k)
    assert _rel(Vc.om, _scaled(_byhand(y, Xc, k, T1 + 1))) < 1e-9
    assert Vc.om[T1] == Vc.om[T1 + 1]                                   # the observation after the break takes the next one's
    assert np.all(Vc.om[:k + 1] == Vc.om[0])
    VA = variance_profile(y, perron("A", lam), lags=k)
    assert VA.om[T1] == VA.om[T1 + 1]
    # the size of the shift does not matter (the impulse fits it), nor do a level, a scale or a trend added to the series
    y2 = y.copy(); y2[T1:] -= 17.0
    assert _rel(variance_profile(y2, perron("C", lam), lags=k).om, Vc.om) < 1e-8
    assert _rel(variance_profile(3 * y + 7 + 0.5 * t, perron("C", lam), lags=k).om, Vc.om) < 1e-8
    # the statistic that detrends first has the trend functions of its design
    np.testing.assert_array_equal(variance_profile(y, detrend_first(perron("B", lam)), lags=k).om,
                                  variance_profile(y, perron("B", lam), lags=k).om)


def test_level_by_hand():
    """residuals "level": the one-step regression with the lagged level, an impulse after the break and k lagged
    differences."""
    n = 50; t = np.arange(1, n + 1, dtype=float); lam = 0.4; T1 = 20; k = 2
    y = np.cumsum(np.sin(3.1 * t) + 0.4 * np.cos(0.7 * t * t) + 0.02 * t); y[T1:] += 5.0
    Xc = np.column_stack([np.ones(n), t / n, (t > T1).astype(float), np.maximum(t / n - lam, 0.0)])
    rows = np.arange(k + 2, n + 1)                                       # t = k + 2..n (from 1)
    Z = np.column_stack([Xc[rows - 1], (rows == T1 + 1).astype(float), y[rows - 2]]
                        + [y[rows - 1 - j] - y[rows - 2 - j] for j in range(1, k + 1)])
    e2 = np.zeros(n); e2[rows - 1] = _resid(Z, y[rows - 1] - y[rows - 2]) ** 2
    e2[T1] = e2[T1 + 1]; e2[:k + 1] = e2[k + 1:2 * k + 2].sum() / (k + 1)
    VL = variance_profile(y, perron("C", lam), lags=k, residuals="level")
    assert _rel(VL.om, _scaled(e2)) < 1e-8
    assert np.max(np.abs(VL.om - variance_profile(y, perron("C", lam), lags=k).om)) > 1e-3


Y60 = np.cumsum(np.sin(3.1 * np.arange(1, 61)) + 0.4 * np.cos(0.7 * np.arange(1, 61) ** 2))


@pytest.mark.parametrize("call, exc, frag", [
    # (the refusals of the engine, as in DFLimit.jl)
    (lambda: variance_profile(Y60, trend(1), lags=-1), ValueError, "negative"),
    (lambda: variance_profile(np.append(Y60, np.nan), trend(1)), ValueError, "finite"),
    (lambda: variance_profile(np.append(Y60, np.inf), trend(1)), ValueError, "finite"),
    (lambda: variance_profile(Y60[:12], trend(1), lags=4), ValueError, "too few"),
    (lambda: variance_profile(np.arange(1.0, 41.0), trend(1)), ValueError, "zero"),        # a series without noise
    (lambda: variance_profile(np.arange(1, 41), trend(1)), ValueError, "the residual of observation"),
    # (the Python function's own)
    (lambda: variance_profile(Y60, trend(1), residuals="ols"), ValueError, 'residuals must be "null"'),
    (lambda: variance_profile(Y60, trend(1), residuals=None), ValueError, "residuals must be"),
    (lambda: variance_profile(Y60, trend(1), lags=1.5), TypeError, "lags must be an integer"),
    (lambda: variance_profile(Y60, trend(1), lags=True), TypeError, "lags must be an integer"),
    (lambda: variance_profile(Y60, trend(1), lags=[1, 2]), TypeError, "lags must be an integer"),
    (lambda: variance_profile(Y60.astype(str), trend(1)), TypeError, "numeric vector"),
    (lambda: variance_profile(Y60.reshape(30, 2), trend(1)), TypeError, "numeric vector"),
    (lambda: variance_profile(1.0, trend(1)), TypeError, "numeric vector"),
    (lambda: variance_profile(Y60, "DT"), TypeError, "must be a Design"),
], ids=["negative lags", "nan", "inf", "too few", "no noise", "integers without noise", "residuals ols", "residuals None",
        "lags 1.5", "lags True", "lags list", "strings", "a matrix", "a scalar", "a case code"])
def test_arguments(call, exc, frag):
    with pytest.raises(exc) as e:
        call()
    assert frag in str(e.value)


def test_arguments_accepted():
    T1 = trend(1); ref = variance_profile(Y60, T1, lags=1).om
    assert isinstance(variance_profile(np.round(100 * Y60).astype(int), T1, lags=1), VolPath)
    np.testing.assert_array_equal(variance_profile(list(Y60), T1, lags=1).om, ref)
    np.testing.assert_array_equal(variance_profile(Y60.reshape(-1, 1), T1, lags=1).om, ref)
    np.testing.assert_array_equal(variance_profile(Y60.astype(np.float32).astype(np.float64), T1, lags=np.int64(1)).om,
                                  variance_profile(Y60.astype(np.float32), T1, lags=1).om)
    np.testing.assert_array_equal(variance_profile(Y60, T1, lags=1.0).om, ref)
    np.testing.assert_array_equal(variance_profile(np.column_stack([Y60, Y60])[:, 0], T1, lags=1).om, ref)   # (a strided view)
