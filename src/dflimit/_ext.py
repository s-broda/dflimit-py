"""The extensions of the limit (the names of DFLimit.jl): volatility and persistence regimes (`volpath`, the keyword
``vol`` of the t-ratio functions), a normal component (the keyword ``rho``: the covariate-augmented t-ratio and the
predictive regression; `cadf_c0`, `predictive_c0`) and the first seasonal t-ratio of Hylleberg, Engle, Granger and Yoo
(`hegy_t3_cdf`, `hegy_t3_pdf`, `hegy_t3_quantile`), computed by the general engine (csrc/dfl_det_ext.c), and the
variance profile of a series (`variance_profile`, a volatility path with one regime per observation; csrc/dfl_det_step.c,
which also holds the transform under regimes by two sweeps that the engine takes from six regimes on).
"""
import math
import numbers

import numpy as np

from . import _engine
from ._utils import dfl_num, engine_call, f64

SHORT_DOC = """\
shortcuts : {None, True, False}, optional
    Whether this call may take the shortcuts of the t-ratio's distribution, `dflimit.shortcuts` (the three laws without a
    parameter from fixed coefficients, and for many arguments of one law polynomials fitted to the method's values);
    False: every value by the method; ``None``: as `dflimit.shortcuts` has set it, True unless changed."""

VOL_DOC = """\
vol : VolPath, optional
    Volatility and persistence regimes (`volpath`): the limit of the process dJ = c(r) J dr + omega(r) dW with the
    standard deviation omega and, with ``c`` a sequence of one value per regime, the local-to-unity parameter piecewise
    constant between known dates (every c in [-480, 0]; ``method`` "auto" or "paths": the inversion on paths of the
    volatility transform). The detrending and the start are the engine's: least squares or GLS detrending (``gls``),
    the one-step regression or the statistic that detrends first (`detrend_first`), each with a zero start, the
    stationary start of the first regime (``start="stationary"``: J(0) ~ N(0, omega_1^2/(-2 c_1)), which needs c < 0 on
    the first regime) or a fixed start (``gamma0 != 0``). A fixed start under regimes is computed by the formula along
    parabolas alone: the inversion on paths does not compute it, so that ``verified=True`` raises a ``ValueError``; the
    largest \\|c\\| times \\|gamma0\\|/omega_1 (omega scaled) may be at most 500, a ``ValueError`` beyond; and where a
    guard of the formula trips the value is NaN, with a ``RuntimeWarning``. One regime with a scalar ``c`` is the engine
    itself. A path may have any number of regimes: from six on (but for a fixed start) the engine computes the transform by two sweeps over the
    regimes, at a cost linear in their number (below six by the model with a functional per regime, whose cost grows
    with the cube of their number), the same values to rounding, so that a path with one regime per observation, as
    `variance_profile` estimates it from a series, is practical."""

RHO_DOC = """\
rho : float, default 1
    A normal component: the limit rho tau_c0 + sqrt(1 - rho^2) Z with Z standard normal and independent of the
    t-ratio's limit tau_c0, the limit of the covariate-augmented t-ratio of Hansen (1995) at ``c0 = cadf_c0(c, rho, R)``
    and of the t-ratio of the slope in a predictive regression with a regressor local to unity at ``c0 =
    predictive_c0(c, rho, b)``. ``rho`` in [-1, 1]: 1 the t-ratio itself, 0 the standard normal law, a negative ``rho``
    by the reflection; ``method`` "auto", "shift" (the formula along parabolas with the shift of the argument: the
    parabolic transform of the limit is that of tau_c0 at (omega + i (1 - rho^2)/2)/rho^2 up to a real constant, so the
    value at x is the formula along parabolas at x/rho with the transform on the line Im omega = (1 - rho^2)/(2 rho^2),
    on which it is the Poisson average of the real-axis table that the law of tau_c0 holds; a first value costs the
    law's tables, a further one microseconds), "lines" (the inversion on two lines with the normal component in the
    kernel; a zero or stationary start, c <= 0) or "mixture" (the normal average of the t-ratio's distribution function
    on the old engines); "auto" takes the shift of the argument wherever the formula along parabolas covers the law (c
    from -550 to 12, to 4 with a fixed start, to -1e-4 with a stationary start; every ``rho``, ``c0`` and start), and
    outside that range and with ``verified=True`` the rule of before: the lines for 0.1 <= rho^2 <= 0.99 with a zero or
    stationary start at c <= 0, the mixture otherwise. Least squares detrending and the one-step regression; not
    together with ``vol``."""


class VolPath:
    """Volatility regimes: the boundaries ``lam`` (0, the break dates, 1) and the standard deviations ``om`` of the
    innovations on the regimes, scaled so that the integral of omega^2 is one (`volpath`)."""

    def __init__(self, breaks, omega):
        self.breaks = breaks
        self.omega = omega
        self.lam = np.concatenate(([0.0], breaks, [1.0]))
        self.om = omega / math.sqrt(float(np.sum(omega ** 2 * np.diff(self.lam))))

    @property
    def nregimes(self):
        return len(self.om)

    def __repr__(self):
        return f"volpath({list(self.breaks)}, {[round(float(w), 6) for w in self.om]})"

    def _vec(self, c=None):
        """The doubles of the engine: nreg, the break dates, the standard deviations (as given) and the c of the
        regimes (left out: the c of the call)."""
        v = [[self.nregimes], self.breaks, self.omega] + ([] if c is None else [c])
        return np.concatenate([np.asarray(a, dtype=np.float64) for a in v]).tobytes()


def volpath(breaks=(), omega=None):
    """Volatility (and persistence) regimes between known dates.

    With a volatility path the functions take the detrending and the start of the engine (``gls``, `detrend_first`,
    `weight_first`, ``start="stationary"``, the stationary start of the first regime, and a fixed start), and the case
    strings ``"SK"``, ``"SU"``, ``"ST"`` and ``"DG"`` their own.

    Parameters
    ----------
    breaks : array_like
        The interior regime boundaries, strictly increasing in (0, 1) (fractions of the sample); empty: one regime, the
        engine itself.
    omega : array_like, optional
        The standard deviations of the innovations on the ``len(breaks) + 1`` regimes, finite and positive, of any scale
        (they are scaled so that the integral of omega^2 is one; only the ratios matter); default all equal.

    Returns
    -------
    VolPath
        The keyword ``vol`` of `dist_cdf`, `dist_pdf`, `dist_quantile`, `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`
        and `hegy_t3_cdf`, `hegy_t3_pdf`, `hegy_t3_quantile`.

    Examples
    --------
    >>> from dflimit import volpath, dist_cdf, dist_quantile, ltratio_icdf, trend
    >>> V = volpath([0.3], [1, 3])            # the standard deviation triples at 30% of the sample
    >>> dist_cdf(trend(0), -1.5, 0, vol=V)
    0.386893...
    >>> dist_quantile(trend(1), 0.05, 0, vol=V, gls=-13.5)    # DF-GLS (cbar = -13.5) under the variance break
    -2.996681...
    >>> ltratio_icdf(0.05, "SU", -5, vol=V)    # the stationary start of the first regime, J(0) ~ N(0, omega_1^2/10)
    -3.225345...
    """
    br = np.atleast_1d(np.asarray(breaks, dtype=np.float64))
    if not np.all(np.isfinite(br) & (br > 0) & (br < 1)):
        raise ValueError("volpath: the break dates must lie in (0, 1)")
    if br.size > 1 and np.any(np.diff(br) <= 0):
        raise ValueError("volpath: the break dates must be strictly increasing")
    om = np.ones(br.size + 1) if omega is None else np.atleast_1d(np.asarray(omega, dtype=np.float64))
    if om.size != br.size + 1:
        raise ValueError(f"volpath: one standard deviation omega per regime: {br.size + 1} for {br.size} break dates, "
                         f"{om.size} given")
    if not np.all(np.isfinite(om) & (om > 0)):
        raise ValueError("volpath: the standard deviations omega must be finite and positive")
    return VolPath(br, om)


def variance_profile(y, D, *, lags=0, residuals="null"):
    """The variance profile of a series, estimated with one regime per observation.

    The variance profile of the series y = (y_1, ..., y_n) estimated with one regime per observation, for the design D:
    the path ``vol`` at which `dist_cdf`, `dist_pdf`, `dist_quantile`, `ltratio_cdf`, ... compute the limit of the
    t-ratio when the innovation variance changes over the sample in an unknown way (the estimator of the proposition "An
    estimated variance path" of the paper "Exact Limiting Distributions of Unit Root t-Ratios"; with the null hypothesis
    imposed it is the estimator of Cavaliere and Taylor, 2007, Remark 4.1, for trend functions that may break).
    ``lags`` is the number of lagged differences of the regression of the statistic. Computed by the C engine
    (``dfl_variance_profile``).

    ``residuals="null"`` (the default), the unit root imposed, in two steps:

    1. the differences Delta y_t, t = 2..n, are regressed on the differenced trend functions Delta d_t = d(t/n) -
       d((t-1)/n), columns that vanish dropped and the jumps of d left in (a break in the level is an impulse, which
       fits its observation); residuals u_t;
    2. u_t is regressed on its own ``lags`` lags, without other regressors, t = lags + 2..n; residuals e_t;
    3. the squared residual of an observation that follows a jump of d is replaced by that of the next observation, and
       those of the first lags + 1 observations, for which step 2 has none, by the mean of the first lags + 1 it has;
    4. the path has the standard deviation |e_t| on the t-th of n intervals of equal length (`volpath` scales it).

    ``residuals="level"``: the residuals of the one-step regression instead, Delta y_t on the trend functions d(t/n), an
    impulse for each observation that follows a jump of d, the lagged level y_{t-1} and ``lags`` lagged differences, t
    = lags + 2..n, with step 3 as above. It estimates the same profile, but the test then rejects too often in samples
    of the usual size (in the paper's simulation 7.2% at the nominal 5% where "null" gives 5.5%); it is there so that
    the comparison can be reproduced.

    The limit at the estimated profile is computed like that at a known one: from six regimes on the engine computes
    the transform under regimes by two sweeps over the regimes, at a cost linear in their number, so that with several
    hundred observations a first value takes under a second and each further one a few milliseconds. A residual that
    is zero (to rounding) is refused.

    Parameters
    ----------
    y : array_like
        The series, finite numbers (a one-dimensional array; at least 2 lags + K + 6 of them, K the number of trend
        functions of D).
    D : Design
        The design of the statistic (with `detrend_first` the trend functions of its design).
    lags : int, default 0
        The number of lagged differences of the regression of the statistic, a non-negative integer.
    residuals : {"null", "level"}, default "null"
        "null": the unit root imposed; "level": the regression with the lagged level.

    Returns
    -------
    VolPath
        The volatility path with n regimes, the break dates t/n, t = 1..n - 1, and the scaled standard deviations
        ``om``: the keyword ``vol`` of `dist_cdf`, `dist_pdf`, `dist_quantile`, `ltratio_cdf`, `ltratio_pdf` and
        `ltratio_icdf`.

    References
    ----------
    Cavaliere, G. and Taylor, A. M. R. (2007), "Testing for Unit Roots in Time Series Models with Non-Stationary
    Volatility", Journal of Econometrics 140, 919-947.

    Examples
    --------
    >>> import numpy as np
    >>> from dflimit import dist_cdf, perron, variance_profile
    >>> k = np.arange(1, 201)
    >>> y = np.cumsum((np.sin(3.1 * k) + 0.4 * np.cos(0.7 * k * k)) * np.where(k > 120, 3.0, 1.0))   # the standard deviation triples at 60%
    >>> D = perron("C", 0.5)
    >>> V = variance_profile(y, D, lags=4)
    >>> V.nregimes
    200
    >>> dist_cdf(D, -4.5, 0, vol=V)            # the p-value of the t-ratio -4.5 at the profile
    0.034192...
    """
    from ._design import Design
    if not isinstance(residuals, str) or residuals not in ("null", "level"):
        raise ValueError('variance_profile: residuals must be "null" (the unit root imposed) or "level" (the regression '
                         'with the lagged level)')
    if not isinstance(D, Design):
        raise TypeError("D must be a Design (trend, perron, fdesign, ltrend, design_from_matrix, detrend_first, weight_first)")
    if isinstance(lags, np.ndarray) and lags.ndim == 0:
        lags = lags[()]
    if isinstance(lags, (bool, np.bool_)) or not isinstance(lags, numbers.Real) or not (
            math.isfinite(lags) and lags == math.floor(lags) and abs(lags) < 2 ** 31):
        raise TypeError("variance_profile: lags must be an integer")
    try:
        a = np.asarray(y)
    except (TypeError, ValueError):
        raise TypeError("variance_profile: the series y must be a numeric vector") from None
    if a.dtype.kind not in "iuf" or a.ndim == 0 or sum(s > 1 for s in a.shape) > 1:
        raise TypeError("variance_profile: the series y must be a numeric vector")
    yv = np.ascontiguousarray(a, dtype=np.float64).ravel()
    br, om = engine_call(_engine.profile, yv.tobytes(), D._tuple(), int(lags), 0 if residuals == "null" else 1)
    return volpath(f64(br).copy(), f64(om).copy())


def _rho(rho, fn):
    if isinstance(rho, (bool, np.bool_)) or not isinstance(rho, numbers.Real):
        raise TypeError(f"{fn}: rho must be a number")
    rho = float(rho)
    if not (math.isfinite(rho) and -1 <= rho <= 1 and rho != 0):
        raise ValueError(f"{fn}: rho must lie in [-1, 1] and not be 0")
    return rho


def cadf_c0(c, rho, R=None):
    """The local null value of the covariate-augmented Dickey-Fuller t-ratio of Hansen (1995): c (1 - 1/(rho R)).

    ``rho`` the long-run correlation of the innovation of the series and the error of the augmented regression, ``R``
    the ratio of their long-run standard deviations (``abs(rho)``, the default, for the well-specified regression;
    Hansen's rho^2 and R^2 are the squares); zero at c = 0. With ``rho`` and ``c0 = cadf_c0(c, rho, R)`` the t-ratio
    functions give the limit of the statistic, rho tau_c0 + sqrt(1 - rho^2) Z.

    >>> from dflimit import cadf_c0
    >>> round(cadf_c0(-5, 0.5 ** 0.5), 12)     # -c (1 - rho^2)/rho^2 when R = rho
    5.0
    """
    rho = _rho(rho, "cadf_c0")
    R = abs(rho) if R is None else R
    if isinstance(R, (bool, np.bool_)) or not isinstance(R, numbers.Real) or not (math.isfinite(R) and R > 0):
        raise ValueError("cadf_c0: R must be finite and positive")
    if isinstance(c, (bool, np.bool_)) or not isinstance(c, numbers.Real) or not math.isfinite(c):
        raise ValueError("cadf_c0: c must be finite")
    return 0.0 if c == 0 else float(c) * (1 - 1 / (rho * float(R)))


def predictive_c0(c, rho, b=0):
    """The local null value of the t-ratio of the slope in the predictive regression y_t = mu + beta x_{t-1} + u_t,
    x_t = phi x_{t-1} + v_t, phi = 1 + c/n: c - b/rho, with ``rho`` the correlation of the innovations and the local
    alternative beta = b sigma_u/(sigma_v n). With ``rho`` and ``c0 = predictive_c0(c, rho, b)`` the t-ratio functions
    of the design with an intercept (``trend(0)``, case "DU") give the limit of the statistic, rho tau_c0 + sqrt(1 -
    rho^2) Z.

    >>> from dflimit import ltratio_cdf, predictive_c0
    >>> ltratio_cdf(1.645, "DU", 0, predictive_c0(0, -0.95), rho=-0.95)
    0.5788...
    """
    rho = _rho(rho, "predictive_c0")
    ok = all(not isinstance(v, (bool, np.bool_)) and isinstance(v, numbers.Real) and math.isfinite(v) for v in (c, b))
    if not ok:
        raise ValueError("predictive_c0: c and b must be finite")
    return float(c) - float(b) / rho


def ext_args(vol, rho, c, fn="dist_cdf"):
    """The extensions of a call for the engine: (the scalar c of the call, rho, the volatility path's doubles or None);
    c a sequence needs vol (one value per regime; fn names the function in the error)."""
    if isinstance(rho, (bool, np.bool_)) or not isinstance(rho, numbers.Real):
        raise TypeError("rho must be a number")
    rho = float(rho)
    seq = not isinstance(c, (numbers.Real, str, bytes)) and c is not None and np.ndim(c) > 0
    if vol is None:
        if seq and np.size(c) > 1:
            # (the message of DFLimit.jl and the MATLAB programs, as a ValueError: c is a sequence of numbers, a value that
            # needs vol)
            raise ValueError(f"{fn}: c is a vector (one value per regime): that needs a volatility path, vol = volpath(breaks, omega)")
        return (dfl_num(np.ravel(c)[0] if seq else c, "c"), rho, None)
    if not isinstance(vol, VolPath):
        raise TypeError("vol must be a volatility path, volpath(breaks, omega)")
    if not seq or np.size(c) == 1:
        return (dfl_num(np.ravel(c)[0] if seq else c, "c"), rho, vol._vec())
    cs = np.asarray(c)
    if cs.dtype.kind not in "iuf":
        raise TypeError("c must be numeric")
    cs = np.ravel(cs).astype(np.float64)
    if cs.size != vol.nregimes:
        raise ValueError(f"c must be a number or a vector with one value per regime of the volatility path ({vol.nregimes}), "
                         f"not {cs.size}")
    return (float(cs[0]), rho, vol._vec(cs))


def ext_active(rho, vb):
    """Whether a call has an extension (rho != 1 or a volatility path)."""
    return vb is not None or rho != 1
