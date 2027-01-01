"""The limiting distribution of the Dickey-Fuller t-ratio: ltratio_cdf, ltratio_pdf, ltratio_icdf, ltratio_mom
(R/ltratio.R of the R package dflimit).  With a design in place of the case, or with the keyword engine, they go to
the router over the classical and the general engine (_route.py); with a case string and no engine, to the classical
engine as before."""
import math

import numpy as np

from . import _engine
from ._route import (AUTO, CLASSICAL, DESIGN_DOC, ENGINE_DOC, F_ICDF, brittle, classical_ok, engine_of, removed_args,
                     route, route_tuple, route_x, spec_of, warn_lines)
from ._ext import SHORT_DOC, ext_active, ext_args
from ._utils import (Result, cint, dfl_case, dfl_flag, dfl_imethod, dfl_method, dfl_num, dfl_posint, dfl_real, dfl_shape,
                     dfl_short, dfl_tol, f64, fill_doc, warn)

# the operations of _engine.route (py_route in _engine.c)
R_CDF, R_PDF, R_ICDF, R_MOM, R_COEF, R_COEF_ICDF, R_ADF_CDF, R_ADF_PDF, R_CDF_OLD, R_PDF_OLD, R_ICDF_OLD = range(1, 12)

CASES_DOC = """\
**Cases.** ``cas`` is a two-letter code, the initial observation (``D``: deterministic, i.e. fixed; ``S``: drawn
from the stationary distribution, which requires ``c <= -1e-4``: closer to zero the variance -1/(2c) of the start
is too large for the quadrature, and the functions raise an error) followed by the deterministic terms of the regression
(``K``: none, the intercept is known to be zero; ``U``: an unknown intercept; ``T``: an intercept and a trend):

- ``"DK"``, ``"DU"``, ``"DT"``: the statistics tau, tau_mu, tau_tau, with the start y_0 = g0 sigma sqrt(n) (``g0``,
  default 0);
- ``"SK"``, ``"SU"``, ``"ST"``: the same regressions with a stationary start;
- ``"DG"``: the GLS-detrended trend case of Elliott, Rothenberg and Stock (1996), detrended at cbar = -13.5 (the
  DF-GLS tests): zero start."""

METHODS_DOC = """\
**Methods and ranges.** Three exact representations are implemented: the line integral representation of the
companion paper (``method="single"``, or ``"line"``), its conditional integral representation (``"double"``, or
``"conditional"``) and, for a fixed start ``g0 != 0`` in cases DU and DT only, the contour integral representation
(``"contour"``): a double integral from the inversion formula on paths of the lead paper, around the singularities of
the moment generating function,
with the integral over v in closed form and the paths in s and t deformed, an explicit integrand where the line
integral needs a noncentral kernel that is itself an integral.

By default (``verified=False``) every value is one evaluation by one method: no second evaluation, no refinement driven
by an error estimate, no fallback to another representation and no recomputation. ``"auto"`` (the default) takes at
each point the fastest representation that one evaluation gives to well below 1e-5: the contour integral with a fixed
start in cases DU, DT (the conditional integral there for ``c > 1`` with ``c0 < 0`` and, in case DU, for ``c > 1.5``
with ``c0 > 3``, where the contour integral fails), the line integral with a fixed start in case DK, at ``c0 = 0``, with a
zero start and ``c0 > 0`` (but the conditional integral at ``x < 0`` for ``c >= 0`` in cases DU, DT), in case DK with
``c0 < 0`` for ``c > -5``, with a stationary start in cases SU, ST and in case
SK for ``c > -0.5``, and far from the unit root (``c < -100`` with a zero start, ``c < -50`` with a stationary start), and
the conditional integral otherwise. Where the parameters lie in a regime in which one evaluation is known to be brittle a
``RuntimeWarning`` names it (once per call). ``verified=True`` gives the checked computation, at 1 to 4.5 times the
cost of the default (about 1.8 with the contour integral; more in the tails below 1e-3, which it recomputes): the
conditional integral with the agreement of two paths and the refinement of their rules, the contour integral
as two evaluations on different paths refined until they agree, a warning where the error estimate of ``"double"`` or
``"contour"`` is not met, and with ``"auto"`` the rule before (the conditional integral with ``c0 != 0`` and a zero start
except for ``c0 > 0`` at ``x >= 0``), the flagged values given another representation's value and the values below
1e-3 recomputed by the conditional integral. A computed density below zero is returned as zero.

``c`` must be at least -550 (the range in which the programs are checked); the rules are set for ``c`` from about
-480 to 10. With a fixed start ``g0 != 0`` the functions are checked, and an error is raised outside, in case DK for
``c <= 2``, ``|g0| <= 2`` (``|g0| <= 1`` for ``c > 0``), in case DU for ``-100 <= c <= 2``, ``|g0| <= 1.5`` and
``(c g0)^2/2 <= 4050``, in case DT for ``-100 <= c <= 2``, ``|g0| <= 3`` and ``(c g0)^2/2 <= 7200``.

In case DK with ``c0 > 0`` the density is infinite at ``x = -sqrt(2 c0)``, and ``inf`` is returned there.

In two regions the line integral would need more quadrature nodes than the engine allows: with ``c0 < 0`` near zero and
``x > 0``, where a root of the parabola X(v) = c0 v^2 + x v + 1/2 lies far out (near ``x/|c0|``), more than two million
nodes on one path of its inner integrals (from ``c0 = -1e-4`` at ``x = 0.05``, at ``c0 = -1e-3`` near ``x = 1.5``, at
``c0 = -0.01`` in places, at ``c0 = -0.1`` only far above the unit root, as at ``c = 5``, ``x = 14``), and above the
unit root at large ``x``, a Gauss-Legendre rule of more than 4096 nodes (at ``c = 7`` from ``x`` of about 660 to 780).
The line integral refuses such a point before evaluating it: ``"auto"`` takes the conditional integral there, with its
checks, and gives a ``RuntimeWarning`` where such a value near ``c0 = 0`` is flagged; ``method="single"``, and case DG,
which has the line integral only, raise a ``ValueError`` that names the arguments.

The computation runs on the engine's worker threads; see `ltratio_threads`."""

PARAMS_DOC = """\
cas : str or Design
    The case, one of ``"DK"``, ``"DU"``, ``"DT"``, ``"SK"``, ``"SU"``, ``"ST"``, ``"DG"`` (see Notes), or a design of
    the general engine (`trend`, `perron`, `fdesign`, `ltrend`, `design_from_matrix`, `detrend_first`, `weight_first`).
c : float, default 0
    The local-to-unity parameter c, phi = 1 + c/n.
c0 : float, default 0
    The local null value c0, phi0 = 1 + c0/n.
g0 : float, default 0
    The fixed start, y_0 = g0 sigma sqrt(n) (cases DK, DU, DT).
method : {"auto", "single", "line", "double", "conditional", "contour"}, default "auto"
    The representation of the classical engine (``"contour"``: a fixed start in cases DU, DT only); see Notes. A
    method other than ``"auto"`` keeps the classical engine with ``engine="auto"``.
verified : bool, default False
    False: one evaluation by one method; True: the checked computation (see Notes; with ``engine="auto"`` the
    classical engine's)."""

ROUTE_DOC = """\
**The general engine.** With a design in place of the case, or with ``engine="auto"`` or ``"general"``, the call
goes to the router over the classical engine and the general engine (any piecewise smooth deterministic terms, the
inversion on paths around the roots of the determinant of the moment generating function): ``engine="auto"`` takes,
at each point, the faster engine where the two agree and the more accurate where they do not, and the general engine
where the classical one does not apply (the README, "The general engine"). With a case string and no ``engine`` the
classical engine computes, as before. The general engine's warnings (where one evaluation may be inaccurate) are
``RuntimeWarning``s."""

EXT_DOC = """\
vol : VolPath, optional
    Volatility and persistence regimes (`volpath`; ``c`` may then be a sequence of one value per regime), computed by
    the general engine for the case or the design with its start and detrending (cases SK, SU, ST: the stationary
    start of the first regime, which needs c < 0 on it; case DG and ``gls``: GLS detrending; a fixed start ``g0 != 0``
    with more than one regime by the formula along parabolas alone, `ltratio_cdf`; ``engine="classical"`` refuses ``vol``; ``method`` "auto" or "paths"): see
    `dist_cdf`.
rho : float, default 1
    A normal component (1: none), the limit rho tau + sqrt(1 - rho^2) Z of the covariate-augmented t-ratio (`cadf_c0`)
    and of the predictive regression (`predictive_c0`), computed by the general engine (``method`` "auto", "shift",
    "lines" or "mixture"; "auto" takes the shift of the argument wherever the formula along parabolas covers the law):
    see `dist_cdf`."""


PAR_METHOD_DOC = """\
**Method.** The distribution function and the density are computed by the form along parabolas of the inversion
formula of the paper (Gil-Pelaez for U - c0 V - x sqrt(V)): the characteristic function of (U, V) integrated along the
parabolas t2 = om t1^2 - c0 t1 of the plane is tabulated once for a law (the case or design with its start and
detrending, ``c``, ``c0`` and the volatility path), and every value is one integral of a fixed kernel; the quantiles by
a bracket of doubling steps from -1.5 and Newton's method safeguarded by bisection, to ``|dx| < tol``. There is one
method for every case, design, ``c`` and ``c0``: the keywords ``method`` and ``engine`` of versions up to 0.5.0 were
removed and raise a ``ValueError`` (except with a normal component, ``rho != 1``, which the old engines compute as
before, with them). The laws built are kept in a cache of eight (`empty_caches` empties it), and a vector of 16 points
or more is spread over the engine's threads (`ltratio_threads`). By default two shortcuts take the method's place and
reproduce it: fixed coefficients for the three laws without a parameter, and polynomials fitted to the method's values in a
call with many arguments of one law; ``shortcuts=False`` turns them off (`dflimit.shortcuts`).

``c`` must be at most 12 (every ``c`` of a volatility path): beyond, the transform is no longer resolved in double
precision, and a ``ValueError`` says so. ``c`` must be at least -550; with a stationary start ``c <= -1e-4``; with a
fixed start (``g0 != 0``) at most 4: beyond, the tables of some designs fail (from ``c = 4.5`` with breaks, from
``c = 6`` with an intercept), and a ``ValueError`` is raised. A fixed start with ``g0 = 0`` is the zero start.

``verified=True`` computes every value a second time by the old checked engines (the classical engine's checked
computation for the cases DK, DU, DT, SK, SU, ST, DG without ``vol``, the general engine's checked inversion on paths
otherwise); where the two differ by more than 1e-9 (the density relative to max(1, f)) it gives a ``RuntimeWarning``
that names both values and returns NaN there, since neither is then the checked value; where the old engines refuse
the case (a fixed start outside the region in which they are checked, for instance), it raises a ``ValueError``. Where
the formula leaves its table unresolved, or where with a fixed start the
coefficients stored at a node of its grid do not reproduce the transform there (a check made when the law is set up),
the value is taken from the old engines by a fixed rule (the classical engine for a classical case, the general
engine's inversion on paths otherwise), with a ``RuntimeWarning`` that names the case and the reason. With a
fixed start, and under regimes, no value is taken from the old engines: it is NaN, with the same warning. Above the unit
root this happens from a ``g0`` on at which the integrals need exponentials beyond double precision, whatever ``c0``
(about 13 at ``c = 4``, 15 at ``c = 3``, 20 to 25 at ``c = 2.5``, 24 at ``c = 2``, later with more trend functions),
otherwise from ``g0`` of about 60 to 100 on part or all of the line, and with ``c0`` far above ``c`` in single laws from
13; at and below it from \\|c g0\\| of about 800 (a trend: 1,500) or ``g0`` of about 100, with no deterministic terms and
``c0 = c`` near zero from ``g0 = 30``; and in single laws with GLS detrending (``gls``). With ``gls`` and trend functions that do not vanish at the origin a fixed
start is taken up to \\|c g0\\| (int
delta_0^2)^{1/2} = 200, 50 with ``c0 != 0`` (delta_0 the continuous function of their span that is one at the origin, 1
with an intercept), a ``ValueError`` beyond.

With a numerator of rank one (case DK, a design without deterministic terms, GLS detrending) and ``c0 > 0`` the density
is infinite at x* = -2 sqrt(lam c0), lam = 1/2 (or (1 + g0^2)/2 with a fixed start), and ``inf`` is returned there.
A case string and its design (``trend(0)`` is case DU, with ``start="stationary"`` case SU; ``trend(1)`` with
``gls=-13.5`` case DG) give the same values; `dist_cdf`, `dist_pdf` and `dist_quantile` are the same computation for a
design."""

PAR_PARAMS_DOC = """\
cas : str or Design
    The case, one of ``"DK"``, ``"DU"``, ``"DT"``, ``"SK"``, ``"SU"``, ``"ST"``, ``"DG"`` (see Notes), or a design
    (`trend`, `perron`, `fdesign`, `ltrend`, `design_from_matrix`, `detrend_first`, `weight_first`).
c : float, default 0
    The local-to-unity parameter c, phi = 1 + c/n; at most 12, and at most 4 with a fixed start (``g0 != 0``).
c0 : float, default 0
    The local null value c0, phi0 = 1 + c0/n.
g0 : float, default 0
    The fixed start, y_0 = g0 sigma sqrt(n) (cases DK, DU, DT, or a design).
verified : bool, default False
    False: the formula's values; True: also a second evaluation by the old checked engines, with a warning where the
    two differ (see Notes)."""

PAR_EXT_DOC = """\
vol : VolPath, optional
    Volatility and persistence regimes (`volpath`; ``c`` may then be a sequence of one value per regime, each at most
    0), for the case or the design with its start and detrending (cases SK, SU, ST: the stationary start of the first
    regime, which needs c < 0 on it; case DG and ``gls``: GLS detrending; a fixed start ``g0 != 0`` without
    ``verified=True``): see `dist_cdf`.
rho : float, default 1
    A normal component (1: none), the limit rho tau + sqrt(1 - rho^2) Z of the covariate-augmented t-ratio (`cadf_c0`)
    and of the predictive regression (`predictive_c0`), through the old general engine's functions, whose keyword
    ``method`` "auto" takes the formula along parabolas with the shift of the argument wherever it covers the law
    ("shift", "lines" or "mixture" by name): see `dist_cdf`.
**kw
    With ``rho != 1`` only: ``method`` and ``engine`` of the old engines. Without a normal component they were removed,
    and giving either raises a ``ValueError``."""

ERRORS_DOC = """\
TypeError
    If an argument has the wrong type.
ValueError
    If an argument is out of range (the engine's checks, with its message)."""

REFERENCES_DOC = """\
.. [1] Bao, Y., Broda, S. A. and Kan, R., "Exact Limiting Distributions of Unit Root t-Ratios", working paper, 2026,
   https://doi.org/10.2139/ssrn.7745921.
.. [2] Bao, Y., Broda, S. A. and Kan, R., "Low-Rank Representations of the Classical Dickey-Fuller Limits, with an
   Extension to Predictive Regressions", working paper, 2026,
   https://doi.org/10.2139/ssrn.7725619."""


@fill_doc(params=PAR_PARAMS_DOC, errors=ERRORS_DOC, cases=CASES_DOC, method=PAR_METHOD_DOC, references=REFERENCES_DOC,
          design=DESIGN_DOC, ext=PAR_EXT_DOC, short=SHORT_DOC)
def ltratio_cdf(x, cas, c=0, c0=0, g0=0, verified=False, *, start=None, gls=None, vol=None, rho=1, shortcuts=None,
                **kw):
    """Distribution function of the limit of the Dickey-Fuller t-ratio.

    The limit, as the sample size grows, of the distribution function of the least squares t-ratio of the
    hypothesis phi = phi0 in the Gaussian first-order autoregression y_t = alpha + delta t + phi y_{t-1} + sigma e_t
    under the local alternatives phi = 1 + c/n, phi0 = 1 + c0/n, with no drift (alpha = delta = 0). With ``c0 = 0``
    (the default) these are the Dickey-Fuller tests of a unit root; ``c = 0`` is the null hypothesis.

    The limit is tau = (U - c0 V)/sqrt(V), with U = int J~ dJ and V = int J~^2 dr, J the Ornstein-Uhlenbeck process
    dJ = cJ dr + dW and J~ its residual on the deterministic terms of the regression.

    Parameters
    ----------
    x : array_like
        The points. ``-inf``, ``inf`` and ``nan`` give 0, 1 (density 0) and ``nan``.
    {params}
    {design}
    {ext}
    {short}

    Returns
    -------
    float or numpy.ndarray
        The distribution function at ``x``: a float for a scalar ``x``, otherwise an array of the shape of ``x``.

    Warns
    -----
    RuntimeWarning
        Where the guard trips (the value is then NaN with a fixed start or under regimes) and, with ``verified=True``,
        where the second evaluation differs (NaN is returned there; see Notes).

    Raises
    ------
    {errors}

    See Also
    --------
    ltratio_pdf, ltratio_icdf, ltratio_mom, coef_cdf, adfmax_cdf, ltratio_region, ltratio_threads, dist_cdf, perron

    Notes
    -----
    {cases}

    {method}

    References
    ----------
    {references}
    .. [2] Elliott, G., Rothenberg, T. J. and Stock, J. H. (1996), "Efficient Tests for an Autoregressive Unit
       Root", Econometrica 64, 813-836.

    Examples
    --------
    >>> from dflimit import ltratio_cdf
    >>> ltratio_cdf(-2.86157, "DU", -5)      # limiting power of the 5% test of tau_mu at c = -5
    0.1165135620...
    >>> ltratio_cdf(-2.86157, "SU", -5)      # the same with a stationary start
    0.1249641227...
    >>> ltratio_cdf(0, "DK", 2, c0=2)        # t-ratio centred at the true value
    0.6504355619...
    >>> from dflimit import perron
    >>> ltratio_cdf(-4.5, perron("C", 0.3))  # Perron's model C with a break at 0.3
    0.014908314...
    """
    return _par_dist(2, "ltratio_cdf", x, cas, c, c0, g0, verified, start, gls, vol, rho, shortcuts, kw)


@fill_doc(params=PAR_PARAMS_DOC, errors=ERRORS_DOC, cases=CASES_DOC, method=PAR_METHOD_DOC, references=REFERENCES_DOC,
          design=DESIGN_DOC, ext=PAR_EXT_DOC, short=SHORT_DOC)
def ltratio_pdf(x, cas, c=0, c0=0, g0=0, verified=False, *, start=None, gls=None, vol=None, rho=1, shortcuts=None,
                **kw):
    """Density of the limit of the Dickey-Fuller t-ratio.

    The density of the limit tau = (U - c0 V)/sqrt(V) of `ltratio_cdf`, under phi = 1 + c/n, phi0 = 1 + c0/n.

    Parameters
    ----------
    x : array_like
        The points. ``-inf``, ``inf`` and ``nan`` give 0, 0 and ``nan``.
    {params}
    {design}
    {ext}
    {short}

    Returns
    -------
    float or numpy.ndarray
        The density at ``x``: a float for a scalar ``x``, otherwise an array of the shape of ``x``.

    Warns
    -----
    RuntimeWarning
        As `ltratio_cdf`.

    Raises
    ------
    {errors}

    See Also
    --------
    ltratio_cdf, ltratio_icdf, dist_pdf

    Notes
    -----
    {cases}

    {method}

    References
    ----------
    {references}

    Examples
    --------
    >>> from dflimit import ltratio_pdf
    >>> ltratio_pdf([-3, -2, -1], "DT", -5)  # density
    array([0.405856..., 0.508800..., 0.040584...])
    >>> from dflimit import trend
    >>> ltratio_pdf(-3.5, trend(2), -5)      # a quadratic trend
    0.326334...
    """
    return _par_dist(1, "ltratio_pdf", x, cas, c, c0, g0, verified, start, gls, vol, rho, shortcuts, kw)


def _par_dist(kind, fn, x, cas, c, c0, g0, verified, start, gls, vol, rho, shortcuts, kw):
    """The formula along parabolas through the router (dfl_engine_dist_ext with engine and method 0); with rho != 1 the
    old engines with the method and engine of kw."""
    method, engine = removed_args(fn, rho, kw)
    sc = dfl_short(shortcuts)
    if float(rho) != 1:
        return _dist_old(kind, x, cas, c, c0, g0, method, verified, engine, start, gls, vol, rho)
    S = spec_of(cas, g0, start, gls)
    cx, rx, vb = ext_args(vol, 1.0, c, fn)
    a = dfl_real(x, "x")
    out, wd, wc = route(R_CDF if kind == 2 else R_PDF, S, a.tobytes(), cx, dfl_num(c0, "c0"), AUTO, 0,
                                dfl_flag(verified, "verified"), 0.0, 1.0, vb, sc)
    warn_lines(wc, wd)
    return dfl_shape(f64(out), a)


@fill_doc(params=PAR_PARAMS_DOC, errors=ERRORS_DOC, cases=CASES_DOC, method=PAR_METHOD_DOC, references=REFERENCES_DOC,
          design=DESIGN_DOC, ext=PAR_EXT_DOC, short=SHORT_DOC)
def ltratio_icdf(p, cas, c=0, c0=0, g0=0, tol=None, info=False, verified=False, *, start=None, gls=None, vol=None, rho=1,
                 shortcuts=None, **kw):
    """Quantiles of the limit of the Dickey-Fuller t-ratio.

    The p-quantiles of the limit of `ltratio_cdf`, by the formula along parabolas: a bracket by doubling steps from
    -1.5, then Newton's method on `ltratio_cdf` with `ltratio_pdf` as the derivative, safeguarded by bisection, to
    ``|dx| < tol``.

    Parameters
    ----------
    p : array_like
        The probabilities, in (0, 1).
    {params}
    tol : float, optional
        The tolerance on the quantile (None: 1e-11; with ``rho != 1`` the old default 1e-10).
    info : bool, default False
        If true, return a `Result` (a dict whose keys are also attributes) with the quantiles ``q`` and the
        distribution function ``F`` at ``q``, each of the shape of ``p``.
    {design}
    {ext}
    {short}

    Returns
    -------
    float or numpy.ndarray or Result
        The quantiles: a float for a scalar ``p``, otherwise an array of the shape of ``p`` (or the `Result`
        described under ``info``).

    Warns
    -----
    RuntimeWarning
        As `ltratio_cdf`; with ``verified=True`` where the distribution function at a quantile by the old checked
        engines differs from ``p`` by more than 1e-9 (the quantile returned is then NaN).

    Raises
    ------
    {errors}

    See Also
    --------
    ltratio_cdf, dist_quantile

    Notes
    -----
    {cases}

    {method}

    References
    ----------
    {references}

    Examples
    --------
    >>> from dflimit import ltratio_icdf
    >>> ltratio_icdf([0.01, 0.05, 0.10], "DU")   # asymptotic critical values of tau_mu
    array([-3.430353..., -2.861568..., -2.566791...])
    >>> from dflimit import perron
    >>> ltratio_icdf(0.05, perron("C", [0.3, 0.7]))     # Perron's model C with two breaks
    -4.750569...
    """
    method, engine = removed_args("ltratio_icdf", rho, kw)
    sc = dfl_short(shortcuts)
    if float(rho) != 1:
        return _ltratio_icdf_old(p, cas, c, c0, g0, method, 1e-10 if tol is None else tol, info, verified, engine=engine, start=start,
                                 gls=gls, vol=vol, rho=rho)
    S = spec_of(cas, g0, start, gls)
    cx, rx, vb = ext_args(vol, 1.0, c, "ltratio_icdf")
    a = dfl_real(p, "p")
    if not np.all((a > 0) & (a < 1)):
        raise ValueError("ltratio_icdf: p must lie in (0, 1)")
    tl = 1e-11 if tol is None else dfl_num(tol, "tol")
    c0 = dfl_num(c0, "c0")
    if dfl_flag(verified, "verified"):
        # (with verified=True the general engine's interface of the same law, dist_quantile, which checks F(q) = p by the
        # old engines: the classical engine for a classical case)
        from ._general import DET_Q, _call
        opts = (c0, S.start, S.g0, S.gls, 1, 0, 0) + ((1.0, vb) if vb is not None else ())
        q = _call(DET_Q, S.design, a.ravel(), cx, opts, math.nan, tl).copy()
    else:
        q, wd, wc = route(R_ICDF, S, a.tobytes(), cx, c0, AUTO, 0, 0, tl, 1.0, vb, sc)
        warn_lines(wc, wd)
        q = f64(q)
    q = dfl_shape(q, a)
    if not info:
        return q
    return Result(q=q, F=ltratio_cdf(q, cas, c, c0, g0, start=start, gls=gls, vol=vol, shortcuts=shortcuts))


def _ltratio_cdf_old(x, cas, c=0, c0=0, g0=0, method="auto", verified=False, *, engine="auto", start=None, gls=None, vol=None, rho=1):
    """The distribution function by the engines of versions up to 0.5.0 (method and engine): the tests of the old
    engines, a normal component."""
    return _dist_old(2, x, cas, c, c0, g0, method, verified, engine, start, gls, vol, rho)


def _ltratio_pdf_old(x, cas, c=0, c0=0, g0=0, method="auto", verified=False, *, engine="auto", start=None, gls=None, vol=None, rho=1):
    """The density by the engines of versions up to 0.5.0 (see `_ltratio_cdf_old`)."""
    return _dist_old(1, x, cas, c, c0, g0, method, verified, engine, start, gls, vol, rho)


def _classical(S, e, c, c0, me, ve):
    """Whether the classical engine computes: engine "classical", or "auto" with a representation named or the checked
    computation, where the classical engine accepts the arguments (for a case string its checks give the errors)."""
    return e == CLASSICAL or (e == AUTO and (me != 0 or ve) and (S.named or classical_ok(S, c, c0, me)))


def _dist_old(kind, x, cas, c, c0, g0, method, verified=False, engine="auto", start=None, gls=None, vol=None, rho=1):
    S = spec_of(cas, g0, start, gls)
    e = engine_of(S, engine)
    cx, rx, vb = ext_args(vol, rho, c, "ltratio_cdf" if kind == 2 else "ltratio_pdf")
    if ext_active(rx, vb):
        # (the extensions of the limit: the general engine for the case or the design, through the router)
        a = dfl_real(x, "x")
        out, wd, wc = route(R_CDF_OLD if kind == 2 else R_PDF_OLD, S, a.tobytes(), cx, dfl_num(c0, "c0"), e,
                                    ext_method(method), dfl_flag(verified, "verified"), 0.0, rx, vb)
        warn_lines(wc, wd)
        return dfl_shape(f64(out), a)
    me = dfl_method(method)
    ve = dfl_flag(verified, "verified")
    if _classical(S, e, c, c0, me, ve):
        return _dist_classical(kind, x, S.case, c, c0, S.g0, me, ve)
    a = dfl_real(x, "x")
    c, c0 = dfl_num(c, "c"), dfl_num(c0, "c0")
    out, wd, wc = route(R_CDF_OLD if kind == 2 else R_PDF_OLD, S, a.tobytes(), c, c0, e, me, ve, 0.0)
    v = f64(out)
    warn_lines(brittle(kind, S, c, c0, a, v) if e == AUTO else "", wc, wd)
    return dfl_shape(v, a)


def _dist_classical(kind, x, cas, c, c0, g0, me, ve):
    """The classical engine (dfl_dist), with its warnings."""
    _, model, stat = dfl_case(cas)
    a = dfl_real(x, "x")
    out, ns, bm, wm = _engine.dist(kind, a.tobytes(), model, dfl_num(c, "c"), dfl_num(c0, "c0"), dfl_num(g0, "g0"),
                                   stat, me, ve)
    if ve and me >= 2 and ns > 0:
        name = "conditional" if me == 2 else "contour"
        warn(f"the {name} integral did not meet its error estimate at {ns} of {a.size} points")
    if bm:
        warn(bm)
    if wm:
        warn(wm)
    return dfl_shape(f64(out), a)


def _ltratio_icdf_old(p, cas, c=0, c0=0, g0=0, method="auto", tol=1e-10, info=False, verified=False, *, engine="auto", start=None,
                 gls=None, vol=None, rho=1):
    """The quantiles by the engines of versions up to 0.5.0 (see `_ltratio_cdf_old`)."""
    S = spec_of(cas, g0, start, gls)
    e = engine_of(S, engine)
    cx, rx, vb = ext_args(vol, rho, c, "ltratio_icdf")
    if ext_active(rx, vb):
        # (the extensions of the limit: the general engine's quantiles, started at the normal approximation from the
        # moments, through the router)
        a = dfl_real(p, "p")
        if not np.all((a > 0) & (a < 1)):
            raise ValueError("p must lie in (0, 1)")
        q, wd, wc = route(R_ICDF_OLD, S, a.tobytes(), cx, dfl_num(c0, "c0"), e, ext_method(method), 0,
                                  dfl_num(tol, "tol"), rx, vb)
        warn_lines(wc, wd)
        q = dfl_shape(f64(q), a)
        if not info:
            return q
        return Result(q=q, F=_dist_old(2, q, cas, c, c0, g0, method, False, engine, start, gls, vol, rho))
    me = dfl_method(method)
    ve = dfl_flag(verified, "verified")
    if _classical(S, e, c, c0, me, ve):
        return _icdf_classical(p, S.case, c, c0, S.g0, me, tol, info, ve)
    if ve:
        raise ValueError("verified=True: the checked computation of the quantiles is the classical engine's; the general "
                         "engine has none")
    a = dfl_real(p, "p")
    c, c0, tol = dfl_num(c, "c"), dfl_num(c0, "c0"), dfl_num(tol, "tol")
    q, wd, wc = route(R_ICDF_OLD, S, a.tobytes(), c, c0, e, me, 0, tol)
    qv = f64(q)
    # (the brittle regime of the classical search, where the rule takes it)
    warn_lines(brittle(2, S, c, c0, [0.0], f=F_ICDF) if e == AUTO else "", wc, wd)
    q = dfl_shape(qv, a)
    if not info:
        return q
    return Result(q=q, F=_dist_old(2, q, cas, c, c0, g0, method, False, engine, start, gls))


def _icdf_classical(p, cas, c, c0, g0, me, tol, info, ve):
    """The quantiles of the classical engine (dfl_icdf), with its warnings."""
    _, model, stat = dfl_case(cas)
    a = dfl_real(p, "p")
    q, F, it, cv, bm, wm = _engine.icdf(a.tobytes(), model, dfl_num(c, "c"), dfl_num(c0, "c0"), dfl_num(g0, "g0"), stat,
                                        me, dfl_num(tol, "tol"), ve)
    if bm:
        warn(bm)
    if wm:
        warn(wm)
    conv = cint(cv) != 0
    if not conv.all():
        warn(f"Newton's method did not converge at {int(np.count_nonzero(~conv))} of {conv.size} points")
    r = Result(q=dfl_shape(f64(q), a), F=dfl_shape(f64(F), a), iter=dfl_shape(cint(it), a, int),
               conv=dfl_shape(conv, a, bool))
    return r if info else r["q"]


@fill_doc(errors=ERRORS_DOC, cases=CASES_DOC, references=REFERENCES_DOC, engine=ENGINE_DOC, design=DESIGN_DOC,
          route=ROUTE_DOC)
def ltratio_mom(p, cas, c=0, c0=0, g0=0, info=False, *, engine="auto", start=None, gls=None, method="auto", tol=1e-10,
                verified=False):
    """Moments of the limit of the Dickey-Fuller t-ratio.

    The moments E[tau^j], j = 1, ..., p, of the limit tau = (U - c0 V)/sqrt(V) of `ltratio_cdf`, as one-dimensional
    integrals of the joint moment generating function of (U, V) (the moments of the limit in the Supplementary
    Material of the companion paper): E tau^j = Gamma(j/2)^(-1) int_0^inf s^(j/2-1) m_j(s) ds, m_j(s) the j-th derivative of the
    moment generating function along its affine path. Not available for case DG.

    Parameters
    ----------
    p : int
        The number of moments, a positive integer.
    cas : str or Design
        The case, one of ``"DK"``, ``"DU"``, ``"DT"``, ``"SK"``, ``"SU"``, ``"ST"`` (see Notes; not ``"DG"``), or a
        design of the general engine.
    c : float, default 0
        The local-to-unity parameter c, phi = 1 + c/n.
    c0 : float, default 0
        The local null value c0, phi0 = 1 + c0/n.
    g0 : float, default 0
        The fixed start, y_0 = g0 sigma sqrt(n) (cases DK, DU, DT).
    info : bool, default False
        If true, return a `Result` with the moments ``m`` and the error estimates ``err`` of the integrals (``nan``
        where the router computes by the engines; `dist_moments` has those of the general engine).
    {engine}
    {design}
    method : {"auto", "jets", "engine"}, default "auto"
        ``"jets"`` forces the moments from jets of Bao and Kan (also above c = 20), ``"engine"`` the engines' circles
        (the computation of before).
    tol : float, default 1e-10
        The relative tolerance of the quadrature of the moments from jets.
    verified : bool, default False
        If true, the moments whose error estimate exceeds ``tol`` times their size are recomputed by the engines.

    Returns
    -------
    numpy.ndarray or Result
        The moments, an array of length ``p`` (or the `Result` described under ``info``).

    Raises
    ------
    {errors}

    See Also
    --------
    ltratio_cdf, dist_moments

    Notes
    -----
    {cases}

    {route}

    By default (``method="auto"`` with ``engine="auto"``, the cases DK, DU, DT with a zero or fixed start and SK, SU,
    ST, up to c = 20 and 31 moments) the derivative comes from one Taylor-mode jet of order j at each node of an
    adaptive quadrature in log s, the method of Yong Bao and Raymond Kan, "Exact Finite-Sample Distribution and
    Moments of the Least Squares Estimator in First-Order Autoregressions: O(1) Algorithms", with the closed-form
    transform of the six cases (as ``ltratio_mom`` of DFLimit.jl and of the MATLAB programs); a warning names the
    moments whose error estimate exceeds ``tol`` times their size. ``method="engine"`` is the computation of before
    (the derivatives as Cauchy integrals on a circle, by the classical engine or the general engine), which reproduces
    those values; ``engine="classical"`` or ``"general"`` takes that computation too.

    The general engine has the moments of case DG and of other designs too (not of the statistic that detrends first).

    References
    ----------
    {references}

    Examples
    --------
    >>> from dflimit import ltratio_mom
    >>> ltratio_mom(4, "DT")        # the first four moments of tau_tau
    array([ -2.181355...,   5.320675..., -14.035800...,  39.554430...])
    >>> float(ltratio_mom(2, "DU")[1])     # 3.0559953450 (Nabeya, 1999)
    3.0559953450...
    >>> from dflimit import trend
    >>> ltratio_mom(2, trend(2))           # a quadratic trend
    array([-2.631415..., 7.445401...])
    """
    pm = dfl_posint(p, "p")
    S = spec_of(cas, g0, start, gls)
    e = engine_of(S, engine)
    im = dfl_imethod(method, "ltratio_mom")
    ve = dfl_flag(verified, "verified")
    if e == CLASSICAL and im != 5:
        _, model, stat = dfl_case(S.case)
        m, er = _engine.moments(pm, model, dfl_num(c, "c"), dfl_num(c0, "c0"), S.g0, stat)
        r = Result(m=f64(m), err=f64(er))
        return r if info else r["m"]
    m, eo = route_x(1, route_tuple(S), np.array([float(pm)]), dfl_num(c, "c"), dfl_num(c0, "c0"), e, im, dfl_tol(tol), ve)
    r = Result(m=m.copy(), err=eo.copy())
    return r if info else r["m"]


_EXT_METHODS = {"auto": 0, "single": 1, "line": 1, "double": 2, "conditional": 2, "contour": 3, "paths": 4, "lines": 8,
                "mixture": 9, "shift": 10}
_EXT_METHOD_MSG = 'with vol or rho the method must be "auto", "paths" (vol), "shift", "lines" or "mixture" (rho)'


def ext_method(method):
    """The router's method with the extensions of the limit: 0 "auto", 1 "single" ("line"), 2 "double"
    ("conditional"), 3 "contour", 4 "paths", 8 "lines", 9 "mixture", 10 "shift" (the general engine refuses the classical
    engine's representations)."""
    if not isinstance(method, str):
        raise TypeError(_EXT_METHOD_MSG)
    try:
        return _EXT_METHODS[method.lower()]
    except KeyError:
        raise ValueError(_EXT_METHOD_MSG) from None
