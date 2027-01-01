# dflimit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24404482.svg)](https://doi.org/10.5281/zenodo.24404482)

The exact limiting distributions of the Dickey-Fuller unit root statistics in Python.

`dflimit` computes the distribution function, density, quantiles and moments of the limits of the Dickey-Fuller
t-ratios and coefficient statistics, under the unit root and under local alternatives, phi = 1 + c/n, for any
piecewise smooth deterministic terms: none, an intercept, polynomial trends of any order, trigonometric terms, and
breaks in level and slope at known dates. The values come from the exact representations of two papers. The lead paper,

> Bao, Y., Broda, S. A. and Kan, R., "Exact Limiting Distributions of Unit Root t-Ratios", working paper, 2026,
> available at <https://doi.org/10.2139/ssrn.7745921>,

gives the joint moment generating function for any such terms and the inversion formula that turns it into the
distribution of the t-ratio; its companion,

> Bao, Y., Broda, S. A. and Kan, R., "Low-Rank Representations of the Classical Dickey-Fuller Limits, with an Extension
> to Predictive Regressions", working paper, 2026, available at <https://doi.org/10.2139/ssrn.7725619>,

gives the representations of the three classical regressions (no deterministic terms, an intercept, an intercept and
a trend), in which the numerator has rank one or two (the line integral and the conditional integral), and the
probabilities of regions of the plane of the numerator and the denominator.

```
pip install dflimit
```

The package covers

* any deterministic terms, as a design (see "The general engine" below); the three classical regressions also by a
  two-letter case code;
* a zero, a fixed or a stationary initial observation; the statistic centred at the unit root or at a local null
  value c0; detrending by least squares or by GLS (Elliott, Rothenberg and Stock, 1996);
* a variance and a persistence of the innovations that change over the sample, at known dates or along a path
  estimated from the data; the covariate-augmented t-ratio of Hansen (1995), the predictive regression, and the first
  seasonal t-ratio of Hylleberg, Engle, Granger and Yoo (1990) (see "The extensions of the limit" below);
* the ADFmax test of Leybourne (1995); the point-optimal statistic, the LM statistic, MZ_alpha and MSB for any design;
  local power and the asymptotic power envelope;
* the probabilities of regions {U <= g(V)} of the limit experiment (point-optimal and weighted-average-power tests)
  and the distribution of the linear form U - aV.

The numbers come from a multithreaded C engine (a port of the Julia reference implementation, checked against it to
1e-10 or better); the same functions, with the same names and arguments, exist in R, MATLAB and Julia.

| function | computes |
|---|---|
| `ltratio_cdf(x, cas, c=0, c0=0, g0=0)` | distribution function P[t <= x] of the limit |
| `ltratio_pdf(x, cas, c=0, c0=0, g0=0)` | its density |
| `ltratio_icdf(p, cas, c=0, c0=0, g0=0, tol=1e-11)` | quantiles (asymptotic critical values) |
| `ltratio_mom(p, cas, c=0, c0=0, g0=0)` | moments E[t^j], j = 1..p |
| `coef_cdf(y, cas, c, c0, g0, method)`, `coef_icdf(p, ...)`, `coef_pdf(cas, y, ...)`, `coef_mom(p, cas, ...)` | the coefficient statistic n(phi^ - phi0) |
| `adfmax_cdf`, `adfmax_pdf`, `adfmax_icdf` | the ADFmax statistic (cases DU, DT, SU, ST) |
| `ltratio_region(bnd, "DK", c)` | P{U <= g(V)} for a line, the parabola of the t-ratio, the WAP boundary |
| `ltratio_lincdf(b, a, cas, c=0, cbar=-13.5)` | P(U - aV <= b), cases DK and DG (a = nan: P(V <= b)) |
| `power_envelope(c, cas="DK", alpha=0.05)` | the asymptotic power envelope of Elliott, Rothenberg and Stock (cases DK, DU, DG) |
| `ltratio_threads(n)` | the number of worker threads of the engine |
| `shortcuts(on)` | whether the t-ratio's distribution takes its two shortcuts (on by default; see "One method for the t-ratio's distribution") |
| `trend`, `perron`, `fdesign`, `ltrend`, `design_from_matrix`, `detrend_first`, `weight_first`; `dist_cdf`, ..., `pt_*`, `lm_*`, `mza_*`, `msb_*` | the general engine: any deterministic terms, a design in place of `cas`, the keyword `engine` (see "The general engine") |
| `dist_cdf_each(D, x, c=0, ...)`, `dist_quantile_each(D, p, c=0, ...)` | `dist_cdf` and `dist_quantile` for many laws in one call, one thread a law: each argument one value for all laws or a sequence with an element a law |
| `volpath`, `cadf_c0`, `predictive_c0`, `hegy_t3_*`; `variance_profile(y, D, lags=0, residuals="null")` | the extensions of the limit (the keywords `vol` and `rho`; see "The extensions of the limit"); the variance profile of a series, a volatility path with one regime per observation |

The case `cas` is a two-letter code: `D` (fixed start, `g0`, default 0) or `S` (stationary start, c <= -1e-4),
followed by `K` (no deterministic terms, tau), `U` (intercept, tau_mu) or `T` (intercept and trend, tau_tau);
`"DG"` is the GLS-detrended trend case (DF-GLS, cbar = -13.5). The t-ratio's distribution function, density and
quantiles are computed by one method and take no `method` (see "One method for the t-ratio's distribution" below).
For the coefficient statistic `method` is `"auto"` (at each point the fastest
representation that one evaluation gives to well below 1e-5), `"single"` (the line integral representation of the
companion paper), `"double"` (its conditional integral representation) or `"contour"` (the contour integral
representation, the inversion formula on paths of the lead paper, a fixed start in cases DU, DT only). Every
value is one evaluation by one method, with a warning where the parameters lie in a regime in which one evaluation is
known to be brittle; `verified=True` gives the checked computation (error estimates and fallbacks). The
boundary `bnd` of `ltratio_region` is a dict: `{"type": "line", "a": a, "b": b}`, `{"type": "parabola", "x": x,
"c0": c0}` or `{"type": "wap", "k": k, "omega": omega}`, with the optional keys `"v0"` and `"brks"`.

A scalar argument gives a float and an array (or a list) a NumPy array of the same shape; `info=True` gives a
`Result`, a dict whose keys are also attributes (`r.q`, `r["q"]`). The help of each function (`help(ltratio_cdf)`)
has the details of the R help pages. Arguments of the wrong type raise `TypeError`, arguments out of range
`ValueError` (outside the ranges in which the programs are checked, with the engine's message), and the warnings of
the R package are `RuntimeWarning`s.

All numbers come from the C engine. The half-plane statistics of the six classical cases (the coefficient statistic,
the linear form, the power envelope) and the moments of the t-ratio come by default from the devices of Bao and Kan
(see "The devices of Bao and Kan" below); `adfmax_icdf` and, with `method="engine"` or a representation of the t-ratio,
`coef_cdf` and `coef_icdf` are short Python-level wrappers, as in the MATLAB programs and the R package (the
distribution function of the t-ratio at 0 with a shifted local null value, and root searches on the engine's
distribution functions). Not in the package, because the C engine does not have it: the boundary type `"fun"` (any
function g) of `ltratio_region`.

## One method for the t-ratio's distribution

`ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf` (case strings and designs), `dist_cdf`, `dist_pdf`, `dist_quantile` and,
through them, `local_power` compute by one method, the form along parabolas of the inversion formula of the lead paper (the C engine's
`dfl_par.c`, a port of `src/DFPar.jl` of DFLimit.jl): for every case string and every design, a local null value c0 on
both sides, a zero, a fixed and a stationary start, each with the one-step regression, with GLS detrending and with the
statistic that detrends first, and variance paths with one c or one c for each regime. For a law (a design with its c, c0, start and so on) the characteristic
function integrated along parabolas is tabulated once, and a value of the distribution function or of the density is
then one integral of a fixed kernel. These functions take no `method` or `engine`: passing one is an error that names it.

With the shortcuts off, so that every value comes from the formula, the distribution function at 1,000 arguments takes
4.2 to 4.6 ms from scratch on one thread and 2.1 to 2.6 ms on four (cases DK, DU, DT and a break in level and slope; an
Apple M4 on mains power, 31 December 2026); a single value from scratch 0.4 to 0.7 ms, and a further value of the same
law about 7 microseconds, of which the C engine takes three. On the side on which the parabola turns back
(c0 > 0 with x < 0, c0 < 0 with x > 0) the oscillating part of the tabulated function is separated by a ray from the
turn of the parabola, and the first value takes 1.2 to 4 ms in the C engine on one thread (thirteen laws, 1 January
2027; about 115 ms with the smooth window of the first version). The last eight laws are kept, so that a loop of scalar calls
does not rebuild the table (`empty_caches()` frees them). The quantiles are found by a safeguarded Newton search from
`x0 = -1.5` to `tol = 1e-11`.

Two shortcuts, on by default, take the method's place where its values are known beforehand or can be interpolated, and
reproduce its distribution function to about 1e-12. The three laws without a parameter (no deterministic terms, an
intercept, a linear trend, at c = c0 = 0 with a zero start and a constant variance) come from fixed coefficients computed
in extended precision. For any other law the distribution function and the density come from polynomials fitted to the
method's own values when one call has 100 arguments or more on a stretch of two units, and 40 quantiles or more of one law
from Newton's method on them, with a last step on the method's distribution function. Which of them a call uses depends on
its arguments alone, and a scalar call at a law with a parameter never uses one. `shortcuts=False` in a call of the six
functions, `dist_cdf_each` or `dist_quantile_each` turns them off for that call and `dflimit.shortcuts(False)` for all
later calls (`dflimit.shortcuts()` returns the setting): every value then comes from the method.

Values come from the previous engines in three situations only. The other functions of the package (the moments,
the coefficient statistic, the ADFmax statistic, the regions except the parabola, which is the t-ratio's, the linear
form, the power envelope, the point-optimal, LM and M statistics) are computed as before, and for them the sections
below still apply; a normal component (`rho != 1`) is computed by the same formula with the shift of the argument (see
"A normal component" below), and by the previous engines only with `method` `"lines"` or `"mixture"`,
`verified=True`, `rho = -1`, or c outside the formula's range. `verified=True` adds a second evaluation by the previous checked engines; where the two differ by more
than 1e-9 it warns and returns NaN; it is an error where those engines refuse the case. And where the guard of a law trips (with a fixed start, the exponent of the transform not reproduced at a node of its grid; or its table not resolved), the
value is taken from those engines with a warning that names the case; with a fixed start or under regimes it is NaN
instead, with the same warning (above the unit root from gamma0 = 13 at c = 4, 15 at c = 3 and 24 at c = 2 on, later with more trend functions,
and from gamma0 of about 60 to 100 at smaller c, with c0 far above c in single laws from 13; at and below it
from |c gamma0| of about 800 or gamma0 of about 100, with no deterministic terms and c0 = c near zero from
gamma0 = 30). With a fixed start under regimes `verified=True` is an error. Above c = 12 the six functions stop with an
error: the transform is not resolved in double precision there. With a fixed start (`g0`, `gamma0` not zero) they stop above c = 4: beyond, the tables of some designs fail. The previous functions remain, unexported, as `dflimit._ltratio._ltratio_cdf_old`,
`_ltratio_pdf_old`, `_ltratio_icdf_old` and `dflimit._general._dist_cdf_old`, `_dist_pdf_old`, `_dist_quantile_old`.

## The general engine

> **The t-ratio's distribution no longer uses the choice of engine and method described here.** `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `dist_cdf`, `dist_pdf` and `dist_quantile` compute by one
> method (see "One method for the t-ratio's distribution" above) and take no `method` or `engine`. What follows describes the two
> engines of the versions up to 0.5.0, which now serve the other functions, a normal component with `method`
> `"lines"` or `"mixture"`, `verified=True` and the few laws that the form along parabolas hands on.

Since 0.5.0 the package also has the general engine of the C engine: the same limits for any piecewise smooth
deterministic terms of the regression of y_t on d(t/n) and y_{t-1} (polynomial trends of any order, breaks in level and
slope at several dates, a design given by a function or by the regressor matrix of a sample), with a zero, fixed or
stationary start, a local null value c0, GLS detrending and the statistic that detrends first, by the inversion
formula on paths around the roots of the determinant of the joint moment generating function of numerator and
denominator. A design is an immutable `Design`, made by

| constructor | design |
|---|---|
| `trend(p)` | (1, r, ..., r^p); p = -1, 0, 1 are the cases DK, DU, DT |
| `perron(model, lam)` | Perron's models `"A"` (breaks in level), `"B"` (in slope), `"C"` (both) at the fractions `lam` |
| `fdesign(f, breaks)` | the regressors `f(r)`, smooth between the breaks (Chebyshev interpolants) |
| `ltrend(p)` | the polynomial trend in the orthonormal Legendre basis (high orders) |
| `design_from_matrix(X, breaks=None)` | the limit of the n x K regressor matrix of a sample (the breaks detected if not given) |
| `detrend_first(D)` | the statistic that detrends first (Perron and Vogelsang), for D |
| `weight_first(D)` | GLS detrending (with `gls=cbar`) with the first observation weighted as under a stationary start (Elliott 1999), for D; also the point-optimal test of that paper |
| `Design(br, coef)` | the break points and the coefficients of the polynomials on the pieces |

The user-level functions above take a design in place of the case string (`ltratio_cdf(x, perron("C", 0.3), c)`),
with the keywords `start` (`"zero"`, `"fixed"` with `g0`, `"stationary"`) and `gls` (GLS detrending at cbar), and all
of them take the keyword `engine`:

The three statistics, the t-ratio of the one-step regression, the one of `detrend_first(D)` and the one with `gls=cbar`,
have the zero, the fixed and the stationary start, with and without regimes (`vol`, see "The extensions of the limit").
Under GLS detrending there are two cases (the lemma on GLS detrending of the lead paper). If the span of the trend
functions contains a continuous function delta_0 that is one at the origin (an intercept is the main instance), the limit
is that of the zero start at the path J - J(0) delta_0, and with an intercept critical values at the unit root do not
change; the local power does (`dist_cdf(trend(0), q, -10, gls=-7, start="stationary")` is the power of the DF-GLS test
when the initial observation is drawn from the stationary law). For trend functions that vanish at the origin the start
remains in the limit. A level that is present only before a break is refused with `gls` and a start that is not zero
(that limit is not derived). With `gls` and trend functions that do not vanish at the origin a fixed start is computed
for |c gamma0| (int delta_0^2)^{1/2} up to 200, |c gamma0| for an intercept, and up to 50 with a local null value c0 that
is not zero.

`weight_first(D)` in place of D, with `gls=cbar`, weights the first observation of the GLS regression by
(1 - abar^2)^{1/2}, abar = 1 + cbar/n, as under a stationary start (Elliott 1999), instead of one: for any design, with a
zero and the stationary start, and with regimes; a fixed start is refused. The point-optimal functions take it as well:
`pt_envelope(weight_first(D), cs, start="stationary")` is the Gaussian power envelope under a stationary start, and
`pt_quantile` and `pt_power` the critical value and the power of the test of Elliott (1999), for every design with an
intercept.

```python
>>> E = weight_first(trend(0))                  # an intercept, the first observation weighted
>>> dist_quantile(E, 0.05, gls=-10)             # the 5% point of the GLS t-ratio
-2.736717001918518
>>> dist_cdf(E, -2.7367, -10, gls=-10, start="stationary")   # its power at c = -10 under a stationary start
0.3841932240577477

```

- `engine="auto"` (the default, for a case string as for a design) is the router's rule: where the classical engine accepts the arguments
  it takes, at each point, the faster engine where the two agree to 1e-10 and the more accurate one where they do not
  (for example the general engine for the t-ratio with a stationary start and c0 != 0, with a zero start and c0 > 0
  for -100 < c <= 1; the classical engine for the regions and for the ADFmax test with a zero start), and the general
  engine for every other design; a `method` other than `"auto"`, or `verified=True`, keeps the classical engine for a
  classical case; where it takes the general engine for a case string the two engines agree to about 1e-9, so that the
  values can move in the tenth digit against the versions before 0.5.0;
- `engine="classical"` and `engine="general"` force one engine (`"classical"` for the cases DK, DU, DT, SK, SU, ST,
  DG only, with the values of the versions before 0.5.0; `"general"` with the general engine's methods `"auto"`,
  `"line"` and `"paths"`).

For the designs whose numerator has rank one or two (polynomial trends of any order, an intercept with sines and
cosines, `detrend_first` of a continuous design that does not vanish at the origin; a zero or a stationary start and
least squares detrending) the general engine also has the line integral with the explicit kernel: the classical line
integral with P(t) and the two roots supplied by the general engine's transform. `dist_cdf`, `dist_pdf` and
`dist_quantile` choose by `method`: `"auto"` (the default) takes it at c0 = 0 for c >= -20, except just above the unit
root with deterministic terms, 0 < c <= 0.5, where the paths are 1.5 to 2.3 times faster, and with c0 > 0 at the points
x < 0 where the outer contour of the paths is the vertical line (there the paths do not resolve the two roots of the
parabola of such a point, and their one evaluation was off by up to 1e-3 in the lower tail); below the unit root it is 1.0 to 1.6 times faster than
the paths per value for -20 <= c <= 0 (`c/test/line_timing.c` of dflimit-matlab, November 27, 2026, and interleaved
timings, November 26), and the paths otherwise; `"line"`
forces it (`ValueError` with the reason where it does not cover the design) and `"paths"` the paths. `ltratio_cdf`,
`ltratio_pdf` and `ltratio_icdf` with a design pass `method="line"` or `"paths"` on (for a design that is a classical
case, `"line"` is the classical line integral). The classical engine's line integral takes its inner integrals on
fixed node layouts at c <= 0, c0 = 0 (15 to 20 times faster than the adaptive rules in case DK on one thread, 8 to 13
on four, 1.9 to 3.2 times in the other cases, 1.7 to 2.9 on four; November 27, 2026).

The general engine's own functions of a design have the names of the Julia package: `dist_cdf`, `dist_pdf`,
`dist_quantile`, `dist_moments` (the t-ratio), `coef_pdf`, `coef_quantile`, `coef_cdf_gp` (the coefficient statistic;
its distribution function is `coef_cdf` with the design), `local_power`, `lin_cdf`, `lin_pdf`, `lin_quantile`,
`v_cdf`, `v_pdf` (the linear form U - aV and the law of V), `adfmax_quantile`, `region_prob` (lines and parabolas),
and the companions `pt_cdf`, `pt_pdf`, `pt_quantile`, `pt_power`, `pt_envelope` (the point-optimal statistic of
Elliott, Rothenberg and Stock and the power envelope of any design), `lm_cdf`, `lm_quantile`, `lm_power` (the LM
statistic of Schmidt and Phillips; for trend functions whose span contains the constant and a linear trend, a
`ValueError` otherwise), `mza_cdf`, `mza_quantile` (MZ_alpha) and `msb_cdf`, `msb_quantile` (MSB), with
the options `c0`, `start`, `gamma0` (the fixed start), `gls`, `method` (the t-ratio) and, for the distribution
functions and densities, `verified` (the checked computation: two evaluations on different paths, a third where they differ by more than
1e-9) and `rule` (the rule of one evaluation of the t-ratio's paths: `"auto"`, the default, the thinner rules of
DFLimit.jl by regions of the start, the deterministic terms, `c` and `c0`, with the outer step 1.5 times as long and 16
and 32 nodes on the paths around the roots where they hold; `"present"` the rule before November 2026). Every value is
one evaluation by default. The engine's warnings (where one evaluation may be inaccurate) are
`RuntimeWarning`s.

```python
>>> from dflimit import *
>>> D = perron("C", [0.3, 0.7])                 # breaks in level and slope at 0.3 and 0.7
>>> ltratio_icdf([0.01, 0.05, 0.10], D)         # its asymptotic critical values
array([-5.28735943, -4.75056961, -4.46887591])
>>> ltratio_cdf(-4.75057, D, -10)               # the power of the 5% test at c = -10
0.09235786644711763
>>> ltratio_cdf(-2.86157, trend(0), -5)        # a classical case as a design (case DU)
0.11651356209343028
>>> pt_quantile(trend(1), 0.05, -13.5)          # the 5% critical value of the point-optimal test with a trend
5.704481449372031
>>> mza_quantile(trend(1), 0.05)                # MZ_alpha with a trend
-16.591095285246947

```

Far above the unit root, for c > 5.5, the general engine's inversion on paths by one evaluation may be off by more than
1e-5 in the upper tail for a design beyond the classical cases and for a fixed start with deterministic terms (Perron's
model C at c = 7 by 1.5e-5 in F, a linear trend with a fixed start at c = 7 by 8.7e-5), and it warns there
(`verified=True` checks it).

The general engine also gives ADFmax with a fixed start (through the router: `adfmax_cdf(x, "DU", c, g0=1.5,
engine="auto")`, or a design), and the regions and the linear form of case DK with a fixed start; the classical engine
has the zero and the stationary start only there, and refuses a fixed start. It refuses, with a `ValueError` that says
why: probabilities and levels outside (0, 1); every function of the general engine above c = 16 with deterministic terms
(10 with them and a fixed start) and above c = 20 without them (the range in which it is checked above the unit root;
there the roots of its transform are no longer resolved in double precision, and `engine="auto"` takes the classical
engine for the classical cases); the LM statistic above c = 10; the point-optimal statistic and `coef_cdf_gp` on their
fixed grid where the grid does not resolve the transform (far above the unit root; the message names the grid size `N`
that serves), the point-optimal statistic also at |q| beyond 0.15 N/asinh(umax) (1000 with the default grid); and a
design whose roots run off on the vertical line, where the paths around them would need more than a million nodes (such
as (1 + r, 1{r < 0.4}), which has no proper intercept); the classical cases far above the unit root at large |x| (x > 300,
in case DK with `c0 > c` at x < -20, and where the line integral exceeds its bounds) above c = 14, where the conditional
integral that computes them up to c = 14 (within 1.3e-8 of an independent computation in case DK, 5e-7 of the large-c law
in cases DU, DT) is off by up to 7.7e-5 in case DK and gives 1e44 in case DT; and any value of a
distribution function outside [0, 1] by more than 1e-8, which means a computation that failed. The law of V is 0 at
b <= 0.

Points of one call share the paths of the inversion, so pass a whole vector in one call. The engine caches up to 64
prepared designs, paths and refined lines; `empty_caches()` frees them.

## The extensions of the limit

Three extensions of the limit and the variance profile of a series, ported from DFLimit.jl to the C engine, with the same
names and arguments as in Julia, R and MATLAB:

- **Volatility and persistence regimes**: `volpath(breaks, omega)` and the keyword `vol` of `dist_cdf`, `dist_pdf`,
  `dist_quantile`, `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`: the limit of the t-ratio when the process is
  dJ = c(r) J dr + omega(r) dW with the standard deviation omega and, with `c` a sequence of one value per regime, the
  local-to-unity parameter piecewise constant between known dates (every `c` in [-480, 0]; the inversion on paths of
  the volatility transform). The detrending and the start are the engine's: least squares or GLS detrending
  (`gls=cbar`, also with `weight_first(D)`), the one-step regression or the statistic that detrends first
  (`detrend_first(D)`), each with a zero start, the stationary start of the first regime (`start="stationary"`:
  J(0) ~ N(0, omega_1^2/(-2 c_1)), which needs c < 0 on the first regime) or a fixed start (`gamma0`, or `g0` with a case
  string; not with `weight_first`); the case strings `"SK"`, `"SU"`, `"ST"` and `"DG"` take `vol` with their start and
  detrending. A fixed start under regimes is computed by the formula along parabolas alone: `verified=True` is an error,
  the largest |c| times |gamma0|/omega_1 (omega scaled so that the mean of its square is one) may be at most 500, and
  where a guard of the formula trips the value is NaN, with a warning. A path may have any number of
  regimes: from six on (but for a fixed start) the engine computes the transform by two sweeps over the regimes, the linear system of the lead
  paper's section on the joint moment generating function (its differential equation) solved backward and forward by
  the 2 x 2 transfer matrix of each regime, at a cost linear in their number and with the same values to rounding (the
  C engine's `dfl_det_step.c`; the model `StepModel` of DFLimit.jl), so that a path with one regime per observation is
  practical.
- **The variance profile of a series**: `variance_profile(y, D, lags=0, residuals="null")` estimates the variance path
  of the series `y` for the design `D` with one regime per observation, the estimator of the lead paper's proposition
  "An estimated variance path": the squared residuals of the differences on the differenced trend functions, with the
  jumps of the trend functions left in, and then on their own `lags` lags (`residuals="null"`, the default, the unit
  root imposed; `"level"` the residuals of the regression with the lagged level, which estimate the same profile but
  make the test reject too often), the observation after a jump taking the next one's value and the first `lags + 1`
  the mean of the first that exist. At it the functions with `vol` give the p-value of the t-ratio when the innovation
  variance changes in an unknown way. At the Treasury bill rate of the paper's illustration (681 observations, one
  regime each, 19 lags; the four statistics of the illustration) the profile takes 0.25 ms, a first p-value 0.6 to
  1.3 ms and each further one 10 to 30 microseconds (one thread or ten, warm; December 31, 2026).
- **A normal component**: the keyword `rho` of the same functions, the limit rho tau_c0 + sqrt(1 - rho^2) Z of the
  covariate-augmented t-ratio of Hansen (1995) at `c0=cadf_c0(c, rho, R)` and of the t-ratio of the slope in a
  predictive regression with a regressor local to unity at `c0=predictive_c0(c, rho, b)` (`method` `"auto"`, `"shift"`,
  the formula along parabolas with the shift of the argument, `"lines"`, the inversion on two lines with the normal
  component in the kernel, or `"mixture"`, the normal average of the t-ratio's distribution function). The shift of the
  argument, the default since 6 December 2026: the parabolic transform of rho tau_c0 + sqrt(1 - rho^2) Z is that of tau_c0
  at (omega + i (1 - rho^2)/2)/rho^2 up to a real constant, so the value at x is the formula along parabolas at x/rho with
  the transform on the line Im omega = (1 - rho^2)/(2 rho^2), on which it is the Poisson average of the real-axis table
  that the law of tau_c0 holds; a first value takes 6 to 40 ms on one thread and a further one 6 microseconds. `"auto"`
  takes it wherever the formula covers the law (c from -550 to 12, to 4 with a fixed start, to -1e-4 with a stationary
  start), and outside that range and with `verified=True` the rule of before (the lines for 0.1 <= rho^2 <= 0.99 with a
  zero or stationary start at c <= 0, the mixture otherwise).
- **The first seasonal t-ratio** of Hylleberg, Engle, Granger and Yoo at a harmonic frequency (the t-ratio of pi_3 for
  quarterly data), for any design: `hegy_t3_cdf`, `hegy_t3_pdf`, `hegy_t3_quantile`, by the sum of the residues at the
  roots of the engine's determinant on its outer contour, with `c0` and `vol`.

```python
from dflimit import volpath, dist_cdf, dist_quantile, ltratio_cdf, ltratio_icdf, predictive_c0, hegy_t3_quantile, trend
V = volpath([0.3], [1, 3])                           # the standard deviation triples at 30% of the sample
dist_cdf(trend(0), -2.86, 0, vol=V)
dist_quantile(trend(1), 0.05, [-3, 0, -10], vol=volpath([0.2, 0.7], [2, 1, 0.5]))
dist_quantile(trend(1), 0.05, 0, vol=V, gls=-13.5)   # DF-GLS (cbar = -13.5) under the variance break
ltratio_icdf(0.05, "SU", -5, vol=V)                  # the stationary start of the first regime
ltratio_cdf(1.645, "DU", 0, predictive_c0(0, -0.95), rho=-0.95)   # the predictive regression
hegy_t3_quantile(trend(0), 0.05)                     # the 5% critical value with seasonal dummies
from dflimit import perron, variance_profile
D = perron("C", 0.5); V = variance_profile(y, D, lags=4)   # the variance profile of a series y
dist_cdf(D, tau, 0, vol=V)                           # the p-value of the t-ratio tau at it
```

## The devices of Bao and Kan

The half-plane statistics of the six classical cases and the moments of the t-ratio are computed by default with the
numerical devices of Yong Bao and Raymond Kan, "Exact Finite-Sample Distribution and Moments of the Least Squares
Estimator in First-Order Autoregressions: O(1) Algorithms", as in the Julia package (its module `DFKan`), the MATLAB
programs and the R package (the C engine's `dfl_kan.c` and `dfl_det_kan.c`). The joint characteristic function of the
limit pair comes in closed forms that are free of cancellation on both sides of the unit root, with the branch of the
square root fixed at each point, and in Taylor-mode arithmetic (jets), so that its derivatives come out of the same
assembly. A statistic that rejects on a half-plane is one inversion along a ray, by adaptive quadrature over decades with
the tail completed by repeated integration by parts; the moments of the t-ratio are one-dimensional integrals of the
j-th derivative of the moment generating function, which one jet of order j gives at each node.

| function | the default | warm time in C against `method="engine"` |
|---|---|---|
| `coef_cdf`, `coef_icdf`, `coef_pdf`, `coef_mom` | the cases DK, DU, DT (zero or fixed start), SK, SU, ST, c <= 20 | 0.005 to 0.18 (quantiles 0.02; the density 0.03 against the general engine's) |
| `ltratio_lincdf` | case DK, a != 0, -100 <= c <= 4; the six cases through their designs, -100 <= c <= 2 | 0.07 to 0.24 |
| `power_envelope` | case DK (DU), c <= -1e-4 | 0.13 to 0.16 |
| `ltratio_mom` | the six cases, any c0 and fixed start, c <= 20, up to 31 moments | 0.013 to 0.23 |
| `pt_cdf`, `pt_pdf`, `pt_quantile`, `pt_power`, `pt_envelope` | any design, c <= 4 | 0.08 to 0.15 (quantiles 0.3 to 0.4, envelopes 0.2) |
| `coef_cdf_gp` | zero or stationary start, c <= 5 | 0.05 to 0.1 |

`method="inversion"` (`"jets"` for the moments) forces them, `method="engine"` is the computation of before, which
reproduces those values (`method="grid"` the fixed grid of the point-optimal functions and of `coef_cdf_gp`, also taken
where `N` or `umax` is given); `tol` is the tolerance (1e-12; 1e-10 relative for the moments), `verified=True`
recomputes by the engines the values whose error estimate exceeds it, `err=True` returns the tuple of the values and
their estimates (`info=True` for the moments), and a `RuntimeWarning` names the values whose estimate exceeds the
tolerance. The regions, the tolerances and the warnings are those of the Julia package, whose README lists the
comparisons behind them and the cases where the engines' one evaluation was wrong (the coefficient statistic of case DU
with a fixed start far from the unit root, the linear form and the moments with a fixed start above the unit root). The
values agree with DFLimit.jl to 6e-15 in the single inversions and the moments (`tests/test_kan.py`). The same devices
fix the branches inside the engines: P(t), M_0(t) and the labels of the roots of the classical line and contour
integrals and the argument of log P(t) in the general engine's line integral are determined at each point instead of
being continued along the grids, to 4e-13 the values of before, at the same cost.

## Example

```python
>>> from dflimit import *
>>> ltratio_icdf([0.01, 0.05, 0.10], "DU")     # asymptotic critical values of tau_mu
array([-3.430353  , -2.86156886, -2.56679107])
>>> ltratio_cdf(-2.86157, "DU", -5)             # limiting power of the 5% test at c = -5
0.11651356209343028
>>> ltratio_cdf(-2.86157, "SU", -5)             # the same with a stationary start
0.12496412271272261
>>> ltratio_cdf(0, "DK", 2, c0=2)               # t-ratio centred at the true value
0.650435561977683
>>> ltratio_cdf(-2, "DU", -5, g0=1.5)           # fixed start
0.8649772400771873
>>> ltratio_pdf(-2, "DT", -5)                   # density
0.5088008223322755
>>> ltratio_mom(4, "DT")                        # first four moments of tau_tau
array([ -2.18135582,   5.32067592, -14.0358001 ,  39.5544305 ])
>>> coef_cdf(-14.0936, "DU", -10)               # power of the 5% coefficient test at c = -10
0.4592525632076304
>>> ltratio_region({"type": "wap", "k": 3.6658, "omega": 10})    # size of the WAP test of the companion paper
0.04999962283465172
>>> ltratio_lincdf(-0.2639, -3.5, "DK", -7)     # power of the point-optimal test against cbar = -7 at c = -7
0.49938157210469375
>>> power_envelope([-5, -10], "DG")             # the power envelope of the trend case
array([0.11484596, 0.31005163])

```

(The last digits can differ by rounding between machines and numbers of threads.)

The engine uses all processors by default (on Windows at most 64); `ltratio_threads(n)` changes that, and so does the environment variable
`DFL_NTHREADS` (set before the first computation); `OMP_THREAD_LIMIT`, if set when the package is imported, caps the
default. The engine releases the GIL while it computes; calls from several Python threads run one after another,
each on all the worker threads.

## Installation

`dflimit` is an ordinary Python package with a C extension (the engine is C11 and the C++ of the Faddeeva package);
it needs Python 3.9 or later and NumPy.

```sh
pip install dflimit
```

installs it from PyPI, which carries wheels for Linux (x86_64 and aarch64, manylinux), macOS (Apple silicon and Intel) and
Windows (x86_64); there is one wheel per platform, which serves every CPython from 3.9 on (the tag `cp39-abi3`), and no
compiler is needed. The same files are on the Releases page of the GitHub repository `s-broda/dflimit-py`.

**From source** (on other platforms, or for the development version; needs a C and C++ compiler: the Xcode command line
tools on macOS (`xcode-select --install`), the compilers of the distribution on Linux, e.g. `build-essential`, the
Microsoft C++ Build Tools on Windows):

```sh
pip install git+https://github.com/s-broda/dflimit-py
```

The tests (`pip install pytest`, then `pytest tests` in a copy of the repository) compare the installed package with
the stored reference values of the Julia engine, as the tests of the R package do.

## Sibling implementations

The same functions, with the same names and arguments: the R package
[`dflimit`](https://github.com/s-broda/dflimit) (the same C engine, the same tests), the MATLAB package dflimit-matlab
(the MATLAB programs, and the C engine with a MEX gateway) and the Julia package
[`DFLimit.jl`](https://github.com/s-broda/DFLimit.jl), the Julia reference implementation.

## Licence and citation

MIT (see `LICENSE`); the Faddeeva package in `csrc/Faddeeva.cc` is by Steven G. Johnson, MIT licence (see
`COPYRIGHTS`). Please cite the lead paper when using the package, and the companion paper as well where you use the
representations of the classical cases (`CITATION.cff` has both).

The C engine in `csrc/` is copied from dflimit-matlab, the repository of the MATLAB package, which holds the C engine
(its directory `c/`), by `tools/sync-engine.sh` (the upstream commit is in `src/dflimit/UPSTREAM`, which is installed
with the package); do not edit those files here. The engine was developed in the companion paper's repository up to
commit b484d4f.
