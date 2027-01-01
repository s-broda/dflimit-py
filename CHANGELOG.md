# Changelog

## 0.7.0

The C engine is that of dflimit-matlab at a3b85a1. Every call written for 0.6.0 returns what it returned, but for
polynomial trends of order eight or more and a fixed start far from zero (below); the calls listed here as new were refused before.

### Polynomial trends of order eight or more (1 January 2027)

- `trend(p)` with p of eight or more returned the law of a smaller set of trend functions, without a warning, in 0.6.0 and
  before: with p = 8 the distribution function at c = 0, x = -4 was 0.577 and is 0.705. Every function that takes a design
  was affected, least squares and GLS detrending alike, and so were other designs whose trend functions are nearly
  dependent as they are written: powers of r or of t in `fdesign` and `design_from_matrix` from order eight, a trend of
  high order with breaks, exp(3r) next to exp(3.0000001r). (`ltrend(p)` was right.) The span of the trend functions is now
  found from the singular values of their coefficients. `trend(p)` and `ltrend(p)` agree to 1e-11 or better up to p = 12;
  orders five to seven, which were off by up to 1e-7, do too. From p = 14 `trend(p)` gives a `RuntimeWarning` that its
  powers do not resolve the span in double precision and names `ltrend`. Trend functions of very different size (1 and
  1e6 r) lost the smaller one in the same way, and do not any more; a trend function that is zero, or a combination of the
  others, no longer raises an error.

### Fixed starts far from zero (31 December 2026)

- The t-ratio's distribution with a fixed start far from zero (`g0` in `ltratio_cdf`, `ltratio_pdf` and
  `ltratio_icdf`, `gamma0` in `dist_cdf`, `dist_pdf` and `dist_quantile`, with a large |c gamma0| or a large gamma0)
  was inaccurate in 0.6.0 and before, by up to about 1e-2 at and below the unit root and about 0.2 above it (c = c0
  from 2, gamma0 from 10). It is corrected where the formula's checks pass; where they fail the value is NaN, with a
  `RuntimeWarning` that names the check, as it was under regimes already. With a fixed start no value is taken from
  the old engines any more.
- The rules above the unit root are those of DFLimit.jl, which were checked on 1,925 random laws (c up to 10, gamma0
  up to 60, seven designs) against finer grids: the largest error of a value that is returned is 2e-9. On a second map
  with GLS detrending and a fixed start of ordinary size above the unit root, where errors were up to 1e-5, up to 4e-7
  is left.
- Where there is no value. Above the unit root, from a gamma0 on at which the integrals need exponentials beyond
  double precision, whatever c0: at c = 4 from about 13 for no deterministic terms, an intercept and a trend, 14 to 23
  for a trend with a break; at c = 3 from about 15 to 17 for no terms and an intercept; at c = 2.5 from about 20 for
  no terms and 25 for an intercept, at c = 2 from 24 for no terms. Also above the unit root, by the older check, on
  part or all of the line, from gamma0 of about 80 on (no terms, c0 = 5, c = 0.25: 60), and for x below zero with c0
  far above c in single laws from 9 (a trend, c = 1.6, c0 = 10.56; an intercept from 12; 16 of 3,000 random laws with c from -3 to
  2.4, c0 from -9 to 13 and gamma0 from 3 to 40). At and below it: with no terms from |c gamma0| of about 800, and for
  c above -5 from gamma0 of about 100, with c0 = c close to the unit root from 30; with an intercept from |c gamma0|
  of about 800, for c0 = c at c = -3 from gamma0 = 150; with a trend from |c gamma0| of about 1,500. Under regimes
  gamma0 counts in units of the first regime's standard deviation. With GLS detrending single laws are refused (an
  intercept, c = -40, gamma0 = 1, c0 = -1, standard deviations 3 and 1 with the break at 0.1). On DFLimit.jl's 2,232
  random laws with c0 not zero and gamma0 up to 6, three quarters of them with GLS detrending or regimes, none is.
- A law that is refused is refused within about a second, and at once where the exponentials are the reason.
- 1,000 arguments of a law whose oscillating part is negligible take a fraction of the time: 12 ms in place of 75 for
  an intercept, c = c0 = -10, gamma0 = 2.

### The side on which the parabola turns, and laws above the unit root, faster (1 January 2027)

- Where the parabola turns back (c0 > 0 with x < 0, c0 < 0 with x > 0), and above the unit root, the engine sums the
  transform's integral a panel of sixteen nodes at a time (the new file `dfl_par_nodes.h`): a first value on these sides
  takes a third to a half of the time. No value changes by more than about 1e-14, and some with a large fixed start, whose
  sums overflowed (no deterministic terms, c = 0.5, gamma0 = 40), are no longer refused.
- Laws of one regime above the unit root take the transform from merged blocks as those at and below it do: a first value
  at c = 2 takes 1 to 2 ms in place of 3 to 8. With a fixed start and c above about 3.5 values change by up to 3e-10: the
  closed form of before lost that much, the blocks agree with a computation in 32 digits to about 1e-12.
- So do the last laws that did not: trend functions of degree eight or more, more than twelve of them, and GLS detrending
  with a fixed start that enters the denominator. A first value with fourteen trend functions or a trend of order nine
  takes 3 to 6 ms in place of 23 to 49.

### At most 64 threads on Windows (1 January 2027)

- The engine uses all processors by default (`ltratio_threads`), and on Windows now at most 64 threads. With more the
  engine did not wait for the others to finish, because the system call it waits with takes no more than 64.

### Two shortcuts, with one switch (31 December 2026)

- On by default. The three laws without a parameter (no deterministic terms, an intercept, a linear trend; c = c0 = 0, a
  zero start, a constant variance) come from fixed coefficients computed in extended precision, the distribution function
  within 1e-15. For any other law the distribution function and the density come from polynomials fitted to the method's
  own values in a call with 100 arguments or more on a stretch of two units (within 2e-12 and 2e-11 of the method), and 40
  quantiles or more of one law from Newton's method on them, with a last step on the method's distribution function. Which
  of them a call uses depends on its arguments alone.
- The keyword `shortcuts` (True, False, or None, the setting) of `dist_cdf`, `dist_pdf`, `dist_quantile`,
  `dist_cdf_each`, `dist_quantile_each`, `ltratio_cdf`, `ltratio_pdf` and `ltratio_icdf` for one call, and
  `shortcuts(on=None)`, which sets it for all later calls and returns it. Without the shortcuts every value comes from the
  method, as before.
- A long vector of arguments therefore equals the scalar calls only to these differences, no longer bit for bit;
  with `shortcuts=False` it does.

### Many laws in one call (30 December 2026)

- `dist_cdf_each(D, x, c=0, *, c0, start, gamma0, gls, vol)` and `dist_quantile_each(D, p, c=0, ...)`, as in DFLimit.jl:
  `dist_cdf` and `dist_quantile` for many laws in one call. Each argument (but `start`) is one value for all laws or a
  sequence with an element a law: the p-values of many series, each with its own variance path
  (`dist_cdf_each(D, tau, 0, vol=paths)`), the power curve of a test (`dist_cdf_each(D, cv, cs)`), a critical value for
  each path. The laws are spread over the worker threads, one thread a law, and equal laws are computed once. The values
  are those of the calls one law at a time. An element of `x` may be a vector of points, and an element of `c` a
  sequence with one value per regime. `verified` and `rho` are not taken.

### The first value of a new law (30 December 2026)

- The C engine is that of dflimit-matlab at 9508976. The set-up of a law, which the first value of the t-ratio's
  distribution at a new design, c, start or variance path needs, takes much less time, above all for a path with many
  regimes: the regimes are merged in blocks beforehand (the new file `dfl_det_tree.c`), and the tabulated function is
  computed at sixteen arguments at a time (`dfl_par_batch.c`). The values change by rounding only: in the package's
  reference values the distribution function stays within 1e-10. Far in the tails, where the density is tiny, a quantile
  can move by more than 1e-9 (by up to 1.5e-8 at the 0.0001 and 0.999999 points of the reference file); the test asks
  there for an error of at most 1e-10 in the distribution function.

### GLS detrending with a stationary start (27 December 2026)

- `gls=cbar` together with `start="stationary"` (c < 0): the limit of the DF-GLS t-ratio when the initial observation is
  drawn from the stationary law, in the two cases of the lemma on GLS detrending of the lead paper. If the span of
  the trend functions contains a continuous function delta_0 that is one at the origin (an intercept is the main
  instance), the limit is that of the zero start at the path J - J(0) delta_0, and the numerator keeps rank one. For
  trend functions that vanish at the origin the path is J itself and the numerator, {J_g(1)^2 - J(0)^2 - 1}/2, has rank
  two with one root of each sign. The t-ratio's functions take it (`ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`,
  `ltratio_mom`, `dist_cdf`, `dist_pdf`, `dist_quantile`, `dist_moments`), and so do the functions of the same pair: the
  coefficient statistic (`coef_cdf`, `coef_pdf`, `coef_icdf`, `coef_quantile`, `coef_cdf_gp`), the linear form and the law
  of the denominator (`lin_cdf`, `v_cdf`, `ltratio_lincdf`), MZ_alpha and MSB (`mza_cdf`, `msb_cdf` and their quantiles,
  which have the new keywords `start` and `gamma0`).
- With an intercept critical values and p-values at the unit root do not change; the local power does. At the 5% point
  with an intercept and cbar = -7 the power at c = -10 is 0.430 with a stationary start and 0.758 with a zero start.
- Refused with `gls` and a start that is not zero: a design with a level that is present only before a break (its trend
  functions do not vanish at the origin, but the continuous ones in their span do; not derived). The point-optimal
  functions (`pt_cdf`, `pt_pdf`, `pt_quantile`, `pt_power`, `pt_envelope`) have the keywords `start` and `gamma0` and name
  their restriction to the zero start when they are called with another one, but for `weight_first` (below).

### The stationary start for every statistic, with and without regimes (27 December 2026)

- `start="stationary"` for the statistic that detrends first (`detrend_first`), with and without a variance path, and
  for GLS detrending (`gls`) with a variance path (`vol`), where it is the stationary start of the first regime. The
  start enters the numerator of the statistic that detrends first as it does in the one-step regression, with that statistic's own
  matrix (the corollary on a normal start of the lead paper).

### The fixed start for every statistic, with and without regimes (27 December 2026)

- `start="fixed"` with `gamma0` (`g0` in the functions `ltratio_*`) for the statistic that detrends first and with GLS
  detrending (the lemma on the start in U_d and the proposition on a fixed start under GLS detrending in the lead paper's
  supplement). For the statistic that detrends first the engine's fixed start applies with that statistic's matrix. Under
  GLS detrending, with a continuous function of the span that is one at the origin
  the start is in the denominator as well, and the exponent of the transform gains two terms linear in t; for trend
  functions that vanish at the origin it is in the numerator alone. With an intercept critical values at the unit root do
  not depend on the start.
- GLS detrending with a fixed start and trend functions that do not vanish at the origin takes |c gamma0| (int
  delta_0^2)^{1/2} (|c gamma0| for an intercept; with regimes over omega_1) up to 200, and up to 50 with c0 not zero (a
  `ValueError` beyond), and the t-ratio's functions return NaN with a `RuntimeWarning` where a guard of the formula trips.
- A fixed start under regimes (`vol`) for each of the three statistics, by the formula along parabolas (refused before).
  There is no second evaluation: `verified=True` raises a `ValueError`. The largest |c| times |gamma0|/omega_1 may be at
  most 500, and where a guard of the formula trips the value is NaN, with a `RuntimeWarning`.

### GLS detrending with the first observation weighted (27 December 2026)

- `weight_first(D)` in place of D, together with `gls=cbar`, weights the first observation of the regression of GLS
  detrending by (1 - abar^2)^{1/2}, as under a stationary start (Elliott, G. (1999), "Efficient tests for a unit root when
  the initial observation is drawn from its unconditional distribution", International Economic Review 40, 767-783),
  instead of one: `ltratio_cdf(x, weight_first(trend(0)), c, gls=-10, start="stationary")`. It takes any design, also a
  level that is present only before a break, with a zero and with the stationary start, and with regimes; a fixed start is
  refused, and so are `weight_first(detrend_first(D))` and `detrend_first(weight_first(D))`. The GLS statistic with weight
  one is unchanged. The property `weighted` of a `Design` marks it.
- The point-optimal functions take `weight_first(D)` as well: the test of Elliott (1999), whose power at c = cbar,
  `pt_envelope(weight_first(D), cs, start="stationary")` (also `power_envelope`), is the Gaussian power envelope under a
  stationary start, for every design with an intercept. Without an intercept it is refused (the law at the unit root would
  depend on the first observation), as is a fixed start.

### Tests and messages

- `tests/test_starts.py` with `tests/ref/start_ref.txt`, a subset of the reference values of the C engine's own test,
  written by `tools/start-ref.py`. Three calls of `tests/test_extensions.py` that had to fail are computed now.
- The errors of the general engine name the design and the options in the words of the Python functions.

## 0.6.0 (2026-12-20)

### A fixed start with two breaks or more: wrong values without a warning (19 December 2026)

- With a fixed start (`gamma0` not zero) and a design with two breaks or more, `dist_cdf`, `dist_pdf`, `dist_quantile`
  and the functions `ltratio_*` with a design could return wrong values without a warning. With two or three breaks
  the errors sit in a window above the unit root, c from about 3 to 4, and reach order one: for model A with breaks at
  0.05, 0.5 and 0.95, c = c0 = 2.99 and a start of 2, the 1% point came out as -2.337 (C engine) where it is -2.567,
  and the density was negative near it. With four breaks or more they also occur at and below the unit root, there in
  the upper part of the distribution and small (with six breaks up to 1e-6 in F and 2.5e-4 in f in the examples
  found), so that they looked plausible.
- The cause: the coefficients of the numerator of the fixed start's exponent were interpolated on one circle inside
  the poles, where the leading ones are lost to rounding, and the formula along parabolas uses them at arguments in
  the hundreds. The C engine (`nodedata` in `dfl_par.c`) now samples several circles and takes each coefficient from
  the one on which its measured error is smallest. The guard did not see the error, since it measures the smoothness
  of the table. Found and repaired by Raymond Kan.
- Laws with a zero or a stationary start do not change. The other laws with a fixed start change by less than 1e-10.
- Eight such laws are in the reference values (`tests/ref/par_ref.txt`, cases 289 to 296): the tests passed with the
  error before, and fail with it now.
- The guard now looks at the transform itself. With a fixed start, when a law is set up, each node of its grid compares
  the exponent of the start's term from its stored coefficients with a direct evaluation, at up to fourteen arguments,
  and looks at the modulus of the transform there, which cannot exceed one. A law in which the first differs by more
  than 1e-9, or the second exceeds one by more than 1e-8, is handed to the old engines with a warning that names the
  reason, as a law with an unresolved table is. In 720 laws with a fixed start (up to six breaks, c from -30 to 4) the
  first read 2e-11 at most, and it trips on the error above. The checks cost 4 to 6 per cent of the set-up of a law
  with a fixed start and nothing for the other laws; values do not change. Proposed by Raymond Kan.
- `verified = True` no longer returns the formula's value where the two evaluations differ by more than 1e-9: it returns
  NaN at those arguments, with the warning that names both values, and a quantile whose check fails is NaN. In the
  laws above the value returned until now was the wrong one of the two. Where the second evaluation has no value the
  result is NaN as well, with a warning.
- Where the guard hands a value to the old engines and their inversion on paths has no value either, the result is NaN
  with a second warning.

### The breaks at which a design jumps (14 and 15 December 2026)

- `Design.jumps`: the break points at which the regressors jump, by the C engine's own rule (some regressor's values on
  its two sides differ by more than 1e-6 of that regressor's range); kinks and computational breaks are left out, also
  those of a Legendre basis of high degree (`ltrend(p)` with p >= 8) and of a regressor with large values, which the
  engine's earlier rule (1e-12 in absolute value) took for jumps. The law of the one-step statistic does not change by
  that (to 1e-11); the GLS law of `ltrend(16)`, an error before, is computed.
- The distribution function is returned in [0, 1]: far in the tails the rounding left values up to about 1e-10 below 0
  or above 1 in `dist_cdf` and `ltratio_cdf` (1 + 1.1e-10 with a fixed start at c = -300), which the C engine now sets
  to 0 or 1.

### The engine compiles with musl (14 December 2026)

- A build from source on Linux with the musl C library (Alpine Linux) stopped at `dfl_gen.c`: one function of the C
  engine is compiled in two versions, with and without AVX2, by the attribute `target_clones`, which needs indirect
  functions, and musl has none. The attribute is now used with glibc only; with musl the version without AVX2 is
  compiled. No value changes. (The wheels are built for glibc; there are none for musl.)

### Two repairs of the C engine (13 December 2026)

- A memory leak in the general engine (the C engine of dflimit-matlab, `cpath` of `dfl_det_path.c`): about 22 KB were
  lost for every distinct law (design, c, start) computed on a path around the roots, without bound over a loop of
  parameter values. It concerned the functions on the previous engines (`coef_*`, `lin_cdf`, `region_prob`,
  `adfmax_*`, `power_envelope`, `pt_*`, `lm_*`, `msb_*`, `verified=True`); `dist_cdf`, `dist_pdf` and `dist_quantile`
  by the form along parabolas were not affected.
- With an empty argument the engine copied zero bytes to the address of an empty array, which the C standard does not
  allow where that address is not valid. No value changes.

### One method for the t-ratio's distribution

`ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf` (case strings and designs), `dist_cdf`, `dist_pdf`, `dist_quantile` and,
through them, `local_power` compute by the form along parabolas of the lead paper's inversion formula (the C engine's
`dfl_par.c`, a port of `src/DFPar.jl` of DFLimit.jl; dflimit-matlab 80e6c99): the characteristic
function integrated along parabolas is tabulated once for a law, and every value is one integral of a fixed kernel. It
covers every design, c0 on both sides, the three starts, GLS detrending, the statistic that detrends first and variance
paths with one c or one for each regime.

- Speed: the distribution function at 1,000 arguments takes 12 to 17 ms from scratch on one thread and 4 to 9 ms on
  four (cases DK, DU, DT, a break in level and slope), a single value 2 to 8 ms, 1,000 scalar calls on a cached law 10.5
  ms; on the side on which the parabola turns back (c0 > 0 with x < 0, c0 < 0 with x > 0) the first value takes 5 to
  9 ms on one thread (see below). The values agree with those of
  DFLimit.jl to 1e-10 (quantiles to 1e-9 relative).
- Breaking: the keywords `method` and `engine` are removed from these functions (a `ValueError` names them; with
  `rho != 1` they are still taken, by the previous engines), and `rule` is taken with `verified=True` only. A fixed
  start (`g0`, `gamma0` not zero) with c > 4 is a `ValueError` (the tables of some designs fail beyond, and
  the previous engines are not reliable). c > 12 is a
  `ValueError` (the previous engines went to 16 or 20 and were unreliable there). The quantile searches start at
  `x0=-1.5` and stop at `tol=1e-11`.
- `verified=True` is a second evaluation by the previous checked engines, with a warning where the two differ by more
  than 1e-9 and an error where those engines refuse the case.
- The side on which the parabola turns (3 December 2026, as in DFLimit.jl and the C engine of dflimit-matlab): the
  oscillating part of the tabulated function is separated by a ray from the turn of the parabola, in place of a smooth
  window. A first value there takes 5 to 9 ms in the C engine on one thread (62 to 138 before) and a further value 6
  to 9 microseconds (69 to 105). Laws that were handed to the previous engines and no longer are: c0 > c > 0; c0 just
  below c above the unit root (c = 10 to 12 with c0 = c - 1, where the hand-over took 0.3 to 0.5 s a value); fixed
  starts with |c g0| of 80 and more. Two rules on that side are corrected (near x* far below the unit root, off by
  5e-9 at c = -80, c0 = 2; the tail of the oscillating part with a fixed start far below the unit root, F off by 2e-5
  at g0 = 2, c = -60, c0 = 5). Every law with c0 = 0 and c <= 0 returns the values of before.
- Nothing handed to the previous engines (3 December 2026, evening, as in DFLimit.jl and the C engine of
  dflimit-matlab). The laws whose tables were left unresolved are computed by the formula: fixed starts far below the
  unit root and above it, GLS detrending above it; each was a rule of quadrature. A fixed start is computed up to
  c = 4 (3 before). Two corrections reach laws with a zero start: on the side on which the parabola turns with a large
  c0 the two parts of the tabulated function could disagree on where the table breaks, in windows of about 1% of the
  argument (no deterministic terms, c = 0, c0 = 15 was off by 1.5e-5 near its 1e-4 point, and not monotone there, in
  the version of the afternoon of 3 December); and a NaN in a table now reaches the guard. Every other law with a zero
  or a stationary start returns the values of before.
- What still comes from the previous engines: a normal component with `method` `"lines"` or `"mixture"`,
  `verified=True`, `rho = -1` or c outside the formula's range (see the next section), the other functions
  (`ltratio_mom`, `coef_*`, `adfmax_*`, `ltratio_region` except the parabola, `ltratio_lincdf`, `power_envelope`, `pt_*`, `lm_*`, `mza_*`, `msb_*`), and
  the few laws whose table is not resolved (found only within 1e-7 of zero for a fixed start with c0 = 0 and
  |c g0| >= 750), with a warning that names the case. The previous functions
  remain, private, as `_ltratio_cdf_old`, `_ltratio_pdf_old`, `_ltratio_icdf_old`, `_dist_cdf_old`, `_dist_pdf_old`
  and `_dist_quantile_old`.
- Eight laws are kept between calls (`empty_caches()` frees them), and a vector of arguments goes over the threads.
  New tests: `tests/test_parabola.py` with the reference values of DFLimit.jl.

### A normal component on the formula along parabolas (6 December 2026, as in DFLimit.jl)

- The shift of the argument (the C engine of dflimit-matlab, branch shift-route, 9facf4e; DFLimit.jl 3703a3f): a normal
  component (`rho != 1`, the law of rho tau_c0 + sqrt(1 - rho^2) Z: the covariate-augmented t-ratio, the predictive
  regression) is computed by default (`method="auto"`, or `"shift"` by name) by the formula along parabolas. The
  parabolic transform of rho tau_c0 + sqrt(1 - rho^2) Z is that of tau_c0 at (omega + i (1 - rho^2)/2)/rho^2, up to a
  real constant, so the value at x is the t-ratio's formula at x/rho with the transform on the line Im omega =
  (1 - rho^2)/(2 rho^2); on that line the transform is the Poisson average of its values on the real axis, which the
  law of tau_c0 tabulates already. A first value takes 6 to 40 ms on one thread and a further one 6 microseconds (the
  inversion on two lines took 58 to 480 ms a value, the normal average on the previous engines seconds above the unit
  root); the values agree with those of DFLimit.jl to 4.5e-12 in F, 1.6e-11 in f and 1.8e-10 in the quantiles (30
  laws, `tests/ref/shift_ref.txt`).
- `"auto"` takes the shift of the argument wherever the formula covers the law: c from -550 to 12, to 4 with a fixed
  start, to -1e-4 with a stationary start; every rho, c0 and start. Outside that range, and with `verified=True`, it
  takes the rule of before (the lines for 0.1 <= rho^2 <= 0.99 with a zero or stationary start at c <= 0, the mixture
  otherwise); `"lines"` and `"mixture"` remain by name, and `"shift"` by name outside the range raises a `ValueError`.
  rho = -1 and rho = 0 as before.
- The parabola region (`region_prob`, and `ltratio_region` with the general engine, type `"parabola"`: the t-ratio's
  region) is computed by the formula along parabolas, by `dist_cdf` with its range of c, instead of the previous engines
  (within 4e-14 of them).
- New tests in `tests/test_parabola.py`: the reference values of the shift (30 laws through `dist_*` and `ltratio_*`
  with the design), the rule, `verified=True`, the refusals, the reflection and the parabola region.

## 0.5.0 (2026-11-27)

### The general engine and the automatic choice

The general engine of the C engine (dflimit-matlab, its branch `general-engine`; the port of the general engine of
DFLimit.jl): the limits for any piecewise smooth deterministic terms, by the inversion formula on paths around the roots
of the determinant of the joint moment generating function. The engine is chosen automatically by default
(`engine="auto"`, also for a case string): where the router's rule takes the general engine for a case string the two
engines agree to about 1e-9, and the values move in the tenth digit or below against 0.4.x; `engine="classical"` gives
the classical values, bit for bit those of before.

- Designs: the immutable class `Design` and its constructors `trend`, `perron`, `fdesign`, `ltrend`,
  `design_from_matrix` and `detrend_first` (the names of the Julia package), with `Design.value` and `Design.regmat`.
- The general engine's functions of a design: `dist_cdf`, `dist_pdf`, `dist_quantile`, `dist_moments`, `coef_pdf`,
  `coef_quantile`, `coef_cdf_gp`, `local_power`, `lin_cdf`, `lin_pdf`, `lin_quantile`, `v_cdf`, `v_pdf`,
  `adfmax_quantile`, `region_prob`, and the companions `pt_cdf`, `pt_pdf`, `pt_quantile`, `pt_power`, `pt_envelope`
  (the point-optimal statistic and the power envelope of any design), `lm_cdf`, `lm_quantile`, `lm_power` (the LM
  statistic), `mza_cdf`, `mza_quantile` (MZ_alpha), `msb_cdf`, `msb_quantile` (MSB); `empty_caches`. The options are
  keywords: `c0`, `start` (`"zero"`, `"fixed"`, `"stationary"`), `gamma0`, `gls` and `verified`.
- The router: `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `ltratio_mom`, `coef_cdf`, `coef_icdf`, `adfmax_cdf`,
  `adfmax_pdf`, `adfmax_icdf`, `ltratio_lincdf`, `power_envelope` and `ltratio_region` take a design in place of the
  case (with the keywords `start` and `gls`) and the keyword `engine`: `"auto"` (the default, also given as `None`)
  the rule of the router for a case string as for a design (the faster engine where the two agree, the more accurate
  where they do not, the general engine where the classical one does not apply), `"classical"` and `"general"` force
  one engine. The general engine's warnings are `RuntimeWarning`s.
- ADFmax with a fixed start (`g0` of `adfmax_cdf`, `adfmax_pdf`, `adfmax_icdf`, with `engine="auto"` or
  `"general"` for a case string, or a design) and the regions and the linear form of case DK with a fixed start (`g0`
  of `ltratio_region` and `ltratio_lincdf`) take the general engine; the classical engine, which has the zero and the
  stationary start only there, refuses a fixed start.
- The C engine of dflimit-matlab 4910ea2: the line integral with the explicit kernel for the general designs of rank one
  or two (polynomial trends of any order, an intercept with sines and cosines, the statistic that detrends first for a
  continuous design with d(0) != 0; zero or stationary start, least squares detrending): `dist_cdf`, `dist_pdf` and
  `dist_quantile` take `method="auto"` (the default), `"line"` or `"paths"`; `"auto"` takes the line integral at
  `c0 = 0` for `c >= -20`, 2.2 to 3.5 times faster than the inversion on paths per value and 1.8 to 2.7 times per
  quantile, and the paths elsewhere; `"line"` raises `ValueError` with the reason where it does not cover the design.
  `ltratio_cdf`, `ltratio_pdf` and `ltratio_icdf` with a design take `method="line"` (for a design that is a classical
  case, the classical line integral) or `"paths"` (the general engine's paths). The values at `c0 = 0` for these designs
  move within 2e-11. The classical line integral takes its inner integrals on fixed node layouts at `c <= 0`, `c0 = 0`
  (as the Julia engine; 8 to 20 times faster in case DK, 2 to 3 times in the other cases, the values within 3.2e-12 of
  before), so that the router keeps the classical engine at `c0 = 0` below `c = -20` again, and the coefficient
  statistic (`coef_cdf`, `coef_icdf`) takes the classical engine at its points with `c0 + y > 0` and in case DU (its
  slowdown by three times at `c = -5` in case DU is gone). A quantile search whose last Newton step was below half an
  ulp no longer falls into bisection.
- `ltratio_region` with `engine="auto"` takes the engine of the C router (`dfl_autoengine`) for the parabola: the general
  engine at c0 = 0 for -20 <= c <= 0 (its line integral, 3.5 to 45 times faster than the classical region code), as the
  MEX file and DFLimit.jl; it took the classical engine for every region of case DK, and its docstring described the
  rule before (the line 2.7 to 3.1 times faster by the classical engine).

### Extensions of the limit

- The extensions of the limit (the C engine of dflimit-matlab, branch extensions): volatility and persistence regimes
  (`volpath`, `VolPath` and the keyword `vol` of `dist_cdf`, `dist_pdf`, `dist_quantile`, `ltratio_cdf`, `ltratio_pdf`,
  `ltratio_icdf`, with `c` a sequence of one value per regime), a normal component (the keyword `rho` of the same
  functions: the covariate-augmented t-ratio and the predictive regression, `cadf_c0`, `predictive_c0`;
  `method="lines"` or `"mixture"`), and the first seasonal t-ratio of Hylleberg, Engle, Granger and Yoo (`hegy_t3_cdf`,
  `hegy_t3_pdf`, `hegy_t3_quantile`). Calls without them are unchanged. The general engine's outer contour is steepened
  while either group of roots leaves its side of the imaginary axis (the engine's designs are not affected). Tests
  against the reference values of the Julia engine (`tests/ref/ext_ref.txt`).
- The C engine of dflimit-matlab 8be66f6 (November 28, 2026; the regime variants of DFLimit.jl): `vol` now goes with
  GLS detrending (`gls=cbar`), with the statistic that detrends first (a design from `detrend_first`) and with a
  stationary start, that of the first regime (`start="stationary"`: J(0) ~ N(0, omega_1^2/(-2 c_1)), which needs
  c < 0 on the first regime), where it was the zero start with least squares detrending in the one-step regression; the
  case strings `"SK"`, `"SU"`, `"ST"` and `"DG"` of `ltratio_cdf`, `ltratio_pdf` and `ltratio_icdf` take `vol` with
  their start and detrending. A fixed start (`gamma0 != 0`, or `g0` with a case string) under more than one regime is
  refused with a `ValueError`: the engine's paths of a fixed start are laid for a constant variance and persistence,
  and under regimes they fail or lose accuracy for starts of moderate size. GLS detrending and the statistic that
  detrends first keep the zero start, as without regimes. The values of the regimes computed before are unchanged (bit
  for bit). Tests against the new reference values of the Julia engine (the distribution functions, densities and
  quantiles of the variants, the case strings with `vol`, the warning on the vertical line with GLS detrending at
  cbar = -2, five new argument errors; the two that asserted the lifted refusals are gone) and the three variants at a
  dummy regime boundary against the engine itself.
- The C engine of dflimit-matlab ffeb48e (November 28, 2026): the outer contour under regimes starts at 70 degrees, as
  in DFLimit.jl. Under regimes a root of the transform can come close to the imaginary axis far out on the engine's
  45-degree hyperbola (an early regime of high variance with a break in the deterministic terms or a persistence that
  changes); its part of the outer integrand is then not damped and turns faster than the outer step resolves. The
  default rule of one evaluation lost the same amount at every x, more than 1e-5 in 17 of 1456 cases (3.8e-4 at most),
  and in the far upper tail `dist_cdf` refused the value with its range error. The hyperbola under regimes now starts
  at 70 degrees with a thin outer step (`rule="thin"` and `"outer"`) of twice its own: the largest error on those cases
  is 1.7e-8, on 195 nodes on average against 140, and one value takes 1.3 to 1.6 times as long (1.2 to 1.4 times in
  Julia). The values under regimes move by the error they had: up to 4e-10 in F, 1.2e-8 in f and 5e-10 in the
  quantiles on the cases of `tests/ref/ext_ref.txt`, which is written anew. The engine's own designs keep their
  contour, bit for bit. Tests: the four cases of DFLimit.jl in which the thin step on the 45-degree hyperbola failed,
  against the checked computation into the far upper tail.
- The C engine of dflimit-matlab 21d6fb9 (branch order-n, November 30, 2026), the regimes by two sweeps of DFLimit.jl
  (branch order-n, `src/DFDet_step.jl`): from six regimes on the transform under volatility and persistence regimes is
  computed with the design's own functionals only, whose covariances come from two sweeps over the regimes (the linear
  system of the lead paper's section on the joint moment generating function, its differential equation, solved
  backward and forward by the 2 x 2 transfer matrix of each regime), at a cost linear in the number of regimes; the
  model of before carried the value of the path at every regime date as a functional, at a cost that grew with the cube
  of their number. The choice is automatic and nothing in the interface changes; below six regimes the values are those
  of before, bit for bit, and from six on the two routes agree to 1e-13 in the distribution function (the tests of the C
  engine). The gateway took at most 64 regimes; it now takes a path of any number (`vol` with one regime per
  observation: a first value at 681 regimes in 0.15 to 0.28 s, each further one in 3 to 8 ms, ten threads). The new
  engine file `csrc/dfl_det_step.c` is in the file list of `tools/sync-engine.sh` and in the sources of `setup.py`.
- `variance_profile(y, D, lags=0, residuals="null")` (new; `variance_profile` of DFLimit.jl): the variance profile of
  the series `y` for the design `D` with one regime per observation, as a `VolPath` for `vol`, the estimator of the lead
  paper's proposition "An estimated variance path", at which `dist_cdf` and the other functions with `vol` give the
  p-value of the t-ratio when the innovation variance changes in an unknown way. The unit root is imposed, in two
  steps: the differences are regressed on the differenced trend functions, with the jumps of the trend functions left
  in, and those residuals on their own `lags` lags; the squared residual of an observation that follows a jump is that
  of the next observation, and the first `lags + 1` take the mean of the first that exist. `residuals="level"` takes the
  residuals of the regression with the lagged level instead, which estimate the same profile but make the test reject
  too often; it is there so that the comparison can be reproduced. A residual that is zero is refused. Computed by the
  C engine (`dfl_variance_profile`, the gateway's new entry point `profile`). Tests (`tests/test_profile.py`): the
  profile against a hand computation at 0 and 2 lags and against the values of DFLimit.jl (`tests/ref/step_ref.txt`, a
  subset of `c/test/step_ref.txt` of dflimit-matlab), the refusals, the p-values and 5% points of the four statistics
  of the paper's illustration at the profile of the Treasury bill rate (`tests/ref/tb3ms.txt`; p-values 0.392, 0.217,
  0.021 and 0.019 for the linear trend, the break in level and slope, the break in the slope with the statistic that
  detrends first and with GLS detrending), the regime calls at 18 and 55 regimes against the Julia engine, and 661
  regimes of equal variance against the engine without regimes.

### Repairs

Four errors of the engine are repaired first (the C engine of dflimit-matlab 0.5.0, the repairs of DFLimit.jl 0.5.0; the
next four entries, outside whose regions the values are unchanged), then the later repairs.

- Large `x` above the unit root crashed Python. In the bulk of the distribution at `c = 7` and beyond (`x` in the
  hundreds) the line integral needs a Gauss-Legendre rule of more than 4096 nodes, which the engine does not hold:
  `ltratio_cdf(751, "DT", 7)` ended the interpreter with a segmentation fault. Such a point is now refused before it
  is evaluated, and `method="auto"` takes the conditional integral there (0.990824, in 0.2 seconds).
- A negative local null value near zero took unbounded memory. With `c0 < 0` close to zero and `x > 0`, in every case
  and with every start, the paths of the line integral grow like `(x/c0)^2` and every node was stored:
  `ltratio_cdf(0.05, "SK", -1e-3, c0=-1e-3)` took more than 2 GB within two seconds, with no bound. Paths are now
  summed as they are built and limited to two million nodes; beyond that `method="auto"` takes the conditional
  integral, with a `RuntimeWarning` where its value is flagged, and `method="single"` (and case DG, which has the line
  integral only) raises a `ValueError` that names the arguments. Below the limit such a call needs a few megabytes
  instead of up to 1 GB.
- Wrong values with a fixed start. With a fixed start (`g0 != 0`), `c0` of -0.01 or -0.001, `x > 0` and `c >= 0`, the
  line integral returned wrong values, from errors of 1e-7 and 2.4e-3 that look plausible to 1e74 and beyond:
  `ltratio_cdf(1.5, "DK", 0, c0=-0.01, g0=1)` gave 6.03e74 for 0.960992, `ltratio_cdf(1.5, "DK", 2, c0=-0.01, g0=1)`
  0.08440 for 0.08676. Case DK was affected by default, cases DU and DT with `method="single"`. A piece of the path
  that should descend climbed and cancelled against its neighbour; such a piece is now cut back. The same fault gave
  -3.5e86 for 0.48 in case DU with `c=-20`, `c0=1`, `g0=1`, `method="single"`, and 1.1e13 for 0.68267 for
  `ltratio_cdf(0, "DK", 0, c0=-1e-4)`.
- Wrong values of the linear form for small `|a|`. `ltratio_lincdf` inverted the characteristic function of U - aV by
  the formula of Gil-Pelaez on a grid that ends at u = 4000. At `a = 0` (the law of U, whose density is infinite at
  the edge b = -1/2 of its support) the transform decays only like u^(-1/2), and the values were off by up to 7e-2
  within 1e-3 of the edge, 1e-2 within 1e-2 of it and 1e-4 in the bulk, in cases DK and DG alike, as low as -1.5e-2
  below the support and above 1 by up to 5e-5: `ltratio_lincdf(-0.4, 0, "DK")` gave 0.345291 for 0.345279
  (`math.erf(math.sqrt(0.1))`), `ltratio_lincdf(-0.5, 0, "DG")` 0.0197 for 0. The error stays at that size for `|a|`
  up to about 3e-3, falls to 1e-3 in case DK (4e-5 in case DG) at `|a| = 0.3`, and is larger where U and V are
  concentrated (`c` of -50 and below) and where U - aV is wide (up to 1.2e-2 in case DK at `c = 5`); `P(V <= b)` (`a =
  NaN`) was off by 4e-2 at `c = -200`. Where the transform has not decayed by the end of the grid, or `c > 0`, the
  value now comes from a conditional integral (the region {U <= aV + b} in case DK, the conditional integral given U +
  1/2 in case DG), to about 1e-10, within [0, 1] and 0 below the support; `P(V <= b)` takes a longer or finer grid.
  `power_envelope` near `c = 0` takes the conditional integral too (in case DG it fell below `alpha` there).
  `ltratio_lincdf` now requires `c >= -550`, in case DG `c` up to about 3.5 at `cbar = -13.5` and for `a = NaN` `c` up
  to about 7 (a `ValueError` beyond). Other values are unchanged; `ltratio_region` with `v0 > 0` changes with P(V <
  v0) at `c <= -50` and `c > 2`.
- The C engine of dflimit-matlab a3c8e33: the upper tail above the unit root. Above the unit root the t-ratio with
  `c0 != c` has its upper tail at x of the order (c - c0) e^c/(2c), and the default route returned values of the
  distribution function outside [0, 1] there without a warning (case DK at c = 10, c0 = 2: 0.8415 for 0.7436 at
  x = 1e4, -1.3674 for 0.9993 at x = 3e4; at c = 10, c0 = 9: 1.0479 for 0.9936 at x = 3e3; also with `verified=True`
  and `engine="classical"`): beyond the line integral's bound the conditional integral returned its one evaluation
  where its checked value was flagged, off by up to 14 in case DK. Case DK now takes the checked value (within 1.3e-8
  of an independent computation up to c = 14); for c > 4 the three cases take the conditional integral at x > 300 too
  (the line integral of cases DU, DT exhausted the memory at c = 16, c0 = 0 at the median, and its size overflowed an
  int in the C engine), and case DK with `c0 > c` at x < -20 (where the line integral was off by up to 1.5e-3); above
  c = 14 these points raise `ValueError` naming the case, c, c0, x and the region computed, with `verified=True` too
  (the conditional integral is off by up to 7.7e-5 in case DK at c = 16 and gives 1e44 in case DT). The general
  engine (`engine="general"`) cut its line as if c0 were 0 and was off by 1.1e-3 at c = 10, c0 = 9, x = 1000: now
  within 2e-13. Every distribution function of both engines ends with a check of its values: outside [0, 1] by more
  than 1e-8 a `ValueError` that names the call.
- The C engine of dflimit-matlab 06bb2cd: the general engine above the unit root. The coefficient statistic far above
  the unit root was silently wrong in the general engine (the segment of the path around the positive root, shorter than
  1e-12 from c = 16 on, got no panel; case DK at c = 20 gave 0.3128 for the 30% point with `engine="general"`; the
  default route takes the classical engine there): now within 2.4e-9 of the classical engine up to c = 20 without
  deterministic terms and 1.5e-8 up to c = 16 with them. The moments of the general engine, which the default route
  takes at `c0=0`, were off by 6e-4 relative at c = 15 and 0.95 at c = 20 (an absolute rounding error of 1e-16 in the
  matrix of the transform): now within 1.1e-14 of the classical engine. `ltratio_mom(4, "DT", 0, c0=-2)` raised
  `ValueError` on the default route (the circle of the Cauchy integrals continued the wrong logarithm): now within
  2.4e-14. The density of the coefficient statistic with a fixed start above the unit root (`coef_pdf`) was off by up to
  0.12 at c from 1 to 5 without a warning (the path around the positive roots came too close to the double pole of its
  kernel): now within about 1e-8 of the single inversion of DFKan (DFLimit.jl). `coef_cdf_gp` raises `ValueError` that
  names the grid size `N` that serves where its grid does not resolve the transform (it was off by 1.1e-2 at c = 12 and
  by 15 at c = 20 for the 30% point of case DK). Every function of the general engine raises `ValueError` above c = 16
  with deterministic terms (10 with them and a fixed start) and above c = 20 without them, where the roots of its
  transform are no longer resolved in double precision; `engine="auto"` takes the classical engine there.
- The general engine refuses, with a `ValueError`: probabilities and levels outside (0, 1); the LM statistic above
  c = 10; the point-optimal statistic where the grid of its inversion does not resolve the transform (far above the
  unit root; the message names the grid size `N` that serves) and at |q| beyond 0.15 N/asinh(umax); a design whose
  roots run off on the vertical line (paths of more than a million nodes, such as (1 + r, 1{r < 0.4})). The law of V
  is 0 at b <= 0; above the unit root the LM statistic is computed on the path of V alone.
- The C engine of dflimit-matlab 8f78233: a design whose roots run off along the outer contour (as (1 + r,
  1{r <= 0.4})) is refused before any inner integral, in 0.1 s and a few MB (it took 1.4 s and 1.2 GB before the
  refusal); the outer hyperbola refuses more than 1e5 nodes and the moments a grid of more than 1e6 points; at
  non-finite arguments every function of the general engine and of the router gives the limit or an error that names
  the argument (`coef_cdf_gp` at y = +-inf, the searches from a start value of +-inf and the point-optimal statistic at
  c = +-inf did not return in C); the rules of the general engine far from the unit root start at c = -60 (they started
  at c = -100, and on -100 <= c < -60 the general engine was off by up to 1.4e-9, now 5e-13). `ltratio_region` with
  case DK gives 1, 0 at b = inf, -inf (the classical code gave 0) and refuses a non-finite slope.
- The C engine of dflimit-matlab 35a6799 (branch extensions), four repairs of DFLimit.jl (November 26, 2026):
  `lm_cdf`, `lm_quantile` and `lm_power` raise a `ValueError` for a design whose span does not contain the constant,
  with the message of DFLimit.jl and the design's name (the limit -1/(2 sqrt V) holds only then; r alone, r and e^r, a
  level dummy with r gave the limit of the linear trend; decided on the values of the piecewise polynomial design at
  Chebyshev points of each piece, exactly for polynomial trends, breaks and dummies, to 1e-6 for the interpolants of
  `fdesign` and `design_from_matrix`); no NaN, hang or silently wrong value at a finite point (F and f were NaN at the
  ulps above x = -500/4^k and for 0 < |x| below about 1e-162; far in the tails the fixed node layouts lost up to 2e-3 and
  now serve -50 <= x <= 15 only; the general engine's paths at a tiny x < 0 hung or gave a NaN density);
  `verified=True` with a zero start and c0 > 0 below c = -20 takes the line integral (the checked conditional integral
  was off by 2e-8 at c = -100, c0 = 3, case DU); `method="lines"` or `"mixture"` without `rho` is refused with the
  message of DFLimit.jl. Elsewhere the values are unchanged; the reference subsets of the tests did not move.
- A sequence `c` without a volatility path raises a `ValueError` with the message of DFLimit.jl ("<function>: c is a
  vector (one value per regime): that needs a volatility path, vol = volpath(breaks, omega)"); it was a `TypeError`
  with a message of its own.
- The C engine of dflimit-matlab 1914e58 (November 27, 2026): with `engine="general"` the line integral far above the
  unit root at large x did not return (case DU at c = 10, x = 7860: its outer nodes filled the memo of the general
  engine's transform, whose search then never ended); now that memo fills at most half its slots and the bound of the
  inner rules is checked before the transform at all the outer nodes, so that the paths compute such points (2 s there).

### Rules, timings and documentation

- The devices of Bao and Kan (the C engine of dflimit-matlab, branch kan-devices, a port of the module DFKan of
  DFLimit.jl): the numerical devices of Yong Bao and Raymond Kan, "Exact Finite-Sample Distribution and Moments of the
  Least Squares Estimator in First-Order Autoregressions: O(1) Algorithms". By default the coefficient statistic
  (`coef_cdf`, `coef_icdf`, `coef_pdf`, which now takes a case code, and the new `coef_mom`) in the cases DK, DU, DT
  (zero or fixed start) and SK, SU, ST up to c = 20, the linear form (`ltratio_lincdf`) in case DK for a != 0 and
  -100 <= c <= 4 and for the designs of the six cases (any start, also case DK with a fixed start `g0`) for
  -100 <= c <= 2, and the power envelope (`power_envelope`) in case DK for c <= -1e-4 are one inversion of the
  closed-form joint characteristic function along the ray of the half-plane, and the moments of the t-ratio
  (`ltratio_mom`) come from one jet per node, up to c = 20; the point-optimal statistic (`pt_cdf`, `pt_pdf`,
  `pt_quantile`, `pt_power`, `pt_envelope`) up to c = 4 and `coef_cdf_gp` (zero or stationary start) up to c = 5 are
  the single inversion of the general engine's transform, with the branch of the square root of its determinant from
  the pivots at each point (their `N` and `umax` now default to `None`; given, they choose the fixed grid of before).
  New keywords `method` (`"inversion"` or `"jets"` forces the devices, `"engine"` the computation of before, which
  reproduces those values, `"grid"` the fixed grid of the point-optimal functions and `coef_cdf_gp`), `tol`,
  `verified` and `err` (the tuple of the values and their error estimates); a `RuntimeWarning` names the values whose
  estimate exceeds the tolerance. Within 6e-15 of DFLimit.jl; against the computation of before the values move by up
  to 5.5e-13 for the coefficient statistic, 3.3e-10 for the envelope (the bisection of before to 1e-9) and 3.7e-11 for
  the point-optimal statistic, and the quantiles of the coefficient statistic by up to the width 1e-9 at which the
  search of before stopped; with a fixed start above the unit root the engines' moments were off (0.39 relative at
  c = 2, c0 = -2, g0 = 1 in case DK). Warm time per value against the computation of before: 0.005 to 0.24 for the
  half-plane statistics, 0.013 to 0.23 for the moments, 0.08 to 0.4 for the point-optimal statistic. The branches of
  P(t), M_0(t) and the roots inside the engines are fixed at each point the same way (the values move by at most
  4.2e-13, at the same cost). The gateway has two new entry points, `route_x` and `det_x`.
- The rules of one evaluation (the C engine of dflimit-matlab, branch faster-rules, a port of DFLimit.jl fde1632 to
  9c71860): one evaluation of the general engine's inversion on paths (`dist_cdf`, `dist_pdf`, `dist_quantile`, and
  `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf` where the rule of the engines takes the general engine) takes the outer
  hyperbola with 1.5 times the step and the paths around the roots with 16 nodes per panel and 32 on the tails of their
  rays (24 and 40 before; 32 and 48 for 48 and 64 with a fixed start) where that holds, about half the time, and by
  regions of the start, the deterministic terms, `c` and `c0` the rule of before or a finer one; the new keyword `rule`
  (`"auto"`, the default; `"present"` the rule of before, which `verified=True` takes; `"thin"`, `"inner"`, `"outer"`,
  `"fine"`, `"finestep"`) names a rule. The values move by up to 7.6e-10 in the distribution function and 4e-9 of the
  peak in the density. The classical engine's contour integral (a fixed start in cases DU, DT) takes 32 nodes for 64 and
  the outer step 1.5 times as long, its conditional integral 48 or 64 nodes for 96, where they hold (within 6.2e-11 of
  the checked computation). A fixed start: the paths of the general engine count the growth of the v-kernels of the
  upper tail at every `c` (`dist_cdf(trend(-1), [9.732, 12, 20], 0, start="fixed", gamma0=1)` gave 1 - 2e-7, 1.013 and
  9.5e38 and was refused by the final check; now 1); case DK with `c0 < 0` near the unit root takes the classical engine
  (`ltratio_cdf(45.11, "DK", 0.5, c0=-10, g0=1)` was refused, now 0.99981515720); cases DU, DT far from the unit root
  (`c0 > 0` below c = -20, below -10 where |c g0| > 20, any `c0` below c = -20 where |c g0| > 60) take the general
  engine, where the contour integral's one evaluation was off by up to 2.2e-2 of the peak of the density, and the
  classical engine warns there ("may be off by more than 1e-5"). The quantile searches start from the moments from jets
  of Bao and Kan and take F and f from one pass of the general engine's paths where it computes (the quantiles bit for
  bit those of the two evaluations). Warm time against the rules of before: the general engine's paths 0.47 to 0.71 (1.4
  to 1.7 in the cells of the finer steps near the unit root), the contour integral 0.39 to 0.69, the conditional integral
  0.55 to 0.84, the quantiles with `c0 != 0` 0.26 to 0.31.
- The C engine of dflimit-matlab, branch engine-rules: the choice of engine (`engine="auto"`) re-derived after the
  thinner rules of one evaluation from interleaved timings of the two C engines (a cell moved where the other engine was
  at least 1.5 times faster): the general engine also with a zero start and c0 > 0 at c = -100 and in case DT up to
  c = 2, with c0 < 0 in case DK for -5 < c <= 0 and in case DT at every c <= 0, at c0 = 0 in cases DU, DT for
  0 < c <= 0.5 and in case DT below c = -20, with a fixed start in case DK also where |g0| <= 1 with |c g0| <= 50 and
  c >= -100, for the quantiles of case ST from c = -0.5 on and for the parabola of `ltratio_region` at c0 = 0 for
  -20 <= c <= 0. Where the rule now takes the other engine, values move by less than 1e-7. The general engine's
  `method="auto"` takes its paths just above the unit root (0 < c <= 0.5) for designs with deterministic terms and the
  line integral with c0 > 0 at the points x < 0 on the vertical line, where the paths' one evaluation was off by up to
  1e-3 in the lower tail; and it warns above c = 5.5 for designs beyond the classical cases and a fixed start with deterministic terms,
  where one evaluation of the paths may be off by more than 1e-5 in the upper tail.
- The two papers: the package cites the lead paper, Bao, Broda and Kan, "Exact Limiting Distributions of Unit Root
  t-Ratios" (SSRN 7745921), the paper of the general engine and of the
  inversion formula on paths, and, for the classical engine and its representations, its companion, "Low-Rank
  Representations of the Classical Dickey-Fuller Limits, with an Extension to Predictive Regressions" (SSRN 7725619,
  the posting that carried the former title "... and Some Related Statistics"): the module docstring and the
  references of the help, README, `CITATION.cff`, `.zenodo.json`, and the project URLs of `pyproject.toml`.
- The tests compare 299 values of the general engine and 118 of the router with the stored values of the Julia
  engine, and 44 calls that must fail with the expected errors (a subset of `c/test/det_ref.txt` of dflimit-matlab,
  copied by `tools/det-ref.py`).
- The C engine of dflimit-matlab 762c39c: the templates of the devices of Bao and Kan are `csrc/dfl_kan_jet.h` and
  `csrc/dfl_kan_logcf.h` (they were `.inc` files, which `R CMD check` of the R package flagged); the sources are
  otherwise unchanged. The README examples print the values of this version (they moved in the 12th to 13th digit).

## 0.4.1

- Documentation only; the code and the results are those of 0.4.0. The package is on PyPI (`pip install dflimit`); the
  README gives the paper's address on SSRN; `CITATION.cff` names the paper as the suggested citation, and
  `.zenodo.json` describes the package for its archive on Zenodo.

## 0.4.0

- The documentation and the comments refer to the representations by name (the line integral, the contour integral
  and the conditional integral representation) instead of by the paper's theorem and equation numbers. The results are
  unchanged.
- The C engine is now copied from dflimit-matlab, the repository of the MATLAB package, which holds the C engine since
  it left the paper's repository (`tools/sync-engine.sh /path/to/dflimit-matlab`); the sources are unchanged.

## 0.3.0

- Every value is now one evaluation by one method by default: no second evaluation, no refinement driven by an error
  estimate, no fallback to another representation and no recomputation of the tails. `"auto"` takes at each point the
  fastest representation that one evaluation gives to well below 1e-5 (the Notes of `ltratio_cdf`). The new argument
  `verified=True` of `ltratio_cdf`, `ltratio_pdf`, `ltratio_icdf`, `coef_cdf` and `coef_icdf` gives the checked
  computation of before (error estimates, the agreement of two evaluations, the fallbacks and the recomputation of the
  tails), and reproduces the values of before. Where the parameters lie in a regime in which one evaluation is known to
  be brittle (with the conditional integral: a zero start with `c0 > 0` below the unit root, case DK with `c0 != 0` for
  `c > -5`, case SK for `c > -0.5`, `c < -100` with a zero start and `c < -50` with a stationary one, a fixed start below
  `c = -20` in case DK and `c = -30` in cases DU, DT; with the contour integral: `c0 > 0` for `c < -15`, `c0 < 0` for
  `c > 1`, and in case DU `c0 > 3` for `c > 1.5`) a `RuntimeWarning` names the regime, once per call. Away from these
  regimes the default values agree with the verified ones to well below 1e-5 (to 5e-9 at the reference points of the
  contour integral).
- A third representation, the contour integral (`method="contour"`), for a fixed start `g0 != 0` in cases DU and DT:
  a double integral from the inversion formula of the paper on paths around the singularities of the moment
  generating function, with the integral over v in closed form, the paths in s around the roots of the determinant and a hyperbola in t, an explicit integrand where the line
  integral needs the noncentral kernel, itself an integral. `"auto"` takes it there (one evaluation takes 5 to 12 ms a value on ten threads, against 8 to 89 ms for the line integral with its noncentral kernel and 0.24 to 0.28 s for the conditional integral), except for `c > 1` with `c0 < 0` and, in case DU,
  for `c > 1.5` with `c0 > 3`, where it fails and the conditional integral serves. Where the line integral was
  accurate the values change by at most 4e-13 (3.5e-10 at the corner `(c g0)^2/2 = 7200` of case DT, where the line
  integral is the less accurate); with `c0 > 0` at `c` below about -60 the line integral, which `"auto"` took before,
  is wrong (`ltratio_cdf` gave values up to 1e83 there), and the values are now right. `method="contour"` elsewhere
  raises a `ValueError`.
- The moments of case DK with a fixed start (`ltratio_mom`) were NaN below `c` of about -280 (a factor of the moment
  generating function overflowed); it is now computed in a form that stays finite.
- The C engine re-synced from DF-Limit (November 2026). The power envelope of the trend case,
  `power_envelope(c, "DG")`, uses the weight `a = c^2/(2 (c - 1))` of the point-optimal invariant test of Elliott,
  Rothenberg and Stock (it used `c/2`, the weight of case DK; the curve rises by at most 3e-5). With a stationary
  start the functions raise a `ValueError` for `c > -1e-4`, where the variance `-1/(2c)` of the start is too large
  for the quadrature. In case SK the conditional integral no longer cuts off the mass of `V` near zero as `c` tends
  to zero: the coefficient statistic of case SK was off by up to 1e-3 for `c` between -0.01 and 0
  (`coef_cdf(-8.039, "SK", -0.001)` gave 6e-6 for 0.0010438).
