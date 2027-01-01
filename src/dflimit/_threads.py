"""The settings of the engine: the number of worker threads, ltratio_threads (R/threads.R of the R package dflimit), and the
shortcuts of the t-ratio's distribution, shortcuts."""
import os

from . import _engine
from ._utils import dfl_posint, dfl_short


def ltratio_threads(n=None):
    """Number of worker threads of the engine.

    The C engine computes the points of its quadrature rules on a pool of worker threads (POSIX threads, or Windows
    threads on Windows). ``ltratio_threads()`` returns the number of workers; ``ltratio_threads(n)`` sets it.

    When the package is imported the number is taken, in this order, from the environment variable
    ``DFL_NTHREADS``, and otherwise it is the number of processors (all of them; on Windows at most 64, the
    largest number the engine can wait for there), capped by the environment variable ``OMP_THREAD_LIMIT`` if that is
    set.

    The engine is called by one Python thread at a time (the calls of other threads wait, without holding the GIL);
    each call uses all the worker threads.

    Parameters
    ----------
    n : int, optional
        ``None`` (the default) to query, or the number of worker threads, a positive integer (1: no threads).

    Returns
    -------
    int
        The number of worker threads in effect.

    Raises
    ------
    TypeError, ValueError
        If ``n`` is not a positive integer.

    Examples
    --------
    >>> from dflimit import ltratio_threads
    >>> old = ltratio_threads()
    >>> ltratio_threads(2)
    2
    >>> ltratio_threads(old) == old
    True
    """
    if n is None:
        return _engine.threads()
    return _engine.threads(dfl_posint(n, "n"))


def shortcuts(on=None):
    """Whether the t-ratio's distribution takes its two shortcuts.

    With the shortcuts, the default, two things take the place of the method (`ltratio_cdf`, Notes) and reproduce its
    distribution function to about 1e-12:

    - the three laws without a parameter (no deterministic terms, an intercept, a linear trend; ``c = c0 = 0``, a zero
      start, a constant variance, least squares) come from fixed coefficients, computed in extended precision;
    - for any other law the distribution function and the density come from polynomials fitted to the method's own values
      in a call with 100 arguments or more on a stretch of two units, and 40 quantiles or more of one law from Newton's
      method on these polynomials, with a last step on the method's distribution function.

    Which of them a call uses depends on its arguments alone, not on the calls before; a single argument of a law of the
    second kind never uses one. ``verified=True``, a normal component and a quantile with ``x0`` or ``tol`` other than
    the default use the method. Without the shortcuts every value comes from the method.

    ``shortcuts()`` returns the setting; ``shortcuts(False)`` turns them off for every later call of all threads, and
    ``shortcuts(True)`` turns them on again. For one call `dist_cdf`, `dist_pdf`, `dist_quantile`, `dist_cdf_each`,
    `dist_quantile_each`, `ltratio_cdf`, `ltratio_pdf` and `ltratio_icdf` have the keyword ``shortcuts``.

    Parameters
    ----------
    on : bool, optional
        ``None`` (the default) to query, or the setting.

    Returns
    -------
    bool
        The setting in effect.

    Raises
    ------
    TypeError
        If ``on`` is not True, False or None.

    See Also
    --------
    dist_cdf, ltratio_cdf, empty_caches

    Examples
    --------
    >>> from dflimit import dist_cdf, shortcuts, trend
    >>> old = shortcuts()
    >>> shortcuts(False)
    False
    >>> dist_cdf(trend(0), -2.86)                       # by the method
    0.050197...
    >>> shortcuts(old) == old
    True
    >>> dist_cdf(trend(0), -2.86, shortcuts=False)      # the same for one call
    0.050197...
    """
    return bool(_engine.shortcuts(*(() if on is None else (dfl_short(on),))))


def default_threads():
    """The number of threads at import: None to leave it to the engine (DFL_NTHREADS, or the number of processors)."""
    if os.environ.get("DFL_NTHREADS"):
        return None                                   # (the engine reads it)
    try:
        omp = int(os.environ.get("OMP_THREAD_LIMIT", ""))
    except ValueError:
        return None
    if omp >= 1:
        return min(omp, _engine.threads())
    return None
