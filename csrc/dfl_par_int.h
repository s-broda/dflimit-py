/* dfl_par_int.h: the internals of the formula along parabolas (dfl_par.c, a port of src/DFPar.jl of DFLimit.jl, the
 * module DFLimit.DFDet.DFPar), and of its user-level functions (dfl_par_api.c).  Not part of the public interface; the
 * test program dfl_test_par.c includes it for the check of Psi.
 *
 * The method: the characteristic function of (U, V) on the parabolas t2 = om t1^2 - c0 t1 of the plane,
 *
 *   P(T <= q) = 1/2 - pi^{-3/2} Im{ e^{-i sg pi/4} 2 int_0^inf exp(i sg y^2) Psi(sg q^2/(4 y^2)) dy },   sg = -sign(q),
 *   Psi(om)   = int_0^inf [ phi(u, om u^2 - c0 u) - 1{u < 1} ] du/u,
 *
 * the density the same with dPsi/dlog|om| in place of Psi, times -2/q; where the parabola turns (sg c0 > 0) Psi is split
 * into S + exp(-i lam c0/om) A with S and A smooth.  Psi is tabulated lazily in L = log|om| for each side (Chebyshev leaves
 * stored as uniform tables, quintic interpolation, an asymptotic top), and each value is one integral in y of a fixed
 * kernel; near q = 0 a Chebyshev series in q. */
#ifndef DFL_PAR_INT_H
#define DFL_PAR_INT_H
#include "dfl_det_int.h"

typedef struct par_law par_law;
typedef struct par_slaw par_slaw;    /* the law of rho tau_c0 + sqrt(1 - rho^2) Z on the shift of the argument (SQ of DFPar.jl) */
/* the identity of a law: the design (copied), c (scalar, or the regimes' c with vol), c0, the start, gamma0, gls, vol */
typedef struct {
    double c0; int start; double gamma0; double gls;
    const dfl_vol *vol;
} par_args_t;
/* builds the law (parab2): the transforms on the grid in z; nothing of Psi is computed here.  0, or 1 with the error */
int par_law_build(const dfl_design *D, double c, const par_args_t *a, par_law **out, char *err, size_t errlen);
void par_law_free(par_law *Q);
/* the values (pcdf, ppdf; kind 2 the distribution function, 1 the density) at n points, the vector over the threads from
 * PAR_NTHR points (after the tables are filled serially); 0, or 1 with an error of the guard's engines */
int par_values(par_law *Q, int kind, int n, const double *q, double *out, char *err, size_t errlen);
/* the p-quantile (pquantile): a bracket by doubling steps from x0, Newton's method safeguarded by bisection */
void par_values_own(par_law *Q, int kind, int n, const double *q, double *out, char *ok);   /* the formula's own values; ok: the guard takes them, by the parts of the table each reads */
int par_quantile1(par_law *Q, double p, double x0, double tol, double *x, char *err, size_t errlen);
/* the shortcuts (dfl_par_short.c): whether a call with these options takes them; the model (1, 2, 3) of a law without a
 * parameter, or 0, and its values (kind 2 F, 1 the density, 0 the quantiles) at n points; the values and the quantiles of any
 * other law, by the fit where the call has enough arguments for it */
int par_short(const dfl_det_opts *o);
int par_classic(const dfl_design *D, double c, const par_args_t *a);
void par_classic_values(int model, int kind, int n, const double *x, double *out);
int par_values_short(par_law *Q, int kind, int n, const double *q, double *out, char *err, size_t errlen);
int par_quantiles_short(par_law *Q, int n, const double *p, double x0, double tol, double *q, char *err, size_t errlen);
typedef struct par_fit par_fit;
par_fit **par_law_fit(par_law *Q, int which);        /* the law's fits: 0 of F, 1 of the density */
void par_fit_free(par_fit *A);
double par_law_c0(const par_law *Q);
int par_classical_model(const dfl_design *D, int start, double gls);
/* the number of values not taken by the guard: handed to the old engines, or NaN (Q.neng) */
int par_law_neng(const par_law *Q);
/* (checks) Psi and dPsi/dL at om = sg e^L directly (psid; on the turning side S and A); the grid's size; the table's
 * unresolved tail */
void par_psid(par_law *Q, double L, int sg, cdouble *v, cdouble *d);
/* (checks) the same at n arguments by the batches of sixteen (psivals); 1 where the law or the side has none */
int par_psibatch(par_law *Q, int n, const double *L, int sg, cdouble *v, cdouble *d);
/* (checks) par_psid by whole panels (split as there), the turning side and the peak above the unit root; 1 where the batches serve the side; and
 * the break of the turning side by whole panels (by = 1) or node after node (by = 0) */
int par_npsid(par_law *Q, double L, int sg, cdouble *v, cdouble *d);
double par_break2(const par_law *Q, int sg, int by);
/* (checks) the break L_b of the side sg's table (turnbreak; the table made if need be): INFINITY on the monotone side */
double par_break(par_law *Q, int sg);
void par_law_info(const par_law *Q, int *nz, int *r, double *lam, double *Rt, double *taum, int *ndirect);
double par_unres(const par_law *Q, int sg);
int par_leaves65(par_law *Q, int sg); /* (for the tests: fills the whole table of a side; its leaves of 65 points) */
/* (checks) the guard's checks at the nodes with a fixed start (expchk): the largest error of the exponent from the stored
 * coefficients against the linear system's (Q.chk), and the largest log of the transform's modulus (Q.lphi, at least 0);
 * both 0 without a fixed start.  The guard trips above CHKMAX = 1e-9 and PHIMAX = 1e-8 (NaN trips it) */
double par_chk(const par_law *Q);
int par_nodesok(const par_law *Q);     /* (do the checks of the nodes hold?  If not, every value is refused at once) */
double par_lphi(const par_law *Q);
/* which of the guard's checks failed, in the words of its warning ("leaves its table unresolved", "does not reproduce the
 * fixed start's exponent at its nodes", "has a transform of modulus above one", joined by " and "; guardwhy) */
void par_guardwhy(const par_law *Q, char *buf, size_t len);
/* (tests only, not thread-safe: call between evaluations and empty the caches, dfl_det_empty_caches, after it) ncirc = 0
 * takes the fixed start's numerator from the one circle, as before 19 December 2026 (NCIRC of DFPar.jl), 1 from several (the
 * default); chkmax, phimax the guard's thresholds of the nodes' checks (CHKMAX, PHIMAX; NaN: the defaults 1e-9 and 1e-8, or
 * those of -DPAR_CHKMAX, -DPAR_PHIMAX) */
void par_test_set(int ncirc, double chkmax, double phimax);
/* (tests only, as par_test_set) the guard's threshold of what a table leaves unresolved (UNRESMAX; NaN: the default 2e-8) */
void par_test_unres(double unresmax);
/* (checks) what a fixed start asks of the rules: the half periods of the rule in y, the panels an octave of the grid, those of its
 * finest octave (nh, gsub, gmax of the law) */
void par_law_rules(const par_law *Q, int *nh, int *gsub, int *gmax);
/* (checks; not thread-safe, call between evaluations and empty the caches after it) the parts of the fast route: the transforms
 * at the grid's nodes by merged blocks, the table's values sixteen at a time, the values from the finished table in one loop, the
 * turning side and the peak above the unit root a panel of sixteen nodes at a time; all by default (-1), 0 the engine as it was before December 2026 */
#define PAR_FAST_BLOCKS 1
#define PAR_FAST_BATCH 2
#define PAR_FAST_VALUE 4
#define PAR_FAST_NODES 8
#define PAR_FAST_ALL 15
void par_fast_set(int parts);
int par_fast_get(void);
#define PAR_NTHR 16
/* the references to a cached law (the cache's, and one for each shifted law built on it): released at the last */
void par_law_retain(par_law *Q);
void par_law_release(par_law *Q);

/* a normal component by the shift of the argument (the end of dfl_par.c; the section "a normal component: the shift of the
 * argument" of src/DFPar.jl): T = rho tau_c0 + sqrt(1 - rho^2) Z, 0 < rho < 1, is the formula along parabolas at q/rho
 * with Psi on the line Im om = eta = (1 - rho^2)/(2 rho^2), there the Poisson average of the real-axis table of the law Q
 * of tau_c0.  par_slaw_build fills Q's real tables on both sides (from max(LG0, log eta - 18) up) and makes the Poisson
 * rules, taking a reference to Q (par_law_retain; par_slaw_free releases it); its shifted tables are filled lazily.  ok:
 * Q's real tables resolved (unresolved of DFPar.jl; else the caller takes the normal average on the old engines).  The
 * values (kind 2 F, 1 f) at n points, the vector over the threads from PAR_NTHR points after the tables are filled
 * serially.  Call these with the lock of the cache held (dfl_par_api.c), as the law's own functions. */
int par_slaw_build(par_law *Q, double rho, par_slaw **out, char *err, size_t errlen);
void par_slaw_free(par_slaw *S);
int par_slaw_ok(const par_slaw *S);
void par_svalues(par_slaw *S, int kind, int n, const double *q, double *out);
/* (checks) the shifted (Psi, dPsi/dL) at sg e^L + i eta (sval), and the counts of the shifted tables' evaluations */
void par_sval(const par_slaw *S, int sg, double L, cdouble *v, cdouble *d);
long par_slaw_nev(const par_slaw *S, int sg);

/* the cache of laws (eight, behind one lock that an evaluation holds; dfl_det_empty_caches empties it) */
void par_cache_clear(void);
int par_cache_size(void);
int par_cache_neng(const dfl_design *D, double c, const par_args_t *a);
int par_scache_size(void);           /* the shifted laws cached (eight at most; dfl_det_empty_caches empties them too) */
/* the core of the t-ratio functions with rho = 1 (dfl_par_api.c): the checks of a call (the removed method, the options of
 * the old inversion only with verified = 1, c <= DFL_PAR_CMAX, c >= -550, the start), the law from the cache, the values (or
 * the quantiles from x0, NaN: -1.5, to tol, NaN or <= 0: 1e-11), and with o->verified the check by the old engines; fn
 * names the function in the messages.  The caller clears the warnings (det_warn_clear) */
int det_par_dist(const char *fn, int kind, const dfl_design *D, int n, const double *x, double c, const dfl_det_opts *o, double *out, char *err, size_t errlen);
int det_par_quantile(const char *fn, const dfl_design *D, int n, const double *p, double c, double x0, double tol, const dfl_det_opts *o, double *q, char *err, size_t errlen);
/* a distribution function returned to the user into [0, 1] (NaN kept): far in the tails the rounding of the methods leaves
 * values up to about 1e-10 below 0 or above 1 (dfl_det_dist and dfl_engine_dist_ext apply it as their last step) */
void det_cdf_clamp(int n, double *F);
#endif
