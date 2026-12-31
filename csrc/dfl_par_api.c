/* dfl_par_api.c: the t-ratio's distribution function, density and quantiles of the general engine's interface by the
 * formula along parabolas (dfl_par.c; par_dist, par_quantile, par_verify, par_law and the cache of laws at the end of
 * src/DFPar.jl of DFLimit.jl): dfl_det_dist and dfl_det_quantile, and the core that the router's dfl_engine_dist,
 * dfl_engine_icdf and their _ext forms call (dfl_det_route.c).  One method for every design, c and c0: no choice of method
 * or engine; c <= DFL_PAR_CMAX = 12; verified = 1 a second evaluation by the old checked engines (NaN where the two differ by
 * more than vtol); the guard (a table left unresolved, or with a fixed start the nodes' checks failed) hands values to the
 * old engines by a fixed rule with a warning.  The old functions are dfl_det_dist_old,
 * dfl_det_quantile_old (dfl_det_api.c) and the router's _old functions. */
#include "dfl_par_int.h"

void par_law_ident(const par_law *Q, const dfl_design **D, double *c, int *start, double *gamma0, double *gls, const dfl_vol **vol, int *model);
void par_law_count(par_law *Q);

static const char *case_name(int model, int stat)
{
    static const char *nm[2][5] = {{"", "DK", "DU", "DT", "DG"}, {"", "SK", "SU", "ST", "SG"}};
    return model >= 1 && model <= 4 ? nm[stat ? 1 : 0][model] : "";
}
/* the start of the arguments: a fixed start with gamma0 = 0 is the zero start */
static int norm_start(int start, double gamma0) { return start == DFL_START_FIXED && gamma0 == 0 ? DFL_START_ZERO : start; }

/* ---- the guard (handval of DFPar.jl): the classical (low-rank) engine for a classical design, the general engine's
 * inversion on paths otherwise or where the classical one refuses; a warning (once a call) that names the case and which of
 * the guard's checks failed (par_guardwhy); where the inversion on paths has no value either (NaN), NaN with a second
 * warning (once a call).  A fixed start under regimes, or under GLS detrending where it is in the denominator: NaN with a
 * warning ---- */
/* (the old engines' part of the guard, one call at a time: HANDLOCK) */
static dfl_lock_t HANDLOCK = DFL_LOCK_INIT;
static int hand_engine(int kind, double q, double *v, const char *head, const char *why, const dfl_design *D, double c, double c0, int st, int start,
                       double gamma0, double gls, int model, const dfl_vol *vol, char *err, size_t errlen)
{
    if (model) {
        char e2[512]; dfl_spec S = {NULL, model, st, st == DFL_START_FIXED ? gamma0 : 0.0, NAN};
        if (dfl_engine_dist_old(kind, 1, &q, &S, c, c0, DFL_ENGINE_CLASSICAL, 0, 0, v, e2, sizeof e2) == 0) {
            det_warn("%s: the formula along parabolas %s here, and values are taken from the classical engine", head, why);
            return 0;
        }
    }
    dfl_det_opts o; dfl_det_defaults(&o);
    o.c0 = c0; o.start = start; o.gamma0 = gamma0; o.gls = gls; o.vol = vol;
    if (dfl_det_dist_old(kind, D, 1, &q, c, &o, v, err, errlen)) return 1;
    det_warn("%s: the formula along parabolas %s here, and values are taken from the general engine's inversion on paths%s", head, why,
             st == DFL_START_FIXED && !vol && c > 0 ? " (documented to 3.2e-6 only for a fixed start above the unit root)" : "");
    /* (the inversion on paths can fail where the formula's guard trips: then there is no value, and a warning says so; once a
     * call, at the first such x) */
    if (isnan(*v)) {
        const char *cw = dfl_det_warning();
        if (!(cw && strstr(cw, "returns no value here either")))
            det_warn("%s, x = %.15g: the general engine's inversion on paths returns no value here either; NaN is returned", head, q);
    }
    return 0;
}
int par_hand(par_law *Q, int kind, double q, double *v, char *err, size_t errlen)
{
    const dfl_design *D; double c, gamma0, gls; int start, model; const dfl_vol *vol;
    par_law_ident(Q, &D, &c, &start, &gamma0, &gls, &vol, &model);
    double c0 = par_law_c0(Q);
    int st = norm_start(start, gamma0);
    char why[200]; par_guardwhy(Q, why, sizeof why);
    char head[400];
    int k = snprintf(head, sizeof head, "the t-ratio's distribution, a design of %d regressors on %d pieces%s", D->K, D->np, D->first == 1 ? " (detrended first)" : D->first == 2 ? " (first observation weighted)" : "");
    if (model && k < (int) sizeof head) k += snprintf(head + k, sizeof head - k, " (case %s)", case_name(model, st == DFL_START_STAT));
    if (k < (int) sizeof head) k += snprintf(head + k, sizeof head - k, ", c = %g", c);
    if (c0 != 0 && k < (int) sizeof head) k += snprintf(head + k, sizeof head - k, ", c0 = %g", c0);
    if (st != DFL_START_ZERO && k < (int) sizeof head) k += snprintf(head + k, sizeof head - k, ", start = %s", st == DFL_START_STAT ? "stationary" : "fixed");
    if (st == DFL_START_FIXED && k < (int) sizeof head) k += snprintf(head + k, sizeof head - k, ", gamma0 = %g", gamma0);
    /* (a fixed start under regimes, or with GLS detrending in the denominator (kappa = 0, lam = 1/2): the inversion on paths
     * does not compute the first and fails for the second where the guard trips, so there is no value) */
    double lam; par_law_info(Q, NULL, NULL, &lam, NULL, NULL, NULL);
    if (st == DFL_START_FIXED && (vol || (!isnan(gls) && lam == 0.5))) {
        if (!isnan(gls) && k < (int) sizeof head) k += snprintf(head + k, sizeof head - k, ", gls = %g", gls);
        det_warn("%s%s: the formula along parabolas %s here; NaN is returned", head, vol ? ", with regimes" : "", why);
        *v = NAN;
        return 0;
    }
    par_law_count(Q);
    dfl_lock(&HANDLOCK);
    int rc = hand_engine(kind, q, v, head, why, D, c, c0, st, start, gamma0, gls, model, vol, err, errlen);
    dfl_unlock(&HANDLOCK);
    return rc;
}

/* ---- the laws built (eight, the last used last), behind one lock: a law's tables are filled on first use and are not safe to
 * fill from two threads at once (the workers of one vector call only read them), so an evaluation of a law in the cache holds
 * the lock.  A law not yet in it is built, and first evaluated, by the thread that asks for it without the lock (nobody else
 * has it yet) and goes into the cache afterwards (law_with), so that threads that ask for different new laws run side by
 * side.  The laws
 * of a normal component on the shift of the argument (SLAWS of DFPar.jl: a law of the cache, its Poisson rules and shifted
 * tables), eight as well, behind the same lock; a shifted law holds a reference to its law of tau_c0, so that the law
 * stays alive when the cache of laws drops it (par_law_retain, par_law_release) ---- */
#define NLAWS 8
static dfl_lock_t LAWLOCK = DFL_LOCK_INIT;
static par_law *LAWQ[NLAWS]; static unsigned long long LAWK[NLAWS]; static int NLAW = 0;
static par_slaw *SLAWQ[NLAWS]; static unsigned long long SLAWK[NLAWS]; static int NSLAW = 0;
void par_cache_clear(void)
{
    dfl_lock(&LAWLOCK);
    for (int i = 0; i < NSLAW; i++) par_slaw_free(SLAWQ[i]);
    NSLAW = 0;
    for (int i = 0; i < NLAW; i++) par_law_release(LAWQ[i]);
    NLAW = 0;
    dfl_unlock(&LAWLOCK);
}
int par_cache_size(void) { return NLAW; }
int par_scache_size(void) { return NSLAW; }
static unsigned long long law_key(const dfl_design *D, double c, const par_args_t *a);
/* (for the tests) the guard's count of the cached law of (D, c, a), or -1 where it is not cached */
int par_cache_neng(const dfl_design *D, double c, const par_args_t *a)
{
    unsigned long long key = law_key(D, c, a); int n = -1;
    dfl_lock(&LAWLOCK);
    for (int i = 0; i < NLAW; i++) if (LAWK[i] == key) n = par_law_neng(LAWQ[i]);
    dfl_unlock(&LAWLOCK);
    return n;
}
int dfl_det_par_handed(const dfl_design *D, double c, const dfl_det_opts *o0)
{
    dfl_det_opts od; const dfl_det_opts *o = o0; if (!o) { dfl_det_defaults(&od); o = &od; }
    if (!D) return -1;
    par_args_t a = {o->c0, o->start, o->gamma0, o->gls, o->vol};
    return par_cache_neng(D, c, &a);
}
static unsigned long long law_key(const dfl_design *D, double c, const par_args_t *a)
{
    unsigned long long h = det_design_key(D, a->gls);
#define MIX(p, n) do { const unsigned char *b_ = (const unsigned char *) (p); for (size_t i_ = 0; i_ < (n); i_++) { h ^= b_[i_]; h *= 1099511628211ULL; } } while (0)
    int st = norm_start(a->start, a->gamma0);
    double g0 = st == DFL_START_FIXED ? a->gamma0 : 0.0, cc = (a->vol && a->vol->c) ? NAN : c;
    unsigned long long nanbits = 0x7ff8000000000000ULL;
    if (isnan(cc)) MIX(&nanbits, 8); else MIX(&cc, 8);
    MIX(&a->c0, 8); MIX(&st, sizeof st); MIX(&g0, 8);
    int nreg = a->vol ? a->vol->nreg : 0;
    MIX(&nreg, sizeof nreg);
    if (a->vol) {
        h = det_hashd(h, a->vol->breaks, nreg - 1);
        int hasom = a->vol->omega != NULL, hasc = a->vol->c != NULL;
        MIX(&hasom, sizeof hasom); MIX(&hasc, sizeof hasc);
        if (hasom) h = det_hashd(h, a->vol->omega, nreg);
        if (hasc) h = det_hashd(h, a->vol->c, nreg);
    }
#undef MIX
    return h;
}
/* the law of this key, now the last used, or NULL; and a law put into the cache (par_hit, par_put!; call with LAWLOCK held) */
static par_law *law_hit(unsigned long long key)
{
    for (int i = 0; i < NLAW; i++) if (LAWK[i] == key) {
        par_law *Q = LAWQ[i];
        memmove(LAWQ + i, LAWQ + i + 1, (NLAW - 1 - i) * sizeof(par_law *)); memmove(LAWK + i, LAWK + i + 1, (NLAW - 1 - i) * sizeof(unsigned long long));
        LAWQ[NLAW - 1] = Q; LAWK[NLAW - 1] = key;
        return Q;
    }
    return NULL;
}
static void law_put(unsigned long long key, par_law *Q)
{
    par_law_retain(Q);                               /* (the cache's reference) */
    if (NLAW == NLAWS) {
        par_law_release(LAWQ[0]);
        memmove(LAWQ, LAWQ + 1, (NLAWS - 1) * sizeof(par_law *)); memmove(LAWK, LAWK + 1, (NLAWS - 1) * sizeof(unsigned long long));
        NLAW--;
    }
    LAWQ[NLAW] = Q; LAWK[NLAW] = key; NLAW++;
}
/* the law from the cache, or built (call with LAWLOCK held) */
static int law_get(const dfl_design *D, double c, const par_args_t *a, par_law **out, char *err, size_t errlen)
{
    unsigned long long key = law_key(D, c, a);
    if ((*out = law_hit(key))) return 0;
    if (par_law_build(D, c, a, out, err, errlen)) return 1;
    law_put(key, *out);
    return 0;
}
/* f(Q, ctx) for the law Q of these arguments: a law of the cache under the lock, a new one built and evaluated without it and
 * then put into the cache (if keep) (par_with) */
typedef int (*law_fun)(par_law *Q, void *ctx, char *err, size_t errlen);
static int law_with(const dfl_design *D, double c, const par_args_t *a, int keep, law_fun f, void *ctx, char *err, size_t errlen)
{
    unsigned long long key = law_key(D, c, a); int rc = 0;
    dfl_lock(&LAWLOCK);
    par_law *Q = law_hit(key);
    if (Q) rc = f(Q, ctx, err, errlen);
    dfl_unlock(&LAWLOCK);
    if (Q) return rc;
    if (par_law_build(D, c, a, &Q, err, errlen)) return 1;
    rc = f(Q, ctx, err, errlen);
    if (keep) {
        dfl_lock(&LAWLOCK);
        if (law_hit(key)) keep = 0; else law_put(key, Q);        /* (another thread may have put the same law there meanwhile) */
        dfl_unlock(&LAWLOCK);
    }
    if (!keep) par_law_free(Q);
    return rc;
}
/* the values (kind 2, 1), or the quantiles (kind 0) from x0 to tol, at x[0..n-1] */
typedef struct { int kind, n; const double *x; double x0, tol, *out; int sc; } lv_ctx;      /* (sc: with the shortcuts) */
static int law_values(par_law *Q, void *v, char *err, size_t errlen)
{
    lv_ctx *w = v; int rc = 0;
    if (w->kind) return (w->sc ? par_values_short : par_values)(Q, w->kind, w->n, w->x, w->out, err, errlen);
    if (w->sc) return par_quantiles_short(Q, w->n, w->x, w->x0, w->tol, w->out, err, errlen);
    for (int k = 0; k < w->n && !rc; k++) rc = par_quantile1(Q, w->x[k], w->x0, w->tol, &w->out[k], err, errlen);
    return rc;
}

/* the law of rho tau_c0 + rb Z (0 < rho < 1) on the shift of the argument from the cache, or built from the law of tau_c0
 * (law_get; par_slaw of DFPar.jl; call with LAWLOCK held) */
static int slaw_get(const dfl_design *D, double c, const par_args_t *a, double rho, par_slaw **out, char *err, size_t errlen)
{
    unsigned long long key = law_key(D, c, a);
    { const unsigned char *b = (const unsigned char *) &rho; for (size_t i = 0; i < sizeof rho; i++) { key ^= b[i]; key *= 1099511628211ULL; } }
    for (int i = 0; i < NSLAW; i++) if (SLAWK[i] == key) {
        par_slaw *S = SLAWQ[i];
        memmove(SLAWQ + i, SLAWQ + i + 1, (NSLAW - 1 - i) * sizeof(par_slaw *)); memmove(SLAWK + i, SLAWK + i + 1, (NSLAW - 1 - i) * sizeof(unsigned long long));
        SLAWQ[NSLAW - 1] = S; SLAWK[NSLAW - 1] = key;
        *out = S; return 0;
    }
    par_law *Q;
    if (law_get(D, c, a, &Q, err, errlen)) return 1;
    par_slaw *S;
    if (par_slaw_build(Q, rho, &S, err, errlen)) return 1;
    if (NSLAW == NLAWS) {
        par_slaw_free(SLAWQ[0]);
        memmove(SLAWQ, SLAWQ + 1, (NLAWS - 1) * sizeof(par_slaw *)); memmove(SLAWK, SLAWK + 1, (NLAWS - 1) * sizeof(unsigned long long));
        NSLAW--;
    }
    SLAWQ[NSLAW] = S; SLAWK[NSLAW] = key; NSLAW++;
    *out = S;
    return 0;
}
/* F (and f, where not NULL) of T = rho tau_c0 + sqrt(1 - rho^2) Z, 0 < rho < 1, at the n finite points x by the shift of the
 * argument (shift_vals of DFDet.jl; the shifted law cached; least squares detrending, no regimes): *ok = 0 where the law's
 * real tables are not resolved, and nothing is computed (the caller takes the normal average on the old engines, with a
 * warning).  The checks of the arguments are the caller's (dfl_det_ext.c) */
int det_par_shift(const dfl_design *D, double c, double c0, int start, double gamma0, double rho, int n, const double *x, double *F, double *f, int *ok, char *err, size_t errlen)
{
    par_args_t a = {c0, start, gamma0, NAN, NULL};
    dfl_lock(&LAWLOCK);
    par_slaw *S; int rc = slaw_get(D, c, &a, rho, &S, err, errlen);
    if (!rc) {
        *ok = par_slaw_ok(S);
        if (*ok) { if (F) par_svalues(S, 2, n, x, F); if (f) par_svalues(S, 1, n, x, f); }
    }
    dfl_unlock(&LAWLOCK);
    return rc;
}

/* ---- the checks of a call (par_check, par_args, and those of the engine's model) ---- */
#define PAR_CMIN (-550.0)
static void cstr(char *buf, size_t len, double c, const dfl_vol *vol)
{
    if (!(vol && vol->c)) { snprintf(buf, len, "%g", c); return; }
    size_t o = (size_t) snprintf(buf, len, "[");
    for (int i = 0; i < vol->nreg && o < len; i++) o += (size_t) snprintf(buf + o, len - o, "%s%g", i ? ", " : "", vol->c[i]);
    if (o < len) snprintf(buf + o, len - o, "]");
}
static int par_check(const char *fn, const dfl_design *D, double c, const dfl_det_opts *o, char *err, size_t errlen)
{
    if (!D) { snprintf(err, errlen, "%s: no design", fn); return 1; }
    if (o->method != DFL_DET_AUTO) { snprintf(err, errlen, "%s: the option method was removed: the t-ratio's distribution has one method, the formula along parabolas (method must be %d, auto)", fn, DFL_DET_AUTO); return 1; }
    if (!o->verified && (o->rule != DFL_RULE_AUTO || !isnan(o->phi) || !isnan(o->hfac))) {
        snprintf(err, errlen, "%s: the options rule, phi and hfac are rules of the old engines' inversion on paths: they apply to the check of verified = 1 only", fn); return 1;
    }
    if (o->n > 0 || o->ntail > 0) { snprintf(err, errlen, "%s: the options n and ntail (the nodes of the old engines' inversion on paths) do not apply", fn); return 1; }
    if (o->rule < DFL_RULE_AUTO || o->rule > DFL_RULE_FINESTEP) { snprintf(err, errlen, "%s: rule must be one of DFL_RULE_AUTO .. DFL_RULE_FINESTEP", fn); return 1; }
    int k = o->vol && o->vol->c ? o->vol->nreg : 1, fin = 1, le = 1, ge = 1;
    for (int i = 0; i < k; i++) {
        double ci = o->vol && o->vol->c ? o->vol->c[i] : c;
        if (!isfinite(ci)) fin = 0; if (!(ci <= DFL_PAR_CMAX)) le = 0; if (!(ci >= PAR_CMIN)) ge = 0;
    }
    char cs[256]; cstr(cs, sizeof cs, c, o->vol);
    if (!fin) { snprintf(err, errlen, "%s: c must be a finite real scalar (or, with vol, a vector of them)", fn); return 1; }
    if (!le) { snprintf(err, errlen, "%s: c = %s: the distribution is computed for c <= %g (beyond, the transform is not resolved in double precision)", fn, cs, DFL_PAR_CMAX); return 1; }
    if (!ge) { snprintf(err, errlen, "%s: c must be at least %g (the range in which the formula is checked)", fn, PAR_CMIN); return 1; }
    if (!isfinite(o->c0)) { snprintf(err, errlen, "%s: c0 must be a finite real scalar", fn); return 1; }
    if (!isfinite(o->gamma0)) { snprintf(err, errlen, "%s: gamma0 must be a finite real scalar", fn); return 1; }
    if (o->start < 0 || o->start > 2) { snprintf(err, errlen, "%s: start must be zero (0), fixed (1) or stationary (2)", fn); return 1; }
    double cm = c, cx = c; if (o->vol && o->vol->c) for (int i = 0; i < k; i++) { cm = i == 0 ? o->vol->c[0] : dmin(cm, o->vol->c[i]); cx = i == 0 ? o->vol->c[0] : dmax(cx, o->vol->c[i]); }
    /* (a fixed start, gamma0 != 0, above DFL_PAR_CMAX_FIXED: the table is not resolved there and the old engines are not
     * reliable; PAR_CMAX_FIXED of DFPar.jl) */
    if (o->start == DFL_START_FIXED && o->gamma0 != 0 && cx > DFL_PAR_CMAX_FIXED) {
        snprintf(err, errlen, "%s: c = %s with a fixed start (gamma0 = %g): with a fixed start the distribution is computed for c <= %g (beyond, the formula's table is not resolved and the old engines are not reliable)",
                 fn, cs, o->gamma0, DFL_PAR_CMAX_FIXED);
        return 1;
    }
    if (o->start == DFL_START_STAT && cm > -1e-4) { snprintf(err, errlen, "%s: a stationary start needs c < 0, and requires c <= -1e-4: closer to zero the variance -1/(2c) of the start is too large for the quadrature", fn); return 1; }
    if (!(o->verified == 0 || o->verified == 1)) { snprintf(err, errlen, "%s: verified must be 0 or 1", fn); return 1; }
    if (!o->vol) {
        /* (the general engine's range above the unit root, gen_cmax: 10 with deterministic terms and a fixed start; no
         * longer reached, as c <= 12 and a fixed start c <= DFL_PAR_CMAX_FIXED are checked above) */
        double cb = dfl_det_cmax(D, o->start, o->gamma0);
        if (c > cb) {
            snprintf(err, errlen, "%s at c = %g: the general engine computes up to c = %g for this design and start (%g without deterministic terms; with them %g, and %g with a fixed start; above, the roots of its transform are no longer resolved in double precision)",
                     fn, c, cb, DFL_DET_CMAX0, DFL_DET_CMAX, DFL_DET_CMAX_FIXED);
            return 1;
        }
    }
    return 0;
}

/* ---- verified = 1: the values a second time by the old checked evaluation (par_verify): the classical engine with
 * verified = 1 for a classical case without vol, the general engine's checked inversion otherwise.  Where the two differ by
 * more than vtol (the density relative to max(1, f)), or the second evaluation has no value (NaN), the value is not
 * verified: bad[k] = 1 there (the caller returns NaN), and a warning names the largest difference with both values, and one
 * the arguments at which the second evaluation has no value.  (Until 19 December 2026 the formula's value was returned with
 * the warning; in the laws with a fixed start and two breaks or more that were wrong then, it was the wrong one of the two.
 * Neither value is the checked one when they differ, so none is returned; a larger vtol accepts a looser agreement.)  Where
 * the old engines refuse the case, an error.  *nbad: the number of values not verified ---- */
static int par_verify(const char *fn, int kind, int n, const double *v, const dfl_design *D, const double *xs, double c, const dfl_det_opts *o,
                      unsigned char *bad, int *nbad, char *err, size_t errlen)
{
    int st = norm_start(o->start, o->gamma0);
    int cas = o->vol ? 0 : par_classical_model(D, st, o->gls);
    double *w = malloc((n + 1) * sizeof(double)); char e2[1024]; int rc;
    *nbad = 0;
    det_warn_hold(1);
    if (cas) {
        dfl_spec S = {NULL, cas, st, st == DFL_START_FIXED ? o->gamma0 : 0.0, NAN};
        rc = dfl_engine_dist_old(kind, n, xs, &S, c, o->c0, DFL_ENGINE_CLASSICAL, 0, 1, w, e2, sizeof e2);
    } else {
        dfl_det_opts o2 = *o; o2.verified = 1; o2.method = DFL_DET_AUTO;
        rc = dfl_det_dist_old(kind, D, n, xs, c, &o2, w, e2, sizeof e2);
    }
    det_warn_hold(0);
    if (rc) { snprintf(err, errlen, "%s: verified = 1: there is no second evaluation of this case (the old engines refuse it: %s)", fn, e2); free(w); return 1; }
    /* (a NaN argument stays NaN without a warning; the largest difference among the values that differ, and the count of
     * those at which the second evaluation has no value) */
    int kmax = -1, nd = 0, nn = 0, kn = -1; double dmx = -1;
    for (int k = 0; k < n; k++) {
        double d = fabs(v[k] - w[k]) / (kind == 1 ? dmax(1.0, fabs(w[k])) : 1.0);
        bad[k] = !(d <= o->vtol) && !(isnan(v[k]) && isnan(w[k]) && isnan(xs[k]));
        if (!bad[k]) continue;
        (*nbad)++;
        if (!isnan(d)) { nd++; if (d > dmx) { dmx = d; kmax = k; } }
        if (isnan(w[k]) && !isnan(v[k])) { nn++; if (kn < 0) kn = k; }
    }
    char eng[64]; if (cas) snprintf(eng, sizeof eng, "the classical engine (case %s, verified = 1)", case_name(cas, st == DFL_START_STAT));
    const char *en = cas ? eng : "the general engine's checked inversion on paths";
    if (kmax >= 0)
        det_warn("%s, verified = 1: the formula along parabolas and %s differ by %.3g at x = %.17g (%.17g and %.17g), more than vtol = %g; NaN is returned at the %d argument%s where they differ by more",
                 fn, en, dmx, xs[kmax], v[kmax], w[kmax], o->vtol, nd, nd == 1 ? "" : "s");
    if (nn > 0)
        det_warn("%s, verified = 1: %s has no value at %d argument%s (the first: x = %.17g); NaN is returned there", fn, en, nn, nn == 1 ? "" : "s", xs[kn]);
    free(w);
    return 0;
}

/* ---- the core of the t-ratio functions (rho = 1) ---- */
int det_par_dist(const char *fn, int kind, const dfl_design *D, int n, const double *x, double c, const dfl_det_opts *o, double *out, char *err, size_t errlen)
{
    if (par_check(fn, D, c, o, err, errlen)) return 1;
    par_args_t a = {o->c0, o->start, o->gamma0, o->gls, o->vol};
    int sc = par_short(o), m = sc ? par_classic(D, c, &a) : 0;
    if (m) { par_classic_values(m, kind, n, x, out); return 0; }
    det_warn_hold(1);
    lv_ctx w = {kind, n, x, 0, 0, out, sc};
    int rc = law_with(D, c, &a, 1, law_values, &w, err, errlen);
    det_warn_hold(0);
    if (!rc && o->verified) {
        /* (the finite arguments, and not the density's infinite value at x*: NaN where the check fails) */
        double *xf = malloc((n + 1) * sizeof(double)), *vf = malloc((n + 1) * sizeof(double)); int *kf = malloc((n + 1) * sizeof(int));
        unsigned char *bad = malloc(n + 1); int m = 0, nb;
        for (int k = 0; k < n; k++) if (isfinite(x[k]) && !(kind == 1 && isinf(out[k]))) { xf[m] = x[k]; vf[m] = out[k]; kf[m++] = k; }
        rc = par_verify(fn, kind, m, vf, D, xf, c, o, bad, &nb, err, errlen);
        if (!rc) for (int i = 0; i < m; i++) if (bad[i]) out[kf[i]] = NAN;
        free(xf); free(vf); free(kf); free(bad);
    }
    return rc;
}
int det_par_quantile(const char *fn, const dfl_design *D, int n, const double *p, double c, double x0, double tol, const dfl_det_opts *o, double *q, char *err, size_t errlen)
{
    if (par_check(fn, D, c, o, err, errlen)) return 1;
    for (int k = 0; k < n; k++) if (!(p[k] > 0 && p[k] < 1)) { snprintf(err, errlen, "%s: p must lie in (0, 1)", fn); return 1; }
    if (isnan(x0)) x0 = -1.5;
    if (!isfinite(x0)) { snprintf(err, errlen, "%s: x0 must be a finite real scalar (NaN: the default -1.5)", fn); return 1; }
    if (tol == INFINITY) { snprintf(err, errlen, "%s: tol must be a positive finite number (NaN or <= 0: the default 1e-11)", fn); return 1; }
    if (!(tol > 0)) tol = 1e-11;
    par_args_t a = {o->c0, o->start, o->gamma0, o->gls, o->vol};
    int sc = par_short(o) && x0 == -1.5 && tol == 1e-11, m = sc ? par_classic(D, c, &a) : 0;      /* (other settings: the method) */
    if (m) { par_classic_values(m, 0, n, p, q); return 0; }
    det_warn_hold(1);
    lv_ctx w = {0, n, p, x0, tol, q, sc};
    int rc = law_with(D, c, &a, 1, law_values, &w, err, errlen);
    det_warn_hold(0);
    if (!rc && o->verified) {
        /* (F at the quantiles by the old checked evaluation against p: NaN for a quantile whose check fails) */
        unsigned char *bad = malloc(n + 1); int nb;
        rc = par_verify(fn, 2, n, p, D, q, c, o, bad, &nb, err, errlen);
        if (!rc) for (int k = 0; k < n; k++) if (bad[k]) q[k] = NAN;
        free(bad);
    }
    return rc;
}

/* ---- the general engine's interface ---- */
void det_cdf_clamp(int n, double *F)
{
    for (int k = 0; k < n; k++) { if (F[k] < 0) F[k] = 0; else if (F[k] > 1) F[k] = 1; }
}
int dfl_det_dist(int kind, const dfl_design *D, int n, const double *x, double c, const dfl_det_opts *o0, double *out, char *err, size_t errlen)
{
    dfl_det_opts od; const dfl_det_opts *o = o0; if (!o) { dfl_det_defaults(&od); o = &od; }
    int rc;
    if (o->rho != 1) rc = dfl_det_dist_old(kind, D, n, x, c, o, out, err, errlen);
    else {
        det_warn_clear();
        if (kind != 1 && kind != 2) { snprintf(err, errlen, "kind must be 1 (density) or 2 (distribution function)"); return 1; }
        rc = det_par_dist(kind == 2 ? "dist_cdf" : "dist_pdf", kind, D, n, x, c, o, out, err, errlen);
    }
    if (!rc && kind == 2) det_cdf_clamp(n, out);
    return rc;
}
int dfl_det_quantile(const dfl_design *D, int n, const double *p, double c, double x0, double tol, const dfl_det_opts *o0, double *q, char *err, size_t errlen)
{
    dfl_det_opts od; const dfl_det_opts *o = o0; if (!o) { dfl_det_defaults(&od); o = &od; }
    if (o->rho != 1) return dfl_det_quantile_old(D, n, p, c, x0, tol, o, q, err, errlen);
    det_warn_clear();
    return det_par_quantile("dist_quantile", D, n, p, c, x0, tol, o, q, err, errlen);
}

/* ---- many laws in one call (dist_cdf_each, dist_quantile_each and over_laws of DFPar.jl): the threads over the laws, each law on
 * one of them ---- */
typedef struct { unsigned long long key; int i, sc; } ekey;      /* (sc: with the shortcuts) */
static int ekcmp(const void *a, const void *b) { const ekey *x = a, *y = b; return x->key < y->key ? -1 : x->key > y->key ? 1 : x->sc != y->sc ? x->sc - y->sc : x->i - y->i; }
typedef struct {
    int kind, m, keep; const ekey *k; const int *first;      /* the elements by their law's key; group g: k[first[g]] .. k[first[g + 1] - 1] */
    const dfl_design *const *D; const double *x, *c; const dfl_det_opts *o; double *out;
    char **msg, **warn; int *rc;                             /* (a law's error and its warnings) */
} each_ctx;
static void each_body(int g, void *v)
{
    each_ctx *w = v; int f = w->first[g], n = w->first[g + 1] - f, i0 = w->k[f].i, hold;
    char *save = malloc(2 * DET_WARN_LEN); double *t = malloc(2 * (size_t) n * sizeof(double)); w->msg[g] = malloc(1024); w->rc[g] = 1;
    if (save && t && w->msg[g]) {
        const dfl_det_opts *o = w->o ? &w->o[i0] : NULL; par_args_t a = {0.0, DFL_START_ZERO, 0.0, NAN, NULL};
        if (o) { a.c0 = o->c0; a.start = o->start; a.gamma0 = o->gamma0; a.gls = o->gls; a.vol = o->vol; }
        for (int j = 0; j < n; j++) t[j] = w->x[w->k[f + j].i];
        lv_ctx l = {w->kind, n, t, -1.5, 1e-11, t + n, w->k[f].sc}; int m = l.sc ? par_classic(w->D[i0], w->c[i0], &a) : 0;
        det_warn_aside(save, &hold);
        if (m) { par_classic_values(m, w->kind, n, t, t + n); w->rc[g] = 0; }
        else w->rc[g] = law_with(w->D[i0], w->c[i0], &a, w->keep, law_values, &l, w->msg[g], 1024);
        det_warn_back(save, hold, save + DET_WARN_LEN);
        if (save[DET_WARN_LEN]) { w->warn[g] = malloc(DET_WARN_LEN); if (w->warn[g]) memcpy(w->warn[g], save + DET_WARN_LEN, DET_WARN_LEN); }
        if (!w->rc[g]) {
            if (w->kind == 2) det_cdf_clamp(n, t + n);
            for (int j = 0; j < n; j++) w->out[w->k[f + j].i] = t[n + j];
        }
    } else if (w->msg[g]) snprintf(w->msg[g], 1024, "out of memory");
    free(save); free(t);
}
static int over_laws(const char *fn, int kind, int n, const dfl_design *const *D, const double *x, const double *c, const dfl_det_opts *o, double *out, char *err, size_t errlen)
{
    det_warn_clear();
    if (n <= 0) return 0;
    char e[1024]; dfl_det_opts od; dfl_det_defaults(&od);
    for (int i = 0; i < n; i++) {
        const dfl_det_opts *oi = o ? &o[i] : &od;
        if (par_check(fn, D[i], c[i], oi, e, sizeof e)) { snprintf(err, errlen, "%s (law %d of %d)", e, i + 1, n); return 1; }
        if (oi->rho != 1 || oi->verified) { snprintf(err, errlen, "%s: rho must be 1 and verified 0 (law %d of %d)", fn, i + 1, n); return 1; }
        if (kind == 0 && !(x[i] > 0 && x[i] < 1)) { snprintf(err, errlen, "%s: p must lie in (0, 1) (law %d of %d)", fn, i + 1, n); return 1; }
    }
    ekey *k = malloc(n * sizeof(ekey)); int *first = malloc((n + 1) * sizeof(int)), *rc = calloc(n, sizeof(int)), m = 0, bad = -1;
    char **msg = calloc(n, sizeof(char *)), **warn = calloc(n, sizeof(char *));
    if (!k || !first || !rc || !msg || !warn) { free(k); free(first); free(rc); free(msg); free(warn); snprintf(err, errlen, "out of memory"); return 1; }
    for (int i = 0; i < n; i++) {
        const dfl_det_opts *oi = o ? &o[i] : &od; par_args_t a = {oi->c0, oi->start, oi->gamma0, oi->gls, oi->vol};
        k[i] = (ekey) {law_key(D[i], c[i], &a), i, par_short(oi)};
    }
    qsort(k, n, sizeof(ekey), ekcmp);
    for (int i = 0; i < n; i++) if (i == 0 || k[i].key != k[i - 1].key || k[i].sc != k[i - 1].sc) first[m++] = i;
    first[m] = n;
    each_ctx w = {kind, m, m <= NLAWS, k, first, D, x, c, o, out, msg, warn, rc};
    dfl_parlaws(m, each_body, &w);
    for (int g = 0; g < m; g++) if (rc[g] && (bad < 0 || k[first[g]].i < k[first[bad]].i)) bad = g;
    if (bad >= 0) snprintf(err, errlen, "%s (law %d of %d)", msg[bad] ? msg[bad] : "out of memory", k[first[bad]].i + 1, n);
    for (int i = 0; i < n; i++) {                    /* (the warnings in the order of the laws, each message once) */
        int g = -1; for (int j = 0; j < m; j++) if (warn[j] && (g < 0 || k[first[j]].i < k[first[g]].i)) g = j;
        if (g < 0) break;
        for (char *s = warn[g]; s && *s;) { char *t = strchr(s, '\n'); if (t) *t++ = 0; det_warn("%s", s); s = t; }
        free(warn[g]); warn[g] = NULL;
    }
    for (int g = 0; g < m; g++) free(msg[g]);
    free(k); free(first); free(rc); free(msg); free(warn);
    return bad >= 0;
}
int dfl_det_dist_each(int kind, int n, const dfl_design *const *D, const double *x, const double *c, const dfl_det_opts *o, double *out, char *err, size_t errlen)
{
    if (kind != 1 && kind != 2) { snprintf(err, errlen, "kind must be 1 (density) or 2 (distribution function)"); return 1; }
    return over_laws(kind == 2 ? "dist_cdf_each" : "dist_pdf_each", kind, n, D, x, c, o, out, err, errlen);
}
int dfl_det_quantile_each(int n, const dfl_design *const *D, const double *p, const double *c, const dfl_det_opts *o, double *q, char *err, size_t errlen)
{
    return over_laws("dist_quantile_each", 0, n, D, p, c, o, q, err, errlen);
}
