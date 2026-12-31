/* dfl_par_short.c: the two shortcuts of the t-ratio's functions (a port of src/DFClassic.jl and src/DFPar_fit.jl of
 * DFLimit.jl), which dfl_set_shortcuts, dfl_shortcuts_thread and the field shortcuts of dfl_det_opts turn off; every value then
 * comes from the method (dfl_par.c): the table of the parabolic transform and one integral a value.
 *
 * 1. The three laws without a parameter (no deterministic terms, an intercept, a linear trend; c = c0 = 0, a zero start, a
 *    constant variance): fixed coefficients.  log F in the lower tail, F in the centre and log(1 - F) in the upper tail are
 *    polynomials of degree 15 on panels of one width; beyond the outermost panels (F or 1 - F below 1e-20) the logarithm goes
 *    on as the parabola with the value, slope and curvature there.
 * 2. F and the density of ONE law as polynomials in q, for calls with many arguments.  F is analytic in q but for c0 > 0 at
 *    -2 (lam c0)^{1/2} (a square root there), an end of panels.  A panel takes 17, 33 or 65 values by the method (nested
 *    Chebyshev points), is checked at three points between them, and is stored as FITS polynomials of degree 15 in powers.
 *    Where the check fails the panel is not used and the method's own values are.  A call uses a panel exactly if FITMIN of
 *    its arguments lie in it, so that its values do not depend on the calls before; a scalar call never uses one. */
#include "dfl_par_int.h"
#include "dfl_par_coefs.h"

/* the switch (dfl_threads.c): verified = 1 takes the method */
int par_short(const dfl_det_opts *o)
{
    return !(o && o->verified) && (o && o->shortcuts >= 0 ? o->shortcuts != 0 : dfl_shortcuts());
}

/* a polynomial of degree 15 by Estrin's scheme, and the coefficients of its derivative (poly, dcoef) */
static inline double poly(const double *c, double s)
{
    double s2 = s * s, s4 = s2 * s2, s8 = s4 * s4;
    double p0 = (c[3] * s + c[2]) * s2 + (c[1] * s + c[0]), p1 = (c[7] * s + c[6]) * s2 + (c[5] * s + c[4]);
    double p2 = (c[11] * s + c[10]) * s2 + (c[9] * s + c[8]), p3 = (c[15] * s + c[14]) * s2 + (c[13] * s + c[12]);
    return (p3 * s4 + p2) * s8 + (p1 * s4 + p0);
}
static inline void dcoef(const double *c, double *d) { for (int k = 0; k < 15; k++) d[k] = (k + 1) * c[k + 1]; d[15] = 0.0; }
static inline double dpoly(const double *c, double s) { double d[16]; dcoef(c, d); return poly(d, s); }

/* ---- 1. the three laws without a parameter ---- */
typedef struct { double q0, w; int n; const double (*a)[16]; } region;
typedef struct { region lo, mid, up; double el[4], eu[4]; int nf; double Fe[128]; } claw;   /* (el, eu: q, value, slope, half the curvature at the ends) */
#define REG(q0, w, C) {q0, w, (int) (sizeof C / sizeof C[0]), C}
static claw CL[3] = {
    {REG(-10.0, 1.0, COEF_DK_LO), REG(-2.0, 0.125, COEF_DK_MID), REG(1.5, 1.0, COEF_DK_UP), {0}, {0}, 0, {0}},
    {REG(-10.5, 1.0, COEF_DU_LO), REG(-3.5, 0.125, COEF_DU_MID), REG(0.5, 1.0, COEF_DU_UP), {0}, {0}, 0, {0}},
    {REG(-11.0, 1.0, COEF_DT_LO), REG(-4.0, 0.125, COEF_DT_MID), REG(0.5, 1.0, COEF_DT_UP), {0}, {0}, 0, {0}}};
static volatile int CL_DONE = 0;
static dfl_lock_t CLLOCK = DFL_LOCK_INIT;
static inline double rhi(const region *R) { return R->q0 + R->w * R->n; }
static inline int locate(const region *R, double q, double *s)
{
    double z = (q - R->q0) / R->w; int i = (int) z; if (i > R->n - 1) i = R->n - 1;
    *s = 2 * (z - i) - 1; return i;
}
static inline double rval(const region *R, double q) { double s; int i = locate(R, q, &s); return poly(R->a[i], s); }
static inline double rder(const region *R, double q) { double s; int i = locate(R, q, &s); return dpoly(R->a[i], s) * 2 / R->w; }
static inline double ext(const double *e, double q) { double d = q - e[0]; return (e[3] * d + e[2]) * d + e[1]; }
static inline double dext(const double *e, double q) { return 2 * e[3] * (q - e[0]) + e[2]; }
static double ccdf(const claw *L, double q)
{
    if (q >= L->mid.q0 && q < L->up.q0) return rval(&L->mid, q);
    if (q < L->mid.q0) return exp(q >= L->lo.q0 ? rval(&L->lo, q) : ext(L->el, q));
    return q >= L->up.q0 ? 1 - exp(q < L->eu[0] ? rval(&L->up, q) : ext(L->eu, q)) : NAN;
}
static double cpdf(const claw *L, double q)
{
    if (isinf(q)) return 0.0;
    if (q >= L->mid.q0 && q < L->up.q0) return rder(&L->mid, q);
    if (q < L->mid.q0) return q >= L->lo.q0 ? exp(rval(&L->lo, q)) * rder(&L->lo, q) : exp(ext(L->el, q)) * dext(L->el, q);
    return q >= L->up.q0 ? (q < L->eu[0] ? -exp(rval(&L->up, q)) * rder(&L->up, q) : -exp(ext(L->eu, q)) * dext(L->eu, q)) : NAN;
}
static void ends(const region *R, int i, double s, double q, double *e)
{
    double d[16], d2[16]; dcoef(R->a[i], d); dcoef(d, d2);
    e[0] = q; e[1] = poly(R->a[i], s); e[2] = poly(d, s) * 2 / R->w; e[3] = poly(d2, s) * 4 / (R->w * R->w) / 2;
}
static const claw *claw_get(int model)
{
    if (!dfl_flag(&CL_DONE)) {
        dfl_lock(&CLLOCK);
        if (!CL_DONE) {
            for (int l = 0; l < 3; l++) {
                claw *L = &CL[l]; ends(&L->lo, 0, -1.0, L->lo.q0, L->el); ends(&L->up, L->up.n - 1, 1.0, rhi(&L->up), L->eu);
                /* (F on a grid of step 1/4, where the quantiles start) */
                L->nf = (int) floor(4 * (rhi(&L->up) - L->lo.q0) + 1e-9) + 1;
                for (int i = 0; i < L->nf; i++) L->Fe[i] = ccdf(L, L->lo.q0 + 0.25 * i);
            }
            dfl_raise(&CL_DONE, 1);
        }
        dfl_unlock(&CLLOCK);
    }
    return &CL[model - 1];
}
/* the last i with v[i] <= p, -1 if none (v increasing) */
static int lastle(int n, const double *v, double p)
{
    int a = -1, b = n;
    while (b - a > 1) { int m = (a + b) / 2; if (v[m] <= p) a = m; else b = m; }
    return a;
}
/* the p-quantile, 0 < p < 1: Newton's method on F in the centre, on the logarithm in the tails */
static double cquantile(const claw *L, double p)
{
    const region *lo = &L->lo, *up = &L->up, *mid = &L->mid; int n = L->nf, k = lastle(n, L->Fe, p), tail;
    double a = k < 0 ? -INFINITY : k >= n - 1 ? rhi(up) : lo->q0 + 0.25 * k, b = k < 0 ? lo->q0 : k >= n - 1 ? INFINITY : lo->q0 + 0.25 * (k + 1), y;
    if (p < L->Fe[(int) floor(4 * (mid->q0 - lo->q0) + 0.5)]) { tail = 1; y = log(p); }
    else if (a >= up->q0) { tail = 3; y = log(1 - p); }
    else { tail = 2; y = p; }
    double q = isfinite(a) && isfinite(b) ? (a + b) / 2 : isfinite(a) ? a : b, qm = nextafter(up->q0, -INFINITY);
    for (int it = 0; it < 60; it++) {
        double g, d;
        if (tail == 2) { double z = q < qm ? q : qm; g = rval(mid, z) - y; d = rder(mid, z); }
        else if (tail == 1) { int in = q >= lo->q0; g = (in ? rval(lo, q) : ext(L->el, q)) - y; d = in ? rder(lo, q) : dext(L->el, q); }
        else { int in = q < L->eu[0]; g = (in ? rval(up, q) : ext(L->eu, q)) - y; d = in ? rder(up, q) : dext(L->eu, q); }
        double dq = -g / d; q += dq; q = q < a ? a : q > b ? b : q;
        if (fabs(dq) <= 1e-9 * dmax(1.0, fabs(q))) break;      /* (the step after this one would be of order dq^2) */
    }
    return q;
}
int par_classic(const dfl_design *D, double c, const par_args_t *a)
{
    if (!(c == 0 && a->c0 == 0 && a->start == DFL_START_ZERO && isnan(a->gls) && (!a->vol || (a->vol->nreg == 1 && !a->vol->c)))) return 0;
    int m = par_classical_model(D, DFL_START_ZERO, NAN);
    return m >= 1 && m <= 3 ? m : 0;
}
#define SBLK 4096                    /* the arguments of a block for the threads, from SPAR arguments on */
#define SPAR 20000
typedef struct { const claw *L; int kind, n; const double *x; double *out; } cv_ctx;
static void cv_body(int j, void *v)
{
    cv_ctx *c = v; int b = imin(c->n, (j + 1) * SBLK);
    for (int i = j * SBLK; i < b; i++) c->out[i] = c->kind == 2 ? ccdf(c->L, c->x[i]) : c->kind == 1 ? cpdf(c->L, c->x[i]) : cquantile(c->L, c->x[i]);
}
void par_classic_values(int model, int kind, int n, const double *x, double *out)
{
    cv_ctx c = {claw_get(model), kind, n, x, out}; int nb = (n + SBLK - 1) / SBLK;
    if (n >= SPAR) dfl_parfor(nb, cv_body, &c); else for (int j = 0; j < nb; j++) cv_body(j, &c);
}

/* ---- 2. F and the density of one law by polynomials in q ---- */
#define FITW 2.0
#define FITS 8
#define FITMAX 24
#define FITMIN 100                   /* the arguments in a panel from which it is used */
#define FITCHK 1e-12                 /* the difference from the method's values between the nodes up to which a panel is taken */
#define QUANMIN 40                   /* the number of quantiles of one law from which they start from the fit */
struct par_fit { double a0; signed char st[2 * FITMAX]; double c[2 * FITMAX * FITS][16]; };      /* (panel k: st 0 not tried, 1 good, 2 not good) */
static double CK17[17 * 17], CK33[33 * 33], CK65[65 * 65], X65[65];      /* values at the points of the second kind -> coefficients */
static double PX[16], PT[16][16], PC[16][16];                            /* 16 points of the first kind; coefficients -> powers; values -> coefficients */
static volatile int FT_DONE = 0;
static void ckdata(int n, double *M)
{
    for (int j = 0; j < n; j++) for (int k = 0; k < n; k++)
        M[j * n + k] = 2 / ((n - 1) * (j == 0 || j == n - 1 ? 2.0 : 1.0) * (k == 0 || k == n - 1 ? 2.0 : 1.0)) * cos(M_PI * j * (n - 1 - k) / (n - 1));
}
static void fit_init(void)
{
    if (dfl_flag(&FT_DONE)) return;
    dfl_lock(&CLLOCK);
    if (!FT_DONE) {
        ckdata(17, CK17); ckdata(33, CK33); ckdata(65, CK65);
        for (int k = 0; k < 65; k++) X65[k] = -cos(M_PI * k / 64);
        for (int j = 0; j < 16; j++) PX[j] = cos(M_PI * (2 * j + 1) / 32);
        /* (powers from values in two steps: the product of the two matrices has entries of 1e4 that cancel, 4e-12 of F) */
        PT[0][0] = 1; PT[1][1] = 1;
        for (int k = 2; k < 16; k++) for (int i = 0; i < 16; i++) PT[i][k] = (i > 0 ? 2 * PT[i - 1][k - 1] : 0.0) - PT[i][k - 2];
        for (int k = 0; k < 16; k++) for (int j = 0; j < 16; j++) PC[k][j] = (k == 0 ? 1.0 : 2.0) / 16 * cos(k * M_PI * (2 * j + 1) / 32);
        dfl_raise(&FT_DONE, 1);
    }
    dfl_unlock(&CLLOCK);
}
static double clen(const double *c, int n, double s)
{
    double b1 = 0.0, b2 = 0.0;
    for (int k = n - 1; k >= 1; k--) { double t = 2 * s * b1 + (c[k] - b2); b2 = b1; b1 = t; }
    return s * b1 + (c[0] - b2);
}
void par_fit_free(par_fit *A) { free(A); }
/* the fit of the law Q (which 0 for F, 1 for the density), made empty at the first use; NULL: no memory */
static par_fit *fit_get(par_law *Q, int which)
{
    par_fit **A = par_law_fit(Q, which);
    if (!*A && (*A = calloc(1, sizeof **A))) { double c0 = par_law_c0(Q), lam; par_law_info(Q, NULL, NULL, &lam, NULL, NULL, NULL); (*A)->a0 = (c0 > 0 ? -2 * sqrt(lam * c0) : 0.0) - FITMAX * FITW; }
    return *A;
}
static inline int fitpanel(const par_fit *A, double q) { double z = (q - A->a0) / FITW; return z >= 0 && z < 2 * FITMAX ? (int) z : -1; }
static inline double fitval(const par_fit *A, double q)
{
    double z = (q - A->a0) * (FITS / FITW); int i = (int) z;
    return poly(A->c[i], 2 * (z - i) - 1);
}
/* the nk panels ks of the fit A (which: 0 F, 1 the density), none tried yet: the values by the method, those of one round in one
 * call.  1 with an error (fitpanels!) */
static int fitpanels(par_law *Q, par_fit *A, int which, int nk, const int *ks, char *err, size_t errlen)
{
    static const double ck[3] = {-0.8137, 0.0291, 0.7719}; const double tol = which == 0 ? 1e-13 : 5e-13; int kind = which == 0 ? 2 : 1, rc = 1;
    double *V = malloc((size_t) nk * 65 * sizeof(double)), *cv = malloc((size_t) nk * 65 * sizeof(double)), *ask = malloc((size_t) nk * 32 * sizeof(double)), *w = malloc((size_t) nk * 32 * sizeof(double));
    char *ok = malloc((size_t) nk * 32);             /* (one verdict for each value: a panel is refused for its own nodes only) */
    int *lev = calloc(nk, sizeof(int));              /* (0, 17, 33: the points taken so far; 65 + n: done with n coefficients; -1 not good) */
    if (!V || !cv || !ask || !w || !ok || !lev) { snprintf(err, errlen, "out of memory"); goto end; }
    fit_init();
    #define AT(k, s) (A->a0 + FITW * ((k) + ((s) + 1) / 2))
    for (int round = 0; round < 3; round++) {
        int m = 0, first = round == 0 ? 0 : round == 1 ? 2 : 1, step = round == 0 ? 4 : round == 1 ? 4 : 2;
        for (int i = 0; i < nk; i++) if (lev[i] >= 0 && lev[i] < 65) for (int j = first; j < 65; j += step) ask[m++] = AT(ks[i], X65[j]);
        if (m == 0) break;
        par_values_own(Q, kind, m, ask, w, ok);
        m = 0;
        for (int i = 0; i < nk; i++) if (lev[i] >= 0 && lev[i] < 65) {
            double *v = V + 65 * i, *c = cv + 65 * i, t = 0; int bad = 0; for (int j = first; j < 65; j += step) { bad |= !ok[m]; v[j] = w[m++]; }
            int n = round == 0 ? 17 : round == 1 ? 33 : 65, sk = 64 / (n - 1); const double *M = round == 0 ? CK17 : round == 1 ? CK33 : CK65;
            for (int j = 0; j < n; j++) { double s = 0; for (int k = 0; k < n; k++) s += M[j * n + k] * v[sk * k]; c[j] = s; }
            int nan = 0; for (int j = n - 3; j < n; j++) { if (isnan(c[j])) nan = 1; t = dmax(t, fabs(c[j])); }
            lev[i] = bad ? -1 : !nan && t <= tol ? 65 + n : n < 65 ? n : -1;
        }
    }
    int m = 0;
    for (int i = 0; i < nk; i++) if (lev[i] > 65) for (int j = 0; j < 3; j++) ask[m++] = AT(ks[i], ck[j]);
    if (m > 0) par_values_own(Q, kind, m, ask, w, ok);
    m = 0;
    for (int i = 0; i < nk; i++) {
        int k = ks[i], good = lev[i] > 65; const double *c = cv + 65 * i, *u = w + m; const char *uk = ok + m; int n = lev[i] - 65;
        if (good) {
            m += 3;
            for (int j = 0; j < 3; j++) if (!uk[j] || !(fabs(clen(c, n, ck[j]) - u[j]) <= FITCHK)) good = 0;
        }
        if (good) {
            for (int l = 0; l < FITS; l++) {
                double y[16], b[16];
                for (int j = 0; j < 16; j++) y[j] = clen(c, n, (2 * l + 1 + PX[j]) / FITS - 1);
                for (int h = 0; h < 16; h++) { b[h] = 0; for (int j = 0; j < 16; j++) b[h] += PC[h][j] * y[j]; }
                for (int h = 0; h < 16; h++) { double s = 0; for (int j = h; j < 16; j++) s += PT[h][j] * b[j]; A->c[FITS * k + l][h] = s; }
            }
            /* (the powers of the FITS parts, at the same three points) */
            for (int j = 0; j < 3; j++) if (!(fabs(fitval(A, AT(k, ck[j])) - u[j]) <= FITCHK)) good = 0;
        }
        A->st[k] = good ? 1 : 2;
    }
    #undef AT
    rc = 0;
end:
    free(V); free(cv); free(ask); free(w); free(ok); free(lev);
    return rc;
}
typedef struct { const par_fit *A; const char *use; int n; const double *q; double *out; } fv_ctx;
static void fv_body(int j, void *v)
{
    fv_ctx *c = v; int b = imin(c->n, (j + 1) * SBLK);
    for (int i = j * SBLK; i < b; i++) { int k = fitpanel(c->A, c->q[i]); if (k >= 0 && c->use[k]) c->out[i] = fitval(c->A, c->q[i]); }
}
int par_values_short(par_law *Q, int kind, int n, const double *q, double *out, char *err, size_t errlen)
{
    int which = kind == 2 ? 0 : 1, cnt[2 * FITMAX] = {0}, ks[2 * FITMAX], nk = 0, any = 0; char use[2 * FITMAX]; par_fit *A;
    if (n < FITMIN || par_law_farst(Q) || !(A = fit_get(Q, which))) return par_values(Q, kind, n, q, out, err, errlen);
    for (int i = 0; i < n; i++) { int k = fitpanel(A, q[i]); if (k >= 0) cnt[k]++; }
    for (int k = 0; k < 2 * FITMAX; k++) if (cnt[k] >= FITMIN && A->st[k] == 0) ks[nk++] = k;
    if (nk > 0 && fitpanels(Q, A, which, nk, ks, err, errlen)) return 1;
    for (int k = 0; k < 2 * FITMAX; k++) any |= use[k] = cnt[k] >= FITMIN && A->st[k] == 1;
    if (!any) return par_values(Q, kind, n, q, out, err, errlen);
    fv_ctx c = {A, use, n, q, out}; int nb = (n + SBLK - 1) / SBLK, m = 0, rc = 0;
    if (n >= SPAR) dfl_parfor(nb, fv_body, &c); else for (int j = 0; j < nb; j++) fv_body(j, &c);
    for (int k = 0; k < 2 * FITMAX; k++) if (use[k]) m += cnt[k];
    if (m < n) {                                     /* (the rest by the method) */
        m = n - m; double *x = malloc(2 * (size_t) m * sizeof(double)); int *at = malloc(m * sizeof(int)), h = 0;
        if (!x || !at) { free(x); free(at); return par_values(Q, kind, n, q, out, err, errlen); }
        for (int i = 0; i < n; i++) { int k = fitpanel(A, q[i]); if (!(k >= 0 && use[k])) { x[h] = q[i]; at[h++] = i; } }
        rc = par_values(Q, kind, m, x, x + m, err, errlen);
        if (!rc) for (int i = 0; i < m; i++) out[at[i]] = x[m + i];
        free(x); free(at);
    }
    return rc;
}
/* the n quantiles of one law from x0 to tol: from the fit by Newton's method, then one Newton step with the method's F
 * (pquantiles) */
int par_quantiles_short(par_law *Q, int n, const double *p, double x0, double tol, double *q, char *err, size_t errlen)
{
    par_fit *A, *B; double *Fe = NULL, *G = NULL; int rc = 1, fit = 0;
    if (n < QUANMIN || par_law_farst(Q) || !(A = fit_get(Q, 0)) || !(B = fit_get(Q, 1))) goto direct;
    {
        double pa = p[0], pb = p[0], qa, qb; int ks[2 * FITMAX], nk;
        for (int i = 1; i < n; i++) { pa = dmin(pa, p[i]); pb = dmax(pb, p[i]); }
        if (par_quantile1(Q, pa, x0, tol, &qa, err, errlen) || par_quantile1(Q, pb, x0, tol, &qb, err, errlen)) return 1;
        int ka = fitpanel(A, qa), kb = fitpanel(A, qb);
        if (ka < 0 || kb < 0 || 4 * (kb - ka + 1) > n) goto direct;                 /* (a panel for every four quantiles at least) */
        nk = 0; for (int k = ka; k <= kb; k++) if (A->st[k] == 0) ks[nk++] = k;
        if (nk > 0 && fitpanels(Q, A, 0, nk, ks, err, errlen)) return 1;
        nk = 0; for (int k = ka; k <= kb; k++) if (B->st[k] == 0) ks[nk++] = k;
        if (nk > 0 && fitpanels(Q, B, 1, nk, ks, err, errlen)) return 1;
        for (int k = ka; k <= kb; k++) if (A->st[k] != 1 || B->st[k] != 1) goto direct;
        int ne = (kb - ka + 1) * FITS + 1; Fe = malloc(ne * sizeof(double)); G = malloc(n * sizeof(double)); if (!Fe || !G) goto direct;
        double e0 = A->a0 + FITW * ka, eh = FITW / FITS, eN = nextafter(e0 + (ne - 1) * eh, -INFINITY);
        for (int i = 0; i < ne; i++) Fe[i] = fitval(A, i == ne - 1 ? eN : e0 + i * eh);
        for (int i = 0; i < n; i++) {
            int k = lastle(ne, Fe, p[i]); k = k < 0 ? 0 : k > ne - 2 ? ne - 2 : k;
            double a = e0 + k * eh, b = k + 1 == ne - 1 ? eN : e0 + (k + 1) * eh, x = (a + b) / 2;
            for (int it = 0; it < 30; it++) {
                double d = (p[i] - fitval(A, x)) / fitval(B, x), xn = x + d; xn = xn < a ? a : xn > b ? b : xn; d = xn - x; x = xn;
                if (fabs(d) < 1e-9 * dmax(1.0, fabs(x))) break;
            }
            q[i] = x;
        }
        if (par_values(Q, 2, n, q, G, err, errlen)) { free(Fe); free(G); return 1; }
        for (int i = 0; i < n; i++) {
            /* (in the far tails the last step may be long against tol: the direct search there) */
            double d = (p[i] - G[i]) / fitval(B, q[i]);
            if (fabs(d) <= 1e-7 * dmax(1.0, fabs(q[i]))) q[i] += d;
            else if (par_quantile1(Q, p[i], x0, tol, &q[i], err, errlen)) { free(Fe); free(G); return 1; }
        }
        fit = 1; rc = 0;
    }
direct:
    free(Fe); free(G);
    if (fit) return rc;
    for (int i = 0; i < n; i++) if (par_quantile1(Q, p[i], x0, tol, &q[i], err, errlen)) return 1;
    return 0;
}
