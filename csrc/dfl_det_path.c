/* dfl_det_path.c: the outer contours of the general engine (a port of DFDet.jl): the roots in s and log P(t) continued
 * along a path in t (rootpath_sparse, match!), the hyperbola t = tau + a (cosh u - 1) + i b sinh u (cpath, hyperbola,
 * fixed_phi) and the vertical line of Gauss-Legendre panels (linecpath, line_refine), the caches of the prepared designs,
 * the outer paths and the refined lines (behind one lock), and the stored paths of the classical cases at the unit root
 * (the tables of data/paths, dfl_det_tables.c).  The contour follows a transform model (det_tm): the engine's model or the
 * model of volatility and persistence regimes (src/DFDet_vol.jl), whose construction and paths are cached here too. */
#include "dfl_det_int.h"
#include "dfl_par_int.h"

/* ---- the transform model: its work space, its transform at t and its t_* ---- */
static det_tm tm_of_model(const det_model *Mo) { det_tm T = {Mo, NULL, Mo->r, Mo->rp, Mo->rm, Mo->start, Mo->g0}; return T; }
static det_tm tm_of_vol(const det_vmodel *VM) { det_tm T = {&VM->mr->Mo, VM, VM->r, VM->rp, VM->rm, VM->start, VM->g0}; return T; }
/* (the volatility model by its work space, VolWork; the model by two sweeps, vm->step, by its own, StepWork) */
typedef struct { const det_tm *T; det_work W; det_vwork V; det_swork S; } tw_t;
static int tw_init(tw_t *w, const det_tm *T, void *buf, size_t bytes)
{
    w->T = T;
    if (T->vm && T->vm->step) return det_swork_init(&w->S, T->vm);
    return T->vm ? det_vwork_init(&w->V, T->vm, buf, bytes) : det_work_init(&w->W, T->Mo, buf, bytes);
}
static void tw_free(tw_t *w) { if (w->T->vm && w->T->vm->step) det_swork_free(&w->S); else if (w->T->vm) det_vwork_free(&w->V); else det_work_free(&w->W); }
static int tw_parts(tw_t *w, double c, cdouble t, cdouble *ld, cdouble *mu, det_fixt *fx)
{
    if (w->T->vm && w->T->vm->step) return det_step_parts(&w->S, t, ld, mu);
    if (w->T->vm) return det_vol_parts(&w->V, t, ld, mu, fx);
    cdouble th;
    return det_mgfparts(&w->W, c, t, &th, ld, mu, fx);
}
static int tm_tstar(const det_tm *T, double c, double *ts, char *err, size_t errlen)
{
    if (T->vm && T->vm->step) return det_step_tstar(T->vm, ts, NULL, err, errlen);
    return T->vm ? det_vol_tstar(T->vm, ts, NULL, err, errlen) : det_tstar(T->Mo, c, ts, NULL, err, errlen);
}

static dfl_lock_t CLOCK_ = DFL_LOCK_INIT;
#define DET_CACHE_MAX 64

/* the end |t - tau| of the outer contour: the larger of 1e5 and 20 c^2 (from c = -70.7 on 20 c^2; DFDet.jl default_rmax) */
double det_default_rmax(double c) { return dmax(1e5, 20 * c * c); }
cdouble det_logMtilde(const cdouble *rts, int r, int rp, cdouble lP, cdouble s)
{
    cdouble acc = lP;
    for (int j = 0; j < rp; j++) acc = csub(acc, cscale(0.5, clog(csub(rts[j], s))));
    for (int j = rp; j < r; j++) acc = csub(acc, cscale(0.5, clog(csub(s, rts[j]))));
    return acc;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* the cache of prepared designs */
typedef struct { unsigned long long key; det_prep *P; int refs; } prep_entry;
static prep_entry PREPC[DET_CACHE_MAX]; static int NPREPC = 0;
static void prep_ref(det_prep *P) { P->refs++; }
static void prep_unref(det_prep *P) { if (--P->refs == 0) det_prep_free(P); }
det_prep *det_prep_cached(const dfl_design *D, double cbar, char *err, size_t errlen)
{
    unsigned long long key = det_design_key(D, cbar);
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NPREPC; i++) if (PREPC[i].key == key) { det_prep *P = PREPC[i].P; prep_ref(P); dfl_unlock(&CLOCK_); return P; }
    dfl_unlock(&CLOCK_);
    det_prep *P = NULL;
    if (det_prep_make(D, cbar, &P, err, errlen)) return NULL;
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NPREPC; i++) if (PREPC[i].key == key) { det_prep *Q = PREPC[i].P; prep_ref(Q); dfl_unlock(&CLOCK_); det_prep_free(P); return Q; }
    if (NPREPC == DET_CACHE_MAX) { prep_unref(PREPC[0].P); memmove(PREPC, PREPC + 1, (NPREPC - 1) * sizeof(prep_entry)); NPREPC--; }
    PREPC[NPREPC].key = key; PREPC[NPREPC].P = P; NPREPC++;
    prep_ref(P);     /* the cache's (det_prep_make gave the caller's) */
    dfl_unlock(&CLOCK_);
    return P;
}
void det_prep_release(det_prep *P) { if (!P) return; dfl_lock(&CLOCK_); prep_unref(P); dfl_unlock(&CLOCK_); }

/* the models: a prepared design with its start, shared by the paths built on it */
static det_model_ref *mref_new(det_prep *P, int start, double g0, char *err, size_t errlen)
{
    det_model_ref *m = calloc(1, sizeof *m);
    if (det_model_make(P, start, g0, &m->Mo, err, errlen)) { free(m); return NULL; }
    m->P = P; m->refs = 1;
    return m;
}
static void mref_unref_locked(det_model_ref *m)   /* (with the lock held) */
{
    if (--m->refs > 0) return;
    det_model_free(&m->Mo);
    prep_unref(m->P);
    free(m);
}

/* ---------------------------------------------------------------------------------------------------------------- */
static void vol_unref_locked(det_vmodel *VM);
static void path_free_locked(det_path *CP)
{
    if (CP->fx) for (int k = 0; k < CP->K; k++) free(CP->fx[k]);
    free(CP->fx); free(CP->t); free(CP->dt); free(CP->R); free(CP->lP); free(CP->wt); free(CP->cuts);
    if (CP->mref) mref_unref_locked(CP->mref);
    if (CP->vm) vol_unref_locked(CP->vm);
    free(CP);
}
void det_path_release(det_path *CP)
{
    if (!CP) return;
    dfl_lock(&CLOCK_);
    if (--CP->refs == 0) path_free_locked(CP);
    dfl_unlock(&CLOCK_);
}
static void path_ref(det_path *CP) { dfl_lock(&CLOCK_); CP->refs++; dfl_unlock(&CLOCK_); }

typedef struct { unsigned long long key; int start; double g0, c, phi, hfac; det_path *CP; } path_entry;
static path_entry PATHC[DET_CACHE_MAX]; static int NPATHC = 0;
typedef struct { unsigned long long pkey; double xb; int nab; double ab[8]; int nc0; double c0[8]; det_path *CP; } line_entry;
static line_entry LINEC[DET_CACHE_MAX]; static int NLINEC = 0;

static void vol_empty_locked(void);
void dfl_det_empty_caches(void)
{
    dfl_lock(&CLOCK_);
    vol_empty_locked();
    for (int i = 0; i < NPATHC; i++) if (--PATHC[i].CP->refs == 0) path_free_locked(PATHC[i].CP);
    for (int i = 0; i < NLINEC; i++) if (--LINEC[i].CP->refs == 0) path_free_locked(LINEC[i].CP);
    for (int i = 0; i < NPREPC; i++) prep_unref(PREPC[i].P);
    NPATHC = NLINEC = NPREPC = 0;
    dfl_unlock(&CLOCK_);
    det_line_empty_cache();      /* (the providers of the line integral, dfl_det_line.c) */
    par_cache_clear();           /* (the laws of the formula along parabolas, dfl_par_api.c) */
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* the assignment of the new roots to the previous labels: the permutation of least total distance (exhaustive for r <= 6,
 * in the order of permutations_of), greedy beyond */
static int PERM[7][720][6], NPERM[7]; static volatile int PERM_DONE = 0;
static void perms_init(void)
{
    if (dfl_flag(&PERM_DONE)) return;
    dfl_lock(&CLOCK_);
    if (!PERM_DONE) {
        NPERM[1] = 1; PERM[1][0][0] = 0;
        for (int n = 2; n <= 6; n++) {
            int c = 0;
            for (int i = 0; i < NPERM[n - 1]; i++) for (int k = 0; k < n; k++) {
                int q = 0;
                for (int j = 0; j < n; j++) PERM[n][c][j] = (j < k) ? PERM[n - 1][i][j] : (j == k ? n - 1 : PERM[n - 1][i][j - 1]);
                (void) q; c++;
            }
            NPERM[n] = c;
        }
        dfl_raise(&PERM_DONE, 1);
    }
    dfl_unlock(&CLOCK_);
}
static void match(cdouble *nw, const cdouble *prev, int r)
{
    cdouble tmp[64];
    if (r <= 6) {
        double best = INFINITY; int bp = 0;
        for (int p = 0; p < NPERM[r]; p++) {
            double d = 0; for (int k = 0; k < r; k++) d += cabs(csub(nw[PERM[r][p][k]], prev[k]));
            if (d < best) { best = d; bp = p; }
        }
        for (int k = 0; k < r; k++) tmp[k] = nw[PERM[r][bp][k]];
        memcpy(nw, tmp, r * sizeof(cdouble));
        return;
    }
    int left[64], nl = r;
    for (int l = 0; l < r; l++) left[l] = l;
    for (int k = 0; k < r; k++) {
        int j = 0; double bd = INFINITY;
        for (int l = 0; l < nl; l++) { double d = cabs(csub(nw[left[l]], prev[k])); if (d < bd) { bd = d; j = l; } }
        tmp[k] = nw[left[j]];
        for (int l = j; l < nl - 1; l++) left[l] = left[l + 1];
        nl--;
    }
    memcpy(nw, tmp, r * sizeof(cdouble));
}

/* mgfparts at the points of a path, on the workers */
typedef struct { const det_tm *T; double c; const cdouble *t; const int *idx; cdouble *MU, *LD; det_fixt **FX; det_status st; } mp_ctx;
static void mp_body(int k, void *v)
{
    mp_ctx *o = v;
    if (det_failed(&o->st)) return;
    char buf[DET_WORK_STACK]; tw_t W;
    if (tw_init(&W, o->T, buf, sizeof buf)) { det_fail(&o->st, "out of memory"); return; }
    det_fixt *fx = NULL;
    if (o->FX && o->T->start == 1) { fx = det_fixt_alloc(o->T->r); o->FX[k] = fx; }
    cdouble ld;
    cdouble t = o->t[o->idx ? o->idx[k] : k];
    if (tw_parts(&W, o->c, t, &ld, o->MU + (size_t) k * o->T->r, fx)) det_fail(&o->st, "the eigenvalues of the reciprocal roots did not converge at t = %g%+gi", creal(t), cimag(t));
    o->LD[k] = ld;
    tw_free(&W);
}
static cdouble lr(cdouble ld, const cdouble *rts, int r, int rp)
{
    cdouble L = ld;
    for (int j = 0; j < rp; j++) L = cadd(L, clog(cinv(rts[j])));
    for (int j = rp; j < r; j++) L = cadd(L, clog(cneg(cinv(rts[j]))));
    return L;
}
static inline cdouble cont2pi(cdouble Lr, double target) { return cadd(Lr, CPX(0, 2 * M_PI * jround((target - cimag(Lr)) / (2 * M_PI)))); }

/* rootpath_sparse: the roots R (r x K) and log P (K) at the nodes tt[0], tt[sub], ..., the fixed start's data at the nodes
 * (FX, K entries, may be NULL), minpos and maxneg */
static int rootpath_sparse(const det_tm *Mo, double c, const cdouble *tt, int nt, int sub, cdouble **Rout, cdouble **lPout, det_fixt ***FXout,
                           double *minpos, double *maxneg, char *err, size_t errlen)
{
    perms_init();
    int r = Mo->r, rp = Mo->rp, K = (nt - 1) / sub + 1;
    int *idx = malloc(K * sizeof(int)); for (int k = 0; k < K; k++) idx[k] = k * sub;
    cdouble *MU = malloc((size_t) r * K * sizeof(cdouble)), *LD = malloc(K * sizeof(cdouble));
    det_fixt **FX = Mo->start == 1 ? calloc(K, sizeof(det_fixt *)) : NULL;
    mp_ctx g = {Mo, c, tt, idx, MU, LD, FX, {0, ""}};
    dfl_parfor(K, mp_body, &g);
    if (det_failed(&g.st)) {
        snprintf(err, errlen, "%s", g.st.msg);
        free(idx); free(MU); free(LD); if (FX) { for (int k = 0; k < K; k++) free(FX[k]); free(FX); }
        return 1;
    }
    cdouble *R = malloc((size_t) r * K * sizeof(cdouble)), *lP = malloc(K * sizeof(cdouble));
    /* the start: real roots, rp positive and rm negative */
    double mxi = 0, mxa = 0; int npos = 0, nneg = 0;
    double pos[64], neg[64];
    for (int k = 0; k < r; k++) {
        cdouble s1 = cinv(MU[k]); mxi = dmax(mxi, fabs(cimag(s1))); mxa = dmax(mxa, cabs(s1));
        if (creal(s1) > 0) pos[npos++] = creal(s1); else if (creal(s1) < 0) neg[nneg++] = creal(s1);
    }
    if (!(mxi < 1e-8 * mxa)) det_warn("rootpath: roots not real at the start");
    int rc = 0;
    if (npos != Mo->rp || nneg != Mo->rm) { snprintf(err, errlen, "rootpath: %d positive and %d negative roots at the start, inertia of A %d, %d", npos, nneg, Mo->rp, Mo->rm); rc = 1; }
    if (!rc) {
        for (int i = 1; i < npos; i++) { double v = pos[i]; int j = i - 1; while (j >= 0 && pos[j] > v) { pos[j + 1] = pos[j]; j--; } pos[j + 1] = v; }
        for (int i = 1; i < nneg; i++) { double v = neg[i]; int j = i - 1; while (j >= 0 && neg[j] > v) { neg[j + 1] = neg[j]; j--; } neg[j + 1] = v; }
        for (int k = 0; k < npos; k++) R[k] = CPX(pos[k], 0);
        for (int k = 0; k < nneg; k++) R[npos + k] = CPX(neg[k], 0);
        cdouble Lr1 = lr(LD[0], R, r, rp);
        double m = jround(cimag(Lr1) / (2 * M_PI));
        if (!(fabs(cimag(Lr1) - 2 * M_PI * m) < 1e-7)) det_warn("rootpath: D_V prod mu not positive at the start");
        cdouble L1 = CPX(creal(Lr1), 0);
        lP[0] = cscale(-0.5, L1);
        /* the points between the nodes evaluated so far (index j of tt): mu and log D_V */
        cdouble *spMU = NULL, *spLD = NULL; int *spJ = NULL, nsp = 0;
        int *flagged = malloc(K * sizeof(int)), nfl = 0;
        double mnp = 0, mxn = 0;
        char wbuf[DET_WORK_STACK]; tw_t W; tw_init(&W, Mo, wbuf, sizeof wbuf);
        cdouble nw[64], Rw[64], mu1[64];
        for (int pass = 0; pass < 2 && !rc; pass++) {
            int dry = pass == 0;
            cdouble Lprev = L1; double dprev = NAN;
            nfl = 0;
            mnp = INFINITY; for (int k = 0; k < rp; k++) mnp = dmin(mnp, creal(R[k]));
            mxn = -INFINITY; for (int k = rp; k < r; k++) mxn = dmax(mxn, creal(R[k]));
            for (int k = 1; k < K && !rc; k++) {
                const cdouble *Rp = R + (size_t) (k - 1) * r;
                double dpred = isnan(dprev) ? NAN : dprev * cabs(csub(tt[idx[k]], tt[idx[k - 1]])) / cabs(csub(tt[idx[k - 1]], tt[idx[k - 2]]));
                for (int i = 0; i < r; i++) nw[i] = cinv(MU[(size_t) k * r + i]);
                match(nw, Rp, r);
                cdouble Lr = lr(LD[k], nw, r, rp);
                cdouble Lc = cont2pi(Lr, cimag(Lprev) + (isnan(dpred) ? 0.0 : dpred));
                int safe = !isnan(dpred) && fabs(cimag(Lc) - cimag(Lprev) - dpred) <= M_PI / 4;
                if (safe) for (int i = 0; i < r; i++) {
                    double dmn = INFINITY;
                    for (int j = 0; j < r; j++) { double dj = cabs(csub(Rp[j], Rp[i])); if (!(j == i || dj <= 1e-6 * cabs(Rp[i]))) dmn = dmin(dmn, dj); }
                    if (!(cabs(csub(nw[i], Rp[i])) < 0.45 * dmn)) { safe = 0; break; }
                }
                if (!safe) {
                    flagged[nfl++] = k;
                    if (!dry) {
                        for (int i = 0; i < r; i++) Rw[i] = Rp[i];
                        cdouble Lw = Lprev;
                        for (int j = idx[k - 1] + 1; j <= idx[k]; j++) {
                            const cdouble *mu; cdouble ldj;
                            if (j < idx[k]) {
                                int q = -1; for (int l = 0; l < nsp; l++) if (spJ[l] == j) { q = l; break; }
                                if (q >= 0) { mu = spMU + (size_t) q * r; ldj = spLD[q]; }
                                else { if (tw_parts(&W, c, tt[j], &ldj, mu1, NULL)) { snprintf(err, errlen, "the eigenvalues of the reciprocal roots did not converge"); rc = 1; break; } mu = mu1; }
                            } else { mu = MU + (size_t) k * r; ldj = LD[k]; }
                            cdouble nn[64]; for (int i = 0; i < r; i++) nn[i] = cinv(mu[i]);
                            match(nn, Rw, r);
                            cdouble L2 = lr(ldj, nn, r, rp);
                            Lw = cont2pi(L2, cimag(Lw));
                            for (int i = 0; i < r; i++) Rw[i] = nn[i];
                            if (j < idx[k]) {
                                for (int i = 0; i < rp; i++) mnp = dmin(mnp, creal(Rw[i]));
                                for (int i = rp; i < r; i++) mxn = dmax(mxn, creal(Rw[i]));
                            }
                        }
                        for (int i = 0; i < r; i++) nw[i] = Rw[i];
                        Lc = Lw;
                    }
                }
                for (int i = 0; i < r; i++) R[(size_t) k * r + i] = nw[i];
                lP[k] = cscale(-0.5, Lc);
                dprev = cimag(Lc) - cimag(Lprev); Lprev = Lc;
                for (int i = 0; i < rp; i++) mnp = dmin(mnp, creal(nw[i]));
                for (int i = rp; i < r; i++) mxn = dmax(mxn, creal(nw[i]));
            }
            if (dry && !rc) {
                /* the points between the nodes of the flagged steps, on the workers */
                int npt = 0; for (int f = 0; f < nfl; f++) npt += idx[flagged[f]] - idx[flagged[f] - 1] - 1;
                if (npt > 0) {
                    spJ = malloc(npt * sizeof(int)); spMU = malloc((size_t) npt * r * sizeof(cdouble)); spLD = malloc(npt * sizeof(cdouble));
                    for (int f = 0; f < nfl; f++) for (int j = idx[flagged[f] - 1] + 1; j < idx[flagged[f]]; j++) spJ[nsp++] = j;
                    mp_ctx g2 = {Mo, c, tt, spJ, spMU, spLD, NULL, {0, ""}};
                    dfl_parfor(nsp, mp_body, &g2);
                    if (det_failed(&g2.st)) { snprintf(err, errlen, "%s", g2.st.msg); rc = 1; }
                }
            }
        }
        tw_free(&W);
        free(spJ); free(spMU); free(spLD); free(flagged);
        *minpos = mnp; *maxneg = Mo->rm == 0 ? -INFINITY : mxn;
    }
    free(idx); free(MU); free(LD);
    if (rc) { free(R); free(lP); if (FX) { for (int k = 0; k < K; k++) free(FX[k]); free(FX); } return 1; }
    *Rout = R; *lPout = lP; *FXout = FX;
    return 0;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* the most nodes of an outer hyperbola (PATH_MAXNODES of DFDet.jl): the default rules need at most some 5500 (the 88-degree
 * hyperbola), 11000 in the finer variant of the checked computation; a factor hfac of the step that is not positive or far
 * below one is refused (1 and the message in err) */
#define DET_PATH_MAXNODES 100000
static int hyperbola(double ts, double phi, double hfac, double rmax, double tau, double *a, double *b, double *h, int *K, char *err, size_t errlen)
{
    double y = dmin(0.5, 0.9 * (M_PI / 2 - phi));
    *b = 0.9 * dmin(tau, ts - tau) / sin(y); *a = *b / tan(phi);
    *h = hfac * 2 * M_PI * y / (37 + 37 * tan(phi) * y);
    double Kf = asinh(rmax / hypot(*a, *b)) / *h;
    if (!(*h > 0 && Kf <= DET_PATH_MAXNODES)) {
        snprintf(err, errlen, "the outer contour would need %.3g nodes (hfac = %g, the angle %.3g degrees), more than %d: hfac must be a positive factor of order one", Kf, hfac, phi * 180 / M_PI, DET_PATH_MAXNODES);
        *K = 0; return 1;
    }
    *K = (int) ceil(Kf);
    return 0;
}
static const double PHI_FIXED[15] = {45, 50, 55, 60, 65, 70, 75, 78, 80, 82, 84, 85, 86, 87, 88};
typedef struct { const det_tm *Mo; double c, tau, a, b, h, g2; int k0, k1; volatile int bad; det_status st; } fp_ctx;
static void fp_body(int k, void *v)
{
    fp_ctx *o = v;
    if (dfl_flag(&o->bad) || det_failed(&o->st)) return;
    k += o->k0;
    char buf[DET_WORK_STACK]; tw_t W;
    if (tw_init(&W, o->Mo, buf, sizeof buf)) { det_fail(&o->st, "out of memory"); return; }
    det_fixt *fx = o->Mo->start == 1 ? det_fixt_alloc(o->Mo->r) : NULL;
    cdouble t = CPX(o->tau + o->a * (cosh(k * o->h) - 1), o->b * sinh(k * o->h)), dt = CPX(o->a * sinh(k * o->h), o->b * cosh(k * o->h)), ld, mu[64];
    if (tw_parts(&W, o->c, t, &ld, mu, fx)) det_fail(&o->st, "the eigenvalues of the reciprocal roots did not converge");
    double val = exp(-creal(ld) / 2 + (fx ? o->g2 * creal(fx->cf) : 0.0)) * cabs(cdiv(dt, t)) * o->h / M_PI;
    if (!(isfinite(val) && val <= 2)) dfl_raise(&o->bad, 1);
    free(fx); tw_free(&W);
}
/* the asymptotic angle with a fixed start (and below c = -60): the smallest angle of PHI_FIXED at which every term
 * |M_V(t_k) e^{g0^2 cf(t_k)} t'(u_k)/t_k| h/pi is at most 2 (fixed_phi) */
static int fixed_phi(const det_tm *Mo, double c, double ts, double tau, double hfac, double rmax, double *phiout, char *err, size_t errlen)
{
    int nth = dfl_nworkers();
    for (int i = 0; i < 15; i++) {
        double phi = PHI_FIXED[i] * M_PI / 180, a, b, h; int K;
        if (hyperbola(ts, phi, hfac, rmax, tau, &a, &b, &h, &K, err, errlen)) return 1;
        int ok = 1, k0 = 0, B = 16 * nth;
        while (ok && k0 <= K) {
            int k1 = imin(K, k0 + B - 1);
            fp_ctx g = {Mo, c, tau, a, b, h, Mo->g0 * Mo->g0, k0, k1, 0, {0, ""}};
            dfl_parfor(k1 - k0 + 1, fp_body, &g);
            if (det_failed(&g.st)) { snprintf(err, errlen, "%s", g.st.msg); return 1; }
            ok = !g.bad; k0 = k1 + 1;
        }
        if (ok) { *phiout = phi; return 0; }
    }
    *phiout = PHI_FIXED[14] * M_PI / 180;
    return 0;
}

static det_path *path_alloc(int K, int r)
{
    det_path *CP = calloc(1, sizeof *CP);
    CP->K = K; CP->r = r;
    CP->t = malloc(K * sizeof(cdouble)); CP->dt = malloc(K * sizeof(cdouble)); CP->lP = malloc(K * sizeof(cdouble));
    CP->wt = malloc(K * sizeof(double));
    CP->refs = 1;
    return CP;
}
/* linecpath: the vertical line t = tau + i w, Gauss-Legendre panels of nq nodes at cuts (NULL: the first of length
 * min(tau, 1)/4, doubling up to rmax), the roots continued on sub points between nodes */
static det_path *linecpath(det_model_ref *mr, const det_tm *Mo, double c, double ts, double tau, double rmax, int nq, const double *cuts0, int ncuts0,
                           char *err, size_t errlen)
{
    const int sub = 8;
    const double *w, *z = det_gl(nq, &w);
    dvec cuts = {0};
    if (!cuts0) {
        dvec_push(&cuts, 0.0); double hh = dmin(tau, 1.0) / 4;
        while (cuts.v[cuts.n - 1] < rmax) { dvec_push(&cuts, cuts.v[cuts.n - 1] + hh); hh *= 2; }
    } else for (int i = 0; i < ncuts0; i++) dvec_push(&cuts, cuts0[i]);
    int npan = cuts.n - 1, nn = npan * nq;
    double *ws = malloc(nn * sizeof(double)), *wq = malloc(nn * sizeof(double));
    for (int k = 0; k < npan; k++) for (int q = 0; q < nq; q++) {
        ws[k * nq + q] = cuts.v[k] + (cuts.v[k + 1] - cuts.v[k]) * z[q]; wq[k * nq + q] = (cuts.v[k + 1] - cuts.v[k]) * w[q] / M_PI;
    }
    int nt = 1 + nn * sub;
    cdouble *tt = malloc(nt * sizeof(cdouble));
    tt[0] = CPX(tau, 0.0);
    double prev = 0; int j = 1;
    for (int k = 0; k < nn; k++) {
        for (int l = 1; l <= sub - 1; l++) tt[j++] = CPX(tau, prev + (ws[k] - prev) * l / sub);
        tt[j++] = CPX(tau, ws[k]); prev = ws[k];
    }
    cdouble *R, *lP; det_fixt **FX; double mnp, mxn;
    if (rootpath_sparse(Mo, c, tt, nt, sub, &R, &lP, &FX, &mnp, &mxn, err, errlen)) { free(ws); free(wq); free(tt); dvec_free(&cuts); return NULL; }
    det_path *CP = path_alloc(nn, Mo->r);
    CP->c = c; CP->tau = tau; CP->tstar = ts; CP->a = 0; CP->b = 1; CP->h = NAN; CP->phi = M_PI / 2;
    int r = Mo->r;
    CP->R = malloc((size_t) r * imax(nn, 1) * sizeof(cdouble));
    for (int k = 0; k < nn; k++) {
        CP->t[k] = tt[(k + 1) * sub]; CP->dt[k] = CPX(0, 1); CP->wt[k] = wq[k];
        memcpy(CP->R + (size_t) k * r, R + (size_t) (k + 1) * r, r * sizeof(cdouble)); CP->lP[k] = lP[k + 1];
    }
    if (FX) { CP->fx = calloc(nn, sizeof(det_fixt *)); for (int k = 0; k < nn; k++) CP->fx[k] = FX[k + 1]; free(FX[0]); free(FX); }
    CP->minpos = mnp; CP->maxneg = mxn;
    CP->line = 1; CP->nq = nq; CP->npan = npan; CP->cuts = cuts.v; CP->refined = cuts0 != NULL;
    CP->mref = mr; CP->Mo = &mr->Mo;
    dfl_lock(&CLOCK_); mr->refs++; dfl_unlock(&CLOCK_);
    free(ws); free(wq); free(tt); free(R); free(lP);
    return CP;
}

/* the asymptotic angle at which the outer hyperbola starts (start_phi): 45 degrees for the engine's designs; the volatility
 * model starts steeper (DET_VOL_PHI, dfl_det_int.h) */
static double start_phi(const det_tm *Mo) { return Mo->vm ? DET_VOL_PHI : M_PI / 4; }
/* cpath: the hyperbola of the transform model at c (phi NaN: start_phi, or with a fixed start and below c = -60 the larger
 * of fixed_phi and start_phi, steepened while a root group leaves its side of the imaginary axis, the vertical line beyond
 * 88 degrees); mr the inner model of the path.  (The steepening for the negative group too: the volatility transform with
 * an intercept and the standard deviation rising fivefold at a tenth of the sample has its negative root at Re s = +0.22
 * on the 45-degree hyperbola; the engine's designs keep that group left of the origin, where the condition changes
 * nothing.) */
static det_path *cpath(det_model_ref *mr, const det_tm *Mo, double c, double phi, double hfac, double tau0, char *err, size_t errlen)
{
    const int sub = 8;
    double rmax = det_default_rmax(c), ts;
    if (tm_tstar(Mo, c, &ts, err, errlen)) return NULL;
    double tau = isnan(tau0) ? dmin(1.0, ts / 2) : tau0;
    int autophi = isnan(phi);
    if (autophi) {
        /* (fixed_phi starts at 45 degrees: the larger of the two is fixed_phi itself for the engine's designs) */
        if (Mo->start == 1 || c < DET_FAR_CMIN) { if (fixed_phi(Mo, c, ts, tau, hfac, rmax, &phi, err, errlen)) return NULL; phi = dmax(phi, start_phi(Mo)); }
        else phi = start_phi(Mo);
    }
    double a, b, h, mnp, mxn; int K;
    cdouble *R = NULL, *lP = NULL; det_fixt **FX = NULL; cdouble *tt = NULL; int nt = 0;
    for (;;) {
        if (hyperbola(ts, phi, hfac, rmax, tau, &a, &b, &h, &K, err, errlen)) { free(R); free(lP); free(tt); return NULL; }
        nt = sub * K + 1;
        tt = malloc(nt * sizeof(cdouble));
        for (int k = 0; k < nt; k++) { double u = k * h / sub; tt[k] = CPX(tau + a * (cosh(u) - 1), b * sinh(u)); }
        int rc = rootpath_sparse(Mo, c, tt, nt, sub, &R, &lP, &FX, &mnp, &mxn, err, errlen);
        free(tt); tt = NULL;
        if (rc) return NULL;
        if (!(autophi && (mnp <= 0 || mxn >= 0) && phi < 88 * M_PI / 180)) break;
        free(R); free(lP); R = lP = NULL;
        if (FX) { for (int k = 0; k <= K; k++) free(FX[k]); free(FX); FX = NULL; }
        phi = dmin(phi + 5 * M_PI / 180, 88 * M_PI / 180);
    }
    if (autophi && (mnp <= 0 || mxn >= 0)) {
        free(R); free(lP); if (FX) { for (int k = 0; k <= K; k++) free(FX[k]); free(FX); }
        return linecpath(mr, Mo, c, ts, tau, rmax, 24, NULL, 0, err, errlen);
    }
    det_path *CP = path_alloc(K + 1, Mo->r);
    CP->c = c; CP->tau = tau; CP->tstar = ts; CP->a = a; CP->b = b; CP->h = h; CP->phi = phi;
    for (int k = 0; k <= K; k++) {
        CP->t[k] = CPX(tau + a * (cosh(k * h) - 1), b * sinh(k * h));
        CP->dt[k] = CPX(a * sinh(k * h), b * cosh(k * h));
        CP->wt[k] = h / M_PI;
    }
    CP->wt[0] /= 2;
    free(CP->lP);                                   /* (path_alloc's buffer: rootpath_sparse has made its own) */
    CP->R = R; CP->lP = lP; CP->fx = FX; CP->minpos = mnp; CP->maxneg = mxn;
    CP->mref = mr; CP->Mo = &mr->Mo;
    dfl_lock(&CLOCK_); mr->refs++; dfl_unlock(&CLOCK_);
    return CP;
}

/* the classical cases at the unit root, whose paths are tables (table_case): p in -1, 0, 1, or -2 */
static int table_case(const det_prep *P, const det_model *Mo, double c)
{
    if (!(c == 0 && Mo->start == 0 && isnan(P->cbar))) return -2;
    if (P->first || P->loc || P->np != 1) return -2;
    for (int p = -1; p <= 1; p++) {
        int K = p + 1, deg = p > 0 ? p : 0;
        if (P->Kd != K || P->deg != deg) continue;
        int ok = 1;
        for (int i = 0; i < K && ok; i++) for (int k = 0; k <= deg; k++) if (P->C[i * (deg + 1) + k] != (k == i ? 1.0 : 0.0)) { ok = 0; break; }
        if (ok) return p;
    }
    return -2;
}
static det_path *table_path(det_model_ref *mr, int p)
{
    const det_path_table *T = &DET_PATH_TABLES[p + 1];
    if (T->r != mr->Mo.r || T->rp != mr->Mo.rp) return NULL;
    det_path *CP = path_alloc(T->K, T->r);
    CP->c = T->sc[0]; CP->tau = T->sc[1]; CP->tstar = T->sc[2]; CP->a = T->sc[3]; CP->b = T->sc[4]; CP->h = T->sc[5]; CP->phi = T->sc[6];
    CP->minpos = T->sc[7]; CP->maxneg = T->sc[8];
    if (CP->maxneg <= -1e300) CP->maxneg = -INFINITY;      /* (the tables store an infinite scalar as +-1e308) */
    if (CP->minpos >= 1e300) CP->minpos = INFINITY;
    CP->R = malloc((size_t) T->K * T->r * sizeof(cdouble));
    for (int k = 0; k < T->K; k++) {
        CP->t[k] = CPX(T->t[2 * k], T->t[2 * k + 1]); CP->dt[k] = CPX(T->dt[2 * k], T->dt[2 * k + 1]);
        CP->lP[k] = CPX(T->lP[2 * k], T->lP[2 * k + 1]); CP->wt[k] = T->wt[k];
    }
    for (int i = 0; i < T->K * T->r; i++) CP->R[i] = CPX(T->R[2 * i], T->R[2 * i + 1]);
    CP->mref = mr; CP->Mo = &mr->Mo;
    dfl_lock(&CLOCK_); mr->refs++; dfl_unlock(&CLOCK_);
    return CP;
}

int DET_USE_TABLES = 1;
/* an outer path of a prepared design that is not in the cache (the LM statistic), not cached: the caller keeps its own
 * reference to P */
det_path *det_path_prep(det_prep *P, int start, double g0, double c, char *err, size_t errlen)
{
    dfl_lock(&CLOCK_); prep_ref(P); dfl_unlock(&CLOCK_);
    det_model_ref *mr = mref_new(P, start, g0, err, errlen);
    if (!mr) { det_prep_release(P); return NULL; }
    det_tm T = tm_of_model(&mr->Mo);
    det_path *CP = cpath(mr, &T, c, NAN, 1.0, NAN, err, errlen);
    dfl_lock(&CLOCK_); mref_unref_locked(mr); dfl_unlock(&CLOCK_);
    return CP;
}
/* the path of the law of V alone (v_own) for a prepared design that is not in the cache (the LM statistic): the path of
 * det_path_prep, except where that is the vertical line (above the unit root) the hyperbola of V alone, at pi/4 (or the
 * angle of fixed_phi with a fixed start and below c = -60), not cached.  On the line P(V <= y) of the LM statistic was off
 * by 6e-3 at c = 5 with a linear trend (lmpath of DFDet_paper2.jl) */
det_path *det_v_path_prep(det_prep *P, int start, double g0, double c, char *err, size_t errlen)
{
    dfl_lock(&CLOCK_); prep_ref(P); dfl_unlock(&CLOCK_);
    det_model_ref *mr = mref_new(P, start, g0, err, errlen);
    if (!mr) { det_prep_release(P); return NULL; }
    det_tm T = tm_of_model(&mr->Mo);
    det_path *CP = cpath(mr, &T, c, NAN, 1.0, NAN, err, errlen);
    if (CP && isnan(CP->h)) {
        double ph = M_PI / 4; int rc = 0;
        if (T.start == 1 || c < DET_FAR_CMIN) rc = fixed_phi(&T, c, CP->tstar, CP->tau, 1.0, det_default_rmax(c), &ph, err, errlen);
        det_path_release(CP);
        CP = rc ? NULL : cpath(mr, &T, c, ph, 1.0, NAN, err, errlen);
    }
    dfl_lock(&CLOCK_); mref_unref_locked(mr); dfl_unlock(&CLOCK_);
    return CP;
}
det_path *det_path_cached(const dfl_design *D, double cbar, int start, double g0, double c, double phi, double hfac, char *err, size_t errlen)
{
    if (start == 2 && !(c < 0)) { snprintf(err, errlen, "the stationary start needs c < 0"); return NULL; }
    if (start == 1 && g0 == 0) start = 0;
    if (start != 1) g0 = 0;
    unsigned long long key = det_design_key(D, cbar);
    double phik = isnan(phi) ? -1.0 : phi;
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NPATHC; i++) {
        path_entry *e = &PATHC[i];
        if (e->key == key && e->start == start && e->g0 == g0 && e->c == c && e->phi == phik && e->hfac == hfac) { e->CP->refs++; det_path *CP = e->CP; dfl_unlock(&CLOCK_); return CP; }
    }
    dfl_unlock(&CLOCK_);
    det_prep *P = det_prep_cached(D, cbar, err, errlen);
    if (!P) return NULL;
    det_model_ref *mr = mref_new(P, start, g0, err, errlen);
    if (!mr) { det_prep_release(P); return NULL; }
    det_path *CP = NULL;
    int tp = isnan(phi) && hfac == 1 ? table_case(P, &mr->Mo, c) : -2;
    if (tp >= -1 && DET_USE_TABLES) CP = table_path(mr, tp);
    det_tm T = tm_of_model(&mr->Mo);
    if (!CP) CP = cpath(mr, &T, c, phi, hfac, NAN, err, errlen);
    dfl_lock(&CLOCK_);
    mref_unref_locked(mr);              /* (the path holds its own reference) */
    if (CP) {
        int dup = -1;
        for (int i = 0; i < NPATHC; i++) { path_entry *e = &PATHC[i]; if (e->key == key && e->start == start && e->g0 == g0 && e->c == c && e->phi == phik && e->hfac == hfac) dup = i; }
        if (dup >= 0) { if (--CP->refs == 0) path_free_locked(CP); CP = PATHC[dup].CP; CP->refs++; }
        else {
            if (NPATHC == DET_CACHE_MAX) { if (--PATHC[0].CP->refs == 0) path_free_locked(PATHC[0].CP); memmove(PATHC, PATHC + 1, (NPATHC - 1) * sizeof(path_entry)); NPATHC--; }
            path_entry e = {key, start, g0, c, phik, hfac, CP};
            PATHC[NPATHC++] = e;
            CP->refs++;                 /* the cache's */
        }
    }
    dfl_unlock(&CLOCK_);
    return CP;
}

/* a key for the contents of a path (the line cache) */
static unsigned long long path_pkey(const det_path *CP)
{
    unsigned long long h = 1469598103934665603ULL;
    const unsigned char *b = (const unsigned char *) CP->t;
    for (size_t i = 0; i < (size_t) CP->K * sizeof(cdouble); i++) { h ^= b[i]; h *= 1099511628211ULL; }
    double s[3] = {CP->c, CP->Mo->g0, (double) CP->Mo->start};
    b = (const unsigned char *) s; for (size_t i = 0; i < sizeof s; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    unsigned long long k = CP->Mo->P->key; b = (const unsigned char *) &k; for (int i = 0; i < 8; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}
/* line_refine: the panels of the line cut to the oscillation of the outer integrand at |x| <= xmax (amax: the constants of
 * the kernels, the first the shift a of the model; c0s: the local null values c0 != 0 of the kernels with a slope x) */
static det_path *line_refine(det_path *CP, double xmax, int na, const double *amax, int nc0, const double *c0s, char *err, size_t errlen)
{
    double amx = -INFINITY; for (int i = 0; i < na; i++) amx = dmax(amx, amax[i]);
    if (!(isnan(CP->h) && (xmax > 0 || amx > CP->Mo->a)) || !CP->line || CP->refined) { path_ref(CP); return CP; }
    int nq = CP->nq, np = CP->npan, r = CP->r;
    double tau = CP->tau;
    dvec nc = {0}; dvec_push(&nc, 0.0); int changed = 0;
    for (int k = 0; k < np; k++) {
        double a = CP->cuts[k], b = CP->cuts[k + 1], Om = 0;
        int js[2] = {k * nq, k * nq + nq - 1};
        for (int jj = 0; jj < 2; jj++) {
            int j = js[jj]; double wj = cimag(CP->t[j]);
            if (!(wj > 0)) continue;
            const cdouble *Rj = CP->R + (size_t) j * r;
            double lmv = creal(det_logMtilde(Rj, r, CP->Mo->rp, CP->lP[j], DZERO));
            for (int i = 0; i < r; i++) for (int l = 0; l < na; l++) {
                double am = amax[l], kap = fabs(cimag(Rj[i])) / wj, ar = fabs(creal(Rj[i]));
                double nu = 40 + lmv - ar * am, de = tau * kap * kap / 4 + ar * kap / 2;
                if (!(nu > 0)) continue;
                double xu = de > 0 ? dmin(xmax, sqrt(nu / de)) : xmax;
                Om = dmax(Om, kap * kap * xu * xu / 4 + kap * am);
            }
            /* a local null value c0 != 0: X(v) = c0 v^2 + x v + a, the exponent -alpha v^2 - s_k x v - s_k a with
             * alpha = t + c0 s_k has the stationary value phi_s = (s_k x)^2/(4 alpha) - s_k a, which changes with w at the
             * rate Re dphi_s/dt (s_k' = Im s_k/w the drift of the root along the line, as above).  For c0 near c in case DK,
             * alpha ~ t (1 - c0/c) and the rate is that of c0 = 0 times 1/|1 - c0/c| (at c = 10, c0 = 9 the panels cut to
             * the rate of c0 = 0 left the distribution function off by 1.1e-3 at x = 1000 and 3.8e-3 at x = 3000).  The
             * largest |x| <= xmax at which the term is not negligible from log|M_V| + Re phi_s; the cut is to the larger of
             * this rate and that of c0 = 0 (line_refine of DFDet.jl).  Only c0 > 0: with c0 < 0, alpha ~ t (1 + |c0|/c) and
             * the rate is below that of c0 = 0, which the cut above covers (for c0 < 0 the stationary values at the roots of a
             * fixed start gave rates far above the oscillation: 1e6 nodes in case DU at c = 10, g0 = 1, c0 = -2, x = 132) */
            for (int ic = 0; ic < nc0; ic++) {
                double c0 = c0s[ic];
                if (!(c0 > 0) || !(xmax > 0)) continue;
                for (int i = 0; i < r; i++) for (int l = 0; l < na; l++) {
                    cdouble rr = Rj[i]; double am = amax[l], rp = cimag(rr) / wj;
                    cdouble al = cadd(CP->t[j], cscale(c0, rr));
                    double L0 = 40 + lmv - creal(rr) * am;
                    if (!(L0 > 0)) continue;
                    cdouble r2 = cmul(rr, rr);
                    double Q = creal(cdiv(r2, cscale(4, al)));
                    double xu = Q < 0 ? dmin(xmax, sqrt(L0 / -Q)) : xmax;
                    /* xu^2 (2 r r' alpha - r^2 (1 + c0 r'))/(4 alpha^2) */
                    cdouble num = csub(cscale(2 * rp, cmul(rr, al)), cscale(1 + c0 * rp, r2));
                    cdouble d = cdiv(num, cscale(4, cmul(al, al)));
                    Om = dmax(Om, fabs(xu * xu * creal(d)) + fabs(rp) * am);
                }
            }
        }
        int m = imax(1, (int) ceil(dmin((b - a) * Om / 30, 1e6)));
        if (m > 1) changed = 1;
        for (int i = 1; i <= m; i++) dvec_push(&nc, a + (b - a) * i / m);
    }
    if (!changed) { dvec_free(&nc); path_ref(CP); return CP; }
    long nn = (long) (nc.n - 1) * nq;
    if (nn > 400000) { snprintf(err, errlen, "line_refine: the line would need %ld nodes for |x| <= %g at c = %g, more than 400000 (the oscillation of the outer integrand grows with x; at c = 10 the bulk needs about 60000)", nn, xmax, CP->c); dvec_free(&nc); return NULL; }
    if (nc.n > 4000) det_warn("line_refine: the line needs %d panels for |x| <= %g at c = %g (the oscillation of the outer integrand grows with x); this is slow", nc.n - 1, xmax, CP->c);
    det_tm T = tm_of_model(CP->Mo);
    det_path *CPr = linecpath(CP->mref, &T, CP->c, CP->tstar, tau, 1e5, nq, nc.v, nc.n, err, errlen);
    dvec_free(&nc);
    return CPr;
}
static int cmp_dbl(const void *a, const void *b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }
det_path *det_line_refined(det_path *CP, int nx, const double *xs, int na, const double *amax, int nc0, const double *c0s, char *err, size_t errlen)
{
    if (!isnan(CP->h) || CP->vm) { path_ref(CP); return CP; }      /* (the volatility paths are not refined, as in Julia) */
    double xm = 0; int any = 0;
    for (int i = 0; i < nx; i++) if (isfinite(xs[i])) { xm = any ? dmax(xm, fabs(xs[i])) : fabs(xs[i]); any = 1; }
    double xb = xm > 0 ? pow(2.0, ceil(log2(xm))) : 0.0;
    double ab[9]; int nab = 0;
    for (int i = 0; i < na; i++) if (isfinite(amax[i]) && amax[i] > CP->Mo->a) {
        double v = pow(2.0, ceil(log2(amax[i]))); int dup = 0;
        for (int l = 0; l < nab; l++) if (ab[l] == v) dup = 1;
        if (!dup && nab < 8) ab[nab++] = v;
    }
    qsort(ab, nab, sizeof(double), cmp_dbl);
    if (!(xb > 0 || nab > 0)) { path_ref(CP); return CP; }
    /* the local null values c0 > 0 (at most 8, sorted; they matter only with a slope, xb > 0) */
    double cz[8]; int ncz = 0;
    for (int i = 0; xb > 0 && i < nc0; i++) if (c0s[i] > 0 && isfinite(c0s[i])) {
        int dup = 0;
        for (int l = 0; l < ncz; l++) if (cz[l] == c0s[i]) dup = 1;
        if (!dup && ncz < 8) cz[ncz++] = c0s[i];
    }
    qsort(cz, ncz, sizeof(double), cmp_dbl);
    unsigned long long pk = path_pkey(CP);
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NLINEC; i++) {
        line_entry *e = &LINEC[i];
        if (e->pkey == pk && e->xb == xb && e->nab == nab && !memcmp(e->ab, ab, nab * sizeof(double)) &&
            e->nc0 == ncz && !memcmp(e->c0, cz, ncz * sizeof(double))) { e->CP->refs++; det_path *r = e->CP; dfl_unlock(&CLOCK_); return r; }
    }
    dfl_unlock(&CLOCK_);
    double am[9]; am[0] = CP->Mo->a; for (int l = 0; l < nab; l++) am[l + 1] = ab[l];
    det_path *CPr = line_refine(CP, xb, nab + 1, am, ncz, cz, err, errlen);
    if (!CPr) return NULL;
    dfl_lock(&CLOCK_);
    if (NLINEC == DET_CACHE_MAX) { if (--LINEC[0].CP->refs == 0) path_free_locked(LINEC[0].CP); memmove(LINEC, LINEC + 1, (NLINEC - 1) * sizeof(line_entry)); NLINEC--; }
    line_entry e; e.pkey = pk; e.xb = xb; e.nab = nab; memcpy(e.ab, ab, sizeof ab); e.nc0 = ncz; memcpy(e.c0, cz, sizeof cz); e.CP = CPr;
    LINEC[NLINEC++] = e; CPr->refs++;
    dfl_unlock(&CLOCK_);
    return CPr;
}

/* the outer contour of a variant rule of the checked computation (variant_path) */
det_path *det_variant_path(det_path *CP, int level, char *err, size_t errlen)
{
    det_model_ref *mr = CP->mref;
    if (CP->phi == M_PI / 2 && isnan(CP->h)) {
        det_tm T = CP->vm ? tm_of_vol(CP->vm) : tm_of_model(CP->Mo);
        det_path *L = linecpath(mr, &T, CP->c, CP->tstar, CP->tau, 1e5, level == 2 ? 48 : 32, NULL, 0, err, errlen);
        if (L && CP->vm) { dfl_lock(&CLOCK_); L->vm = CP->vm; CP->vm->refs++; dfl_unlock(&CLOCK_); }
        return L;
    }
    /* (the variant hyperbolas are cached as in Julia: cpath_cached with an angle and a step factor; vol_variant for the
     * volatility model) */
    double phi = level == 1 ? dmin(CP->phi + 7.5 * M_PI / 180, 88 * M_PI / 180) : CP->phi, hfac = level == 1 ? 0.8 : level == 0 ? 0.8 : 0.5;
    if (CP->vm) return det_vol_path(CP->vm, phi, hfac, err, errlen);
    const det_prep *P = CP->Mo->P;
    dfl_design D = {P->Kd, P->np, P->deg, P->br, P->C, P->loc, P->first};
    return det_path_cached(&D, P->cbar, CP->Mo->start, CP->Mo->g0, CP->c, phi, hfac, err, errlen);
}

/* the outer contour of the law of V alone: the design's path, except where that is the vertical line (v_path) */
det_path *det_v_path(const dfl_design *D, double cbar, int start, double g0, double c, double phi, double hfac, char *err, size_t errlen)
{
    det_path *CP = det_path_cached(D, cbar, start, g0, c, phi, hfac, err, errlen);
    if (!CP) return NULL;
    if (!(isnan(phi) && isnan(CP->h))) return CP;
    det_tm T = tm_of_model(CP->Mo);
    double ph = M_PI / 4;
    if (T.start == 1 || c < DET_FAR_CMIN) { if (fixed_phi(&T, c, CP->tstar, CP->tau, hfac, det_default_rmax(c), &ph, err, errlen)) { det_path_release(CP); return NULL; } }
    int st = T.start; double gg = T.g0;
    det_path_release(CP);
    return det_path_cached(D, cbar, st, gg, c, ph, hfac, err, errlen);
}

/* =====================================================================================================================
 * The volatility and persistence regimes (src/DFDet_vol.jl): the model of a design with the regimes (vol_model: with
 * least squares or GLS detrending, the one-step regression or the statistic that detrends first, any start),
 * and the model by two sweeps of the same statistic (step_model of src/DFDet_step.jl, whose transform is dfl_det_step.c),
 * cached together, and their outer contours (vol_path, keyed by the model, which holds the design, cbar, the start, v0 and
 * its kind), cached
 * ===================================================================================================================== */
typedef struct { unsigned long long key; det_vmodel *VM; } vol_entry;
static vol_entry VOLC[DET_CACHE_MAX]; static int NVOLC = 0;
typedef struct { unsigned long long key; double phi, hfac; det_path *CP; } vpath_entry;
static vpath_entry VPATHC[DET_CACHE_MAX]; static int NVPATHC = 0;
static void vol_free_locked(det_vmodel *VM)
{
    if (VM->mr) mref_unref_locked(VM->mr);
    free(VM->lam); free(VM->om); free(VM->cr); free(VM->L); free(VM->om2); free(VM->c); free(VM->bpos);
    free(VM->yb); free(VM->bq); free(VM->A); free(VM->B); free(VM->Lx); free(VM->Dv); free(VM->pc); free(VM->jidx); free(VM->r0);
    free(VM);
}
static void vol_unref_locked(det_vmodel *VM) { if (VM && --VM->refs == 0) vol_free_locked(VM); }
void det_vol_release(det_vmodel *VM) { if (!VM) return; dfl_lock(&CLOCK_); vol_unref_locked(VM); dfl_unlock(&CLOCK_); }
static void vol_empty_locked(void)
{
    for (int i = 0; i < NVPATHC; i++) if (--VPATHC[i].CP->refs == 0) path_free_locked(VPATHC[i].CP);
    for (int i = 0; i < NVOLC; i++) vol_unref_locked(VOLC[i].VM);
    NVPATHC = NVOLC = 0;
}
/* the Taylor coefficients at s of the columns of C ((D + 1) x K) */
static void taylor_cols(double *a, const double *C, int D, int K, double s)
{
    memcpy(a, C, (size_t) (D + 1) * K * sizeof(double));
    for (int i = 0; i < K; i++) { double *ai = a + (size_t) i * (D + 1); for (int k = 0; k < D; k++) for (int j = D - 1; j >= k; j--) ai[j] += s * ai[j + 1]; }
}
static int dsort_cmp(const void *a, const void *b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }
/* the design D with its pieces split at the points lam (a point within 1e-12 of a piece boundary is that boundary); a piece
 * keeps the coefficients of the piece that contains its midpoint, shifted to its left end when they are local (vol_refine) */
static int vol_refine(const dfl_design *D, int nl, const double *lam, dfl_design *out)
{
    double *br = malloc((D->np + 1 + nl) * sizeof(double));
    if (!br) return 1;
    int nb = D->np + 1;
    memcpy(br, D->br, nb * sizeof(double));
    for (int i = 0; i < nl; i++) {
        int dup = 0;
        for (int j = 0; j < nb; j++) if (fabs(br[j] - lam[i]) < 1e-12) { dup = 1; break; }
        if (!dup) br[nb++] = lam[i];
    }
    qsort(br, nb, sizeof(double), dsort_cmp);
    int np = nb - 1, d1 = D->deg + 1, K = D->K;
    out->K = K; out->np = np; out->deg = D->deg; out->loc = D->loc; out->first = D->first; out->br = br;
    out->C = malloc(((size_t) np * d1 * K + 1) * sizeof(double));
    if (!out->C) { free(br); return 1; }
    for (int j = 0; j < np; j++) {
        double mid = (br[j] + br[j + 1]) / 2;
        int jo = 0; while (jo < D->np - 1 && mid > D->br[jo + 1]) jo++;
        const double *Cj = D->C + (size_t) jo * d1 * K;
        if (D->loc) taylor_cols(out->C + (size_t) j * d1 * K, Cj, D->deg, K, br[j] - D->br[jo]);
        else memcpy(out->C + (size_t) j * d1 * K, Cj, (size_t) d1 * K * sizeof(double));
    }
    return 0;
}
/* the key of the model: the design (with D->first) and the regimes, the c of the regimes, the start, cbar and v0 */
static unsigned long long vol_key(const dfl_design *D, int nreg, const double *lam, const double *om, const double *cr, int start, double gls, double v0)
{
    unsigned long long h = det_design_key(D, gls);
#define MIX(p, n) do { const unsigned char *b_ = (const unsigned char *) (p); for (size_t i_ = 0; i_ < (n); i_++) { h ^= b_[i_]; h *= 1099511628211ULL; } } while (0)
    MIX(&nreg, sizeof nreg);
    h = det_hashd(det_hashd(det_hashd(h, lam, nreg + 1), om, nreg), cr, nreg);
    if (start != 0) {
        /* (the zero start keeps the key of before; a normal start mixes in its code and v0, NaN by one bit pattern) */
        unsigned long long vb; memcpy(&vb, &v0, 8); if (isnan(v0)) vb = 0x7ff8000000000000ULL;
        MIX(&start, sizeof start); MIX(&vb, 8);
    }
#undef MIX
    return h;
}
/* vol_model: the design refined at the regime boundaries, its prepared design by least squares or GLS detrending
 * (prep_cached(D, gls)) and the engine's model of it with the start, the pieces, the extended vector ell, and with a normal
 * start J(0) as the last functional with the matrices of the engine's stationary start */
det_vmodel *det_vol_model(const dfl_design *D, const dfl_vol *v, const double *cr, int start, double g0, double gls, double v0, char *err, size_t errlen)
{
    if (start == 1 && g0 == 0) start = 0;
    if (start != 1) g0 = 0;
    if (start < 0 || start > 2) { snprintf(err, errlen, "vol_model: start must be zero (0), fixed (1) or stationary (2)"); return NULL; }
    int nreg = v->nreg;
    double *lam = malloc((nreg + 1) * sizeof(double)), *om = malloc(nreg * sizeof(double)), *crc = malloc(nreg * sizeof(double));
    if (!lam || !om || !crc) { free(lam); free(om); free(crc); snprintf(err, errlen, "out of memory"); return NULL; }
    lam[0] = 0; for (int i = 0; i < nreg - 1; i++) lam[i + 1] = v->breaks[i]; lam[nreg] = 1;
    double s2 = 0;
    for (int i = 0; i < nreg; i++) { om[i] = v->omega ? v->omega[i] : 1.0; s2 += om[i] * om[i] * (lam[i + 1] - lam[i]); }
    double sc = sqrt(s2);
    for (int i = 0; i < nreg; i++) { om[i] /= sc; crc[i] = cr[i]; }
    unsigned long long key = vol_key(D, nreg, lam, om, crc, start, gls, start == 1 ? g0 : v0);
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NVOLC; i++) if (VOLC[i].key == key) { det_vmodel *VM = VOLC[i].VM; VM->refs++; dfl_unlock(&CLOCK_); free(lam); free(om); free(crc); return VM; }
    dfl_unlock(&CLOCK_);
    dfl_design Dr;
    if (vol_refine(D, nreg + 1, lam, &Dr)) { free(lam); free(om); free(crc); snprintf(err, errlen, "out of memory"); return NULL; }
    det_prep *P0 = det_prep_cached(&Dr, gls, err, errlen);
    free(Dr.br); free(Dr.C);
    if (!P0) { free(lam); free(om); free(crc); return NULL; }
    det_model_ref *mr = mref_new(P0, start, g0, err, errlen);
    if (!mr) { det_prep_release(P0); free(lam); free(om); free(crc); return NULL; }
    const det_prep *P = mr->Mo.P;        /* (with GLS detrending and a start its basis may have one function more, model_gls_stat) */
    det_vmodel *VM = calloc(1, sizeof *VM);
    VM->mr = mr; VM->P = P; VM->nreg = nreg; VM->lam = lam; VM->om = om; VM->cr = crc; VM->key = key; VM->refs = 1;
    int np = P->np, N = P->N, r = P->r;
    VM->np = np;
    VM->L = malloc(np * sizeof(double)); VM->om2 = malloc(np * sizeof(double)); VM->c = malloc(np * sizeof(double));
    VM->bpos = malloc(imax(np, 1) * sizeof(int));
    for (int j = 0; j < np; j++) {
        VM->L[j] = P->br[j + 1] - P->br[j];
        double mid = (P->br[j] + P->br[j + 1]) / 2;
        int i = 0; while (i < nreg - 1 && mid > lam[i + 1]) i++;
        VM->om2[j] = om[i] * om[i]; VM->c[j] = crc[i];
    }
    int Ne = N;
    for (int j = 0; j < np - 1; j++) {
        double b = P->br[j + 1]; int ij = -1;
        for (int i = 0; i < P->nj; i++) if (fabs(P->jl[i] - b) < 1e-12) { ij = i; break; }
        if (ij >= 0) VM->bpos[j] = 1 + ij;
        else if (VM->om2[j] != VM->om2[j + 1] || VM->c[j] != VM->c[j + 1]) VM->bpos[j] = Ne++;
        else VM->bpos[j] = -1;
    }
    VM->Ne = Ne; VM->start = mr->Mo.start; VM->N = Ne; VM->v0 = 0;
    VM->cmin = crc[0]; for (int i = 1; i < nreg; i++) VM->cmin = dmin(VM->cmin, crc[i]);
    if (VM->start == 2) {
        /* a normal start: J(0) the last functional, the matrices of the engine's stationary start (det_model_make, for every
         * statistic) with zeros at the regime boundaries, and the inertia of A that of the engine's model */
        if (isnan(v0)) v0 = VM->om2[0] / (-2 * VM->c[0]);
        if (!(isfinite(v0) && v0 > 0)) {
            snprintf(err, errlen, "the variance of a normal start must be positive and finite (the stationary start of the first regime needs c < 0 there)");
            dfl_lock(&CLOCK_); vol_unref_locked(VM); dfl_unlock(&CLOCK_); return NULL;
        }
        int Nx = Ne + 1;
        VM->N = Nx; VM->v0 = v0;
        VM->A = calloc((size_t) Nx * Nx, sizeof(double)); VM->B = calloc((size_t) Nx * Nx, sizeof(double));
        for (int j = 0; j <= N; j++) for (int i = 0; i <= N; i++) {
            size_t e = (i < N ? i : Ne) + (size_t) (j < N ? j : Ne) * Nx;
            VM->A[e] = mr->Mo.A[i + (size_t) j * (N + 1)]; VM->B[e] = mr->Mo.B[i + (size_t) j * (N + 1)];
        }
        VM->yb = calloc(Nx, sizeof(double)); VM->bq = calloc(Nx, sizeof(double));
        det_keep_eig(Nx, VM->A, &VM->Dv, &VM->Lx, &VM->r, &VM->rp, &VM->rm);
        if (VM->r != mr->Mo.r || VM->rp != mr->Mo.rp || VM->rm != mr->Mo.rm) {
            snprintf(err, errlen, "vol_model: internal error: the inertia of the numerator with the start differs from that of the engine's model");
            dfl_lock(&CLOCK_); vol_unref_locked(VM); dfl_unlock(&CLOCK_); return NULL;
        }
    } else {
        VM->A = calloc((size_t) Ne * Ne, sizeof(double)); VM->B = calloc((size_t) Ne * Ne, sizeof(double));
        VM->Lx = calloc((size_t) Ne * imax(r, 1), sizeof(double)); VM->Dv = malloc(imax(r, 1) * sizeof(double));
        for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) { VM->A[i + (size_t) j * Ne] = P->A[i + (size_t) j * N]; VM->B[i + (size_t) j * Ne] = P->B[i + (size_t) j * N]; }
        for (int k = 0; k < r; k++) { for (int i = 0; i < N; i++) VM->Lx[i + (size_t) k * Ne] = P->L[i + (size_t) k * N]; VM->Dv[k] = P->Dv[k]; }
        VM->r = r; VM->rp = P->rp; VM->rm = P->rm; VM->g0 = mr->Mo.g0;
        VM->yb = calloc(Ne, sizeof(double)); VM->bq = calloc(Ne, sizeof(double));
        for (int i = 0; i < N; i++) { VM->yb[i] = mr->Mo.yb[i]; VM->bq[i] = mr->Mo.bq[i]; }
    }
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NVOLC; i++) if (VOLC[i].key == key) {
        det_vmodel *Q = VOLC[i].VM; Q->refs++;
        vol_unref_locked(VM);
        dfl_unlock(&CLOCK_);
        return Q;
    }
    if (NVOLC == DET_CACHE_MAX) { vol_unref_locked(VOLC[0].VM); memmove(VOLC, VOLC + 1, (NVOLC - 1) * sizeof(vol_entry)); NVOLC--; }
    VOLC[NVOLC].key = key; VOLC[NVOLC].VM = VM; NVOLC++;
    VM->refs++;      /* the cache's */
    dfl_unlock(&CLOCK_);
    return VM;
}
/* step_model (src/DFDet_step.jl): the model by two sweeps of the design D as given (its prepared design by least squares or
 * GLS detrending, prep_cached(D, gls), and the engine's model of it with the start, zero or stationary), the steps (the
 * regime boundaries and the breaks of the prepared design: lengths, omega^2, c, the piece of the design, the left end and
 * the jump date there), the design's own matrices, and with a normal start J(0) as the last functional with the matrices of
 * the engine's stationary start; in the cache of the volatility models (its key that of vol_model with the start, marked as
 * a model by two sweeps) */
static det_vmodel *step_make(const dfl_design *D, const dfl_vol *v, const double *cr, int start, double g0, double gls, int *unfit, char *err, size_t errlen)
{
    int nreg = v ? v->nreg : 1;          /* (v NULL: one regime) */
    double *lam = malloc((nreg + 1) * sizeof(double)), *om = malloc(nreg * sizeof(double)), *crc = malloc(nreg * sizeof(double));
    if (!lam || !om || !crc) { free(lam); free(om); free(crc); snprintf(err, errlen, "out of memory"); return NULL; }
    lam[0] = 0; for (int i = 0; i < nreg - 1; i++) lam[i + 1] = v->breaks[i]; lam[nreg] = 1;
    double s2 = 0;
    for (int i = 0; i < nreg; i++) { om[i] = v && v->omega ? v->omega[i] : 1.0; s2 += om[i] * om[i] * (lam[i + 1] - lam[i]); }
    double sc = sqrt(s2);
    for (int i = 0; i < nreg; i++) { om[i] /= sc; crc[i] = cr[i]; }
    unsigned long long key = vol_key(D, nreg, lam, om, crc, start, gls, start == 1 ? g0 : NAN);
    { const char tag[] = "stepmodel"; for (size_t i = 0; i < sizeof tag; i++) { key ^= (unsigned char) tag[i]; key *= 1099511628211ULL; } }
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NVOLC; i++) if (VOLC[i].key == key) { det_vmodel *VM = VOLC[i].VM; VM->refs++; dfl_unlock(&CLOCK_); free(lam); free(om); free(crc); return VM; }
    dfl_unlock(&CLOCK_);
    det_prep *P0 = det_prep_cached(D, gls, err, errlen);
    if (!P0) { free(lam); free(om); free(crc); return NULL; }
    int one = nreg == 1, bad = unfit && one && (P0->p > 12 || P0->gdeg > 7);      /* (with regimes the blocks always apply) */
    det_model_ref *mr = bad ? NULL : mref_new(P0, start, g0, err, errlen);
    if (!mr) { if (bad) *unfit = 1; det_prep_release(P0); free(lam); free(om); free(crc); return NULL; }
    const det_prep *P = mr->Mo.P;        /* (det_vol_model) */
    if (unfit) {
        bad = one && (P->p > 12 || P->gdeg > 7);
        if (start == 1) bad |= mr->Mo.N != P->N;
        if (start == 1 && one) { bad |= mr->Mo.cq != 0; for (int i = 0; i < mr->Mo.N; i++) if (mr->Mo.bq[i] != 0) bad = 1; }
        if (bad) { *unfit = 1; dfl_lock(&CLOCK_); mref_unref_locked(mr); dfl_unlock(&CLOCK_); free(lam); free(om); free(crc); return NULL; }
    }
    det_vmodel *VM = calloc(1, sizeof *VM);
    VM->mr = mr; VM->P = P; VM->nreg = nreg; VM->lam = lam; VM->om = om; VM->cr = crc; VM->key = key; VM->refs = 1; VM->step = 1;
    /* the boundaries of the steps: those of the regimes and the breaks of the prepared design (a break within 1e-12 of a
     * boundary is that boundary) */
    int npb = P->np + 1, nb = nreg + 1;
    double *bd = malloc((nb + npb) * sizeof(double));
    memcpy(bd, lam, nb * sizeof(double));
    for (int i = 0; i < npb; i++) {
        int dup = 0;
        for (int j = 0; j < nb; j++) if (fabs(bd[j] - P->br[i]) < 1e-12) { dup = 1; break; }
        if (!dup) bd[nb++] = P->br[i];
    }
    qsort(bd, nb, sizeof(double), dsort_cmp);
    int n = nb - 1;
    VM->np = n;
    VM->L = malloc(n * sizeof(double)); VM->om2 = malloc(n * sizeof(double)); VM->c = malloc(n * sizeof(double));
    VM->pc = malloc(n * sizeof(int)); VM->jidx = malloc(n * sizeof(int)); VM->r0 = malloc(n * sizeof(double));
    double C1 = 0;
    for (int i = 0, j = 0, rg = 0; i < n; i++) {     /* (the pieces and the regimes in order: linear in n) */
        double mid = (bd[i] + bd[i + 1]) / 2;
        while (j < P->np - 1 && mid > P->br[j + 1]) j++;
        while (rg < nreg - 1 && mid > lam[rg + 1]) rg++;
        VM->L[i] = bd[i + 1] - bd[i]; VM->om2[i] = om[rg] * om[rg]; VM->c[i] = crc[rg]; VM->pc[i] = j; VM->r0[i] = bd[i];
        VM->jidx[i] = 0;
        for (int q = 0; q < P->nj; q++) if (fabs(P->jl[q] - bd[i]) < 1e-12) { VM->jidx[i] = q + 1; break; }
        C1 += VM->c[i] * VM->L[i];
    }
    free(bd);
    VM->C1 = C1;
    VM->cmin = crc[0]; for (int i = 1; i < nreg; i++) VM->cmin = dmin(VM->cmin, crc[i]);
    int N = P->N, r = P->r;
    VM->Ne = N; VM->start = mr->Mo.start;
    if (VM->start == 2) {
        /* a normal start: J(0) the last functional, the matrices of the engine's stationary start (det_model_make) */
        double v0 = VM->om2[0] / (-2 * VM->c[0]);
        if (!(isfinite(v0) && v0 > 0)) {
            snprintf(err, errlen, "the stationary start of the first regime needs c < 0 there");
            dfl_lock(&CLOCK_); vol_unref_locked(VM); dfl_unlock(&CLOCK_); return NULL;
        }
        int Nx = N + 1;
        VM->N = Nx; VM->v0 = v0;
        int rx = VM->r = mr->Mo.r; VM->rp = mr->Mo.rp; VM->rm = mr->Mo.rm;
        VM->A = malloc((size_t) Nx * Nx * sizeof(double)); VM->B = malloc((size_t) Nx * Nx * sizeof(double));
        VM->Lx = malloc((size_t) Nx * imax(rx, 1) * sizeof(double)); VM->Dv = malloc(imax(rx, 1) * sizeof(double));
        memcpy(VM->A, mr->Mo.A, (size_t) Nx * Nx * sizeof(double)); memcpy(VM->B, mr->Mo.B, (size_t) Nx * Nx * sizeof(double));
        memcpy(VM->Lx, mr->Mo.L, (size_t) Nx * rx * sizeof(double)); memcpy(VM->Dv, mr->Mo.Dv, rx * sizeof(double));
    } else {
        VM->N = N; VM->v0 = 0;
        VM->A = malloc((size_t) N * N * sizeof(double)); VM->B = malloc((size_t) N * N * sizeof(double));
        VM->Lx = malloc((size_t) N * imax(r, 1) * sizeof(double)); VM->Dv = malloc(imax(r, 1) * sizeof(double));
        memcpy(VM->A, P->A, (size_t) N * N * sizeof(double)); memcpy(VM->B, P->B, (size_t) N * N * sizeof(double));
        memcpy(VM->Lx, P->L, (size_t) N * r * sizeof(double)); memcpy(VM->Dv, P->Dv, r * sizeof(double));
        VM->r = r; VM->rp = P->rp; VM->rm = P->rm;
        if (VM->start == 1) {
            VM->g0 = g0; VM->yb = malloc(imax(N, 1) * sizeof(double)); VM->bq = malloc(imax(N, 1) * sizeof(double)); VM->cq = mr->Mo.cq;
            for (int i = 0; i < N; i++) { VM->yb[i] = mr->Mo.yb[i]; VM->bq[i] = mr->Mo.bq[i]; }
        }
    }
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NVOLC; i++) if (VOLC[i].key == key) {
        det_vmodel *Q = VOLC[i].VM; Q->refs++;
        vol_unref_locked(VM);
        dfl_unlock(&CLOCK_);
        return Q;
    }
    if (NVOLC == DET_CACHE_MAX) { vol_unref_locked(VOLC[0].VM); memmove(VOLC, VOLC + 1, (NVOLC - 1) * sizeof(vol_entry)); NVOLC--; }
    VOLC[NVOLC].key = key; VOLC[NVOLC].VM = VM; NVOLC++;
    VM->refs++;      /* the cache's */
    dfl_unlock(&CLOCK_);
    return VM;
}
det_vmodel *det_step_model(const dfl_design *D, const dfl_vol *v, const double *cr, int start, double gls, char *err, size_t errlen)
{
    if (start == 1) start = 0;           /* (a fixed start with gamma0 = 0 is the zero start; one with gamma0 != 0 takes det_vol_model) */
    if (start != 0 && start != 2) { snprintf(err, errlen, "step_model: the start must be zero (0) or stationary (2)"); return NULL; }
    return step_make(D, v, cr, start, 0.0, gls, NULL, err, errlen);
}
/* the model by two sweeps for the merged blocks (dfl_det_tree.c; blockmodel of DFPar.jl), of any number of regimes (v NULL:
 * one) and with a fixed start J(0) = g0 too (start = 1, its shift in yb, its part in the denominator, GLS detrending, in bq and
 * cq); *VM NULL without an error where the blocks do not apply, which is with one regime only: more than 12 trend functions, a
 * degree above 7, or a fixed start in the denominator (model_gls_fixed).  With regimes the blocks always apply */
int det_tree_model(const dfl_design *D, const dfl_vol *v, const double *cr, int start, double g0, double gls, det_vmodel **VM, char *err, size_t errlen)
{
    if (start == 1 && g0 == 0) start = 0;
    int unfit = 0;
    *VM = step_make(D, v, cr, start, start == 1 ? g0 : 0.0, gls, &unfit, err, errlen);
    return !*VM && !unfit;
}
det_path *det_vol_path(det_vmodel *VM, double phi, double hfac, char *err, size_t errlen)
{
    double phik = isnan(phi) ? -1.0 : phi;
    dfl_lock(&CLOCK_);
    for (int i = 0; i < NVPATHC; i++) {
        vpath_entry *e = &VPATHC[i];
        if (e->key == VM->key && e->phi == phik && e->hfac == hfac) { e->CP->refs++; det_path *CP = e->CP; dfl_unlock(&CLOCK_); return CP; }
    }
    dfl_unlock(&CLOCK_);
    det_tm T = tm_of_vol(VM);
    det_path *CP = cpath(VM->mr, &T, VM->cmin, phi, hfac, NAN, err, errlen);
    if (!CP) return NULL;
    dfl_lock(&CLOCK_);
    CP->vm = VM; VM->refs++;
    int dup = -1;
    for (int i = 0; i < NVPATHC; i++) { vpath_entry *e = &VPATHC[i]; if (e->key == VM->key && e->phi == phik && e->hfac == hfac) dup = i; }
    if (dup >= 0) { if (--CP->refs == 0) path_free_locked(CP); CP = VPATHC[dup].CP; CP->refs++; }
    else {
        if (NVPATHC == DET_CACHE_MAX) { if (--VPATHC[0].CP->refs == 0) path_free_locked(VPATHC[0].CP); memmove(VPATHC, VPATHC + 1, (NVPATHC - 1) * sizeof(vpath_entry)); NVPATHC--; }
        vpath_entry e = {VM->key, phik, hfac, CP};
        VPATHC[NVPATHC++] = e;
        CP->refs++;
    }
    dfl_unlock(&CLOCK_);
    return CP;
}
