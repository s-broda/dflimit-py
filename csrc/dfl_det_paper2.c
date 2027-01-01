/* dfl_det_paper2.c: the statistics of the paper on general deterministic terms beyond the t-ratio (a port of
 * src/DFDet_paper2.jl of DFLimit.jl): the point-optimal statistic of Elliott, Rothenberg and Stock against cbar for any
 * design and the Gaussian power envelope (prep_pt, qgrid, ptF: one inversion of Gil-Pelaez of the quadratic form
 * Q = U + 1/2 + cbar^2 V; with the first observation weighted that of Elliott, 1999, whose envelope is the one under a
 * stationary start, pt_weighted), the LM statistic of Schmidt and Phillips with breaks (prep_lm: the law of -1/(2 sqrt V) by the
 * single inversion of the transform of V), and the companions of the GLS-detrended t-ratio, MZ_alpha (the coefficient
 * statistic with GLS detrending) and MSB (sqrt V_g). */
#include "dfl_det_int.h"

/* ---------------------------------------------------------------------------------------------------------------- */
#define PT_WEIGHT_MSG "the point-optimal statistic with the first observation weighted (weight_first) needs a constant in the span of the trend functions: without it the law at the unit root depends on the first observation"
/* The point-optimal statistic with the first observation weighted by (1 - abar^2)^{1/2} (weight_first; Elliott 1999), the test
 * that is most powerful against a stationary start, for a design with an intercept (pt_weighted of DFDet_paper2.jl).  With H,
 * hx, Psi and delta as in det_gls_make, H_x = [H, hx], H_0 the matrix H_x at cbar = 0 and Psi_0 = int delta' delta'', the
 * limit is cbar^2 int J^2 + ell_x' Q ell_x, ell_x = (ell, J(0)),
 *     Q = -cbar (e_1 e_1' + e_0 e_0') - H_x' Psi^{-1} H_x + H_0' Psi_0^+ H_0,
 * the constant having no derivative (hence the pseudo-inverse).  The prepared design has the matrix without the row and column
 * of J(0), that of the zero start, and a zero denominator matrix; Q itself ((N + 1) x (N + 1)) into *Qout where not NULL */
static int pt_weighted_(const dfl_design *D, double cbar, det_prep **out, double **Qout, char *err, size_t errlen)
{
    if (!det_span_has_constant(D, 1e-9)) { snprintf(err, errlen, PT_WEIGHT_MSG "; the design has no intercept"); return 1; }
    det_gls q;
    if (det_gls_make(D, cbar, &q, err, errlen)) return 1;
    int k = q.k, N0 = q.N, N = N0 + 1, iz = 1 + q.nj;
    double *Hx = malloc((size_t) k * N * sizeof(double)), *H0 = malloc((size_t) k * N * sizeof(double)), *X = malloc((size_t) k * N * sizeof(double));
    double *Psi0 = malloc((size_t) k * k * sizeof(double)), *V = malloc((size_t) k * k * sizeof(double)), *w = malloc(k * sizeof(double)), *Y = malloc((size_t) k * N * sizeof(double));
    memcpy(Hx, q.H, (size_t) k * N0 * sizeof(double)); memcpy(Hx + (size_t) k * N0, q.hx, k * sizeof(double));
    memcpy(H0, Hx, (size_t) k * N * sizeof(double)); memcpy(X, Hx, (size_t) k * N * sizeof(double));
    for (int a = 0; a < k; a++) {
        H0[a] += cbar * q.delta1[a]; H0[a + (size_t) (N - 1) * k] += cbar * q.delta0[a];
        for (int l = 0; l < q.p; l++) H0[a + (size_t) (iz + l) * k] -= cbar * cbar * q.Phid[a + (size_t) l * k];
    }
    det_rsolve(k, q.Psi, N, X);
    det_gram(D->np, D->deg, k, q.Cd1, D->br, D->loc, Psi0);
    double mx = 1; for (int i = 0; i < k * k; i++) mx = dmax(mx, fabs(Psi0[i]));
    det_symeig(k, Psi0, w, V);
    for (int j = 0; j < N; j++) for (int i = 0; i < k; i++) {              /* Y = diag(w^+)^{1/2} V' H_0 (Psi_0 is positive semidefinite) */
        double t = 0; for (int a = 0; a < k; a++) t += V[a + (size_t) i * k] * H0[a + (size_t) j * k];
        Y[i + (size_t) j * k] = w[i] > 1e-9 * mx ? t / sqrt(w[i]) : 0.0;
    }
    double *Q = malloc((size_t) N * N * sizeof(double));
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        double t = 0; for (int a = 0; a < k; a++) t += Y[a + (size_t) i * k] * Y[a + (size_t) j * k] - Hx[a + (size_t) i * k] * X[a + (size_t) j * k];
        Q[i + (size_t) j * N] = t;
    }
    Q[0] -= cbar; Q[(size_t) N * N - 1] -= cbar;
    for (int i = 0; i < N; i++) for (int j = i + 1; j < N; j++) { double m = (Q[i + (size_t) j * N] + Q[j + (size_t) i * N]) / 2; Q[i + (size_t) j * N] = Q[j + (size_t) i * N] = m; }
    det_prep *P = det_prep_new(D); P->cbar = cbar; P->kind = 2;
    P->K = k; P->p = q.p; P->nj = q.nj; P->N = N0; P->g = q.g; q.g = NULL; P->jl = q.jl; q.jl = NULL;
    P->A = malloc((size_t) N0 * N0 * sizeof(double)); P->B = calloc((size_t) N0 * N0, sizeof(double)); P->b = calloc(N0, sizeof(double));
    for (int j = 0; j < N0; j++) for (int i = 0; i < N0; i++) P->A[i + (size_t) j * N0] = Q[i + (size_t) j * N];
    det_keep_eig(N0, P->A, &P->Dv, &P->L, &P->r, &P->rp, &P->rm);
    P->key = det_design_key(D, cbar) ^ 0x5054ULL; P->refs = 1;
    free(Hx); free(H0); free(X); free(Psi0); free(V); free(w); free(Y); det_gls_free(&q);
    if (Qout) *Qout = Q; else free(Q);
    *out = P;
    return 0;
}
static int pt_weighted(const dfl_design *D, double cbar, det_prep **out, double **Qout, char *err, size_t errlen)
{
    dfl_design R; int own = det_resolved(D, &R), rc = pt_weighted_(&R, cbar, out, Qout, err, errlen);      /* (the limit is that of the span) */
    if (own) dfl_design_free(&R);
    return rc;
}
/* prep_pt: Q = cbar^2 V_g + ell' A ell with A = C - cbar^2 B_g (with D->first = 2: pt_weighted) */
static int prep_pt_(const dfl_design *D, double cbar, det_prep **out, char *err, size_t errlen)
{
    if (!(cbar < 0 && isfinite(cbar))) { snprintf(err, errlen, "the point-optimal statistic needs cbar < 0 (a finite number)"); return 1; }
    if (D->first == 2) return pt_weighted(D, cbar, out, NULL, err, errlen);
    int np = D->np, d1 = D->deg + 1;
    det_prep *P = det_prep_new(D); P->cbar = cbar; P->kind = 2;
    double *Z; int k = det_gls_directions(D, &Z);
    if (k == 0) { free(Z); det_prep_rank1(P, -cbar); P->key = det_design_key(D, cbar) ^ 0x5054ULL; P->refs = 1; *out = P; return 0; }
    double *Cd = malloc((size_t) np * d1 * k * sizeof(double)), *Cd1 = malloc((size_t) np * d1 * k * sizeof(double)), *Cd2 = malloc((size_t) np * d1 * k * sizeof(double));
    det_delta_blocks(D, k, Z, Cd, Cd1, Cd2);
    double *T = malloc((size_t) np * d1 * k * sizeof(double));
    for (size_t i = 0; i < (size_t) np * d1 * k; i++) T[i] = Cd1[i] - cbar * Cd[i];
    double *Xi = malloc((size_t) k * k * sizeof(double)), *Xi0 = malloc((size_t) k * k * sizeof(double));
    det_gram(np, D->deg, k, T, D->br, D->loc, Xi); det_gram(np, D->deg, k, Cd1, D->br, D->loc, Xi0);
    double *psi1 = malloc(k * sizeof(double)), *dot1 = malloc(k * sizeof(double)), *e1 = malloc(k * sizeof(double)), *e2 = malloc(k * sizeof(double));
    det_evblk(D, k, Cd1, np - 1, 1.0, dot1); det_evblk(D, k, Cd, np - 1, 1.0, e1);
    for (int i = 0; i < k; i++) psi1[i] = dot1[i] - cbar * e1[i];
    double *jl = malloc(np * sizeof(double)), *vs = malloc((size_t) np * k * sizeof(double)); int nj = 0;
    for (int j = 0; j < np - 1; j++) {
        double lam = D->br[j + 1], mxs = 0;
        det_evblk(D, k, Cd1, j + 1, lam, e1); det_evblk(D, k, Cd1, j, lam, e2);
        for (int i = 0; i < k; i++) { vs[(size_t) nj * k + i] = e1[i] - e2[i]; mxs = dmax(mxs, fabs(e1[i] - e2[i])); }
        if (mxs > 1e-12) jl[nj++] = lam;
    }
    double *F = malloc((size_t) np * d1 * 2 * k * sizeof(double));
    for (int j = 0; j < np; j++) {
        memcpy(F + (size_t) j * d1 * 2 * k, Cd + (size_t) j * d1 * k, (size_t) d1 * k * sizeof(double));
        memcpy(F + (size_t) j * d1 * 2 * k + (size_t) d1 * k, Cd2 + (size_t) j * d1 * k, (size_t) d1 * k * sizeof(double));
    }
    int p; double *g, *Phi;
    det_ortho_basis(D, k, 2, F, &p, &g, &Phi);
    int N = 1 + nj + p, iz = 1 + nj;
    double *H = calloc((size_t) k * N, sizeof(double)), *H0 = calloc((size_t) k * N, sizeof(double));
    for (int a = 0; a < k; a++) {
        H[a] = psi1[a]; H0[a] = dot1[a];
        for (int i = 0; i < nj; i++) { H[a + (size_t) (1 + i) * k] = -vs[(size_t) i * k + a]; H0[a + (size_t) (1 + i) * k] = -vs[(size_t) i * k + a]; }
        for (int l = 0; l < p; l++) {
            double p2 = Phi[(k + a) + (size_t) l * 2 * k], pd = Phi[a + (size_t) l * 2 * k];
            H[a + (size_t) (iz + l) * k] = -(p2 - cbar * cbar * pd); H0[a + (size_t) (iz + l) * k] = -p2;
        }
    }
    double *XH = malloc((size_t) k * N * sizeof(double)), *XH0 = malloc((size_t) k * N * sizeof(double));
    memcpy(XH, H, (size_t) k * N * sizeof(double)); memcpy(XH0, H0, (size_t) k * N * sizeof(double));
    det_rsolve(k, Xi, N, XH); det_rsolve(k, Xi0, N, XH0);
    det_prep *Pg = NULL;
    int rc = det_prep_make(D, cbar, &Pg, err, errlen);
    if (!rc && Pg->N != N) { snprintf(err, errlen, "prep_pt: the GLS-detrended design has another basis"); rc = 1; }
    if (!rc) {
        double *C = malloc((size_t) N * N * sizeof(double));
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
            double s1 = 0, s2 = 0;
            for (int a = 0; a < k; a++) { s1 += H[a + (size_t) i * k] * XH[a + (size_t) j * k]; s2 += H0[a + (size_t) i * k] * XH0[a + (size_t) j * k]; }
            C[i + (size_t) j * N] = -s1 + s2;
        }
        C[0] -= cbar;
        for (int i = 0; i < N * N; i++) C[i] -= cbar * cbar * Pg->B[i];
        for (int i = 0; i < N; i++) for (int j = i + 1; j < N; j++) { double m = (C[i + (size_t) j * N] + C[j + (size_t) i * N]) / 2; C[i + (size_t) j * N] = C[j + (size_t) i * N] = m; }
        P->K = k; P->p = p; P->nj = nj; P->N = N; P->g = g; g = NULL;
        P->jl = malloc(imax(nj, 1) * sizeof(double)); memcpy(P->jl, jl, nj * sizeof(double));
        P->A = C; P->B = malloc((size_t) N * N * sizeof(double)); memcpy(P->B, Pg->B, (size_t) N * N * sizeof(double)); P->b = calloc(N, sizeof(double));
        det_keep_eig(N, C, &P->Dv, &P->L, &P->r, &P->rp, &P->rm);
        P->key = det_design_key(D, cbar) ^ 0x5054ULL; P->refs = 1;
    }
    det_prep_free(Pg);
    free(g); free(Phi); free(F); free(Z); free(Cd); free(Cd1); free(Cd2); free(T); free(Xi); free(Xi0); free(psi1); free(dot1); free(e1); free(e2); free(jl); free(vs);
    free(H); free(H0); free(XH); free(XH0);
    if (rc) { det_prep_free(P); return 1; }
    *out = P;
    return 0;
}
static int prep_pt(const dfl_design *D, double cbar, det_prep **out, char *err, size_t errlen)
{
    dfl_design R; int own = det_resolved(D, &R), rc = prep_pt_(&R, cbar, out, err, errlen);      /* (the limit is that of the span) */
    if (own) dfl_design_free(&R);
    return rc;
}

/* the characteristic function of Q under c on the grid of the Gil-Pelaez rule (qgrid): E exp(iuQ) = e^{iu/2} M(iu, iu cbar^2) */
typedef struct { int N; double *u, *w; cdouble *lM; } qgrid_t;
typedef struct { const det_model *Mo; double c, cb2; const double *u; cdouble *L0, *LD; det_status st; } qg_ctx;
static void qg_body(int k, void *v)
{
    qg_ctx *o = v;
    if (det_failed(&o->st)) return;
    char buf[DET_WORK_STACK]; det_work W;
    if (det_work_init(&W, o->Mo, buf, sizeof buf)) { det_fail(&o->st, "out of memory"); return; }
    cdouble s = CPX(0, o->u[k]), t = CPX(0, o->cb2 * o->u[k]), th;
    if (det_logmgf_tpart(&W, o->c, t, &th, NULL)) det_fail(&o->st, "the eigenvalues of the reciprocal roots did not converge");
    det_logmgf_spart(&W, o->c, s, t, th, NULL, &o->L0[k], &o->LD[k]);
    det_work_free(&W);
}
/* the distance of the nearest singularity of phi(u) = E e^{iuQ} from the real line (qedge): Q is a quadratic form, whose
 * transform M(s, cbar^2 s) is singular on the real line only, at the first zeros s_+ > 0 and s_- < 0 of its determinant
 * (scanned by factors of 1.1 from 1e-10, then bisected), the smaller of s_+ and |s_-|; -1 if the work space fails */
static int qedge_bad(det_work *W, double c, double cb2, double s)
{
    cdouble th, l0, ld, t = CPX(cb2 * s, 0.0);
    if (det_logmgf_tpart(W, c, t, &th, NULL)) return 1;
    det_logmgf_spart(W, c, CPX(s, 0.0), t, th, NULL, &l0, &ld);
    return !(isfinite(creal(ld)) && fabs(cimag(ld)) < 1.0);
}
static double qedge(const det_model *Mo, double cbar, double c)
{
    char buf[DET_WORK_STACK]; det_work W;
    if (det_work_init(&W, Mo, buf, sizeof buf)) return -1;
    double cb2 = cbar * cbar, e = INFINITY;
    for (int sgi = 0; sgi < 2; sgi++) {
        double sg = sgi == 0 ? 1.0 : -1.0, s = 1e-10;
        while (s < 1e4 && !qedge_bad(&W, c, cb2, sg * 1.1 * s)) s *= 1.1;
        if (!(s < 1e4)) continue;
        double lo = s, hi = 1.1 * s;
        for (int it = 0; it < 40; it++) { double m = sqrt(lo * hi); if (qedge_bad(&W, c, cb2, sg * m)) hi = m; else lo = m; }
        e = dmin(e, lo);
    }
    det_work_free(&W);
    return e;
}
/* the smallest ratio of the distance d of the singularity of phi (qedge) to the step h = asinh(umax)/N of the grid near the
 * origin (PT_EDGE of DFDet_paper2.jl): the error of the rule of Gil-Pelaez on the grid is about exp(-2 pi d/h); with a linear
 * trend at cbar = -13.5, d/h = 14 at c = 3 (off by 5e-10), 1.6 at c = 4 (9e-6), 0.2 at c = 5 (F from -0.1 to 3.4).  Below the
 * unit root d/h is 3.7 to 33 for the critical values of the envelope and above 3000 for its power; below PT_EDGE the
 * functions refuse (a larger N, which shrinks h, extends them) */
#define PT_EDGE 3.3
static int qgrid(const det_model *Mo, double cbar, double c, int N, double umax, qgrid_t *G, char *err, size_t errlen)
{
    /* (c = +Inf did not return, and umax = +Inf gives an infinite step) */
    if (!isfinite(c)) { snprintf(err, errlen, "the point-optimal statistic: c must be a finite real scalar"); return 1; }
    if (!isfinite(umax)) { snprintf(err, errlen, "the point-optimal statistic: umax must be a positive finite number (NaN or <= 0: the default 4000)"); return 1; }
    double d = qedge(Mo, cbar, c), hh = asinh(umax) / N;
    if (d < 0) { snprintf(err, errlen, "out of memory"); return 1; }
    if (!(d / hh >= PT_EDGE)) {
        snprintf(err, errlen, "the point-optimal statistic at c = %g, cbar = %g: the transform of Q has a singularity at %.3g from the real line, which the grid of the inversion (step %.3g near the origin) does not resolve (far above the unit root); it needs N >= %.0f",
                 c, cbar, d, hh, ceil(PT_EDGE * asinh(umax) / d));
        return 1;
    }
    G->N = N;
    G->u = malloc((N + 1) * sizeof(double)); G->w = malloc((N + 1) * sizeof(double)); G->lM = malloc((N + 1) * sizeof(cdouble));
    double h = asinh(umax) / N;
    for (int k = 0; k <= N; k++) { double v = k * h; G->u[k] = sinh(v); G->w[k] = cosh(v) * h; }
    G->u[0] = 1e-7; G->w[0] /= 2;
    cdouble *L0 = malloc((N + 1) * sizeof(cdouble)), *LD = malloc((N + 1) * sizeof(cdouble));
    qg_ctx g = {Mo, c, cbar * cbar, G->u, L0, LD, {0, ""}};
    dfl_parfor(N + 1, qg_body, &g);
    int rc = 0;
    if (det_failed(&g.st)) { snprintf(err, errlen, "%s", g.st.msg); rc = 1; }
    else {
        double ph = cimag(LD[0]);
        for (int k = 0; k <= N; k++) {
            if (k > 0) { double dd = cimag(LD[k]) - cimag(LD[k - 1]); ph += atan2(sin(dd), cos(dd)); }
            G->lM[k] = cadd(csub(L0[k], cscale(0.5, CPX(creal(LD[k]), ph))), CPX(0, G->u[k] / 2));
        }
    }
    free(L0); free(LD);
    return rc;
}
static void qgrid_free(qgrid_t *G) { free(G->u); free(G->w); free(G->lM); }
/* P(Q <= q) and the density at q on the grid G; 1 for |q| beyond 0.15/h (h = asinh(umax)/N the step of the grid in v, 1000
 * with the default grid), where the steps of u near the origin do not resolve e^{-iuq} (with a linear trend at c = 0, F came
 * out as 3.0 at q = 1e5 and 24 at 1e6), with the message in err */
static int ptF(const qgrid_t *G, double q, double *F, double *f, char *err, size_t errlen)
{
    if (isnan(q)) { *F = *f = NAN; return 0; }
    if (isinf(q)) { *F = q > 0 ? 1.0 : 0.0; *f = 0; return 0; }
    if (!(fabs(q) * 2 * G->w[0] <= 0.15)) {
        snprintf(err, errlen, "the point-optimal statistic: q = %g lies beyond the range of the inversion (|q| at most %.3g = 0.15 N/asinh(umax); a larger N extends it)", q, 0.15 / (2 * G->w[0]));
        return 1;
    }
    double a = 0, b = 0;
    for (int k = 0; k <= G->N; k++) {
        cdouble z = cexp(csub(G->lM[k], CPX(0, G->u[k] * q)));
        a += cimag(z) / G->u[k] * G->w[k]; b += creal(z) * G->w[k];
    }
    *F = 0.5 - a / M_PI; *f = b / M_PI;
    return 0;
}
static int ptquantile(const qgrid_t *G, double p, double q0, double *qout, char *err, size_t errlen)
{
    double lo = 1e-3, hi = 400, q = q0, F, f;
    for (int it = 0; it < 100; it++) {
        if (ptF(G, q, &F, &f, err, errlen)) return 1;
        if (F > p) hi = q; else lo = q;
        if (fabs(F - p) < 1e-12) break;
        double qn = q - (F - p) / f;
        q = (lo < qn && qn < hi) ? qn : (lo + hi) / 2;
    }
    *qout = q;
    return 0;
}
static void gp_defaults(int *N, double *umax) { if (*N <= 0) *N = 60000; if (!(*umax > 0)) *umax = 4000; }
/* the computation of the point-optimal functions (pt_method of DFDet_paper2.jl): method 0 (automatic) and
 * DFL_METHOD_INVERSION the single inversion of Bao and Kan with the branch of the transform from the pivots and the tail
 * completed by integration by parts (det_pt_cdf1 of dfl_det_kan.c), up to c = DFL_PT_INV_CMAX with method 0; DFL_METHOD_GRID,
 * or N or umax given (> 0), the inversion of Gil-Pelaez on the fixed grid of N steps up to umax (60000 and 4000 by
 * default; qgrid, ptF), the computation of before, with its refusals.  (PT_INV_CMAX: compared in November 2026 with the
 * contour integral of the general engine on the statistic's quadratic form for an intercept at cbar = -7, a linear trend
 * at -13.5, Perron's model B at -17.8 and a quadratic trend at -20, c from -30 to 7, the 1 to 99% points: within 3.3e-12,
 * where the grid is off by up to 6e-8 or refuses above the unit root; beyond c = 4 one value can take seconds, and the grid
 * with its refusal stays the default there) */
static int pt_method(int method, int N, double umax, double c, int *grid, char *err, size_t errlen)
{
    if (!(method == 0 || method == DFL_METHOD_INVERSION || method == DFL_METHOD_GRID)) {
        snprintf(err, errlen, "the point-optimal statistic: method must be 0 (automatic), %d (the single inversion of Bao and Kan) or %d (the fixed grid of Gil-Pelaez)", DFL_METHOD_INVERSION, DFL_METHOD_GRID);
        return 1;
    }
    int given = N > 0 || umax > 0;
    if (method == DFL_METHOD_INVERSION && given) { snprintf(err, errlen, "the point-optimal statistic: N and umax belong to method %d (the fixed grid)", DFL_METHOD_GRID); return 1; }
    *grid = method == DFL_METHOD_GRID || (method == 0 && (given || !(c <= DFL_PT_INV_CMAX)));
    return 0;
}
static int kan_tol(const char *fn, double tol, double *out, char *err, size_t errlen)
{
    if (isnan(tol) || tol == 0) { *out = DFL_KAN_TOL; return 0; }
    if (!(tol > 0 && isfinite(tol))) { snprintf(err, errlen, "%s: tol must be a positive finite number (NaN or 0: the default %g)", fn, DFL_KAN_TOL); return 1; }
    *out = tol; return 0;
}
#define PT_START_MSG "the point-optimal statistic is implemented for the zero start only: it is a quadratic form of its own and not a function of the pair (U_g, V_g) of the GLS-detrended t-ratio, for which the stationary start is computed, and its transform has no term for a start; start = fixed (gamma0 != 0) and start = stationary are not supported (the test of Elliott, 1999, against a stationary start is that of weight_first(D))"
/* the start of the point-optimal functions into *st: zero or, with the first observation weighted, stationary (c < 0); an
 * error for another one (pt_start) */
static int pt_start(const char *fn, const dfl_design *D, int start, double gamma0, double c, int *st, char *err, size_t errlen)
{
    *st = 0;
    if (start < 0 || start > 2) { snprintf(err, errlen, "%s: start must be zero (0), fixed (1) or stationary (2)", fn); return 1; }
    if (start == 0 || (start == 1 && gamma0 == 0)) return 0;
    if (D->first != 2) { snprintf(err, errlen, "%s: " PT_START_MSG, fn); return 1; }
    if (start == 1) { snprintf(err, errlen, "%s: the point-optimal statistic with the first observation weighted (weight_first) takes a zero or a stationary start, not a fixed start that is not zero", fn); return 1; }
    if (c >= 0) { snprintf(err, errlen, "%s: the stationary start needs c < 0", fn); return 1; }
    *st = 2;
    return 0;
}
/* the prepared design of the statistic against cbar and its model with the start of pt_start (pt_model): the zero start, or
 * with weight_first the stationary one, J(0) ~ N(0, -1/(2c)); free both (pt_model_free) */
static int pt_model(const dfl_design *D, double cbar, int st, det_prep **P, det_model *Mo, char *err, size_t errlen)
{
    if (st != 2) {
        if (prep_pt(D, cbar, P, err, errlen)) return 1;
        if (det_model_make(*P, 0, 0.0, Mo, err, errlen)) { det_prep_free(*P); return 1; }
        return 0;
    }
    if (!(cbar < 0 && isfinite(cbar))) { snprintf(err, errlen, "the point-optimal statistic needs cbar < 0 (a finite number)"); return 1; }
    double *Q; if (pt_weighted(D, cbar, P, &Q, err, errlen)) return 1;
    int N = (*P)->N + 1;
    memset(Mo, 0, sizeof *Mo); Mo->P = *P;
    det_model_stat(Mo, N, Q, calloc((size_t) N * N, sizeof(double)));
    return 0;
}
static void pt_model_free(det_prep *P, det_model *Mo) { det_model_free(Mo); det_prep_free(P); }
/* the transform of the point-optimal statistic at c for the single inversion (pt_transform) */
static det_cf *pt_transform(const det_model *Mo, double c, char *err, size_t errlen)
{
    if (!isfinite(c)) { snprintf(err, errlen, "the point-optimal statistic: c must be a finite real scalar"); return NULL; }
    det_cf *F = det_cf_new(Mo, c, 0);
    if (!F) snprintf(err, errlen, "out of memory");
    return F;
}
static void pt_warn(const char *fn, int n, const double *E, double tol)
{
    int bad = 0; double mx = 0;
    for (int k = 0; k < n; k++) if (!(E[k] <= tol)) { bad++; mx = isnan(E[k]) || E[k] > mx ? E[k] : mx; }
    if (bad) det_warn("%s: the error estimate of the single inversion exceeds the tolerance %g at %d of %d points (largest %g); method %d gives the inversion on the fixed grid", fn, tol, bad, n, mx, DFL_METHOD_GRID);
}
int dfl_det_pt_start(int kind, const dfl_design *D, int n, const double *q, double cbar, double c, int start, double gamma0, int method, int N, double umax, double tol, double *out, double *errest, char *err, size_t errlen)
{
    det_warn_clear();
    if (kind != 1 && kind != 2) { snprintf(err, errlen, "kind must be 1 (density) or 2 (distribution function)"); return 1; }
    const char *fn = kind == 2 ? "pt_cdf" : "pt_pdf";
    int st; if (pt_start(fn, D, start, gamma0, c, &st, err, errlen)) return 1;
    int grid; if (pt_method(method, N, umax, c, &grid, err, errlen)) return 1;
    if (errest) for (int k = 0; k < n; k++) errest[k] = NAN;
    double tl = NAN;
    if (grid) gp_defaults(&N, &umax);
    else if (kan_tol(fn, tol, &tl, err, errlen)) return 1;
    if (!isfinite(c)) { snprintf(err, errlen, "the point-optimal statistic: c must be a finite real scalar"); return 1; }
    det_prep *P; det_model Mo; if (pt_model(D, cbar, st, &P, &Mo, err, errlen)) return 1;
    int rc;
    if (grid) {
        qgrid_t G; rc = qgrid(&Mo, cbar, c, N, umax, &G, err, errlen);
        if (!rc) {
            /* (non-finite q: 0 at -Inf, 1 (cdf) or 0 (density) at Inf, NaN at NaN; |q| beyond the range of the grid an error) */
            for (int k = 0; k < n && !rc; k++) { double F, f; rc = ptF(&G, q[k], &F, &f, err, errlen); out[k] = kind == 2 ? F : f; }
            qgrid_free(&G);
        }
        pt_model_free(P, &Mo);
        return rc;
    }
    det_cf *F = pt_transform(&Mo, c, err, errlen);
    if (!F) { pt_model_free(P, &Mo); return 1; }
    double *E = malloc((n + 1) * sizeof(double));
    rc = 0;
    for (int k = 0; k < n && !rc; k++) {
        rc = kind == 2 ? det_pt_cdf1(F, cbar, q[k], tl, &out[k], &E[k]) : det_pt_pdf1(F, cbar, q[k], tl, &out[k], &E[k]);
        if (rc) snprintf(err, errlen, "the point-optimal statistic: the single inversion failed at q = %g", q[k]);
    }
    if (!rc) { pt_warn(fn, n, E, tl); if (errest && n > 0) memcpy(errest, E, n * sizeof(double)); }
    free(E); det_cf_free(F); pt_model_free(P, &Mo);
    return rc;
}
int dfl_det_pt_x(int kind, const dfl_design *D, int n, const double *q, double cbar, double c, int method, int N, double umax, double tol, double *out, double *errest, char *err, size_t errlen)
{
    return dfl_det_pt_start(kind, D, n, q, cbar, c, DFL_START_ZERO, 0.0, method, N, umax, tol, out, errest, err, errlen);
}
int dfl_det_pt(int kind, const dfl_design *D, int n, const double *q, double cbar, double c, int N, double umax, double *out, char *err, size_t errlen)
{
    return dfl_det_pt_x(kind, D, n, q, cbar, c, 0, N, umax, NAN, out, NULL, err, errlen);
}
int dfl_det_pt_quantile_start(const dfl_design *D, double p, double cbar, int start, double gamma0, int method, int N, double umax, double tol, double *q, double *errest, char *err, size_t errlen)
{
    det_warn_clear();
    if (!(p > 0 && p < 1)) { snprintf(err, errlen, "pt_quantile: p must lie in (0, 1)"); return 1; }
    int st; if (pt_start("pt_quantile", D, start, gamma0, -1.0, &st, err, errlen)) return 1;    /* (at the unit root the law of the weighted statistic does not depend on the start) */
    int grid; if (pt_method(method, N, umax, 0.0, &grid, err, errlen)) return 1;
    if (errest) *errest = NAN;
    det_prep *P; det_model Mo; if (pt_model(D, cbar, 0, &P, &Mo, err, errlen)) return 1;
    int rc;
    if (grid) {
        gp_defaults(&N, &umax);
        qgrid_t G; rc = qgrid(&Mo, cbar, 0.0, N, umax, &G, err, errlen);
        if (!rc) { rc = ptquantile(&G, p, 6.0, q, err, errlen); qgrid_free(&G); }
    } else {
        double tl, e; det_cf *F = NULL;
        rc = kan_tol("pt_quantile", tol, &tl, err, errlen) || !(F = pt_transform(&Mo, 0.0, err, errlen));
        if (!rc) { rc = det_pt_quantile1(F, cbar, p, tl, q, &e, err, errlen); if (!rc && errest) *errest = e; det_cf_free(F); }
    }
    pt_model_free(P, &Mo);
    return rc;
}
int dfl_det_pt_quantile_x(const dfl_design *D, double p, double cbar, int method, int N, double umax, double tol, double *q, double *errest, char *err, size_t errlen)
{
    return dfl_det_pt_quantile_start(D, p, cbar, DFL_START_ZERO, 0.0, method, N, umax, tol, q, errest, err, errlen);
}
int dfl_det_pt_quantile(const dfl_design *D, double p, double cbar, int N, double umax, double *q, char *err, size_t errlen)
{
    return dfl_det_pt_quantile_x(D, p, cbar, 0, N, umax, NAN, q, NULL, err, errlen);
}
int dfl_det_pt_power_start(const dfl_design *D, double cbar, double c, double level, int start, double gamma0, int method, int N, double umax, double tol, double *b, double *power, char *err, size_t errlen)
{
    det_warn_clear();
    if (!(level > 0 && level < 1)) { snprintf(err, errlen, "pt_power: the level must lie in (0, 1)"); return 1; }
    int st; if (pt_start("pt_power", D, start, gamma0, c, &st, err, errlen)) return 1;
    int grid; if (pt_method(method, N, umax, c, &grid, err, errlen)) return 1;
    double tl = NAN, e;
    if (grid) gp_defaults(&N, &umax);
    else if (kan_tol("pt_power", tol, &tl, err, errlen)) return 1;
    if (!isfinite(c)) { snprintf(err, errlen, "the point-optimal statistic: c must be a finite real scalar"); return 1; }
    /* the critical value from the law at the unit root with the zero start, the power from that at c with the start */
    det_prep *P0, *Pc; det_model M0, Mc;
    if (pt_model(D, cbar, 0, &P0, &M0, err, errlen)) return 1;
    int own = st != 0, rc = own ? pt_model(D, cbar, st, &Pc, &Mc, err, errlen) : 0;
    if (rc) { pt_model_free(P0, &M0); return 1; }
    const det_model *Mp = own ? &Mc : &M0;
    if (grid) {
        qgrid_t G; rc = qgrid(&M0, cbar, 0.0, N, umax, &G, err, errlen);
        if (!rc) {
            rc = ptquantile(&G, level, 6.0, b, err, errlen); qgrid_free(&G);
            if (!rc) rc = qgrid(Mp, cbar, c, N, umax, &G, err, errlen);
            if (!rc) { double f; rc = ptF(&G, *b, power, &f, err, errlen); qgrid_free(&G); }
        }
    } else {
        det_cf *F0 = pt_transform(&M0, 0.0, err, errlen), *Fc = NULL;
        if (!F0) rc = 1;
        else {
            rc = det_pt_quantile1(F0, cbar, level, tl, b, &e, err, errlen);
            det_cf_free(F0);
            if (!rc && !(Fc = pt_transform(Mp, c, err, errlen))) rc = 1;
            if (!rc) {
                rc = det_pt_cdf1(Fc, cbar, *b, tl, power, &e);
                if (rc) snprintf(err, errlen, "pt_power: the single inversion failed at c = %g", c);
                det_cf_free(Fc);
            }
        }
    }
    if (own) pt_model_free(Pc, &Mc);
    pt_model_free(P0, &M0);
    return rc;
}
int dfl_det_pt_power_x(const dfl_design *D, double cbar, double c, double level, int method, int N, double umax, double tol, double *b, double *power, char *err, size_t errlen)
{
    return dfl_det_pt_power_start(D, cbar, c, level, DFL_START_ZERO, 0.0, method, N, umax, tol, b, power, err, errlen);
}
int dfl_det_pt_power(const dfl_design *D, double cbar, double c, double level, int N, double umax, double *b, double *power, char *err, size_t errlen)
{
    return dfl_det_pt_power_x(D, cbar, c, level, 0, N, umax, NAN, b, power, err, errlen);
}
int dfl_det_pt_envelope_start(const dfl_design *D, int n, const double *cs, double level, int start, double gamma0, int method, int N, double umax, double tol, double *out, char *err, size_t errlen)
{
    det_warn_clear();
    if (!(level > 0 && level < 1)) { snprintf(err, errlen, "pt_envelope: the level must lie in (0, 1)"); return 1; }
    if (D->first == 2 && start != DFL_START_STAT) { snprintf(err, errlen, "pt_envelope: with the first observation weighted (weight_first) the envelope is that under the stationary start: give start = stationary (2)"); return 1; }
    int st; if (pt_start("pt_envelope", D, start, gamma0, -1.0, &st, err, errlen)) return 1;
    det_warn_hold(1);
    for (int k = 0; k < n; k++) {
        if (!(cs[k] < 0)) { out[k] = isnan(cs[k]) ? NAN : level; continue; }   /* (NaN at NaN, as the classical envelope) */
        if (cs[k] == -INFINITY) { out[k] = 1.0; continue; }                     /* (the limit) */
        double b; if (dfl_det_pt_power_start(D, cs[k], cs[k], level, st, 0.0, method, N, umax, tol, &b, &out[k], err, errlen)) { det_warn_hold(0); return 1; }
    }
    det_warn_hold(0);
    return 0;
}
int dfl_det_pt_envelope_x(const dfl_design *D, int n, const double *cs, double level, int method, int N, double umax, double tol, double *out, char *err, size_t errlen)
{
    return dfl_det_pt_envelope_start(D, n, cs, level, DFL_START_ZERO, 0.0, method, N, umax, tol, out, err, errlen);
}
int dfl_det_pt_envelope(const dfl_design *D, int n, const double *cs, double level, int N, double umax, double *out, char *err, size_t errlen)
{
    return dfl_det_pt_envelope_x(D, n, cs, level, 0, N, umax, NAN, out, err, errlen);
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* prep_lm: the denominator V = int Sbar^2 of the LM statistic; |a1| (J_0(1) = a1' ell) into *a1norm */
static int det_prep_lm_(const dfl_design *D, det_prep **out, double *a1norm, char *err, size_t errlen)
{
    int np = D->np, d1 = D->deg + 1;
    dfl_design Dz = *D; Dz.first = 0;                 /* (the LM regression has one form: d(0)' b = 0 with weight_first too) */
    double *Z; int k = det_gls_directions(&Dz, &Z);
    if (k == 0) { free(Z); snprintf(err, errlen, "prep_lm: no trend function that vanishes at the origin and does not jump"); return 1; }
    det_prep *P = det_prep_new(D); P->kind = 3;
    double *Cd = malloc((size_t) np * d1 * k * sizeof(double)), *Cd1 = malloc((size_t) np * d1 * k * sizeof(double)), *Cd2 = malloc((size_t) np * d1 * k * sizeof(double));
    det_delta_blocks(D, k, Z, Cd, Cd1, Cd2);
    double *e1 = malloc(k * sizeof(double)), *e2 = malloc(k * sizeof(double)), *jl = malloc(np * sizeof(double)), *vs = malloc((size_t) np * k * sizeof(double)); int nj = 0;
    for (int j = 0; j < np - 1; j++) {
        double lam = D->br[j + 1], mxs = 0;
        det_evblk(D, k, Cd1, j + 1, lam, e1); det_evblk(D, k, Cd1, j, lam, e2);
        for (int i = 0; i < k; i++) { vs[(size_t) nj * k + i] = e1[i] - e2[i]; mxs = dmax(mxs, fabs(e1[i] - e2[i])); }
        if (mxs > 1e-12) jl[nj++] = lam;
    }
    double *F = malloc((size_t) np * d1 * 3 * k * sizeof(double));
    for (int j = 0; j < np; j++) {
        double *Fj = F + (size_t) j * d1 * 3 * k; size_t bl = (size_t) d1 * k;
        memcpy(Fj, Cd + (size_t) j * bl, bl * sizeof(double)); memcpy(Fj + bl, Cd1 + (size_t) j * bl, bl * sizeof(double)); memcpy(Fj + 2 * bl, Cd2 + (size_t) j * bl, bl * sizeof(double));
    }
    int p; double *g, *Phi;
    det_ortho_basis(D, k, 3, F, &p, &g, &Phi);
    int N = 1 + nj + p, iz = 1 + nj, k3 = 3 * k;
#define PD(a, l) Phi[(a) + (size_t) (l) * k3]
#define P1(a, l) Phi[(k + (a)) + (size_t) (l) * k3]
#define P2(a, l) Phi[(2 * k + (a)) + (size_t) (l) * k3]
    double *H0 = calloc((size_t) k * N, sizeof(double));
    det_evblk(D, k, Cd1, np - 1, 1.0, e1);
    for (int a = 0; a < k; a++) {
        H0[a] = e1[a];
        for (int i = 0; i < nj; i++) H0[a + (size_t) (1 + i) * k] = -vs[(size_t) i * k + a];
        for (int l = 0; l < p; l++) H0[a + (size_t) (iz + l) * k] = -P2(a, l);
    }
    double *Xi0 = malloc((size_t) k * k * sizeof(double));
    for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) { double s = 0; for (int l = 0; l < p; l++) s += P1(a, l) * P1(b, l); Xi0[a + b * k] = s; }
    /* Bb = Xi0 \ H0; Ba = Xi0 \ (P1 S - (P1 Pd') Bb) */
    double *Bb = malloc((size_t) k * N * sizeof(double)); memcpy(Bb, H0, (size_t) k * N * sizeof(double)); det_rsolve(k, Xi0, N, Bb);
    double *Ba = calloc((size_t) k * N, sizeof(double)), *PP = malloc((size_t) k * k * sizeof(double));
    for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) { double s = 0; for (int l = 0; l < p; l++) s += P1(a, l) * PD(b, l); PP[a + b * k] = s; }
    for (int a = 0; a < k; a++) for (int j = 0; j < N; j++) {
        double s = j >= iz ? P1(a, j - iz) : 0.0;
        for (int b = 0; b < k; b++) s -= PP[a + b * k] * Bb[b + (size_t) j * k];
        Ba[a + (size_t) j * k] = s;
    }
    det_rsolve(k, Xi0, N, Ba);
    /* W = [Bb; Ba] (2k x N), T = [Pd; P1] (2k x p): B = -(S' T' W + W' T S) + W' T T' W */
    int k2 = 2 * k;
    double *Wm = malloc((size_t) k2 * N * sizeof(double)), *Tm = malloc((size_t) k2 * imax(p, 1) * sizeof(double));
    for (int j = 0; j < N; j++) for (int a = 0; a < k; a++) { Wm[a + (size_t) j * k2] = Bb[a + (size_t) j * k]; Wm[k + a + (size_t) j * k2] = Ba[a + (size_t) j * k]; }
    for (int l = 0; l < p; l++) for (int a = 0; a < k; a++) { Tm[a + (size_t) l * k2] = PD(a, l); Tm[k + a + (size_t) l * k2] = P1(a, l); }
    double *TW = malloc((size_t) p * N * sizeof(double));          /* T' W (p x N) */
    for (int l = 0; l < p; l++) for (int j = 0; j < N; j++) { double s = 0; for (int a = 0; a < k2; a++) s += Tm[a + (size_t) l * k2] * Wm[a + (size_t) j * k2]; TW[l + (size_t) j * p] = s; }
    double *B = calloc((size_t) N * N, sizeof(double));
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        double s = 0;
        if (i >= iz) s -= TW[(i - iz) + (size_t) j * p];             /* S' T' W */
        if (j >= iz) s -= TW[(j - iz) + (size_t) i * p];             /* W' T S */
        for (int l = 0; l < p; l++) s += TW[l + (size_t) i * p] * TW[l + (size_t) j * p];
        B[i + (size_t) j * N] = s;
    }
    for (int i = 0; i < N; i++) for (int j = i + 1; j < N; j++) { double m = (B[i + (size_t) j * N] + B[j + (size_t) i * N]) / 2; B[i + (size_t) j * N] = B[j + (size_t) i * N] = m; }
    /* a1 = e_1 - Bb' delta(1) */
    det_evblk(D, k, Cd, np - 1, 1.0, e1);
    double a1n = 0;
    for (int j = 0; j < N; j++) { double s = j == 0 ? 1.0 : 0.0; for (int a = 0; a < k; a++) s -= Bb[a + (size_t) j * k] * e1[a]; a1n = dmax(a1n, fabs(s)); }
#undef PD
#undef P1
#undef P2
    P->K = k; P->p = p; P->nj = nj; P->N = N; P->g = g;
    P->jl = malloc(imax(nj, 1) * sizeof(double)); memcpy(P->jl, jl, nj * sizeof(double));
    P->A = calloc((size_t) N * N, sizeof(double)); P->A[0] = 0.5; P->B = B; P->b = calloc(N, sizeof(double));
    P->L = calloc(N, sizeof(double)); P->L[0] = 1; P->Dv = malloc(sizeof(double)); P->Dv[0] = 0.5; P->r = 1; P->rp = 1; P->rm = 0;
    P->key = det_design_key(D, NAN) ^ 0x4c4dULL; P->refs = 1;
    free(Z); free(Cd); free(Cd1); free(Cd2); free(e1); free(e2); free(jl); free(vs); free(F); free(Phi); free(H0); free(Xi0); free(Bb); free(Ba); free(PP); free(Wm); free(Tm); free(TW);
    *a1norm = a1n; *out = P;
    return 0;
}
int det_prep_lm(const dfl_design *D, det_prep **out, double *a1norm, char *err, size_t errlen)
{
    dfl_design R; int own = det_resolved(D, &R), rc = det_prep_lm_(&R, out, a1norm, err, errlen);      /* (the limit is that of the span) */
    if (own) dfl_design_free(&R);
    return rc;
}
/* span_has_constant: whether the constant function lies in the span of the regressors of D (span_has_constant of
 * DFDet.jl).  Every design is piecewise polynomial, so the question is decided on values: the regressors at 2 (deg + 1)
 * Chebyshev points of the first kind inside each piece (each evaluated with its own piece's coefficients, so that no break
 * is evaluated), the least squares fit of the constant 1 by them (Householder QR with column pivoting) and its largest
 * residual, against tol (1e-6).  For polynomial trends, breaks and dummies the residual is zero to rounding; for a function
 * design and a design from a matrix the check is made on their piecewise polynomial interpolants, so that a span that
 * contains the constant through a combination (sin^2 and cos^2, say) gives a residual at their level, far below tol.  (The
 * coefficients themselves are not compared: the high-order local Taylor coefficients of a function design carry rounding
 * of up to 1e-2, the intercept with a sine and a cosine 1.3e-2, that cancels in the values.)  K = 0: no. */
int det_span_has_constant(const dfl_design *D, double tol)
{
    int K = D->K, np = D->np, d1 = D->deg + 1, m = 2 * d1, n = np * m;
    if (K <= 0) return 0;
    double *X = malloc((size_t) n * K * sizeof(double)), *A = malloc((size_t) n * K * sizeof(double));
    double *b = malloc(n * sizeof(double)), *rd = malloc(K * sizeof(double)), *cf = calloc(K, sizeof(double)), *beta = calloc(K, sizeof(double));
    int *perm = malloc(K * sizeof(int));
    for (int j = 0; j < np; j++) {
        double a = D->br[j], e = D->br[j + 1], off = D->loc ? a : 0.0;
        const double *Cj = D->C + (size_t) j * d1 * K;
        for (int k = 0; k < m; k++) {
            double u = (a + e) / 2 + (e - a) / 2 * cos(M_PI * (k + 0.5) / m) - off;
            for (int i = 0; i < K; i++) {
                double s = 0; for (int l = d1 - 1; l >= 0; l--) s = s * u + Cj[l + (size_t) i * d1];
                X[(size_t) j * m + k + (size_t) i * n] = s;
            }
        }
    }
    memcpy(A, X, (size_t) n * K * sizeof(double));
    det_qrp(n, K, A, perm, rd);
    for (int i = 0; i < n; i++) b[i] = 1.0;
    int kk = K < n ? K : n, rk = 0;
    for (int j = 0; j < kk; j++) {          /* Q' 1, the Householder vectors below the diagonal of A (v_j = A[j:n, j]) */
        double vn = 0, d = 0;
        for (int i = j; i < n; i++) { vn += A[i + (size_t) j * n] * A[i + (size_t) j * n]; d += A[i + (size_t) j * n] * b[i]; }
        if (vn == 0) continue;
        d = 2 * d / vn; for (int i = j; i < n; i++) b[i] -= d * A[i + (size_t) j * n];
    }
    /* the numerical rank (the diagonal of R against kk eps |R_11|, as the pivoted QR solve of Julia), then R c = (Q' 1)_1..rk */
    double rtol = kk * DBL_EPSILON * fabs(rd[0]);
    while (rk < kk && fabs(rd[rk]) > rtol) rk++;
    for (int j = rk - 1; j >= 0; j--) {
        double s = b[j]; for (int l = j + 1; l < rk; l++) s -= A[j + (size_t) l * n] * cf[l];
        cf[j] = s / rd[j];
    }
    for (int j = 0; j < rk; j++) beta[perm[j]] = cf[j];
    double res = 0;
    for (int i = 0; i < n; i++) { double s = -1.0; for (int l = 0; l < K; l++) s += X[i + (size_t) l * n] * beta[l]; res = dmax(res, fabs(s)); }
    free(X); free(A); free(b); free(rd); free(cf); free(beta); free(perm);
    return res <= tol;
}
static int lmprep(const dfl_design *D, det_prep **P, char *err, size_t errlen)
{
    double a1;
    /* (the limit -1/(2 sqrt V) of prep_lm holds only for trend functions whose span contains the constant: the LM regression
     * estimates the level from the first observation; r alone, r with e^r, a level dummy with r gave the limit of the
     * linear trend) */
    if (!det_span_has_constant(D, 1e-6)) { snprintf(err, errlen, "%s does not contain it", DET_LM_CONST_MSG); return 1; }
    if (det_prep_lm(D, P, &a1, err, errlen)) return 1;
    if (!(a1 < 1e-9)) { det_prep_free(*P); snprintf(err, errlen, "the LM statistic: the law of -1/(2 sqrt V) needs a linear trend among the trend functions (J_0(1) does not vanish)"); return 1; }
    return 0;
}
static double lmV(const det_path *CP, double v) { return 1 - det_vsum(CP, v, 1); }
/* the outer contour of the LM statistic's V (lmpath): the path of the law of V alone (det_v_path_prep), which above the unit
 * root replaces the vertical line of the t-ratio's path by a hyperbola (on the line P(V <= y) was off by 6e-3 at c = 5 with a
 * linear trend, and F exceeded 1); c at most DET_LM_CMAX */
static det_path *lmpath(det_prep *P, double c, char *err, size_t errlen)
{
    if (!isfinite(c)) { snprintf(err, errlen, "the LM statistic: c must be a finite real scalar"); return NULL; }
    if (c > DET_LM_CMAX) { snprintf(err, errlen, "the LM statistic: c must be at most %g (above, its distribution is not computed accurately: off by 2e-7 at c = 12 and by 3e-5 at c = 15)", DET_LM_CMAX); return NULL; }
    return det_v_path_prep(P, 0, 0.0, c, err, errlen);
}
int dfl_det_lm_cdf(const dfl_design *D, int n, const double *x, double c, double *out, char *err, size_t errlen)
{
    det_warn_clear();
    det_prep *P; if (lmprep(D, &P, err, errlen)) return 1;
    det_path *CP = lmpath(P, c, err, errlen);
    det_prep_release(P);
    if (!CP) return 1;
    for (int k = 0; k < n; k++) out[k] = isnan(x[k]) ? NAN : x[k] >= 0 ? 1.0 : x[k] == -INFINITY ? 0.0 : lmV(CP, 1 / (4 * x[k] * x[k]));
    det_path_release(CP);
    return 0;
}
static double lm_q(const det_path *CP, double p)
{
    double lo = 1e-6, hi = 2.0;
    while (lmV(CP, hi) < p) hi *= 2;
    for (int i = 0; i < 70; i++) { double m = sqrt(lo * hi); if (lmV(CP, m) > p) hi = m; else lo = m; }
    return -0.5 / sqrt(sqrt(lo * hi));
}
int dfl_det_lm_quantile(const dfl_design *D, double p, double c, double *q, char *err, size_t errlen)
{
    det_warn_clear();
    if (!(p > 0 && p < 1)) { snprintf(err, errlen, "lm_quantile: p must lie in (0, 1)"); return 1; }
    det_prep *P; if (lmprep(D, &P, err, errlen)) return 1;
    det_path *CP = lmpath(P, c, err, errlen);
    det_prep_release(P);
    if (!CP) return 1;
    *q = lm_q(CP, p);
    det_path_release(CP);
    return 0;
}
int dfl_det_lm_power(const dfl_design *D, int n, const double *cs, double level, double *q, double *out, char *err, size_t errlen)
{
    if (!(level > 0 && level < 1)) { det_warn_clear(); snprintf(err, errlen, "lm_power: the level must lie in (0, 1)"); return 1; }
    if (dfl_det_lm_quantile(D, level, 0.0, q, err, errlen)) return 1;
    det_prep *P; if (lmprep(D, &P, err, errlen)) return 1;
    int rc = 0;
    for (int k = 0; k < n && !rc; k++) {
        det_path *CP = lmpath(P, cs[k], err, errlen);
        if (!CP) { rc = 1; break; }
        out[k] = lmV(CP, 1 / (4 * *q * *q));
        det_path_release(CP);
    }
    det_prep_release(P);
    return rc;
}

/* ---------------------------------------------------------------------------------------------------------------- */
int dfl_det_mza_cdf(const dfl_design *D, int n, const double *y, double c, double gls, const dfl_det_opts *o0, double *out, char *err, size_t errlen)
{
    dfl_det_opts o; if (o0) o = *o0; else dfl_det_defaults(&o);
    o.gls = isnan(gls) ? -13.5 : gls;
    return dfl_det_coef(2, D, n, y, c, &o, out, err, errlen);
}
int dfl_det_mza_quantile(const dfl_design *D, double p, double c, double gls, double y0, double tol, const dfl_det_opts *o0, double *q, char *err, size_t errlen)
{
    dfl_det_opts o; if (o0) o = *o0; else dfl_det_defaults(&o);
    o.gls = isnan(gls) ? -13.5 : gls;
    return dfl_det_coef_quantile(D, 1, &p, c, isnan(y0) ? -20.0 : y0, tol, &o, q, err, errlen);
}
static int msb_start(const char *fn, int start, double gamma0, double c, char *err, size_t errlen)
{
    if (start < 0 || start > 2) { snprintf(err, errlen, "%s: start must be zero (0), fixed (1) or stationary (2)", fn); return 1; }
    if (!isfinite(gamma0)) { snprintf(err, errlen, "%s: gamma0 must be a finite real scalar", fn); return 1; }
    if (start == 2 && c >= 0) { snprintf(err, errlen, "%s: the stationary start needs c < 0", fn); return 1; }
    return 0;
}
int dfl_det_msb_cdf_start(const dfl_design *D, int n, const double *x, double c, double gls, int start, double gamma0, double *out, char *err, size_t errlen)
{
    det_warn_clear();
    if (!isfinite(c)) { snprintf(err, errlen, "c must be a finite real scalar"); return 1; }
    if (msb_start("msb_cdf", start, gamma0, c, err, errlen)) return 1;
    double cb = isnan(gls) ? -13.5 : gls;
    det_path *CP = det_v_path(D, cb, start, gamma0, c, NAN, 1.0, err, errlen);
    if (!CP) return 1;
    /* (NaN at NaN, not passed on to the sum; 0 at x <= 0 and at -Inf, 1 at Inf) */
    for (int k = 0; k < n; k++) out[k] = isnan(x[k]) ? NAN : x[k] <= 0 ? 0.0 : isinf(x[k]) ? 1.0 : 1 - det_vsum(CP, x[k] * x[k], 1);
    det_path_release(CP);
    return 0;
}
int dfl_det_msb_quantile_start(const dfl_design *D, double p, double c, double gls, int start, double gamma0, double *q, char *err, size_t errlen)
{
    det_warn_clear();
    if (!(p > 0 && p < 1)) { snprintf(err, errlen, "msb_quantile: p must lie in (0, 1)"); return 1; }
    if (!isfinite(c)) { snprintf(err, errlen, "c must be a finite real scalar"); return 1; }
    if (msb_start("msb_quantile", start, gamma0, c, err, errlen)) return 1;
    double cb = isnan(gls) ? -13.5 : gls;
    det_path *CP = det_v_path(D, cb, start, gamma0, c, NAN, 1.0, err, errlen);
    if (!CP) return 1;
    double lo = 1e-4, hi = 1.0;
    while (1 - det_vsum(CP, hi, 1) < p) hi *= 2;
    for (int i = 0; i < 60; i++) { double m = (lo + hi) / 2; if (1 - det_vsum(CP, m, 1) > p) hi = m; else lo = m; }
    *q = sqrt((lo + hi) / 2);
    det_path_release(CP);
    return 0;
}
int dfl_det_msb_cdf(const dfl_design *D, int n, const double *x, double c, double gls, double *out, char *err, size_t errlen)
{
    return dfl_det_msb_cdf_start(D, n, x, c, gls, DFL_START_ZERO, 0.0, out, err, errlen);
}
int dfl_det_msb_quantile(const dfl_design *D, double p, double c, double gls, double *q, char *err, size_t errlen)
{
    return dfl_det_msb_quantile_start(D, p, c, gls, DFL_START_ZERO, 0.0, q, err, errlen);
}
