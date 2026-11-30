/* dfl_det_step.c: volatility and persistence regimes at a cost linear in their number (a port of src/DFDet_step.jl of
 * DFLimit.jl): the transform of the limit by two sweeps over the regimes (StepModel; the model itself is built and cached
 * beside the volatility model in dfl_det_path.c, det_step_model), its t_*, the threshold DFL_STEP_MIN of the choice of the
 * model in det_vol_args, and the variance profile estimated from a series with one regime per observation
 * (variance_profile).
 *
 * The model of src/DFDet_vol.jl (dfl_det_mgf.c) carries the value of the path at every regime date as a functional, because
 * its reference process changes its mean reversion at every date and each change leaves a tilt of rank one there: one
 * evaluation of its transform costs the cube of the number of regimes.  Here the transform has the design's own
 * functionals only, ell = (J(1), J at the dates where the trend functions jump, z = int g J, and J(0) with a normal start),
 * and the law of the path enters through the linear system of the lead paper (the differential equation of its section on
 * the joint moment generating function).  In the variables u = (psi_E, chi_E) = (psi, chi) exp(int c) it is
 * u' = [c omega^2; -2t -c] u, with constant coefficients on every regime, so that a step of length x is the matrix
 * cosh(theta x) I + sinh(theta x)/theta [c omega^2; -2t -c], theta^2 = c^2 - 2 t omega^2.  Psi is the first component of the
 * solution from (1, b_1) at r = 1 (backward), F that of the solution from (v_0, 1) at r = 0 (forward); their Wronskian W =
 * Psi(0) - v_0 chi_E(0) is constant, and the covariance kernel of the reference law is the Green's function
 * Cov{J(r), J(u)} = F(r) Psi(u)/W, r <= u.  With the running integrals H_j(a) = int_0^a g_j F and T_j(a) = int_a^1 g_j Psi,
 *
 *     Cov{J(a), J(b)} = F(a) Psi(b)/W (a <= b),    Cov{J(a), z_j} = {Psi(a) H_j(a) + F(a) T_j(a)}/W,
 *     Cov{z_i, z_j} = (1/W) int (g_i H_j + g_j H_i) Psi,    D(s,t) = e^{int c} W det{I - 2 (sA + tB - b_1/2 E_11) Sigma}.
 *
 * b_1 = 0 is the statement of the paper; any other terminal value gives the same D, and the code takes a complex b_1 of the
 * size of the reference process's, for which W has no zero at a real t (the kernel in the form psi(r) psi(u) int omega^2/psi^2
 * divides by psi along the path, which comes close to zero at scattered complex t).  One evaluation is a backward and a
 * forward sweep over the regimes (cut at the breaks of the design, and into sub-steps with |theta| h <= STEP_HMAX far out on
 * the contour), both solutions carried with a logarithmic scale; Gauss-Legendre with STEP_NQ nodes on a sub-step and, nested,
 * for the integrals inside it.  Everything downstream is the engine's code, as for the volatility model: the outer contour
 * (cpath, through det_tm), the inner integrals, the rules, the checked computation and the quantile search. */
#include "dfl_det_int.h"
#include <limits.h>

/* the number of regimes from which det_vol_args takes the model by two sweeps (STEP_MIN of DFDet_step.jl: the smallest
 * number at which a first value was faster by two sweeps in each of six cases there, 1.4 to 2 times at 6 regimes, 15 to 22
 * times at 16 and 100 to 160 times at 32; INT_MAX turns the route off, 2 takes it for every path) */
int DFL_STEP_MIN = 6;
/* the Gauss-Legendre nodes per sub-step and the largest |theta| h of a sub-step of the two sweeps (STEP_NQ, STEP_HMAX) */
#define STEP_NQ 8
#define STEP_HMAX 1.0

/* ---------------------------------------------------------------------------------------------------------------- */
/* the work space */
static int sw_grow(det_swork *W, int K)
{
    if (K <= W->cap) return 0;
    int nc = W->cap ? W->cap : 256, p = imax(W->VM->P->p, 1);
    while (nc < K) nc *= 2;
#define GROW(f, T, m) do { T *q_ = realloc(W->f, (size_t) (m) * nc * sizeof(T)); if (!q_) return 1; W->f = q_; } while (0)
    GROW(cs, double, 1); GROW(ws, double, 1); GROW(hs, double, 1); GROW(rs, double, 1); GROW(Lb, double, 1);
    GROW(ths, cdouble, 1); GROW(pb, cdouble, 1); GROW(xb, cdouble, 1); GROW(Tb, cdouble, p); GROW(pcs, int, 1); GROW(js, int, 1);
#undef GROW
    W->cap = nc;
    return 0;
}
int det_swork_init(det_swork *W, const det_vmodel *VM)
{
    memset(W, 0, sizeof *W);
    W->VM = VM; W->nq = STEP_NQ; W->z = det_gl(STEP_NQ, &W->w);
    const det_prep *P = VM->P;
    int p = imax(P->p, 1), N = VM->N, r = imax(VM->r, 1), np = P->nj + 2;
    W->T = malloc(3 * p * sizeof(cdouble)); W->g = malloc(p * sizeof(double));
    W->pa = malloc(np * sizeof(double)); W->pf = malloc(np * sizeof(cdouble)); W->pidx = malloc(np * sizeof(int));
    W->S = malloc(((size_t) 2 * N * N + (size_t) N * r + (size_t) r * r + N) * sizeof(cdouble));
    W->piv = malloc(N * sizeof(int));
    if (!W->T || !W->g || !W->pa || !W->pf || !W->pidx || !W->S || !W->piv) { det_swork_free(W); return 1; }
    W->H = W->T + p; W->I1 = W->H + p;
    W->M = W->S + (size_t) N * N; W->X = W->M + (size_t) N * N; W->Hm = W->X + (size_t) N * r; W->v1 = W->Hm + (size_t) r * r;
    return sw_grow(W, 256);
}
void det_swork_free(det_swork *W)
{
    free(W->cs); free(W->ws); free(W->hs); free(W->rs); free(W->Lb); free(W->ths); free(W->pb); free(W->xb); free(W->Tb);
    free(W->pcs); free(W->js); free(W->T); free(W->g); free(W->pa); free(W->pf); free(W->pidx); free(W->S); free(W->piv);
    memset(W, 0, sizeof *W);
}

/* cosh z and sinh z together (the formulas of Julia's cosh and sinh of a complex argument) */
static inline void step_chsh(cdouble z, cdouble *ch, cdouble *sh)
{
    double a = creal(z), b = cimag(z), ca = cosh(a), sa = sinh(a), cb = cos(b), sb = sin(b);
    *ch = CPX(ca * cb, sa * sb); *sh = CPX(sa * cb, ca * sb);
}
/* cosh(theta x) and sinh(theta x)/theta (x itself for |theta| < 1e-8: step_shc), ith = 1/theta */
static inline void step_cs(cdouble th, cdouble ith, int th0, double x, cdouble *ch, cdouble *shc)
{
    cdouble sh; step_chsh(cscale(x, th), ch, &sh);
    *shc = th0 ? CPX(x, 0) : cmul(sh, ith);
}
/* the basis functions g_1..g_p of the prepared design at r on its piece j (step_g!) */
static inline void step_g(double *g, const det_prep *P, int j, double r)
{
    int D1 = P->gdeg + 1, p = P->p;
    const double *gj = P->g + (size_t) j * D1 * p;
    double x = r - P->off[j];
    for (int i = 0; i < p; i++) g[i] = evalpoly(x, gj + (size_t) i * D1, D1);
}
/* a point functional J(a) at the left end of sub-step k (position idx in ell): its covariances with the earlier points, with
 * itself and with z, from the forward solution (log scale a, value pf, the integrals W->H) and the stored backward one
 * (step_point!) */
static void step_point(det_swork *W, int k, int idx, double a, cdouble pf, double L0, cdouble Wr)
{
    const det_vmodel *M = W->VM; const det_prep *P = M->P;
    int N = M->N, p = P->p, iz0 = 1 + P->nj;
    cdouble *S = W->S;
    W->pa[W->npt] = a; W->pf[W->npt] = pf; W->pidx[W->npt] = idx; W->npt++;
    for (int m = 0; m < W->npt; m++)
        S[W->pidx[m] + (size_t) idx * N] = cdiv(cmul(cscale(exp(W->pa[m] + W->Lb[k] - L0), W->pf[m]), W->pb[k]), Wr);
    cdouble e = cdiv(CPX(exp(a + W->Lb[k] - L0), 0), Wr);
    for (int i = 0; i < p; i++) S[idx + (size_t) (iz0 + i) * N] = cmul(e, cadd(cmul(W->pb[k], W->H[i]), cmul(pf, W->Tb[i + (size_t) k * p])));
}

/* the two sweeps at t (step_parts!) */
int det_step_sweeps(det_swork *W, cdouble t, int lit, cdouble *lwout, cdouble *b1out)
{
    const det_vmodel *M = W->VM; const det_prep *P = M->P;
    int p = P->p, iz0 = 1 + P->nj, N = M->N, nq = W->nq, n = M->np;
    const double *z = W->z, *w = W->w;
    cdouble *S = W->S;
    for (size_t i = 0; i < (size_t) N * N; i++) S[i] = DZERO;
    /* the sub-steps: the steps cut so that |theta| h <= STEP_HMAX */
    int K = 0;
    for (int i = 0; i < n; i++) {
        double ci = M->c[i], w2 = M->om2[i];
        cdouble th = csq(CPX(ci * ci - 2 * creal(t) * w2, -(2 * cimag(t) * w2)));
        int ns = imax(1, (int) ceil(cabs(th) * M->L[i] / STEP_HMAX));
        double h = M->L[i] / ns;
        if (sw_grow(W, K + ns)) return 1;
        for (int m = 0; m < ns; m++, K++) {
            W->cs[K] = ci; W->ws[K] = w2; W->hs[K] = h; W->ths[K] = th; W->pcs[K] = M->pc[i]; W->rs[K] = M->r0[i] + m * h;
            W->js[K] = m == 0 ? M->jidx[i] : 0;
        }
    }
    /* (the terminal value: complex, of the size of the reference process's at the average variance one; not the last
     * regime's own -(c + theta)/omega^2, which a last regime of negligible variance would send to infinity) */
    double cn = M->c[n - 1];
    cdouble b1 = lit ? DZERO : cmul(CPX(-1, -0.5), caddr(det_theta(cn, t), cn));
    cdouble *T = W->T, *H = W->H, *I1 = W->I1; double *g = W->g;
    cdouble t2 = cscale(-2, t);
    for (int i = 0; i < p; i++) T[i] = DZERO;
    /* backward: Psi and the tails T_j at the left end of every sub-step */
    cdouble pp = DONE, x = b1; double L = 0;
    for (int k = K - 1; k >= 0; k--) {
        double c = W->cs[k], w2 = W->ws[k], h = W->hs[k], rR = W->rs[k] + h; int j = W->pcs[k];
        cdouble th = W->ths[k], ith = DZERO, ch, shc; int th0 = cabs(th) < 1e-8;
        if (!th0) ith = cinv(th);
        cdouble fb = cadd(cscale(c, pp), cscale(w2, x));
        for (int q = 0; q < nq; q++) {
            double y = h * z[q];
            step_cs(th, ith, th0, y, &ch, &shc);
            cdouble v = cscale(h * w[q], csub(cmul(ch, pp), cmul(shc, fb)));
            step_g(g, P, j, rR - y);
            for (int i = 0; i < p; i++) T[i] = cadd(T[i], cscale(g[i], v));
        }
        step_cs(th, ith, th0, h, &ch, &shc);
        cdouble pn = csub(cmul(ch, pp), cmul(shc, fb)), xn = csub(cmul(ch, x), cmul(shc, csub(cmul(t2, pp), cscale(c, x))));
        double sc = dmax(cabs(pn), cabs(xn));
        pp = cdivr(pn, sc); x = cdivr(xn, sc); L += log(sc);
        for (int i = 0; i < p; i++) { T[i] = cdivr(T[i], sc); W->Tb[i + (size_t) k * p] = T[i]; }
        W->pb[k] = pp; W->xb[k] = x; W->Lb[k] = L;
    }
    double L0 = W->Lb[0];
    cdouble Wr = csub(W->pb[0], cscale(M->v0, W->xb[0]));      /* the Wronskian is e^{L0} Wr */
    /* forward: F, the integrals H_j, and the entries of Sigma */
    cdouble pf = CPX(M->v0, 0), xf = DONE; double a = 0;
    for (int i = 0; i < p; i++) H[i] = DZERO;
    W->npt = 0;
    if (M->start == 2) step_point(W, 0, N - 1, a, pf, L0, Wr);
    for (int k = 0; k < K; k++) {
        if (W->js[k] > 0) step_point(W, k, W->js[k], a, pf, L0, Wr);
        double c = W->cs[k], w2 = W->ws[k], h = W->hs[k], rl = W->rs[k]; int j = W->pcs[k];
        cdouble th = W->ths[k], ith = DZERO, ch, shc; int th0 = cabs(th) < 1e-8;
        if (!th0) ith = cinv(th);
        cdouble fbk = cadd(cscale(c, W->pb[k]), cscale(w2, W->xb[k])), ff = cadd(cscale(c, pf), cscale(w2, xf));
        cdouble fac = cdiv(CPX(exp(a + W->Lb[k] - L0), 0), Wr);
        for (int q = 0; q <= nq; q++) {
            double xq = q < nq ? h * z[q] : h;
            for (int i = 0; i < p; i++) I1[i] = DZERO;
            for (int m = 0; m < nq; m++) {                        /* int_0^xq g F (scaled by e^a) */
                double xm = xq * z[m];
                step_cs(th, ith, th0, xm, &ch, &shc);
                cdouble v = cscale(xq * w[m], cadd(cmul(ch, pf), cmul(shc, ff)));
                step_g(g, P, j, rl + xm);
                for (int i = 0; i < p; i++) I1[i] = cadd(I1[i], cscale(g[i], v));
            }
            if (q < nq) {
                step_cs(th, ith, th0, xq, &ch, &shc);
                cdouble wt = cmul(cscale(h * w[q], fac), cadd(cmul(ch, W->pb[k]), cmul(shc, fbk)));
                step_g(g, P, j, rl + xq);
                for (int i2 = 0; i2 < p; i2++) for (int i1 = 0; i1 <= i2; i1++) {
                    cdouble u = cadd(cscale(g[i1], cadd(H[i2], I1[i2])), cscale(g[i2], cadd(H[i1], I1[i1])));
                    size_t o = (size_t) (iz0 + i1) + (size_t) (iz0 + i2) * N;
                    S[o] = cadd(S[o], cmul(wt, u));
                }
            }
        }
        step_cs(th, ith, th0, h, &ch, &shc);
        cdouble pn = cadd(cmul(ch, pf), cmul(shc, ff)), xn = cadd(cmul(ch, xf), cmul(shc, csub(cmul(t2, pf), cscale(c, xf))));
        double sc = dmax(cabs(pn), cabs(xn));
        pf = cdivr(pn, sc); xf = cdivr(xn, sc); a += log(sc);
        for (int i = 0; i < p; i++) H[i] = cdivr(cadd(H[i], I1[i]), sc);
    }
    /* the point r = 1: Psi(1) = 1, T(1) = 0 */
    cdouble e1 = cdiv(CPX(exp(a - L0), 0), Wr);
    for (int m = 0; m < W->npt; m++) S[W->pidx[m]] = cdiv(cscale(exp(W->pa[m] - L0), W->pf[m]), Wr);
    S[0] = cmul(e1, pf);
    for (int i = 0; i < p; i++) S[(size_t) (iz0 + i) * N] = cmul(e1, H[i]);
    /* (each pair was written on one side of the diagonal) */
    for (int jj = 0; jj < N; jj++) for (int ii = 0; ii <= jj; ii++) {
        cdouble u = S[ii + (size_t) jj * N], l = S[jj + (size_t) ii * N];
        cdouble v = (creal(u) != 0 || cimag(u) != 0) ? u : l;
        S[ii + (size_t) jj * N] = v; S[jj + (size_t) ii * N] = v;
    }
    *lwout = caddr(clog(Wr), L0);
    if (b1out) *b1out = b1;
    return 0;
}

/* M = I - 2 (s A + t B - b_1/2 E_11) Sigma into W->M */
static void step_buildM(det_swork *W, cdouble s, int hasA, cdouble t, cdouble b1)
{
    const det_vmodel *VM = W->VM;
    int N = VM->N;
    cdouble *M = W->M; const cdouble *S = W->S;
    for (size_t i = 0; i < (size_t) N * N; i++) M[i] = DZERO;
    for (int k = 0; k < N; k++) for (int i = 0; i < N; i++) {
        cdouble q = cscale(VM->B[i + (size_t) k * N], t);
        if (hasA) q = cadd(cscale(VM->A[i + (size_t) k * N], s), q);
        if (i == 0 && k == 0) q = csub(q, cscale(0.5, b1));
        if (creal(q) == 0 && cimag(q) == 0) continue;
        for (int j = 0; j < N; j++) M[i + (size_t) j * N] = cadd(M[i + (size_t) j * N], cmul(q, S[k + (size_t) j * N]));
    }
    for (size_t i = 0; i < (size_t) N * N; i++) M[i] = cscale(-2, M[i]);
    for (int i = 0; i < N; i++) M[i + (size_t) i * N] = caddr(M[i + (size_t) i * N], 1);
}
/* mgfparts of a StepModel: log D_V(t) = int c + log W + log det{I - 2 (t B - b_1/2 E_11) Sigma} (the imaginary part not
 * reduced) and the reciprocal roots mu_k of D(., t), the eigenvalues of 2 Dv L' Sigma M0^{-1} L */
int det_step_parts(det_swork *W, cdouble t, cdouble *ld, cdouble *mu)
{
    const det_vmodel *VM = W->VM;
    int N = VM->N, r = VM->r, odd;
    cdouble lw, b1;
    if (det_step_sweeps(W, t, 0, &lw, &b1)) return 1;
    step_buildM(W, DZERO, 0, t, b1);
    det_clu(N, W->M, W->piv, &odd);
    *ld = cadd(caddr(lw, VM->C1), det_clogdet(N, W->M, odd));
    if (!mu) return 0;
    /* H = 2 Dv L' S M0^{-1} L */
    for (int k = 0; k < r; k++) {
        cdouble *xk = W->X + (size_t) k * N;
        for (int i = 0; i < N; i++) xk[i] = CPX(VM->Lx[i + (size_t) k * N], 0);
        det_csolve(N, W->M, W->piv, xk);
    }
    const cdouble *S = W->S;
    for (int l = 0; l < r; l++) {
        const cdouble *xl = W->X + (size_t) l * N;
        for (int i = 0; i < N; i++) { cdouble s = DZERO; for (int j = 0; j < N; j++) s = cadd(s, cmul(S[i + (size_t) j * N], xl[j])); W->v1[i] = s; }
        for (int k = 0; k < r; k++) {
            cdouble s = DZERO; for (int i = 0; i < N; i++) s = cadd(s, cscale(VM->Lx[i + (size_t) k * N], W->v1[i]));
            W->Hm[k + (size_t) l * r] = cscale(2 * VM->Dv[k], s);
        }
    }
    return det_ceigvals(r, W->Hm, mu);
}
/* D(s, t) by two sweeps (step_dval) */
cdouble det_step_dval(const det_vmodel *VM, cdouble s, cdouble t, int lit)
{
    det_swork W; int odd;
    if (det_swork_init(&W, VM)) return CPX(NAN, NAN);
    cdouble lw, b1, d = CPX(NAN, NAN);
    if (!det_step_sweeps(&W, t, lit, &lw, &b1)) {
        step_buildM(&W, s, 1, t, b1);
        det_clu(VM->N, W.M, W.piv, &odd);
        d = cmul(cexp(caddr(lw, VM->C1)), det_cdet(VM->N, W.M, odd));
    }
    det_swork_free(&W);
    return d;
}

/* t_* of the model by two sweeps (tstar of a StepModel): D_V(t) = prod_k (1 - 2 t lambda_k) with lambda_k >= 0 falls from one
 * to zero on [0, t_*], so a scan from zero (steps of 0.05, then of 2% of t) stops at the first value that is not positive
 * (bisection) or that exceeds the one before: then two zeros, or a double one, lie behind, and the minimum over the last
 * two steps (golden section) is either negative (bisection for the first zero) or zero (a double zero).  Some 150 to 250
 * evaluations of the transform, without its reciprocal roots */
typedef struct { det_swork W; int fail; } ts_ctx;
static double ts_f(ts_ctx *o, double t)
{
    cdouble ld;
    if (det_step_parts(&o->W, CPX(t, 0), &ld, NULL)) { o->fail = 1; return NAN; }
    return creal(cexp(ld));
}
static double ts_bisect(ts_ctx *o, double a, double b)
{
    for (int it = 0; it < 100; it++) {
        double mid = (a + b) / 2;
        if (ts_f(o, mid) > 0) a = mid; else b = mid;
        if (b - a < 1e-13 * b) break;
    }
    return (a + b) / 2;
}
static double ts_golden(ts_ctx *o, double a, double b)
{
    double g = (sqrt(5.0) - 1) / 2, x1 = b - g * (b - a), x2 = a + g * (b - a), f1 = ts_f(o, x1), f2 = ts_f(o, x2);
    for (int it = 0; it < 80; it++) {
        if (f1 < f2) { b = x2; x2 = x1; f2 = f1; x1 = b - g * (b - a); f1 = ts_f(o, x1); }
        else { a = x1; x1 = x2; f1 = f2; x2 = a + g * (b - a); f2 = ts_f(o, x2); }
    }
    return (a + b) / 2;
}
int det_step_tstar(const det_vmodel *VM, double *tsout, int *mult, char *err, size_t errlen)
{
    ts_ctx o; o.fail = 0;
    if (det_swork_init(&o.W, VM)) { snprintf(err, errlen, "out of memory"); return 1; }
    double tpp = 0, tprev = 0, fprev = 1, t = 0.05, res = NAN; int m = 0;
    while (t < 1e7 && !o.fail) {
        double ft = ts_f(&o, t);
        if (o.fail) break;
        if (ft <= 0) { res = ts_bisect(&o, tprev, t); m = 1; break; }
        if (ft > fprev) {
            double tm = ts_golden(&o, tpp, t);
            if (ts_f(&o, tm) < 0) { res = ts_bisect(&o, tpp, tm); m = 1; } else { res = tm; m = 2; }
            break;
        }
        tpp = tprev; tprev = t; fprev = ft; t += dmax(0.05, 0.02 * t);
    }
    det_swork_free(&o.W);
    if (o.fail) { snprintf(err, errlen, "tstar: the transform by two sweeps failed (out of memory)"); return 1; }
    if (m == 0) { snprintf(err, errlen, "tstar: no zero of D_V of the model by two sweeps below 1e7"); return 1; }
    *tsout = res; if (mult) *mult = m;
    return 0;
}

/* =====================================================================================================================
 * The variance profile estimated from a series: one regime per observation (variance_profile of DFDet_step.jl)
 * ===================================================================================================================== */
/* the residual of v (m values) on the k columns of Z (m x k, overwritten) by least squares, with columns that depend on the
 * others dropped (Householder QR with column pivoting: the columns whose diagonal entry of R exceeds 1e-10 times the largest,
 * profile_resid); into out */
static int prof_resid(int m, int k, double *Z, const double *v, double *out)
{
    memcpy(out, v, m * sizeof(double));
    if (k == 0) return 0;
    int *perm = malloc(k * sizeof(int)); double *rd = malloc(k * sizeof(double));
    if (!perm || !rd) { free(perm); free(rd); return 1; }
    det_qrp(m, k, Z, perm, rd);
    int kk = imin(k, m), r = 0;
    double d1 = fabs(rd[0]);
    for (int j = 0; j < kk; j++) if (fabs(rd[j]) > 1e-10 * d1) r++;
    /* (Q_r' v: the first r reflections, whose vectors det_qrp leaves in the columns of Z on and below the diagonal; their
     * components zeroed, then Q_r applied back: v - Q_r Q_r' v) */
    double *vn = malloc(imax(r, 1) * sizeof(double));
    for (int j = 0; j < r; j++) { double s = 0; for (int i = j; i < m; i++) s += Z[i + (size_t) j * m] * Z[i + (size_t) j * m]; vn[j] = s; }
    for (int j = 0; j < r; j++) {
        if (!(vn[j] > 0)) continue;
        double d = 0; for (int i = j; i < m; i++) d += Z[i + (size_t) j * m] * out[i];
        d = 2 * d / vn[j]; for (int i = j; i < m; i++) out[i] -= d * Z[i + (size_t) j * m];
    }
    for (int j = 0; j < r; j++) out[j] = 0;
    for (int j = r - 1; j >= 0; j--) {
        if (!(vn[j] > 0)) continue;
        double d = 0; for (int i = j; i < m; i++) d += Z[i + (size_t) j * m] * out[i];
        d = 2 * d / vn[j]; for (int i = j; i < m; i++) out[i] -= d * Z[i + (size_t) j * m];
    }
    free(perm); free(rd); free(vn);
    return 0;
}
static int cmp_int_desc(const void *a, const void *b) { int x = *(const int *) a, y = *(const int *) b; return (x < y) - (x > y); }
int dfl_variance_profile(int n, const double *y, const dfl_design *D, int lags, int residuals, double *breaks, double *omega, char *err, size_t errlen)
{
    if (residuals != DFL_PROFILE_NULL && residuals != DFL_PROFILE_LEVEL) { snprintf(err, errlen, "variance_profile: residuals must be null (DFL_PROFILE_NULL, the unit root imposed) or level (DFL_PROFILE_LEVEL, the regression with the lagged level)"); return 1; }
    int k = lags;
    if (k < 0) { snprintf(err, errlen, "variance_profile: lags must not be negative"); return 1; }
    if (!D) { snprintf(err, errlen, "variance_profile: no design"); return 1; }
    for (int i = 0; i < n; i++) if (!isfinite(y[i])) { snprintf(err, errlen, "variance_profile: the series must be finite"); return 1; }
    int K = D->K;
    if (!(n >= 2 * k + K + 6)) { snprintf(err, errlen, "variance_profile: the series has %d observations, too few for %d lags and the %d trend functions of the design", n, k, K); return 1; }
    double *X = malloc(((size_t) n * K + 1) * sizeof(double));
    if (!X) { snprintf(err, errlen, "out of memory"); return 1; }
    dfl_design_regmat(D, n, X);
    /* the observations that follow a jump of d: the first t with t/n beyond the jump date */
    det_prep *P = det_prep_cached(D, NAN, err, errlen);
    if (!P) { free(X); return 1; }
    int *jo = malloc((P->nj + 1) * sizeof(int)), njo = 0;
    for (int q = 0; q < P->nj; q++) {
        int t = (int) floor(P->jl[q] * n + 1e-9) + 1;
        if (t >= 2 && t <= n) jo[njo++] = t;
    }
    det_prep_release(P);
    double *e2 = calloc(n, sizeof(double)), *u = malloc(n * sizeof(double)), *res = malloc(n * sizeof(double)), *v = malloc(n * sizeof(double));
    int ncz = (residuals == DFL_PROFILE_NULL ? imax(K, k) : K + njo + 1 + k);
    double *Z = malloc(((size_t) n * ncz + 1) * sizeof(double));
    int rc = 0;
    if (!e2 || !u || !res || !v || !Z) { snprintf(err, errlen, "out of memory"); rc = 1; }
    if (!rc && residuals == DFL_PROFILE_NULL) {
        /* the differences on the differenced trend functions (u[i] belongs to t = i + 2, 1-based), the columns that vanish
         * dropped; then u on its own k lags */
        int m = n - 1, kz = 0;
        double sc = 1.0; for (size_t i = 0; i < (size_t) n * K; i++) sc = dmax(sc, fabs(X[i]));
        for (int jcol = 0; jcol < K; jcol++) {
            double mx = 0;
            for (int i = 0; i < m; i++) mx = dmax(mx, fabs(X[i + 1 + (size_t) jcol * n] - X[i + (size_t) jcol * n]));
            if (!(mx > 1e-12 * sc)) continue;
            for (int i = 0; i < m; i++) Z[i + (size_t) kz * m] = X[i + 1 + (size_t) jcol * n] - X[i + (size_t) jcol * n];
            kz++;
        }
        for (int i = 0; i < m; i++) v[i] = y[i + 1] - y[i];
        rc = prof_resid(m, kz, Z, v, u);
        if (!rc && k == 0) for (int i = 0; i < m; i++) e2[i + 1] = u[i] * u[i];
        else if (!rc) {
            int m2 = n - 1 - k;
            for (int i = 0; i < m2; i++) { v[i] = u[k + i]; for (int jl = 1; jl <= k; jl++) Z[i + (size_t) (jl - 1) * m2] = u[k + i - jl]; }
            rc = prof_resid(m2, k, Z, v, res);
            if (!rc) for (int i = 0; i < m2; i++) e2[k + 1 + i] = res[i] * res[i];
        }
    } else if (!rc) {
        /* the one-step regression of the differences on d(t/n), an impulse for each observation that follows a jump, the
         * lagged level and k lagged differences, t = k + 2..n (1-based) */
        int m = n - k - 1, col = 0;
        for (int jcol = 0; jcol < K; jcol++, col++) for (int i = 0; i < m; i++) Z[i + (size_t) col * m] = X[(k + 1 + i) + (size_t) jcol * n];
        for (int q = 0; q < njo; q++, col++) for (int i = 0; i < m; i++) Z[i + (size_t) col * m] = (k + 2 + i) == jo[q] ? 1.0 : 0.0;
        for (int i = 0; i < m; i++) Z[i + (size_t) col * m] = y[k + i];
        col++;
        for (int jl = 1; jl <= k; jl++, col++) for (int i = 0; i < m; i++) { int t0 = k + 1 + i; Z[i + (size_t) col * m] = y[t0 - jl] - y[t0 - jl - 1]; }
        for (int i = 0; i < m; i++) v[i] = y[k + 1 + i] - y[k + i];
        rc = prof_resid(m, col, Z, v, res);
        if (!rc) for (int i = 0; i < m; i++) e2[k + 1 + i] = res[i] * res[i];
    }
    if (!rc) {
        /* the observation after a jump takes the squared residual of the next one (from the last jump, so that a jump right
         * after another takes a valid value), the first k + 1 the mean of the first k + 1 that the regression gives */
        qsort(jo, njo, sizeof(int), cmp_int_desc);
        for (int q = 0; q < njo; q++) {
            int t = jo[q];
            if (t < k + 2) continue;
            e2[t - 1] = t < n ? e2[t] : e2[t - 2];
        }
        double s = 0; for (int i = k + 1; i <= 2 * k + 1; i++) s += e2[i];
        for (int i = 0; i <= k; i++) e2[i] = s / (k + 1);
        /* (a residual below 1e-12 of the size of the differences is zero) */
        double sd = 0; for (int i = 1; i < n; i++) sd += (y[i] - y[i - 1]) * (y[i] - y[i - 1]);
        double tol = 1e-24 * sd / (n - 1);
        for (int i = 0; i < n; i++) if (!(e2[i] > tol)) { snprintf(err, errlen, "variance_profile: the residual of observation %d is zero; the variance profile needs positive residuals", i + 1); rc = 1; break; }
    }
    if (!rc) {
        /* the path: the standard deviation |e_t| on the t-th of n intervals of equal length, scaled as volpath scales it */
        for (int i = 0; i < n - 1; i++) breaks[i] = (double) (i + 1) / n;
        double s2 = 0;
        for (int i = 0; i < n; i++) {
            omega[i] = sqrt(e2[i]);
            double lo = i == 0 ? 0.0 : breaks[i - 1], hi = i == n - 1 ? 1.0 : breaks[i];
            s2 += omega[i] * omega[i] * (hi - lo);
        }
        double sc = sqrt(s2);
        for (int i = 0; i < n; i++) omega[i] /= sc;
    }
    free(X); free(jo); free(e2); free(u); free(res); free(v); free(Z);
    return rc;
}
