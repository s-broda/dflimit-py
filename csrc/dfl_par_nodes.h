/* dfl_par_nodes.h: the parabolic transform a panel at a time (a port of src/DFPar_nodes.jl of DFLimit.jl).  A part of dfl_par.c, which
 * includes it once; not a header in any other sense.
 *
 * The laws that the batches of arguments do not serve, one argument at a time: the turning side, whose panels in theta and on the ray
 * differ from argument to argument, and the peak above the unit root, whose sub-panels do.  The steps are those of psid_ray and psid;
 * here the sixteen nodes of a panel are taken together, in loops that the compiler vectorizes (dfl_par_batch.c): the interpolation of the
 * data, P and N by Horner's rule, the root, the exponential, sine and cosine.  The data of the side sigma (the sign of s = i sigma u)
 * are conjugated for sigma < 0, with the powers of i taken into the coefficients, so that P is a polynomial in the real u; the values
 * are those of psid_ray and psid to rounding.  With a fixed start the exponent is cut at 700 (e^700 times an amplitude of zero is zero):
 * psid_ray has 0 times infinity there. */

/* the grid's data for one sign sigma, a panel after another (par_nwork), the same for the rules on [0, e], and i z^2 mu_1 with the
 * coefficients of R (peakroots) */
typedef struct { double *g, *f, *pk; } nside;
typedef struct ndata { nside p, m; int r, fx, nc, cols; } ndata;
static void ndata_free(ndata *D) { if (!D) return; free(D->p.g); free(D->p.f); free(D->p.pk); free(D->m.g); free(D->m.f); free(D->m.pk); free(D); }
/* column c of M (and c + 1) at the nodes j: i^pw v, v conjugated for sigma < 0 */
static inline void nput(double *M, int cols, int c, int j, cdouble v, int sigma, int pw)
{
    double x = creal(v), y = sigma < 0 ? -cimag(v) : cimag(v), *q = M + (size_t) (j / NG) * NG * cols + j % NG + (size_t) c * NG;
    switch (pw & 3) { case 0: q[0] = x; q[NG] = y; break; case 1: q[0] = -y; q[NG] = x; break; case 2: q[0] = -x; q[NG] = -y; break; default: q[0] = y; q[NG] = -x; }
}
static double *nblock(const par_law *Q, const ndata *D, int n, const cdouble *LE, const cdouble *E, const cdouble *C, const cdouble *N, int sigma)
{
    int r = D->r; double *M = calloc((size_t) imax(n, NG) * D->cols, sizeof(double));
    if (!M) return NULL;
    for (int j = 0; j < n; j++) {
        if (LE) nput(M, D->cols, 0, j, LE[j], sigma, 0);
        for (int m = 0; m <= r; m++) nput(M, D->cols, 2 + 2 * m, j, C[m + (size_t) (r + 1) * j], sigma, m);
        if (D->fx) for (int m = 1; m <= r; m++) nput(M, D->cols, 2 + 2 * r + 2 * m, j, N[m - 1 + (size_t) Q->rr * j], sigma, m);
        nput(M, D->cols, D->nc, j, E[j], sigma, 0);
    }
    return M;
}
static ndata *ndata_new(const par_law *Q)
{
    ndata *D = calloc(1, sizeof *D); int r = Q->r, bad = 0;
    if (!D) return NULL;
    D->r = r; D->fx = Q->g02 != 0; D->nc = 2 + 2 * (r + 1) + (D->fx ? 2 * r : 0); D->cols = D->nc + 2;
    for (int k = 0; k < 2; k++) {
        nside *s = k ? &D->m : &D->p; int sigma = k ? -1 : 1;
        s->g = nblock(Q, D, Q->nz, Q->LE, Q->E, Q->C, Q->N, sigma); s->f = nblock(Q, D, NG * Q->nf, NULL, Q->fE, Q->fC, Q->fN, sigma);
        bad |= !s->g || !s->f;
        if (!Q->pkok) continue;
        if (!(s->pk = calloc((size_t) Q->nz * (2 + 2 * r), sizeof(double)))) { bad = 1; continue; }
        for (int j = 0; j < Q->nz; j++) {
            nput(s->pk, 2 + 2 * r, 0, j, Q->pkY[j], sigma, 1);
            for (int m = 1; m <= r; m++) nput(s->pk, 2 + 2 * r, 2 * m, j, Q->pkR[m - 1 + (size_t) r * j], sigma, m - 1);
        }
    }
    if (bad) { ndata_free(D); return NULL; }
    return D;
}
typedef struct { par_nwork W; double *B, *Bp, j[NG]; int cap; dbuf ed; pwork *PW; } nwork;
static nwork *nwork_new(const par_law *Q, const ndata *D)
{
    nwork *T = calloc(1, sizeof *T);
    T->cap = 32; T->B = malloc((size_t) T->cap * NG * D->nc * sizeof(double)); T->Bp = malloc((size_t) NG * (2 + 2 * D->r) * sizeof(double));
    T->PW = pwork_new(Q); T->W.pr = 1; T->W.pi = 0; T->W.pan = 1;
    return T;
}
static void nwork_free(nwork *T) { if (!T) return; free(T->B); free(T->Bp); free(T->ed.v); pwork_free(T->PW); free(T); }
static inline void nbranch(par_nwork *W, cdouble R) { W->pr = creal(R); W->pi = cimag(R); }

/* one panel [lo, hi] of the stretch kind (0 the monotone side; 1 to S; 2, 3 to A, demodulated), the nodes in W->z, the amplitudes E in W->ar, ai, the
 * data in M: its integral, that of the derivative in L (kind 0), and the sums of the extrapolation where inref */
typedef struct { cdouble q, qd, te, ted; } npan;
static npan npanel(nwork *T, const par_law *Q, const ndata *D, const double *M, double lo, double hi, double a, double om, int kind, int inref, int xoff)
{
    static const double one[NG] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    par_nwork *W = &T->W; double lam = Q->lam, hh = (hi - lo) / 2, mid = (lo + hi) / 2, *z = W->z, *s = W->s, *gw = W->gw, *vr = W->vr, *vi = W->vi, um, gm, x1, x2; int H = NG / 2, der = kind == 0;
    npan R = {DZERO, DZERO, DZERO, DZERO};
    par_nmap(W, kind, a, om); par_ncore(W, M, D->r, D->fx, Q->g02, 0, der);
    umapk(kind, mid, a, om, &um, &gm, &x1, &x2);
    double th = (kind == 2 ? lam : -lam) * um * gm / mid;
    if (D->fx) { double dph = unalias(CPX(vr[H - 1], vi[H - 1]), CPX(vr[H], vi[H]), W->xi[H - 1], W->xi[H]) / (z[H] - z[H - 1]); if (isfinite(dph)) th += dph; }
    double aa = th * hh; int sub = kind == 1 || (kind == 0 && hi <= 1.0), cut = lo == 0.0 || inref || fabs(aa) < AF;      /* (cut: the Gauss rule) */
    const double *y = kind >= 2 ? W->d : W->u; double ym = kind >= 2 ? udiff(kind, mid, a, om) : um; const double *xw = Q->xw + xoff;
    if (cut) {
        for (int g = 0; g < NG; g++) s[g] = -lam * y[g];
        R.q = par_nsum(W, gw, 0, 0);
        if (inref) for (int g = 0; g < NG; g++) R.te = cadd(R.te, cscale(xw[g] * gw[g], cmul(cis_(s[g]), CPX(vr[g], vi[g]))));
        if (sub) {
            double x = 0; for (int g = 0; g < NG; g++) x += GW[g] * (gw[g] / z[g]);
            R.q = caddr(R.q, -x);
            if (inref) { x = 0; for (int g = 0; g < NG; g++) x += xw[g] * gw[g] / z[g]; R.te = caddr(R.te, -x); }
        }
    } else {
        sphj(T->j, aa); par_nfilon(W, T->j);
        for (int g = 0; g < NG; g++) s[g] = -lam * (y[g] - ym) - th * (z[g] - mid);
        R.q = cmul(cis_(-lam * ym), par_nsum(W, gw, 1, 0));
    }
    if (der) {                                       /* v (g (-i lam + l') du/dL + dg/dL) */
        const double *du = W->du, *dg = W->dg, *lr = W->lr, *li = W->li;
        for (int g = 0; g < NG; g++) { double f = gw[g] * du[g], p = f * lr[g] + dg[g], q = f * (li[g] - lam), x = vr[g] * p - vi[g] * q; vi[g] = vr[g] * q + vi[g] * p; vr[g] = x; }
        R.qd = par_nsum(W, one, !cut, 0); if (!cut) R.qd = cmul(R.qd, cis_(-lam * ym));
        if (inref) for (int g = 0; g < NG; g++) R.ted = cadd(R.ted, cscale(xw[g], cmul(cis_(s[g]), CPX(vr[g], vi[g]))));
        if (sub && cut) {
            double x = 0; for (int g = 0; g < NG; g++) x += GW[g] * dg[g] / z[g];
            R.qd = caddr(R.qd, -x);
            if (inref) { x = 0; for (int g = 0; g < NG; g++) x += xw[g] * dg[g] / z[g]; R.ted = caddr(R.ted, -x); }
        }
    }
    R.q = cscale(hh, R.q); R.qd = cscale(hh, R.qd);
    if (sub && !cut) {
        double ul, uh, g1, dul, duh, y1; umapk(kind, lo, a, om, &ul, &g1, &dul, &y1); umapk(kind, hi, a, om, &uh, &g1, &duh, &y1);
        R.q = caddr(R.q, -log(uh / ul)); if (der) R.qd = caddr(R.qd, -(duh / uh - dul / ul));
    }
    return R;
}
/* the grid's panel, or a rule on [0, e]: its nodes and amplitudes; M its data (returned) */
static const double *nload(nwork *T, const ndata *D, const double *zs, const double *M, int j0)
{
    const double *m = M + (size_t) (j0 / NG) * NG * D->cols, *e = m + (size_t) D->nc * NG;
    for (int g = 0; g < NG; g++) { T->W.z[g] = zs[j0 + g]; T->W.ar[g] = e[g]; T->W.ai[g] = e[NG + g]; }
    return m;
}
/* the panel p (from 1) cut at the edges T->ed: about the peak zc (a panel's width dz, pansplit), and where the curvature of the map asks for it, the data
 * interpolated; P through its root at the peak where that root dominates */
static npan nsplit(nwork *T, const par_law *Q, const ndata *D, const nside *S, int p, double zc, double dz, double a, double om, int kind)
{
    const double *edges = Q->edges; double lo = edges[p - 1], hi = edges[p]; par_nwork *W = &T->W; dbuf *e = &T->ed; int r = D->r, np = Q->ne - 1;
    int pkr = kind == 0 && zc > 0 && Q->pkok && Q->pkok[p - 1];
    e->n = 0; dpush(e, lo); dpush(e, hi);
    if (zc > 0) {
        double d = dmax(dz / PKD, 1e-9 * (hi - lo));
        while (d < pkfar(Q, zc, lo, hi)) {
            if (zc - d > lo && zc - d < hi) dpush(e, zc - d);
            if (zc + d > lo && zc + d < hi) dpush(e, zc + d);
            d *= 2;
        }
        qsort(e->v, e->n, sizeof(double), dcmp);
    }
    if (a > 0) for (int k = 0; k < e->n - 1;) {
        double a1 = e->v[k], b1 = e->v[k + 1], hk = (b1 - a1) / 2, res = Q->lam * ucurv(kind, (a1 + b1) / 2, a, om) * hk * hk / 2;
        int m = res > RESMAX ? (int) ceil(sqrt(res / RESMAX)) : 1;
        for (int i = m - 1; i >= 1; i--) sube_insert(e, k + 1, a1 + (b1 - a1) * i / m);
        k += m;
    }
    npan R = {DZERO, DZERO, DZERO, DZERO}; double f[NG], *B = T->B, *Bp = T->Bp;
    W->pan = p;
    for (int k = 0; k < e->n - 1; k++) {
        double a1 = e->v[k], b1 = e->v[k + 1], mid = (a1 + b1) / 2, hh = (b1 - a1) / 2;
        for (int g = 0; g < NG; g++) W->z[g] = mid + hh * GX[g];
        par_ninterp(B, S->g, D->cols, D->nc, W, edges, np);
        if (pkr) {
            W->pan = p; par_ninterp(Bp, S->pk, 2 + 2 * r, 2 + 2 * r, W, edges, np);
            for (int g = 0; g < NG; g++) {           /* P = (1 - mu u) R */
                cdouble mu = cscale(1 / (W->z[g] * W->z[g]), CPX(Bp[g], Bp[NG + g])), prev = DZERO, y;
                for (int m = 0; m < r; m++) {
                    cdouble x = CPX(Bp[g + (2 + 2 * m) * NG], Bp[g + (3 + 2 * m) * NG]); y = csub(x, cmul(mu, prev));
                    B[g + (2 + 2 * m) * NG] = creal(y); B[g + (3 + 2 * m) * NG] = cimag(y); prev = x;
                }
                y = cneg(cmul(mu, prev)); B[g + (2 + 2 * r) * NG] = creal(y); B[g + (3 + 2 * r) * NG] = cimag(y);
            }
        }
        for (int g = 0; g < NG; g++) f[g] = 1 / W->z[g];
        par_namp(W, B, f);
        npan t = npanel(T, Q, D, B, a1, b1, a, om, kind, 0, 0); R.q = cadd(R.q, t.q); R.qd = cadd(R.qd, t.qd);
    }
    return R;
}
/* thetasum2: the two halves of the turn on mirrored panels, by whole panels, from the distance dlo to pi/2 on (> 0 where z runs beyond the grid, phi = 0:
 * psid_ray): the S half, the A half, the branch at pi/2 */
static void nturn(nwork *T, const par_law *Q, const ndata *D, const nside *S, double om, double ct, int sigma, double thc, double thp, double dthp, double dlo, cdouble *aS, cdouble *aA, cdouble *Rh)
{
    par_nwork *W = &T->W; double dc = M_PI / 2 - thc;
    *aS = *aA = DZERO; *Rh = CPX(W->pr, W->pi);
    if (dc <= dlo) return;
    double zm = ct / (2 * sqrt(om)), um = ct / (2 * om), us = ct / om, lam = Q->lam; int fixed = D->fx, np = Q->ne - 1, H = NG / 2;
    double dsc = 0.05 * dmin(sqrt(ct / Q->mumax), sqrt(Q->Rt)), dp = thp > 0 ? fabs(thp - M_PI / 2) : -1.0, d0 = dlo;
    dbuf *ed = &T->ed; ed->n = 0; dpush(ed, dlo);
    while (d0 < dc - 1e-15) {                        /* (the panels of thetasum2) */
        double h = turnwidth(Q, sin(d0), zm * cos(d0), zm, um, dsc);
        if (dp > 0) h = dmin(h, dmax(dthp / PKD, d0 < dp ? (dp - d0) / 2 : d0 - dp));
        if (fixed) {
            double dd[2] = {d0, dmin(d0 + h / 2, dc)};
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
                h = dmin(h, dmax(turncap(Q, T->PW, um, zm, sigma, j == 0 ? M_PI / 2 - dd[i] : M_PI / 2 + dd[i]), TURNHMIN));
        }
        h = dmax(h, 1e-12); double d1 = dmin(dc, d0 + h); dpush(ed, d1); d0 = d1;
    }
    int npn = ed->n - 1; size_t st = (size_t) NG * D->nc;
    if (T->cap < npn) { T->cap = imax(2 * T->cap, npn); free(T->B); T->B = malloc(T->cap * st * sizeof(double)); }
    for (int k = 0; k < npn; k++) {
        par_nturnz(W, zm, (ed->v[k] + ed->v[k + 1]) / 2, (ed->v[k + 1] - ed->v[k]) / 2);
        par_ninterp(T->B + st * k, S->g, D->cols, D->nc, W, Q->edges, np);
    }
    cdouble qS = DZERO, qA = DZERO; double f[NG], *s = W->s, *vr = W->vr, *vi = W->vi;
    static const double one[NG] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    for (int toA = 0; toA < 2; toA++) for (int kk = 0; kk < npn; kk++) {
        int k = toA ? kk : npn - 1 - kk; double hh = (ed->v[k + 1] - ed->v[k]) / 2, md = (ed->v[k] + ed->v[k + 1]) / 2, sd = toA ? 1.0 : -1.0; const double *B = T->B + st * k;
        par_nturnu(W, um, us, sd, md, hh, f);
        par_namp(W, B, one); par_ncore(W, B, D->r, fixed, Q->g02, !toA, 0);
        double mid = toA ? M_PI / 2 + md : M_PI / 2 - md, t0 = mid - hh, t1 = mid + hh, umid = um * (1 - cos(mid)), dmid = -us * sq(sin((M_PI - mid) / 2)), th = -lam * um * sin(mid);
        if (fixed) {
            int i1 = toA ? H - 1 : H, i2 = toA ? H : H - 1;
            double dph = unalias(CPX(vr[i1], vi[i1]), CPX(vr[i2], vi[i2]), W->xi[i1], W->xi[i2]) / (hh * (GX[H] - GX[H - 1])); if (isfinite(dph)) th += dph;
        }
        double aa = th * hh, ym = toA ? dmid : umid; const double *y = toA ? W->d : W->u;
        if (!toA && t0 <= 1e-15) {                   /* (the first panel at theta = 0: (phi - 1) cot(theta/2) by the Gauss rule) */
            double x = 0; for (int g = 0; g < NG; g++) { s[g] = -lam * W->u[g]; x += GW[g] * f[g]; }
            qS = cadd(qS, cscale(hh, caddr(par_nsum(W, f, 0, 1), -x)));
        } else {
            int fil = fabs(aa) >= AF;
            if (fil) { sphj(T->j, aa); par_nfilon(W, T->j); for (int g = 0; g < NG; g++) s[g] = -lam * (y[g] - ym) - aa * sd * GX[g]; }
            else for (int g = 0; g < NG; g++) s[g] = -lam * (y[g] - ym);
            cdouble t = cscale(hh, cmul(cis_(-lam * ym), par_nsum(W, f, fil, !toA)));
            if (toA) qA = cadd(qA, t); else qS = caddr(cadd(qS, t), -2 * log(sin(t1 / 2) / sin(dmax(t0, 1e-300) / 2)));
        }
        if (!toA && kk == npn - 1) *Rh = CPX(W->pr, W->pi);
    }
    *aS = qS; *aA = qA;
}
/* the integrand of the ray (rayval) at the depths W->gw without e^{-lam s} (par_nray); out[g]: z(s) lies beyond the grid */
static void nray(nwork *T, const par_law *Q, const ndata *D, const nside *S, double um, double zm2, double om, char *out)
{
    par_nwork *W = &T->W; double zmax = Q->edges[Q->ne - 1];
    for (int g = 0; g < NG; g++) { W->z[g] = sqrt(om * (W->gw[g] * W->gw[g]) + zm2); out[g] = W->z[g] >= zmax; }
    par_ninterp(T->B, S->g, D->cols, D->nc, W, Q->edges, Q->ne - 1);
    par_nray(W, T->B, D->r, D->fx, Q->g02, um);
}
/* rayE by whole panels */
static cdouble nrayE(nwork *T, const par_law *Q, const ndata *D, const nside *S, double om, double ct, cdouble R0)
{
    par_nwork *W = &T->W; double lam = Q->lam, um = ct / (2 * om), zm2 = ct * ct / (4 * om), *ds = W->gw; int fx = D->fx; char out[NG];
    nbranch(W, R0); W->pan = Q->ne - 1;
    if (lam * um >= LAGMIN) {
        int near_ = 0, fin = 0; double v1 = 0; cdouble acc = DZERO, c1 = DZERO, c2 = DZERO;
        for (int h = 0; h < 2 && !near_ && !fin; h++) {
            for (int g = 0; g < NG; g++) ds[g] = GLX[NG * h + g] / lam;
            nray(T, Q, D, S, um, zm2, om, out); par_nrayval(W, um, fx);
            for (int g = 0; g < NG; g++) {
                int k = NG * h + g;
                if (out[g]) { fin = 1; break; }
                if (W->d[g] < RAYTAU) { near_ = 1; break; }
                cdouble v = CPX(W->vr[g], W->vi[g]);
                if (fx && GLX[k] <= 40 && lam * W->du[g] / (1 + W->h4[g]) < RAYLAGM) { near_ = 1; break; }
                if (k == 0) v1 = cabs(v);
                if (k == 3 && cabs(v) < pow(RAYFALL, GLX[3] - GLX[0]) * v1) { near_ = 1; break; }
                if (fx) { c1 = cadd(c1, cscale(GLT[k][0], v)); c2 = cadd(c2, cscale(GLT[k][1], v)); }
                acc = cadd(acc, cscale(GLW[k], v));
            }
        }
        if (!near_ && !(dmax(cabs(c1), cabs(c2)) > RAYLTOL * v1)) return cdivr(CPX(cimag(acc), -creal(acc)), lam);
        nbranch(W, R0);
    }
    cdouble acc = DZERO; double a = 0.0, h = dmin(um / 4, 2 / lam), gmax = 0.0, smax = 40 / lam, hmax = fx ? RAYHF / lam : INFINITY;
    while (a < smax) {
        double pr = W->pr, pj = W->pi, pm = 0, dmn = INFINITY, so = 0, rate = 0; cdouble pan = DZERO, vo = DZERO; int ou = 0;
        for (int g = 0; g < NG; g++) ds[g] = a + h / 2 * (1 + GX[g]);
        nray(T, Q, D, S, um, zm2, om, out); par_nrayval(W, um, fx);
        for (int g = 0; g < NG; g++) {
            if (out[g]) { ou = 1; break; }
            double s = ds[g]; cdouble t = cscale(exp(-lam * s), CPX(W->vr[g], W->vi[g]));
            pan = cadd(cscale(GW[g], t), pan); pm = dmax(pm, cabs(t)); dmn = dmin(dmn, W->du[g] / (1 + W->h4[g]));
            if (fx) {
                if (g > 0 && (creal(t) != 0 || cimag(t) != 0) && (creal(vo) != 0 || cimag(vo) != 0)) rate = upnan(rate, cabs(clog(cdiv(t, vo))) / (s - so));
                vo = t; so = s;
            }
        }
        if (fx && rate * h > RAYVAR && isfinite(rate) && pm > dmax(1e-17 * gmax, RAYMIN) && h > 1e-6 / lam) {      /* (the panel again, narrower) */
            h = dmax(dmin(h / 2, 0.8 * RAYVAR / rate), h / 16); hmax = h; W->pr = pr; W->pi = pj; continue;
        }
        acc = cadd(acc, cscale(h / 2, pan)); gmax = dmax(gmax, pm);
        if (ou || pm < 1e-17 * gmax) break;
        a += h; h = dmin(dmin(2 * h, dmax(3 * dmn, 0.05)), hmax);
    }
    return CPX(cimag(acc), -creal(acc));
}
/* raynear by whole panels */
static int nraynear(nwork *T, const par_law *Q, const ndata *D, double L, int sg)
{
    par_nwork *W = &T->W; double om = exp(L), ct = sg * Q->c0, um = ct / (2 * om), zm2 = ct * ct / (4 * om), lam = Q->lam, lv0 = 0; const nside *S = sg > 0 ? &D->m : &D->p; char out[NG];
    W->pan = Q->ne - 1;
    if (sqrt(zm2) > Q->edges[Q->ne - 1]) return 0;
    int fx = D->fx && D->r > 0, n = fx ? 180 : 60; double sm = fx ? 120 / lam : 40 / lam;
    for (int k0 = 0; k0 <= n; k0 += NG) {
        for (int g = 0; g < NG; g++) W->gw[g] = sm * imin(k0 + g, n) / n;
        nray(T, Q, D, S, um, zm2, om, out);
        for (int g = 0; g < NG; g++) {
            int k = k0 + g; if (k > n || out[g]) return 0;
            double s = W->gw[g], le = T->B[g];
            if (fx) {
                double l0 = le + log(hypot(W->vr[g], W->vi[g])) - lam * s, lv = l0 + W->lr[g];
                if (W->d[g] < BRK_TAU && l0 + W->h4[g] > -39) return 1;
                if (k == 0) lv0 = lv;
                if (lv > dmax(lv0, 0.0) + RAYGROW) return 1;
            } else {
                if (le - lam * s < log(1e-17)) return 0;
                if (W->d[g] < BRK_TAU) return 1;
            }
        }
    }
    return 0;
}
/* turnbreak by whole panels */
static double nturnbreak(const par_law *Q, const ndata *D, int sg)
{
    double lc = Q->lam * sg * Q->c0, Lhi = log(lc / THB), L = log(lc / 400), Lb = Lhi; nwork *T = nwork_new(Q, D);
    while (L < Lhi) { if (nraynear(T, Q, D, L, sg)) { Lb = L - BRK_DELTA; break; } L += 0.1; }
    nwork_free(T);
    return LG0 + floor((Lb - LG0) / WF) * WF;
}
/* one stretch of npsid_ray: the grid's panels up to pmax, after the rule on [0, e] (pf > 0: panel pf's) or from pst on with the extrapolation (ext) */
typedef struct { int pf, j0f, ext, pst; double ef, ct, om; } nstr;
static cdouble nstretch(nwork *T, const par_law *Q, const ndata *D, const nside *S, const nstr *c, int kind, int pmax, double zp, double dzp, int first)
{
    const double *edges = Q->edges, *m; double ct = c->ct, om = c->om; cdouble acc = DZERO, te = DZERO; int p1 = c->ext ? c->pst : 1, gs = Q->gsub;
    if (first) { m = nload(T, D, Q->fz, S->f, c->j0f); acc = cadd(acc, npanel(T, Q, D, m, 0.0, c->ef, ct, om, kind, 0, 0).q); p1 = c->pf + 1; }
    for (int p = p1; p <= pmax; p++) {
        double lo = edges[p - 1], hi = edges[p]; int inref = c->ext && p < c->pst + gs;
        if (!inref) {
            double hh = (hi - lo) / 2, dist = zp < lo ? lo - zp : zp > hi ? zp - hi : 0.0;
            int peak = zp > 0 && (dzp < (hi - lo) / PKW1 || Q->g02 != 0) && dist < PKW2 * (hi - lo);
            if (peak || Q->lam * dmax(ucurv(kind, lo, ct, om), ucurv(kind, hi, ct, om)) * hh * hh / 2 > RESMAX) {
                acc = cadd(acc, nsplit(T, Q, D, S, p, peak ? zp : -1.0, dzp, ct, om, kind).q); continue;
            }
        }
        m = nload(T, D, Q->z, S->g, NG * (p - 1));
        npan t = npanel(T, Q, D, m, lo, hi, ct, om, kind, inref, inref ? (p - c->pst) * NG : 0); acc = cadd(acc, t.q); te = cadd(te, t.te);
    }
    return c->ext ? cadd(acc, cscale(edges[c->pst + gs - 1] / 4, te)) : acc;
}
/* psid_ray by whole panels */
static void npsid_ray(nwork *T, const par_law *Q, const ndata *D, double L, int sg, int split, cdouble *So, cdouble *Ao)
{
    par_nwork *W = &T->W; double om = exp(L), ct = sg * Q->c0, lam = Q->lam; const double *edges = Q->edges; int np = Q->ne - 1, pc = 0, gs = Q->gsub;
    double zm = ct / (2 * sqrt(om)), us = ct / om, um = us / 2, zmax = edges[np];
    while (pc < np && edges[pc + 1] <= 0.7 * zm) pc++;
    nstr c = {0, 0, 0, 1, 0.0, ct, om}; double Rft = dmin(0.9 * sqrt(Q->Rt), sqrt(ct / Q->mumax));
    for (int p = 2; p <= np; p++) {
        double e = edges[p];
        if (!(e < 1 && e <= FPF * Rft && e <= TFPZ * zm && Q->nul * e * e / ct <= TFPH)) break;
        if (Q->fslot[p - 1] > 0) c.pf = p;
    }
    int pf = c.pf; if (pf > 0) { c.j0f = NG * (Q->fslot[pf - 1] - 1); c.ef = edges[pf]; }
    double zc = pc > 0 ? edges[pc] : 0.0, ef = c.ef;
    if (pf == 0 && Q->cpk == 0) {
        double zs = ZSF * Rft; int pst = 1;
        while (pst + 2 * gs <= imin(pc, Q->kfin) && edges[pst + 2 * gs - 1] <= zs && edges[pst + 2 * gs - 1] < 1 && edges[pst + 2 * gs - 1] <= 0.02 * zm && lam * sq(edges[pst + 2 * gs - 1]) / ct <= TFPH) pst += gs;
        c.pst = pst; c.ext = pst >= 2;
    }
    double z1 = -1.0, dz1 = 0.0, z2 = -1.0, dz2 = 0.0, thp = -1.0, dthp = 0.0;      /* (the peak above the unit root, as in psid_ray) */
    if (Q->cpk > 0) {
        double upk = (Q->c0 - Q->cpk) / (sg * om);
        if (0 < upk && upk < us) {
            double dup = 2 * Q->Rt / fabs(Q->cpk - Q->c0), zpk = sqrt(dmax(ct * upk - om * upk * upk, 0.0)), dzp = dup * fabs(ct - 2 * om * upk) / (2 * dmax(zpk, 1e-300));
            if (upk < um) { z1 = zpk; dz1 = dzp; } else { z2 = zpk; dz2 = dzp; }
            thp = acos(dclamp(1 - upk / um, -1.0, 1.0)); dthp = dup / (um * dmax(sin(thp), 1e-300));
        }
    }
    const nside *Sm = sg > 0 ? &D->m : &D->p, *Sp = sg > 0 ? &D->p : &D->m; cdouble S, A, t1, Rh, Et = DZERO;
    nbranch(W, DONE);
    S = caddr(nstretch(T, Q, D, Sm, &c, 1, pc, z1, dz1, 0 < pf && pf <= pc && !(z1 > 0 && z1 < 2 * ef)), log(um));
    W->pan = np;
    int out = zm > zmax; double thz = out ? asin(zmax / zm) : M_PI / 2;      /* (beyond the grid phi = 0: the ray is zero) */
    nturn(T, Q, D, Sm, om, ct, -sg, asin(dmin(1.0, zc / zm)), thp, dthp, M_PI / 2 - thz, &t1, &A, &Rh); S = cadd(S, t1);
    if (out) S = caddr(S, -2 * log(sin(M_PI / 4) / sin(thz / 2)));
    if (split && !out) Et = nrayE(T, Q, D, Sm, om, ct, Rh);
    { cdouble x = r0of(Q, -sg, us); nbranch(W, sg > 0 ? conj(x) : x); }
    A = cadd(A, nstretch(T, Q, D, Sm, &c, 2, pc, z2, dz2, 0 < pf && pf <= pc && !(z2 > 0 && z2 < 2 * ef)));
    double zcp = -1.0, dzc = 0.0;
    if (Q->cpk > 0) {
        double K = peakK(Q, om, sg, -ct), uc = (Q->c0 - K) / (sg * om);
        if (uc > us) { zcp = sqrt(om * uc * uc - ct * uc); dzc = 2 * Q->Rt / fabs(K - Q->c0) * (2 * om * uc - ct) / (2 * zcp) / pkscale(Q, T->PW, zcp, uc, sg); }
    }
    cdouble r0 = r0of(Q, sg, us); nbranch(W, sg < 0 ? conj(r0) : r0);
    A = cadd(A, nstretch(T, Q, D, Sp, &c, 3, np, zcp, dzc, pf > 0 && !(zcp > 0 && zcp < 2 * ef)));
    if (!split) { *So = cadd(S, cmul(cis_(-lam * us), A)); *Ao = DZERO; return; }
    *So = cadd(S, cmul(cis_(-lam * um), Et)); *Ao = csub(A, cmul(cis_(lam * um), Et));
}
/* psid by whole panels (the monotone side) */
static void npsid(nwork *T, const par_law *Q, const ndata *D, double L, int sg, cdouble *psio, cdouble *dpsio)
{
    par_nwork *W = &T->W; double om = exp(L), a = -sg * Q->c0, Rf = radius(Q, om, a); const double *edges = Q->edges, *m; int np = Q->ne - 1, gs = Q->gsub; const nside *S = sg > 0 ? &D->p : &D->m;
    int pf = 0, nofp = Q->g02 != 0 && Q->cpk > 0;
    for (int p = 2; p <= np && !nofp; p++) {
        double e = edges[p], um, gm, x1, x2;
        if (!(e < 1 && e <= Q->zm && e <= FPF * Rf)) break;
        if (!(Q->fslot[p - 1] > 0)) continue;
        umap0(e / 2, a, om, &um, &gm, &x1, &x2);
        if (!(Q->nul * um * gm / (e / 2) * e / 2 <= 8)) break;
        pf = p;
    }
    int ext = 0, pst = pf > 0 ? pf + 1 : 1;
    if (pf == 0) {
        double zs = nofp ? 0.0 : ZSF * Rf;
        if (Q->g02 != 0) { double nu = (Q->lam - 0.5) + Q->g02 * cabs(Q->N[0]); if (nu > Q->mumax) zs = dmin(zs, ZSF * sqrt(om / (nu * nu) + a / nu)); }
        pst = 1; while (pst + 2 * gs <= imin(np, Q->kfin) && edges[pst + 2 * gs - 1] <= zs && edges[pst + 2 * gs - 1] < 1) pst += gs;
        ext = pst >= 2;
    }
    double eref = edges[pst + gs - 1], zc = -1.0, dzc = 0.0;
    if (Q->cpk > 0) {
        double K = peakK(Q, om, sg, a), uc = (Q->c0 - K) / (sg * om);
        if (uc > 0) { zc = sqrt(om * uc * uc + a * uc); dzc = 2 * Q->Rt / fabs(K - Q->c0) * (2 * om * uc + a) / (2 * zc) / pkscale(Q, T->PW, zc, uc, sg); }
    }
    int fpk = Q->g02 != 0; cdouble q = DZERO, qd = DZERO, te = DZERO, ted = DZERO; npan t;
    nbranch(W, DONE);
    if (pf > 0) { m = nload(T, D, Q->fz, S->f, NG * (Q->fslot[pf - 1] - 1)); t = npanel(T, Q, D, m, 0.0, edges[pf], a, om, 0, 0, 0); q = cadd(q, t.q); qd = cadd(qd, t.qd); }
    for (int p = pst; p <= np; p++) {
        double lo = edges[p - 1], hi = edges[p], dist = zc < lo ? lo - zc : zc > hi ? zc - hi : 0.0, hh = (hi - lo) / 2, rt = sqrt(a * a + om * (lo + hi) * (lo + hi));
        int inref = ext && p < pst + gs, bigres = a > 0 && Q->lam * 2 * a * a / (rt * rt * rt) * hh * hh / 2 > RESMAX;
        int peak = zc > 0 && dist < PKW2 * (hi - lo) && (dzc < (hi - lo) / PKW1 || fpk || (dzc < (hi - lo) / PKWM && Q->pkok && Q->pkok[p - 1]));
        if (!inref && (peak || bigres)) { t = nsplit(T, Q, D, S, p, peak ? zc : -1.0, dzc, a, om, 0); q = cadd(q, t.q); qd = cadd(qd, t.qd); continue; }
        m = nload(T, D, Q->z, S->g, NG * (p - 1)); t = npanel(T, Q, D, m, lo, hi, a, om, 0, inref, inref ? (p - pst) * NG : 0);
        q = cadd(q, t.q); qd = cadd(qd, t.qd); te = cadd(te, t.te); ted = cadd(ted, t.ted);
    }
    if (ext) { q = cadd(q, cscale(eref / 4, te)); qd = cadd(qd, cscale(eref / 4, ted)); }
    double u1, g1, du1, dg1; umap0(1.0, a, om, &u1, &g1, &du1, &dg1);
    *psio = caddr(q, log(u1)); *dpsio = caddr(qd, du1 / u1);
}
