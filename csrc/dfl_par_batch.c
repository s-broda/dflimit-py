/* dfl_par_batch.c: the parabolic transform for sixteen arguments at once (a port of src/DFPar_batch.jl of DFLimit.jl), and the
 * interpolation of its table at the nodes of the rule in y (yleaf of src/DFPar.jl).
 *
 * With c0 = 0, a zero or a normal start and c <= 0 the map of a panel is u = z/sqrt(om), and on a node z_j of the grid the
 * integrand is E_j P_j(u)^{-1/2} exp(-i lam u) with P_j(u) = sum_m C_mj (i sg u)^m.  The same nodes serve every om, so the
 * panels are summed for a batch of arguments L = log|om| together: the inner loops run over the batch and are written so that a
 * compiler vectorizes them (psid of dfl_par.c takes one L and runs over the nodes, with a complex square root, sine and cosine
 * each).  What is left out for speed changes nothing beyond rounding: the coefficients with i sg taken in once per table,
 * exp(-i lam u) = exp(-i lam u_mid) K_g with K the factor at the reference node (the pairs +-x_g share a sine and cosine),
 * 1{u < 1} by its integral over a panel (the caller), and Filon's factor by its parity.
 *
 * The loops over the lanes have the constant length PAR_BW and no branches; the square roots stand in loops of their own,
 * because a compiler that keeps errno (gcc by default) does not vectorize a loop that contains one.  The number of
 * coefficients of P is a constant in each loop (the panel functions are made for r = 1 to 8, and one for any r), so that
 * Horner's rule stays in registers. */
#include "dfl_par_batch.h"
#include "dfl_vmath.h"

#define BW PAR_BW
#define BG PAR_BG
#define BH (PAR_BG / 2)
#define LANES for (int l = 0; l < BW; l++)
#if defined(__GNUC__) || defined(__clang__)
#define BI static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define BI static __forceinline
#else
#define BI static inline
#endif
/* (as in dfl_gen.c: clones for AVX2 on Linux x86 with glibc, chosen at load time) */
#if defined(__linux__) && defined(__GLIBC__) && defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
#define DFL_CLONES __attribute__((target_clones("avx2,fma", "default")))
#else
#define DFL_CLONES
#endif

static double X[BG], WG[BG], PR[BG][BH], PI[BG][BH];        /* the nodes, the weights, Filon's factors at the nodes x_g > 0 */
void par_batch_init(const double *gx, const double *gw, const double *plr, const double *pli)
{
    for (int g = 0; g < BG; g++) { X[g] = gx[g]; WG[g] = gw[g]; }
    for (int n = 0; n < BG; n++) for (int g = 0; g < BH; g++) { PR[n][g] = plr[n * BG + BH + g]; PI[n][g] = pli[n * BG + BH + g]; }
}
void par_bstart(par_bwork *W) { LANES { W->pr[l] = 1; W->pi[l] = 0; } memset(W->S, 0, sizeof W->S); }
void par_bsave(const par_bwork *W, par_bstate *s) { memcpy(s->pr, W->pr, sizeof s->pr); memcpy(s->pi, W->pi, sizeof s->pi); memcpy(s->S, W->S, sizeof s->S); }
void par_brestore(par_bwork *W, const par_bstate *s, int l) { W->pr[l] = s->pr[l]; W->pi[l] = s->pi[l]; for (int k = 0; k < 4; k++) W->S[k][l] = s->S[k][l]; }

/* ---- the elementary functions on the lanes ---- */
/* the nearest integer to x as a double, and in the low bits of *b (|x| < 2^31): adding 1.5 2^52 rounds in the last place */
BI double rnd(double x, uint64_t *b)
{
    double t = x + 6755399441055744.0;
    memcpy(b, &t, 8);
    return t - 6755399441055744.0;
}
/* sine and cosine: reduction by pi/2 in three parts (|x| <= 1e5), the kernels of fdlibm */
BI void sc16(double *restrict s, double *restrict c, const double *restrict x)
{
    LANES {
        uint64_t n; double fn = rnd(x[l] * 0.6366197723675814, &n);
        double r = x[l] - fn * 1.5707963267341256; r = r - fn * 6.077100506303966e-11; r = r - fn * 2.0222662487959506e-21;
        double z = r * r;
        double p = z * 1.58969099521155010221e-10 - 2.50507602534068634195e-08; p = p * z + 2.75573137070700676789e-06; p = p * z - 1.98412698298579493134e-04;
        p = p * z + 8.33333333332248946124e-03; p = p * z - 1.66666666666666324348e-01; p = r + r * z * p;
        double q = 2.08757232129817482790e-09 - z * 1.13596475577881948265e-11; q = q * z - 2.75573143513906633035e-07; q = q * z + 2.48015872894767294178e-05;
        q = q * z - 1.38888888888741095749e-03; q = q * z + 4.16666666666666019037e-02; q = (1 - 0.5 * z) + z * z * q;
        /* (the quadrant by the bits of n: the two exchanged where it is odd, the signs) */
        uint64_t bp, bq, od = (uint64_t) 0 - (n & 1), xs, xc; memcpy(&bp, &p, 8); memcpy(&bq, &q, 8);
        xs = ((bp & ~od) | (bq & od)) ^ ((n & 2) << 62); xc = ((bq & ~od) | (bp & od)) ^ (((n + 1) & 2) << 62);
        memcpy(&s[l], &xs, 8); memcpy(&c[l], &xc, 8);
    }
}
BI void sincos16(double *restrict s, double *restrict c, const double *restrict x, double f)
{
    double y[BW], m = 0;
    LANES y[l] = x[l] * f;
    LANES m = fabs(y[l]) > m ? fabs(y[l]) : m;
    sc16(s, c, y);
    if (m > 1e5) for (int l = 0; l < BW; l++) if (fabs(y[l]) > 1e5) { s[l] = sin(y[l]); c[l] = cos(y[l]); }   /* (each lane by its own size) */
}
/* exp, the argument clamped to [-700, 700], zero below */
BI void exp16(double *restrict y, const double *restrict x)
{
    LANES {
        double v = x[l] > 700.0 ? 700.0 : x[l]; v = v < -700.0 ? -700.0 : v;
        uint64_t n; double fn = rnd(v * 1.4426950408889634, &n);
        double r = v - fn * 6.93147180369123816490e-01; r = r - fn * 1.90821492927058770002e-10;
        double p = r * (1.0 / 6227020800.0) + 1.0 / 479001600; p = p * r + 1.0 / 39916800; p = p * r + 1.0 / 3628800; p = p * r + 1.0 / 362880;
        p = p * r + 1.0 / 40320; p = p * r + 1.0 / 5040; p = p * r + 1.0 / 720; p = p * r + 1.0 / 120; p = p * r + 1.0 / 24; p = p * r + 1.0 / 6;
        p = p * r + 0.5; p = p * r + 1; p = p * r + 1;
        uint64_t b = (n + 1023) << 52; double t; memcpy(&t, &b, 8);
        y[l] = x[l] < -700.0 ? 0.0 : p * t;
    }
}
BI void sqrt16(double *restrict y, const double *restrict x) { LANES y[l] = sqrt(x[l]); }

/* a polynomial of degree R (R + 1 coefficients, real and imaginary parts in turn) and its derivative at the real u */
#define HS(k) if (R > k) { d = d * v + p; e = e * v + q; p = p * v + c[2 * k]; q = q * v + c[2 * k + 1]; }
BI void poly16(const int R, const double *restrict u, const double *restrict c, double *restrict a, double *restrict b, double *restrict da, double *restrict db)
{
    if (R <= 8) {
        LANES {
            double v = u[l], p = c[2 * R], q = c[2 * R + 1], d = 0, e = 0;
            HS(7) HS(6) HS(5) HS(4) HS(3) HS(2) HS(1) HS(0)
            a[l] = p; b[l] = q; da[l] = d; db[l] = e;
        }
    } else {
        LANES { a[l] = c[2 * R]; b[l] = c[2 * R + 1]; da[l] = 0; db[l] = 0; }
        for (int k = R - 1; k >= 0; k--) {
            double x = c[2 * k], y = c[2 * k + 1];
            LANES { double v = u[l]; da[l] = da[l] * v + a[l]; db[l] = db[l] * v + b[l]; a[l] = a[l] * v + x; b[l] = b[l] * v + y; }
        }
    }
}
/* 1/P into xr, xi and its square root into rr, ri, on the branch continuous from the last node (pr, pi, which it replaces) */
BI void root16(const double *restrict a, const double *restrict b, double *restrict xr, double *restrict xi, double *restrict rr, double *restrict ri,
               double *restrict pr, double *restrict pi)
{
    double m2[BW], m[BW], h[BW];
    LANES m2[l] = 1 / (a[l] * a[l] + b[l] * b[l]);
    sqrt16(m, m2);
    LANES { xr[l] = a[l] * m2[l]; xi[l] = -b[l] * m2[l]; m2[l] = 0.5 * (m[l] + fabs(xr[l])); }
    sqrt16(h, m2);
    LANES {
        double k = 0.5 * xi[l] / h[l], sr = xr[l] >= 0 ? h[l] : fabs(k), si = xr[l] >= 0 ? k : xi[l] < 0 ? -h[l] : h[l];
        double f = sr * pr[l] + si * pi[l] < 0 ? -1.0 : 1.0;
        rr[l] = f * sr; ri[l] = f * si; pr[l] = f * sr; pi[l] = f * si;
    }
}

/* ---- the factor K_g at the nodes x_g > 0: exp(i a x_g) (big = 0), or Filon's factor sum_k (2k + 1) i^k j_k(a) P_k(x_g) for a < 0
 * (its real part even in x, its imaginary part odd) (bfactor!) ---- */
static void bfactor(par_bwork *W, int big)
{
    if (!big) { for (int g = 0; g < BH; g++) sincos16(W->Ki[g], W->Kr[g], W->a, X[BH + g]); return; }
    double s[BW], c[BW], x[BW], ix[BW], xmin = INFINITY, xmax = 0;
    sincos16(s, c, W->a, 1.0);
    LANES { x[l] = fabs(W->a[l]); ix[l] = 1 / x[l]; }
    for (int l = 0; l < BW; l++) { xmin = x[l] < xmin ? x[l] : xmin; xmax = x[l] > xmax ? x[l] : xmax; }
    /* (upwards for |a| > NG + 1/2, downwards (Miller, from order NG + 26) below it: each for all lanes if any needs it) */
    if (xmax > BG + 0.5) {
        double *J0 = W->J[0], *J1 = W->J[1];
        LANES { double j0 = -s[l] * ix[l]; J0[l] = j0; J1[l] = (j0 - c[l]) * ix[l]; }
        for (int k = 1; k <= BG - 2; k++) {
            double f = 2.0 * k + 1; const double *Ja = W->J[k - 1], *Jb = W->J[k]; double *Jc = W->J[k + 1];
            LANES Jc[l] = f * ix[l] * Jb[l] - Ja[l];
        }
    }
    if (xmin <= BG + 0.5) {
        double fp[BW], fc[BW], S[BW];
        LANES { fp[l] = 0; fc[l] = 1e-150; S[l] = 0; }
        for (int k = BG + 26; k >= 1; k--) {
            double f = 2.0 * k + 1;
            LANES { double q = fc[l]; S[l] = f * q * q + S[l]; double fm = f * ix[l] * q - fp[l]; fp[l] = q; fc[l] = fm; }
            if (k <= BG) memcpy(W->M[k - 1], fc, sizeof fc);
        }
        LANES {
            if (x[l] > BG + 0.5) continue;
            double q = fc[l], sc = 1 / sqrt(S[l] + q * q), j0 = -s[l] * ix[l], j1 = (j0 - c[l]) * ix[l];
            if (fabs(j0) >= fabs(j1) ? (j0 > 0) != (W->M[0][l] > 0) : (j1 > 0) != (W->M[1][l] > 0)) sc = -sc;
            for (int k = 0; k < BG; k++) W->J[k][l] = W->M[k][l] * sc;
        }
    }
    for (int g = 0; g < BH; g++) {                   /* (j_k(-x) = (-1)^k j_k(x): the odd k, the imaginary part, change sign) */
        double kr[BW], ki[BW];
        LANES { kr[l] = 0; ki[l] = 0; }
        for (int k = 0; k < BG; k += 2) {
            double p = PR[k][g], q = PI[k + 1][g]; const double *Ja = W->J[k], *Jb = W->J[k + 1];
            LANES { kr[l] = p * Ja[l] + kr[l]; ki[l] = ki[l] - q * Jb[l]; }
        }
        memcpy(W->Kr[g], kr, sizeof kr); memcpy(W->Ki[g], ki, sizeof ki);
    }
}

/* the factor for a = q of either sign on each lane by its own size: Filon's from PAR_BAF on, the plain one below (that for all lanes
 * with plain = 1).  Both are made only where the lanes differ */
static void bfactors(par_bwork *W, const double *q, int plain)
{
    int nb = 0;
    if (!plain) for (int l = 0; l < BW; l++) nb += fabs(q[l]) >= PAR_BAF;
    LANES W->a[l] = q[l];
    if (nb == 0) { bfactor(W, 0); return; }
    double kr[BH][BW], ki[BH][BW];
    if (nb < BW) { bfactor(W, 0); memcpy(kr, W->Kr, sizeof kr); memcpy(ki, W->Ki, sizeof ki); }
    LANES W->a[l] = fabs(q[l]) >= PAR_BAF ? -fabs(q[l]) : -PAR_BAF;
    bfactor(W, 1);
    for (int l = 0; l < BW; l++) {
        if (!(fabs(q[l]) >= PAR_BAF)) for (int g = 0; g < BH; g++) { W->Kr[g][l] = kr[g][l]; W->Ki[g][l] = ki[g][l]; }
        else if (q[l] > 0) for (int g = 0; g < BH; g++) W->Ki[g][l] = -W->Ki[g][l];
    }
}

/* ---- the panel with u = z e^{-L/2} (bnode!, bpanel!) ---- */
BI void bnode(par_bwork *restrict W, const int R, double z, const double *restrict E, const double *restrict C, double lam, double w,
              const double *restrict Kr, const double *restrict Ki, double sk, double *restrict tr, double *restrict ti, double *restrict dr, double *restrict di)
{
    double u[BW], a[BW], b[BW], da[BW], db[BW], xr[BW], xi[BW], rr[BW], ri[BW], er = w * E[0], ei = w * E[1];
    const double *restrict si = W->si;
    LANES u[l] = z * si[l];
    poly16(R, u, C, a, b, da, db);
    root16(a, b, xr, xi, rr, ri, W->pr, W->pi);
    LANES {
        double vr = er * rr[l] - ei * ri[l], vi = er * ri[l] + ei * rr[l], kr = Kr[l], ki = sk * Ki[l];     /* E w P^{-1/2} */
        double fr = vr * kr - vi * ki, fi = vr * ki + vi * kr, u4 = 0.25 * u[l];                            /* -(u/2)(-i lam - P'/(2P)) */
        double gr = u4 * (da[l] * xr[l] - db[l] * xi[l]), gi = u4 * (da[l] * xi[l] + db[l] * xr[l] + 2 * lam);
        tr[l] += fr; ti[l] += fi; dr[l] += fr * gr - fi * gi; di[l] += fr * gi + fi * gr;
    }
}
BI void bpanel_(par_bwork *restrict W, const int R, const double *restrict z, const double *restrict E, const double *restrict C, double hh, double mid, double lam)
{
    double tr[BW] = {0}, ti[BW] = {0}, dr[BW] = {0}, di[BW] = {0}, cr[BW], ci[BW], q[BW];
    LANES q[l] = -lam * hh * W->si[l];
    bfactors(W, q, 0);
    sincos16(ci, cr, W->si, -lam * mid);
    for (int g = 0; g < BG; g++) {
        int k = g < BH ? BH - 1 - g : g - BH;
        bnode(W, R, z[g], E + 2 * g, C + 2 * (R + 1) * g, lam, WG[g], W->Kr[k], W->Ki[k], g < BH ? -1.0 : 1.0, tr, ti, dr, di);
    }
    double *S0 = W->S[0], *S1 = W->S[1], *S2 = W->S[2], *S3 = W->S[3];
    LANES {
        S0[l] += hh * (cr[l] * tr[l] - ci[l] * ti[l]); S1[l] += hh * (cr[l] * ti[l] + ci[l] * tr[l]);
        S2[l] += hh * (cr[l] * dr[l] - ci[l] * di[l]); S3[l] += hh * (cr[l] * di[l] + ci[l] * dr[l]);
    }
}

/* ---- the general panel: a fixed start (the factor exp{g02 u N/P}, whose phase is taken into Filon's) and a = -sg c0 > 0 (u no
 * longer proportional to z) (gnode!, gpanel!) ---- */
BI void gnode(par_bwork *restrict W, const int R, const int fx, double z, const double *restrict E, const double *restrict C, const double *restrict N,
              double g02, double a0, double lam, double w, int g, double *restrict lg, double *restrict dlg)
{
    double u[BW], gw[BW], du[BW], dg[BW], rt[BW], a[BW], b[BW], da[BW], db[BW], xr[BW], xi[BW], rr[BW], ri[BW];
    double er = E[0], ei = E[1], iz = w / z, a2 = a0 * a0, z2 = z * z;
    double vr[BW], vi[BW], gr[BW], gi[BW];
    const double *restrict om = W->om;
    LANES du[l] = 4 * om[l] * z2 + a2;
    sqrt16(rt, du);
    LANES {
        double ir = 1 / rt[l], v = 2 * z2 / (a0 + rt[l]);
        u[l] = v; gw[l] = (a0 + rt[l]) * ir; du[l] = -om[l] * v * v * ir; dg[l] = -2 * a0 * om[l] * z2 * ir * ir * ir;
    }
    poly16(R, u, C, a, b, da, db);
    root16(a, b, xr, xi, rr, ri, W->pr, W->pi);
    LANES {
        double qr = da[l] * xr[l] - db[l] * xi[l], qi = da[l] * xi[l] + db[l] * xr[l];                      /* P'/P */
        vr[l] = er * rr[l] - ei * ri[l]; vi[l] = er * ri[l] + ei * rr[l]; gr[l] = -0.5 * qr; gi[l] = -0.5 * qi;
        da[l] = qr; db[l] = qi;
    }
    if (fx) {                                        /* X = g0^2 u n(u)/P, X' = g0^2 {(n + u n')/P - u n/P P'/P} */
        double na[BW], nb[BW], ea[BW], eb[BW], Xr[BW], Xi[BW], e[BW], s[BW], c[BW];
        poly16(R - 1, u, N, na, nb, ea, eb);
        LANES {
            double v = u[l], br = na[l] * xr[l] - nb[l] * xi[l], bi = na[l] * xi[l] + nb[l] * xr[l], p = na[l] + v * ea[l], q = nb[l] + v * eb[l];
            double cr = p * xr[l] - q * xi[l], ci = p * xi[l] + q * xr[l], ubr = v * br, ubi = v * bi;
            double hr = ubr * da[l] - ubi * db[l], hi = ubr * db[l] + ubi * da[l];
            gr[l] += g02 * (cr - hr); gi[l] += g02 * (ci - hi); Xr[l] = g02 * ubr; Xi[l] = g02 * ubi;
        }
        memcpy(W->Y[g], Xi, sizeof Xi);
        exp16(e, Xr); sincos16(s, c, Xi, 1.0);
        LANES { double p = e[l] * c[l], q = e[l] * s[l], x = vr[l]; vr[l] = x * p - vi[l] * q; vi[l] = x * q + vi[l] * p; }
    }
    double *restrict Fr = W->Fr[g], *restrict Fi = W->Fi[g], *restrict Dr = W->Dr[g], *restrict Di = W->Di[g], *restrict U = W->U[g];
    LANES {
        double kr = gw[l] * du[l] * gr[l] + dg[l], ki = gw[l] * du[l] * (gi[l] - lam);
        Fr[l] = w * vr[l] * gw[l]; Fi[l] = w * vi[l] * gw[l]; U[l] = u[l];
        Dr[l] = w * (vr[l] * kr - vi[l] * ki); Di[l] = w * (vr[l] * ki + vi[l] * kr);
        lg[l] += iz * gw[l]; dlg[l] += iz * dg[l];
    }
}
BI void gfac(double *restrict tr, double *restrict ti, double *restrict dr, double *restrict di, const double *restrict Kr, const double *restrict Ki, double sk,
             const double *restrict c, const double *restrict s, const double *restrict Fr, const double *restrict Fi, const double *restrict Dr, const double *restrict Di)
{
    LANES {
        double kr = Kr[l], ki = sk * Ki[l], pa = kr * c[l] - ki * s[l], pb = kr * s[l] + ki * c[l];
        tr[l] += pa * Fr[l] - pb * Fi[l]; ti[l] += pa * Fi[l] + pb * Fr[l]; dr[l] += pa * Dr[l] - pb * Di[l]; di[l] += pa * Di[l] + pb * Dr[l];
    }
}
static void gsum(par_bwork *W, const double *z, int fx, double hh, double mid, double lam, double a, int sub, const double *lg, const double *dlg)
{
    double um[BW], th[BW], q[BW], y[BW], s[BW], c[BW], tr[BW] = {0}, ti[BW] = {0}, dr[BW] = {0}, di[BW] = {0};
    LANES { double rt = sqrt(a * a + 4 * W->om[l] * mid * mid); um[l] = 2 * mid * mid / (a + rt); th[l] = -lam * um[l] * (a + rt) / (rt * mid); }
    if (fx) {
        double dz = z[BH] - z[BH - 1];
        LANES {                                      /* the start's phase rate from the two middle nodes, unwrapped by the exponent's own (unalias) */
            double cr = W->Fr[BH][l] * W->Fr[BH - 1][l] + W->Fi[BH][l] * W->Fi[BH - 1][l], ci = W->Fi[BH][l] * W->Fr[BH - 1][l] - W->Fr[BH][l] * W->Fi[BH - 1][l];
            double p = atan2(ci, cr); p -= 2 * M_PI * floor((p - (W->Y[BH][l] - W->Y[BH - 1][l])) / (2 * M_PI) + 0.5);
            if (isfinite(p)) th[l] += p / dz;
        }
    }
    LANES q[l] = th[l] * hh;
    /* (never Filon's factor on [0, e], where the integrand has the pole 1/z that only the difference from 1/z takes away) */
    bfactors(W, q, !(mid > hh * (1 + 1e-9)));
    for (int g = 0; g < BG; g++) {
        int k = g < BH ? BH - 1 - g : g - BH; double dz = z[g] - mid; const double *U = W->U[g];
        LANES y[l] = -lam * (U[l] - um[l]) - th[l] * dz;                                                   /* the residual phase */
        sincos16(s, c, y, 1.0);
        gfac(tr, ti, dr, di, W->Kr[k], W->Ki[k], g < BH ? -1.0 : 1.0, c, s, W->Fr[g], W->Fi[g], W->Dr[g], W->Di[g]);
    }
    sincos16(s, c, um, -lam);
    double f = sub ? 1.0 : 0.0, *S0 = W->S[0], *S1 = W->S[1], *S2 = W->S[2], *S3 = W->S[3];
    LANES {
        S0[l] += hh * (c[l] * tr[l] - s[l] * ti[l] - f * lg[l]); S1[l] += hh * (c[l] * ti[l] + s[l] * tr[l]);
        S2[l] += hh * (c[l] * dr[l] - s[l] * di[l] - f * dlg[l]); S3[l] += hh * (c[l] * di[l] + s[l] * dr[l]);
    }
}
#define GNODES(R, fx) for (int g = 0; g < BG; g++) gnode(W, R, fx, z[g], E + 2 * g, C + 2 * (R + 1) * g, N + 2 * (R > 0 ? R : 1) * g, g02, a, lam, WG[g], g, lg, dlg)

/* one function a number of coefficients */
#define PANELS(R) \
DFL_CLONES static void bpanel##R(par_bwork *W, const double *z, const double *E, const double *C, double hh, double mid, double lam) { bpanel_(W, R, z, E, C, hh, mid, lam); } \
DFL_CLONES static void gnodes##R(par_bwork *W, const double *z, const double *E, const double *C, const double *N, double g02, double a, double lam, double *lg, double *dlg) \
{ if (g02 != 0) GNODES(R, 1); else GNODES(R, 0); }
PANELS(1) PANELS(2) PANELS(3) PANELS(4) PANELS(5) PANELS(6) PANELS(7) PANELS(8)
static void bpanel_any(par_bwork *W, int r, const double *z, const double *E, const double *C, double hh, double mid, double lam) { bpanel_(W, r, z, E, C, hh, mid, lam); }
static void gnodes_any(par_bwork *W, int r, const double *z, const double *E, const double *C, const double *N, double g02, double a, double lam, double *lg, double *dlg)
{
    if (g02 != 0 && r > 0) GNODES(r, 1); else GNODES(r, 0);
}
void par_bpanel(par_bwork *W, int r, const double *z, const cdouble *E, const cdouble *C, double hh, double mid, double lam)
{
    typedef void (*fun)(par_bwork *, const double *, const double *, const double *, double, double, double);
    static const fun f[9] = {NULL, bpanel1, bpanel2, bpanel3, bpanel4, bpanel5, bpanel6, bpanel7, bpanel8};
    if (r >= 1 && r <= 8) f[r](W, z, (const double *) E, (const double *) C, hh, mid, lam);
    else bpanel_any(W, r, z, (const double *) E, (const double *) C, hh, mid, lam);
}
void par_gpanel(par_bwork *W, int r, const double *z, const cdouble *E, const cdouble *C, const cdouble *N, double hh, double mid,
                double lam, double a, double g02, int sub)
{
    typedef void (*fun)(par_bwork *, const double *, const double *, const double *, const double *, double, double, double, double *, double *);
    static const fun f[9] = {NULL, gnodes1, gnodes2, gnodes3, gnodes4, gnodes5, gnodes6, gnodes7, gnodes8};
    double lg[BW] = {0}, dlg[BW] = {0};
    if (r >= 1 && r <= 8) f[r](W, z, (const double *) E, (const double *) C, (const double *) N, g02, a, lam, lg, dlg);
    else gnodes_any(W, r, z, (const double *) E, (const double *) C, (const double *) N, g02, a, lam, lg, dlg);
    gsum(W, z, g02 != 0 && r > 0, hh, mid, lam, a, sub, lg, dlg);
}

/* ---- the table at the nodes of the rule in y (yleaf) ---- */
BI void yweights(double *restrict s, double *restrict k, double (*restrict w)[BW], const double *restrict ylog, double dl, double sc, double kmax)
{
    LANES {
        double x = (dl - ylog[l]) * sc + 1; uint64_t n;
        double f = rnd(x - 0.5, &n); f = f < 3 ? 3 : f; f = f > kmax ? kmax : f; k[l] = f; s[l] = x - f;    /* (at an integer x either side will do) */
    }
    LANES {
        double d2 = s[l], d0 = d2 + 2, d1 = d2 + 1, d3 = d2 - 1, d4 = d2 - 2, d5 = d2 - 3;
        double p01 = d0 * d1, p012 = p01 * d2, p0123 = p012 * d3, q45 = d4 * d5, q345 = d3 * q45, q2345 = d2 * q345;
        w[0][l] = d1 * q2345 * (-1.0 / 120); w[1][l] = d0 * q2345 * (1.0 / 24); w[2][l] = p01 * q345 * (-1.0 / 12);
        w[3][l] = p012 * q45 * (1.0 / 12); w[4][l] = p0123 * d5 * (-1.0 / 24); w[5][l] = p0123 * d4 * (1.0 / 120);
    }
}
DFL_CLONES static void yleaf16(const double *tb, const double *ylog, const double *kr, const double *ki, double dl, double sc, double kmax, double sg, double *ar, double *ai)
{
    double s[BW], k[BW], w[6][BW], vr[BW], vi[BW], a = 0, b = 0;
    yweights(s, k, w, ylog, dl, sc, kmax);
    LANES {
        const double *p = tb + 2 * ((int) k[l] - 3);
        double x = w[0][l] * p[0], y = w[0][l] * p[1];
        x += w[1][l] * p[2]; y += w[1][l] * p[3]; x += w[2][l] * p[4]; y += w[2][l] * p[5]; x += w[3][l] * p[6]; y += w[3][l] * p[7];
        x += w[4][l] * p[8]; y += w[4][l] * p[9]; x += w[5][l] * p[10]; y += w[5][l] * p[11];
        vr[l] = x; vi[l] = y;
    }
    LANES { double q = sg * ki[l], x = vr[l], y = vi[l]; vr[l] = kr[l] * x - q * y; vi[l] = kr[l] * y + q * x; }
    LANES { a += vr[l]; b += vi[l]; }
    *ar += a; *ai += b;
}
void par_yleaf(const cdouble *tb, int mt, const double *ylog, const double *kr, const double *ki, double dl, double sc, double sg, int m1, int m2, double *ar, double *ai)
{
    int m = m1; const double *t = (const double *) tb;
    for (; m + BW <= m2; m += BW) yleaf16(t, ylog + m, kr + m, ki + m, dl, sc, mt - 3, sg, ar, ai);
    if (m < m2) {                                    /* (the rest, filled up with weights of zero) */
        double y[BW], a[BW], b[BW]; int n = m2 - m;
        LANES { y[l] = ylog[m + (l < n ? l : n - 1)]; a[l] = l < n ? kr[m + l] : 0.0; b[l] = l < n ? ki[m + l] : 0.0; }
        yleaf16(t, y, a, b, dl, sc, mt - 3, sg, ar, ai);
    }
}

/* ---- the grid's exponentials and the tables' matrix products ---- */
void par_gridexp(int n, const cdouble *LE, const double *z, cdouble *E)
{
    double a[BW], b[BW], e[BW], s[BW], c[BW];
    for (int k = 0; k < n; k += BW) {
        int m = n - k < BW ? n - k : BW;
        LANES { cdouble v = LE[k + (l < m ? l : m - 1)]; a[l] = creal(v); b[l] = cimag(v); }
        exp16(e, a); sincos16(s, c, b, 1.0);
        for (int l = 0; l < m; l++) { double f = e[l] / z[k + l]; E[k + l] = CPX(f * c[l], f * s[l]); }
    }
}
BI void axpy4(int m, const double *restrict A, const double *restrict B, const double *restrict C, const double *restrict D, const double *x, double *restrict y)
{
    double p = x[0], q = x[2], r = x[4], s = x[6];
    for (int i = 0; i < m; i++) y[i] = p * A[i] + (q * B[i] + (r * C[i] + (s * D[i] + y[i])));
}
DFL_CLONES static void rmul_(int m, int n, const double *M, const double *x, double *a, double *b)
{
    int k = 0;
    for (; k + 4 <= n; k += 4) {
        const double *A = M + (size_t) k * m, *B = A + m, *C = B + m, *D = C + m;
        axpy4(m, A, B, C, D, x + 2 * k, a); axpy4(m, A, B, C, D, x + 2 * k + 1, b);
    }
    for (; k < n; k++) { const double *A = M + (size_t) k * m; double p = x[2 * k], q = x[2 * k + 1]; for (int i = 0; i < m; i++) { a[i] += p * A[i]; b[i] += q * A[i]; } }
}
void par_rmul(int m, int n, const double *M, const cdouble *x, cdouble *y)
{
    double a[1024] = {0}, b[1024] = {0};             /* (m = 641 at most: the 65 points of a leaf) */
    rmul_(m, n, M, (const double *) x, a, b);
    for (int i = 0; i < m; i++) y[i] = CPX(a[i], b[i]);
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* one argument, the sixteen nodes of a panel together (src/DFPar_nodes.jl of DFLimit.jl; the drivers in dfl_par_nodes.h): the turning
 * side, whose panels in theta and on the ray differ from argument to argument, and the peak above the unit root, whose sub-panels do */
static double BW16[BG];                              /* the barycentric weights of the nodes */
void par_batch_bary(const double *w) { for (int g = 0; g < BG; g++) BW16[g] = w[g]; }
#define CM(x, y, a, b, c, d) double x = (a) * (c) - (b) * (d), y = (a) * (d) + (b) * (c)
/* P^{-1/2} (the principal root) into rr, ri and 1/P into xr, xi, from P = a + i b (xr, xi may be a, b) */
BI void nroot(const double *a, const double *b, double *xr, double *xi, double *restrict rr, double *restrict ri)
{
    double m2[BW], m[BW], h[BW], x[BW], y[BW];
    LANES m2[l] = 1 / (a[l] * a[l] + b[l] * b[l]);
    sqrt16(m, m2);
    LANES { x[l] = a[l] * m2[l]; y[l] = -b[l] * m2[l]; m2[l] = 0.5 * (m[l] + fabs(x[l])); }
    sqrt16(h, m2);
    LANES { double k = 0.5 * y[l] / h[l]; rr[l] = x[l] >= 0 ? h[l] : fabs(k); ri[l] = x[l] >= 0 ? k : y[l] < 0 ? -h[l] : h[l]; }
    LANES { xr[l] = x[l]; xi[l] = y[l]; }
}
DFL_CLONES static void ninterp1(double *restrict b, const double *restrict s, int nc, double x)
{
    double w[BG], den = 0;
    for (int h = 0; h < BG; h++) w[h] = BW16[h] / (x - X[h]);
    for (int h = 0; h < BG; h++) den += w[h];
    den = 1 / den;
    for (int h = 0; h < BG; h++) w[h] *= den;
    for (int m = 0; m < nc; m++) {
        const double *c = s + (size_t) m * BG; double t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int h = 0; h < BG; h += 4) { t0 += w[h] * c[h]; t1 += w[h + 1] * c[h + 1]; t2 += w[h + 2] * c[h + 2]; t3 += w[h + 3] * c[h + 3]; }
        b[(size_t) m * BG] = (t0 + t1) + (t2 + t3);
    }
}
void par_ninterp(double *B, const double *S, int cols, int nc, par_nwork *W, const double *edges, int np)
{
    double zmax = edges[np];
    for (int g = 0; g < BG; g++) {
        double z = W->z[g];
        if (!(z < zmax)) { for (int m = 0; m < nc; m++) B[g + (size_t) m * BG] = 0; B[g] = -1e4; B[g + 2 * BG] = 1; continue; }
        int p = W->pan;
        while (p < np && edges[p] <= z) p++;
        while (p > 1 && edges[p - 1] > z) p--;
        W->pan = p;
        const double *s = S + (size_t) (p - 1) * BG * cols; double lo = edges[p - 1], hi = edges[p], x = (z - (lo + hi) / 2) / ((hi - lo) / 2);
        int hit = -1; for (int h = 0; h < BG; h++) if (x == X[h]) hit = h;
        if (hit >= 0) { for (int m = 0; m < nc; m++) B[g + (size_t) m * BG] = s[hit + (size_t) m * BG]; continue; }
        ninterp1(B + g, s, nc, x);
    }
}
DFL_CLONES void par_namp(par_nwork *W, const double *B, const double *f)
{
    double e[BW], s[BW], c[BW];
    exp16(e, B); sincos16(s, c, B + BG, 1.0);
    LANES { W->ar[l] = f[l] * e[l] * c[l]; W->ai[l] = f[l] * e[l] * s[l]; }
}
DFL_CLONES void par_ncore(par_nwork *W, const double *M, int r, int fx, double g02, int rev, int der)
{
    double *u = W->u, *a = W->a, *b = W->b, *da = W->da, *db = W->db, *vr = W->vr, *vi = W->vi, *h1 = W->h1, *h2 = W->h2, *h3 = W->h3, *h4 = W->h4, *lr = W->lr, *li = W->li;
    const double *c = M + (size_t) (2 + 2 * r) * BG;
    { double p[BW], q[BW], d[BW], e[BW];
      LANES { p[l] = c[l]; q[l] = c[BG + l]; d[l] = 0; e[l] = 0; }
      for (int m = r - 1; m >= 0; m--) {
          c = M + (size_t) (2 + 2 * m) * BG;
          if (der) LANES { d[l] = d[l] * u[l] + p[l]; e[l] = e[l] * u[l] + q[l]; }
          LANES { p[l] = p[l] * u[l] + c[l]; q[l] = q[l] * u[l] + c[BG + l]; }
      }
      LANES { a[l] = p[l]; b[l] = q[l]; da[l] = d[l]; db[l] = e[l]; } }
    nroot(a, b, a, b, vr, vi);                       /* (a, b: 1/P from here) */
    double pr = W->pr, pj = W->pi;
    for (int i = 0; i < BG; i++) {
        int g = rev ? BG - 1 - i : i;
        if (vr[g] * pr + vi[g] * pj < 0) { vr[g] = -vr[g]; vi[g] = -vi[g]; }
        pr = vr[g]; pj = vi[g];
    }
    W->pr = pr; W->pi = pj;
    if (der) LANES { CM(x, y, da[l], db[l], a[l], b[l]); da[l] = x; db[l] = y; lr[l] = -0.5 * x; li[l] = -0.5 * y; }      /* (P'/P) */
    if (fx) {
        c = M + (size_t) (2 + 4 * r) * BG;
        LANES { h1[l] = c[l]; h2[l] = c[BG + l]; h3[l] = 0; h4[l] = 0; }
        for (int m = r - 1; m >= 1; m--) {
            c = M + (size_t) (2 + 2 * r + 2 * m) * BG;
            if (der) LANES { h3[l] = h3[l] * u[l] + h1[l]; h4[l] = h4[l] * u[l] + h2[l]; }
            LANES { h1[l] = h1[l] * u[l] + c[l]; h2[l] = h2[l] * u[l] + c[BG + l]; }
        }
        double xr[BW], xj[BW], e[BW], s[BW], cs[BW];
        LANES { CM(x, y, h1[l], h2[l], a[l], b[l]); h1[l] = x; h2[l] = y; double f = g02 * u[l]; xr[l] = f * x; xj[l] = f * y; W->xi[l] = xj[l]; }
        exp16(e, xr); sincos16(s, cs, xj, 1.0);      /* (clamped at e^700: 0 times infinity is not a number) */
        LANES { CM(x, y, vr[l], vi[l], e[l] * cs[l], e[l] * s[l]); vr[l] = x; vi[l] = y; }
        if (der) LANES {                             /* X' = g0^2 {(n + u n')/P - u n/P P'/P}, n/P in h1, h2 */
            CM(x, y, u[l] * h3[l], u[l] * h4[l], a[l], b[l]); CM(p, q, u[l] * h1[l], u[l] * h2[l], da[l], db[l]);
            lr[l] += g02 * (h1[l] + x - p); li[l] += g02 * (h2[l] + y - q);
        }
    }
    LANES { CM(x, y, vr[l], vi[l], W->ar[l], W->ai[l]); vr[l] = x; vi[l] = y; }
}
void par_nfilon(par_nwork *W, const double *j)
{
    double kr[BH] = {0}, ki[BH] = {0};
    for (int n = 0; n < BG; n += 2) {
        double x = j[n], y = j[n + 1];
        for (int g = 0; g < BH; g++) kr[g] += PR[n][g] * x;
        for (int g = 0; g < BH; g++) ki[g] += PI[n + 1][g] * y;
    }
    for (int g = 0; g < BH; g++) { W->kr[BH + g] = W->kr[BH - 1 - g] = kr[g]; W->ki[BH + g] = ki[g]; W->ki[BH - 1 - g] = -ki[g]; }
}
DFL_CLONES cdouble par_nsum(const par_nwork *W, const double *f, int filon, int rev)
{
    double s[BW], c[BW], p[BW], q[BW], x = 0, y = 0, sk = rev ? -1.0 : 1.0;
    sincos16(s, c, W->s, 1.0);
    if (filon) LANES { CM(a, b, c[l], s[l], W->kr[l], sk * W->ki[l]); c[l] = a; s[l] = b; }
    LANES { CM(a, b, c[l], s[l], W->vr[l], W->vi[l]); double w = WG[l] * f[l]; p[l] = w * a; q[l] = w * b; }
    LANES x += p[l];
    LANES y += q[l];
    return CPX(x, y);
}
DFL_CLONES void par_nmap(par_nwork *W, int kind, double a, double om)
{
    double *z = W->z, *u = W->u, *d = W->d, *gw = W->gw, q[BW], rt[BW], a2 = a * a, io = 1 / (2 * om), f = (kind == 1 || kind == 2 ? -4 : 4) * om;
    LANES { double v = f * (z[l] * z[l]) + a2; q[l] = v > 0 ? v : 0; }
    sqrt16(rt, q);
    if (kind == 0) LANES {
        double z2 = z[l] * z[l], ir = 1 / rt[l], x = 2 * z2 / (a + rt[l]);
        u[l] = x; gw[l] = (a + rt[l]) * ir; W->du[l] = -om * x * x * ir; W->dg[l] = -2 * a * om * z2 * ir * ir * ir;
    } else if (kind == 1) LANES { u[l] = 2 * (z[l] * z[l]) / (a + rt[l]); gw[l] = (a + rt[l]) / rt[l]; }
    else { double sd = kind == 2 ? -2 : 2; LANES { double z2 = z[l] * z[l], x = (a + rt[l]) * io; u[l] = x; gw[l] = 2 * z2 / (rt[l] * x); d[l] = sd * z2 / (a + rt[l]); } }
}
void par_nturnz(par_nwork *W, double zm, double md, double hh)
{
    double t[BW], s[BW], c[BW];
    LANES t[l] = md + hh * X[l];
    sincos16(s, c, t, 1.0);
    LANES W->z[l] = zm * c[l];
}
void par_nturnu(par_nwork *W, double um, double us, double sd, double md, double hh, double *f)
{
    double t[BW], s[BW], c[BW];                      /* theta/2 = pi/4 +- delta/2 */
    LANES t[l] = 0.25 * M_PI + 0.5 * sd * (md + hh * X[l]);
    sincos16(s, c, t, 1.0);
    LANES { W->u[l] = 2 * um * s[l] * s[l]; f[l] = c[l] / s[l]; W->d[l] = -us * c[l] * c[l]; }
}
DFL_CLONES void par_nray(par_nwork *W, const double *B, int r, int fx, double g02, double um)
{
    double *ds = W->gw, *a = W->a, *b = W->b, *da = W->da, *db = W->db, *h1 = W->h1, *h2 = W->h2, *ax = W->h4, *rx = W->lr, aw[BW], p2[BW], q2[BW], s1[BW], s2[BW];
    const double *c = B + (size_t) (2 + 2 * r) * BG, *cr = c;
    static const double one[BW] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    par_namp(W, B, one);
    LANES { a[l] = c[l]; b[l] = c[BG + l]; da[l] = 0; db[l] = 0; }      /* P and P' at w = u_m - i s, s = i w */
    for (int m = r - 1; m >= 0; m--) {
        c = B + (size_t) (2 + 2 * m) * BG;
        LANES {
            CM(p, q, da[l], db[l], um, -ds[l]); da[l] = p + a[l]; db[l] = q + b[l];
            CM(x, y, a[l], b[l], um, -ds[l]); a[l] = x + c[l]; b[l] = y + c[BG + l];
        }
    }
    LANES aw[l] = cr[l] * cr[l] + cr[BG + l] * cr[BG + l];
    for (int m = 0; m < r; m++) LANES aw[l] *= um * um + ds[l] * ds[l];
    LANES { p2[l] = a[l] * a[l] + b[l] * b[l]; q2[l] = da[l] * da[l] + db[l] * db[l]; }
    sqrt16(s1, p2); sqrt16(s2, aw);
    LANES W->d[l] = s1[l] / (s2[l] > 1.0 ? s2[l] : 1.0);
    sqrt16(s2, q2);
    LANES { W->du[l] = s1[l] / (s2[l] > 1e-300 ? s2[l] : 1e-300); ax[l] = 0; rx[l] = 0; }
    nroot(a, b, da, db, W->vr, W->vi);               /* (da, db: 1/P from here) */
    if (fx) {
        double e[BW], s[BW], cs[BW], xj[BW];
        c = B + (size_t) (2 + 4 * r) * BG;
        LANES { h1[l] = c[l]; h2[l] = c[BG + l]; }
        for (int m = r - 1; m >= 1; m--) { c = B + (size_t) (2 + 2 * r + 2 * m) * BG; LANES { CM(p, q, h1[l], h2[l], um, -ds[l]); h1[l] = p + c[l]; h2[l] = q + c[BG + l]; } }
        LANES { CM(p, q, h1[l], h2[l], da[l], db[l]); CM(x, y, g02 * p, g02 * q, um, -ds[l]); rx[l] = x; xj[l] = y; p2[l] = x * x + y * y; }
        sqrt16(ax, p2); exp16(e, rx); sincos16(s, cs, xj, 1.0);
        LANES { CM(p, q, W->vr[l], W->vi[l], e[l] * cs[l], e[l] * s[l]); h1[l] = p; h2[l] = q; }
    }
}
void par_nrayval(par_nwork *W, double um, int fx)
{
    double rb[BW], pr = W->pr, pj = W->pi, *vr = W->vr, *vi = W->vi, *ds = W->gw; const double *x = fx ? W->h1 : vr, *y = fx ? W->h2 : vi;
    for (int g = 0; g < BG; g++) { double f = vr[g] * pr + vi[g] * pj < 0 ? -1.0 : 1.0; rb[g] = f; pr = f * vr[g]; pj = f * vi[g]; }
    W->pr = pr; W->pi = pj;
    LANES {
        CM(p, q, x[l] * rb[l], y[l] * rb[l], W->ar[l], W->ai[l]); double i2 = 1 / (um * um + ds[l] * ds[l]);
        CM(s, t, p, q, um * i2, ds[l] * i2); vr[l] = s; vi[l] = t;
    }
}
