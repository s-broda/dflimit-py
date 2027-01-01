/* dfl_par.c: the limiting distribution of the t-ratio by the formula along parabolas, a port of src/DFPar.jl of
 * DFLimit.jl (the module DFLimit.DFDet.DFPar, round three of dev/parabola/Parab2.jl, which documents the rules and their
 * checks): the characteristic function of (U, V) on the parabolas t2 = om t1^2 - c0 t1 of the plane,
 *
 *   P(T <= q) = 1/2 - pi^{-3/2} Im{ e^{-i sg pi/4} 2 int_0^inf exp(i sg y^2) Psi(sg q^2/(4 y^2)) dy },   sg = -sign(q),
 *   Psi(om)   = int_0^inf [ phi(u, om u^2 - c0 u) - 1{u < 1} ] du/u,
 *
 * the density the same with dPsi/dlog|om| in place of Psi, times -2/q; where the parabola turns (sg c0 > 0) Psi is split
 * into S + exp(-i lam c0/om) A with S and A smooth: at the turn, the split closed by the steepest-descent ray of exp(-i lam u)
 * (psid_ray, below a break of the table; as in DFLimit.jl, src/DFPar.jl).  The grid in z with the transforms of the general engine (det_mgfparts,
 * det_vol_parts, det_step_parts: mgfparts of DFDet.jl), the Filon panels, the lazy tables of Psi in L = log|om| with their
 * asymptotic top, the split on the side on which the parabola turns, the rules in y, the series about q = 0, the guard
 * (pcdf, ppdf, pquantile).  The names follow the Julia source; panel numbers in the comments and loops are Julia's (from 1).
 * The user-level functions are in dfl_par_api.c. */
#include "dfl_par_int.h"
#include <limits.h>
#include "dfl_det_tree.h"
#include "dfl_par_batch.h"

/* the parts of the fast route in use (par_fast_set; all by default, 0: the engine of before December 2026, a check): the
 * transforms at the grid's nodes by merged blocks (dfl_det_tree.c), the table's values by batches (dfl_par_batch.c),
 * the values from the finished table by yfast, and the turning side and the peak by whole panels (dfl_par_nodes.h) */
static int FAST = PAR_FAST_ALL;
void par_fast_set(int parts) { FAST = parts < 0 ? PAR_FAST_ALL : parts; }
int par_fast_get(void) { return FAST; }

/* ------------------------------------------------------------------ constants of the rules ------------------------ */
#define NG 16
#define AF 10.0                     /* |a| below which a panel's phase is taken by the Gauss rule itself */
#define DEXT 7                      /* the degree of the fit on the reference panel */
#define PKW1 1.0
#define PKW2 6.0                    /* split a panel when the peak's width < its width/PKW1 and its distance < PKW2 widths */
#define PKD 16.0
#define PKWM 0.25                   /* on the monotone side a peak up to 1/PKWM panels wide is split, in the panels where its root dominates */
#define PKDOM 0.25                  /* (peakroots: the other roots below PKDOM |mu_1| by Fujiwara's bound) */
#define ADEPH 0.5                   /* A's tail in y by the rule with Euler where its phase turns by more than ADEPH a unit of x (aosc) */
#define RESMAX 0.5                  /* the largest quadratic residual phase (radians, half a panel) left to the interpolant */
#define ZSF 5e-3                    /* z_s = ZSF R_f (the extrapolation, where no first panel applies) */
#define FPF 0.25                    /* the first panel [0, e], e <= FPF R_f */
#define KG 40                       /* the smallest geometric edge is 2^-KG */
#define NTAU 20                     /* Chebyshev nodes in tau = z^2 on [0, tau_m] */
#define TFP 1
#define TFPZ 0.5
#define TFPH 1.0
#define LG0 (-45.0)                 /* the table's range [LG0, LTOP] */
#define LTOP 54.0
#define WB 1.0
#define NB 14
#define DMAX 5
#define MTF 10
#define NMAP (99 * 32)              /* round((LTOP - LG0)/WB) 2^DMAX */
#define WF (WB / 32)
#define LTOP0 12.0
#define NASY 10
#define TTOL 2e-12
#define TTOLD 3e-11
#define NHALF 64
#define MUS 0.05
#define LA1 24.0
/* the turning side by the ray at the turn (psid_ray, as in DFLimit.jl) */
#define TZSTEP 2.0                  /* the turn's step in z, at most TZSTEP grid panels */
#define THMAX 0.5                   /* the turn's panels at most THMAX wide in theta */
#define THB 1.5                     /* no split where lam u* <= THB */
#define BRK_TAU 0.3                 /* a zero of P is near the ray where |P(sc)| < BRK_TAU max(1, |sc|^r |P_r|) */
#define BRK_DELTA 0.15              /* the break this far below the first L (steps of 0.1) at which one is near */
#define RAYTAU 0.35                 /* the Laguerre rule on the ray only where that ratio stays above RAYTAU */
#define LAGMIN 6.0                  /* the ray by Gauss-Laguerre where lam u_m >= LAGMIN, by Gauss-Legendre panels below */
#define NHMAX 512                   /* the rules in y at most NHMAX half periods */
#define RAYFALL 0.2                 /* (rayE: the integrand's largest fall a unit of lam s for the Laguerre rule) */
#define RAYLAGM 4.0                 /* (a fixed start: Laguerre only where lam |P/P'|/(1 + |g0^2 s N/P|) >= RAYLAGM at its nodes x <= 40) */
/* the ray of a fixed start: a panel whose values are all below RAYMIN is not taken again with a smaller step: near the end of the range of
 * double precision, 1e-310, the changes from node to node are rounding, and the step shrank to millionths of 1/lam (45 million panels, no
 * terms, c = c0 = 1.5, gamma0 = 30) */
#define RAYMIN 1e-290
#define RAYHF 4.0                   /* (a fixed start: the ray's panels at most RAYHF/lam wide) */
#define RAYGROW 3.0                 /* (raynear, a fixed start: the integrand's log growing by more than RAYGROW along the ray) */
#define TURNF 3.0                   /* (turncap: a fixed start's cap on the turn's step) */
#define TURNHMIN 1e-5
#define APANF 4.0                   /* (A's part by panels in y where A dies out within APANF times its rule's end) */
#define ANEG 1e-14                  /* (apanok: where |A| is below it from the break on, the test would compare rounding with rounding) */
#define NGC2 12                     /* points on the chirp's half periods merged into the rule for S (srule2) */
#define DEH 0.125                   /* the step of the DE rule for the tails in y */
#define QG 0.2
#define NGAP 16
/* the guard's threshold (5e-9 until December 2026, which refused right values on the turning side of large fixed starts);
 * -DPAR_UNRESMAX=<v> overrides it, and par_test_unres changes it, for the tests of the guard */
#ifndef PAR_UNRESMAX
#define PAR_UNRESMAX 2e-8
#endif
static double UNRESMAX = PAR_UNRESMAX;
void par_test_unres(double unresmax) { UNRESMAX = isnan(unresmax) ? PAR_UNRESMAX : unresmax; }
/* the guard's checks at the nodes with a fixed start (expchk): the exponent from the stored coefficients against the linear
 * system's, at most CHKMAX (624 laws with a fixed start, c from -30 to 4, up to eight breaks: 1.5e-11 at most; the ten laws
 * that were wrong until 19 December 2026 by the one circle: 3.9e-8 to 3.4e-3), and the log of the transform's modulus, at
 * most PHIMAX (the weaker check: above it in three of those ten laws only); -DPAR_CHKMAX=<v>, -DPAR_PHIMAX=<v> override them,
 * and par_test_set (dfl_par_int.h) changes them, and restores the one circle of before (NCIRC = 0), for the tests */
#ifndef PAR_CHKMAX
#define PAR_CHKMAX 1e-9
#endif
#ifndef PAR_PHIMAX
#define PAR_PHIMAX 1e-8
#endif
/* a fixed start's grid and rule in y (startphase, nhstart, ychirp) */
#define GVO0 (-6)                     /* the octaves [2^j, 2^(j+1)], j = GVO0, ..., GVO0 + NGVO - 1, whose panels it may ask to be finer */
#define NGVO 9
#define STARTK 16.0                   /* the start's phase a unit of log z^2 from which the grid follows it */
#define STARTRES (1.0 / 16)           /* the quadratic phase of the start (radians) left on half a panel of the grid */
#define GSUBUP 8                      /* the panels an octave above the unit root */
#define CRESTFINE (-200.0)            /* (startphase: the crest below which the start's rule is on whatever the phase is, with twice the resolution) */
#define CRESTMIN (-650.0)             /* (the crest below which there is no value: E is zero below e^-700 and the start's factor is cut at e^700, so that
                                       * their product, of order one, is lost; F was off by up to 2e-3 there, without a sign) */
#define RATIOGLS 1.3                  /* (GLS detrending with the start in the denominator, c > 0: the largest ratio of the panels above z = 1; with 1.5 F
                                       * was off by up to 1e-5 at gamma0 < 1) */
#define FIXPH 3.0                     /* the start's phase on [0, e], at most, for a rule on [0, e] of its own */
#define RAYLTOL 1e-7                  /* (rayE: the last two Laguerre coefficients, relative to the first value) */
#define RAYVAR 10.0                   /* (rayE: the largest change of the log of the integrand over one of the ray's panels) */
#define SDMIN 0.01                    /* (nhstart: sd^2 is zero to the first order at c0 = -c for c << 0) */
#define NCCHIRP 25                    /* (ychirp: fewer half periods of the start's factor: the base rule follows them) */
#define NCUP 16                       /* (nhup: fewer: no error above 1e-11 seen without them) */
/* the break of a fixed start's turning side (settle): what the leaf that ends at it may leave unresolved; where its base interval leaves more
 * than BRKFIRST, each step must leave less than a tenth of the last; the break not below lam u* = BRKLOW */
#define BRKTOL 1e-9
#define BRKFIRST 1e-5
#define BRKLOW 800.0
#define NEAR65 1e-5                   /* (buildbases: a leaf below the break gets 65 points only where 33 nearly do) */
static double CHKMAX = PAR_CHKMAX, PHIMAX = PAR_PHIMAX;
static int NCIRC = 1;                /* (nodedata; 0: the start's numerator from the one circle, as before 19 December 2026) */
void par_test_set(int ncirc, double chkmax, double phimax)
{
    NCIRC = ncirc != 0; CHKMAX = isnan(chkmax) ? PAR_CHKMAX : chkmax; PHIMAX = isnan(phimax) ? PAR_PHIMAX : phimax;
}
static const double BASES[NB + 1] = {-45.0, -21.0, -12.0, -8.0, -5.0, -2.0, 1.0, 4.0, 7.0, 12.0, 18.0, 27.0, 36.0, 45.0, 54.0};

/* the number of a[i] <= x (Julia's searchsortedlast, from 1; 0 below a[0]) and the first index with a[i] >= x (searchsortedfirst,
 * from 1; n + 1 above) */
static int ssl(const double *a, int n, double x) { int lo = 0, hi = n; while (lo < hi) { int m = (lo + hi) / 2; if (a[m] <= x) lo = m + 1; else hi = m; } return lo; }
static int ssf(const double *a, int n, double x) { int lo = 0, hi = n; while (lo < hi) { int m = (lo + hi) / 2; if (a[m] < x) lo = m + 1; else hi = m; } return lo + 1; }
static int iclamp(int x, int lo, int hi) { return x < lo ? lo : x > hi ? hi : x; }
static double sq(double x) { return x * x; }

/* Gauss-Legendre nodes (increasing) and weights on [-1, 1] */
static void gauss(int n, double *x, double *w)
{
    for (int i = 0; i < (n + 1) / 2; i++) {
        double z = cos(M_PI * (i + 0.75) / (n + 0.5)), pp = 1, p1 = 0;
        for (int it = 0, done = 0; it < 100 && done < 2; it++) {
            double q1 = 1, q2 = 0;
            for (int j = 1; j <= n; j++) { double q3 = q2; q2 = q1; q1 = ((2.0 * j - 1) * z * q2 - (j - 1.0) * q3) / j; }
            p1 = q1; pp = n * (z * q1 - q2) / (z * z - 1);
            double dz = p1 / pp; z -= dz;
            if (fabs(dz) < 1e-15) done++;
        }
        { double q1 = 1, q2 = 0; for (int j = 1; j <= n; j++) { double q3 = q2; q2 = q1; q1 = ((2.0 * j - 1) * z * q2 - (j - 1.0) * q3) / j; } pp = n * (z * q1 - q2) / (z * z - 1); }
        x[i] = -z; x[n - 1 - i] = z; w[i] = w[n - 1 - i] = 2 / ((1 - z * z) * pp * pp);
        if (2 * i + 1 == n) x[i] = 0;
    }
}
/* P_0..P_{n-1} at x */
static void legendre(int n, double x, double *p)
{
    p[0] = 1; if (n > 1) p[1] = x;
    for (int k = 2; k < n; k++) p[k] = ((2 * k - 1) * x * p[k - 1] - (k - 1) * p[k - 2]) / k;
}
static double GX[NG], GW[NG], PLR[NG][NG], PLI[NG][NG], BARYG[NG];   /* PLR[n][g]: (2n+1) Re(i^n) P_n(x_g) */
#define GSUBMAX 40                  /* the most geometric panels an octave (par_law_build) */
static double XW1[NG], XW2[2 * NG], XW4[4 * NG], XW6[6 * NG];
static double GA8X[8], GA8W[8], SGX12[12], SGW12[12];   /* (SGW12: the window of the shift of the argument) */
/* the integral over [0, e/2] of the degree-d Legendre fit (L2 on [e/2, e]) of the values at the nodes of the gsub panels
 * of ratio 2^(1/gsub) that make up [e/2, e], in the variable of [e/2, e] (so times e/4); z = 0 is xi = -3 (extweights) */
static void extweights(int gsub, int d, double *w)
{
    double Q[DEXT + 1], pa[DEXT + 3], pb[DEXT + 3], pl[DEXT + 2], ed[GSUBMAX + 1];
    Q[0] = 2.0;
    for (int n = 1; n <= d; n++) {
        legendre(n + 2, -1.0, pa); legendre(n + 2, -3.0, pb);
        Q[n] = ((pa[n + 1] - pa[n - 1]) - (pb[n + 1] - pb[n - 1])) / (2 * n + 1);
    }
    for (int k = 0; k <= gsub; k++) ed[k] = pow(2.0, (double) k / gsub - 1);
    int m = 0;
    for (int k = 0; k < gsub; k++) {
        double a = 4 * ed[k] - 3, b = 4 * ed[k + 1] - 3, hk = (b - a) / 2, mk = (a + b) / 2;
        for (int g = 0; g < NG; g++) {
            double xi = mk + hk * GX[g], Wj = hk * GW[g], s = 0;
            legendre(d + 1, xi, pl);
            for (int n = 0; n <= d; n++) s += (2 * n + 1) / 2.0 * pl[n] * Q[n];
            w[m++] = Wj * s;
        }
    }
}

/* ---- the rules in y (YN of DFPar.jl) ---- */
typedef struct {
    int n; double *ylog, *yc, *ys, *yw;      /* the nodes: 2 log y, cos y^2, sin y^2, the weights */
    int np; int *yend;                       /* panels: the nodes of panel p end before yend[p] */
    int neul; double eps;
    int ne; double *edges;                   /* np + 1 */
    /* for yfast (NULL: not made): the kernel times the weights, Euler's among them; the moments sum_{i < m} k_i y_i^j, j < NASY
     * (m from 0 to n, NASY a row), and those of log y_i^2 */
    double *kr, *ki, *mr, *mi, *lr, *li;
} par_yn;
typedef struct { int n; double *x, *w; } grule;
static grule GR[64];                         /* Gauss rules by size (made at the first use, behind INITLOCK) */
static dfl_lock_t INITLOCK = DFL_LOCK_INIT;
static const grule *grule_get(int n)        /* (call with INITLOCK held or after par_init) */
{
    if (!GR[n].x) { GR[n].x = malloc(n * sizeof(double)); GR[n].w = malloc(n * sizeof(double)); gauss(n, GR[n].x, GR[n].w); GR[n].n = n; }
    return &GR[n];
}
typedef struct { double *v; int n, cap; } dbuf;
static int dcmp0(const void *a, const void *b) { double x = *(const double *) a, y = *(const double *) b; return x < y ? -1 : x > y; }
static void dpush(dbuf *b, double x) { if (b->n == b->cap) { b->cap = b->cap ? 2 * b->cap : 256; b->v = realloc(b->v, b->cap * sizeof(double)); } b->v[b->n++] = x; }
typedef struct { int *v; int n, cap; } ibuf;
static void ipush(ibuf *b, int x) { if (b->n == b->cap) { b->cap = b->cap ? 2 * b->cap : 64; b->v = realloc(b->v, b->cap * sizeof(int)); } b->v[b->n++] = x; }
/* the nodes of the panels ye[0..ne-1] with the rules gr(p) */
static par_yn *yn_make(int ne, double *ye, const int *npts, int neul)
{
    par_yn *Y = calloc(1, sizeof *Y);
    dbuf ly = {0}, yc = {0}, ys = {0}, yw = {0}; ibuf ye_ = {0};
    for (int p = 0; p < ne - 1; p++) {
        const grule *R = grule_get(npts[p]);
        double hh = (ye[p + 1] - ye[p]) / 2, mid = (ye[p + 1] + ye[p]) / 2;
        for (int g = 0; g < R->n; g++) {
            double y = mid + hh * R->x[g];
            dpush(&ly, 2 * log(y)); dpush(&yc, cos(y * y)); dpush(&ys, sin(y * y)); dpush(&yw, hh * R->w[g]);
        }
        ipush(&ye_, ly.n);
    }
    Y->n = ly.n; Y->ylog = ly.v; Y->yc = yc.v; Y->ys = ys.v; Y->yw = yw.v; Y->np = ye_.n; Y->yend = ye_.v;
    Y->neul = neul; Y->eps = ye[0]; Y->ne = ne; Y->edges = ye;
    return Y;
}
static void yn_moments(par_yn *Y)
{
    int n = Y->n, np = Y->np, neul = Y->neul, first = np - neul; double b[64], e = 1;
    if (neul > 62) return;
    b[0] = pow(2.0, -neul); for (int j = 1; j <= neul; j++) b[j] = b[j - 1] * (neul - j + 1) / j;
    Y->kr = malloc(n * sizeof(double)); Y->ki = malloc(n * sizeof(double)); Y->lr = calloc(n + 1, sizeof(double)); Y->li = calloc(n + 1, sizeof(double));
    Y->mr = calloc((size_t) NASY * (n + 1), sizeof(double)); Y->mi = calloc((size_t) NASY * (n + 1), sizeof(double));
    for (int p = 1, m = 0; p <= np; p++) {
        if (p > first) { e = 0; for (int j = neul; j >= p - first; j--) e += b[j]; }
        for (; m < Y->yend[p - 1]; m++) {
            double kr = Y->kr[m] = e * Y->yw[m] * Y->yc[m], ki = Y->ki[m] = e * Y->yw[m] * Y->ys[m], y = exp(Y->ylog[m] / 2), yp = 1;
            double *a = Y->mr + (size_t) NASY * m, *c = Y->mi + (size_t) NASY * m;
            for (int j = 0; j < NASY; j++) { a[NASY + j] = a[j] + kr * yp; c[NASY + j] = c[j] + ki * yp; yp *= y; }
            Y->lr[m + 1] = Y->lr[m] + kr * Y->ylog[m]; Y->li[m + 1] = Y->li[m] + ki * Y->ylog[m];
        }
    }
}
static par_yn *ynodes(int nhalf, int ngy, int neul, int kmin, int ngf, int ngs, int kfine, int osub, int nfh, int ngyf)
{
    dbuf ye = {0};
    for (int k = kmin; k <= -1; k++) {
        if (k >= kfine) for (int i = 0; i < osub; i++) dpush(&ye, sqrt(M_PI) * pow(2.0, k + (double) i / osub));
        else dpush(&ye, sqrt(M_PI) * pow(2.0, k));
    }
    for (int k = 1; k <= nhalf; k++) dpush(&ye, sqrt(k * M_PI));
    int *npts = malloc(ye.n * sizeof(int));
    for (int p = 0; p < ye.n - 1; p++) {
        double b = ye.v[p + 1];
        npts[p] = b <= sqrt(M_PI) * pow(2.0, kfine) * 1.0000001 ? ngs : b <= sqrt(M_PI) * 1.0000001 ? ngf :
                  b <= sqrt((nfh + 1) * M_PI) * 1.0000001 ? ngyf : ngy;
    }
    par_yn *Y = yn_make(ye.n, ye.v, npts, neul);
    yn_moments(Y);
    free(npts);
    return Y;
}
static par_yn *YNS[4];
static dfl_lock_t YCHLOCK = DFL_LOCK_INIT;
static void yn_free(par_yn *Y)
{
    if (!Y) return;
    free(Y->ylog); free(Y->yc); free(Y->ys); free(Y->yw); free(Y->yend); free(Y->edges);
    free(Y->kr); free(Y->ki); free(Y->mr); free(Y->mi); free(Y->lr); free(Y->li); free(Y);
}
/* the rule YNS[k] with nh half periods (ybase; made at the first use, kept): (osub, nfh, ngyf) of YNS (YBPAR) */
static const int YB_OSUB[4] = {1, 2, 3, 4}, YB_NFH[4] = {0, 2, 6, 10}, YB_NGYF[4] = {10, 16, 24, 40};
static par_yn *YBASE[4][(NHMAX - NHALF) / 32 + 1];
static const par_yn *ybase(int k, int nh)
{
    if (nh == NHALF) return YNS[k];
    int i = (nh - NHALF) / 32;
    dfl_lock(&YCHLOCK);
    if (!YBASE[k][i]) { dfl_lock(&INITLOCK); YBASE[k][i] = ynodes(nh, 10, 20, -24, 16, 8, -13, YB_OSUB[k], YB_NFH[k], YB_NGYF[k]); dfl_unlock(&INITLOCK); }
    const par_yn *Y = YBASE[k][i];
    dfl_unlock(&YCHLOCK);
    return Y;
}
/* the half periods a rule needs for yb to lie before its Euler part (NHALF at least, a multiple of 32, at most NHMAX: beyond,
 * the break's image lies past the rule, which then integrates S = Psi as if there were no break) (nhfor) */
static int nhfor(double yb)
{
    double n = sq(yb / 0.95) / M_PI + 21;
    return n <= NHALF ? NHALF : n > NHMAX ? NHALF : 32 * (int) ceil(n / 32);
}
/* the rule Y with the K extra edges ce (the panels within [ce[0], ce[K-1]] get n points at least, the others those of Y)
 * (ymerge; call with INITLOCK held) */
static par_yn *ymerge(const par_yn *Y, int K, const double *ce, int n)
{
    int nt = Y->ne + K;
    double *ye = malloc(nt * sizeof(double));
    memcpy(ye, Y->edges, Y->ne * sizeof(double)); memcpy(ye + Y->ne, ce, K * sizeof(double));
    qsort(ye, nt, sizeof(double), dcmp0);
    char *keep = malloc(nt); keep[0] = 1;
    for (int i = 1; i < nt; i++) keep[i] = !(ye[i] - ye[i - 1] < 1e-12 * ye[i]);
    int m = 0; for (int i = 0; i < nt; i++) if (keep[i]) ye[m++] = ye[i];
    int *nY = malloc(Y->np * sizeof(int));
    for (int p = 0; p < Y->np; p++) nY[p] = Y->yend[p] - (p > 0 ? Y->yend[p - 1] : 0);
    int *npts = malloc(m * sizeof(int));
    for (int p = 0; p < m - 1; p++) {
        double a = ye[p], b = ye[p + 1];
        int nb = nY[iclamp(ssl(Y->edges, Y->ne, a * (1 + 1e-13)), 1, Y->np) - 1];
        npts[p] = (a >= ce[0] * (1 - 1e-12) && b <= ce[K - 1] * (1 + 1e-12)) ? imax(n, nb) : nb;
    }
    par_yn *R = yn_make(m, ye, npts, Y->neul);
    free(keep); free(nY); free(npts);
    return R;
}

/* ---- the double-exponential rule of Ooura and Mori (1999) for Fourier-type integrals (DERULE): the tails of the rules in y,
 * in x = y^2; nodes x and weights M h phi' cos (cosine set, t = (k - 1/2) h) and M h phi' sin (sine set, t = k h), M h = pi,
 * where the weight exceeds 1e-17 ---- */
static dbuf DEXC, DEWC, DEXS, DEWS;
static void derule(void)
{
    double h = DEH, M = M_PI / h, beta = 0.25, alpha = beta / sqrt(1 + M * log(1 + M) / (4 * M_PI)), a = 2 + alpha + beta, b = ((alpha - beta) + a * a) / 2;
    for (int k = -600; k <= 600; k++) {
        for (int set = 0; set < 2; set++) {
            double t = set == 0 ? (k - 0.5) * h : k * h, ph, dph, dl;
            if (fabs(t) < 1e-8) { ph = 1 / (a - b * t); dph = b / (a * a); dl = 1 / a - t; }   /* (near 0, D = a t - b t^2 + ...) */
            else {
                double E = exp(-2 * t - alpha * (1 - exp(-t)) - beta * (exp(t) - 1)), D = 1 - E;
                ph = t / D; dph = (D - t * E * (2 + alpha * exp(-t) + beta * exp(t))) / (D * D); dl = t * E / D;
            }
            /* (the sine and cosine of M phi near k pi from M (phi - t): no cancellation) */
            double x = M * ph, w = M * h * dph * (t > 1 ? (k % 2 == 0 ? 1.0 : -1.0) * sin(M * dl) : set == 0 ? cos(x) : sin(x));
            if (isfinite(w) && fabs(w) > 1e-17 && x > 0) { if (set == 0) { dpush(&DEXC, x); dpush(&DEWC, w); } else { dpush(&DEXS, x); dpush(&DEWS, w); } }
        }
    }
}
/* the 32-point Gauss-Laguerre rule (GLAG32; Newton's method on L_32, the weights x / ((n + 1) L_33(x))^2) */
static double GLX[32], GLW[32], GLT[32][2];      /* (GLT: w_k L_m(x_k), m = 30, 31, L_m the Laguerre polynomials: the last coefficients of an integrand from its values) */
static void gausslaguerre(int n, double *x, double *w)
{
    double z = 0;
    for (int i = 0; i < n; i++) {
        if (i == 0) z = 3.0 / (1 + 2.4 * n);
        else if (i == 1) z += 15.0 / (1 + 2.5 * n);
        else { double ai = i - 1; z += (1 + 2.55 * ai) / (1.9 * ai) * (z - x[i - 2]); }
        for (int it = 0, done = 0; it < 100 && done < 2; it++) {
            double p1 = 1, p2 = 0;
            for (int j = 1; j <= n; j++) { double p3 = p2; p2 = p1; p1 = ((2 * j - 1 - z) * p2 - (j - 1) * p3) / j; }
            double dz = p1 / (n * (p1 - p2) / z);
            z -= dz;
            if (fabs(dz) <= 1e-15 * z) done++;
        }
        double p1 = 1, p2 = 0;
        for (int j = 1; j <= n + 1; j++) { double p3 = p2; p2 = p1; p1 = ((2 * j - 1 - z) * p2 - (j - 1) * p3) / j; }
        x[i] = z; w[i] = z / ((n + 1.0) * (n + 1.0) * p1 * p1);
    }
}

/* ---- the Chebyshev data of the table (ccdata, umat) ---- */
static double CCX[33], CC9[9 * 9], CC17[17 * 17], CC33[33 * 33];   /* the points of 33 (second kind, increasing); value -> coefficient, row-major */
static double *UM9, *UM17, *UM33;                                    /* mt x n, row-major */
/* for the batched fill (buildbatch): the points of 65, and for 9, 17, 33 and 65 points the matrices by columns */
static double CCX65[65], *CCB[4], *UMB[4];
static void ccdata(int n, double *M)
{
    for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) {
        double cj = (j == 0 || j == n - 1) ? 2.0 : 1.0, ck = (k == 0 || k == n - 1) ? 2.0 : 1.0;
        M[j * n + k] = 2 / ((n - 1) * cj * ck) * cos(M_PI * j * (n - 1 - k) / (n - 1));
    }
}
static double *umat(int n, int mt)
{
    double *U = malloc((size_t) mt * n * sizeof(double));
    for (int i = 1; i <= mt; i++) for (int j = 0; j < n; j++) U[(i - 1) * n + j] = cos(j * acos(dclamp(2.0 * (i - 1) / (mt - 1) - 1, -1.0, 1.0)));
    return U;
}

static int INITED = 0;
static void par_init(void)
{
    dfl_lock(&INITLOCK);
    if (!INITED) {
        gauss(NG, GX, GW);
        double p[NG];
        for (int g = 0; g < NG; g++) {
            legendre(NG, GX[g], p);
            for (int n = 0; n < NG; n++) {
                double f = (2 * n + 1) * p[n];
                PLR[n][g] = n % 4 == 0 ? f : n % 4 == 2 ? -f : 0; PLI[n][g] = n % 4 == 1 ? f : n % 4 == 3 ? -f : 0;
            }
            double pr = 1; for (int h = 0; h < NG; h++) if (h != g) pr *= GX[g] - GX[h];
            BARYG[g] = 1 / pr;
        }
        extweights(1, DEXT, XW1); extweights(2, DEXT, XW2); extweights(4, DEXT, XW4); extweights(6, DEXT, XW6);
        gauss(8, GA8X, GA8W); gauss(12, SGX12, SGW12);
        for (int k = 0; k < 33; k++) CCX[k] = -cos(M_PI * k / 32);
        ccdata(9, CC9); ccdata(17, CC17); ccdata(33, CC33);
        UM9 = umat(9, MTF * 8 + 1); UM17 = umat(17, MTF * 16 + 1); UM33 = umat(33, MTF * 32 + 1);
        for (int k = 0; k < 65; k++) CCX65[k] = -cos(M_PI * k / 64);
        for (int q = 0; q < 4; q++) {
            int n = (8 << q) + 1, mt = MTF * (n - 1) + 1; double *M = malloc((size_t) n * n * sizeof(double)), *U = umat(n, mt);
            CCB[q] = malloc((size_t) n * n * sizeof(double)); UMB[q] = malloc((size_t) mt * n * sizeof(double)); ccdata(n, M);
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) CCB[q][i + j * n] = M[i * n + j];
            for (int i = 0; i < mt; i++) for (int j = 0; j < n; j++) UMB[q][i + (size_t) j * mt] = U[(size_t) i * n + j];
            free(M); free(U);
        }
        par_batch_bary(BARYG); par_batch_init(GX, GW, &PLR[0][0], &PLI[0][0]);
        YNS[0] = ynodes(NHALF, 10, 20, -24, 16, 8, -13, 1, 0, 10);
        YNS[1] = ynodes(NHALF, 10, 20, -24, 16, 8, -13, 2, 2, 16);
        YNS[2] = ynodes(NHALF, 10, 20, -24, 16, 8, -13, 3, 6, 24);
        YNS[3] = ynodes(NHALF, 10, 20, -24, 16, 8, -13, 4, 10, 40);
        /* (the Gauss rules of the panels that ypanel splits, made here: no lock on the way) */
        { static const int ng[8] = {8, 10, 12, 16, 20, 24, 32, 40}; for (int i = 0; i < 8; i++) grule_get(ng[i]); }
        derule();
        gausslaguerre(32, GLX, GLW);
        for (int k = 0; k < 32; k++) {               /* w_k L_m(x_k), m = 30, 31 */
            double a = 1.0, b = 1 - GLX[k];
            for (int m = 1; m <= 30; m++) { double t = ((2 * m + 1 - GLX[k]) * b - m * a) / (m + 1); a = b; b = t; }
            GLT[k][0] = GLW[k] * a; GLT[k][1] = GLW[k] * b;
        }
        INITED = 1;
    }
    dfl_unlock(&INITLOCK);
}

/* j_n(a), n = 0..NG-1, for |a| >= AF (spherical Bessel functions; upward recurrence for |a| > NG, Miller's backward
 * recurrence with the normalisation sum (2n+1) j_n^2 = 1 below) */
static void sphj(double *j, double a)
{
    double x = fabs(a);
    if (x > NG + 0.5) {
        double sx = sin(x), cx = cos(x);
        j[0] = sx / x; j[1] = sx / (x * x) - cx / x;
        for (int n = 1; n <= NG - 2; n++) j[n + 1] = (2 * n + 1) / x * j[n] - j[n - 1];
    } else {
        int Nm = NG + 26;
        double fp = 0.0, fc = 1e-150, S = 0.0;
        for (int n = Nm; n >= 1; n--) {
            S += (2 * n + 1) * fc * fc;
            double fm = (2 * n + 1) / x * fc - fp;
            if (n - 1 <= NG - 1) j[n - 1] = fm;
            fp = fc; fc = fm;
        }
        S += fc * fc;
        double sc = 1 / sqrt(S), sx = sin(x), cx = cos(x), j0 = sx / x, j1 = sx / (x * x) - cx / x;
        /* (Julia's sign: -1, 0, 1) */
#define SGN(v) ((v) > 0 ? 1 : (v) < 0 ? -1 : 0)
        if (fabs(j0) >= fabs(j1)) { if (SGN(j0) != SGN(j[0])) sc = -sc; }
        else { if (SGN(j1) != SGN(j[1])) sc = -sc; }
#undef SGN
        for (int n = 0; n < NG; n++) j[n] *= sc;
    }
    if (a < 0) for (int n = 1; n < NG; n += 2) j[n] = -j[n];
}
/* K_g(a) = sum_n (2n+1) i^n j_n(a) P_n(x_g) (the Filon factor; e^{i a x_g} for small |a|) */
static void filonK(cdouble *K, double *j, double a)
{
    if (fabs(a) < AF) { for (int g = 0; g < NG; g++) K[g] = cis_(a * GX[g]); return; }
    sphj(j, a);
    for (int g = 0; g < NG; g++) {
        double sr = 0, si = 0;
        for (int n = 0; n < NG; n++) { sr += PLR[n][g] * j[n]; si += PLI[n][g] * j[n]; }
        K[g] = CPX(sr, si);
    }
}

/* ------------------------------------------------------------------ the law (PQ2) ---------------------------------- */
typedef struct par_bdata par_bdata;
struct ndata; static void ndata_free(struct ndata *D);
static void bdata_free(par_bdata *B);
typedef struct {
    int sg, turn;
    int built[NB];
    int map[NMAP];                    /* finest cell -> leaf (from 1; 0 none) */
    dbuf lo, w, sc; ibuf off, mt;     /* (sc: (mt - 1)/w, the scale of a leaf's uniform table) */
    cvec V, Dv, VA, DA, VB;           /* the uniform tables, leaf after leaf (V, Dv: Psi, dPsi/dL, or S, S'; VA, DA, VB: A, A', B) */
    long nev; double unres;
    double ub[NB];                    /* unres of each base interval by itself (unres is the largest of those built so far) */
    double ltop;                      /* above, the asymptote fitted on [ltop - 3, ltop] (LTOP: the one-term form) */
    cdouble asy[NASY]; int nasy;
    double lb;                        /* the break (turnbreak): A = 0 at and above, S and A jump there (INFINITY: none) */
    struct yrent *yr; int nyr, capyr; /* the rules in y for S of the turning side (srule2), by bucket of kappa and length */
    par_bdata *bd;                    /* the grid's data for the batches (bdata), made with the first of them */
    struct ndata *nd;                 /* the grid's data for the panels of sixteen nodes (dfl_par_nodes.h: the turning side, the peak above the unit root) */
} par_tab;
struct yrent { int j, nh, jk, own; const par_yn *Y; };
struct par_law {
    int ne; double *edges;            /* panel edges: [0, 2^-KG, ..., 1, ..., z_g, ..., zmax] */
    int nz; double *z;
    cdouble *E, *LE, *C, *N;          /* E = exp(LE)/z; C (r+1) x nz: P(s) = sum_m C[m] s^m; N rr x nz (fixed start) */
    int r, rr; double g02, lam, c0, Rt, mumax, taum; int nint, ndirect;
    par_tab *tabs[2];                 /* sg = +1 (q < 0) and sg = -1 (q > 0) */
    int ngap; double *gapF, *gapf;    /* the series on [-QG, QG] */
    const double *xw; int gsub; double *xwown;   /* (xwown: the weights where they are the law's own, gsub > 6 or odd) */
    double cpk, zm;
    int *fslot;                       /* panel p (Julia's number, at p - 1): its first-panel rule's slot (from 1), 0 none */
    int nf; double *fz; cdouble *fE, *fC, *fN;
    int neng;
    int refs;                         /* the holders of a cached law: the cache, the shifted laws built on it (par_law_retain) */
    cdouble *mu0;
    double cmin;
    cdouble *pkY, *pkR; char *pkok;   /* the peak's root at the nodes: z^2 mu_1, R = P/(1 - mu_1 s) (r x nz), panel ok (peakroots; NULL: none) */
    double chk, lphi;                 /* a fixed start: the nodes' checks (expchk), the exponent's error and the log of the
                                       * transform's modulus, the largest (0 without a fixed start) */
    /* the identity (for the guard): the design, c, the regimes, the start */
    dfl_design D; double c, cminv; int start; double gamma0, gls, c0id;
    int hasvol; dfl_vol vol; double *vbr, *vom, *vc;
    int model;                        /* the classical case (1 DK/SK, 2 DU/SU, 3 DT/ST, 4 DG) or 0 */
    /* the transform */
    det_prep *P; det_model Mo; int hasMo; det_vmodel *VM; double cc;
    int nh, nc; double mlo, mt;       /* the half periods of the rule in y; those to where the start's factor dies out; how far out the
                                       * mass of T lies, at least and at most (nhstart, nhgls) */
    int gmax, kfin;                   /* the geometric panels of the finest octave, the first edge (from 1) above which they are more than gsub */
    double nul, vm;                   /* lam and the scale of the start's factor in u: the phase about u = 0; the mean of V, the start's part included */
    int one;                          /* (VM is the model of one regime for the merged blocks: no path of regimes) */
    det_tree *tree; det_twork *tw;    /* the merged blocks and their work space, while the grid is filled */
    par_fit *fits[2];                 /* the fits of F and of the density in q (dfl_par_short.c) */
};
par_fit **par_law_fit(par_law *Q, int which) { return &Q->fits[which]; }
/* the engine's model of the law (with regimes the inner one), and whether its start is a fixed one */
static const det_model *law_mo(const par_law *Q) { return Q->VM ? &Q->VM->mr->Mo : &Q->Mo; }
static int law_fixed(const par_law *Q) { return Q->VM ? Q->VM->start == 1 : Q->hasMo && Q->Mo.start == 1; }
int par_law_neng(const par_law *Q) { return Q->neng; }
void par_law_rules(const par_law *Q, int *nh, int *gsub, int *gmax) { *nh = Q->nh; *gsub = Q->gsub; *gmax = Q->gmax; }
void par_law_info(const par_law *Q, int *nz, int *r, double *lam, double *Rt, double *taum, int *ndirect)
{
    if (nz) *nz = Q->nz; if (r) *r = Q->r; if (lam) *lam = Q->lam; if (Rt) *Rt = Q->Rt; if (taum) *taum = Q->taum; if (ndirect) *ndirect = Q->ndirect;
}

/* ---- the transform at t (a work space per thread) ---- */
typedef struct {
    const par_law *Q;
    det_work W; det_vwork V; det_swork S;
    det_fixt *fx; cdouble *mu, *Bf, *vals, *Cc;
    double ck[2];                     /* (nodedata with a fixed start: the largest of the nodes' checks, expchk, so far) */
    char buf[DET_WORK_STACK];
} ptw;
static int ptw_init(ptw *w, const par_law *Q)
{
    w->Q = Q; int rr = Q->rr; w->ck[0] = w->ck[1] = 0.0;
    w->fx = NULL; w->mu = malloc(rr * sizeof(cdouble)); w->Bf = malloc(rr * (rr + 2) * sizeof(cdouble)); w->vals = malloc(rr * sizeof(cdouble));
    w->Cc = malloc((rr + 1) * sizeof(cdouble));
    if (law_fixed(Q)) w->fx = det_fixt_alloc(Q->r);
    if (Q->VM && Q->VM->step) return det_swork_init(&w->S, Q->VM);
    if (Q->VM) return det_vwork_init(&w->V, Q->VM, w->buf, sizeof w->buf);
    return det_work_init(&w->W, &Q->Mo, w->buf, sizeof w->buf);
}
static void ptw_free(ptw *w)
{
    const par_law *Q = w->Q;
    if (Q->VM && Q->VM->step) det_swork_free(&w->S); else if (Q->VM) det_vwork_free(&w->V); else det_work_free(&w->W);
    free(w->fx); free(w->mu); free(w->Bf); free(w->vals); free(w->Cc);
}
static int ptw_parts(ptw *w, cdouble t, cdouble *ld, cdouble *mu, det_fixt *fx)
{
    const par_law *Q = w->Q;
    if (Q->VM && Q->VM->step) return det_step_parts(&w->S, t, ld, mu);
    if (Q->VM) return det_vol_parts(&w->V, t, ld, mu, fx);
    cdouble th;
    return det_mgfparts(&w->W, Q->cc, t, &th, ld, mu, fx);
}
/* (Julia's max of the nodes' checks: a NaN stays) */
static double upnan(double a, double b) { return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b); }
/* the checks of a node's coefficients with a fixed start (expchk), at s = +-i u (the sign alternating), u on a geometric grid
 * from below the smallest pole 1/|mu_1| to above the largest (ratio 4, 14 points at most) and far beyond it (where the
 * leading coefficients alone are left):
 * (1) the exponent s N(s)/P(s) from the stored coefficients (Horner, as the panels evaluate it) against E1(s) from the linear
 *     system (det_fixE1): the largest g0^2 |s N/P - E1| min(1, |phi(s)|), phi the transform there (the error that the
 *     difference leaves in the transform; near a pole of E1 on the far side the difference is large and phi is zero);
 * (2) the modulus of the transform from the stored coefficients, which is a characteristic function at these arguments: the
 *     largest log |phi(s)| (at most zero up to rounding).
 * A wrong coefficient of N or of P shows here whatever its cause; the table's own indicator (unres) measures the smoothness
 * of Psi and does not see an error that varies smoothly.  The cost is one r x r linear system a point, at the set-up of the
 * law and with a fixed start only; nothing is added to the panels' sums.  The two raise ck[0] and ck[1] (a NaN stays) */
static void expchk(ptw *w, const cdouble *C, const cdouble *Nc, const cdouble *mu, int r, cdouble ld, cdouble cf, double g02, double *ck)
{
    if (g02 == 0) return;
    double amax = 0; int nanmu = 0;
    for (int k = 0; k < r; k++) { double a = cabs(mu[k]); if (isnan(a)) nanmu = 1; else if (a > amax) amax = a; }
    if (nanmu || !(amax > 0)) return;                /* (Julia's maximum: NaN, and no check) */
    double amin = amax;
    for (int k = 0; k < r; k++) { double a = cabs(mu[k]); if (a > 1e-12 * amax && a < amin) amin = a; }
    double le = -creal(ld) / 2 + g02 * creal(cf);    /* log |E z| of the node */
    double u = 0.25 / amax, top = 64 / amin, worst = ck[0], lphi = ck[1];
    for (int n = 1;; n++) {
        int last = u >= top || n >= 14;
        if (last) u = (u > top ? u : top) * 1e3;
        cdouble s = CPX(0.0, n % 2 ? u : -u);
        cdouble Pv = C[r]; for (int m = r - 1; m >= 0; m--) Pv = cadd(cmul(Pv, s), C[m]);
        cdouble Nv = Nc[r - 1]; for (int m = r - 2; m >= 0; m--) Nv = cadd(cmul(Nv, s), Nc[m]);
        cdouble X = cdiv(cmul(s, Nv), Pv), E1 = det_fixE1(w->fx, s, w->Bf);
        double lp = le - log(cabs(Pv)) / 2, a = lp + g02 * creal(E1);
        double e = g02 * cabs(csub(X, E1)) * exp(isnan(a) ? a : a < 0 ? a : 0.0);
        worst = upnan(worst, e);
        lphi = upnan(lphi, lp + g02 * creal(X));      /* log |phi(s)| from the coefficients */
        if (last) break;
        u *= 4;
    }
    ck[0] = worst; ck[1] = lphi;
}
/* the data at t = i tau from the engine (nodedata): log D_V into *ld, the coefficients of P into C (r + 1), those of the
 * fixed start's numerator into Nc (r), cf; with a fixed start the node's checks raise w->ck (expchk) */
static int nodedata(ptw *w, double tau, cdouble *ld, cdouble *C, cdouble *Nc, cdouble *cf)
{
    const par_law *Q = w->Q; int r = Q->r, fixed = law_fixed(Q);
    cdouble *mu = w->mu;
    int rc = ptw_parts(w, CPX(0.0, tau), ld, mu, fixed ? w->fx : NULL);
    for (int m = 0; m <= r; m++) C[m] = m == 0 ? DONE : DZERO;
    for (int k = 0; k < r; k++) for (int m = k + 1; m >= 1; m--) C[m] = csub(C[m], cmul(mu[k], C[m - 1]));
    for (int m = 0; m < Q->rr; m++) Nc[m] = DZERO;
    *cf = DZERO;
    if (fixed && r > 0) {
        *cf = w->fx->cf;
        double mm = 0; for (int k = 0; k < r; k++) mm = dmax(mm, cabs(mu[k]));
        double rs = 0.5 / dmax(mm, 1e-3);
        for (int jj = 0; jj < r; jj++) {
            cdouble s = cscale(rs, cis_(2 * M_PI * (jj + 0.5) / r));
            cdouble Ps = C[r]; for (int m = r - 1; m >= 0; m--) Ps = cadd(cmul(Ps, s), C[m]);
            w->vals[jj] = cdiv(cmul(Ps, det_fixE1(w->fx, s, w->Bf)), s);
        }
        for (int m = 0; m < r; m++) {
            cdouble acc = DZERO;
            for (int jj = 0; jj < r; jj++) acc = cadd(acc, cmul(w->vals[jj], cis_(-2 * M_PI * (jj + 0.5) * m / r)));
            Nc[m] = cdivr(acc, r * pow(rs, m));
        }
        /* The coefficients of N from more than one circle.  N = P E1/s is a polynomial of degree r - 1, and its values on a
         * circle of any radius R give all its coefficients, the m-th with the absolute error e(R)/R^m, e(R) the error of the
         * values there: on the one circle inside the poles (rs) a coefficient whose term is 1e-14 of the largest there has
         * no digit left, and at |s| = u in the hundreds, where the stretches near u* evaluate N, those are the leading terms.
         * So also the circles between the moduli of consecutive poles 1/|mu_k| that are a factor 2.25 apart, and one outside
         * them all.  Each circle is sampled at M = 2r + 2 points: the Fourier coefficients of the indices r, ..., M - 1 of a
         * polynomial of degree r - 1 vanish, so that what is found there measures e(R) (it is far above the rounding of the
         * values where E1 itself is a difference of large terms, at and near the unit root, where N vanishes with c).  Each
         * coefficient is taken from the circle on which e(R)/R^m is smallest.  (NCIRC = 0, a test switch: the one circle) */
        if (NCIRC && r <= 64) {
            double am[64], best[64]; int M = 2 * r + 2;
            cdouble va[130], fc[130];
            for (int k = 0; k < r; k++) { am[k] = cabs(mu[k]); best[k] = INFINITY; }
            for (int i = 1; i < r; i++) { double x = am[i]; int j = i - 1; while (j >= 0 && am[j] < x) { am[j + 1] = am[j]; j--; } am[j + 1] = x; }   /* descending */
            for (int k = -1; k < r; k++) {
                double R = rs, vm = 0;
                if (k >= 0) {
                    if (!(am[k] > 1e-12)) break;
                    if (k + 1 < r) { if (!(am[k + 1] > 1e-12) || am[k] / am[k + 1] < 2.25) continue; R = 1 / sqrt(am[k] * am[k + 1]); }
                    else R = 2 / am[k];
                }
                for (int jj = 0; jj < M; jj++) {
                    cdouble s = cscale(R, cis_(2 * M_PI * (jj + 0.5) / M));
                    cdouble Ps = DONE; for (int q = 0; q < r; q++) Ps = cmul(Ps, csub(DONE, cmul(mu[q], s)));
                    va[jj] = cdiv(cmul(Ps, det_fixE1(w->fx, s, w->Bf)), s); vm = dmax(vm, cabs(va[jj]));
                }
                if (!(vm > 0) || !isfinite(vm)) continue;
                double eta = 8.9e-16 * vm;                   /* (at least the rounding of the values) */
                for (int m = 0; m < M; m++) {
                    cdouble acc = DZERO;
                    for (int jj = 0; jj < M; jj++) acc = cadd(acc, cmul(va[jj], cis_(-2 * M_PI * (jj + 0.5) * m / M)));
                    fc[m] = cdivr(acc, M);
                    if (m >= r) eta = dmax(eta, cabs(fc[m]));
                }
                for (int m = 0; m < r; m++) {
                    double pw = pow(R, m), e = eta / pw;
                    if (e < best[m]) { best[m] = e; Nc[m] = cdivr(fc[m], pw); }
                }
            }
        }
        expchk(w, C, Nc, mu, r, *ld, *cf, Q->g02, w->ck);
    } else if (fixed) *cf = w->fx->cf;
    return rc;
}
/* the data at the nodes zs[js[i]], i < m, into lD, Cz, Nz, cfz (threaded from 16 nodes a worker: direct!); with a fixed start
 * the nodes' checks (expchk) raise Q->chk and Q->lphi (a NaN stays), each chunk's into ck[2 ch], ck[2 ch + 1] and those
 * after the loop */
typedef struct { par_law *Q; int m; const int *js; const double *zs; cdouble *lD, *Cz, *Nz, *cfz; int nch; volatile int fail; double *ck; } dir_ctx;
static void dir_body(int ch, void *v)
{
    dir_ctx *d = v; par_law *Q = d->Q; ptw *w = malloc(sizeof *w);
    if (ptw_init(w, Q)) { dfl_raise(&d->fail, 1); free(w); return; }
    for (int i = ch; i < d->m; i += d->nch) {
        int j = d->js ? d->js[i] : i;
        if (nodedata(w, d->zs[j] * d->zs[j], &d->lD[j], d->Cz + (size_t) (Q->r + 1) * j, d->Nz + (size_t) Q->rr * j, &d->cfz[j])) dfl_raise(&d->fail, 1);
    }
    d->ck[2 * ch] = w->ck[0]; d->ck[2 * ch + 1] = w->ck[1];
    ptw_free(w); free(w);
}
static int direct(par_law *Q, int m, const int *js, const double *zs, cdouble *lD, cdouble *Cz, cdouble *Nz, cdouble *cfz)
{
    if (Q->tree) {                                   /* (the merged blocks, DET_TREE_W nodes at a time) */
        det_twork *W = Q->tw; int r1 = Q->r + 1, rr = Q->rr, fx = Q->VM->start == 1;
        for (int q0 = 0; q0 < m; q0 += DET_TREE_W) {
            int n = imin(DET_TREE_W, m - q0);
            for (int l = 0; l < n; l++) W->tau[l] = sq(zs[js ? js[q0 + l] : q0 + l]);
            if (det_tree_eval(W, Q->tree, n)) return 1;
            for (int l = 0; l < n; l++) {
                int j = js ? js[q0 + l] : q0 + l;
                lD[j] = CPX(W->lD.re[l], W->lD.im[l]); cfz[j] = fx ? W->cf[l] : DZERO;
                memcpy(Cz + (size_t) r1 * j, W->C + r1 * l, r1 * sizeof(cdouble));
                for (int i = 0; i < rr; i++) Nz[(size_t) rr * j + i] = fx ? W->Nc[rr * l + i] : DZERO;
            }
        }
        return 0;
    }
    int nt = dfl_nworkers(), fixed = law_fixed(Q);
    double ck1[2] = {0.0, 0.0};
    dir_ctx d = {Q, m, js, zs, lD, Cz, Nz, cfz, 1, 0, ck1};
    if (nt == 1 || m < 16 * nt) dir_body(0, &d);
    else {
        d.nch = 2 * nt;
        d.ck = calloc(2 * (size_t) d.nch, sizeof(double));
        if (!d.ck) return 1;
        dfl_parfor(d.nch, dir_body, &d);
    }
    if (fixed) for (int ch = 0; ch < d.nch; ch++) { Q->chk = upnan(Q->chk, d.ck[2 * ch]); Q->lphi = upnan(Q->lphi, d.ck[2 * ch + 1]); }
    if (d.ck != ck1) free(d.ck);
    return d.fail;
}
/* unwrap the imaginary part of x[k] continuing from prev; returns the last */
static double unwrap(cdouble *x, int n, double prev)
{
    for (int k = 0; k < n; k++) {
        double im_ = cimag(x[k]); im_ += 2 * M_PI * jround((prev - im_) / (2 * M_PI)); prev = im_; x[k] = CPX(creal(x[k]), im_);
    }
    return prev;
}
/* barycentric interpolation in tau at the nodes zs[js[i]] (Chebyshev points of the first kind tn, weights bw) */
static void tauinterp(const par_law *Q, int m, const int *js, const double *zs, cdouble *lD, cdouble *Cz, cdouble *Nz, cdouble *cfz,
                      int ntau, const double *tn, const double *bw, const cdouble *Lv, const cdouble *Cv, const cdouble *Nv, const cdouble *cfv)
{
    int r = Q->r, rr = Q->rr;
    if (Q->tree && ntau <= NTAU && r <= 40) {        /* (sixteen nodes at a time, the data as real columns) */
        int fx = Q->VM->start == 1, nc = 2 * (r + 2 + (fx ? rr + 1 : 0)); double Y[4 * 44][NTAU];
        for (int k = 0; k < ntau; k++) {
            int c = 0;
#define PUTC(v) do { cdouble v_ = (v); Y[c++][k] = creal(v_); Y[c++][k] = cimag(v_); } while (0)
            PUTC(Lv[k]); for (int q = 0; q <= r; q++) PUTC(Cv[(size_t) (r + 1) * k + q]);
            if (fx) { PUTC(cfv[k]); for (int q = 0; q < rr; q++) PUTC(Nv[(size_t) rr * k + q]); }
#undef PUTC
        }
        for (int i0 = 0; i0 < m; i0 += 16) {
            int n = imin(16, m - i0); double x[16], den[16] = {0}, w[NTAU][16], S[4 * 44][16]; int hit[16];
            for (int l = 0; l < 16; l++) { int i = i0 + imin(l, n - 1); x[l] = sq(zs[js ? js[i] : i]); hit[l] = -1; }
            for (int k = 0; k < ntau; k++) {
                double t = tn[k], b = bw[k]; double *wk = w[k];
                for (int l = 0; l < 16; l++) if (x[l] == t) hit[l] = k;
                for (int l = 0; l < 16; l++) { wk[l] = b / (x[l] - t); den[l] += wk[l]; }
            }
            for (int c = 0; c < nc; c++) {
                double a[16] = {0};
                for (int k = 0; k < ntau; k++) { double y = Y[c][k]; const double *wk = w[k]; for (int l = 0; l < 16; l++) a[l] += wk[l] * y; }
                for (int l = 0; l < 16; l++) S[c][l] = a[l] / den[l];
            }
            for (int l = 0; l < n; l++) {
                int j = js ? js[i0 + l] : i0 + l, c = 0, h = hit[l]; cdouble *Cj = Cz + (size_t) (r + 1) * j, *Nj = Nz + (size_t) rr * j;
#define GETC() (c += 2, h >= 0 ? CPX(Y[c - 2][h], Y[c - 1][h]) : CPX(S[c - 2][l], S[c - 1][l]))
                lD[j] = GETC(); for (int q = 0; q <= r; q++) Cj[q] = GETC();
                cfz[j] = DZERO; for (int q = 0; q < rr; q++) Nj[q] = DZERO;
                if (fx) { cfz[j] = GETC(); for (int q = 0; q < rr; q++) Nj[q] = GETC(); }
#undef GETC
            }
        }
        return;
    }
    for (int i = 0; i < m; i++) {
        int j = js ? js[i] : i;
        double x = zs[j] * zs[j], den = 0; int hit = -1;
        cdouble *Cj = Cz + (size_t) (r + 1) * j, *Nj = Nz + (size_t) rr * j;
        for (int k = 0; k < ntau; k++) if (x == tn[k]) hit = k;
        if (hit >= 0) {
            lD[j] = Lv[hit]; cfz[j] = cfv[hit];
            for (int q = 0; q <= r; q++) Cj[q] = Cv[(r + 1) * hit + q];
            for (int q = 0; q < rr; q++) Nj[q] = Nv[rr * hit + q];
            continue;
        }
        cdouble l = DZERO, cfa = DZERO;
        for (int q = 0; q <= r; q++) Cj[q] = DZERO;
        for (int q = 0; q < rr; q++) Nj[q] = DZERO;
        for (int k = 0; k < ntau; k++) {
            double wk = bw[k] / (x - tn[k]); den += wk;
            l = cadd(l, cscale(wk, Lv[k])); cfa = cadd(cfa, cscale(wk, cfv[k]));
            for (int q = 0; q <= r; q++) Cj[q] = cadd(Cj[q], cscale(wk, Cv[(r + 1) * k + q]));
            for (int q = 0; q < r; q++) Nj[q] = cadd(Nj[q], cscale(wk, Nv[rr * k + q]));
        }
        lD[j] = cdivr(l, den); cfz[j] = cdivr(cfa, den);
        for (int q = 0; q <= r; q++) Cj[q] = cdivr(Cj[q], den);
        for (int q = 0; q < r; q++) Nj[q] = cdivr(Nj[q], den);
    }
}

/* log D_V and the reciprocal roots mu at t = i tp, near the origin; with the merged blocks from the coefficients they give (mu the
 * eigenvalues of the companion matrix) */
static int probe(par_law *Q, ptw *w, double tp, cdouble *ld, cdouble *mu)
{
    if (!Q->tree) return ptw_parts(w, CPX(0.0, tp), ld, mu, law_fixed(Q) ? w->fx : NULL);
    int r = Q->r, rc; cdouble H0[16 * 16], *H = r <= 16 ? H0 : malloc((size_t) r * r * sizeof(cdouble));
    Q->tw->tau[0] = tp;
    if (!H || det_tree_eval(Q->tw, Q->tree, 1)) { if (H != H0) free(H); return 1; }
    *ld = CPX(Q->tw->lD.re[0], Q->tw->lD.im[0]);
    for (int i = 0; i < r * r; i++) H[i] = DZERO;
    for (int j = 0; j < r; j++) { H[r * j] = cneg(Q->tw->C[j + 1]); if (j + 1 < r) H[j + 1 + r * j] = DONE; }
    rc = r > 0 && det_ceigvals(r, H, mu);
    if (H != H0) free(H);
    return rc;
}
/* the start's part cf of the exponent at t = i tau (startcf) */
static int startcf(par_law *Q, double tau, cdouble *cf)
{
    if (Q->tree) { Q->tw->tau[0] = tau; if (det_tree_eval(Q->tw, Q->tree, 1)) return 1; *cf = Q->tw->cf[0]; return 0; }
    ptw *w = malloc(sizeof *w); cdouble ld; if (!w || ptw_init(w, Q)) { free(w); return 1; }
    int bad = ptw_parts(w, CPX(0.0, tau), &ld, w->mu, w->fx);
    if (!bad) *cf = w->fx->cf;
    ptw_free(w); free(w);
    return bad;
}
/* log D_V and cf at the n points zs, the nodes' checks not recorded (C, N: room for the coefficients of P and N, or NULL) */
static int startdata(par_law *Q, int n, const double *zs, cdouble *lD, cdouble *cf, cdouble *C0, cdouble *N0)
{
    double chk = Q->chk, lphi = Q->lphi; cdouble *C = C0 ? C0 : malloc((size_t) (Q->r + 1) * n * sizeof(cdouble)), *N = N0 ? N0 : malloc((size_t) Q->rr * n * sizeof(cdouble));
    int bad = !C || !N || direct(Q, n, NULL, zs, lD, C, N, cf);
    if (!C0) free(C);
    if (!N0) free(N);
    Q->chk = chk; Q->lphi = lphi;
    return bad;
}
/* the log of |P(iu)^{-1/2} exp(g0^2 iu N(iu)/P(iu))| at u = sg e^x, from a node's coefficients C (r + 1) and N (r) */
static double ulog(const cdouble *C, const cdouble *N, int r, double g02, double x, double sg)
{
    double u = sg * exp(x); cdouble P = C[r], M = N[r - 1];
#define TIMESIU(a) CPX(-u * cimag(a), u * creal(a))
    for (int m = r - 1; m >= 0; m--) P = cadd(TIMESIU(P), C[m]);
    for (int m = r - 2; m >= 0; m--) M = cadd(TIMESIU(M), N[m]);
    return g02 * creal(cdiv(TIMESIU(M), P)) - log(cabs(P)) / 2;
#undef TIMESIU
}
/* its largest over u of either sign, not below zero: a scan, and a golden section about its best (upcrest) */
static double upcrest(const cdouble *C, const cdouble *N, int r, double g02)
{
    double b = 0.0; const double g = 0.6180339887498949;
    if (r == 0) return 0.0;
    for (int sg = -1; sg <= 1; sg += 2) {
        double v = -INFINITY; int i = -40;
        for (int j = -40; j <= 20; j++) { double w = ulog(C, N, r, g02, j / 2.0, sg); if (isnan(w) || w > v) { v = w; i = j; if (isnan(w)) break; } }
        double lo = (i - 1) / 2.0, hi = lo + 1.0, x1 = hi - g * (hi - lo), x2 = lo + g * (hi - lo), f1 = ulog(C, N, r, g02, x1, sg), f2 = ulog(C, N, r, g02, x2, sg);
        for (int k = 0; k < 20; k++) {
            if (f1 > f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - g * (hi - lo); f1 = ulog(C, N, r, g02, x1, sg); }
            else { lo = x1; x1 = x2; f1 = f2; x2 = lo + g * (hi - lo); f2 = ulog(C, N, r, g02, x2, sg); }
        }
        b = upnan(b, v); b = upnan(b, f1); b = upnan(b, f2);
    }
    return b;
}
/* the geometric panels an octave that a fixed start needs.  Its factor exp(g0^2 cf) turns by K radians a unit of log z^2, about
 * z^2 g0^2 times the integral of the start's square; the panels' rule follows a linear phase, and leaves K (log 2/gsub)^2/4 of a
 * quadratic one.  K[o], octave by octave, the largest where the integrand is not yet negligible; *Kup: above these octaves, where
 * the panels follow a linear phase in z, the part of K that is not linear, z^2 |phase''|/2, up to z = |c|, beyond which the phase is
 * linear.  (The levels by |c gamma0| do not see it: the phase is large for a large gamma0 at a small |c| too.)
 *
 * Above the unit root (up: one regime, c > 0) a node counts also where the largest over u of the transform of U and V is not negligible: far from
 * zero U is about c V, and where the transform of V alone has fallen to 1e-60 the factor exp(g0^2 s N/P) brings it back; *crest is the log of the
 * least modulus of V's transform at which that happens.  V is of the order gamma0^2 e^{2c}/2c there, and the whole integrand can lie below the
 * octaves from 2^GVO0 up: octaves are added below while the lowest turns by more than STARTK (until January 2027 the rule saw nothing there and the
 * law was left on the coarsest grid).  *ng octaves in all, the last always that of 2^(GVO0 + NGVO - 1); K has room for MAXGV (startphase) */
#define MAXGV (NGVO + KG)
typedef struct { const cdouble *lD, *cf, *C, *N; int r, rr, up; double g02, lt, crest; } spd;
static int spalive(spd *s, int k)
{
    double v = -creal(s->lD[k]) / 2 + s->g02 * creal(s->cf[k]);
    if (v > s->lt) return 1;
    if (!(s->up && v + upcrest(s->C + (size_t) (s->r + 1) * k, s->N + (size_t) s->rr * k, s->r, s->g02) > s->lt)) return 0;
    s->crest = dmin(s->crest, v);
    return 1;
}
static int startphase(par_law *Q, double tol, double cmax, int up, double *K, int *ng, double *Kup, double *crest)
{
    int r = Q->r, rr = Q->rr, n = 4 * imax(GVO0 + NGVO, (int) ceil(log2(dmax(cmax, 1.0)))) - 4 * GVO0 + 1; double du = log(2) / 4, g02 = Q->g02, k1 = 0.0;
    double *zs = malloc(n * sizeof(double)); cdouble *lD = malloc(n * sizeof(cdouble)), *cf = malloc(n * sizeof(cdouble));
    cdouble *C = malloc((size_t) (r + 1) * n * sizeof(cdouble)), *N = malloc((size_t) rr * n * sizeof(cdouble));
    int bad = !zs || !lD || !cf || !C || !N;
    spd s = {lD, cf, C, N, r, rr, up, g02, log(tol), 0.0};
    for (int o = 0; o < NGVO; o++) K[o] = 0;
    *Kup = 0; *ng = NGVO;
    if (!bad) { for (int k = 0; k < n; k++) zs[k] = pow(2.0, GVO0 + k / 4.0); bad = startdata(Q, n, zs, lD, cf, C, N); }
    if (!bad) for (int k = 1; k < n; k++) {
        int o = (k - 1) / 4; double b = cimag(cf[k - 1]), d = cimag(cf[k]), q = g02 * fabs(d - b) * (2 / log(2));
        if (k <= 4) k1 = dmax(k1, q);
        if (!spalive(&s, k - 1)) continue;
        if (o < NGVO) K[o] = dmax(K[o], q);
        else { double a = cimag(cf[k - 2]); *Kup = dmax(*Kup, g02 * fabs((d - 2 * b + a) / (du * du) - (d - a) / (2 * du)) / 2); }
    }
    for (int j = GVO0 - 1; !bad && up && k1 > STARTK && j > -KG; j--) {
        double zl[5], Kj = 0.0; for (int k = 0; k < 5; k++) zl[k] = pow(2.0, j + k / 4.0);
        if ((bad = startdata(Q, 5, zl, lD, cf, C, N))) break;
        k1 = 0.0;
        for (int k = 1; k < 5; k++) {
            double q = g02 * fabs(cimag(cf[k]) - cimag(cf[k - 1])) * (2 / log(2)); k1 = dmax(k1, q);
            if (spalive(&s, k - 1)) Kj = dmax(Kj, q);
        }
        memmove(K + 1, K, *ng * sizeof(double)); K[0] = Kj; ++*ng;
    }
    *crest = s.crest;
    free(zs); free(lD); free(cf); free(C); free(N);
    return bad;
}
/* the panels of the octave [2^j, 2^(j+1)], from a list whose last entry is that of the octave GVO0 + NGVO - 1 (gvat) */
typedef struct { int n, v[MAXGV]; } gvlist;
static int gvat(const gvlist *gv, int j) { int i = imin(j, GVO0 + NGVO - 1) - (GVO0 + NGVO - 1) + gv->n; return i < 1 ? 1 : gv->v[i - 1]; }
/* the edges of the geometric part, 0 and 2^-KG to zgp, gsub an octave or gv where that is more, and the first edge (from 1) above
 * which it is more (geoedges) */
static int geoedges(double zgp, int gsub, const gvlist *gv, dbuf *e)
{
    int top = (int) jround(log2(zgp)), more = 0, kfin = INT_MAX;
    for (int j = -KG; j < top; j++) more |= gvat(gv, j) > gsub;
    dpush(e, 0.0);
    if (!more) { for (int k = gsub * (KG + top); k >= 0; k--) dpush(e, zgp * pow(2.0, -(double) k / gsub)); return kfin; }
    dpush(e, pow(2.0, -KG));
    for (int j = -KG; j < top; j++) {
        int m = imax(gsub, gvat(gv, j)); if (m > gsub && kfin == INT_MAX) kfin = e->n;
        for (int k = m - 1; k >= 0; k--) dpush(e, pow(2.0, j + 1) * pow(2.0, -(double) k / m));
    }
    return kfin;
}
/* the rules on [0, e] of a fixed start without the interpolation, from transforms of their own, for the edges e < 1 up to which the
 * start's phase g0^2 Im cf stays below FIXPH, one edge in half an octave (without them every value of Psi sums the panels down to its
 * extrapolation, one argument at a time) */
typedef struct { double z; int i; } zkey;
static int zcmp(const void *a, const void *b) { const zkey *x = a, *y = b; return x->z < y->z ? -1 : x->z > y->z ? 1 : x->i - y->i; }
static double unwrap(cdouble *x, int n, double prev);
static int startrules(par_law *Q, int ne0, const double *edges, const cdouble *CF, ibuf *fp)
{
    int r1 = Q->r + 1, rr = Q->rr, n;
    for (int p = 2; p <= ne0 - 1; p++) {
        double e = edges[p];
        if (!(e < 1 && Q->g02 * fabs(cimag(CF[NG * p - 1])) <= FIXPH)) break;
        if (fp->n == 0 || e >= 1.4 * edges[fp->v[fp->n - 1]]) ipush(fp, p);
    }
    if ((Q->nf = fp->n) == 0) return 0;
    n = NG * Q->nf;
    Q->fz = malloc(n * sizeof(double)); Q->fE = malloc(n * sizeof(cdouble)); Q->fC = malloc((size_t) r1 * n * sizeof(cdouble)); Q->fN = malloc((size_t) rr * n * sizeof(cdouble));
    zkey *ix = malloc(n * sizeof(zkey)); double *sz = malloc(n * sizeof(double));
    cdouble *lD = malloc(n * sizeof(cdouble)), *cf = malloc(n * sizeof(cdouble)), *le = malloc(n * sizeof(cdouble));
    cdouble *C = malloc((size_t) r1 * n * sizeof(cdouble)), *N = malloc((size_t) rr * n * sizeof(cdouble));
    int bad = !Q->fz || !Q->fE || !Q->fC || !Q->fN || !ix || !sz || !lD || !cf || !C || !N || !le;
    if (!bad) {
        for (int i = 0; i < n; i++) { double e = edges[fp->v[i / NG]]; Q->fz[i] = e / 2 + e / 2 * GX[i % NG]; ix[i] = (zkey) {Q->fz[i], i}; }
        qsort(ix, n, sizeof(zkey), zcmp);
        for (int i = 0; i < n; i++) sz[i] = ix[i].z;
        bad = direct(Q, n, NULL, sz, lD, C, N, cf);
    }
    if (!bad) {
        unwrap(lD, n, 0.0); Q->ndirect += n;
        for (int i = 0; i < n; i++) {
            int j = ix[i].i; le[j] = cadd(cscale(-0.5, lD[i]), cscale(Q->g02, cf[i]));
            memcpy(Q->fC + (size_t) r1 * j, C + (size_t) r1 * i, r1 * sizeof(cdouble)); memcpy(Q->fN + (size_t) rr * j, N + (size_t) rr * i, rr * sizeof(cdouble));
        }
        if (Q->tree) par_gridexp(n, le, Q->fz, Q->fE); else for (int i = 0; i < n; i++) Q->fE[i] = cdivr(cexp(le[i]), Q->fz[i]);
    }
    free(ix); free(sz); free(lD); free(cf); free(C); free(N); free(le);
    return bad;
}
/* the grid in z and the data at its nodes (grid2) */
static int grid2(par_law *Q, double tol, double zg, double ratio_up, double phmax, int ntau, int interp, int gsub, int shifted, const gvlist *gv, int fine, char *err, size_t errlen)
{
    int r = Q->r, rr = Q->rr; double g02 = Q->g02;
    ptw *w0 = malloc(sizeof *w0);
    if (ptw_init(w0, Q)) { free(w0); snprintf(err, errlen, "out of memory"); return 1; }
    double tp = 1e-6; cdouble ld;
    if (probe(Q, w0, tp, &ld, w0->mu)) goto eig;
    double EV = -cimag(ld) / (2 * tp);
    if (EV * tp > 1e-5) {
        tp = 1e-5 / EV;
        if (probe(Q, w0, tp, &ld, w0->mu)) goto eig;
        EV = -cimag(ld) / (2 * tp);
    }
    Q->Rt = EV > 0 ? 1 / (2 * EV) : 1.0;
    { double mx = 1e-3; for (int k = 0; k < r; k++) mx = dmax(mx, cabs(w0->mu[k])); Q->mumax = 1.25 * mx; }
    Q->mu0 = malloc(rr * sizeof(cdouble)); for (int k = 0; k < r; k++) Q->mu0[k] = w0->mu[k];
    ptw_free(w0); free(w0);
    double taum = interp ? dmin(Q->Rt / 2, 64.0) : 0.0;
    Q->taum = taum;
    double zgp = zg; while (zgp < sqrt(taum)) zgp *= 2;
    dbuf edges = {0};
    Q->kfin = geoedges(zgp, gsub, gv, &edges); Q->gmax = 1;
    for (int j = -KG; j < (int) jround(log2(zgp)); j++) Q->gmax = imax(Q->gmax, gvat(gv, j));
    int ne0 = edges.n, nG = NG * (ne0 - 1);
    double *zs = malloc(nG * sizeof(double));
    for (int p = 0; p < ne0 - 1; p++) for (int g = 0; g < NG; g++)
        zs[NG * p + g] = (edges.v[p] + edges.v[p + 1]) / 2 + (edges.v[p + 1] - edges.v[p]) / 2 * GX[g];
    cvec LL = {0}, CF = {0}, CC = {0}, NN = {0}; dbuf zz = {0};
    LL.v = malloc(nG * sizeof(cdouble)); LL.n = LL.cap = nG;
    CF.v = malloc(nG * sizeof(cdouble)); CF.n = CF.cap = nG;
    CC.v = malloc((size_t) (r + 1) * nG * sizeof(cdouble)); CC.n = CC.cap = (r + 1) * nG;
    NN.v = calloc((size_t) rr * nG, sizeof(cdouble)); NN.n = NN.cap = rr * nG;
    int *ji = malloc(nG * sizeof(int)), *jd = malloc(nG * sizeof(int)), nji = 0, njd = 0;
    for (int j = 0; j < nG; j++) { if (zs[j] * zs[j] <= taum) ji[nji++] = j; else jd[njd++] = j; }
    Q->nint = 0; Q->chk = Q->lphi = 0.0;              /* (the nodes' checks, raised by direct: the exponent, log of the modulus) */
    ibuf fp = {0};
    Q->nf = 0; Q->fz = NULL; Q->fE = NULL; Q->fC = NULL; Q->fN = NULL;
    if (taum > 0) {
        double tn[NTAU], tz[NTAU], bw[NTAU];
        cdouble *Lv = malloc(ntau * sizeof(cdouble)), *Cv = malloc((size_t) (r + 1) * ntau * sizeof(cdouble)), *Nv = calloc((size_t) rr * ntau, sizeof(cdouble)), *cfv = malloc(ntau * sizeof(cdouble));
        for (int k = 1; k <= ntau; k++) { tn[k - 1] = taum * (1 - cos(M_PI * (k - 0.5) / ntau)) / 2; tz[k - 1] = sqrt(tn[k - 1]); }
        if (direct(Q, ntau, NULL, tz, Lv, Cv, Nv, cfv)) { free(Lv); free(Cv); free(Nv); free(cfv); goto eig2; }
        unwrap(Lv, ntau, 0.0);
        for (int k = 1; k <= ntau; k++) bw[k - 1] = (k % 2 ? -1.0 : 1.0) * sin(M_PI * (k - 0.5) / ntau);
        tauinterp(Q, nji, ji, zs, LL.v, CC.v, NN.v, CF.v, ntau, tn, bw, Lv, Cv, Nv, cfv);
        Q->nint = ntau;
        for (int p = 2; p <= ne0 - 1; p++) { double e = edges.v[p]; if (e < 1 && e * e <= taum) ipush(&fp, p); }
        int nf = fp.n; Q->nf = nf;
        if (nf > 0) {
            Q->fz = malloc(NG * nf * sizeof(double));
            for (int k = 0; k < nf; k++) for (int g = 0; g < NG; g++) { double e = edges.v[fp.v[k]]; Q->fz[NG * k + g] = e / 2 + e / 2 * GX[g]; }
            cdouble *flD = malloc(NG * nf * sizeof(cdouble)), *fcf = malloc(NG * nf * sizeof(cdouble));
            Q->fC = malloc((size_t) (r + 1) * NG * nf * sizeof(cdouble)); Q->fN = calloc((size_t) rr * NG * nf, sizeof(cdouble));
            tauinterp(Q, NG * nf, NULL, Q->fz, flD, Q->fC, Q->fN, fcf, ntau, tn, bw, Lv, Cv, Nv, cfv);
            Q->fE = malloc(NG * nf * sizeof(cdouble));
            if (Q->tree) { for (int k = 0; k < NG * nf; k++) flD[k] = cadd(cscale(-0.5, flD[k]), cscale(g02, fcf[k])); par_gridexp(NG * nf, flD, Q->fz, Q->fE); }
            else for (int k = 0; k < NG * nf; k++) Q->fE[k] = cdivr(cexp(cadd(cscale(-0.5, flD[k]), cscale(g02, fcf[k]))), Q->fz[k]);
            free(flD); free(fcf);
        }
        free(Lv); free(Cv); free(Nv); free(cfv);
    }
    if (direct(Q, njd, jd, zs, LL.v, CC.v, NN.v, CF.v)) goto eig3;
    Q->ndirect = njd;
    Q->vm = EV;                                      /* the mean of V, the start's part included (from the node nearest to 1e-3 sqrt(R_t)) */
    if (law_fixed(Q)) {
        int kv = 0; for (int k = 1; k < nG; k++) if (fabs(zs[k] - 1e-3 * sqrt(Q->Rt)) < fabs(zs[kv] - 1e-3 * sqrt(Q->Rt))) kv = k;
        Q->vm += g02 * fabs(cimag(CF.v[kv])) / sq(zs[kv]);
        if (taum == 0 && startrules(Q, ne0, edges.v, CF.v, &fp)) goto eig3;
    }
    double prev = unwrap(LL.v, nG, 0.0);
    /* the panels above z_g, one at a time: ratio <= ratio_up, the phase of D_V^{-1/2} below phmax a panel */
    for (int j = 0; j < nG; j++) dpush(&zz, zs[j]);
    double zlo = edges.v[edges.n - 1], zn[NG];
    cdouble lb[NG], fb[NG], *cb = malloc((size_t) (r + 1) * NG * sizeof(cdouble)), *nb = calloc((size_t) rr * NG, sizeof(cdouble));
    for (;;) {
        int n = zz.n;
        double rate = fabs(cimag(LL.v[n - 1]) - cimag(LL.v[n - 2])) / (2 * (zz.v[n - 1] - zz.v[n - 2])) + 0.05;
        /* (GLS detrending with a fixed start that is in the denominator, model_gls_fixed: far below the unit root V is
         * concentrated near J(0)^2 int delta_0^2, and the phase g0^2 Im cf of the start's mean shift is the larger one) */
        if (shifted) rate += g02 * fabs(cimag(CF.v[n - 1]) - cimag(CF.v[n - 2])) / (zz.v[n - 1] - zz.v[n - 2]);
        double h = dmin(zlo * (ratio_up - 1), phmax / rate);
        /* (the start's quadratic phase, as in startphase) */
        if (fine) h = dmin(h, 2 * sqrt(STARTRES / (g02 * fabs(cimag(CF.v[n - 1]) - cimag(CF.v[n - 2])) / (sq(zz.v[n - 1]) - sq(zz.v[n - 2])) + 1e-3)));
        double zhi = zlo + h;
        for (int g = 0; g < NG; g++) zn[g] = (zlo + zhi) / 2 + h / 2 * GX[g];
        if (direct(Q, NG, NULL, zn, lb, cb, nb, fb)) { free(cb); free(nb); goto eig3; }
        Q->ndirect += NG;
        prev = unwrap(lb, NG, prev);
        for (int g = 0; g < NG; g++) {
            dpush(&zz, zn[g]); cvec_push(&LL, lb[g]); cvec_push(&CF, fb[g]);
            for (int q = 0; q <= r; q++) cvec_push(&CC, cb[(r + 1) * g + q]);
            for (int q = 0; q < rr; q++) cvec_push(&NN, nb[rr * g + q]);
        }
        dpush(&edges, zhi); zlo = zhi;
        double mx = 0; for (int g = 0; g < NG; g++) mx = dmax(mx, fabs(exp(-creal(lb[g]) / 2 + g02 * creal(fb[g]))));
        if (mx < tol && zhi > 8) break;
        if (zhi > 1e4) break;
    }
    free(cb); free(nb);
    Q->ne = edges.n; Q->edges = edges.v; Q->nz = zz.n; Q->z = zz.v;
    Q->LE = malloc(zz.n * sizeof(cdouble)); Q->E = malloc(zz.n * sizeof(cdouble));
    for (int k = 0; k < zz.n; k++) Q->LE[k] = cadd(cscale(-0.5, LL.v[k]), cscale(g02, CF.v[k]));
    if (Q->tree) par_gridexp(zz.n, Q->LE, zz.v, Q->E); else for (int k = 0; k < zz.n; k++) Q->E[k] = cdivr(cexp(Q->LE[k]), zz.v[k]);
    Q->C = CC.v; Q->N = NN.v;
    Q->fslot = calloc(Q->ne, sizeof(int));
    for (int k = 0; k < fp.n; k++) Q->fslot[fp.v[k] - 1] = k + 1;
    free(fp.v); free(LL.v); free(CF.v); free(zs); free(ji); free(jd);
    return 0;
eig3:
    free(fp.v);
eig2:
    free(LL.v); free(CF.v); free(CC.v); free(NN.v); free(zz.v); free(zs); free(ji); free(jd); free(edges.v);
    snprintf(err, errlen, "the formula along parabolas: the eigenvalues of the reciprocal roots did not converge on the grid in z");
    return 1;
eig:
    ptw_free(w0); free(w0);
    snprintf(err, errlen, "the formula along parabolas: the eigenvalues of the reciprocal roots did not converge");
    return 1;
}

/* ------------------------------------------------------------------ Psi and its derivative ------------------------ */
/* u, g = z u'/u, du/dL and dg/dL on the monotone parabola sg w = om u^2 + a u = z^2 (a >= 0) */
static inline void umap0(double z, double a, double om, double *u, double *g, double *du, double *dg)
{
    double rt = sqrt(a * a + 4 * om * z * z), uu = 2 * z * z / (a + rt);
    *u = uu; *g = (a + rt) / rt; *du = -om * uu * uu / rt; *dg = -2 * a * om * z * z / (rt * rt * rt);
}
/* u, g = z |u'|/u, du/dL, dg/dL on a stretch: kind 0 the monotone parabola; on the side where it turns (a = ct > 0): kind 1
 * u in (0, u_m), kind 2 u in (u_m, u_0), kind 3 u > u_0 = ct/om (no derivatives in L: zero) */
static inline void umapk(int kind, double z, double a, double om, double *u, double *g, double *du, double *dg)
{
    if (kind == 0) { umap0(z, a, om, u, g, du, dg); return; }
    *du = 0; *dg = 0;
    if (kind == 3) { double R = sqrt(a * a + 4 * om * z * z), uu = (a + R) / (2 * om); *u = uu; *g = 2 * z * z / (R * uu); return; }
    double rt = sqrt(dmax(a * a - 4 * om * z * z, 0.0));
    if (kind == 1) { *u = 2 * z * z / (a + rt); *g = (a + rt) / rt; return; }
    double uu = (a + rt) / (2 * om); *u = uu; *g = 2 * z * z / (rt * uu);
}
typedef struct {
    cdouble F[NG], Dd[NG], K[NG], V[NG]; double j[NG], U[NG], Gw[NG], DG[NG];
    double zb[NG]; cdouble Eb[NG]; cdouble *Cb, *Nb;        /* (r + 1) x NG, rr x NG: a sub-panel's data */
    dbuf sube;
    double D2[NG];                                          /* u - u* at the nodes (the turning side) */
    dbuf ted; cdouble *tE, *tC, *tN; int tcap;              /* the turn's mirrored panels and their data (thetasum2) */
} pwork;
static pwork *pwork_new(const par_law *Q)
{
    pwork *W = calloc(1, sizeof *W);
    W->Cb = calloc((size_t) (Q->r + 1) * NG, sizeof(cdouble)); W->Nb = calloc((size_t) Q->rr * NG, sizeof(cdouble));
    W->tcap = 32 * NG;
    W->tE = calloc(W->tcap, sizeof(cdouble)); W->tC = calloc((size_t) (Q->r + 1) * W->tcap, sizeof(cdouble)); W->tN = calloc((size_t) Q->rr * W->tcap, sizeof(cdouble));
    return W;
}
static void pwork_free(pwork *W) { if (!W) return; free(W->Cb); free(W->Nb); free(W->sube.v); free(W->ted.v); free(W->tE); free(W->tC); free(W->tN); free(W); }

/* the radius about z = 0 within which the integrand is analytic, for om and a = -sg c0 >= 0 */
static double radius(const par_law *Q, double om, double a)
{
    double R = 0.9 * sqrt(Q->Rt);
    R = dmin(R, sqrt(om / (Q->mumax * Q->mumax) + a / Q->mumax));
    if (a > 0) R = dmin(R, a / (2 * sqrt(om)));
    return R;
}
/* arg(v2/v1), moved by whole turns to the nearest of x2 - x1, the change of the fixed start's noncentral phase
 * Im(g0^2 s N/P) (sign as v), which is known without wrapping: between the two middle nodes of a panel it can exceed pi, and
 * the phase rate taken from the wrapped angle then puts the panel's Filon rule off.  Unchanged where the angle does not wrap
 * (unalias) */
static inline double unalias(cdouble v1, cdouble v2, double x1, double x2)
{
    double a = carg(cdiv(v2, v1));
    return a - 2 * M_PI * jround((a - (x2 - x1)) / (2 * M_PI));
}
/* one panel [lo, hi] of 16 nodes (data zs, Es, Cs, Ns from column j0): Psi, dPsi/dL, extrapolation sums (pansum) */
static cdouble pansum(const par_law *Q, pwork *W, const double *zs, const cdouble *Es, const cdouble *Cs, const cdouble *Ns, int j0,
                      double lo, double hi, double a, double om, int sg, cdouble *prevR, int inref, int xoff, int kind,
                      cdouble *pdo, cdouble *teo, cdouble *tedo)
{
    int r = Q->r, rr = Q->rr; double lam = Q->lam, g02 = Q->g02; int fixed = g02 != 0; const double *xw = Q->xw;
    cdouble *F = W->F, *Dd = W->Dd, *K = W->K, *Vv = W->V; double *Uu = W->U, *Gw = W->Gw, *DGv = W->DG;
    double hh = (hi - lo) / 2, mid = (lo + hi) / 2, isq = 1 / sqrt(om);
    int lin = a == 0 && kind == 0;
    double um, gm, t1_, t2_;
    if (lin) { um = mid * isq; gm = 1.0; } else umapk(kind, mid, a, om, &um, &gm, &t1_, &t2_);
    double upm = (kind == 2 ? -1 : 1) * um * gm / mid;
    int sub = kind == 0 ? hi <= 1.0 : kind <= 2;
    cdouble R = *prevR; double x8 = 0.0, x9 = 0.0;
    for (int g = 0; g < NG; g++) {
        int j = j0 + g; double zz = zs[j], u, gw, du, dg;
        if (lin) { u = zz * isq; gw = 1.0; du = -0.5 * zz * isq; dg = 0.0; } else umapk(kind, zz, a, om, &u, &gw, &du, &dg);
        cdouble s = CPX(0.0, sg * u);
        const cdouble *Cj = Cs + (size_t) (r + 1) * j;
        cdouble Pv = Cj[r], Pd = DZERO;
        for (int m = r; m >= 1; m--) { Pd = cadd(cmul(Pd, s), Pv); Pv = cadd(cmul(Pv, s), Cj[m - 1]); }
        cdouble iP = cinv(Pv), Rq = csq(iP);
        if (creal(cmul(Rq, conj(R))) < 0) Rq = cneg(Rq);
        R = Rq;
        cdouble v = cmul(Es[j], Rq), dl = cscale(-0.5, cmul(Pd, iP));
        if (fixed) {
            const cdouble *Nj = Ns + (size_t) rr * j;
            cdouble Nv = Nj[r - 1], Nd = DZERO;
            for (int m = r - 1; m >= 1; m--) { Nd = cadd(cmul(Nd, s), Nv); Nv = cadd(cmul(Nv, s), Nj[m - 1]); }
            cdouble X = cscale(g02, cmul(cmul(s, Nv), iP));
            v = cmul(v, cexp(X));
            dl = cadd(dl, cscale(g02, csub(cmul(cadd(Nv, cmul(s, Nd)), iP), cmul(cmul(cmul(s, Nv), Pd), cmul(iP, iP)))));
            if (g == NG / 2 - 1) x8 = sg * cimag(X); else if (g == NG / 2) x9 = sg * cimag(X);
        }
        cdouble dlu = cmul(CPX(0.0, sg), dl);
        if (sg < 0) { v = conj(v); dlu = conj(dlu); }
        Vv[g] = v; Uu[g] = u; Gw[g] = gw; DGv[g] = dg;
        F[g] = cscale(gw, v);
        Dd[g] = cmul(v, caddr(cscale(du, cscale(gw, cadd(CPX(0.0, -lam), dlu))), dg));
    }
    *prevR = R;
    double dph = fixed ? unalias(Vv[NG / 2 - 1], Vv[NG / 2], x8, x9) / (zs[j0 + NG / 2] - zs[j0 + NG / 2 - 1]) : 0.0;
    double th = -lam * upm + (isfinite(dph) ? dph : 0.0);
    int nores = lin && dph == 0;
    double aa = th * hh;
    int comb = sub && (fabs(aa) < AF || lo == 0.0 || inref);
    cdouble ps = DZERO, pd = DZERO, te = DZERO, ted = DZERO;
    if (comb) {
        cdouble t = DZERO, td = DZERO;
        for (int g = 0; g < NG; g++) {
            cdouble ph = cis_(-lam * Uu[g]); double zz = zs[j0 + g];
            cdouble f1 = caddr(cmul(ph, F[g]), -Gw[g] / zz), d1 = caddr(cmul(ph, Dd[g]), -DGv[g] / zz);
            t = cadd(cscale(GW[g], f1), t); td = cadd(cscale(GW[g], d1), td);
            if (inref) { double wx = xw[xoff + g]; te = cadd(cscale(wx, f1), te); ted = cadd(cscale(wx, d1), ted); }
        }
        ps = cscale(hh, t); pd = cscale(hh, td);
    } else {
        filonK(K, W->j, aa);
        cdouble t = DZERO, td = DZERO;
        if (nores) {
            for (int g = 0; g < NG; g++) { cdouble w = cscale(GW[g], K[g]); t = cadd(cmul(w, F[g]), t); td = cadd(cmul(w, Dd[g]), td); }
        } else {
            for (int g = 0; g < NG; g++) {
                cdouble ph = cis_(-lam * (Uu[g] - um) - th * (zs[j0 + g] - mid)), w = cmul(cscale(GW[g], K[g]), ph);
                t = cadd(cmul(w, F[g]), t); td = cadd(cmul(w, Dd[g]), td);
            }
        }
        cdouble ph = cis_(-lam * um);
        ps = cscale(hh, cmul(ph, t)); pd = cscale(hh, cmul(ph, td));
        if (sub) {
            double ul, uh, dul, duh, x1, x2;
            umapk(kind, lo, a, om, &ul, &x1, &dul, &x2); umapk(kind, hi, a, om, &uh, &x1, &duh, &x2);
            if (kind == 2) ps = caddr(ps, -log(ul / uh));
            else { ps = caddr(ps, -log(uh / ul)); pd = caddr(pd, -(duh / uh - dul / ul)); }
        }
    }
    if (pdo) *pdo = pd; if (teo) *teo = te; if (tedo) *tedo = ted;
    return ps;
}
/* the curvature |u''| = 2 a^2/rho^3 of the map u(z) of stretch kind (ucurv) */
static inline double ucurv(int kind, double z, double a, double om)
{
    double rho = (kind == 0 || kind == 3) ? sqrt(a * a + 4 * om * z * z) : sqrt(dmax(a * a - 4 * om * z * z, 1e-300));
    return 2 * a * a / (rho * rho * rho);
}
static void sube_insert(dbuf *e, int at, double x)
{
    dpush(e, 0); memmove(e->v + at + 1, e->v + at, (e->n - 1 - at) * sizeof(double)); e->v[at] = x;
}
static int dcmp(const void *a, const void *b) { double x = *(const double *) a, y = *(const double *) b; return x < y ? -1 : x > y; }
/* the data at the nodes of [a1, b1] interpolated from panel p's nodes (degree 15) into W->zb, Eb, Cb, Nb */
static void subpanel_data(const par_law *Q, pwork *W, int j0, double mid0, double hh0, double a1, double b1, int pkr)
{
    int r = Q->r, rr = Q->rr, fixed = Q->g02 != 0;
    for (int g = 0; g < NG; g++) {
        double zz = (a1 + b1) / 2 + (b1 - a1) / 2 * GX[g]; W->zb[g] = zz;
        double x = (zz - mid0) / hh0, den = 0; cdouble le = DZERO, yv = DZERO; int hit = -1;
        cdouble *Cb = W->Cb + (size_t) (r + 1) * g, *Nb = W->Nb + (size_t) rr * g;
        for (int m = 0; m <= r; m++) Cb[m] = DZERO;
        if (fixed) for (int m = 0; m < r; m++) Nb[m] = DZERO;
        for (int h = 0; h < NG; h++) {
            double dd = x - GX[h];
            if (dd == 0) { hit = h; break; }
            double w = BARYG[h] / dd; den += w; le = cadd(le, cscale(w, Q->LE[j0 + h]));
            if (pkr) {                               /* (z^2 mu_1 and R's coefficients in place of C's) */
                yv = cadd(yv, cscale(w, Q->pkY[j0 + h]));
                const cdouble *Rq = Q->pkR + (size_t) r * (j0 + h);
                for (int m = 0; m < r; m++) Cb[m] = cadd(Cb[m], cscale(w, Rq[m]));
            } else {
                const cdouble *Cq = Q->C + (size_t) (r + 1) * (j0 + h);
                for (int m = 0; m <= r; m++) Cb[m] = cadd(Cb[m], cscale(w, Cq[m]));
            }
            if (fixed) { const cdouble *Nq = Q->N + (size_t) rr * (j0 + h); for (int m = 0; m < r; m++) Nb[m] = cadd(Nb[m], cscale(w, Nq[m])); }
        }
        if (hit >= 0) {
            le = Q->LE[j0 + hit]; const cdouble *Cq = Q->C + (size_t) (r + 1) * (j0 + hit);
            for (int m = 0; m <= r; m++) Cb[m] = Cq[m];
            if (fixed) { const cdouble *Nq = Q->N + (size_t) rr * (j0 + hit); for (int m = 0; m < r; m++) Nb[m] = Nq[m]; }
        } else {
            le = cdivr(le, den);
            if (pkr) {                               /* (P = (1 - mu_1 s) R) */
                cdouble mu = cdivr(cdivr(yv, den), zz * zz);
                for (int m = 0; m < r; m++) Cb[m] = cdivr(Cb[m], den);
                Cb[r] = cmul(cneg(mu), Cb[r - 1]);
                for (int m = r - 1; m >= 1; m--) Cb[m] = csub(Cb[m], cmul(mu, Cb[m - 1]));
            } else for (int m = 0; m <= r; m++) Cb[m] = cdivr(Cb[m], den);
            if (fixed) for (int m = 0; m < r; m++) Nb[m] = cdivr(Nb[m], den);
        }
        W->Eb[g] = cdivr(cexp(le), zz);
    }
}
/* the reach of the closing-in about the peak in a panel [lo, hi] (pansplit, pansplitR): its width; with a fixed start, to the
 * panel's far edge, so that no sub-panel is wider than its distance from z_c (the start's factor exp(g0^2 s N/P) has an
 * essential singularity at the zero of P that makes the peak, which a panel at a distance of up to its own width from z_c did
 * not see) (pkfar) */
static inline double pkfar(const par_law *Q, double zc, double lo, double hi) { return Q->g02 != 0 ? dmax(hi - zc, zc - lo) : hi - lo; }
/* the panel p split into sub-panels that close in geometrically (ratio 2) on zc from both sides down to dz/8; the data
 * interpolated from the panel's nodes (degree 15); about the peak on the monotone side (kind 0, zc > 0) of a panel where the
 * peak's root dominates, P's coefficients through that root, (1 - mu_1 s) R(s) with z^2 mu_1 and R interpolated (peakroots)
 * (pansplit) */
static cdouble pansplit(const par_law *Q, pwork *W, int p, double zc, double dz, double a, double om, int sg, cdouble *prevR, int kind, cdouble *pdo)
{
    const double *edges = Q->edges; double lo = edges[p - 1], hi = edges[p]; int j0 = NG * (p - 1);
    int pkr = kind == 0 && zc > 0 && Q->pkok && Q->pkok[p - 1];
    dbuf *e = &W->sube; e->n = 0; dpush(e, lo); dpush(e, hi);
    if (zc > 0) {
        double d = dmax(dz / PKD, 1e-9 * (hi - lo));     /* (dz = 0 where the peak sits at the turn, c0 = 2c: the loop never ended) */
        while (d < pkfar(Q, zc, lo, hi)) {
            if (zc - d > lo && zc - d < hi) dpush(e, zc - d);
            if (zc + d > lo && zc + d < hi) dpush(e, zc + d);
            d *= 2;
        }
        qsort(e->v, e->n, sizeof(double), dcmp);
    }
    if (a > 0) {
        int k = 0;
        while (k < e->n - 1) {
            double a1 = e->v[k], b1 = e->v[k + 1], hk = (b1 - a1) / 2, zk = (a1 + b1) / 2;
            double res = Q->lam * ucurv(kind, zk, a, om) * hk * hk / 2;
            if (res > RESMAX) {
                int m = (int) ceil(sqrt(res / RESMAX));
                for (int i = m - 1; i >= 1; i--) sube_insert(e, k + 1, a1 + (b1 - a1) * i / m);
                k += m;
            } else k += 1;
        }
    }
    double hh0 = (hi - lo) / 2, mid0 = (lo + hi) / 2;
    cdouble ps = DZERO, pd = DZERO;
    for (int k = 0; k < e->n - 1; k++) {
        double a1 = e->v[k], b1 = e->v[k + 1];
        subpanel_data(Q, W, j0, mid0, hh0, a1, b1, pkr);
        cdouble t2;
        cdouble t1 = pansum(Q, W, W->zb, W->Eb, W->Cb, W->Nb, 0, a1, b1, a, om, sg, prevR, 0, 0, kind, &t2, NULL, NULL);
        ps = cadd(ps, t1); pd = cadd(pd, t2);
    }
    if (pdo) *pdo = pd;
    return ps;
}
/* the data at z (degree-15 interpolation in its panel) into column 0 of W->Cb, Nb; returns E (0 beyond the grid) (interpz!) */
static cdouble interpz(const par_law *Q, double z, cdouble *Cb, cdouble *Nb)
{
    const double *edges = Q->edges; int np = Q->ne - 1, r = Q->r, fixed = Q->g02 != 0;
    if (z >= edges[Q->ne - 1]) {
        Cb[0] = DONE; for (int m = 1; m <= r; m++) Cb[m] = DZERO;
        if (fixed) for (int m = 0; m < r; m++) Nb[m] = DZERO;
        return DZERO;
    }
    int p = iclamp(ssl(edges, Q->ne, z), 1, np), j0 = NG * (p - 1);
    double lo = edges[p - 1], hi = edges[p], x = (z - (lo + hi) / 2) / ((hi - lo) / 2), den = 0; cdouble le = DZERO; int hit = -1;
    for (int m = 0; m <= r; m++) Cb[m] = DZERO;
    if (fixed) for (int m = 0; m < r; m++) Nb[m] = DZERO;
    for (int h = 0; h < NG; h++) {
        double dd = x - GX[h];
        if (dd == 0) { hit = h; break; }
        double w = BARYG[h] / dd; den += w; le = cadd(le, cscale(w, Q->LE[j0 + h]));
        const cdouble *Cq = Q->C + (size_t) (r + 1) * (j0 + h);
        for (int m = 0; m <= r; m++) Cb[m] = cadd(Cb[m], cscale(w, Cq[m]));
        if (fixed) { const cdouble *Nq = Q->N + (size_t) Q->rr * (j0 + h); for (int m = 0; m < r; m++) Nb[m] = cadd(Nb[m], cscale(w, Nq[m])); }
    }
    if (hit >= 0) {
        le = Q->LE[j0 + hit]; const cdouble *Cq = Q->C + (size_t) (r + 1) * (j0 + hit);
        for (int m = 0; m <= r; m++) Cb[m] = Cq[m];
        if (fixed) { const cdouble *Nq = Q->N + (size_t) Q->rr * (j0 + hit); for (int m = 0; m < r; m++) Nb[m] = Nq[m]; }
    } else {
        le = cdivr(le, den); for (int m = 0; m <= r; m++) Cb[m] = cdivr(Cb[m], den);
        if (fixed) for (int m = 0; m < r; m++) Nb[m] = cdivr(Nb[m], den);
    }
    return cdivr(cexp(le), z);
}

/* ------------------------------------------------------------------ the turning side by the ray at the turn --------- */
/* The split of Psi at the turn u_m = u* / 2, closed by the steepest-descent ray of exp(-i lam u) from the turn, u = u_m - i s
 * (s >= 0), on which w = -sg (z_m^2 + om s^2) is real, so that the data of the grid in z apply at z = sqrt(z_m^2 + om s^2):
 *
 *   S = log u_m + int_0^{u_m} [phi - 1] du/u + E,      e^{-i lam u*} A = int_{u_m}^inf phi du/u - E,
 *   E = int_{u_m}^{u_m - i inf} phi du/u = -i e^{-i lam u_m} int_0^inf e^{-lam s} psi(u_m - i s, z(s)) ds/(u_m - i s).
 *
 * S is the integral from 0 to the deep end of the ray and A that from the deep end to infinity: neither carries a chirp, and
 * no window is needed.  Where c0 > 0 a zero of D(iu, iw(u)) lies below the real axis and crosses the ray as om grows, where
 * S and A jump; the split is therefore made only below a break L_b (turnbreak), and above it S = Psi, A = 0.  S and A jump
 * at L_b: the table splits the base that holds it, and the rules in y split the one panel that contains its image. */

/* u - u* on stretch kind (1, 2, 3), without cancellation for kinds 2 and 3 (udiff) */
static inline double udiff(int kind, double z, double ct, double om)
{
    if (kind == 3) { double R = sqrt(ct * ct + 4 * om * z * z); return 2 * z * z / (R + ct); }
    double rt = sqrt(dmax(ct * ct - 4 * om * z * z, 0.0));
    if (kind == 2) return -2 * z * z / (ct + rt);
    return 2 * z * z / (ct + rt) - ct / om;
}
/* one grid panel of a turning stretch, all to S (kind 1, with the -1 of the regularisation) or all to A (kinds 2, 3,
 * demodulated: the phase -lam (u - u*), no regularisation); with inref the extrapolation sum into *teo (pansumR) */
static cdouble pansumR(const par_law *Q, pwork *W, const double *zs, const cdouble *Es, const cdouble *Cs, const cdouble *Ns, int j0,
                       double lo, double hi, double ct, double om, int sigma, cdouble *prevR, int kind, int inref, int xoff, cdouble *teo)
{
    int r = Q->r, rr = Q->rr; double lam = Q->lam, g02 = Q->g02; int fixed = g02 != 0;
    cdouble *F = W->F, *K = W->K, *Vv = W->V; double *Uu = W->U, *Gw = W->Gw, *D2 = W->D2;
    double hh = (hi - lo) / 2, mid = (lo + hi) / 2, um, gm, x1, x2;
    umapk(kind, mid, ct, om, &um, &gm, &x1, &x2);
    double dm = udiff(kind, mid, ct, om), upm = (kind == 2 ? -1 : 1) * um * gm / mid;
    cdouble R = *prevR; double x8 = 0.0, x9 = 0.0;
    for (int g = 0; g < NG; g++) {
        int j = j0 + g; double zz = zs[j], u, gw;
        umapk(kind, zz, ct, om, &u, &gw, &x1, &x2);
        double d = udiff(kind, zz, ct, om);
        cdouble s = CPX(0.0, sigma * u);
        const cdouble *Cj = Cs + (size_t) (r + 1) * j;
        cdouble Pv = Cj[r]; for (int m = r; m >= 1; m--) Pv = cadd(cmul(Pv, s), Cj[m - 1]);
        cdouble iP = cinv(Pv), Rq = csq(iP);
        if (creal(cmul(Rq, conj(R))) < 0) Rq = cneg(Rq);
        R = Rq;
        cdouble v = cmul(Es[j], Rq);
        if (fixed) {
            const cdouble *Nj = Ns + (size_t) rr * j;
            cdouble Nv = Nj[r - 1]; for (int m = r - 1; m >= 1; m--) Nv = cadd(cmul(Nv, s), Nj[m - 1]);
            cdouble X = cmul(cmul(cscale(g02, s), Nv), iP);
            v = cmul(v, cexp(X));
            if (g == NG / 2 - 1) x8 = sigma * cimag(X); else if (g == NG / 2) x9 = sigma * cimag(X);
        }
        if (sigma < 0) v = conj(v);
        Vv[g] = v; Uu[g] = u; Gw[g] = gw; D2[g] = d;
        F[g] = cscale(gw, v);
    }
    *prevR = R;
    double dph = fixed ? unalias(Vv[NG / 2 - 1], Vv[NG / 2], x8, x9) / (zs[j0 + NG / 2] - zs[j0 + NG / 2 - 1]) : 0.0;
    double th = -lam * upm + (isfinite(dph) ? dph : 0.0), aa = th * hh;
    int toS = kind == 1;
    cdouble acc, te = DZERO;
    if (fabs(aa) < AF || lo == 0.0 || inref) {
        cdouble t = DZERO;
        for (int g = 0; g < NG; g++) {
            cdouble f1 = toS ? caddr(cmul(cis_(-lam * Uu[g]), F[g]), -Gw[g] / zs[j0 + g]) : cmul(cis_(-lam * D2[g]), F[g]);
            t = cadd(cscale(GW[g], f1), t);
            if (inref) te = cadd(cscale(Q->xw[xoff + g], f1), te);
        }
        acc = cscale(hh, t);
    } else {
        filonK(K, W->j, aa);
        cdouble t = DZERO;
        for (int g = 0; g < NG; g++) {
            double res = toS ? Uu[g] - um : D2[g] - dm;
            t = cadd(cmul(cmul(cscale(GW[g], K[g]), cis_(-lam * res - th * (zs[j0 + g] - mid))), F[g]), t);
        }
        acc = cscale(hh, cmul(cis_(-lam * (toS ? um : dm)), t));
        if (toS) {
            double ul, uh;
            umapk(kind, lo, ct, om, &ul, &x1, &x2, &x2); umapk(kind, hi, ct, om, &uh, &x1, &x2, &x2);
            acc = caddr(acc, -log(uh / ul));
        }
    }
    if (teo) *teo = te;
    return acc;
}
/* a grid panel of a turning stretch split into sub-panels (data interpolated, degree 15): about the peak zc (above the unit
 * root), and where the map's curvature leaves a quadratic phase above RESMAX (pansplitR) */
static cdouble pansplitR(const par_law *Q, pwork *W, int p, double zc, double dz, double ct, double om, int sigma, cdouble *prevR, int kind)
{
    const double *edges = Q->edges; double lo = edges[p - 1], hi = edges[p]; int r = Q->r, rr = Q->rr;
    dbuf *e = &W->sube; e->n = 0; dpush(e, lo); dpush(e, hi);
    if (zc > 0) {
        double d = dmax(dz / PKD, 1e-9 * (hi - lo));     /* (dz = 0 where the peak sits at the turn, c0 = 2c: the loop never ended) */
        while (d < pkfar(Q, zc, lo, hi)) {
            if (zc - d > lo && zc - d < hi) dpush(e, zc - d);
            if (zc + d > lo && zc + d < hi) dpush(e, zc + d);
            d *= 2;
        }
        qsort(e->v, e->n, sizeof(double), dcmp0);
    }
    int k = 0;
    while (k < e->n - 1) {
        double a1 = e->v[k], b1 = e->v[k + 1], hk = (b1 - a1) / 2, zk = (a1 + b1) / 2;
        double res = Q->lam * ucurv(kind, zk, ct, om) * hk * hk / 2;
        int m = res > RESMAX ? (int) ceil(sqrt(res / RESMAX)) : 1;
        if (m > 1) for (int i = m - 1; i >= 1; i--) sube_insert(e, k + 1, a1 + (b1 - a1) * i / m);
        k += m;
    }
    cdouble acc = DZERO;
    for (int q = 0; q < e->n - 1; q++) {
        double a1 = e->v[q], b1 = e->v[q + 1];
        for (int g = 0; g < NG; g++) {
            double zz = (a1 + b1) / 2 + (b1 - a1) / 2 * GX[g]; W->zb[g] = zz;
            W->Eb[g] = interpz(Q, zz, W->Cb + (size_t) (r + 1) * g, W->Nb + (size_t) rr * g);
        }
        acc = cadd(acc, pansumR(Q, W, W->zb, W->Eb, W->Cb, W->Nb, 0, a1, b1, ct, om, sigma, prevR, kind, 0, 0, NULL));
    }
    return acc;
}
/* one grid panel of a turning stretch (split where the map's curvature or the peak above the unit root asks for it) (turnpanelR) */
static cdouble turnpanelR(const par_law *Q, pwork *W, int p, double ct, double om, int sigma, cdouble *prevR, int kind, double zc, double dzc)
{
    double lo = Q->edges[p - 1], hi = Q->edges[p], hh = (hi - lo) / 2;
    int split = Q->lam * dmax(ucurv(kind, lo, ct, om), ucurv(kind, hi, ct, om)) * hh * hh / 2 > RESMAX;
    double dist = zc < lo ? lo - zc : zc > hi ? zc - hi : 0.0;
    int peak = zc > 0 && (dzc < (hi - lo) / PKW1 || Q->g02 != 0) && dist < PKW2 * (hi - lo);
    if (split || peak) return pansplitR(Q, W, p, peak ? zc : -1.0, dzc, ct, om, sigma, prevR, kind);
    return pansumR(Q, W, Q->z, Q->E, Q->C, Q->N, NG * (p - 1), lo, hi, ct, om, sigma, prevR, kind, 0, 0, NULL);
}
/* the width of a panel of the turn that starts at angle t0 from the turn's middle (cs = |cos th| there, zz0 the z there),
 * shared by thetasumR and thetasum2: the residual phase lam u_m max|cos th| (h/2)^2/2 <= RESMAX and the step in z,
 * z_m max|cos th| h, at most TZSTEP grid panels (a fixed start carries a noncentral phase of order (c g0)^2/2 in the data:
 * from |c g0| = 25 (gsub 4) one grid panel a step, from 80 (gsub 6) a quarter), with max |cos th| <= |cos t0| + h; h <= THMAX */
static double turnwidth(const par_law *Q, double cs, double zz0, double zm, double um, double dsc)
{
    const double *edges = Q->edges; int np = Q->ne - 1;
    int pz = iclamp(ssl(edges, Q->ne, zz0), 1, np); double wz = dmax(edges[pz] - edges[pz - 1], dsc);
    double b1 = 8 * RESMAX / (Q->lam * um), b2 = TZSTEP * (Q->gmax >= 6 ? 0.125 : Q->gmax >= 4 ? 0.5 : 1.0) * wz / zm;
    double c2 = 2 * dmax(cs, 1e-300);
    return dmin(dmin(dmin(THMAX, sqrt(b1 / c2)), dmin(cbrt(b1 / 2), b2 / c2)), sqrt(b2 / 2));
}
/* a fixed start's cap on the turn's step in theta at th: TURNF |P/P'|/|g0^2 s N/P| (the scale on which exp(g0^2 s N/P) changes
 * near a zero of P, as on the ray) in u, over |du/dth| = u_m |sin th|; INFINITY beyond the grid (turncap) */
static double turncap(const par_law *Q, pwork *W, double um, double zm, int sigma, double th)
{
    int r = Q->r; cdouble *Cb = W->Cb, *Nb = W->Nb;
    double u = um * (1 - cos(th)), z = zm * sin(th);
    cdouble E = interpz(Q, z, Cb, Nb);
    if (creal(E) == 0 && cimag(E) == 0) return INFINITY;
    cdouble s = CPX(0.0, sigma * u);
    cdouble Pv = Cb[r]; for (int m = r; m >= 1; m--) Pv = cadd(cmul(Pv, s), Cb[m - 1]);
    cdouble Pd = cscale((double) r, Cb[r]); for (int m = r - 1; m >= 1; m--) Pd = cadd(cmul(Pd, s), cscale((double) m, Cb[m]));
    cdouble Nv = Nb[r - 1]; for (int m = r - 1; m >= 1; m--) Nv = cadd(cmul(Nv, s), Nb[m - 1]);
    double d = cabs(Pv) / dmax(cabs(Pd), 1e-300) / dmax(cabs(cdiv(cmul(cscale(Q->g02, s), Nv), Pv)), 1e-300);
    return TURNF * d / dmax(um * fabs(sin(th)), 1e-300);
}
/* the turn, theta in [ta, tb] (u = u_m (1 - cos th), u - u* = -u* cos^2(th/2), du/u = cot(th/2) dth): to S (toA 0, with the -1
 * of the regularisation) or to A (demodulated); the peak above the unit root at thp, of width dthp (thetasumR) */
static cdouble thetasumR(const par_law *Q, pwork *W, double om, double ct, int sigma, double ta, double tb, cdouble *prevR, int toA,
                         double thp, double dthp)
{
    if (tb <= ta) return DZERO;
    double zm = ct / (2 * sqrt(om)), um = ct / (2 * om), us = ct / om, lam = Q->lam, g02 = Q->g02;
    int r = Q->r, fixed = g02 != 0;
    cdouble *Cb = W->Cb, *Nb = W->Nb, *F = W->F, *K = W->K, *Vv = W->V; double *Uu = W->U, *D2 = W->D2;
    double dsc = 0.05 * dmin(sqrt(ct / Q->mumax), sqrt(Q->Rt));
    cdouble acc = DZERO, R = *prevR; double t0 = ta;
    while (t0 < tb - 1e-15) {
        double h = turnwidth(Q, fabs(cos(t0)), zm * sin(t0), zm, um, dsc);
        if (thp > 0) h = dmin(h, dmax(dthp / PKD, t0 < thp ? (thp - t0) / 2 : t0 - thp));
        if (fixed) {                                  /* (a fixed start: the scale of exp(g0^2 s N/P), turncap) */
            h = dmin(h, dmax(turncap(Q, W, um, zm, sigma, t0), TURNHMIN));
            h = dmin(h, dmax(turncap(Q, W, um, zm, sigma, dmin(t0 + h / 2, tb)), TURNHMIN));
        }
        h = dmax(h, 1e-12); double t1 = dmin(tb, t0 + h);
        double hh = (t1 - t0) / 2, mid = (t0 + t1) / 2;
        double umid = um * (1 - cos(mid)), dmid = -us * sq(sin((M_PI - mid) / 2)), x8 = 0.0, x9 = 0.0;
        for (int g = 0; g < NG; g++) {
            double th = mid + hh * GX[g], u = um * (1 - cos(th)), z = zm * sin(th);
            cdouble E = interpz(Q, z, Cb, Nb);
            cdouble s = CPX(0.0, sigma * u);
            cdouble Pv = Cb[r]; for (int m = r; m >= 1; m--) Pv = cadd(cmul(Pv, s), Cb[m - 1]);
            cdouble iP = cinv(Pv), Rq = csq(iP);
            if (creal(cmul(Rq, conj(R))) < 0) Rq = cneg(Rq);
            R = Rq;
            cdouble v = cmul(E, Rq);
            if (fixed) {
                cdouble Nv = Nb[r - 1]; for (int m = r - 1; m >= 1; m--) Nv = cadd(cmul(Nv, s), Nb[m - 1]);
                cdouble X = cmul(cmul(cscale(g02, s), Nv), iP);
                v = cmul(v, cexp(X));
                if (g == NG / 2 - 1) x8 = sigma * cimag(X); else if (g == NG / 2) x9 = sigma * cimag(X);
            }
            if (sigma < 0) v = conj(v);
            Vv[g] = v; Uu[g] = u; D2[g] = -us * sq(sin((M_PI - th) / 2));
            F[g] = cscale(1 / tan(th / 2), cscale(z, v));
        }
        double dph = fixed ? unalias(Vv[NG / 2 - 1], Vv[NG / 2], x8, x9) / (hh * (GX[NG / 2] - GX[NG / 2 - 1])) : 0.0;
        double th_r = -lam * um * sin(mid) + (isfinite(dph) ? dph : 0.0), aa = th_r * hh;
        if (t0 == 0.0 && !toA) {                      /* (the first panel: (phi - 1) cot(th/2) by the Gauss rule) */
            cdouble t = DZERO;
            for (int g = 0; g < NG; g++) t = cadd(cscale(GW[g], caddr(cmul(cis_(-lam * Uu[g]), F[g]), -1 / tan((mid + hh * GX[g]) / 2))), t);
            acc = cadd(acc, cscale(hh, t));
        } else {
            filonK(K, W->j, aa);
            cdouble t = DZERO;
            for (int g = 0; g < NG; g++) {
                double res = toA ? D2[g] - dmid : Uu[g] - umid;
                t = cadd(cmul(cmul(cscale(GW[g], K[g]), cis_(-lam * res - th_r * hh * GX[g])), F[g]), t);
            }
            if (toA) acc = cadd(acc, cscale(hh, cmul(cis_(-lam * dmid), t)));
            else acc = caddr(cadd(acc, cscale(hh, cmul(cis_(-lam * umid), t))), -2 * log(sin(t1 / 2) / sin(t0 / 2)));
        }
        t0 = t1;
    }
    *prevR = R;
    return acc;
}
/* the two halves of the turn on mirrored panels: theta = pi/2 - delta to S (from thc), pi/2 + delta to A (to pi - thc), delta in
 * [0, pi/2 - thc].  The nodes pi/2 -+ delta share z = z_m cos(delta), so the data are interpolated once for both halves; the
 * panels are made outward from delta = 0 by the rule of thetasumR.  Into *aS, *aA the halves, *Rh the branch of P^{-1/2} at
 * pi/2 from the S side, *prevR that at pi - thc (thetasum2) */
static void thetasum2(const par_law *Q, pwork *W, double om, double ct, int sigma, double thc, cdouble *prevR, double thp, double dthp,
                      cdouble *aS, cdouble *aA, cdouble *Rh)
{
    double dc = M_PI / 2 - thc;
    if (dc <= 0) { *aS = DZERO; *aA = DZERO; *Rh = *prevR; return; }
    double zm = ct / (2 * sqrt(om)), um = ct / (2 * om), us = ct / om, lam = Q->lam, g02 = Q->g02;
    int r = Q->r, rr = Q->rr, fixed = g02 != 0;
    cdouble *F = W->F, *K = W->K, *Vv = W->V; double *Uu = W->U, *D2 = W->D2;
    double dsc = 0.05 * dmin(sqrt(ct / Q->mumax), sqrt(Q->Rt));
    double dp = thp > 0 ? fabs(thp - M_PI / 2) : -1.0;
    dbuf *ed = &W->ted; ed->n = 0; dpush(ed, 0.0);
    double d0 = 0.0;
    while (d0 < dc - 1e-15) {
        double h = turnwidth(Q, sin(d0), zm * cos(d0), zm, um, dsc);
        if (dp > 0) h = dmin(h, dmax(dthp / PKD, d0 < dp ? (dp - d0) / 2 : d0 - dp));
        if (fixed) {                                  /* (a fixed start: the scale of exp(g0^2 s N/P) on both halves, turncap) */
            double dd[2] = {d0, dmin(d0 + h / 2, dc)};
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
                h = dmin(h, dmax(turncap(Q, W, um, zm, sigma, j == 0 ? M_PI / 2 - dd[i] : M_PI / 2 + dd[i]), TURNHMIN));
        }
        h = dmax(h, 1e-12); double d1 = dmin(dc, d0 + h); dpush(ed, d1); d0 = d1;
    }
    int npn = ed->n - 1;
    if (W->tcap < NG * npn) {                         /* (the buffers grow, by doubling) */
        int n = imax(2 * W->tcap, NG * npn);
        free(W->tE); free(W->tC); free(W->tN);
        W->tE = calloc(n, sizeof(cdouble)); W->tC = calloc((size_t) (r + 1) * n, sizeof(cdouble)); W->tN = calloc((size_t) rr * n, sizeof(cdouble));
        W->tcap = n;
    }
    cdouble *tE = W->tE, *tC = W->tC, *tN = W->tN;
    for (int k = 0; k < npn; k++) {                   /* (the data at the nodes, interpolated once) */
        double hh = (ed->v[k + 1] - ed->v[k]) / 2, md = (ed->v[k] + ed->v[k + 1]) / 2;
        for (int g = 0; g < NG; g++) {
            double z = zm * cos(md + hh * GX[g]); int i = NG * k + g;
            tE[i] = cscale(z, interpz(Q, z, tC + (size_t) (r + 1) * i, tN + (size_t) rr * i));
        }
    }
    cdouble accS = DZERO, accA = DZERO, R = *prevR, Rs = R;
    for (int half = 0; half < 2; half++) {            /* S: panels from thc up to pi/2; A: from pi/2 out to pi - thc */
        int toA = half == 1;
        for (int kk = 0; kk < npn; kk++) {
            int k = toA ? kk : npn - 1 - kk;
            double hh = (ed->v[k + 1] - ed->v[k]) / 2, md = (ed->v[k] + ed->v[k + 1]) / 2;
            double mid = toA ? M_PI / 2 + md : M_PI / 2 - md, t0 = mid - hh, t1 = mid + hh;
            double umid = um * (1 - cos(mid)), dmid = -us * sq(sin((M_PI - mid) / 2)), x8 = 0.0, x9 = 0.0;
            for (int g = 0; g < NG; g++) {
                double th = mid + hh * GX[g]; int i = NG * k + (toA ? g : NG - 1 - g);   /* (the node of delta = |th - pi/2|) */
                double u = um * (1 - cos(th));
                cdouble s = CPX(0.0, sigma * u);
                const cdouble *Ci = tC + (size_t) (r + 1) * i;
                cdouble Pv = Ci[r]; for (int m = r; m >= 1; m--) Pv = cadd(cmul(Pv, s), Ci[m - 1]);
                cdouble iP = cinv(Pv), Rq = csq(iP);
                if (creal(cmul(Rq, conj(R))) < 0) Rq = cneg(Rq);
                R = Rq;
                cdouble v = cmul(tE[i], Rq);
                if (fixed) {
                    const cdouble *Ni = tN + (size_t) rr * i;
                    cdouble Nv = Ni[r - 1]; for (int m = r - 1; m >= 1; m--) Nv = cadd(cmul(Nv, s), Ni[m - 1]);
                    cdouble X = cmul(cmul(cscale(g02, s), Nv), iP);
                    v = cmul(v, cexp(X));
                    if (g == NG / 2 - 1) x8 = sigma * cimag(X); else if (g == NG / 2) x9 = sigma * cimag(X);
                }
                if (sigma < 0) v = conj(v);
                Vv[g] = v; Uu[g] = u; D2[g] = -us * sq(sin((M_PI - th) / 2));
                F[g] = cscale(1 / tan(th / 2), v);          /* (tE holds E z) */
            }
            double dph = fixed ? unalias(Vv[NG / 2 - 1], Vv[NG / 2], x8, x9) / (hh * (GX[NG / 2] - GX[NG / 2 - 1])) : 0.0;
            double th_r = -lam * um * sin(mid) + (isfinite(dph) ? dph : 0.0), aa = th_r * hh;
            if (!toA && t0 <= 1e-15) {                /* (the first panel at th = 0: (phi - 1) cot(th/2) by the Gauss rule) */
                cdouble t = DZERO;
                for (int g = 0; g < NG; g++) t = cadd(cscale(GW[g], caddr(cmul(cis_(-lam * Uu[g]), F[g]), -1 / tan((mid + hh * GX[g]) / 2))), t);
                accS = cadd(accS, cscale(hh, t));
            } else {
                filonK(K, W->j, aa);
                cdouble t = DZERO;
                for (int g = 0; g < NG; g++) {
                    double res = toA ? D2[g] - dmid : Uu[g] - umid;
                    t = cadd(cmul(cmul(cscale(GW[g], K[g]), cis_(-lam * res - th_r * hh * GX[g])), F[g]), t);
                }
                if (toA) accA = cadd(accA, cscale(hh, cmul(cis_(-lam * dmid), t)));
                else accS = caddr(cadd(accS, cscale(hh, cmul(cis_(-lam * umid), t))), -2 * log(sin(t1 / 2) / sin(dmax(t0, 1e-300) / 2)));
            }
        }
        if (!toA) Rs = R;
    }
    *aS = accS; *aA = accA; *Rh = Rs; *prevR = R;
}
/* the integrand of the ray at depth s without the factor exp(-i lam u_m) exp(-lam s): psi(u_m - i s, z(s))/(u_m - i s), the
 * branch of P^{-1/2} continued from *prevR (updated), whether z(s) lies beyond the grid (*out: psi = 0 there), the ratio
 * |P(sc)| / max(1, |sc|^r |P_r|) (small where a zero of P is near relative to |sc|) and |P/P'| (about the distance of the
 * nearest zero from sc) (rayval) */
static cdouble rayval(const par_law *Q, pwork *W, double s, double um, double zm2, double om, int sigma, cdouble *prevR, int *out, double *rel, double *dz)
{
    int r = Q->r; double g02 = Q->g02; cdouble *Cb = W->Cb, *Nb = W->Nb;
    double z = sqrt(zm2 + om * s * s);
    cdouble E = interpz(Q, z, Cb, Nb);
    if (creal(E) == 0 && cimag(E) == 0) { *out = 1; *rel = INFINITY; *dz = INFINITY; return DZERO; }
    *out = 0;
    cdouble sc = sigma > 0 ? CPX(s, um) : CPX(s, -um);   /* (i u, or its conjugate where the data are conjugated: sigma < 0) */
    cdouble Pv = Cb[r]; for (int m = r; m >= 1; m--) Pv = cadd(cmul(Pv, sc), Cb[m - 1]);
    cdouble Pd = cscale((double) r, Cb[r]); for (int m = r - 1; m >= 1; m--) Pd = cadd(cmul(Pd, sc), cscale((double) m, Cb[m]));   /* (P') */
    cdouble iP = cinv(Pv), Rq = csq(iP);
    if (creal(cmul(Rq, conj(*prevR))) < 0) Rq = cneg(Rq);
    cdouble v = cmul(cscale(z, E), Rq);
    *rel = cabs(Pv) / dmax(1.0, pow(cabs(sc), r) * cabs(Cb[r]));
    *dz = cabs(Pv) / dmax(cabs(Pd), 1e-300);
    if (g02 != 0) {
        cdouble Nv = Nb[r - 1]; for (int m = r - 1; m >= 1; m--) Nv = cadd(cmul(Nv, sc), Nb[m - 1]);
        cdouble X = cmul(cmul(cscale(g02, sc), Nv), iP);
        v = cmul(v, cexp(X));
        *dz /= 1 + cabs(X);                          /* (exp(X) changes on the scale |P/P'|/(1 + |X|) near a zero of P: rayE) */
    }
    if (sigma < 0) v = conj(v);
    *prevR = Rq;
    return cdiv(v, CPX(um, -s));
}
/* the ray: Et with E = e^{-i lam u_m} Et, Et = -i int_0^inf e^{-lam s} psi(u_m - i s) ds/(u_m - i s); sigma the sign of w on the
 * ray (-sg), prevR the branch of P^{-1/2} at the turn.  Gauss-Laguerre (32 points) where lam u_m >= LAGMIN, no zero of P comes
 * near (the ratio of rayval above RAYTAU), the integrand falls by less than RAYFALL a unit of lam s from the first node to the
 * fourth (the rule assumes it smooth on the scale 1/lam) and, with a fixed start, lam |P/P'|/(1 + |g0^2 s N/P|) >= RAYLAGM at
 * the nodes x <= 40; else panels of 16 Gauss-Legendre points from width min(u_m/4, 2/lam), doubling but at most 3 |P/P'| (with
 * a fixed start divided by 1 + |g0^2 s N/P| and at most RAYHF/lam), to where the integrand is below 1e-17 of its largest.
 * A fixed start turns the integrand and makes it fall like e^{-b s^2}: Laguerre's rule is then taken only where the integrand's
 * last two Laguerre coefficients say that it converged (RAYLTOL), and a panel over which the log of the integrand changes by
 * more than RAYVAR is taken again, narrower (rayE) */
static cdouble rayE(const par_law *Q, pwork *W, double om, double ct, int sigma, cdouble prevR)
{
    double lam = Q->lam, um = ct / (2 * om), zm2 = ct * ct / (4 * om), rel, dz;
    cdouble acc = DZERO, R = prevR, c1 = DZERO, c2 = DZERO; int out, fixed = Q->g02 != 0;
    if (lam * um >= LAGMIN) {
        int near_ = 0; double v1 = 0.0;
        for (int k = 0; k < 32; k++) {
            double s = GLX[k] / lam;
            cdouble v = rayval(Q, W, s, um, zm2, om, sigma, &R, &out, &rel, &dz);
            if (out) break;
            if (rel < RAYTAU) { near_ = 1; break; }
            if (Q->g02 != 0 && GLX[k] <= 40 && lam * dz < RAYLAGM) { near_ = 1; break; }
            if (k == 0) v1 = cabs(v);
            if (k == 3 && cabs(v) < pow(RAYFALL, GLX[3] - GLX[0]) * v1) { near_ = 1; break; }
            if (fixed) { c1 = cadd(c1, cscale(GLT[k][0], v)); c2 = cadd(c2, cscale(GLT[k][1], v)); }
            acc = cadd(acc, cscale(GLW[k], v));
        }
        if (!near_ && !(dmax(cabs(c1), cabs(c2)) > RAYLTOL * v1)) return cdivr(CPX(cimag(acc), -creal(acc)), lam);
        acc = DZERO; R = prevR;
    }
    double a = 0.0, h = dmin(um / 4, 2 / lam), gmax = 0.0, smax = 40 / lam, hmax = Q->g02 != 0 ? RAYHF / lam : INFINITY;
    while (a < smax) {
        cdouble pan = DZERO, Ra = R, vo = DZERO; double pm = 0.0, dmn = INFINITY, so = 0.0, rate = 0.0; out = 0;
        for (int g = 0; g < NG; g++) {
            double s = a + h / 2 * (1 + GX[g]);
            cdouble v = rayval(Q, W, s, um, zm2, om, sigma, &R, &out, &rel, &dz);
            if (out) break;
            cdouble t = cscale(exp(-lam * s), v);
            pan = cadd(cscale(GW[g], t), pan); pm = dmax(pm, cabs(t)); dmn = dmin(dmn, dz);
            if (fixed) {
                if (g > 0 && (creal(t) != 0 || cimag(t) != 0) && (creal(vo) != 0 || cimag(vo) != 0)) rate = upnan(rate, cabs(clog(cdiv(t, vo))) / (s - so));
                vo = t; so = s;
            }
        }
        if (fixed && rate * h > RAYVAR && isfinite(rate) && pm > dmax(1e-17 * gmax, RAYMIN) && h > 1e-6 / lam) {      /* (the panel again, narrower) */
            h = dmax(dmin(h / 2, 0.8 * RAYVAR / rate), h / 16); hmax = h; R = Ra;
            continue;
        }
        acc = cadd(acc, cscale(h / 2, pan)); gmax = dmax(gmax, pm);
        if (out || pm < 1e-17 * gmax) break;
        a += h; h = dmin(dmin(2 * h, dmax(3 * dmn, 0.05)), hmax);
    }
    return CPX(cimag(acc), -creal(acc));
}
/* the branch of P^{-1/2} at (u*, t = 0) on (ii) and (iii): the product of the principal roots (r0 of psid_ray) */
static cdouble r0of(const par_law *Q, double sig, double u0)
{
    cdouble p = DONE;
    for (int k = 0; k < Q->r; k++) p = cmul(p, cinv(csq(csub(DONE, cmul(CPX(0.0, sig * u0), Q->mu0[k])))));
    return p;
}
/* the constant K of the peak above the unit root on the monotone side and stretch (iii), u_c = (c0 - K)/(sg om): K = c (cpk)
 * for least squares detrending; with GLS detrending it is not c and is read from the data, K = Re(i sg z^2 mu_1(z_c)) at the
 * peak itself (peakroots), by a few steps of the fixed point from K = c (peakK) */
static double peakK(const par_law *Q, double om, int sg, double a)
{
    double K = Q->cpk;
    if (!(Q->pkok && !isnan(Q->gls))) return K;
    const double *edges = Q->edges; int np = Q->ne - 1;
    for (int it = 0; it < 6; it++) {
        double uc = (Q->c0 - K) / (sg * om), z2 = om * uc * uc + a * uc;
        if (!(uc > 0 && z2 > 0)) return K;
        double z = sqrt(z2);
        if (!(z < edges[Q->ne - 1])) return K;
        int p = iclamp(ssl(edges, Q->ne, z), 1, np);
        if (!Q->pkok[p - 1]) return K;
        int j0 = NG * (p - 1); double lo = edges[p - 1], hi = edges[p], x = (z - (lo + hi) / 2) / ((hi - lo) / 2), den = 0.0;
        cdouble y = DZERO;
        for (int h = 0; h < NG; h++) {
            double dd = x - GX[h];
            if (dd == 0) { y = Q->pkY[j0 + h]; den = 1.0; break; }
            double w = BARYG[h] / dd; den += w; y = cadd(y, cscale(w, Q->pkY[j0 + h]));
        }
        double Kn = -sg * cimag(y) / den;           /* (Re(i sg y / den)) */
        if (!(Kn > 0)) return K;
        if (fabs(Kn - K) <= 1e-12 * K) return Kn;
        K = Kn;
    }
    return K;
}
/* the scale of the peak above the unit root with a fixed start: its noncentral factor exp(g0^2 s N/P) has an essential
 * singularity at the zero of P that makes the peak 1 + |g0^2 s N/P| times narrower at its centre; 1 without a fixed start;
 * s = i sg u_c (the monotone side and stretch (iii)) (pkscale) */
static double pkscale(const par_law *Q, pwork *W, double z, double uc, int sg)
{
    if (Q->g02 == 0) return 1.0;
    int r = Q->r; cdouble *Cb = W->Cb, *Nb = W->Nb;
    cdouble E = interpz(Q, z, Cb, Nb);
    if (creal(E) == 0 && cimag(E) == 0) return 1.0;
    cdouble s = CPX(0.0, sg * uc);
    cdouble Pv = Cb[r]; for (int m = r; m >= 1; m--) Pv = cadd(cmul(Pv, s), Cb[m - 1]);
    cdouble Nv = Nb[r - 1]; for (int m = r - 1; m >= 1; m--) Nv = cadd(cmul(Nv, s), Nb[m - 1]);
    return 1 + cabs(cdiv(cmul(cscale(Q->g02, s), Nv), Pv));
}
/* Psi = S + e^{-i lam u*} A on the side where the parabola turns (ct = sg c0 > 0), by the split at the turn closed by the ray
 * (split 1: below the break of the table; the leaf that ends at the break asks for it there): (S, A); else (Psi, 0) (psid_ray) */
static void psid_ray(const par_law *Q, double L, int sg, pwork *W, int split, cdouble *So, cdouble *Ao)
{
    double om = exp(L), ct = sg * Q->c0, lam = Q->lam; const double *edges = Q->edges; int np = Q->ne - 1;
    double zm = ct / (2 * sqrt(om)), us = ct / om, um = us / 2;
    int pc = 0;
    while (pc < np && edges[pc + 1] <= 0.7 * zm) pc++;
    /* the first panel [0, e] on each stretch, with the radius of the turning stretches: near z = 0, u = z^2/ct on (i) and
     * |u - u*| = z^2/ct on (ii), (iii), so that a zero of P (|u| about 1/mumax) lies at |z| about sqrt(ct/mumax) */
    int pf = 0;
    double Rft = dmin(0.9 * sqrt(Q->Rt), sqrt(ct / Q->mumax));
    if (TFP) {
        for (int p = 2; p <= np; p++) {
            double e = edges[p];
            if (!(e < 1 && e <= FPF * Rft && e <= TFPZ * zm && Q->nul * e * e / ct <= TFPH)) break;
            if (Q->fslot[p - 1] > 0) pf = p;
        }
    }
    int j0f = pf > 0 ? NG * (Q->fslot[pf - 1] - 1) : 0; double ef = pf > 0 ? edges[pf] : 0.0;
    double zc = pc > 0 ? edges[pc] : 0.0;
    /* without a first panel (no interpolated stretch: a fixed start with |c g0| >= 25) the panels below z_s = ZSF R are not
     * summed but their integral extrapolated from the octave above, as in psid; far inside |z| = z_m (the branch point of u(z)
     * on all three stretches) with a slow phase there, and not above the unit root (the peak may lie there) */
    int ext = 0, pst = 1, gs = Q->gsub;
    if (pf == 0 && Q->cpk == 0) {
        double zs = ZSF * Rft;
        while (pst + 2 * gs <= imin(pc, Q->kfin) && edges[pst + 2 * gs - 1] <= zs && edges[pst + 2 * gs - 1] < 1 && edges[pst + 2 * gs - 1] <= 0.02 * zm &&
               lam * sq(edges[pst + 2 * gs - 1]) / ct <= TFPH) pst += gs;
        ext = pst >= 2;
    }
    double eref = edges[pst + gs - 1];
    /* above the unit root with c0 > c > 0 (sg = 1) the peak at u_c = (c0 - c)/om, of width 2 t* / |c - c0| in u, lies below u*: on
     * (i) (u_c < u_m), the turn or (ii); there z_c^2 = ct u_c - om u_c^2 and |dz/du| = |ct - 2 om u_c|/(2 z_c), in the turn
     * cos th_c = 1 - u_c/u_m and dth = du/(u_m sin th_c); to the grid's stretch and to the turn both (its tails reach across z_c) */
    double z1 = -1.0, dz1 = 0.0, z2 = -1.0, dz2 = 0.0, thp = -1.0, dthp = 0.0;
    if (Q->cpk > 0) {
        double upk = (Q->c0 - Q->cpk) / (sg * om);
        if (0 < upk && upk < us) {
            double dup = 2 * Q->Rt / fabs(Q->cpk - Q->c0), zpk = sqrt(dmax(ct * upk - om * upk * upk, 0.0));
            double dzp = dup * fabs(ct - 2 * om * upk) / (2 * dmax(zpk, 1e-300));
            if (upk < um) { z1 = zpk; dz1 = dzp; } else { z2 = zpk; dz2 = dzp; }
            thp = acos(dclamp(1 - upk / um, -1.0, 1.0)); dthp = dup / (um * dmax(sin(thp), 1e-300));
        }
    }
    cdouble S = CPX(log(um), 0.0), A = DZERO, prevR = DONE, te = DZERO, e1, t1, t2, Rh, Et = DZERO;
    int p1 = ext ? pst : 1;
    if (0 < pf && pf <= pc && !(z1 > 0 && z1 < 2 * ef)) {
        S = cadd(S, pansumR(Q, W, Q->fz, Q->fE, Q->fC, Q->fN, j0f, 0.0, ef, ct, om, -sg, &prevR, 1, 0, 0, NULL)); p1 = pf + 1;
    }
    for (int p = p1; p <= pc; p++) {                  /* (i), to S */
        if (ext && p < pst + gs) { t1 = pansumR(Q, W, Q->z, Q->E, Q->C, Q->N, NG * (p - 1), edges[p - 1], edges[p], ct, om, -sg, &prevR, 1, 1, (p - pst) * NG, &e1); te = cadd(te, e1); }
        else t1 = turnpanelR(Q, W, p, ct, om, -sg, &prevR, 1, z1, dz1);
        S = cadd(S, t1);
    }
    if (ext) S = cadd(S, cscale(eref / 4, te));
    double thc = asin(dmin(1.0, zc / zm));
    if (zm <= edges[Q->ne - 1]) {                     /* the turn: to pi/2 to S, the ray, beyond pi/2 to A (the halves together) */
        thetasum2(Q, W, om, ct, -sg, thc, &prevR, thp, dthp, &t1, &t2, &Rh); S = cadd(S, t1); A = cadd(A, t2);
        if (split) Et = rayE(Q, W, om, ct, -sg, Rh);
    } else {                                          /* (beyond the grid phi = 0: the ray is zero) */
        double thz = asin(edges[Q->ne - 1] / zm);
        S = cadd(S, thetasumR(Q, W, om, ct, -sg, thc, thz, &prevR, 0, thp, dthp));
        S = caddr(S, -2 * log(sin(M_PI / 4) / sin(thz / 2)));
        A = cadd(A, thetasumR(Q, W, om, ct, -sg, M_PI - thz, M_PI - thc, &prevR, 1, thp, dthp));
    }
    prevR = r0of(Q, -sg, us); p1 = ext ? pst : 1;
    if (0 < pf && pf <= pc && !(z2 > 0 && z2 < 2 * ef)) {
        A = cadd(A, pansumR(Q, W, Q->fz, Q->fE, Q->fC, Q->fN, j0f, 0.0, ef, ct, om, -sg, &prevR, 2, 0, 0, NULL)); p1 = pf + 1;
    }
    te = DZERO;
    for (int p = p1; p <= pc; p++) {                  /* (ii), to A */
        if (ext && p < pst + gs) { t1 = pansumR(Q, W, Q->z, Q->E, Q->C, Q->N, NG * (p - 1), edges[p - 1], edges[p], ct, om, -sg, &prevR, 2, 1, (p - pst) * NG, &e1); te = cadd(te, e1); }
        else t1 = turnpanelR(Q, W, p, ct, om, -sg, &prevR, 2, z2, dz2);
        A = cadd(A, t1);
    }
    if (ext) A = cadd(A, cscale(eref / 4, te));
    double zcp = -1.0, dzc = 0.0;                     /* (iii), to A, with the peak above the unit root */
    if (Q->cpk > 0) {
        double K = peakK(Q, om, sg, -ct);            /* (stretch (iii) has the monotone side's orientation: K as there) */
        double uc = (Q->c0 - K) / (sg * om);
        if (uc > us) { zcp = sqrt(om * uc * uc - ct * uc); double Rr = 2 * om * uc - ct; dzc = 2 * Q->Rt / fabs(K - Q->c0) * Rr / (2 * zcp) / pkscale(Q, W, zcp, uc, sg); }
    }
    prevR = r0of(Q, sg, us); p1 = ext ? pst : 1;
    if (pf > 0 && !(zcp > 0 && zcp < 2 * ef)) {
        A = cadd(A, pansumR(Q, W, Q->fz, Q->fE, Q->fC, Q->fN, j0f, 0.0, ef, ct, om, sg, &prevR, 3, 0, 0, NULL)); p1 = pf + 1;
    }
    te = DZERO;
    for (int p = p1; p <= np; p++) {                  /* (iii), to A */
        if (ext && p < pst + gs) { t1 = pansumR(Q, W, Q->z, Q->E, Q->C, Q->N, NG * (p - 1), edges[p - 1], edges[p], ct, om, sg, &prevR, 3, 1, (p - pst) * NG, &e1); te = cadd(te, e1); }
        else t1 = turnpanelR(Q, W, p, ct, om, sg, &prevR, 3, zcp, dzc);
        A = cadd(A, t1);
    }
    if (ext) A = cadd(A, cscale(eref / 4, te));
    if (!split) { *So = cadd(S, cmul(cis_(-lam * us), A)); *Ao = DZERO; return; }   /* (at and above the break: Psi, 0) */
    *So = cadd(S, cmul(cis_(-lam * um), Et)); *Ao = csub(A, cmul(cis_(lam * um), Et));
}
/* is a zero of P near the ray at L (|P(sc)| < BRK_TAU max(1, |sc|^r |P_r|) where the integrand is above 1e-17)? (raynear) */
static int raynear(const par_law *Q, double L, int sg, pwork *W)
{
    double om = exp(L), ct = sg * Q->c0, um = ct / (2 * om), zm2 = ct * ct / (4 * om), lam = Q->lam; int r = Q->r;
    if (sqrt(zm2) > Q->edges[Q->ne - 1]) return 0;
    cdouble *Cb = W->Cb, *Nb = W->Nb;
    if (Q->g02 != 0 && r > 0) {
        /* (a fixed start: exp(g0^2 s N/P) has an essential singularity at a zero of P, which revives the integrand far beyond
         * where |E z| e^{-lam s} is negligible (E carries the start's exp(g0^2 cf), at times e^-80) and as far as the Laguerre
         * rule reaches (x_32/lam = 110/lam): so the whole reach is scanned for a zero of P near the ray and for the integrand
         * growing above its value at the turn and above one: only its size costs digits.  A zero counts where the integrand,
         * with the start's factor at its largest in any direction, is above 1e-17) */
        double lv0 = 0.0;
        for (int k = 0; k <= 180; k++) {
            double s = 120 / lam * k / 180, z = sqrt(zm2 + om * s * s);
            cdouble E = interpz(Q, z, Cb, Nb);
            if (creal(E) == 0 && cimag(E) == 0) return 0;
            cdouble sc = sg < 0 ? CPX(s, um) : CPX(s, -um);
            cdouble Pv = Cb[r]; for (int m = r; m >= 1; m--) Pv = cadd(cmul(Pv, sc), Cb[m - 1]);
            cdouble Nv = Nb[r - 1]; for (int m = r - 1; m >= 1; m--) Nv = cadd(cmul(Nv, sc), Nb[m - 1]);
            cdouble fx = cscale(Q->g02, cdiv(cmul(sc, Nv), Pv));
            double l0 = log(cabs(cscale(z, E))) - log(cabs(Pv)) / 2 - lam * s, lv = l0 + creal(fx);
            if (cabs(Pv) < BRK_TAU * dmax(1.0, pow(cabs(sc), r) * cabs(Cb[r])) && l0 + cabs(fx) > -39) return 1;
            if (k == 0) lv0 = lv;
            if (lv > dmax(lv0, 0.0) + RAYGROW) return 1;
        }
        return 0;
    }
    for (int k = 0; k <= 60; k++) {
        double s = 40 / lam * k / 60, z = sqrt(zm2 + om * s * s);
        cdouble E = interpz(Q, z, Cb, Nb);
        if ((creal(E) == 0 && cimag(E) == 0) || cabs(cscale(z, E)) * exp(-lam * s) < 1e-17) return 0;
        cdouble sc = sg < 0 ? CPX(s, um) : CPX(s, -um);
        cdouble Pv = Cb[r]; for (int m = r; m >= 1; m--) Pv = cadd(cmul(Pv, sc), Cb[m - 1]);
        if (cabs(Pv) < BRK_TAU * dmax(1.0, pow(cabs(sc), r) * cabs(Cb[r]))) return 1;
    }
    return 0;
}
/* the break L_b of the turning side's table: the ray split below, none above.  At most log(lam ct/THB), and BRK_DELTA below the
 * first L, in steps of 0.1 upward from lam u* = 400, at which a zero of P comes near the ray; on the grid of the map (turnbreak) */
static double turnbreak(const par_law *Q, int sg)
{
    double ct = sg * Q->c0, lc = Q->lam * ct; pwork *W = pwork_new(Q);
    double Lhi = log(lc / THB), L = log(lc / 400), Lb = Lhi;
    while (L < Lhi) {
        if (raynear(Q, L, sg, W)) { Lb = L - BRK_DELTA; break; }
        L += 0.1;
    }
    pwork_free(W);
    return LG0 + floor((Lb - LG0) / WF) * WF;
}
/* (Psi, dPsi/dL) at om = sg e^L (the monotone parabola, sg c0 <= 0); on the turning side (S, A) by psid_ray, split below the
 * break of the side's table (made by tabof before: par_psid; the table itself calls psid_ray through leafval) (psid) */
static void psid(const par_law *Q, double L, int sg, pwork *W, cdouble *psio, cdouble *dpsio)
{
    double om = exp(L), a = -sg * Q->c0;
    if (a < 0) { const par_tab *T = Q->tabs[sg > 0 ? 0 : 1]; psid_ray(Q, L, sg, W, T ? L < T->lb : 1, psio, dpsio); return; }
    const double *edges = Q->edges; int np = Q->ne - 1, gs = Q->gsub;
    double Rf = radius(Q, om, a);
    int pf = 0, nofp = Q->g02 != 0 && Q->cpk > 0;      /* (a fixed start above the unit root: neither the first panel nor the
                                                          extrapolation near z = 0, the grid's panels summed to its first edge) */
    for (int p = 2; p <= np; p++) {
        if (nofp) break;
        double e = edges[p];
        if (!(e < 1 && e <= Q->zm && e <= FPF * Rf)) break;
        if (!(Q->fslot[p - 1] > 0)) continue;
        double um, gm, x1, x2; umap0(e / 2, a, om, &um, &gm, &x1, &x2);
        if (!(Q->nul * um * gm / (e / 2) * e / 2 <= 8)) break;
        pf = p;
    }
    int ext = 0, pstart = pf > 0 ? pf + 1 : 1;
    if (pf == 0) {
        double zs = nofp ? 0.0 : ZSF * Rf;
        /* (a fixed start: also within the scale of its noncentral factor, exp(-i kappa g0^2 u) exp(g0^2 s N/P), about exp(i nu u)
         * near u = 0 with nu <= kappa g0^2 + g0^2 |N_1| (lam - 1/2 = kappa g0^2), which the radius from the roots mu_k does not
         * see: from |c g0| = 80 nu is 60 to 250 times mumax, and the fit of the octave was off by up to 2.5e-7) */
        if (Q->g02 != 0) {
            double nu = (Q->lam - 0.5) + Q->g02 * cabs(Q->N[0]);
            if (nu > Q->mumax) zs = dmin(zs, ZSF * sqrt(om / (nu * nu) + a / nu));
        }
        pstart = 1;
        while (pstart + 2 * gs <= imin(np, Q->kfin) && edges[pstart + 2 * gs - 1] <= zs && edges[pstart + 2 * gs - 1] < 1) pstart += gs;
        ext = pstart >= 2;
    }
    double eref = edges[pstart + gs - 1];
    double zc = -1.0, dzc = 0.0;
    if (Q->cpk > 0) {
        double K = peakK(Q, om, sg, a);
        double uc = (Q->c0 - K) / (sg * om);
        if (uc > 0) { zc = sqrt(om * uc * uc + a * uc); dzc = 2 * Q->Rt / fabs(K - Q->c0) * (2 * om * uc + a) / (2 * zc) / pkscale(Q, W, zc, uc, sg); }
    }
    int fpk = Q->g02 != 0;                            /* (a fixed start: the peak split whatever its width) */
    cdouble psi = DZERO, dpsi = DZERO, te = DZERO, ted = DZERO, prevR = DONE, t1, t2, e1, e2;
    if (pf > 0) {
        int k = Q->fslot[pf - 1];
        t1 = pansum(Q, W, Q->fz, Q->fE, Q->fC, Q->fN, NG * (k - 1), 0.0, edges[pf], a, om, sg, &prevR, 0, 0, 0, &t2, NULL, NULL);
        psi = cadd(psi, t1); dpsi = cadd(dpsi, t2);
    }
    for (int p = pstart; p <= np; p++) {
        double lo = edges[p - 1], hi = edges[p];
        int inref = ext && p < pstart + gs;
        double dist = zc < lo ? lo - zc : zc > hi ? zc - hi : 0.0;
        double hh = (hi - lo) / 2, rt = sqrt(a * a + om * (lo + hi) * (lo + hi));
        int bigres = a > 0 && Q->lam * 2 * a * a / (rt * rt * rt) * hh * hh / 2 > RESMAX;
        int peak = zc > 0 && dist < PKW2 * (hi - lo) && (dzc < (hi - lo) / PKW1 || fpk || (dzc < (hi - lo) / PKWM && Q->pkok && Q->pkok[p - 1]));
        if (!inref && (peak || bigres)) {
            t1 = pansplit(Q, W, p, peak ? zc : -1.0, dzc, a, om, sg, &prevR, 0, &t2);
            psi = cadd(psi, t1); dpsi = cadd(dpsi, t2);
            continue;
        }
        t1 = pansum(Q, W, Q->z, Q->E, Q->C, Q->N, NG * (p - 1), lo, hi, a, om, sg, &prevR, inref, (p - pstart) * NG, 0, &t2, &e1, &e2);
        psi = cadd(psi, t1); dpsi = cadd(dpsi, t2); te = cadd(te, e1); ted = cadd(ted, e2);
    }
    if (ext) { psi = cadd(psi, cscale(eref / 4, te)); dpsi = cadd(dpsi, cscale(eref / 4, ted)); }
    double u1, g1, du1, dg1; umap0(1.0, a, om, &u1, &g1, &du1, &dg1);
    *psio = caddr(psi, log(u1)); *dpsio = caddr(dpsi, du1 / u1);
}
static par_tab *tabof(par_law *Q, int sg);
void par_psid(par_law *Q, double L, int sg, cdouble *v, cdouble *d)
{
    if (-sg * Q->c0 < 0) tabof(Q, sg);               /* (the turning side: its break) */
    pwork *W = pwork_new(Q); psid(Q, L, sg, W, v, d); pwork_free(W);
}
double par_break(par_law *Q, int sg) { return tabof(Q, sg)->lb; }

/* ------------------------------------------------------------------ sixteen arguments at once ---------------------- */
/* (src/DFPar_batch.jl; the panels in dfl_par_batch.c)  A batch shares the first panel [0, e] of its smallest L and the nodes of
 * the grid; psid takes over on the side on which the parabola turns, above the unit root (the peak), and where no first panel
 * applies (L far down) */
#define SPANL 6.0                    /* the range of L in a batch at most */
#define BATCHTHR 24                  /* the batches (20 us each) from which the threads are worth waking */
/* a panel's nodes after a cut into m pieces */
typedef struct splitd { int p, m; double *z; cdouble *E, *C, *N; struct splitd *next; } splitd;
/* the grid's data for one side sg: E and the coefficients of P in u ((i sg)^m C_m, conjugated for sg < 0), of s N(s) times i sg
 * over u with a fixed start, node after node; the same on the rules on [0, e]; the panels' integral of 1/z by the Gauss rule */
struct par_bdata { int sg; cdouble *E, *C, *N, *fE, *fC, *fN; double *lp, *lf; splitd *sp; };
static dfl_lock_t SPLOCK = DFL_LOCK_INIT;
static void bdata_free(par_bdata *B)
{
    if (!B) return;
    free(B->E); free(B->C); free(B->N); free(B->fE); free(B->fC); free(B->fN); free(B->lp); free(B->lf);
    for (splitd *s = B->sp; s;) { splitd *t = s->next; free(s->z); free(s->E); free(s->C); free(s->N); free(s); s = t; }
    free(B);
}
static cdouble *bcol(const cdouble *A, int m, int n, int sg, int pw)     /* (i^(pw + row) A, A conjugated for sg < 0) */
{
    cdouble *R = malloc(((size_t) m * n + 1) * sizeof(cdouble)); if (!R) return NULL;
    for (int j = 0; j < n; j++) for (int q = 0; q < m; q++) {
        cdouble v = A[(size_t) m * j + q]; if (sg < 0) v = conj(v);
        int e = (pw + q) & 3; R[(size_t) m * j + q] = e == 0 ? v : e == 1 ? cI(v) : e == 2 ? cneg(v) : cneg(cI(v));
    }
    return R;
}
static par_bdata *bdata(const par_law *Q, int sg)
{
    par_bdata *B = calloc(1, sizeof *B); if (!B) return NULL;
    int np = Q->ne - 1, nf = Q->nf, r = Q->r, rr = Q->rr;
    B->sg = sg; B->E = bcol(Q->E, 1, Q->nz, sg, 0); B->C = bcol(Q->C, r + 1, Q->nz, sg, 0); B->N = bcol(Q->N, rr, Q->nz, sg, 1);
    B->fE = bcol(Q->fE, 1, NG * nf, sg, 0); B->fC = bcol(Q->fC, r + 1, NG * nf, sg, 0); B->fN = bcol(Q->fN, rr, NG * nf, sg, 1);
    B->lp = malloc((np + 1) * sizeof(double)); B->lf = malloc((nf + 1) * sizeof(double));
    if (!B->E || !B->C || !B->N || !B->fE || !B->fC || !B->fN || !B->lp || !B->lf) { bdata_free(B); return NULL; }
    for (int p = 0; p < np; p++) { double s = 0; for (int g = 0; g < NG; g++) s += GW[g] / Q->z[NG * p + g]; B->lp[p] = (Q->edges[p + 1] - Q->edges[p]) / 2 * s; }
    for (int k = 0; k < nf; k++) { double s = 0, e = Q->fz[NG * k] / (0.5 + 0.5 * GX[0]); for (int g = 0; g < NG; g++) s += GW[g] / Q->fz[NG * k + g]; B->lf[k] = e / 2 * s; }
    return B;
}
static int batchable(const par_law *Q) { return (FAST & PAR_FAST_BATCH) && Q->cpk == 0 && !Q->pkok; }
/* the nodes of grid panel p (Julia's number) cut into m equal pieces, with the data there by the panel's interpolant (kept with
 * the data B) (splitdata!) */
static const splitd *splitdata(par_bdata *B, const par_law *Q, int p, int m)
{
    splitd *s;
    dfl_lock(&SPLOCK); for (s = B->sp; s && !(s->p == p && s->m == m); s = s->next) { } dfl_unlock(&SPLOCK);
    if (s) return s;
    int r1 = Q->r + 1, rr = Q->rr, n = NG * m, j0 = NG * (p - 1); double lo = Q->edges[p - 1], hi = Q->edges[p], w[NG];
    s = malloc(sizeof *s); if (!s) return NULL;
    s->p = p; s->m = m; s->z = malloc(n * sizeof(double)); s->E = malloc(n * sizeof(cdouble)); s->C = malloc((size_t) r1 * n * sizeof(cdouble)); s->N = malloc((size_t) rr * n * sizeof(cdouble));
    if (!s->z || !s->E || !s->C || !s->N) { free(s->z); free(s->E); free(s->C); free(s->N); free(s); return NULL; }
    for (int k = 1; k <= m; k++) for (int g = 0; g < NG; g++) {
        double x = (2 * k - 1 + GX[g]) / m - 1, den = 0; int i = NG * (k - 1) + g, hit = -1; s->z[i] = lo + (hi - lo) / 2 * (x + 1);
        for (int h = 0; h < NG; h++) if (x == GX[h]) hit = h;
        for (int h = 0; h < NG; h++) { w[h] = hit >= 0 ? (h == hit) : BARYG[h] / (x - GX[h]); den += w[h]; }
        cdouble le = DZERO;
        for (int h = 0; h < NG; h++) { w[h] /= den; le = cadd(le, cscale(w[h], Q->LE[j0 + h])); }
        cdouble e = cdivr(cexp(le), s->z[i]); s->E[i] = B->sg < 0 ? conj(e) : e;
        for (int q = 0; q < r1; q++) { cdouble t = DZERO; for (int h = 0; h < NG; h++) t = cadd(t, cscale(w[h], B->C[(size_t) r1 * (j0 + h) + q])); s->C[(size_t) r1 * i + q] = t; }
        for (int q = 0; q < rr; q++) { cdouble t = DZERO; for (int h = 0; h < NG; h++) t = cadd(t, cscale(w[h], B->N[(size_t) rr * (j0 + h) + q])); s->N[(size_t) rr * i + q] = t; }
    }
    dfl_lock(&SPLOCK);
    splitd *o; for (o = B->sp; o && !(o->p == p && o->m == m); o = o->next) { }
    if (!o) { s->next = B->sp; B->sp = s; }
    dfl_unlock(&SPLOCK);
    if (o) { free(s->z); free(s->E); free(s->C); free(s->N); free(s); return o; }
    return s;
}
/* the first panel that psid takes for exp(L) = oe (Julia's number; 0: none, psid does without it) */
static int firstpanel(const par_law *Q, double oe, double a)
{
    const double *edges = Q->edges; int np = Q->ne - 1, pe = 0; double Rf = radius(Q, oe, a);
    for (int p = 2; p <= np; p++) {
        double e = edges[p], um, gm, x1, x2;
        if (!(e < 1 && e <= Q->zm && e <= FPF * Rf)) break;
        if (!(Q->fslot[p - 1] > 0)) continue;
        umap0(e / 2, a, oe, &um, &gm, &x1, &x2);
        if (!(Q->nul * um * gm <= 8)) break;
        pe = p;
    }
    return pe;
}
/* Psi and dPsi/dL at the n arguments L (increasing, n <= PAR_BW, within SPANL) of the side of B; ok[l] = 0 where the first panel
 * of psid does not apply (or a panel's cut finds no memory): the caller then takes psid.  Every choice (the first panel, the cuts of
 * a panel, Filon's factor) is each argument's own, the panel being taken once for every choice that occurs: an argument gets the
 * bits that it would get alone or in any other batch, and the table of a law does not depend on the calls before (psibatch!,
 * psibatchg!) */
static void psibatch(const par_law *Q, int n, const double *L, par_bdata *B, par_bwork *W, cdouble *v, cdouble *d, int *ok)
{
    const double *edges = Q->edges; int np = Q->ne - 1, r = Q->r, r1 = r + 1, rr = Q->rr, pf[PAR_BW], ml[PAR_BW], pmin = np + 1; double lam = Q->lam, a = -B->sg * Q->c0, g02 = Q->g02, c0[PAR_BW];
    int gen = a > 0 || g02 != 0 || Q->gsub != 1;
    for (int l = 0; l < n; l++) { pf[l] = a < 0 ? 0 : firstpanel(Q, exp(L[l]), a); ok[l] = pf[l] > 0; if (ok[l]) pmin = imin(pmin, pf[l]); }
    if (pmin > np) return;
    for (int l = n; l < PAR_BW; l++) pf[l] = pf[n - 1];
    for (int l = 0; l < PAR_BW; l++) { double x = L[imin(l, n - 1)]; W->om[l] = exp(x); W->si[l] = exp(-x / 2); c0[l] = 0; }
    par_bstart(W);
    par_bstate st;
    for (int p = pmin; p <= np; p++) {
        double lo = edges[p - 1], hi = edges[p], hh = (hi - lo) / 2; int j = NG * (p - 1), nf = 0, nr = 0, mmax = 1;
        for (int l = 0; l < PAR_BW; l++) { nf += pf[l] == p; nr += pf[l] > 0 && pf[l] < p; ml[l] = 1; }
        if (nf > 0) {                                /* (the arguments whose first panel [0, edges[p]] is) */
            int k = NG * (Q->fslot[p - 1] - 1); double e = hi;
            if (nf < PAR_BW) par_bsave(W, &st);
            if (gen) par_gpanel(W, r, Q->fz + k, B->fE + k, B->fC + (size_t) r1 * k, B->fN + (size_t) rr * k, e / 2, e / 2, lam, a, g02, 1);
            else par_bpanel(W, r, Q->fz + k, B->fE + k, B->fC + (size_t) r1 * k, e / 2, e / 2, lam);
            for (int l = 0; l < PAR_BW; l++) if (pf[l] == p) c0[l] = B->lf[k / NG]; else par_brestore(W, &st, l);
        }
        if (nr == 0) continue;
        if (a > 0) for (int l = 0; l < PAR_BW; l++) { /* (the curvature of u(z) decreases in z: the first piece's midpoint decides) */
            int m = 1;
            while (lam * ucurv(0, lo + hh / m, a, W->om[l]) / 2 * sq(hh / m) > RESMAX && m < 1024) m *= 2;
            ml[l] = m; if (pf[l] < p && pf[l] > 0) mmax = imax(mmax, m);
        }
        for (int m = 1; m <= mmax; m *= 2) {
            int in = 0; for (int l = 0; l < PAR_BW; l++) in += pf[l] < p && pf[l] > 0 && ml[l] == m;
            if (in == 0) continue;
            if (in < PAR_BW) par_bsave(W, &st);
            const splitd *D = m > 1 ? splitdata(B, Q, p, m) : NULL; double h1 = hh / m;
            if (m > 1 && !D) { for (int l = 0; l < n; l++) ok[l] = 0; return; }
            if (m > 1) for (int i = 0; i < m; i++) par_gpanel(W, r, D->z + NG * i, D->E + NG * i, D->C + (size_t) r1 * NG * i, D->N + (size_t) rr * NG * i, h1, lo + (2 * i + 1) * h1, lam, a, g02, hi <= 1.0);
            else if (gen) par_gpanel(W, r, Q->z + j, B->E + j, B->C + (size_t) r1 * j, B->N + (size_t) rr * j, hh, (lo + hi) / 2, lam, a, g02, hi <= 1.0);
            else par_bpanel(W, r, Q->z + j, B->E + j, B->C + (size_t) r1 * j, hh, (lo + hi) / 2, lam);
            if (in < PAR_BW) for (int l = 0; l < PAR_BW; l++) if (!(pf[l] < p && pf[l] > 0 && ml[l] == m)) par_brestore(W, &st, l);
        }
        if (hi <= 1.0) for (int l = 0; l < PAR_BW; l++) if (pf[l] < p) c0[l] += B->lp[p - 1];
    }
    for (int l = 0; l < n; l++) {
        if (gen) { double u1, g1, du1, dg1; umap0(1.0, a, W->om[l], &u1, &g1, &du1, &dg1); v[l] = CPX(W->S[0][l] + log(u1), W->S[1][l]); d[l] = CPX(W->S[2][l] + du1 / u1, W->S[3][l]); }
        else { v[l] = CPX(W->S[0][l] - c0[l] - L[l] / 2, W->S[1][l]); d[l] = CPX(W->S[2][l] - 0.5, W->S[3][l]); }
    }
}
/* Psi and dPsi/dL at all of L, by batches spread over the threads (psivals!) */
typedef struct { double L; int i; } lkey;
static int lcmp(const void *a, const void *b) { const lkey *x = a, *y = b; return x->L < y->L ? -1 : x->L > y->L ? 1 : x->i - y->i; }
typedef struct { const par_law *Q; int sg, nb, nt; const lkey *k; const int *cuts; par_bdata *B; cdouble *v, *d; } pv_ctx_;
static void psivals_body(int ch, void *vc)
{
    pv_ctx_ *c = vc; par_bwork *W = malloc(sizeof *W); pwork *PW = NULL; double L[PAR_BW]; cdouble v[PAR_BW], d[PAR_BW];
    for (int b = ch; b < c->nb; b += c->nt) {
        int i1 = c->cuts[b], n = c->cuts[b + 1] - i1;
        for (int l = 0; l < n; l++) L[l] = c->k[i1 + l].L;
        int ok[PAR_BW] = {0};
        if (W) psibatch(c->Q, n, L, c->B, W, v, d, ok);
        for (int l = 0; l < n; l++) if (!ok[l]) {
            if (!PW) PW = pwork_new(c->Q);
            psid(c->Q, L[l], c->sg, PW, &v[l], &d[l]);
        }
        for (int l = 0; l < n; l++) { c->v[c->k[i1 + l].i] = v[l]; c->d[c->k[i1 + l].i] = d[l]; }
    }
    pwork_free(PW); free(W);
}
static void psivals(const par_law *Q, int sg, par_bdata *B, int N, const double *L, cdouble *v, cdouble *d)
{
    lkey *k = malloc((N + 1) * sizeof(lkey)); int *cuts = malloc((N + 2) * sizeof(int)), nb = 0;
    for (int i = 0; i < N; i++) k[i] = (lkey) {L[i], i};
    qsort(k, N, sizeof(lkey), lcmp);
    for (int i = 0; i < N; i++) if (i == 0 || i - cuts[nb - 1] >= PAR_BW || k[i].L - k[cuts[nb - 1]].L > SPANL) cuts[nb++] = i;
    cuts[nb] = N;
    pv_ctx_ c = {Q, sg, nb, 1, k, cuts, B, v, d};
    int nw = nb >= BATCHTHR ? dfl_nworkers() : 1;
    if (nw > 1) { c.nt = imin(nw, nb / 6); dfl_parfor(c.nt, psivals_body, &c); } else psivals_body(0, &c);
    free(k); free(cuts);
}

int par_psibatch(par_law *Q, int n, const double *L, int sg, cdouble *v, cdouble *d)
{
    if (!batchable(Q) || -sg * Q->c0 < 0) return 1;
    par_bdata *B = bdata(Q, sg); if (!B) return 1;
    psivals(Q, sg, B, n, L, v, d); bdata_free(B);
    return 0;
}

#include "dfl_par_nodes.h"
int par_npsid(par_law *Q, double L, int sg, cdouble *v, cdouble *d)
{
    int turn = sg * Q->c0 > 0; if (!turn && batchable(Q)) return 1;
    ndata *D = ndata_new(Q); if (!D) return 1;
    nwork *T = nwork_new(Q, D);
    if (turn) npsid_ray(T, Q, D, L, sg, L < tabof(Q, sg)->lb, v, d); else npsid(T, Q, D, L, sg, v, d);
    nwork_free(T); ndata_free(D);
    return 0;
}
double par_break2(const par_law *Q, int sg, int by)
{
    if (!by) return turnbreak(Q, sg);
    ndata *D = ndata_new(Q); double L = nturnbreak(Q, D, sg); ndata_free(D); return L;
}

/* ------------------------------------------------------------------ the lazy table in L --------------------------- */
static par_tab *tab_new(int sg, int turn, double lb)
{
    par_tab *T = calloc(1, sizeof *T);
    T->sg = sg; T->turn = turn; T->ltop = LTOP0; T->lb = lb;
    return T;
}
static void tab_free(par_tab *T)
{
    if (!T) return;
    free(T->lo.v); free(T->w.v); free(T->sc.v); free(T->off.v); free(T->mt.v);
    cvec_free(&T->V); cvec_free(&T->Dv); cvec_free(&T->VA); cvec_free(&T->DA); cvec_free(&T->VB);
    for (int i = 0; i < T->nyr; i++) if (T->yr[i].own) yn_free((par_yn *) T->yr[i].Y);
    free(T->yr); bdata_free(T->bd); ndata_free(T->nd);
    free(T);
}
static par_tab *settle(par_law *Q, par_tab *T);
static par_tab *tabof(par_law *Q, int sg)
{
    int i = sg > 0 ? 0 : 1;
    if (!Q->tabs[i]) {
        int turn = sg * Q->c0 > 0; ndata *D = (FAST & PAR_FAST_NODES) && (turn || !batchable(Q)) ? ndata_new(Q) : NULL;
        Q->tabs[i] = tab_new(sg, turn, !turn ? INFINITY : D ? nturnbreak(Q, D, sg) : turnbreak(Q, sg)); Q->tabs[i]->nd = D;
        if (turn && Q->g02 != 0) Q->tabs[i] = settle(Q, Q->tabs[i]);
    }
    return Q->tabs[i];
}
/* the Chebyshev coefficients of the derivative (on [-1, 1]) (chebder) */
static void chebder(const cdouble *c, int n, cdouble *d)
{
    for (int k = 0; k < n; k++) d[k] = DZERO;
    if (n >= 2) d[n - 2] = cscale(2.0 * (n - 1), c[n - 1]);
    for (int k = n - 2; k >= 1; k--) d[k - 1] = cadd(k + 1 < n ? d[k + 1] : DZERO, cscale(2.0 * k, c[k]));
    d[0] = cscale(0.5, d[0]);
}
/* (Julia's max: NaN propagates, so that a table with NaN is not ok and trips the guard) */
static inline double jmax(double a, double b) { return (isnan(a) || isnan(b)) ? NAN : a > b ? a : b; }
static double tail3(const cdouble *c, int n) { return jmax(cabs(c[n - 1]), jmax(cabs(c[n - 2]), cabs(c[n - 3]))); }
/* (one leaf awaiting storage) */
typedef struct { int j, n; double lo, w; cdouble cv[65], cd[65], cb[65]; } leafrec;
typedef struct { int j; double lo, w; int dep; } pendrec;
typedef struct { const par_law *Q; const par_tab *T; int sg; int N; const int *ti, *tk; const pendrec *pend; cdouble *vs, *ds; int nch; const par_slaw *S; const double *X; int ld; } bb_ctx;
static void sval(const par_slaw *S, int sg, double L, cdouble *v, cdouble *d);
/* Psi and dPsi/dL (S and A on the turning side) at the point x of [-1, 1] of the leaf [lo, lo + w]; on the turning side the ray
 * split where the leaf lies below the break (also at its upper end, the break itself) (leafval) */
static void bb_body(int ch, void *v)
{
    bb_ctx *b = v; const ndata *D = b->S ? NULL : b->T->nd; pwork *W = D ? NULL : pwork_new(b->Q); nwork *N = D ? nwork_new(b->Q, D) : NULL;
    for (int q = ch; q < b->N; q += b->nch) {
        int i = b->ti[q], k = b->tk[q]; const pendrec *pr = &b->pend[i];
        double L = pr->lo + pr->w * (b->X[k] + 1) / 2;
        if (b->S) sval(b->S, b->sg, L, &b->vs[b->ld * i + k], &b->ds[b->ld * i + k]);   /* (a shifted table: sbuild!) */
        else if (D && b->T->turn) npsid_ray(N, b->Q, D, L, b->sg, pr->lo + pr->w <= b->T->lb * (1 + 1e-14) + 1e-12, &b->vs[b->ld * i + k], &b->ds[b->ld * i + k]);
        else if (D) npsid(N, b->Q, D, L, b->sg, &b->vs[b->ld * i + k], &b->ds[b->ld * i + k]);
        else if (b->T->turn) psid_ray(b->Q, L, b->sg, W, pr->lo + pr->w <= b->T->lb * (1 + 1e-14) + 1e-12, &b->vs[b->ld * i + k], &b->ds[b->ld * i + k]);
        else psid(b->Q, L, b->sg, W, &b->vs[b->ld * i + k], &b->ds[b->ld * i + k]);
    }
    pwork_free(W); nwork_free(N);
}
static void coeffs(const double *M, int n, const cdouble *vals, const int *sel, cdouble *out)
{
    for (int j = 0; j < n; j++) { cdouble s = DZERO; for (int k = 0; k < n; k++) s = cadd(s, cscale(M[j * n + k], vals[sel[k]])); out[j] = s; }
}
static void umul_push(cvec *dst, const double *U, int mt, int n, const cdouble *c)      /* (U NULL: 65 points) */
{
    if (!U) { cdouble t[MTF * 64 + 1]; par_rmul(mt, n, UMB[3], c, t); for (int i = 0; i < mt; i++) cvec_push(dst, t[i]); return; }
    for (int i = 0; i < mt; i++) { cdouble s = DZERO; for (int j = 0; j < n; j++) s = cadd(s, cscale(U[i * n + j], c[j])); cvec_push(dst, s); }
}
/* the last three coefficients of S, A and B/10 (or Psi and dPsi/dL), the largest */
static double left3(const cdouble *cv, const cdouble *cd, const cdouble *cb, int n, int turn) { return jmax(tail3(cv, n), jmax(tail3(cd, n), turn ? tail3(cb, n) / 10 : 0.0)); }
/* S and A of the turning side at the 33 points (st = 1, from k0 = 0) of the leaf p, or at the 32 of 65 between them (k0 = 1, st = 2), spread over
 * the threads, into v and d, which hold all the points of that grid */
static void leafpts(const par_law *Q, const par_tab *T, const pendrec *p, const double *X, int np, int k0, int st, cdouble *v, cdouble *d)
{
    int ti[65] = {0}, tk[65], N = 0, nt = dfl_nworkers();
    for (int k = k0; k < np; k += st) tk[N++] = k;
    bb_ctx bc = {Q, T, T->sg, N, ti, tk, p, v, d, 1, NULL, X, np};
    if (nt == 1) bb_body(0, &bc); else { bc.nch = nt; dfl_parfor(nt, bb_body, &bc); }
}
/* B = lam sg c0 e^{-L} A at the points of a leaf */
static void leafb(const par_law *Q, const par_tab *T, const pendrec *p, const double *X, int np, const cdouble *d, cdouble *b)
{
    for (int k = 0; k < np; k++) b[k] = cscale(Q->lam * T->sg * Q->c0 * exp(-(p->lo + p->w * (X[k] + 1) / 2)), d[k]);
}
/* the coefficients of S, A and B on a leaf of the turning side at 65 points, from the values at 33 of them (leaf65) */
static void leaf65(const par_law *Q, const par_tab *T, const pendrec *p, leafrec *L, const cdouble *v, const cdouble *d)
{
    cdouble v65[65], d65[65], b65[65];
    for (int k = 0; k < 33; k++) { v65[2 * k] = v[k]; d65[2 * k] = d[k]; }
    leafpts(Q, T, p, CCX65, 65, 1, 2, v65, d65); leafb(Q, T, p, CCX65, 65, d65, b65);
    par_rmul(65, 65, CCB[3], v65, L->cv); par_rmul(65, 65, CCB[3], d65, L->cd); par_rmul(65, 65, CCB[3], b65, L->cb); L->n = 65;
}
/* what the leaf [lo, lo + w] of the turning side leaves unresolved at 33 points (leafleft) */
static double leafleft(const par_law *Q, const par_tab *T, double lo, double w)
{
    cdouble v[33], d[33], b[33], cv[33], cd[33], cb[33]; pendrec p = {0, lo, w, 0};
    leafpts(Q, T, &p, CCX, 33, 0, 1, v, d); leafb(Q, T, &p, CCX, 33, d, b);
    par_rmul(33, 33, CCB[2], v, cv); par_rmul(33, 33, CCB[2], d, cd); par_rmul(33, 33, CCB[2], b, cb);
    return left3(cv, cd, cb, 33, 1);
}
/* fill the bases bs of the table: the leaves of all of them level by level (a leaf's 9 points, then 8 and 16 more where the
 * Chebyshev tail is not small, then its halves), the values of Psi of a level spread over the threads; the leaves stored
 * base by base in the order of the serial fill (buildbases!).  With S the shifted table of a normal component (sbuild!:
 * the same leaves and tolerances as the monotone side, its values from sval) */
static void buildbases_s(par_law *Q, par_tab *T, int nbs, const int *bs, const par_slaw *S)
{
    if (nbs == 0) return;
    int nt = dfl_nworkers(), sg = T->sg, turn = T->turn; double ct = sg * Q->c0;
    int npend = 0; pendrec *pend = malloc(2 * nbs * sizeof(pendrec));
    for (int j = 0; j < nbs; j++) {
        double lo = BASES[bs[j]], hi = BASES[bs[j] + 1];
        if (lo < T->lb && T->lb < hi) {              /* (the break: S and A jump there, so no leaf straddles it) */
            pend[npend++] = (pendrec) {j, lo, T->lb - lo, 1}; pend[npend++] = (pendrec) {j, T->lb, hi - T->lb, 1};
        } else pend[npend++] = (pendrec) {j, lo, hi - lo, 0};
    }
    leafrec *acc = NULL; int nacc = 0, capacc = 0;
    long nev = 0;
    static const int ks9[9] = {0, 4, 8, 12, 16, 20, 24, 28, 32};
    int ks17[8], ks33[16], sel9[9], sel17[17], sel33[33];
    for (int i = 0; i < 8; i++) ks17[i] = 2 + 4 * i;
    for (int i = 0; i < 16; i++) ks33[i] = 1 + 2 * i;
    for (int i = 0; i < 9; i++) sel9[i] = 4 * i;
    for (int i = 0; i < 17; i++) sel17[i] = 2 * i;
    for (int i = 0; i < 33; i++) sel33[i] = i;
    while (npend > 0) {
        int n = npend;
        cdouble *vs = malloc((size_t) 33 * n * sizeof(cdouble)), *ds = malloc((size_t) 33 * n * sizeof(cdouble)), *bbs = calloc((size_t) 33 * n, sizeof(cdouble));
        cdouble *cvs = malloc((size_t) 33 * n * sizeof(cdouble)), *cds = malloc((size_t) 33 * n * sizeof(cdouble)), *cbs = malloc((size_t) 33 * n * sizeof(cdouble));
        int *ns = calloc(n, sizeof(int)), *todo = malloc(n * sizeof(int)), ntodo = n, *okv = calloc(n, sizeof(int));
        for (int i = 0; i < n; i++) todo[i] = i;
        for (int lev = 0; lev < 3 && ntodo > 0; lev++) {
            const int *ks = lev == 0 ? ks9 : lev == 1 ? ks17 : ks33; int nk = lev == 0 ? 9 : lev == 1 ? 8 : 16;
            const int *sel = lev == 0 ? sel9 : lev == 1 ? sel17 : sel33; int nn = lev == 0 ? 9 : lev == 1 ? 17 : 33;
            const double *CC = lev == 0 ? CC9 : lev == 1 ? CC17 : CC33;
            int N = ntodo * nk, *ti = malloc(N * sizeof(int)), *tk = malloc(N * sizeof(int));
            for (int a = 0, q = 0; a < ntodo; a++) for (int b = 0; b < nk; b++, q++) { ti[q] = todo[a]; tk[q] = ks[b]; }
            bb_ctx bc = {Q, T, sg, N, ti, tk, pend, vs, ds, 1, S, CCX, 33};
            if (nt == 1 || N < 2 * nt) bb_body(0, &bc);
            else { bc.nch = 2 * nt; dfl_parfor(bc.nch, bb_body, &bc); }
            nev += N;
            free(ti); free(tk);
            int nn2 = 0;
            for (int a = 0; a < ntodo; a++) {
                int i = todo[a]; double lo = pend[i].lo, w = pend[i].w;
                if (turn) for (int b = 0; b < nk; b++) { int k = ks[b]; bbs[33 * i + k] = cscale(Q->lam * ct * exp(-(lo + w * (CCX[k] + 1) / 2)), ds[33 * i + k]); }
                coeffs(CC, nn, vs + 33 * i, sel, cvs + 33 * i); coeffs(CC, nn, ds + 33 * i, sel, cds + 33 * i); coeffs(CC, nn, bbs + 33 * i, sel, cbs + 33 * i);
                ns[i] = nn;
                int ok = tail3(cvs + 33 * i, nn) <= TTOL && tail3(cds + 33 * i, nn) <= (turn ? TTOL : TTOLD) && (!turn || tail3(cbs + 33 * i, nn) <= TTOLD);
                okv[i] = ok;
                if (!ok) todo[nn2++] = i;
            }
            ntodo = nn2;
        }
        int nnext = 0; pendrec *next = malloc(2 * n * sizeof(pendrec));
        for (int i = 0; i < n; i++) {
            int nw = (int) jround(pend[i].w / WF);    /* (the leaves' edges on the grid of the map: halves where w is a power of 2 in WF) */
            if (!okv[i] && pend[i].dep < DMAX && nw >= 2) {
                double h = (nw / 2) * WF;
                next[nnext++] = (pendrec) {pend[i].j, pend[i].lo, h, pend[i].dep + 1};
                next[nnext++] = (pendrec) {pend[i].j, pend[i].lo + h, pend[i].w - h, pend[i].dep + 1};
            } else {
                if (nacc == capacc) { capacc = capacc ? 2 * capacc : 32; acc = realloc(acc, capacc * sizeof(leafrec)); }
                leafrec *L = &acc[nacc++]; L->j = pend[i].j; L->n = ns[i]; L->lo = pend[i].lo; L->w = pend[i].w;
                memcpy(L->cv, cvs + 33 * i, ns[i] * sizeof(cdouble)); memcpy(L->cd, cds + 33 * i, ns[i] * sizeof(cdouble)); memcpy(L->cb, cbs + 33 * i, ns[i] * sizeof(cdouble));
                /* (the turning side: above the break Psi turns with lam u*, up to about 470 below L = -4, so by up to 90 over a leaf of the last
                 * depth, too much for 33 points; below it only a leaf that is nearly resolved gains by 65) */
                if (turn && !okv[i] && (L->lo >= T->lb || left3(L->cv, L->cd, L->cb, L->n, 1) < NEAR65)) { leaf65(Q, T, &pend[i], L, vs + 33 * i, ds + 33 * i); nev += 32; }
            }
        }
        free(vs); free(ds); free(bbs); free(cvs); free(cds); free(cbs); free(ns); free(todo); free(okv);
        free(pend); pend = next; npend = nnext;
    }
    free(pend);
    T->nev += nev;
    cdouble tmp[65];
    for (int j = 0; j < nbs; j++) {
        for (int a = 0; a < nacc; a++) {
            leafrec *L = &acc[a]; if (L->j != j) continue;
            int n = L->n;
            int ok = tail3(L->cv, n) <= TTOL && tail3(L->cd, n) <= (turn ? TTOL : TTOLD) && (!turn || tail3(L->cb, n) <= TTOLD);
            if (!ok) { double u = left3(L->cv, L->cd, L->cb, n, turn); T->unres = jmax(T->unres, u); T->ub[bs[j]] = jmax(T->ub[bs[j]], u); }
            const double *U = n == 9 ? UM9 : n == 17 ? UM17 : n == 33 ? UM33 : NULL; int mt = MTF * (n - 1) + 1;
            ipush(&T->off, T->V.n); ipush(&T->mt, mt);
            umul_push(&T->V, U, mt, n, L->cv);
            if (turn) {
                chebder(L->cv, n, tmp); for (int k = 0; k < n; k++) tmp[k] = cscale(2 / L->w, tmp[k]);
                umul_push(&T->Dv, U, mt, n, tmp);
                umul_push(&T->VA, U, mt, n, L->cd);
                chebder(L->cd, n, tmp); for (int k = 0; k < n; k++) tmp[k] = cscale(2 / L->w, tmp[k]);
                umul_push(&T->DA, U, mt, n, tmp);
                umul_push(&T->VB, U, mt, n, L->cb);
            } else umul_push(&T->Dv, U, mt, n, L->cd);
            dpush(&T->lo, L->lo); dpush(&T->w, L->w); dpush(&T->sc, (mt - 1) / L->w);
            int lf = T->lo.n;
            int c1 = (int) jround((L->lo - LG0) / WF) + 1, c2 = (int) jround((L->lo + L->w - LG0) / WF);
            for (int ci = c1; ci <= c2; ci++) T->map[ci - 1] = lf;
        }
        T->built[bs[j]] = 1;
    }
    free(acc);
}
/* a leaf of the batched fill: its base (a position in bs), the interval, the depth, the points it has and its values at the 65
 * points, the coefficients */
typedef struct { int j; double lo, w; int dep, n; cdouble v[65], d[65], cv[65], cd[65]; } bleaf;
static int blcmp(const void *a, const void *b)
{
    const bleaf *x = *(bleaf *const *) a, *y = *(bleaf *const *) b;
    return x->j != y->j ? x->j - y->j : x->lo < y->lo ? -1 : x->lo > y->lo;
}
/* the points (of 65, from 0) a leaf that has n takes next: the first and the step (newpts) */
static void newpts(int n, int *k0, int *st) { *k0 = n == 0 ? 0 : n == 9 ? 4 : n == 17 ? 2 : 1; *st = n == 0 ? 8 : 2 * *k0; }
static bleaf *bleaf_new(int j, double lo, double w, int dep) { bleaf *f = malloc(sizeof *f); f->j = j; f->lo = lo; f->w = w; f->dep = dep; f->n = 0; return f; }
/* the fill of buildbases by batches (psivals): a leaf takes 9, 17, 33 and 65 points in turn (nested), and is halved where the last
 * coefficients, squared by each doubling as those of an analytic function are, say that 65 will not do (a = rho^-(n - 1) now, the
 * power 64/(n - 1) of it at 65 points, with 10^2 of doubt) (buildbatch!) */
static void buildbatch(par_law *Q, par_tab *T, int nbs, const int *bs)
{
    if (nbs == 0) return;
    if (!T->bd && !(T->bd = bdata(Q, T->sg))) { buildbases_s(Q, T, nbs, bs, NULL); return; }
    int np = 0, cap = 64, nd = 0, capd = 64; bleaf **pend = malloc(cap * sizeof *pend), **done = malloc(capd * sizeof *done);
    for (int j = 0; j < nbs; j++) pend[np++] = bleaf_new(j, BASES[bs[j]], BASES[bs[j] + 1] - BASES[bs[j]], 0);
    while (np > 0) {
        double *Lt = malloc((size_t) 32 * np * sizeof(double) + 8); cdouble *vt = malloc((size_t) 32 * np * sizeof(cdouble) + 8), *dt = malloc((size_t) 32 * np * sizeof(cdouble) + 8);
        int N = 0, m = 0, nn = 0, k0, st; bleaf **next = malloc((size_t) 2 * np * sizeof *next);
        for (int i = 0; i < np; i++) { bleaf *f = pend[i]; newpts(f->n, &k0, &st); for (int k = k0; k < 65; k += st) Lt[N++] = f->lo + f->w * (CCX65[k] + 1) / 2; }
        psivals(Q, T->sg, T->bd, N, Lt, vt, dt); T->nev += N;
        for (int i = 0; i < np; i++) {
            bleaf *f = pend[i]; newpts(f->n, &k0, &st);
            for (int k = k0; k < 65; k += st, m++) { f->v[k] = vt[m]; f->d[k] = dt[m]; }
            int n = f->n = f->n == 0 ? 9 : 2 * f->n - 1, q = n == 9 ? 0 : n == 17 ? 1 : n == 33 ? 2 : 3, s = 64 / (n - 1), nw = (int) jround(f->w / WF), split = f->dep < DMAX && nw >= 2;
            cdouble a[65], b[65]; for (int k = 0; k < n; k++) { a[k] = f->v[k * s]; b[k] = f->d[k * s]; }
            par_rmul(n, n, CCB[q], a, f->cv); par_rmul(n, n, CCB[q], b, f->cd);
            double tv = tail3(f->cv, n), td = tail3(f->cd, n), tm = jmax(tv, td * (TTOL / TTOLD));
            if (tv <= TTOL && td <= TTOLD) { if (nd == capd) done = realloc(done, (capd *= 2) * sizeof *done); done[nd++] = f; }
            else if (n < 65 && !(split && n >= 17 && pow(tm, 64.0 / (n - 1)) > 100 * TTOL)) next[nn++] = f;
            else if (split) {
                double h = (nw / 2) * WF; next[nn++] = bleaf_new(f->j, f->lo, h, f->dep + 1); next[nn++] = bleaf_new(f->j, f->lo + h, f->w - h, f->dep + 1); free(f);
            } else { T->unres = jmax(T->unres, jmax(tv, td)); T->ub[bs[f->j]] = jmax(T->ub[bs[f->j]], jmax(tv, td)); if (nd == capd) done = realloc(done, (capd *= 2) * sizeof *done); done[nd++] = f; }
        }
        free(Lt); free(vt); free(dt); free(pend); pend = next; np = nn;
    }
    free(pend);
    qsort(done, nd, sizeof *done, blcmp);
    for (int i = 0; i < nd; i++) {
        bleaf *f = done[i]; int n = f->n, q = n == 9 ? 0 : n == 17 ? 1 : n == 33 ? 2 : 3, mt = MTF * (n - 1) + 1; cdouble t[MTF * 64 + 1];
        ipush(&T->off, T->V.n); ipush(&T->mt, mt);
        par_rmul(mt, n, UMB[q], f->cv, t); for (int k = 0; k < mt; k++) cvec_push(&T->V, t[k]);
        par_rmul(mt, n, UMB[q], f->cd, t); for (int k = 0; k < mt; k++) cvec_push(&T->Dv, t[k]);
        dpush(&T->lo, f->lo); dpush(&T->w, f->w); dpush(&T->sc, (mt - 1) / f->w);
        int c1 = (int) jround((f->lo - LG0) / WF) + 1, c2 = (int) jround((f->lo + f->w - LG0) / WF);
        for (int c = c1; c <= c2; c++) T->map[c - 1] = T->lo.n;
        free(f);
    }
    free(done);
    for (int j = 0; j < nbs; j++) T->built[bs[j]] = 1;
}
static void buildbases(par_law *Q, par_tab *T, int nbs, const int *bs)
{
    if (batchable(Q) && !T->turn) buildbatch(Q, T, nbs, bs); else buildbases_s(Q, T, nbs, bs, NULL);
}
/* the quintic interpolation of the uniform table tb (one of T's arrays) at L (interp6) */
static inline cdouble interp6(const par_tab *T, const cdouble *tb, double L)
{
    int c = (int) floor((L - LG0) * (1 / WF)) + 1;          /* (1/WF = 32, exact) */
    int lf = T->map[c - 1] - 1, mt = T->mt.v[lf];
    double x = (L - T->lo.v[lf]) * T->sc.v[lf] + 1;
    int k = iclamp((int) floor(x), 3, mt - 3); double s = x - k;
    int o = T->off.v[lf] + k - 1;                      /* (C index of Julia's tb[off + k]) */
    double d0 = s + 2, d1 = s + 1, d2 = s, d3 = s - 1, d4 = s - 2, d5 = s - 3;
    double p01 = d0 * d1, p012 = p01 * d2, p0123 = p012 * d3, p01234 = p0123 * d4;
    double q45 = d4 * d5, q345 = d3 * q45, q2345 = d2 * q345, q12345 = d1 * q2345;
    /* (the Lagrange weights; the divisions by constants as multiplications by their reciprocals, a rounding-level change
     * that halves the cost of a look-up) */
    const double r120 = 1.0 / 120, r24 = 1.0 / 24, r12 = 1.0 / 12;
    double l0 = -q12345 * r120, l1 = d0 * q2345 * r24, l2 = -p01 * q345 * r12, l3 = p012 * q45 * r12, l4 = -p0123 * d5 * r24, l5 = p01234 * r120;
    return cadd(cadd(cadd(cscale(l0, tb[o - 2]), cscale(l1, tb[o - 1])), cadd(cscale(l2, tb[o]), cscale(l3, tb[o + 1]))), cadd(cscale(l4, tb[o + 2]), cscale(l5, tb[o + 3])));
}
static inline int topleaf(const par_tab *T) { return T->map[NMAP - 1] - 1; }
/* (Psi or dPsi/dL) at L from the table; above, the asymptote (lookup) */
static inline cdouble lookup(const par_tab *T, double L, int der)
{
    const cdouble *tb = der ? T->Dv.v : T->V.v;
    if (L >= T->ltop && T->nasy > 0) {
        double x = exp(-(L - T->ltop) / 2), xp = 1.0; cdouble v = DZERO, d = DZERO;
        for (int j = 0; j < NASY; j++) { v = cadd(v, cscale(xp, T->asy[j])); d = cadd(d, cscale((j / 2.0) * xp, T->asy[j])); xp *= x; }
        return der ? cneg(caddr(d, 0.5)) : caddr(v, -L / 2);
    }
    if (L >= LTOP) {
        int nl = topleaf(T), e = T->off.v[nl] + T->mt.v[nl] - 1;
        cdouble vt = T->V.v[e], dt = T->Dv.v[e];
        cdouble A = cscale(-2, caddr(dt, 0.5));
        double ex = exp(-(L - LTOP) / 2);
        return der ? caddr(cscale(ex, caddr(dt, 0.5)), -0.5) : cadd(caddr(vt, -(L - LTOP) / 2), cscale(ex - 1, A));
    }
    if (L < LG0) {
        int o = T->off.v[T->map[0] - 1];
        cdouble v0 = T->V.v[o], d0 = T->Dv.v[o]; double ex = exp(L - LG0);
        return der ? cscale(ex, d0) : cadd(v0, cscale(ex - 1, d0));
    }
    return interp6(T, tb, L);
}
/* the turning side's chirp amplitude A (der: A' + i B) at L; 0 below the table (lookupA) */
static inline cdouble lookupA(const par_tab *T, double L, int der)
{
    if (L < LG0 || L >= T->lb) return DZERO;
    if (isfinite(T->lb) && L < LTOP && T->map[(int) floor((L - LG0) / WF)] == 0) return DZERO;   /* (an unbuilt cell: see yplan) */
    if (L >= LTOP) {
        int nl = topleaf(T), e = T->off.v[nl] + T->mt.v[nl] - 1;
        return der ? DZERO : T->VA.v[e];
    }
    return der ? cadd(interp6(T, T->DA.v, L), cI(interp6(T, T->VB.v, L))) : interp6(T, T->VA.v, L);
}
static void buildbase(par_law *Q, par_tab *T, int b) { if (!T->built[b]) buildbases(Q, T, 1, &b); }
/* the break of a fixed start's turning side settled: exp(g0^2 s N/P) grows over many orders within a few steps of L where a zero of P nears the
 * ray, so the scan of turnbreak can stop a little too high, and S and A (each, not their sum) are then no smooth functions of L just below the
 * break.  The base interval that holds the break is built at once; while the leaf that ends at the break leaves more than BRKTOL, the break goes
 * down to that leaf's lower end, and the table that leaves least in that interval is kept (settle!) */
static par_tab *settle(par_law *Q, par_tab *T)
{
    par_tab *best = T; double ub = INFINITY, last = INFINITY, Lmin = log(Q->lam * T->sg * Q->c0 / BRKLOW);
    for (int it = 0; it < 8; it++) {
        if (!(LG0 < T->lb && T->lb < LTOP)) break;
        int b = ssf(BASES, NB + 1, T->lb) - 2; buildbase(Q, T, b); double u = T->ub[b];
        if (u < ub) { if (best != T) { best->nd = NULL; tab_free(best); } best = T; ub = u; }
        if (u > BRKFIRST && u > last / 10) break;     /* (far from resolved and not gaining: the break is not what is wrong, and the law is refused) */
        last = u;
        int l = T->map[(int) jround((T->lb - LG0) / WF) - 1] - 1; double lo = T->lo.v[l];
        if (ub <= BRKTOL || lo < Lmin || leafleft(Q, T, lo, T->w.v[l]) <= BRKTOL) break;
        par_tab *R = tab_new(T->sg, 1, lo); R->nd = T->nd; if (T != best) { T->nd = NULL; tab_free(T); } T = R;
    }
    if (T != best) { T->nd = NULL; tab_free(T); }
    return best;
}
/* above the table: Psi(om) = -L/2 + C + sum_j a_j om^{-j/2}, fitted (NASY terms, least squares) on [ltop - 3, ltop]; where the
 * fit misses Psi or dPsi/dL there by more than 1e-12 or 1e-11 the table is extended by a base interval and the fit repeated
 * (up to LTOP, above which the one-term form is used) (fitasy!) */
static void fitasy(par_law *Q, par_tab *T)
{
    for (;;) {
        int b = iclamp(ssl(BASES, NB + 1, T->ltop - 1e-9), 1, NB) - 1;
        buildbase(Q, T, b);
        double lo = BASES[b], hi = BASES[b + 1], Ls[49], x[49], xs = 0;
        for (int i = 0; i < 49; i++) { Ls[i] = i == 48 ? hi : lo + (hi - lo) * i / 48.0; x[i] = exp(-(Ls[i] - hi) / 2); xs = dmax(xs, x[i]); }
        double A[49 * NASY], Ac[49 * NASY], yr[49], yi[49], cr[NASY], ci[NASY];
        cdouble y[49];
        for (int i = 0; i < 49; i++) {
            for (int j = 0; j < NASY; j++) A[i + 49 * j] = pow(x[i] / xs, j);
            y[i] = caddr(lookup(T, dmin(Ls[i], hi - 1e-12), 0), Ls[i] / 2); yr[i] = creal(y[i]); yi[i] = cimag(y[i]);
        }
        memcpy(Ac, A, sizeof A); det_lsq(49, NASY, Ac, yr, cr);
        memcpy(Ac, A, sizeof A); det_lsq(49, NASY, Ac, yi, ci);
        double res = 0, dres = 0;
        for (int i = 0; i < 49; i++) {
            double sr = 0, si = 0, dr = 0, di = 0;
            for (int j = 0; j < NASY; j++) { double a = A[i + 49 * j]; sr += a * cr[j]; si += a * ci[j]; dr += (j / 2.0) * cr[j] * a; di += (j / 2.0) * ci[j] * a; }
            res = dmax(res, cabs(csub(CPX(sr, si), y[i])));
            cdouble dmod = CPX(-0.5 - dr, -di);
            dres = dmax(dres, cabs(csub(dmod, lookup(T, dmin(Ls[i], hi - 1e-12), 1))));
        }
        int good = res <= 1e-12 && dres <= 1e-11;
        if (good || hi >= LTOP) {
            T->ltop = hi;
            for (int j = 0; j < NASY; j++) T->asy[j] = cscale(1 / pow(xs, j), CPX(cr[j], ci[j]));
            T->nasy = NASY;
            if (hi >= LTOP && !good) T->nasy = 0;
            return;
        }
        T->ltop = BASES[b + 2];
    }
}
/* make sure that [La, Lb] is tabulated (or, above T.ltop, fitted) (ensure!) */
static void ensure(par_law *Q, par_tab *T, double La, double Lb)
{
    int b1 = iclamp(ssl(BASES, NB + 1, La), 1, NB), b2 = iclamp(ssl(BASES, NB + 1, dmin(Lb, T->ltop - 1e-9)), 1, NB), bs[NB], n = 0;
    for (int b = b1; b <= b2; b++) if (!T->built[b - 1]) bs[n++] = b - 1;
    buildbases(Q, T, n, bs);
    if (Lb >= T->ltop && T->nasy == 0 && T->ltop < LTOP) fitasy(Q, T);
}

/* ------------------------------------------------------------------ the rule in y ---------------------------------- */
/* int_0^eps A dy when L_eps = Le is below LA1; A = 0 at and above the break (apanel) */
static cdouble apanel(const par_tab *T, double lq, double Le, int der)
{
    double y1 = exp((lq - LA1) / 2);
    cdouble acc = cscale(y1, lookupA(T, LA1, der)), s = DZERO;
    double Lu = dmin(LA1, T->lb);
    if (Lu <= Le) return acc;
    int np = (int) ceil(Lu - Le); double h = (Lu - Le) / np;
    for (int p = 1; p <= np; p++) for (int g = 0; g < 8; g++) {
        double L = Le + h * (p - 0.5 + GA8X[g] / 2);
        s = cadd(s, cscale(GA8W[g] * exp(-L / 2), lookupA(T, L, der)));
    }
    return cadd(acc, cscale(exp(lq / 2) / 2 * (h / 2), s));
}
/* the Gauss rule of n points (made in par_init for the sizes of the rules in y; else behind INITLOCK) (gaussn) */
static const grule *gaussn(int n)
{
    if (GR[n].n == n) return &GR[n];
    dfl_lock(&INITLOCK); const grule *R = grule_get(n); dfl_unlock(&INITLOCK);
    return R;
}
/* the Gauss rule of n points on [a, b] for int exp(i s y^2) G dy, G = Psi or A as in yraw (a panel taken in two) (ypanel) */
static cdouble ypanel(const par_tab *T, double lq, double s, int der, int isA, double a, double b, int n)
{
    const grule *R = gaussn(n); double hh = (b - a) / 2, mid = (a + b) / 2; cdouble acc = DZERO;
    for (int g = 0; g < n; g++) {
        double y = mid + hh * R->x[g], L = lq - 2 * log(y);
        acc = cadd(acc, cmul(cscale(hh * R->w[g], cis_(s * y * y)), isA ? lookupA(T, L, der) : lookup(T, L, der)));
    }
    return acc;
}
/* the panel of the rule Y that holds yb (the image of the turning table's break), from 1; 0 where yb lies at an edge or outside */
static int ybpanel(const par_yn *Y, double yb)
{
    int pb = (Y->eps < yb && yb < Y->edges[Y->ne - 1]) ? ssl(Y->edges, Y->ne, yb) : 0;
    if (pb > 0 && Y->edges[pb - 1] == yb) pb = 0;
    return pb;
}
/* the first panel [0, eps] of yraw and yheadtail, from G's behaviour at large L */
static cdouble yfirst(const par_tab *T, double lq, int der, int isA, const par_yn *Y)
{
    double Le = lq - 2 * log(Y->eps);
    if (isA) return Le >= LA1 ? cscale(Y->eps, lookupA(T, Le, der)) : apanel(T, lq, Le, der);
    cdouble de = lookup(T, Le, 1);               /* Psi = Psi(L_eps) + log(y/eps) (+ O(y)), dPsi/dL = -1/2 + (dPsi(L_eps) + 1/2) y/eps */
    return der ? cscale(Y->eps, caddr(cscale(0.5, caddr(de, 0.5)), -0.5)) : cscale(Y->eps, cadd(caddr(lookup(T, Le, 0), -1), caddr(de, 0.5)));
}
/* the sum over Y's nodes of exp(i s y^2) G(L): above T->ltop from the moments of the rule (G + L/2 is a polynomial in y there),
 * below by the quintic interpolation of interp6, the nodes of a leaf in one loop (yfast) */
static cdouble yfast(const par_tab *T, const cdouble *tb, double lq, int s, int der, const par_yn *Y)
{
    int n = Y->n, m = ssl(Y->ylog, n, lq - T->ltop);  /* (the nodes before m: L >= ltop) */
    const double *mr = Y->mr + (size_t) NASY * m, *mi = Y->mi + (size_t) NASY * m;
    double x = exp((T->ltop - lq) / 2), xp = 1, ar = 0, ai = 0;
    for (int j = 0; j < NASY; j++) {
        double f = (der ? -j / 2.0 : 1.0) * xp, a = f * creal(T->asy[j]), b = f * cimag(T->asy[j]), u = mr[j], v = s * mi[j];
        ar += a * u - b * v; ai += a * v + b * u; xp *= x;
    }
    if (der) { ar -= mr[0] / 2; ai -= s * mi[0] / 2; }
    else { ar -= (lq * mr[0] - Y->lr[m]) / 2; ai -= s * (lq * mi[0] - Y->li[m]) / 2; }
    while (m < n) {
        double L = lq - Y->ylog[m]; int lf = T->map[(int) ((L - LG0) * (1 / WF))] - 1; double lo = T->lo.v[lf];
        int m2 = m + ssl(Y->ylog + m, n - m, lq - lo); if (m2 <= m) m2 = m + 1;
        par_yleaf(tb + T->off.v[lf], T->mt.v[lf], Y->ylog, Y->kr, Y->ki, lq - lo, T->sc.v[lf], s, m, m2, &ar, &ai);
        m = m2;
    }
    return CPX(ar, ai);
}
/* 2 int_0^inf exp(i s y^2) G(L) dy, L = lq - 2 log y, with G = Psi (S on the turning side) or dPsi/dL (isA 0) or the chirp
 * amplitude A or A' + i B (isA 1); the panels of Y, Euler's transformation over the last neul.  G may jump at y = yb (the image of
 * the turning table's break): the panel that contains yb is then taken in two (yraw) */
static cdouble yraw(const par_tab *T, double lq, int s, int der, int isA, const par_yn *Y, double yb)
{
    cdouble acc = yfirst(T, lq, der, isA, Y);
    if ((FAST & PAR_FAST_VALUE) && Y->kr && !isA && !(Y->eps < yb && yb < Y->edges[Y->ne - 1]) && T->nasy > 0 && lq - Y->ylog[Y->n - 1] > LG0)
        return cscale(2, cadd(acc, yfast(T, der ? T->Dv.v : T->V.v, lq, s, der, Y)));
    int np = Y->np, neul = Y->neul, first = np - neul, k0 = 0, pb = ybpanel(Y, yb);
    cdouble ebuf[64];
    /* (the nodes whose L lies inside the uniform tables go to interp6 directly, the others to lookup; the products written
     * out in real arithmetic: the same sums as Julia's to rounding, at half the cost) */
    const cdouble *tb = der ? T->Dv.v : T->V.v;
    double hi = T->nasy > 0 ? dmin(T->ltop, LTOP) : LTOP, ar = creal(acc), ai = cimag(acc), sd = s;
    const double *yw = Y->yw, *yc = Y->yc, *ys = Y->ys, *ylog = Y->ylog;
    for (int p = 1; p <= np; p++) {
        int e = Y->yend[p - 1];
        if (isA && p < pb) {                         /* (A = 0 below the break's image: nothing to add) */
        } else if (p == pb) {
            cdouble t = cadd(ypanel(T, lq, s, der, isA, Y->edges[p - 1], yb, e - k0), ypanel(T, lq, s, der, isA, yb, Y->edges[p], e - k0));
            ar += creal(t); ai += cimag(t);
        } else {
            for (int m = k0; m < e; m++) {
                double L = lq - ylog[m], vr, vi;
                cdouble v = isA ? lookupA(T, L, der) : (L >= LG0 && L < hi) ? interp6(T, tb, L) : lookup(T, L, der);
                vr = creal(v); vi = cimag(v);
                double wr = yw[m] * yc[m], wi = yw[m] * (sd * ys[m]);
                ar += wr * vr - wi * vi; ai += wr * vi + wi * vr;
            }
        }
        k0 = e;
        if (p >= first) ebuf[p - first] = CPX(ar, ai);
    }
    for (int m = neul; m >= 1; m--) for (int k = 0; k < m; k++) ebuf[k] = cscale(0.5, cadd(ebuf[k], ebuf[k + 1]));
    return cscale(2, ebuf[0]);
}

/* ---- the tails of the turning side's rules in y by the DE rule (Ooura and Mori 1999): beyond the break's image S and A are
 * smooth, so the tail of each integral over y is taken in x = y^2,
 *   int_0^inf f(t) e^{i s t} dt = M h sum_k [ f(M phi(t_k)) phi'(t_k) cos(M phi(t_k)) ]_{t_k = (k - 1/2) h}
 *                                 + i s M h sum_k [ f(M phi(t_k)) phi'(t_k) sin(M phi(t_k)) ]_{t_k = k h},   M h = pi,
 * with f(t) = (x0 + t)^{-1/2} G(lq - log(x0 + t)) (derule above) ---- */
/* int_{x0}^inf x^{-1/2} e^{i s x} G(lq - log x) dx (G = S or S', or A or A' + i B with isA) by the DE rule (ytail) */
static cdouble ytail(const par_tab *T, double lq, int s, int der, int isA, double x0)
{
    double cr = 0, ci = 0, sr = 0, si = 0;
    for (int k = 0; k < DEXC.n; k++) {
        double x = x0 + DEXC.v[k], L = lq - log(x), w = DEWC.v[k] / sqrt(x);
        cdouble v = isA ? lookupA(T, L, der) : lookup(T, L, der);
        cr += w * creal(v); ci += w * cimag(v);
    }
    for (int k = 0; k < DEXS.n; k++) {
        double x = x0 + DEXS.v[k], L = lq - log(x), w = DEWS.v[k] / sqrt(x);
        cdouble v = isA ? lookupA(T, L, der) : lookup(T, L, der);
        sr += w * creal(v); si += w * cimag(v);
    }
    return cmul(cis_(s * x0), CPX(cr - s * si, ci + s * sr));
}
/* 2 int_0^inf exp(i s y^2) G dy as yraw, but by the rule Y only up to its first edge Y_h >= max(yb, sqrt(pi)) (G jumps at yb,
 * the break's image) and beyond by the DE rule in x = y^2 (G smooth there) (yheadtail) */
static cdouble yheadtail(const par_tab *T, double lq, int s, int der, int isA, const par_yn *Y, double yb)
{
    int ph = iclamp(ssf(Y->edges, Y->ne, dmax(yb * (1 + 1e-12), sqrt(M_PI) * (1 - 1e-12))) - 1, 1, Y->np);   /* (edges[ph] = Y_h) */
    cdouble acc = yfirst(T, lq, der, isA, Y);
    int pb = ybpanel(Y, yb), k0 = 0;
    double ar = creal(acc), ai = cimag(acc), sd = s;
    const double *yw = Y->yw, *yc = Y->yc, *ys = Y->ys, *ylog = Y->ylog;
    for (int p = 1; p <= ph; p++) {
        int e = Y->yend[p - 1];
        if (isA && p < pb) {                         /* (A = 0 below the break's image) */
        } else if (p == pb) {
            cdouble t = cadd(ypanel(T, lq, s, der, isA, Y->edges[p - 1], yb, e - k0), ypanel(T, lq, s, der, isA, yb, Y->edges[p], e - k0));
            ar += creal(t); ai += cimag(t);
        } else {
            for (int m = k0; m < e; m++) {
                double L = lq - ylog[m];
                cdouble v = isA ? lookupA(T, L, der) : lookup(T, L, der);
                double vr = creal(v), vi = cimag(v), wr = yw[m] * yc[m], wi = yw[m] * (sd * ys[m]);
                ar += wr * vr - wi * vi; ai += wr * vi + wi * vr;
            }
        }
        k0 = e;
    }
    return cadd(CPX(2 * ar, 2 * ai), ytail(T, lq, s, der, isA, sq(Y->edges[ph])));
}
/* int_{La}^{Lb} y e^{i mu y^2} A(L) dL, y = e^{(lq - L)/2}, by Gauss on the turning table's leaves, A's scale in L at the law
 * (the table resolves A, and a leaf's fit of n points is a polynomial of degree n - 1): each leaf within [La, Lb] cut into
 * pieces no wider than 1 (the weight's scale) with (n + 1)/2 + 3 points (8, 12, 20); the unbuilt cells (A = 0) skipped.
 * (Panels of width 1 with 8 points did not resolve A where it rises steeply in L: at c = -80, c0 = 2 by e^11 a unit of L just
 * below the break, F off by 5e-9 near x*.) (aleaves) */
static cdouble aleaves(const par_tab *T, double lq, double mu, int der, double La, double Lb0)
{
    double L0 = dmax(La, LG0), Lb = dmin(Lb0, LTOP); cdouble acc = DZERO;
    if (Lb0 > LTOP) {                                /* (above the table A is constant: panels of width <= 1, 8 points) */
        double Lt = dmax(La, LTOP); int npl = (int) ceil(Lb0 - Lt); double h = (Lb0 - Lt) / npl; cdouble s = DZERO;
        for (int p = 1; p <= npl; p++) for (int g = 0; g < 8; g++) {
            double L = Lt + h * (p - 0.5 + GA8X[g] / 2), y2 = exp(lq - L);
            s = cadd(s, cmul(cscale(sqrt(y2), cscale(GA8W[g], cis_(mu * y2))), lookupA(T, L, der)));
        }
        acc = cadd(acc, cscale(h / 2, s));
    }
    while (L0 < Lb) {
        int c = (int) floor((L0 - LG0) / WF) + 1;   /* (Julia's cell, from 1) */
        int lf = T->map[c - 1];
        if (lf == 0) { L0 = LG0 + c * WF; continue; }   /* (an unbuilt cell: A = 0, see yplan) */
        double L1 = dmin(T->lo.v[lf - 1] + T->w.v[lf - 1], Lb);
        if (L1 <= L0) { L0 = LG0 + c * WF; continue; }
        int n = (T->mt.v[lf - 1] - 1) / MTF + 1;
        const grule *R = gaussn((n + 1) / 2 + 3);
        int npl = imax(1, (int) ceil((L1 - L0) - 1e-12)); double h = (L1 - L0) / npl; cdouble s = DZERO;
        for (int p = 1; p <= npl; p++) for (int g = 0; g < R->n; g++) {
            double L = L0 + h * (p - 0.5 + R->x[g] / 2), y2 = exp(lq - L);
            s = cadd(s, cmul(cscale(sqrt(y2), cscale(R->w[g], cis_(mu * y2))), lookupA(T, L, der)));
        }
        acc = cadd(acc, cscale(h / 2, s));
        L0 = L1;
    }
    return acc;
}
/* J_A = 2 int_0^inf exp(i mu y^2) A(lq - 2 log y) dy near x* (|mu| < MUS) on the turning side, where A has no chirp and is zero
 * below the break's image y_b: the rule Y from y_b to its first edge Y_h >= max(y_b, sqrt pi), then Gauss in L (8 points, panels
 * of width <= 1) down to x = y^2 = X_1 = max(Y_h^2, pi/|mu|) (there mu x < pi: the kernel is slow), then the DE tail in
 * x' = |mu| x (dropped for |mu| < 1e-14, where it is below 1e-20) (yrawA_near2) */
static cdouble yrawA_near2(const par_tab *T, double lq, double mu, int der, const par_yn *Y)
{
    double yb = exp((lq - T->lb) / 2);
    int ph = iclamp(ssf(Y->edges, Y->ne, dmax(yb * (1 + 1e-12), sqrt(M_PI) * (1 - 1e-12))) - 1, 1, Y->np);
    int pb = ybpanel(Y, yb), k0 = 0;
    cdouble acc = DZERO;
    for (int p = 1; p <= ph; p++) {
        int e = Y->yend[p - 1];
        if (p < pb) {
        } else if (p == pb) {
            acc = cadd(acc, cadd(ypanel(T, lq, mu, der, 1, Y->edges[p - 1], yb, e - k0), ypanel(T, lq, mu, der, 1, yb, Y->edges[p], e - k0)));
        } else {
            for (int m = k0; m < e; m++) acc = cadd(acc, cmul(cscale(Y->yw[m], cis_(mu * exp(Y->ylog[m]))), lookupA(T, lq - Y->ylog[m], der)));
        }
        k0 = e;
    }
    cdouble J = cscale(2, acc);
    double Xh = sq(Y->edges[ph]), amu = fabs(mu), X1 = dmax(Xh, M_PI / dmax(amu, 1e-14));
    double Lhi = lq - log(Xh), Llo = lq - log(X1);
    if (Llo < Lhi) J = cadd(J, aleaves(T, lq, mu, der, Llo, dmin(Lhi, T->lb)));   /* (2 int e^{i mu y^2} A dy = int y e^{i mu y^2} A dL) */
    if (amu >= 1e-14) J = cadd(J, cdivr(ytail(T, lq + log(amu), mu >= 0 ? 1 : -1, der, 1, amu * X1), sqrt(amu)));
    return J;
}
/* the index into YNS of the law's rule in y (yrule, yrulek) */
static int yrulek(const par_law *Q) { double cm = Q->cmin; return cm >= -20 ? 0 : cm >= -60 ? 1 : cm >= -200 ? 2 : 3; }
static const par_yn *yrule(const par_law *Q) { return ybase(yrulek(Q), Q->nh); }
/* the rule kept in the table under the key (j, nh, jk) (srule2, ychirp), or NULL; and a new one (call with YCHLOCK held) */
static const par_yn *yrget(const par_tab *T, int j, int nh, int jk)
{
    for (int i = 0; i < T->nyr; i++) if (T->yr[i].j == j && T->yr[i].nh == nh && T->yr[i].jk == jk) return T->yr[i].Y;
    return NULL;
}
static void yrput(par_tab *T, int j, int nh, int jk, int own, const par_yn *Y)
{
    if (T->nyr == T->capyr) { T->capyr = T->capyr ? 2 * T->capyr : 8; T->yr = realloc(T->yr, T->capyr * sizeof(struct yrent)); }
    T->yr[T->nyr++] = (struct yrent) {j, nh, jk, own, Y};
}
/* the rule Y in y for Psi (the turning side: S; jk tells its bucket) at a q much nearer zero than the mass of T: the start's factor
 * exp(-i (m/q)^2 y^2) turns faster than the kernel, all of it below y = sqrt(pi) in the end, where the base rule has a few panels an
 * octave.  The half periods of the factor are merged in, NGC2 points each, up to where it dies out (nhstart); one rule a bucket
 * (m/q)^2 in [2^j, 2^(j+1)), kept in the table (ychirp) */
static const par_yn *ychirp(const par_law *Q, par_tab *T, double q, const par_yn *Y, int jk)
{
    if (Q->nc <= NCCHIRP) return Y;
    double r2 = sq(Q->mt / q);
    if (!(r2 > 2)) return Y;
    int j = (int) floor(log2(r2));
    dfl_lock(&YCHLOCK);
    const par_yn *R = yrget(T, j, Y->ne, jk);
    if (!R) {
        double rm = 1 + pow(2.0, j + 1), rl = dmax(pow(2.0, j) * sq(Q->mlo / Q->mt), 1.0), kk = ceil(Q->nc * rm / rl); int K = kk < 4096 ? (int) kk : 4096;
        K = imax(imin(K, (int) floor(rm * (sq(Y->edges[Y->ne - 1]) / M_PI - 21.5))), 1);      /* (never into the half periods that Euler's averages need) */
        double *ce = malloc(K * sizeof(double)); par_yn *N;
        for (int i = 1; i <= K; i++) ce[i - 1] = sqrt(i * M_PI / rm);
        dfl_lock(&INITLOCK); N = ymerge(Y, K, ce, NGC2); dfl_unlock(&INITLOCK);
        yn_moments(N); free(ce);
        yrput(T, j, Y->ne, jk, 1, N); R = N;
    }
    dfl_unlock(&YCHLOCK);
    return R;
}
/* S's tail in y by the DE rule (ytail)?  It takes S as smooth beyond the break's image; with c0 < 0 the start's factor is part of S
 * and turns there until it dies out, so with more than a few half periods of it the rule with Euler, of the length that nhstart
 * sets (sde) */
static int sde(const par_law *Q) { return Q->nc <= 8; }
#define SRKEY INT_MIN                                /* (the key jk of the rules of srule2) */
/* the rule in y for S on the turning side: the base rule, and where |mu| > 2 the half periods of exp(i |mu|_max y^2) below
 * y_top = sqrt(theta_b / kappa_lo) merged in with NGC2 points each (S carries the chirp e^{-i lam u*} A below the break's
 * image, lam u* <= theta_b = lam ct e^{-L_b}); one rule a bucket kappa in [2^j, 2^{j+1}), kept in the table (srule2) */
static const par_yn *srule2(const par_law *Q, par_tab *T, int k, double kap, double mu, int nh)
{
    const par_yn *Yb = ybase(k, nh);
    if (fabs(mu) <= 2) return Yb;
    int j = (int) floor(log2(kap));
    dfl_lock(&YCHLOCK);
    const par_yn *Y = yrget(T, j, nh, SRKEY);
    if (!Y) {
        double klo = pow(2.0, j), mmax = 1 + 2 * klo;
        double ytop = dmin(sqrt(T->sg * Q->c0 * Q->lam * exp(-T->lb) / klo), Yb->edges[Yb->ne - Yb->neul - 2]);
        int K = (int) ceil(mmax * (ytop * ytop) / M_PI), own = K > 0;
        if (own) {
            double *ce = malloc(K * sizeof(double));
            for (int i = 1; i <= K; i++) ce[i - 1] = sqrt(i * M_PI / mmax);
            dfl_lock(&INITLOCK); Y = ymerge(Yb, K, ce, NGC2); dfl_unlock(&INITLOCK);
            free(ce);
        } else Y = Yb;
        yrput(T, j, nh, SRKEY, own, Y);
    }
    dfl_unlock(&YCHLOCK);
    return Y;
}
typedef struct { par_tab *T; double lq; int mode; const par_yn *Y, *YS; double mu, lqe, lo, hi; } yplan_t;
/* the table, the rules and the range of L that the value at q needs: mode 0 (the monotone side), 1 (the turning side near x*,
 * |mu| < MUS), 2 (the turning side elsewhere) (yplan) */
static void yplan(par_law *Q, double q, int sg, yplan_t *P)
{
    par_tab *T = tabof(Q, sg);
    double lq = 2 * log(fabs(q) / 2);
    P->T = T; P->lq = lq; P->mu = 0; P->lqe = 0;
    if (T->turn) {
        double ct = sg * Q->c0, kap = 4 * Q->lam * ct / (q * q), mu = sg - kap; int k = yrulek(Q);
        double yb = exp((lq - T->lb) / 2);
        P->mu = mu;
        if (fabs(mu) < MUS) {
            /* (near x*: yrawA_near2 reaches L = lq + log|mu| - 2 log Y_1; below, A ~ om^(1 + r/2) is negligible (unbuilt cells
             * of the table give A = 0), so the table is not built down to LG0) */
            const par_yn *Y = ybase(k, imax(Q->nh, nhfor(yb)));
            P->Y = Y; P->YS = ychirp(Q, T, q, Y, -99); P->mode = 1;
            P->lo = dmax(LG0, dmin(lq - Y->ylog[Y->n - 1], lq + log(dmax(fabs(mu), 1e-12)) - 2 * log(Y->edges[Y->ne - 1]))) - 1e-9;
            P->hi = dmax(lq - 2 * log(Y->eps), LA1);
            return;
        }
        double lqe = lq + log(fabs(mu));
        const par_yn *Y = ybase(k, imax(Q->nh, nhfor(sqrt(fabs(mu)) * yb)));
        const par_yn *YS = ychirp(Q, T, q, srule2(Q, T, k, kap, mu, imax(Q->nh, nhfor(yb))), Q->nc > NCCHIRP ? (int) floor(log2(kap)) : 0);
        /* (the head to Y_h, the DE tail's nodes to x = Y_h^2 + 124) */
        double ybe = sqrt(fabs(mu)) * yb;
        double yhS = YS->edges[iclamp(ssf(YS->edges, YS->ne, dmax(yb, sqrt(M_PI))), 1, YS->ne) - 1];
        double yhA = Y->edges[iclamp(ssf(Y->edges, Y->ne, dmax(ybe, sqrt(M_PI))), 1, Y->ne) - 1];
        double loS = sde(Q) && yb < 0.9 * YS->edges[YS->ne - 1] ? lq - log(yhS * yhS + 130) : lq - YS->ylog[YS->n - 1];
        double loA = ybe < 0.9 * Y->edges[Y->ne - 1] ? lqe - log(yhA * yhA + 130) : lqe - Y->ylog[Y->n - 1];
        P->Y = Y; P->YS = YS; P->mode = 2; P->lqe = lqe;
        P->lo = dmin(loS, loA) - 1e-9;
        P->hi = dmax(dmax(lq, lqe) - 2 * log(Y->eps), LA1);
        return;
    }
    const par_yn *Y = ychirp(Q, T, q, yrule(Q), -100);
    P->Y = P->YS = Y; P->mode = 0;
    P->lo = lq - Y->ylog[Y->n - 1] - 1e-9; P->hi = lq - 2 * log(Y->eps);
}
/* the integral over y of exp(i sg y^2) times Psi (or dPsi/dL) at L = 2 log(|q|/2) - 2 log y, as Im(e^{-i sg pi/4} ...)/pi^1.5.
 * On the side where the parabola turns, Psi = S + e^{-i lam u*} A: the chirp term has the kernel exp(i mu y^2), mu = sg - 4 lam
 * ct/q^2, and is taken by the rule in y' = sqrt|mu| y, times |mu|^{-1/2}; where the break's image lies past the rule, the rule
 * with Euler (yint) */
/* does A turn along the DE tail of its rule in y (from x0 = Y_h^2, yheadtail) by more than ADEPH a unit of x?  The rule of
 * Ooura and Mori assumes f smooth on the scale of the period; with a fixed start far below the unit root A keeps a phase of
 * about one radian a unit of x there, and the rule with Euler's transformation is taken instead (A below 1e-14: no matter)
 * (aosc) */
static int aosc(const par_tab *T, double lqe, const par_yn *Y, double ybe)
{
    int ph = iclamp(ssf(Y->edges, Y->ne, dmax(ybe * (1 + 1e-12), sqrt(M_PI) * (1 - 1e-12))) - 1, 1, Y->np);
    double x0 = sq(Y->edges[ph]);
    cdouble a0 = lookupA(T, lqe - log(x0), 0), a1 = lookupA(T, lqe - log(x0 + 0.5), 0);
    return cabs(a0) > 1e-14 && cabs(a1) > 0 && fabs(carg(cdiv(a1, a0))) > 0.5 * ADEPH;
}
/* the turning side away from x* (mode 2): whether A's tail is taken by the DE rule (ade); where not, the table extended to what
 * the rule with Euler's transformation reads (prefill makes the same decision first, so that the tables are filled serially) */
/* A's part by Gauss panels in y (apanels) instead of the DE tail or the rule with Euler?  With a fixed start only (A of a zero
 * or stationary start falls like a power of y and never dies out), where its break's image lies well inside the rule and, with
 * the table built down to APANF times the rule's end, |A| at 9 points on [3, 4] times the end is below 1e-12 of its largest at
 * 16 points geometric from the break's image to the end: far below the unit root with a large fixed start A turns fast past its
 * break and then falls like e^{-b y^2}, which the Euler and DE tails (a chirp times a slowly varying amplitude) do not resolve
 * (apanok) */
static int apanok(par_law *Q, par_tab *T, double lqe, const par_yn *Y, double ybe, double hi)
{
    if (!(Q->g02 != 0 && Y->eps < ybe && ybe < 0.9 * Y->edges[Y->ne - 1])) return 0;
    double ye = Y->edges[Y->ne - 1], amax = 0.0;
    ensure(Q, T, lqe - 2 * log(ye) - 1e-9, hi);
    for (int k = 1; k <= 16; k++) amax = jmax(amax, cabs(lookupA(T, lqe - 2 * log(ybe * pow(ye / ybe, k / 16.0)), 0)));
    if (!(amax > ANEG)) return 0;                    /* (A negligible from its break on: any rule will do, and the one with Euler reads the table least) */
    ensure(Q, T, lqe - 2 * log(APANF * ye) - 1e-9, hi);
    for (int k = 0; k <= 8; k++) if (cabs(lookupA(T, lqe - 2 * log(ye * (3 + k / 8.0)), 0)) > 1e-12 * amax) return 0;
    return 1;
}
/* near x* (mode 1): A's part by panels in y with the chirp e^{i mu y^2} where A dies out, the end of the panels' reach (0: not,
 * yrawA_near2 as before); as apanok in the variable y' = sqrt|mu| y, y_E = Y_E/sqrt(max(|mu|, 1e-4)) (apanok1) */
static double apanok1(par_law *Q, par_tab *T, double lq, double mu, const par_yn *Y, double yb, double hi)
{
    if (Q->g02 == 0) return 0.0;
    double ye = Y->edges[Y->ne - 1] / sqrt(dmax(fabs(mu), 1e-4)), amax = 0.0;
    if (!(Y->eps < yb && yb < 0.9 * ye)) return 0.0;
    ensure(Q, T, lq - 2 * log(APANF * ye) - 1e-9, hi);
    for (int k = 1; k <= 16; k++) amax = jmax(amax, cabs(lookupA(T, lq - 2 * log(yb * pow(ye / yb, k / 16.0)), 0)));
    if (!(amax > 0)) return 0.0;
    for (int k = 0; k <= 8; k++) if (cabs(lookupA(T, lq - 2 * log(ye * (3 + k / 8.0)), 0)) > 1e-12 * amax) return 0.0;
    return APANF * ye;
}
/* 2 int_{ya}^{yz} e^{i s y^2} A(lq - 2 log y) dy (A' + i B with der) by Gauss panels of 16 points, each at most a quarter of the
 * chirp's half period (pi/(4 |s| y)) and a quarter of the table's leaf at its start wide; stops once |A| has stayed below 1e-12
 * of its largest for three panels (beyond, A falls like e^{-b y^2}) (apanels) */
static cdouble apanels(const par_tab *T, double lq, double s, int der, double ya, double yz)
{
    const grule *R = gaussn(16); cdouble acc = DZERO; double amax = 0.0, a = ya; int nq = 0;
    while (a < yz) {
        double L = lq - 2 * log(a), wl = 1.0;
        if (LG0 <= L && L < LTOP) { int c = (int) floor((L - LG0) / WF) + 1; if (T->map[c - 1] != 0) wl = T->w.v[T->map[c - 1] - 1]; }
        double h = dmin(dmin(M_PI / (4 * fabs(s) * dmax(a, 1.0)), a * wl / 4), yz - a), hh = h / 2, mid = a + hh, pm = 0.0;
        cdouble t = DZERO;
        for (int g = 0; g < R->n; g++) {
            double y = mid + hh * R->x[g]; cdouble v = lookupA(T, lq - 2 * log(y), der);
            t = cadd(t, cmul(cscale(R->w[g], cis_(s * y * y)), v)); pm = jmax(pm, cabs(v));
        }
        acc = cadd(acc, cscale(hh, t)); amax = jmax(amax, pm);
        nq = pm < 1e-12 * amax ? nq + 1 : 0;
        if (nq >= 3) break;
        a += h;
    }
    return cscale(2, acc);
}
/* the turning side away from x* (mode 2), the part of A: 2 by panels (apanok), 1 by the DE tail, 0 by the rule with Euler, the
 * table extended to what that rule reads (prefill makes the same decision first, so that the tables are filled serially) */
static int adecide(par_law *Q, const yplan_t *P)
{
    const par_yn *Y = P->Y; double ybe = exp((P->lqe - P->T->lb) / 2);
    if (apanok(Q, P->T, P->lqe, Y, ybe, P->hi)) return 2;
    int ade = ybe < 0.9 * Y->edges[Y->ne - 1] && !aosc(P->T, P->lqe, Y, ybe);
    if (!ade) ensure(Q, P->T, P->lqe - Y->ylog[Y->n - 1] - 1e-9, P->hi);
    return ade;
}
static double yint(par_law *Q, double q, int sg, int der)
{
    yplan_t P; yplan(Q, q, sg, &P);
    ensure(Q, P.T, P.lo, P.hi);
    cdouble J;
    if (P.mode == 0) J = yraw(P.T, P.lq, sg, der, 0, P.Y, INFINITY);
    else {
        const par_tab *T = P.T; double yb = exp((P.lq - T->lb) / 2);
        if (P.mode == 2 && yb >= P.YS->edges[P.YS->ne - 1]) {
            /* (S's rule ends before the break's image (nhfor): it integrates S = Psi as if there were no break, and A, which is
             * zero up to the break, is left out with it; A's own rule, sized by its image sqrt|mu| y_b, may reach the break
             * where S's does not, and A's part was then added without S's jump that cancels it) */
            J = yraw(T, P.lq, sg, der, 0, P.YS, yb);
        } else {
            /* (the decisions for A's part first, as in Julia: the table extended before) */
            double yz1 = P.mode == 1 ? apanok1(Q, P.T, P.lq, P.mu, P.Y, yb, P.hi) : 0.0;
            int ade = P.mode == 2 ? adecide(Q, &P) : 0;
            J = sde(Q) && yb < 0.9 * P.YS->edges[P.YS->ne - 1] ? yheadtail(T, P.lq, sg, der, 0, P.YS, yb) : yraw(T, P.lq, sg, der, 0, P.YS, yb);
            if (P.mode == 1) J = cadd(J, yz1 > 0 ? apanels(T, P.lq, P.mu, der, yb, yz1) : yrawA_near2(T, P.lq, P.mu, der, P.Y));
            else {
                double ybe = exp((P.lqe - T->lb) / 2); int se = P.mu >= 0 ? 1 : -1;
                cdouble JA = ade == 1 ? yheadtail(T, P.lqe, se, der, 1, P.Y, ybe) : ade == 2 ? apanels(T, P.lqe, se, der, ybe, APANF * P.Y->edges[P.Y->ne - 1]) :
                             yraw(T, P.lqe, se, der, 1, P.Y, ybe);
                J = cadd(J, cdivr(JA, sqrt(fabs(P.mu))));
            }
        }
    }
    return cimag(cmul(cis_(-sg * M_PI / 4), J)) / pow(M_PI, 1.5);
}
static int side(double q) { return q > 0 ? -1 : 1; }
static double fcdf(par_law *Q, double q) { return 0.5 - yint(Q, q, side(q), 0); }
static double fpdf(par_law *Q, double q) { return -2 / q * yint(Q, q, side(q), 1); }

/* ------------------------------------------------------------------ the front end ---------------------------------- */
static double clenshaw(const double *c, int n, double x)
{
    double b1 = 0.0, b2 = 0.0;
    for (int j = n - 1; j >= 1; j--) { double t = 2 * x * b1 - b2 + c[j]; b2 = b1; b1 = t; }
    return x * b1 - b2 + c[0];
}
/* the Chebyshev series of F and f on [-QG, QG] through the formula's values at NGAP nodes, checked at q = +-0.03, +-0.07 and
 * refitted with 2 NGAP and 4 NGAP nodes when off by more than 1e-12 in F or 1e-10 max(1, |f|) in f (gapfit!) */
static void gapfit(par_law *Q)
{
    double xc[4] = {-0.07, -0.03, 0.03, 0.07}, Fc[4], fc[4];
    for (int k = 0; k < 4; k++) { Fc[k] = fcdf(Q, xc[k]); fc[k] = fpdf(Q, xc[k]); }
    for (int n = NGAP; n <= 4 * NGAP; n *= 2) {
        double *x = malloc(n * sizeof(double)), *F = malloc(n * sizeof(double)), *f = malloc(n * sizeof(double));
        for (int k = 0; k < n; k++) { x[k] = QG * cos(M_PI * (k + 0.5) / n); F[k] = fcdf(Q, x[k]); f[k] = fpdf(Q, x[k]); }
        free(Q->gapF); free(Q->gapf);
        Q->gapF = malloc(n * sizeof(double)); Q->gapf = malloc(n * sizeof(double)); Q->ngap = n;
        for (int j = 0; j < n; j++) {
            double sF = 0, sf = 0;
            for (int k = 0; k < n; k++) { double cm = (j == 0 ? 1.0 : 2.0) / n * cos(M_PI * j * (k + 0.5) / n); sF += cm * F[k]; sf += cm * f[k]; }
            Q->gapF[j] = sF; Q->gapf[j] = sf;
        }
        free(x); free(F); free(f);
        double eF = 0, ef = 0;
        for (int k = 0; k < 4; k++) {
            eF = dmax(eF, fabs(clenshaw(Q->gapF, n, xc[k] / QG) - Fc[k]));
            ef = dmax(ef, fabs(clenshaw(Q->gapf, n, xc[k] / QG) - fc[k]) / dmax(1.0, fabs(fc[k])));
        }
        if (eF <= 1e-12 && ef <= 1e-10) break;
    }
}
static int ingap(double q) { return fabs(q) < QG / 2; }
/* the guard: has the table of q's side left Psi unresolved beyond UNRESMAX where the value at q reads it, or,
 * with a fixed start, has a node's exponent from the stored coefficients differed from the linear system's by more than
 * CHKMAX, or the transform's modulus from them exceeded one by more than PHIMAX (expchk)?  The first measures the smoothness
 * of the table and does not see an error of the transform that varies smoothly (a fixed start with two breaks or more until
 * 19 December 2026: errors of order one in F at an indicator of zero); the other two look at the transform itself, at the
 * set-up of the law.  (A NaN trips each) */
static int nodesok(const par_law *Q) { return Q->chk <= CHKMAX && Q->lphi <= PHIMAX; }
/* has any base interval built so far been left unresolved?  (If not, no value need look further.) (anyunres) */
static int anyunres(const par_law *Q)
{
    if (!nodesok(Q)) return 1;
    for (int i = 0; i < 2; i++) if (Q->tabs[i] && !(Q->tabs[i]->unres <= UNRESMAX)) return 1;
    return 0;
}
/* fills the table where the value at q (not in the gap) reads it: that stretch of L into *lo, *hi, the further reach of the turning
 * side's rules (yint) included (yreach!) */
static void yreach(par_law *Q, double q, double *lo, double *hi)
{
    yplan_t P; yplan(Q, q, side(q), &P); ensure(Q, P.T, P.lo, P.hi);
    *lo = P.lo; *hi = P.hi;
    double yb = exp((P.lq - P.T->lb) / 2);
    if (P.mode == 1) {                               /* (the panels near x* read A further down in L) */
        double yz = apanok1(Q, P.T, P.lq, P.mu, P.Y, yb, P.hi);
        if (yz > 0) *lo = dmin(*lo, P.lq - 2 * log(yz));
    } else if (P.mode == 2 && !(yb >= P.YS->edges[P.YS->ne - 1])) {      /* (the panels, and the rule with Euler, as well) */
        int ade = adecide(Q, &P);
        if (ade == 2) *lo = dmin(*lo, P.lqe - 2 * log(APANF * P.Y->edges[P.Y->ne - 1]));
        else if (ade == 0) *lo = dmin(*lo, P.lqe - P.Y->ylog[P.Y->n - 1] - 1e-9);
    }
}
/* has the value at q (not in the gap) read a base interval left unresolved?  Only the intervals that q itself reads count, so that
 * the answer does not depend on the arguments asked for before (unresolved) */
static int unresolved(par_law *Q, double q)
{
    if (!nodesok(Q)) return 1;
    const par_tab *T = Q->tabs[side(q) > 0 ? 0 : 1];
    if (!T || T->unres <= UNRESMAX) return 0;
    if (isnan(T->unres)) return 1;
    double lo, hi; yreach(Q, q, &lo, &hi);
    int b1 = iclamp(ssl(BASES, NB + 1, lo), 1, NB), b2 = iclamp(ssl(BASES, NB + 1, dmin(hi, T->ltop - 1e-9)), 1, NB);
    for (int b = b1; b <= b2; b++) if (!(T->ub[b - 1] <= UNRESMAX)) return 1;
    return 0;
}
/* a fixed start: is a base interval of the table that the value at q reads left unresolved?  They are filled one after the other (the monotone
 * side's middle ones together, a batch) and the first such one ends it, so that a law is refused in a fraction of the time the whole table
 * takes, which, unresolved, is filled to the last depth everywhere (stuck) */
static int stuck(par_law *Q, double q)
{
    if (Q->g02 == 0) return 0;
    yplan_t P; yplan(Q, q, side(q), &P); par_tab *T = P.T; int bs[NB], n = 0, all = 1;
    int b1 = iclamp(ssl(BASES, NB + 1, P.lo), 1, NB) - 1, b2 = iclamp(ssl(BASES, NB + 1, dmin(P.hi, T->ltop - 1e-9)), 1, NB) - 1;
    for (int b = b1; b <= b2; b++) { if (!T->built[b]) all = 0; else if (!(T->ub[b] <= UNRESMAX)) return 1; }
    if (all) return 0;
    if (batchable(Q) && !T->turn) { for (int b = b1; b <= b2; b++) if (!T->built[b] && BASES[b] >= -5.0 && BASES[b + 1] <= LTOP0) bs[n++] = b; buildbases(Q, T, n, bs); }
    for (int b = b2; b >= b1; b--) { buildbase(Q, T, b); if (!(T->ub[b] <= UNRESMAX)) return 1; }
    return 0;
}
/* the same for the series on the gap: the nodes of gapfit, on both sides (gapunres) */
static int gapunres(par_law *Q)
{
    if (!anyunres(Q)) return 0;
    for (int k = 0; k < NGAP; k++) if (unresolved(Q, QG * cos(M_PI * (k + 0.5) / NGAP))) return 1;
    return 0;
}
double par_unres(const par_law *Q, int sg) { const par_tab *T = Q->tabs[sg > 0 ? 0 : 1]; return T ? T->unres : 0.0; }
/* (for the tests: the whole table of the side filled, and how many of its leaves have 65 points) */
int par_leaves65(par_law *Q, int sg)
{
    par_tab *T = tabof(Q, sg); int k = 0; ensure(Q, T, LG0, LTOP);
    for (int i = 0; i < T->mt.n; i++) k += T->mt.v[i] == MTF * 64 + 1;
    return k;
}
int par_nodesok(const par_law *Q) { return nodesok(Q); }
double par_chk(const par_law *Q) { return Q->chk; }
double par_lphi(const par_law *Q) { return Q->lphi; }
/* which of the guard's checks failed, for the warning (guardwhy) */
void par_guardwhy(const par_law *Q, char *buf, size_t len)
{
    const char *w[3]; int n = 0;
    for (int k = 0; k < 2; k++) if (Q->tabs[k] && !(Q->tabs[k]->unres <= UNRESMAX)) { w[n++] = "leaves its table unresolved"; break; }
    if (Q->chk == INFINITY) w[n++] = "needs exponentials beyond the range of double precision";
    else if (!(Q->chk <= CHKMAX)) w[n++] = "does not reproduce the fixed start's exponent at its nodes";
    if (!(Q->lphi <= PHIMAX)) w[n++] = "has a transform of modulus above one";
    if (n == 0) { snprintf(buf, len, "does not pass its checks"); return; }
    size_t o = 0; buf[0] = 0;
    for (int k = 0; k < n && o < len; k++) o += (size_t) snprintf(buf + o, len - o, "%s%s", k ? " and " : "", w[k]);
}

/* the guard: a value the formula does not take (unresolved), by a fixed rule from the old engines (handval; dfl_par_api.c) */
int par_hand(par_law *Q, int kind, double q, double *v, char *err, size_t errlen);
static int pcdf(par_law *Q, double q, double *out, char *err, size_t errlen)
{
    if (isnan(q)) { *out = NAN; return 0; }
    if (q == -INFINITY) { *out = 0.0; return 0; }
    if (q == INFINITY) { *out = 1.0; return 0; }
    if (!nodesok(Q)) return par_hand(Q, 2, q, out, err, errlen);      /* (at once: no table is filled) */
    if (ingap(q)) {
        if (!Q->gapF) gapfit(Q);
        if (gapunres(Q)) return par_hand(Q, 2, q, out, err, errlen);
        *out = clenshaw(Q->gapF, Q->ngap, q / QG); return 0;
    }
    if (stuck(Q, q)) return par_hand(Q, 2, q, out, err, errlen);
    double v = fcdf(Q, q);
    if (unresolved(Q, q)) return par_hand(Q, 2, q, out, err, errlen);
    *out = v; return 0;
}
static int ppdf(par_law *Q, double q, double *out, char *err, size_t errlen)
{
    if (isnan(q)) { *out = NAN; return 0; }
    if (isinf(q)) { *out = 0.0; return 0; }
    if (!nodesok(Q)) return par_hand(Q, 1, q, out, err, errlen);      /* (at once: no table is filled) */
    if (ingap(q)) {
        if (!Q->gapF) gapfit(Q);
        if (gapunres(Q)) return par_hand(Q, 1, q, out, err, errlen);
        *out = clenshaw(Q->gapf, Q->ngap, q / QG); return 0;
    }
    if (stuck(Q, q)) return par_hand(Q, 1, q, out, err, errlen);
    /* (numerator of rank one, c0 > 0: the density is infinite at x* = -2 sqrt(lam c0), where the chirp's frequency vanishes) */
    if (Q->c0 > 0 && Q->r == 1 && fabs(q + 2 * sqrt(Q->lam * Q->c0)) <= 1e-12 * fabs(q)) { *out = INFINITY; return 0; }
    double v = fpdf(Q, q);
    if (unresolved(Q, q)) return par_hand(Q, 1, q, out, err, errlen);
    *out = v; return 0;
}
/* fill, serially, the lazy tables (and the gap series) that the values at qs need (prefill!) */
static void prefill(par_law *Q, int n, const double *qs)
{
    for (int i = 0; i < n; i++) {
        double q = qs[i]; if (!isfinite(q)) continue;
        if (ingap(q)) { if (!Q->gapF) gapfit(Q); }
        else { double lo, hi; yreach(Q, q, &lo, &hi); }
    }
}
/* the formula's own values at q, never handed on, and ok[i]: does the guard take the one at q[i], judged by the base intervals of
 * the table that this argument reads (unresolved): the use of a panel of the shortcuts is a matter of the law and the panel, not of
 * the calls before */
typedef struct { par_law *Q; int kind; const double *q; double *out; } pv_ctx;
static void po_body(int i, void *v)
{
    pv_ctx *c = v; double q = c->q[i]; par_law *Q = c->Q;
    if (ingap(q)) c->out[i] = clenshaw(c->kind == 2 ? Q->gapF : Q->gapf, Q->ngap, q / QG);
    else c->out[i] = c->kind == 2 ? fcdf(Q, q) : fpdf(Q, q);
}
void par_values_own(par_law *Q, int kind, int n, const double *q, double *out, char *ok)
{
    prefill(Q, n, q);
    for (int i = 0; i < n; i++) ok[i] = isfinite(q[i]) && !(ingap(q[i]) ? gapunres(Q) : unresolved(Q, q[i]));
    pv_ctx c = {Q, kind, q, out};
    if (dfl_nworkers() > 1 && n >= PAR_NTHR) dfl_parfor(n, po_body, &c); else for (int i = 0; i < n; i++) po_body(i, &c);
}
static void pv_body(int i, void *v)
{
    pv_ctx *c = v; char e[8];
    if (c->kind == 2) pcdf(c->Q, c->q[i], &c->out[i], e, sizeof e); else ppdf(c->Q, c->q[i], &c->out[i], e, sizeof e);
}
int par_values(par_law *Q, int kind, int n, const double *q, double *out, char *err, size_t errlen)
{
    if (dfl_nworkers() > 1 && n >= PAR_NTHR && nodesok(Q)) {
        prefill(Q, n, q);
        /* (a guard that has tripped hands values on to an engine and counts them: then serially) */
        if (!anyunres(Q)) {
            pv_ctx c = {Q, kind, q, out};
            dfl_parfor(n, pv_body, &c);
            return 0;
        }
    }
    for (int i = 0; i < n; i++) if ((kind == 2 ? pcdf : ppdf)(Q, q[i], &out[i], err, errlen)) return 1;
    return 0;
}
/* the p-quantile: a bracket by steps that double from x0, then Newton's method on pcdf with ppdf, safeguarded by bisection
 * (pquantile) */
int par_quantile1(par_law *Q, double p, double x0, double tol, double *xo, char *err, size_t errlen)
{
    if (p <= 0 || p >= 1) { *xo = p <= 0 ? -INFINITY : INFINITY; return 0; }
    double x = x0, F, f;
    if (pcdf(Q, x, &F, err, errlen)) return 1;
    F -= p;
    if (F == 0) { *xo = x; return 0; }
    double lo = F < 0 ? x : -INFINITY, hi = F < 0 ? INFINITY : x, step = 1.0;
    while (!(isfinite(lo) && isfinite(hi))) {
        double xn = isfinite(lo) ? lo + step : hi - step; step *= 2;
        if (fabs(xn) > 1e7) { *xo = NAN; return 0; }
        double Fn; if (pcdf(Q, xn, &Fn, err, errlen)) return 1;
        Fn -= p;
        if (Fn == 0) { *xo = xn; return 0; }
        if (Fn < 0) lo = xn; else hi = xn;
    }
    x = (lo + hi) / 2;
    for (int it = 1; it <= 200; it++) {
        if (pcdf(Q, x, &F, err, errlen)) return 1;
        F -= p;
        if (F == 0) { *xo = x; return 0; }
        if (F < 0) lo = x; else hi = x;
        if (ppdf(Q, x, &f, err, errlen)) return 1;
        double xn = f > 0 ? x - F / f : NAN;
        /* (converged: at the root the rounding may put the last step just outside the bracket, and the midpoint would lead away) */
        if (isfinite(f) && fabs(xn - x) < tol * dmax(1.0, fabs(x))) { *xo = xn; return 0; }
        if (!(isfinite(xn) && lo < xn && xn < hi)) xn = (lo + hi) / 2;
        if (fabs(xn - x) < tol * dmax(1.0, fabs(x)) || hi - lo < tol * dmax(1.0, fabs(x))) { *xo = xn; return 0; }
        x = xn;
    }
    *xo = x; return 0;
}

/* ------------------------------------------------------------------ the setup (parab2) ----------------------------- */
static int is_trend_p(const dfl_design *D, int p)
{
    int K = p + 1, deg = p > 0 ? p : 0;
    if (D->first || D->loc || D->K != K || D->np != 1 || D->br[0] != 0 || D->br[1] != 1 || D->deg != deg) return 0;
    for (int i = 0; i < K; i++) for (int k = 0; k <= deg; k++) if (D->C[i * (deg + 1) + k] != (k == i ? 1.0 : 0.0)) return 0;
    return 1;
}
/* the classical case of a design and start (classical_case of merged.jl): 1, 2, 3 for trend(-1), trend(0), trend(1) with
 * least squares detrending (any start), 4 for trend(1) GLS-detrended at cbar = -13.5 with a zero start; 0 otherwise */
int par_classical_model(const dfl_design *D, int start, double gls)
{
    for (int p = -1; p <= 1; p++) {
        if (!is_trend_p(D, p)) continue;
        if (isnan(gls)) return p + 2;
        if (p == 1 && start == DFL_START_ZERO && gls == DFL_CBAR_GLS) return 4;
        return 0;
    }
    return 0;
}
static void blocks_free(par_law *Q)
{
    if (Q->tw) { det_twork_free(Q->tw); free(Q->tw); Q->tw = NULL; }
    det_tree_free(Q->tree); Q->tree = NULL;
}
void par_law_free(par_law *Q)
{
    if (!Q) return;
    blocks_free(Q);
    free(Q->edges); free(Q->z); free(Q->E); free(Q->LE); free(Q->C); free(Q->N);
    tab_free(Q->tabs[0]); tab_free(Q->tabs[1]);
    free(Q->gapF); free(Q->gapf); free(Q->fslot); free(Q->fz); free(Q->fE); free(Q->fC); free(Q->fN); free(Q->mu0);
    free(Q->xwown); free(Q->pkY); free(Q->pkR); free(Q->pkok);
    dfl_design_free(&Q->D); free(Q->vbr); free(Q->vom); free(Q->vc);
    if (Q->hasMo) det_model_free(&Q->Mo);
    if (Q->P) det_prep_release(Q->P);
    if (Q->VM) det_vol_release(Q->VM);
    par_fit_free(Q->fits[0]); par_fit_free(Q->fits[1]); free(Q);
}
/* the Newton step P(s)/P'(s) for the polynomial of the column Cj (r + 1 coefficients) */
static inline cdouble newtonstep(const cdouble *Cj, int r, cdouble s)
{
    cdouble Pv = Cj[r], Pd = DZERO;
    for (int m = r; m >= 1; m--) { Pd = cadd(cmul(Pd, s), Pv); Pv = cadd(cmul(Pv, s), Cj[m - 1]); }
    return cdiv(Pv, Pd);
}
/* the peak's root at every node of the grid (laws with the peak above the unit root, c > 0; otherwise none): the root
 * s_1 = 1/mu_1 of P(s) of least modulus (Newton from -C_0/C_1), as z^2 mu_1, and the coefficients of R(s) = P(s)/(1 - mu_1 s)
 * (deflated from the top, where the division by the large mu_1 is stable); a panel is ok where Newton settles and mu_1
 * dominates the other roots at its 16 nodes (Fujiwara's bound on them from R's coefficients).  Above |t| ~ Rt that root
 * behaves like c/t, a double pole of the coefficients at z = 0, which degree 15 interpolates to 5e-11 relative, while P is
 * near zero at the peak; z^2 mu_1 and R interpolate to rounding (pansplit) (peakroots) */
static int peakroots(par_law *Q)
{
    int r = Q->r, n = Q->nz, np = n / NG;
    if (!(Q->cpk > 0 && r >= 1)) return 0;
    Q->pkY = malloc(n * sizeof(cdouble)); Q->pkR = calloc((size_t) r * n, sizeof(cdouble)); Q->pkok = malloc(np > 0 ? np : 1);
    if (!Q->pkY || !Q->pkR || !Q->pkok) return 1;
    memset(Q->pkok, 1, np);
    for (int j = 0; j < n; j++) {
        int p = j / NG; const cdouble *Cj = Q->C + (size_t) (r + 1) * j;
        cdouble s = cdiv(cneg(Cj[0]), Cj[1]); int good = 0;
        for (int it = 0; it < 40; it++) {
            cdouble ds = newtonstep(Cj, r, s); s = csub(s, ds);
            if (!cisfinite(s)) break;
            if (cabs(ds) <= 1e-12 * cabs(s)) { s = csub(s, newtonstep(Cj, r, s)); good = cisfinite(s); break; }   /* (one step more: to rounding) */
        }
        if (!good) { Q->pkok[p] = 0; Q->pkY[j] = DZERO; continue; }
        cdouble mu = cinv(s), *R = Q->pkR + (size_t) r * j;
        Q->pkY[j] = cscale(Q->z[j] * Q->z[j], mu);
        R[r - 1] = cdiv(cneg(Cj[r]), mu);
        for (int m = r; m >= 2; m--) R[m - 2] = cdiv(csub(R[m - 1], Cj[m - 1]), mu);
        double B = 0.0;
        for (int m = 1; m <= r - 1; m++) B = dmax(B, pow(cabs(R[m]), 1.0 / m));
        if (!(2 * B <= PKDOM * cabs(mu))) Q->pkok[p] = 0;
    }
    return 0;
}
/* the largest |c gamma0| (int delta_0^2)^{1/2} (with regimes over omega_1) of GLS detrending with a fixed start that is in the
 * denominator (model_gls_fixed), for c0 = 0 and for c0 != 0; for an intercept delta_0 = 1.  Up to it the values that pass the
 * guards are within 1e-5 of the inversion on paths; beyond, with c0 != 0, F was off by up to 6e-4 on the turning side without
 * a sign (GLS_FIXED_CG, GLS_FIXED_CG0 of DFPar.jl) */
#define GLS_FIXED_CG 200.0
#define GLS_FIXED_CG0 50.0
/* the half periods of the rule in y with a fixed start at g (units of the first regime's standard deviation), and how far out the mass
 * of T lies.  Where T is concentrated, about m with a spread sd << |m|, Psi(q^2/(4 y^2)) has a factor exp(-i y^2 (m/q)^2), which at q
 * near m cancels the turning of the kernel, and the integrand dies out only like exp(-2 (sd (m/q)^2 y^2/m)^2): Euler's averages of a
 * rule that ends before it see no alternating series.  To 1e-13 at (m/q)^2 y^2 = 3.9 |m|/sd.  For a large g, T = z1 + (c - c0) sqrt(V)
 * with sqrt(V) = a^(1/2) g + z2, a = int e^{2cr} dr, z1 and z2 normal, so with b = 2c and d = c - c0: m = d a^(1/2) g and
 * sd^2 = 1 + 2 d (e^b/a - 1)/b + d^2 (1 + e^b - 2 e^b/a)/b^2; with g^2 + 1 for g^2 the mass of a zero start is covered too, whose 64
 * half periods are enough down to c = -500.  With trend functions T is less concentrated, and the length of no terms is enough.  The
 * mass of T itself lies at |c - c0| vm^(1/2), vm the mean of V, the start's part included (nhstart) */
static void yreachlen(par_law *Q, double n)
{
    Q->nc = (int) ceil(dmin(3.9 * n / M_PI, NHMAX - 21.0));
    Q->nh = iclamp(32 * ((Q->nc + 21 + 31) / 32), NHALF, NHMAX);
}
static void nhstart(par_law *Q, int nc, const double *c, double g)
{
    double n = 0.0, lo = INFINITY, hi = 0.0;
    for (int i = 0; i < nc; i++) {
        double b = 2 * c[i], d = c[i] - Q->c0, a = fabs(b) < 1e-4 ? 1.0 : expm1(b) / b;
        double c1 = fabs(b) < 1e-4 ? 0.5 : (exp(b) / a - 1) / b, v2 = fabs(b) < 1e-2 ? 1.0 / 3 : (1 + exp(b) - 2 * exp(b) / a) / (b * b);
        n = dmax(n, fabs(d) * sqrt(a * (1 + g * g)) / sqrt(dmax(1 + 2 * d * c1 + d * d * v2, SDMIN)));
        lo = dmin(lo, fabs(d)); hi = dmax(hi, fabs(d));
    }
    yreachlen(Q, n); Q->mlo = lo * sqrt(Q->vm); Q->mt = hi * sqrt(Q->vm);
}
/* the same with the start in the denominator (GLS detrending, model_gls_fixed) and c0 != 0: the start stays in V, U is not near c V,
 * and T = U/sqrt(V) - c0 sqrt(V) lies about |c0| vm^(1/2), up to U/sqrt(V), of the order |g|/2, with the spread
 * |c0| sd(V)/(2 vm^(1/2)), sd(V) from the modulus of the transform near zero (nhgls) */
static int nhgls(par_law *Q, double g)
{
    double vm = Q->vm, t = 0.1 / vm, z = sqrt(t); cdouble ld, cf;
    if (startdata(Q, 1, &z, &ld, &cf, NULL, NULL)) return 1;
    double vv = dmax(creal(ld) - 2 * g * g * creal(cf), 0.0) / (t * t), m = fabs(Q->c0) * sqrt(vm), sd = sqrt(sq(Q->c0) * vv / (4 * vm) + SDMIN);
    yreachlen(Q, m / sd); Q->mlo = dmax(m - g / 2, 0.0); Q->mt = m + g / 2;
    return 0;
}
/* the same above the unit root: the factor dies out later than the two formulas say (F at q between zero and the mass was off by up to 3e-7 with
 * 25 half periods, and with fewer the half periods of the factor were not merged in at all), so from NCUP half periods on twice as many, and at
 * least as many as are merged in.  With the start in the denominator (shifted: GLS detrending) the mass lies at m = E U/(E V)^{1/2} - c0 (E V)^{1/2},
 * the means from the node nearest to 1e-3 sqrt(R_t): U is near c V there, |c0| (E V)^{1/2} is not near m, and the merged half periods were the
 * wrong ones (F off by up to 3e-4).  For large c the two terms nearly cancel: m to 1/500 of them (nhup) */
static void nhup(par_law *Q, int shifted)
{
    if (Q->nc >= NCUP) Q->nc = imax(2 * Q->nc, NCCHIRP + 1);
    if (shifted) {
        int k = 0; double zt = 1e-3 * sqrt(Q->Rt), sv = sqrt(Q->vm);
        for (int i = 1; i < Q->nz; i++) if (fabs(Q->z[i] - zt) < fabs(Q->z[k] - zt)) k = i;
        double m = fabs(Q->g02 * creal(cdiv(Q->N[(size_t) Q->rr * k], Q->C[(size_t) (Q->r + 1) * k])) / sv - Q->c0 * sv), er = fabs(Q->c0) * sv / 500;
        Q->mlo = dmax(m - er, 0.0); Q->mt = m + er;
    }
}
/* the law of (D, c, a): the checks of the arguments are the caller's (dfl_par_api.c); here the model (the engine's with its
 * start, or the volatility model) and the grid (parab2) */
int par_law_build(const dfl_design *D, double c, const par_args_t *a, par_law **out, char *err, size_t errlen)
{
    par_init();
    *out = NULL;
    par_law *Q = calloc(1, sizeof *Q);
    if (!Q) { snprintf(err, errlen, "out of memory"); return 1; }
    if (dfl_design_copy(D, &Q->D)) { free(Q); snprintf(err, errlen, "out of memory"); return 1; }
    Q->c = c; Q->c0 = a->c0; Q->c0id = a->c0; Q->start = a->start; Q->gamma0 = a->gamma0; Q->gls = a->gls;
    double cmin = c;
    if (a->vol) {
        const dfl_vol *v = a->vol; int k = v->nreg;
        Q->hasvol = 1; Q->vol.nreg = k;
        if (k > 1) { Q->vbr = malloc((k - 1) * sizeof(double)); memcpy(Q->vbr, v->breaks, (k - 1) * sizeof(double)); }
        if (v->omega) { Q->vom = malloc(k * sizeof(double)); memcpy(Q->vom, v->omega, k * sizeof(double)); }
        if (v->c) { Q->vc = malloc(k * sizeof(double)); memcpy(Q->vc, v->c, k * sizeof(double)); for (int i = 0; i < k; i++) cmin = i == 0 ? v->c[0] : dmin(cmin, v->c[i]); }
        Q->vol.breaks = Q->vbr; Q->vol.omega = Q->vom; Q->vol.c = Q->vc;
    }
    Q->cminv = cmin;
    /* the model: the volatility model (several regimes) or the engine's model with its start */
    double cc = c;
    /* the merged blocks for every law, one regime (cut into pieces like any other) or many, with every start and detrending; without
     * PAR_FAST_BLOCKS the closed form of one regime, a check (blockmodel; the one circle of before for a fixed start's numerator, a test
     * switch, is the route without them) */
    int blocks = (FAST & PAR_FAST_BLOCKS) && !(a->start == DFL_START_FIXED && a->gamma0 != 0 && !NCIRC);
    if (a->vol) {
        dfl_det_opts o; dfl_det_defaults(&o);
        o.c0 = a->c0; o.start = a->start; o.gamma0 = a->gamma0; o.gls = a->gls; o.vol = a->vol;
        double c1 = c;
        if (det_vol_args("dist_cdf", D, c, &o, 0, blocks ? 3 : 1, &Q->VM, &c1, err, errlen)) { par_law_free(Q); return 1; }
        if (!Q->VM) cc = c1;
    }
    if (blocks && !Q->VM) {
        if (det_tree_model(D, NULL, &cc, a->start, a->gamma0, a->gls, &Q->VM, err, errlen)) { par_law_free(Q); return 1; }
        if (Q->VM) Q->one = 1;
    }
    if (!Q->VM) {
        if (!(Q->P = det_prep_cached(D, a->gls, err, errlen))) { par_law_free(Q); return 1; }
        if (det_model_make(Q->P, a->start, a->gamma0, &Q->Mo, err, errlen)) { par_law_free(Q); return 1; }
        Q->hasMo = 1; Q->r = Q->Mo.r; Q->cc = cc;
    } else { Q->r = Q->VM->r; Q->cc = Q->one ? cc : 0.0; }
    Q->rr = imax(Q->r, 1);
    int fixed = law_fixed(Q);
    const det_model *Mi = law_mo(Q);
    Q->g02 = fixed ? Mi->g0 * Mi->g0 : 0.0;
    Q->lam = 0.5 + (fixed ? Mi->kappa * Q->g02 : 0.0);
    /* a fixed start: finer panels from |c g0| = 25 and from |c g0| = 80, and the transforms at every node from |c g0| = 25.
     * With regimes the start counts in units of the standard deviation of the first one, gamma0/omega_1, the finer panels
     * without the interpolation in z^2 are taken always, and the finest from 60 on (by the thresholds above one law in a
     * hundred with |c| gamma0/omega_1 <= 25 was left unresolved, with F off by up to 7e-2) */
    double cg = fixed ? fabs(cmin * Mi->g0) / (Q->VM ? Q->VM->om[0] : 1.0) : 0.0;
    int shifted = fixed && Mi->cq != 0;              /* (GLS detrending, the start in the denominator: model_gls_fixed) */
    if (shifted) {
        /* (the norm of B y - bq/2 = s: |s|^2 = int delta_0^2) */
        int N = Mi->N; double nn = 0, cgm = a->c0 == 0 ? GLS_FIXED_CG : GLS_FIXED_CG0;
        for (int i = 0; i < N; i++) { double t = -Mi->bq[i] / 2; for (int j = 0; j < N; j++) t += Mi->P->B[i + (size_t) j * N] * Mi->yb[j]; nn += t * t; }
        double cgd = cg * sqrt(nn);
        if (!(cgd <= cgm * (1 + 1e-12))) {                           /* (a value at the limit itself, up to rounding) */
            snprintf(err, errlen, "GLS detrending with a fixed start and trend functions that do not vanish at the origin: the largest |c| times |gamma0| (int delta_0^2)^{1/2}, delta_0 the function of the span that is one at the origin (with regimes over omega_1), must be at most %g, and %g with c0 != 0; it is %.4g here",
                     GLS_FIXED_CG, GLS_FIXED_CG0, cgd);
            par_law_free(Q); return 1;
        }
    }
    int regs = Q->VM && !Q->one;
    int lvl = cg >= (regs ? 60 : 80) ? 2 : cg >= 25 || (fixed && regs) ? 1 : 0;
    int gsub = !fixed ? 1 : (lvl == 0 ? 2 : lvl == 1 ? 4 : 6);
    double ratio_up = lvl == 0 ? 1.5 : lvl == 1 ? 1.2 : 1.1, phmax = lvl == 0 ? 4.0 : lvl == 1 ? 2.0 : 1.0, zg = 2.0;
    int interp = lvl == 0;
    if (blocks && Q->VM && Q->VM->step) {
        Q->tree = det_tree_new(Q->VM, 1e-13); Q->tw = Q->tree ? calloc(1, sizeof *Q->tw) : NULL;
        if (!Q->tw || det_twork_init(Q->tw, Q->tree)) { par_law_free(Q); snprintf(err, errlen, "out of memory"); return 1; }
    }
    /* what a fixed start's phase asks of the grid (startphase): gv, the panels of the octaves from 2^GVO0 up */
    double cmax = fabs(c), g1 = fixed ? fabs(Mi->g0) / (regs ? Q->VM->om[0] : 1.0) : 0.0; const double *cv = Q->vc ? Q->vc : &Q->c; int ncv = Q->vc ? Q->vol.nreg : 1;
    if (Q->vc) { cmax = 0; for (int i = 0; i < ncv; i++) cmax = dmax(cmax, fabs(cv[i])); }
    gvlist gv = {NGVO, {0}}; int fine = 0, gx = 1, dbl = 1; for (int o = 0; o < NGVO; o++) gv.v[o] = 1;
    if (shifted) {
        /* the start adds Vm = g0^2 Im cf'(0) to the mean of V, and the transform the factor exp(i z^2 Vm) about: the geometric
         * panels end at z = 1 (above it grid2 counts that phase), the last of them with at most 6 radians of it */
        cdouble cf; if (startcf(Q, 1e-4, &cf)) { par_law_free(Q); snprintf(err, errlen, "the formula along parabolas: the transform failed near the origin"); return 1; }
        double Vm = Q->g02 * fabs(cimag(cf)) / 1e-4; zg = 1.0;
        for (int o = 0; o < NGVO; o++) gv.v[o] = (int) dclamp(ceil(2 * log(2) * Vm * pow(4.0, GVO0 + o + 1) / 6), 1, GSUBMAX);
    } else if (fixed) {
        double K[MAXGV], Kup, Km, crest;
        if (startphase(Q, 1e-13, cmax, !regs && cc > 0, K, &gv.n, &Kup, &crest)) { par_law_free(Q); snprintf(err, errlen, "the formula along parabolas: the transform failed on the grid of the start's phase"); return 1; }
        dbl = crest >= CRESTMIN;
        int low = dbl && crest < CRESTFINE;                 /* (where the crest counts, twice the resolution: the two exponents are large and nearly cancel) */
        Km = Kup; for (int o = 0; o < gv.n; o++) { Km = dmax(Km, K[o]); gv.v[o] = 1; }
        fine = dbl && (Km > STARTK || low);          /* (a law without a value: the coarsest grid will do) */
        if (fine) for (int o = 0; o < gv.n; o++) gv.v[o] = (int) dclamp(ceil(log(2) / 2 * sqrt(K[o] / (low ? STARTRES / 2 : STARTRES))), 1, low ? 10 * GSUBMAX : GSUBMAX);
        /* (above the unit root the peak at u_c lies in the octaves below as well, where the start's phase is small: 8 panels an octave everywhere) */
        if (fine && !regs && cc > 0) gsub = imax(gsub, low ? 2 * GSUBUP : GSUBUP);
    }
    if (shifted && !regs && cc > 0) ratio_up = dmin(ratio_up, RATIOGLS);
    for (int o = 0; o < gv.n; o++) gx = imax(gx, gv.v[o]);
    if ((gx > gsub || fine) && !shifted) interp = 0;
    Q->gsub = gsub; Q->xw = gsub == 1 ? XW1 : gsub == 2 ? XW2 : gsub == 4 ? XW4 : XW6;
    if (gsub != 1 && gsub != 2 && gsub != 4 && gsub != 6) {
        if (!(Q->xwown = malloc((size_t) gsub * NG * sizeof(double)))) { par_law_free(Q); snprintf(err, errlen, "out of memory"); return 1; }
        extweights(gsub, DEXT, Q->xwown); Q->xw = Q->xwown;
    }
    int gbad = grid2(Q, 1e-13, zg, ratio_up, phmax, NTAU, interp, gsub, shifted, &gv, fine, err, errlen);
    Q->nh = NHALF; Q->nc = 0; Q->mlo = Q->mt = 0;
    if (!gbad && shifted && a->c0 != 0) { if (nhgls(Q, fabs(Mi->g0))) { gbad = 1; snprintf(err, errlen, "the formula along parabolas: the transform failed near the origin"); } }
    else if (!gbad && fixed) nhstart(Q, ncv, cv, g1);
    if (!gbad && fixed) { double cx = cv[0]; for (int i = 1; i < ncv; i++) cx = dmax(cx, cv[i]); if (cx > 0) nhup(Q, shifted); }
    if (!dbl) Q->chk = INFINITY;                     /* (no value: nodesok, par_guardwhy) */
    blocks_free(Q);
    if (gbad) { par_law_free(Q); return 1; }
    Q->cpk = Q->VM && !Q->one ? 0.0 : dmax(cc, 0.0);
    if (peakroots(Q)) { par_law_free(Q); snprintf(err, errlen, "out of memory"); return 1; }
    Q->zm = fixed && Q->taum == 0 ? 1.0 : sqrt(Q->taum);
    Q->gmax = imax(gsub, Q->gmax);
    Q->nul = Q->lam + (Q->g02 == 0 || Q->r == 0 ? 0.0 : Q->g02 * cabs(Q->N[0]));
    Q->cmin = cmin * dmax(1.0, Q->g02);
    Q->model = (a->vol || Q->vc) ? 0 : par_classical_model(D, a->start == DFL_START_FIXED && a->gamma0 == 0 ? DFL_START_ZERO : a->start, a->gls);
    *out = Q;
    return 0;
}
/* the identity of the law, for the guard */
void par_law_ident(const par_law *Q, const dfl_design **D, double *c, int *start, double *gamma0, double *gls, const dfl_vol **vol, int *model)
{
    *D = &Q->D; *c = Q->c; *start = Q->start; *gamma0 = Q->gamma0; *gls = Q->gls; *vol = Q->hasvol ? &Q->vol : NULL; *model = Q->model;
}
void par_law_count(par_law *Q) { Q->neng++; }
double par_law_c0(const par_law *Q) { return Q->c0; }
void par_law_retain(par_law *Q) { Q->refs++; }
void par_law_release(par_law *Q) { if (Q && --Q->refs <= 0) par_law_free(Q); }

/* ------------------------------------------------------------------ a normal component: the shift of the argument ---- */
/* T = rho tau_c0 + rb Z (0 < rho < 1, rb = sqrt(1 - rho^2), Z standard normal and independent of (U, V)) is X_T/sqrt(V) with
 * X_T = rho (U - c0 V) + rb Z sqrt(V), whose joint characteristic function with V is
 *     phi_T(u, w) = M(i rho u, i (w - rho c0 u) - rb^2 u^2/2).
 * With u' = rho u its parabolic transform is that of tau_c0 at the shifted argument (om + i rb^2/2)/rho^2, less log rho (a
 * real constant, which the imaginary part of the formula does not see; the shift of the argument):
 *     P(T <= q) = the formula along parabolas at q/rho with Psi on the line Im om = eta = (1 - rho^2)/(2 rho^2),
 *     f_T(q)    = its density at q/rho, divided by rho, with dPsi/dL along that line (L = log|Re om|).
 * Psi is analytic in Im om > 0, continuous down to the real axis and grows like log|om|, so that on the line it is the
 * Poisson average of the real-axis transform, which the law tabulates already (no new transform evaluation):
 *     Psi(x + i eta) = (1/pi) int eta/((x - w)^2 + eta^2) Psi(w) dw.
 * The shifted Psi is tabulated in L = log|x| on each side of the line as the real one (lazy tables, monotone: no split, since
 * on the line the chirp of the turning side is a smooth function), its values from the Poisson average (spois) below
 * log(eta) + SLTAY and from the expansion in i eta/x (staylor) above; a value of F or f is then the formula's integral in y
 * (yraw) on that table, a few microseconds as for the t-ratio itself.  The Poisson average at x: on each side of the real
 * axis a fixed rule in L (Gauss panels of 16 nodes on the leaves of the real table, refined near log(eta) and where the
 * turning side's chirp e^{-i lam c0/w} turns fast; e^L Psi stored at its nodes); on the side of x with |x| >= SW_X eta the
 * kernel's poles at L = log|x| +- i atan(eta/|x|) are taken by panels graded toward log|x| in a window of the fixed panels
 * (the real table looked up at their nodes; the derivative there with dPsi/dL, by parts, so that nothing cancels); on the
 * turning side the chirp part e^{-i lam c0/w} A(w) on |w| < w_c by the double-exponential rule for Fourier integrals in
 * v = 1/|w| (derule; its nodes fixed, only the kernel taken per x).  A port of the section "a normal component: the shift of
 * the argument" of src/DFPar.jl (DFLimit.jl 3703a3f; there: F within 2e-12 of the inversion on two lines on 149 laws, f
 * within 1e-10). */
#define SLTAY 9.0                   /* the expansion in i eta/x above log(eta) + SLTAY (|eta/x| <= 1.2e-4) */
#define SLLOW 18.0                  /* the real tables read from log(eta) - SLLOW (below: the value there) */
#define SW_R 0.5                    /* the window's half-width in L about log|x| */
#define SW_X 2.0                    /* the window from |x| = SW_X eta */
#define SPHMAX 6.0                  /* the chirp's phase on a fixed panel at most */
/* the Poisson rule of one side sg of the real axis (PRule) */
typedef struct {
    int sg, np;
    double *pe;                       /* the np + 1 panel edges in L; panel p (from 0) holds the nodes NG p .. NG p + NG - 1 */
    double *w; cdouble *a;            /* the nodes w = sg e^L and the weights times e^L Psi(w)/pi */
    int nk; double *wk; cdouble *ck;  /* the turning side's chirp part on |w| < w_c: the nodes and the weights times A/v^2/pi */
} sprule;
struct par_slaw {
    par_law *Q; double rho, eta;
    sprule R[2];                      /* [w > 0, w < 0] */
    par_tab *tabs[2];                 /* the shifted tables [x > 0 (q < 0), x < 0 (q > 0)] */
    const par_yn *Y; par_yn *YD;      /* the law's rule in y, and the one for small |q|/rho (see par_slaw_build) */
    int ok;                           /* the real tables resolved (unresolved) */
};
/* the weights of the quintic interpolation of T's uniform tables at L, and the C index o of Julia's tb[off + k] (interp6) */
static inline int iweights(const par_tab *T, double L, double *l)
{
    int c = (int) floor((L - LG0) * (1 / WF)) + 1;
    int lf = T->map[c - 1] - 1, mt = T->mt.v[lf];
    double x = (L - T->lo.v[lf]) * T->sc.v[lf] + 1;
    int k = iclamp((int) floor(x), 3, mt - 3); double s = x - k;
    double d0 = s + 2, d1 = s + 1, d2 = s, d3 = s - 1, d4 = s - 2, d5 = s - 3;
    double p01 = d0 * d1, p012 = p01 * d2, p0123 = p012 * d3, p01234 = p0123 * d4;
    double q45 = d4 * d5, q345 = d3 * q45, q2345 = d2 * q345, q12345 = d1 * q2345;
    const double r120 = 1.0 / 120, r24 = 1.0 / 24, r12 = 1.0 / 12;
    l[0] = -q12345 * r120; l[1] = d0 * q2345 * r24; l[2] = -p01 * q345 * r12; l[3] = p012 * q45 * r12; l[4] = -p0123 * d5 * r24; l[5] = p01234 * r120;
    return T->off.v[lf] + k - 1;
}
static inline cdouble isum(const double *l, const cdouble *tb, int o)
{
    double r = 0, i = 0;
    for (int j = 0; j < 6; j++) { r += l[j] * creal(tb[o - 2 + j]); i += l[j] * cimag(tb[o - 2 + j]); }
    return CPX(r, i);
}
/* the chirp amplitude A at L, 0 where the table has no leaf (lookupA; the check of an unbuilt cell also where the break is
 * infinite: the DE nodes of prule reach below the tables that sreal fills) */
static inline cdouble lookupA_s(const par_tab *T, double L)
{
    if (L >= LG0 && L < LTOP && T->map[(int) floor((L - LG0) / WF)] == 0) return DZERO;
    return lookupA(T, L, 0);
}
/* (Psi, dPsi/dL) at sg e^L from the real table T of side sg, one stencil for the arrays (on the turning side S + e^{-i lam u*}
 * A and S' + e^{-i lam u*} (A' + i B), u* = c0/om) (psi2) */
static inline void psi2(const par_law *Q, const par_tab *T, int sg, double L, cdouble *vo, cdouble *dvo)
{
    if (!(LG0 <= L && L < dmin(T->ltop, LTOP)) || (T->turn && L >= T->lb)) {
        cdouble v = lookup(T, L, 0), d = lookup(T, L, 1);
        if (T->turn) {
            cdouble ch = cis_(-Q->lam * Q->c0 * sg * exp(-L));
            v = cadd(v, cmul(ch, lookupA(T, L, 0))); d = cadd(d, cmul(ch, lookupA(T, L, 1)));
        }
        *vo = v; *dvo = d; return;
    }
    double l[6]; int o = iweights(T, L, l);
    cdouble v = isum(l, T->V.v, o), dv = isum(l, T->Dv.v, o);
    if (T->turn) {
        cdouble a = isum(l, T->VA.v, o), ad = isum(l, T->DA.v, o), b = isum(l, T->VB.v, o);
        cdouble ch = cis_(-Q->lam * Q->c0 * sg * exp(-L));
        v = cadd(v, cmul(ch, a)); dv = cadd(dv, cmul(ch, cadd(ad, cI(b))));
    }
    *vo = v; *dvo = dv;
}
/* the panel width of the Poisson rule at L (hmax, hch of prule) */
typedef struct { double le, lwc, lb, lc; int turn; } shpar;
static double s_hch(const shpar *h, double L)
{
    double m = (h->le - 4 <= L && L <= h->le + 2) ? 0.5 : L < h->le - 6 ? 4.0 : 2.0;
    return (h->turn && h->lwc <= L && L < h->lb) ? dmin(m, SPHMAX * exp(L) / h->lc) : m;
}
/* the panel edges refined so that a panel [a, b] is at most h(a) wide (srefine) */
static void srefine(const double *E, int nE, const shpar *h, dbuf *out)
{
    dpush(out, E[0]);
    for (int i = 0; i < nE - 1; i++) {
        double a = E[i], b = E[i + 1];
        while (b - a > s_hch(h, a) * (1 + 1e-12)) { a += s_hch(h, a); dpush(out, a); }
        if (b > out->v[out->n - 1]) dpush(out, b);
    }
}
/* the Poisson rule of side sg for the line Im om = eta: the leaves of the real table (a leaf of 33 points in two panels), at
 * most 0.5 wide on [log eta - 4, log eta + 2], 2 elsewhere, 4 below log eta - 6, from log eta - 36 to 60; on the turning
 * side the chirp's phase at most SPHMAX a panel on [log w_c, L_b), and below w_c = min(eta/2, lam ct/30, e^{L_b}/2) its part
 * by the DE rule in v = 1/|w| (from v_0 = 1/w_c, where its phase lam ct v_0 is 30 at least and the kernel's poles, at |v|
 * <= 1/eta, are v_0/2 away) (prule) */
static void prule(par_law *Q, int sg, double eta, sprule *R)
{
    par_tab *T = tabof(Q, sg); int turn = T->turn;
    double lc = Q->lam * sg * Q->c0, le = log(eta), Lmin = le - 36.0, Lmax = 60.0;
    dbuf E = {0};
    for (int i = 0; i < T->lo.n; i++) {
        dpush(&E, T->lo.v[i]); dpush(&E, T->lo.v[i] + T->w.v[i]);
        if (T->mt.v[i] > 200) dpush(&E, T->lo.v[i] + T->w.v[i] / 2);
        if (T->mt.v[i] > 400) { dpush(&E, T->lo.v[i] + T->w.v[i] / 4); dpush(&E, T->lo.v[i] + 3 * T->w.v[i] / 4); }   /* (65 points: four panels) */
    }
    double wc = turn ? dmin(dmin(0.5 * eta, lc / 30), 0.5 * exp(T->lb)) : 0.0, lwc = turn ? log(wc) : -INFINITY;
    if (turn && isfinite(T->lb)) dpush(&E, T->lb);
    if (turn) dpush(&E, lwc);
    { double ex[7] = {Lmin, Lmax, LG0, LTOP, le - 6, le - 4, le + 2}; for (int i = 0; i < 7; i++) dpush(&E, ex[i]); }
    int m = 0; for (int i = 0; i < E.n; i++) if (Lmin <= E.v[i] && E.v[i] <= Lmax) E.v[m++] = E.v[i];
    qsort(E.v, m, sizeof(double), dcmp0);
    int u = 0; for (int i = 0; i < m; i++) if (u == 0 || E.v[i] != E.v[u - 1]) E.v[u++] = E.v[i];
    shpar hp = {le, lwc, T->lb, lc, turn};
    dbuf pe = {0}; srefine(E.v, u, &hp, &pe);
    free(E.v);
    int np = pe.n - 1;
    R->sg = sg; R->np = np; R->pe = pe.v;
    R->w = malloc((size_t) NG * imax(np, 1) * sizeof(double)); R->a = malloc((size_t) NG * imax(np, 1) * sizeof(cdouble));
    double Llow = dmax(LG0, le - SLLOW);
    for (int p = 0; p < np; p++) {
        double lo = pe.v[p], hi = pe.v[p + 1], hh = (hi - lo) / 2, mid = (lo + hi) / 2;
        for (int g = 0; g < NG; g++) {
            double L = mid + hh * GX[g], Lv = dmax(L, Llow);   /* (below Llow, Psi(0) + O(|w|^{3/4}): the value at Llow, sreal) */
            cdouble v, d;
            if (turn && L < lwc) v = lookup(T, Lv, 0);         /* (below w_c the chirp part is the DE rule's) */
            else psi2(Q, T, sg, Lv, &v, &d);
            int k = NG * p + g;
            R->w[k] = sg * exp(L); R->a[k] = cscale(hh * GW[g] * exp(L) / M_PI, v);
        }
    }
    R->nk = 0; R->wk = NULL; R->ck = NULL;
    if (turn) {
        dbuf wk = {0}; dbuf ckr = {0}, cki = {0};
        double v0 = 1 / wc; cdouble pre = cscale(1 / lc / M_PI, cis_(-lc * v0));
        for (int set = 0; set < 2; set++) {
            const dbuf *xx = set == 0 ? &DEXC : &DEXS, *ww = set == 0 ? &DEWC : &DEWS;
            cdouble f = set == 0 ? CPX(1.0, 0.0) : CPX(0.0, -1.0);
            for (int k = 0; k < xx->n; k++) {
                double v = v0 + xx->v[k] / lc;
                cdouble A = lookupA_s(T, -log(v));
                if (creal(A) == 0 && cimag(A) == 0) continue;
                cdouble ck = cmul(cmul(pre, f), cscale(ww->v[k] / (v * v), A));
                dpush(&wk, sg / v); dpush(&ckr, creal(ck)); dpush(&cki, cimag(ck));
            }
        }
        R->nk = wk.n; R->wk = wk.v; R->ck = malloc((size_t) imax(wk.n, 1) * sizeof(cdouble));
        for (int k = 0; k < wk.n; k++) R->ck[k] = CPX(ckr.v[k], cki.v[k]);
        free(ckr.v); free(cki.v);
    }
}
/* the window [Wa, Wb] about log|x| on its side: panels graded toward log|x| (edges 0, +-delta, +-3 delta, ...; delta =
 * atan(eta/|x|), the poles' distance from the axis; 12 Gauss nodes, a panel's error below 1e-15 by its distance from them),
 * cut at the fixed edges inside it, the real table looked up.  In tau = L - log|x| (exact edges), with x - w = -x expm1(tau),
 * so that the kernel's argument does not cancel; the derivative with dPsi/dL and the boundary terms -[K Psi] (by parts),
 * whose terms do not cancel (swindow) */
static void swindow(const par_slaw *S, const sprule *R, double x, double Wa, double Wb, cdouble *vo, cdouble *dvo)
{
    const par_law *Q = S->Q; double eta = S->eta; int sg = R->sg; const par_tab *T = Q->tabs[sg > 0 ? 0 : 1];
    double lx = log(fabs(x)), del = atan(eta / fabs(x)), ta = Wa - lx, tb = Wb - lx;
    double ed[256]; int ne = 0;
    ed[ne++] = 0.0; ed[ne++] = ta; ed[ne++] = tb;
    for (double r = del; r < tb && ne < 200; r *= 3) ed[ne++] = r;
    for (double r = del; -r > ta && ne < 220; r *= 3) ed[ne++] = -r;
    for (int i = 0; i <= R->np && ne < 256; i++) if (Wa < R->pe[i] && R->pe[i] < Wb) ed[ne++] = R->pe[i] - lx;
    int m = 0; for (int i = 0; i < ne; i++) if (ta <= ed[i] && ed[i] <= tb) ed[m++] = ed[i];
    qsort(ed, m, sizeof(double), dcmp0);
    int u = 0; for (int i = 0; i < m; i++) if (u == 0 || ed[i] != ed[u - 1]) ed[u++] = ed[i];
    double vr = 0, vi = 0, dr = 0, di = 0, e2 = eta * eta;
    for (int i = 0; i < u - 1; i++) {
        double a = ed[i], b = ed[i + 1], hh = (b - a) / 2, mid = (a + b) / 2;
        for (int g = 0; g < 12; g++) {
            double t = mid + hh * SGX12[g], L = lx + t, dx = -x * expm1(t);       /* (x - w) */
            double f = hh * SGW12[g] * eta / (dx * dx + e2) / M_PI, fe = f * exp(L), fs = f * sg;
            cdouble pv, pd; psi2(Q, T, sg, L, &pv, &pd);
            vr += fe * creal(pv); vi += fe * cimag(pv); dr += fs * creal(pd); di += fs * cimag(pd);
        }
    }
    double wa = sg * exp(Wa), wb = sg * exp(Wb);
    double Ka = eta / ((x - wa) * (x - wa) + e2) / M_PI, Kb = eta / ((x - wb) * (x - wb) + e2) / M_PI;
    cdouble pa, pb, t;
    psi2(Q, T, sg, Wb, &pb, &t); psi2(Q, T, sg, Wa, &pa, &t);
    cdouble bd = cscale(sg, csub(cscale(Kb, pb), cscale(Ka, pa)));   /* (-[K Psi]; sg = -1: w runs the other way) */
    *vo = CPX(vr, vi); *dvo = CPX(dr - creal(bd), di - cimag(bd));
}
/* (Psi, x dPsi/dx) at x + i eta by the Poisson average (spois) */
static void spois(const par_slaw *S, double x, cdouble *vo, cdouble *dvo)
{
    double eta = S->eta, e2 = eta * eta, vr = 0, vi = 0, dr = 0, di = 0;
    for (int r = 0; r < 2; r++) {
        const sprule *R = &S->R[r]; int np = R->np, n = NG * np;
        int win = R->sg * x > 0 && fabs(x) >= SW_X * eta, p1 = 0, p2 = -1;   /* (the window: the panels p1..p2, from 1) */
        if (win) {
            double lx = log(fabs(x));
            p1 = iclamp(ssl(R->pe, np + 1, lx - SW_R), 1, np);
            p2 = iclamp(ssf(R->pe, np + 1, lx + SW_R) - 1, p1, np);
        }
        int k1 = win ? NG * (p1 - 1) : n, k2 = win ? NG * p2 : n;          /* (the nodes k1..k2-1 are the window's) */
        for (int pass = 0; pass < 2; pass++) {
            int ka = pass == 0 ? 0 : k2, kb = pass == 0 ? k1 : n;
            for (int k = ka; k < kb; k++) {
                double a = x - R->w[k], d = a * a + e2, K = eta / d, dK = -2 * eta * a / (d * d), ar = creal(R->a[k]), ai = cimag(R->a[k]);
                vr += K * ar; vi += K * ai; dr += dK * ar; di += dK * ai;
            }
        }
        for (int k = 0; k < R->nk; k++) {
            double a = x - R->wk[k], d = a * a + e2, K = eta / d, dK = -2 * eta * a / (d * d), ar = creal(R->ck[k]), ai = cimag(R->ck[k]);
            vr += K * ar; vi += K * ai; dr += dK * ar; di += dK * ai;
        }
        if (win) {
            cdouble vv, dd; swindow(S, R, x, R->pe[p1 - 1], R->pe[p2], &vv, &dd);
            vr += creal(vv); vi += cimag(vv); dr += creal(dd); di += cimag(dd);
        }
    }
    *vo = CPX(vr, vi); *dvo = CPX(x * dr, x * di);
}
/* (Psi, dPsi/dL) at sg e^L + i eta by the expansion in e = i eta/x: Psi + e D1 + e^2 (D2 - D1)/2 + e^3 (D3 - 3 D2 + 2 D1)/6,
 * dPsi/dL = D1 + e (D2 - D1) + e^2 (D3 - 3 D2 + 2 D1)/2 (D_j = d^j Psi/dL^j; D2, D3 by central differences of the real
 * table's dPsi/dL with steps 1e-3 and 1e-2, whose errors enter times e and e^2; |e| <= e^-SLTAY = 1.2e-4) (staylor) */
static void staylor(const par_slaw *S, int sg, double L, cdouble *vo, cdouble *dvo)
{
    const par_law *Q = S->Q; const par_tab *T = Q->tabs[sg > 0 ? 0 : 1];
    cdouble v, d, t, dp, dm, dp2, dm2;
    psi2(Q, T, sg, L, &v, &d);
    psi2(Q, T, sg, L + 1e-3, &t, &dp); psi2(Q, T, sg, L - 1e-3, &t, &dm);
    psi2(Q, T, sg, L + 1e-2, &t, &dp2); psi2(Q, T, sg, L - 1e-2, &t, &dm2);
    cdouble d2 = cdivr(csub(dp, dm), 2e-3), d3 = cdivr(cadd(csub(dp2, cscale(2, d)), dm2), 1e-4);
    cdouble e = CPX(0.0, S->eta / (sg * exp(L))), e2 = cmul(e, e), e3 = cmul(e2, e);
    cdouble t3 = cadd(csub(d3, cscale(3, d2)), cscale(2, d)), d21 = csub(d2, d);
    *vo = cadd(cadd(cadd(v, cmul(e, d)), cmul(cdivr(e2, 2), d21)), cmul(cdivr(e3, 6), t3));
    *dvo = cadd(cadd(d, cmul(e, d21)), cmul(cdivr(e2, 2), t3));
}
/* the shifted (Psi, dPsi/dL) at sg e^L + i eta (sval) */
static void sval(const par_slaw *S, int sg, double L, cdouble *v, cdouble *d)
{
    if (L >= log(S->eta) + SLTAY) staylor(S, sg, L, v, d);
    else spois(S, sg * exp(L), v, d);
}
void par_sval(const par_slaw *S, int sg, double L, cdouble *v, cdouble *d) { sval(S, sg, L, v, d); }
long par_slaw_nev(const par_slaw *S, int sg) { return S->tabs[sg > 0 ? 0 : 1]->nev; }
/* make sure that [La, Lb] of the shifted table T is tabulated (sensure!) */
static void sensure(par_slaw *S, par_tab *T, double La, double Lb)
{
    int b1 = iclamp(ssl(BASES, NB + 1, La), 1, NB), b2 = iclamp(ssl(BASES, NB + 1, dmin(Lb, LTOP - 1e-9)), 1, NB), bs[NB], n = 0;
    for (int b = b1; b <= b2; b++) if (!T->built[b - 1]) bs[n++] = b - 1;
    buildbases_s(S->Q, T, n, bs, S);
}
/* the table, the rule in y and the range of L that the value at q' = q/rho needs (splan) */
static par_tab *splan(const par_slaw *S, double qp, int *sg, double *lq, const par_yn **Y, double *lo, double *hi)
{
    *sg = qp > 0 ? -1 : 1;
    *lq = 2 * log(fabs(qp) / 2);
    *Y = *lq - 2 * log(S->Y->eps) < 24 ? S->YD : S->Y;
    *lo = *lq - (*Y)->ylog[(*Y)->n - 1] - 1e-9; *hi = *lq - 2 * log((*Y)->eps);
    return S->tabs[*sg > 0 ? 0 : 1];
}
/* the formula's integral in y at q' on the shifted table (syint) */
static double syint(par_slaw *S, double qp, int der)
{
    int sg; double lq, lo, hi; const par_yn *Y;
    par_tab *T = splan(S, qp, &sg, &lq, &Y, &lo, &hi);
    sensure(S, T, lo, hi);
    return cimag(cmul(cis_(-sg * M_PI / 4), yraw(T, lq, sg, der, 0, Y, INFINITY))) / pow(M_PI, 1.5);
}
/* F or f at q = 0, where the formula's argument vanishes but F and f are smooth (the normal component): Richardson on the
 * means of the values at q = +-d and +-2d, d = 1e-3 rho min(1, rb/rho) (sdelta, s0) */
static double sdelta(const par_slaw *S) { return 1e-3 * S->rho * dmin(1.0, sqrt(1 - S->rho * S->rho) / S->rho); }
static double scdf(par_slaw *S, double q);
static double spdf(par_slaw *S, double q);
static double s0(par_slaw *S, int kind)
{
    double d = sdelta(S);
    double (*g)(par_slaw *, double) = kind == 2 ? scdf : spdf;
    double m1 = (g(S, d) + g(S, -d)) / 2, m2 = (g(S, 2 * d) + g(S, -2 * d)) / 2;
    return (4 * m1 - m2) / 3;
}
/* P(T <= q) for T = rho tau_c0 + rb Z, 0 < rho < 1, by the shift of the argument, and the density (scdf, spdf) */
static double scdf(par_slaw *S, double q)
{
    if (isnan(q)) return NAN;
    if (q == -INFINITY) return 0.0;
    if (q == INFINITY) return 1.0;
    if (q == 0) return s0(S, 2);
    return 0.5 - syint(S, q / S->rho, 0);
}
static double spdf(par_slaw *S, double q)
{
    if (isnan(q)) return NAN;
    if (isinf(q)) return 0.0;
    if (q == 0) return s0(S, 1);
    return -2 / (q / S->rho) * syint(S, q / S->rho, 1) / S->rho;
}
/* fill, serially, the shifted tables that the values at qs need (after this the threads only read them) (sprefill!) */
static void sprefill(par_slaw *S, int n, const double *qs)
{
    for (int i = 0; i < n; i++) {
        double q = qs[i]; if (!isfinite(q)) continue;
        double d = sdelta(S), qq[4] = {d, -d, 2 * d, -2 * d}; int m = q == 0 ? 4 : 1;
        if (q != 0) qq[0] = q;
        for (int j = 0; j < m; j++) {
            int sg; double lq, lo, hi; const par_yn *Y;
            par_tab *T = splan(S, qq[j] / S->rho, &sg, &lq, &Y, &lo, &hi); sensure(S, T, lo, hi);
        }
    }
}
typedef struct { par_slaw *S; int kind; const double *q; double *out; } sv_ctx;
static void sv_body(int i, void *v) { sv_ctx *c = v; c->out[i] = c->kind == 2 ? scdf(c->S, c->q[i]) : spdf(c->S, c->q[i]); }
void par_svalues(par_slaw *S, int kind, int n, const double *q, double *out)
{
    if (dfl_nworkers() > 1 && n >= PAR_NTHR) {
        sprefill(S, n, q);
        sv_ctx c = {S, kind, q, out};
        dfl_parfor(n, sv_body, &c);
        return;
    }
    for (int i = 0; i < n; i++) out[i] = kind == 2 ? scdf(S, q[i]) : spdf(S, q[i]);
}
/* the law of T = rho tau_c0 + rb Z (0 < rho < 1) from the law Q of tau_c0: the real tables (sreal: both sides from
 * max(LG0, log eta - SLLOW) up; below, the value there: its error in the Poisson average is of the order
 * e^{1.75 (log eta - SLLOW)}/eta, 2e-14 eta^0.75), the Poisson rules, the shifted tables and the rules in y: the law's, and
 * for small |q|/rho (where the first panel [0, eps] of the law's rule would take Psi at its large-L form below L = 24) one
 * from y = sqrt(pi) 2^-48 with 16 points on half octaves throughout (with the law's 8 points an octave below 2^-13 sqrt(pi)
 * the density at x = +-1e-4 was off by up to 7e-7: there f = -2 J/q' divides the y-integral's error by q') (sq) */
int par_slaw_build(par_law *Q, double rho, par_slaw **out, char *err, size_t errlen)
{
    *out = NULL;
    if (!(rho > 0 && rho < 1)) { snprintf(err, errlen, "the shift of the argument needs 0 < rho < 1"); return 1; }
    par_slaw *S = calloc(1, sizeof *S);
    if (!S) { snprintf(err, errlen, "out of memory"); return 1; }
    double eta = (1 - rho * rho) / (2 * rho * rho);
    S->Q = Q; S->rho = rho; S->eta = eta;
    for (int i = 0; i < 2; i++) { int sg = i == 0 ? 1 : -1; ensure(Q, tabof(Q, sg), dmax(LG0, log(eta) - SLLOW), LTOP); }
    S->ok = !anyunres(Q);
    int k = yrulek(Q);
    dfl_lock(&INITLOCK);
    S->YD = ynodes(Q->nh, 10, 20, -48, 16, 8, -48, imax(2, YB_OSUB[k]), YB_NFH[k], YB_NGYF[k]);
    dfl_unlock(&INITLOCK);
    S->Y = yrule(Q);
    for (int i = 0; i < 2; i++) { S->tabs[i] = tab_new(i == 0 ? 1 : -1, 0, INFINITY); S->tabs[i]->ltop = LTOP; }   /* (built to LTOP, the one-term form above: no fit) */
    prule(Q, 1, eta, &S->R[0]); prule(Q, -1, eta, &S->R[1]);
    par_law_retain(Q);
    *out = S;
    return 0;
}
int par_slaw_ok(const par_slaw *S) { return S->ok; }
void par_slaw_free(par_slaw *S)
{
    if (!S) return;
    for (int i = 0; i < 2; i++) { free(S->R[i].pe); free(S->R[i].w); free(S->R[i].a); free(S->R[i].wk); free(S->R[i].ck); tab_free(S->tabs[i]); }
    yn_free(S->YD);
    par_law_release(S->Q);
    free(S);
}
