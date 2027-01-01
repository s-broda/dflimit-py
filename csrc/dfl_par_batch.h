/* dfl_par_batch.h: the panels of the parabolic transform for PAR_BW arguments at once, and the interpolation of its table at
 * many points (dfl_par_batch.c, called by dfl_par.c; src/DFPar_batch.jl and yleaf of src/DFPar.jl of DFLimit.jl).  Not part
 * of the public interface. */
#ifndef DFL_PAR_BATCH_H
#define DFL_PAR_BATCH_H
#include "dfl_det_int.h"

#define PAR_BW 16                    /* the arguments of a batch (a lane each; every loop over them has this length) */
#define PAR_BG 16                    /* the nodes of a panel (NG of dfl_par.c) */
#define PAR_BAF 10.0                 /* (AF of dfl_par.c) */
typedef struct {
    double si[PAR_BW], om[PAR_BW];                   /* e^{-L/2} and e^L (set by the caller) */
    double pr[PAR_BW], pi[PAR_BW];                   /* the last root of 1/P, for its branch (one at the start: par_bstart) */
    double S[4][PAR_BW];                             /* the sums: Re, Im of Psi, Re, Im of dPsi/dL */
    double a[PAR_BW], Kr[PAR_BG / 2][PAR_BW], Ki[PAR_BG / 2][PAR_BW], J[PAR_BG + 1][PAR_BW], M[PAR_BG + 1][PAR_BW];
    double Fr[PAR_BG][PAR_BW], Fi[PAR_BG][PAR_BW], Dr[PAR_BG][PAR_BW], Di[PAR_BG][PAR_BW], U[PAR_BG][PAR_BW], Y[PAR_BG][PAR_BW];
} par_bwork;
/* the Gauss rule of a panel and the factors (2n + 1) Re, Im(i^n) P_n(x_g) of Filon's rule (once, before the first use) */
void par_batch_init(const double *gx, const double *gw, const double *plr, const double *pli);
void par_batch_bary(const double *w);                /* (the barycentric weights of the nodes, with par_batch_init) */
void par_bstart(par_bwork *W);
/* the sums and roots of all arguments kept, and put back for argument l: a panel is taken for all arguments, and undone for those
 * whose own choice of panels it is not */
typedef struct { double pr[PAR_BW], pi[PAR_BW], S[4][PAR_BW]; } par_bstate;
void par_bsave(const par_bwork *W, par_bstate *s);
void par_brestore(par_bwork *W, const par_bstate *s, int l);
/* a panel of half-width hh about mid with its nodes z, the values E and the coefficients C (r + 1 a node) of P in u, added to
 * W->S: u = z e^{-L/2} (c0 = 0 and a zero or normal start) */
void par_bpanel(par_bwork *W, int r, const double *z, const cdouble *E, const cdouble *C, double hh, double mid, double lam);
/* the general panel, u from om u^2 + a u = z^2 with a >= 0, and with g02 != 0 the factor exp{g02 u N(u)/P(u)} of a fixed start
 * (N: r coefficients a node); sub: less the integral of the pole's part g/z */
void par_gpanel(par_bwork *W, int r, const double *z, const cdouble *E, const cdouble *C, const cdouble *N, double hh, double mid,
                double lam, double a, double g02, int sub);
/* ---- the panels of one argument, the sixteen nodes together (the drivers in dfl_par_nodes.h) ----
 * The data of a panel are columns of PAR_BG nodes, real and imaginary parts in turn: log(E z), the r + 1 coefficients of P in u, with a
 * fixed start the r coefficients of i sigma s N(s)/s (nc columns in all), and E (two columns more, in the grid's own data) */
typedef struct {
    double z[PAR_BG], u[PAR_BG], d[PAR_BG], gw[PAR_BG], du[PAR_BG], dg[PAR_BG];      /* the nodes, u, u - u*, the weight, du/dL, dg/dL */
    double ar[PAR_BG], ai[PAR_BG], vr[PAR_BG], vi[PAR_BG], xi[PAR_BG], lr[PAR_BG], li[PAR_BG];      /* amplitudes, values, Im X, the log derivative */
    double a[PAR_BG], b[PAR_BG], da[PAR_BG], db[PAR_BG], h1[PAR_BG], h2[PAR_BG], h3[PAR_BG], h4[PAR_BG], kr[PAR_BG], ki[PAR_BG], s[PAR_BG];
    double pr, pi; int pan;                          /* the root's branch; the panel found last */
} par_nwork;
/* the data S (a panel after another, PAR_BG x cols each) at the sixteen W->z by the interpolants of their panels into B
 * (PAR_BG x nc); beyond the grid E = 0 and P = 1 */
void par_ninterp(double *B, const double *S, int cols, int nc, par_nwork *W, const double *edges, int np);
/* exp(log(E z)) f into W->ar, ai */
void par_namp(par_nwork *W, const double *B, const double *f);
/* v = (ar + i ai) P(u)^{-1/2} exp(X) at the nodes, X = g02 u n(u)/P(u) with fx; the root's branch continued from (pr, pi) along the nodes, or
 * backwards (rev); xi = Im X; der: lr + i li = d/du log(P^{-1/2} e^X) */
void par_ncore(par_nwork *W, const double *M, int r, int fx, double g02, int rev, int der);
/* Filon's factor at the nodes from the spherical Bessel functions j (PAR_BG) into kr, ki */
void par_nfilon(par_nwork *W, const double *j);
/* the sum over the nodes of the weight, K, exp(i s), (vr + i vi) and f, with Filon's factor (filon; rev: at mirrored nodes) */
cdouble par_nsum(const par_nwork *W, const double *f, int filon, int rev);
/* the map u(z) of a stretch (umapk, udiff of dfl_par.c) at the nodes: u, gw, d (kinds 2 and 3), and for kind 0 du, dg */
void par_nmap(par_nwork *W, int kind, double a, double om);
/* at the angles delta = md + hh x_g from the turn's middle: z = zm cos(delta); and on the half sd = +1, -1 u = 2 um sin^2, f = cot(theta/2), d = -us cos^2 */
void par_nturnz(par_nwork *W, double zm, double md, double hh);
void par_nturnu(par_nwork *W, double um, double us, double sd, double md, double hh, double *f);
/* the integrand of the ray at the depths W->gw (the data in B, interpolated at W->z): vr, vi = P^{-1/2}, h1, h2 = P^{-1/2} e^X, ar, ai = E z, d = |P|/max(1,
 * |s|^r |P_r|), du = |P/P'|, h4 = |X|, lr = Re X */
void par_nray(par_nwork *W, const double *B, int r, int fx, double g02, double um);
/* the branch of the root along the nodes from (pr, pi), and the values v = E z P^{-1/2} e^X/w into vr, vi */
void par_nrayval(par_nwork *W, double um, int fx);
/* sum over m1 <= m < m2 of (kr[m] + i sg ki[m]) times the quintic interpolation at x = (dl - ylog[m]) sc of the uniform table
 * whose first entry is tb[0] (mt entries), added to *ar, *ai */
void par_yleaf(const cdouble *tb, int mt, const double *ylog, const double *kr, const double *ki, double dl, double sc, double sg, int m1, int m2,
               double *ar, double *ai);
/* E[k] = exp(LE[k])/z[k] */
void par_gridexp(int n, const cdouble *LE, const double *z, cdouble *E);
/* y = M x for a real m x n matrix M stored by columns and a complex x */
void par_rmul(int m, int n, const double *M, const cdouble *x, cdouble *y);
#endif
