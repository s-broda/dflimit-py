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
/* sum over m1 <= m < m2 of (kr[m] + i sg ki[m]) times the quintic interpolation at x = (dl - ylog[m]) sc of the uniform table
 * whose first entry is tb[0] (mt entries), added to *ar, *ai */
void par_yleaf(const cdouble *tb, int mt, const double *ylog, const double *kr, const double *ki, double dl, double sc, double sg, int m1, int m2,
               double *ar, double *ai);
/* E[k] = exp(LE[k])/z[k] */
void par_gridexp(int n, const cdouble *LE, const double *z, cdouble *E);
/* y = M x for a real m x n matrix M stored by columns and a complex x */
void par_rmul(int m, int n, const double *M, const cdouble *x, cdouble *y);
#endif
