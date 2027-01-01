/* dfl_det_tree.h: the transform of a model by two sweeps (det_vmodel with step = 1) on the imaginary axis t = i tau by merged
 * blocks of regimes, DET_TREE_W values of tau at a time (dfl_det_tree.c, a port of src/DFDet_tree.jl of DFLimit.jl).  Not
 * part of the public interface. */
#ifndef DFL_DET_TREE_H
#define DFL_DET_TREE_H
#include "dfl_det_int.h"

#define DET_TREE_W 16
/* one complex number per lane, real and imaginary parts apart: every loop over the lanes has the constant length DET_TREE_W and
 * works on such blocks, so that a compiler vectorizes it without being told to */
typedef struct { double re[DET_TREE_W], im[DET_TREE_W]; } det_lc;

/* the blocks of one law: a binary tree a stretch between the jumps of the trend functions, over the leaves (the regimes, cut
 * where one is too long for a block) */
typedef struct {
    const det_vmodel *VM;                       /* a reference is the caller's business: the tree is freed before it */
    int p, ld, n;                               /* the trend functions; the rows of a coefficient matrix as stored; the leaves */
    double tcap;                                /* the tree serves |t| <= tcap (det_tree_eval rebuilds it when more is asked for) */
    int up; double X, cm;                       /* is a c above zero?  the limits of a block, 2 |t| (int omega^2)(length) and |c| (length) */
    double *l, *om2, *c, *r0; int *pc, *jidx;   /* the leaves: length, omega^2, c, left end, piece, jump date */
    int nn, *deg, *lft, *rgt; size_t *off; double *tn, *Vh;      /* the nodes: degree, the parts (a leaf: minus its number, from 1), offset into E, the
                                                 * largest |t|, (int omega^2)(length) */
    int nr, *roots, *rootj;                     /* the roots and the jumps at their left ends */
    double *E;                                  /* the coefficients: ld x (2 + p) x (0:deg) a node */
} det_tree;
/* the tree for the transform at i z^2 up to the z where D^{-1/2} < tol; NULL if out of memory */
det_tree *det_tree_new(const det_vmodel *VM, double tol);
void det_tree_free(det_tree *T);

typedef struct {
    int p, N, r, nq;
    double tau[DET_TREE_W];                     /* the arguments t = i tau (set by the caller) */
    int cap, K, *blk, *bj, *dg;                 /* the blocks taken, the jumps at their left ends, their degrees at this |t| */
    det_lc *M4, *ps; double *ls;                /* the transfer matrices (4 a block), Psi's vector (2 a block), its log scale */
    det_lc *S, *A, *X, *Z, *q, *gq, *m, *pw; double *qs;      /* (pw: 5 p for tree_eval) */
    int *qidx, *act;
    det_lc lw, b1, det, lD;                     /* lD: the result log D_V */
    cdouble *Hm, *H0, *Q, *w1, *v1, *v2, *Sc, *Ac, *Xc, *sb;
    cdouble *C;                                 /* the result: the coefficients of D(., t)/D_V(t) in s, r + 1 a lane */
    cdouble f0[DET_TREE_W], cf[DET_TREE_W], *Nc;        /* a fixed start: E exp(sU + tV) = D^{-1/2} exp{g0^2 (cf + s N(s)/P(s))}, N in Nc, max(r, 1) a lane */
    cdouble *G, *cn, *cd; int up;               /* of the fixed start (tree_deflate, adjform): 5 r, r + 1, r + 1 */
} det_twork;
int det_twork_init(det_twork *W, const det_tree *T);
void det_twork_free(det_twork *W);
/* log D_V and the coefficients at the first m <= DET_TREE_W values of W->tau (the rest is filled up); 1 if out of memory */
int det_tree_eval(det_twork *W, det_tree *T, int m);
#endif
