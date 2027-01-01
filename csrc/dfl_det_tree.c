/* dfl_det_tree.c: many regimes: the transform on the imaginary axis by blocks of regimes merged beforehand (a port of
 * src/DFDet_tree.jl of DFLimit.jl).
 *
 * The two sweeps of dfl_det_step.c visit every regime at every t.  Here the regimes are merged once per law into blocks, and
 * one evaluation at t visits about sqrt(2 |t| / TREE_X) blocks whatever the number of regimes.
 *
 * On a block [a, b] of regimes let Phi(r, u) be the transfer matrix of u' = [c omega^2; -2t -c] u from u to r.  The block
 * enters the transform through
 *
 *     M = Phi(b, a),    R_i = int g_i(r) Phi_1.(r, a) dr,    V_i = int g_i(r) Phi(b, r) e_2 dr,
 *     L_ji = int int_{r < u} g_j(u) g_i(r) Phi_12(u, r) dr du          (g_i the trend functions, all integrals over [a, b]),
 *
 * together the (2 + p) x (2 + p) matrix E = [M V; R L].  A block 1 followed by a block 2 is the block
 *
 *     E = [M_2; R_2] [M_1 V_1] + [0 V_2; R_1 L_1 + L_2].                                                             (*)
 *
 * Every entry is an entire function of t with real Taylor coefficients (those of theta^2 = c^2 - 2 t omega^2 in cosh(theta x)
 * and sinh(theta x)/theta), of the size x^k/(2k)! with x = 2 |t| (int omega^2)(b - a), so that for x <= TREE_X = 32 nineteen
 * or so coefficients give it to rounding.  The coefficients of one regime are closed forms (tree_leaf), those of a block follow
 * from (*) by multiplication of polynomials (tree_merge) along a binary tree; no quadrature and no exponential.  A block
 * carries the t up to which it may be used, x <= TREE_X and |c| (b - a) <= TREE_C (less above the unit root); an evaluation
 * takes the largest blocks that its t allows.  Blocks end at the jumps of the trend functions, whose J(a) are functionals.
 *
 * The evaluation (tree_eval) is that of det_step_sweeps with blocks for sub-steps: Psi backward and F forward, with T_i =
 * R_i Psi(a), F_i = R_i F(a) (Psi and F as the vectors of the solution at the left end of the block) and the running sum H_i of
 * the F_i,
 *
 *     W Cov{z_i, z_j} = sum over blocks { T_i (H_j + F_j) + T_j H_i } - W L_ji:
 *
 * F(u) Psi(r) - F(r) Psi(u) = - W Phi_12(r, u) turns the product of the two integrals over the block into the one over the
 * ordered pairs.  At t = i tau a polynomial with real coefficients is two real Horner sums in -tau^2.  DET_TREE_W values of
 * tau are taken together (det_lc), in loops over them of constant length.  The linear algebra at the end is of the order of
 * the design (3 to 6), and the coefficients of D(., t) come from the Hessenberg form instead of the eigenvalues.
 *
 * The table of the formula along parabolas (dfl_par.c), which needs the transform at t = i z^2 only, takes this route; everything
 * else (t_*, the paths of the checked computation) uses the two sweeps or the other models. */
#include "dfl_det_tree.h"

#define TW DET_TREE_W
#define LANES for (int l = 0; l < TW; l++)
#if defined(__GNUC__) || defined(__clang__)
#define TREE_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define TREE_INLINE static __forceinline
#else
#define TREE_INLINE static inline
#endif
/* the largest 2 |t| (int omega^2)(length) and the largest |c| (length) of a block; the size of the first term left out of its
 * Taylor series, and the largest degree.  Where a c is above zero the smaller limits TREE_XUP and TREE_CUP hold: there E[.]
 * carries e^{c h} with a transform of the size e^{-c h}, and a longer block loses the digits between (a cubic trend, c = 3.6,
 * gamma0 = 2.4: F off by 9e-10 at (32, 4)) */
#define TREE_X 32.0
#define TREE_C 4.0
#define TREE_XUP 16.0
#define TREE_CUP 1.0
#define TREE_DEL 1e-17
#define TREE_DMAX 40

/* ---------------------------------------------------------------------------------------------------------------- */
/* the tree */
/* the degree at which the Taylor series of a block with 2 |t| (int omega^2)(length) = x is cut: x^d/(2d + 1)! <= del */
static int tree_deg(double x)
{
    int d = 1; double a = x / 6;
    while (a > TREE_DEL && d < TREE_DMAX) { d++; a *= x / ((2.0 * d) * (2 * d + 1)); }
    return d;
}
/* the z up to which the transform at i z^2 is needed: |D| about exp(sum l (Re theta + c)), so |D|^{-1/2} < tol from
 * sum l (Re theta + c) = 2 log(1/tol) on; a margin for the factors that are not exponential */
static double tree_zcap(const det_vmodel *M, double tol)
{
    double lev = 2 * log(1 / tol) + 8, z = 8;
    while (z < 1e4) {
        double s = 0, t = 2 * z * z;
        for (int i = 0; i < M->np; i++) {
            double c2 = M->c[i] * M->c[i], y = t * M->om2[i];
            s += M->L[i] * (sqrt((sqrt(c2 * c2 + y * y) + c2) / 2) + M->c[i]);
        }
        if (s >= lev) break;
        z *= 1.2;
    }
    return z;
}
/* into how many leaves regime i is cut */
static int tree_cut(const det_vmodel *M, int i, double tcap, double X, double cm)
{
    return imax(1, imax((int) ceil(M->L[i] * sqrt(2 * tcap * M->om2[i] / X)), (int) ceil(fabs(M->c[i]) * M->L[i] / cm)));
}
/* the work space of the leaves: the trend functions on the leaf, and the numbers that depend on (c h)^2 only, kept from leaf to
 * leaf */
#define LEAF_K (TREE_DMAX + 1)
typedef struct {
    int m, ng, d; double ga;                     /* the rows of the basis; the number of coefficients, the degree and (c h)^2 they are made for */
    double inv[300];                             /* 1/k! */
    double Cc[LEAF_K], Sc[LEAF_K];
    double *q, *mC, *mS, *vC, *vS, *w;           /* m x p; m x K; m x m x K */
} leafwork;
static leafwork *leafwork_new(const det_prep *P)
{
    int m = P->gdeg + 1; size_t mk = (size_t) m * LEAF_K;
    leafwork *W = malloc(sizeof *W);
    if (!W) return NULL;
    W->m = m; W->ga = NAN; W->ng = 0; W->d = -1;
    W->inv[0] = 1; for (int k = 1; k < 300; k++) W->inv[k] = W->inv[k - 1] / k;
    W->q = malloc(((size_t) m * imax(P->p, 1) + 4 * mk + m * mk) * sizeof(double));
    if (!W->q) { free(W); return NULL; }
    W->mC = W->q + (size_t) m * imax(P->p, 1); W->mS = W->mC + mk; W->vC = W->mS + mk; W->vS = W->vC + mk; W->w = W->vS + mk;
    return W;
}
static void leafwork_free(leafwork *W) { if (W) free(W->q); free(W); }
/* the integrals of one regime for the powers t^k, k <= d, that depend on (c h)^2 = ga only: with x = r/h, y = -2 omega^2 h^2,
 * C = cosh(theta r) = sum_e (theta h)^e x^e/e! and S = sinh(theta r)/theta over even e, (theta h)^{2m} = {(c h)^2 + y t}^m; the
 * integrals against x^a are int_0^1 x^a x^e = 1/(e + a + 1), int_0^1 x^a (1 - x)^e/e! = a!/(e + a + 1)! and
 * int_0^1 u^b int_0^u x^a (u - x)^{e+1}/(e + 1)! dx du = a!/{(e + a + 2)! (e + a + b + 3)} */
static void leaf_consts(leafwork *W, double ga, int ng, int d)
{
    int m = W->m; const double *inv = W->inv;
    W->ga = ga; W->ng = ng; W->d = d;
    for (int k = 0; k <= d; k++) {
        double Cc = 0, Sc = 0, *mC = W->mC + k * m, *mS = W->mS + k * m, *vC = W->vC + k * m, *vS = W->vS + k * m, *w = W->w + (size_t) k * m * m;
        for (int a = 0; a < ng; a++) { mC[a] = mS[a] = vC[a] = vS[a] = 0; for (int b = 0; b < ng; b++) w[b + a * m] = 0; }
        double B = 1;                            /* binomial(k + jj, k) (c h)^{2 jj} */
        for (int jj = 0;;) {
            int e = 2 * (k + jj); double f0 = B * inv[e], f1 = B * inv[e + 1], fa = B;
            Cc += f0; Sc += f1;
            for (int a = 0; a < ng; a++) {
                if (a > 0) fa *= a;
                mC[a] += f0 / (e + a + 1); mS[a] += f1 / (e + a + 2);
                double v2 = fa * inv[e + a + 2];
                vC[a] += fa * inv[e + a + 1]; vS[a] += v2;
                for (int b = 0; b < ng; b++) w[b + a * m] += v2 / (e + a + b + 3);
            }
            jj++; B *= ga * (k + jj) / jj;
            if (B * inv[e + 2] <= 1e-18 * Cc || e > 120) break;
        }
        W->Cc[k] = Cc; W->Sc[k] = Sc;
    }
}
/* the coefficients of one regime (or piece of one) of length h with constant omega^2 and c, in closed form (leaf_consts) */
static void tree_leaf(det_tree *T, leafwork *W, int nd, int i)
{
    const det_prep *P = T->VM->P;
    int p = T->p, ld = T->ld, m = W->m, ng = P->gdeg + 1, d = T->deg[nd], j = T->pc[i]; size_t st = (size_t) ld * (2 + p);
    double h = T->l[i], w2 = T->om2[i], c = T->c[i], *q = W->q, dx = T->r0[i] - P->off[j], ch = c * h, ga = ch * ch;
    const double *G = P->g + (size_t) j * ng * p;
    /* (equal regimes have lengths equal to rounding only) */
    if (!(fabs(ga - W->ga) <= 1e-13 * ga && ng <= W->ng && d <= W->d)) leaf_consts(W, ga, imax(ng, W->ng), imin(TREE_DMAX, imax(d, imax(W->d, 6))));
    for (int s = 0; s < p; s++) {                /* the Taylor shift to r0 (repeated Horner), then the scale h */
        double *qs = q + s * m, f = 1; const double *gs = G + s * ng;
        for (int a = 0; a < ng; a++) qs[a] = gs[a];
        for (int a = 0; a < ng - 1; a++) for (int b = ng - 2; b >= a; b--) qs[b] += dx * qs[b + 1];
        for (int a = 1; a < ng; a++) { f *= h; qs[a] *= f; }
    }
    double y = -2 * w2 * h * h, yk = 1, prv = 0, w2h = w2 * h, w2h2 = w2h * h, w2h3 = w2h2 * h;
    for (int k = 0; k <= d; k++) {
        double *E = T->E + T->off[nd] + st * k, Sc = W->Sc[k], Cc = W->Cc[k];
        const double *mC = W->mC + k * m, *mS = W->mS + k * m, *vC = W->vC + k * m, *vS = W->vS + k * m, *w = W->w + (size_t) k * m * m;
        E[0] = yk * (Cc + ch * Sc); E[1] = prv; prv = -2 * h * yk * Sc;
        E[ld] = w2h * yk * Sc; E[ld + 1] = yk * (Cc - ch * Sc);
        if (ng == 2) {                           /* (linear pieces, the usual case, written out) */
            double c1 = h * yk, c2 = w2h2 * yk, c3 = w2h3 * yk;
            double m1 = (ch * mS[0] + mC[0]) * c1, m2 = (ch * mS[1] + mC[1]) * c1, n1 = mS[0] * c2, n2 = mS[1] * c2;
            double a1 = vS[0] * c2, a2 = vS[1] * c2, b1 = (vC[0] - ch * vS[0]) * c1, b2 = (vC[1] - ch * vS[1]) * c1;
            double w11 = w[0] * c3, w21 = w[1] * c3, w12 = w[m] * c3, w22 = w[1 + m] * c3;
            for (int s = 0; s < p; s++) {
                double g1 = q[s * m], g2 = q[1 + s * m], *Es = E + ld * (2 + s);
                E[2 + s] = g1 * m1 + g2 * m2; E[ld + 2 + s] = g1 * n1 + g2 * n2;
                Es[0] = g1 * a1 + g2 * a2; Es[1] = g1 * b1 + g2 * b2;
                double z1 = g1 * w11 + g2 * w12, z2 = g1 * w21 + g2 * w22;
                for (int u = 0; u < p; u++) Es[2 + u] = z1 * q[u * m] + z2 * q[1 + u * m];
            }
        } else {
            for (int s = 0; s < p; s++) {
                double r1 = 0, r2 = 0, v1 = 0, v2 = 0, *Es = E + ld * (2 + s); const double *qs = q + s * m;
                for (int a = 0; a < ng; a++) {
                    double g = qs[a];
                    r1 += g * (ch * mS[a] + mC[a]); r2 += g * mS[a]; v1 += g * vS[a]; v2 += g * (vC[a] - ch * vS[a]);
                }
                E[2 + s] = h * yk * r1; E[ld + 2 + s] = w2h2 * yk * r2; Es[0] = w2h2 * yk * v1; Es[1] = h * yk * v2;
                for (int u = 0; u < p; u++) Es[2 + u] = 0;
                for (int b = 0; b < ng; b++) {
                    double acc = 0; for (int a = 0; a < ng; a++) acc += qs[a] * w[b + a * m];
                    acc *= w2h3 * yk;
                    for (int u = 0; u < p; u++) Es[2 + u] += acc * q[b + u * m];
                }
            }
        }
        if (p & 1) for (int s = 0; s < 2 + p; s++) E[ld * s + ld - 1] = 0;      /* (the filled-up row) */
        yk *= y;
    }
}
/* one coefficient of the product (*) in nc columns: the sum over n terms of the two columns of [M; R] at z (going down) times the
 * two rows of [M V] at y (going up); ld and nc are constants at every call, so that the sums stay in registers */
TREE_INLINE void tree_cols(double *restrict pk, const double *restrict y, const double *restrict z, int ld, int nc, size_t st, int n)
{
    double s[4 * 20];
    for (int i = 0; i < ld * nc; i++) s[i] = 0;
    for (int k = 0; k < n; k++) {
        for (int j = 0; j < nc; j++) {
            double y1 = y[ld * j], y2 = y[ld * j + 1];
            for (int i = 0; i < ld; i++) s[i + ld * j] = s[i + ld * j] + z[i] * y1 + z[i + ld] * y2;
        }
        y += st; z -= st;
    }
    for (int i = 0; i < ld * nc; i++) pk[i] = s[i];
}
TREE_INLINE void tree_merge_(double *E, size_t o, size_t oa, size_t ob, int d, int da, int db, int q, int ld)
{
    size_t st = (size_t) ld * q;
    for (int k = 0; k <= d; k++) {
        int ka = imax(0, k - db), kb = imin(k, da), j = 0;
        double *pk = E + o + st * k; const double *y = E + oa + st * ka, *z = E + ob + st * (k - ka);
        for (; j + 4 <= q; j += 4) tree_cols(pk + ld * j, y + ld * j, z, ld, 4, st, kb - ka + 1);
        for (; j + 2 <= q; j += 2) tree_cols(pk + ld * j, y + ld * j, z, ld, 2, st, kb - ka + 1);
        if (j < q) tree_cols(pk + ld * j, y + ld * j, z, ld, 1, st, kb - ka + 1);
        if (k <= da) { const double *a = E + oa + st * k; for (int c = 0; c < q; c++) for (int i = 2; i < ld; i++) pk[i + ld * c] += a[i + ld * c]; }      /* + [0 0; R_1 L_1] */
        if (k <= db) { const double *b = E + ob + st * k; for (int i = 2 * ld; i < ld * q; i++) pk[i] += b[i]; }                                       /* + [0 V_2; 0 L_2] */
    }
}
/* any number of rows (more than eighteen trend functions) */
static void tree_merge_any(double *E, size_t o, size_t oa, size_t ob, int d, int da, int db, int q, int ld)
{
    size_t st = (size_t) ld * q;
    for (int k = 0; k <= d; k++) {
        double *pk = E + o + st * k;
        for (size_t i = 0; i < st; i++) pk[i] = 0;
        for (int ka = imax(0, k - db); ka <= imin(k, da); ka++) {
            const double *y = E + oa + st * ka, *z = E + ob + st * (k - ka);
            for (int j = 0; j < q; j++) for (int i = 0; i < ld; i++) pk[i + ld * j] += z[i] * y[ld * j] + z[i + ld] * y[ld * j + 1];
        }
        if (k <= da) { const double *a = E + oa + st * k; for (int c = 0; c < q; c++) for (int i = 2; i < ld; i++) pk[i + ld * c] += a[i + ld * c]; }
        if (k <= db) { const double *b = E + ob + st * k; for (int i = 2 * ld; i < ld * q; i++) pk[i] += b[i]; }
    }
}
static void tree_merge(det_tree *T, int nd)
{
    int a = T->lft[nd], b = T->rgt[nd], q = 2 + T->p;
#define MERGE(LD) tree_merge_(T->E, T->off[nd], T->off[a], T->off[b], T->deg[nd], T->deg[a], T->deg[b], q, LD)
    switch (T->ld) {
    case 2: MERGE(2); break;
    case 4: MERGE(4); break;
    case 6: MERGE(6); break;
    case 8: MERGE(8); break;
    case 10: MERGE(10); break;
    case 12: MERGE(12); break;
    case 14: MERGE(14); break;
    case 16: MERGE(16); break;
    case 18: MERGE(18); break;
    case 20: MERGE(20); break;
    default: tree_merge_any(T->E, T->off[nd], T->off[a], T->off[b], T->deg[nd], T->deg[a], T->deg[b], q, T->ld);
    }
#undef MERGE
}
/* the nodes over the leaves i1..i2, without their coefficients (a leaf's lft is minus its number); returns the node's number */
typedef struct { double V, h, ch; } nodesum;
static int tree_node(det_tree *T, int i1, int i2, size_t *len, nodesum *s)
{
    int a, b = 0;
    if (i1 == i2) { s->h = T->l[i1]; s->V = T->om2[i1] * s->h; s->ch = fabs(T->c[i1]) * s->h; a = -(i1 + 1); }
    else {
        nodesum u, v; int im = i1 + (i2 - i1) / 2;
        a = tree_node(T, i1, im, len, &u); b = tree_node(T, im + 1, i2, len, &v);
        s->V = u.V + v.V; s->h = u.h + v.h; s->ch = u.ch + v.ch;
    }
    int nd = T->nn++;
    double Vh = s->V * s->h, tn = s->ch > T->cm * (1 + 1e-9) ? -1.0 : dmin(T->tcap, T->X * (1 + 1e-9) / (2 * Vh));    /* (tn < 0: not to be used) */
    T->off[nd] = *len; T->deg[nd] = tn < 0 ? -1 : tree_deg(2 * tn * Vh); T->tn[nd] = tn; T->Vh[nd] = Vh; T->lft[nd] = a; T->rgt[nd] = b;
    *len += (size_t) (T->deg[nd] + 1) * T->ld * (2 + T->p);
    return nd;
}
static void tree_clear(det_tree *T) { free(T->l); free(T->pc); free(T->off); free(T->E); T->l = NULL; T->pc = NULL; T->off = NULL; T->E = NULL; }
/* the tree for |t| <= tcap */
static int tree_build(det_tree *T, double tcap)
{
    const det_vmodel *M = T->VM; int n = 0;
    tree_clear(T);
    T->tcap = tcap; T->p = M->P->p; T->ld = 2 * ((3 + T->p) / 2); T->nn = T->nr = 0;
    int up = 0; for (int i = 0; i < M->np; i++) up |= M->c[i] > 0;
    T->up = up; T->X = up ? TREE_XUP : TREE_X; T->cm = up ? TREE_CUP : TREE_C;
    for (int i = 0; i < M->np; i++) n += tree_cut(M, i, tcap, T->X, T->cm);
    T->n = n;
    T->l = malloc((size_t) 4 * n * sizeof(double)); T->pc = malloc((size_t) 4 * n * sizeof(int));
    T->off = malloc((size_t) 2 * n * (sizeof(size_t) + 2 * sizeof(double) + 3 * sizeof(int)));
    if (!T->l || !T->pc || !T->off) return 1;
    T->om2 = T->l + n; T->c = T->om2 + n; T->r0 = T->c + n; T->jidx = T->pc + n; T->roots = T->jidx + n; T->rootj = T->roots + n;
    T->tn = (double *) (T->off + 2 * (size_t) n); T->Vh = T->tn + 2 * (size_t) n; T->deg = (int *) (T->Vh + 2 * (size_t) n); T->lft = T->deg + 2 * (size_t) n; T->rgt = T->lft + 2 * (size_t) n;
    for (int i = 0, k = 0; i < M->np; i++) {
        int ns = tree_cut(M, i, tcap, T->X, T->cm); double h = M->L[i] / ns;
        for (int m = 0; m < ns; m++, k++) {
            T->l[k] = h; T->om2[k] = M->om2[i]; T->c[k] = M->c[i]; T->pc[k] = M->pc[i]; T->r0[k] = M->r0[i] + m * h; T->jidx[k] = m == 0 ? M->jidx[i] : 0;
        }
    }
    size_t len = 0; nodesum s;
    for (int i1 = 0; i1 < n;) {
        int i2 = i1; while (i2 < n - 1 && T->jidx[i2 + 1] == 0) i2++;
        T->rootj[T->nr] = T->jidx[i1]; T->roots[T->nr++] = tree_node(T, i1, i2, &len, &s); i1 = i2 + 1;
    }
    leafwork *W = leafwork_new(M->P);
    T->E = malloc((len + 1) * sizeof(double));
    if (!W || !T->E) { leafwork_free(W); return 1; }
    /* (a node's parts come before it) */
    for (int nd = 0; nd < T->nn; nd++) {
        if (T->lft[nd] < 0) tree_leaf(T, W, nd, -T->lft[nd] - 1);
        else if (T->tn[nd] >= 0) tree_merge(T, nd);
    }
    leafwork_free(W);
    return 0;
}
det_tree *det_tree_new(const det_vmodel *VM, double tol)
{
    det_tree *T = calloc(1, sizeof *T);
    if (!T) return NULL;
    T->VM = VM;
    double z = tree_zcap(VM, tol);
    if (tree_build(T, z * z)) { det_tree_free(T); return NULL; }
    return T;
}
void det_tree_free(det_tree *T) { if (T) tree_clear(T); free(T); }

/* ---------------------------------------------------------------------------------------------------------------- */
/* the evaluation */
/* products without the special cases of C's complex multiplication (every number here is finite) */
static inline cdouble cm(cdouble a, cdouble b) { double x = creal(a), y = cimag(a), u = creal(b), v = cimag(b); return CPX(x * u - y * v, x * v + y * u); }
static inline cdouble cinvs(cdouble a) { double x = creal(a), y = cimag(a), m = 1 / (x * x + y * y); return CPX(x * m, -y * m); }
static inline cdouble lcget(const det_lc *a, int l) { return CPX(a->re[l], a->im[l]); }
static inline void lcset(det_lc *a, int l, cdouble v) { a->re[l] = creal(v); a->im[l] = cimag(v); }

int det_twork_init(det_twork *W, const det_tree *T)
{
    const det_vmodel *M = T->VM; int p = T->p, N = M->N, r = M->r, nq = M->P->nj + 2, r1 = imax(r, 1);
    memset(W, 0, sizeof *W);
    W->p = p; W->N = N; W->r = r; W->nq = nq;
    size_t NN = (size_t) N * N;
    W->S = calloc(2 * NN + (size_t) N * (r + 1) + (size_t) N * r1 + 2 * nq + N + 5 * (size_t) p, sizeof(det_lc));
    W->Hm = malloc(((size_t) 2 * r1 * r1 + (size_t) (r + 1) * (r + 1) + 3 * r1 + 2 * NN + (size_t) N * (r + 1) + (size_t) TW * (r + 1) + (size_t) TW * r1 + N + 5 * (size_t) r1 + 2 * (size_t) (r + 1)) * sizeof(cdouble));
    W->qs = malloc((size_t) nq * TW * sizeof(double)); W->qidx = malloc((nq + N) * sizeof(int));
    if (!W->S || !W->Hm || !W->qs || !W->qidx) { det_twork_free(W); return 1; }
    W->A = W->S + NN; W->X = W->A + NN; W->Z = W->X + (size_t) N * (r + 1); W->q = W->Z + (size_t) N * r1; W->gq = W->q + nq; W->m = W->gq + nq; W->pw = W->m + N;
    W->H0 = W->Hm + (size_t) r1 * r1; W->Q = W->H0 + (size_t) r1 * r1; W->w1 = W->Q + (size_t) (r + 1) * (r + 1); W->v1 = W->w1 + r1; W->v2 = W->v1 + r1;
    W->Sc = W->v2 + r1; W->Ac = W->Sc + NN; W->Xc = W->Ac + NN; W->C = W->Xc + (size_t) N * (r + 1); W->Nc = W->C + (size_t) TW * (r + 1); W->sb = W->Nc + (size_t) TW * r1;
    W->G = W->sb + N; W->cn = W->G + 5 * (size_t) r1; W->cd = W->cn + r + 1; W->up = T->up;
    W->act = W->qidx + nq;
    return 0;
}
void det_twork_free(det_twork *W)
{
    free(W->blk); free(W->M4); free(W->ls); free(W->S); free(W->Hm); free(W->qs); free(W->qidx);
    memset(W, 0, sizeof *W);
}
static int tw_push(det_twork *W, int nd, int j)
{
    if (W->K == W->cap) {
        int nc = W->cap ? 2 * W->cap : 64;
        int *b = malloc((size_t) 3 * nc * sizeof(int));
        det_lc *M4 = malloc((size_t) 6 * nc * sizeof(det_lc)); double *ls = malloc((size_t) nc * TW * sizeof(double));
        if (!b || !M4 || !ls) { free(b); free(M4); free(ls); return 1; }
        /* (only the list is filled while it grows) */
        if (W->K > 0) { memcpy(b, W->blk, W->K * sizeof(int)); memcpy(b + nc, W->bj, W->K * sizeof(int)); }
        free(W->blk); free(W->M4); free(W->ls);
        W->blk = b; W->bj = b + nc; W->dg = b + 2 * nc; W->M4 = M4; W->ps = M4 + (size_t) 4 * nc; W->ls = ls; W->cap = nc;
    }
    W->blk[W->K] = nd; W->bj[W->K++] = j;
    return 0;
}
/* the largest blocks below node nd that serve |t| = tau, from left to right */
static int tree_select(det_twork *W, const det_tree *T, int nd, double tau, int jl)
{
    if (tau <= T->tn[nd] * (1 + 1e-12) || T->lft[nd] < 0) return tw_push(W, nd, jl);
    return tree_select(W, T, T->lft[nd], tau, jl) || tree_select(W, T, T->rgt[nd], tau, 0);
}
/* the polynomial of degree d with coefficients e[st k], k = 0..d, at t = i tau on all lanes: two Horner sums in x = -tau^2 */
static void tree_poly(det_lc *restrict out, const double *restrict e, size_t st, int d, const double *restrict tau, const double *restrict x)
{
    int k = d - (d & 1); double a0 = e[st * k], b0 = (d & 1) ? e[st * d] : 0.0;
    /* (eight lanes at a time: the running sums fit the registers) */
    for (int h = 0; h < TW; h += 8) {
        double a[8], b[8], y[8];
        for (int l = 0; l < 8; l++) { a[l] = a0; b[l] = b0; y[l] = x[h + l]; }
        for (int m = k - 2; m >= 0; m -= 2) {
            double ea = e[st * m], eb = e[st * (m + 1)];
            for (int l = 0; l < 8; l++) a[l] = a[l] * y[l] + ea;
            for (int l = 0; l < 8; l++) b[l] = b[l] * y[l] + eb;
        }
        for (int l = 0; l < 8; l++) { out->re[h + l] = a[l]; out->im[h + l] = b[l] * tau[h + l]; }
    }
}
/* w = [a b] times the vector (u, v) of lanes: w = a u + b v, or with sg = -1 a u - b v */
TREE_INLINE void lc_lin2(det_lc *restrict w, const det_lc *restrict a, const det_lc *restrict u, const det_lc *restrict b, const det_lc *restrict v, double sg)
{
    LANES {
        double ar = a->re[l], ai = a->im[l], ur = u->re[l], ui = u->im[l], br = sg * b->re[l], bi = sg * b->im[l], vr = v->re[l], vi = v->im[l];
        w->re[l] = ar * ur - ai * ui + br * vr - bi * vi; w->im[l] = ar * ui + ai * ur + br * vi + bi * vr;
    }
}
/* a += b c, a -= b c, a = b c */
TREE_INLINE void lc_mac(det_lc *restrict a, const det_lc *restrict b, const det_lc *restrict c)
{
    LANES { double br = b->re[l], bi = b->im[l], cr = c->re[l], ci = c->im[l]; a->re[l] = a->re[l] + br * cr - bi * ci; a->im[l] = a->im[l] + br * ci + bi * cr; }
}
TREE_INLINE void lc_msc(det_lc *restrict a, const det_lc *restrict b, const det_lc *restrict c)
{
    LANES { double br = b->re[l], bi = b->im[l], cr = c->re[l], ci = c->im[l]; a->re[l] = a->re[l] - br * cr + bi * ci; a->im[l] = a->im[l] - br * ci - bi * cr; }
}
TREE_INLINE void lc_rmul(det_lc *restrict a, const det_lc *restrict b)      /* a = a b */
{
    LANES { double x = a->re[l], y = a->im[l], cr = b->re[l], ci = b->im[l]; a->re[l] = x * cr - y * ci; a->im[l] = x * ci + y * cr; }
}
TREE_INLINE void lc_axpy(det_lc *restrict a, double f, const det_lc *restrict b) { LANES a->re[l] += f * b->re[l]; LANES a->im[l] += f * b->im[l]; }
TREE_INLINE void lc_add(det_lc *restrict a, const det_lc *restrict b) { LANES a->re[l] += b->re[l]; LANES a->im[l] += b->im[l]; }
TREE_INLINE void lc_scale(det_lc *restrict a, const double *restrict s) { LANES a->re[l] *= s[l]; LANES a->im[l] *= s[l]; }
/* S += T_i (H_j + F_j) + T_j H_i - L */
TREE_INLINE void lc_sigma(det_lc *restrict S, const det_lc *restrict Ti, const det_lc *restrict Tj, const det_lc *restrict Hi, const det_lc *restrict Hj, const det_lc *restrict Fj, const det_lc *restrict L)
{
    LANES {
        double hr = Hj->re[l] + Fj->re[l], hi = Hj->im[l] + Fj->im[l], ar = Ti->re[l], ai = Ti->im[l], br = Tj->re[l], bi = Tj->im[l], gr = Hi->re[l], gi = Hi->im[l];
        S->re[l] = S->re[l] + ar * hr - ai * hi + br * gr - bi * gi - L->re[l];
        S->im[l] = S->im[l] + ar * hi + ai * hr + br * gi + bi * gr - L->im[l];
    }
}
/* the size of the vector (u, v) divided out, its logarithm added to a; the reciprocal in si */
static void lc_rescale(det_lc *restrict u, det_lc *restrict v, double *restrict a, double *restrict si)
{
    double sc[TW];
    LANES { double x = fabs(u->re[l]) + fabs(u->im[l]), y = fabs(v->re[l]) + fabs(v->im[l]); sc[l] = x > y ? x : y; }
    LANES a[l] += log(sc[l]);
    LANES si[l] = 1 / sc[l];
    lc_scale(u, si); lc_scale(v, si);
}

/* the coefficients of det(I - s H) in s into C (r + 1): H to Hessenberg form by elimination with pivoting, then the recursion
 * for its leading characteristic polynomials (H and Q are overwritten) */
static void charcoef(cdouble *C, cdouble *H, cdouble *Q, int r)
{
#define HH(i, j) H[(i) + (j) * r]
#define QQ(i, j) Q[(i) + (j) * (r + 1)]
    for (int k = 0; k + 2 < r; k++) {
        int pv = k + 1; double am = cabs2(HH(k + 1, k));
        for (int i = k + 2; i < r; i++) { double a = cabs2(HH(i, k)); if (a > am) { am = a; pv = i; } }
        if (am == 0) continue;
        if (pv != k + 1) {
            for (int j = 0; j < r; j++) { cdouble t = HH(k + 1, j); HH(k + 1, j) = HH(pv, j); HH(pv, j) = t; }
            for (int i = 0; i < r; i++) { cdouble t = HH(i, k + 1); HH(i, k + 1) = HH(i, pv); HH(i, pv) = t; }
        }
        cdouble ip = cinvs(HH(k + 1, k));
        for (int i = k + 2; i < r; i++) {
            cdouble f = cm(HH(i, k), ip);
            for (int j = k; j < r; j++) HH(i, j) = csub(HH(i, j), cm(f, HH(k + 1, j)));
            for (int m = 0; m < r; m++) HH(m, k + 1) = cadd(HH(m, k + 1), cm(f, HH(m, i)));
        }
    }
    /* q_i(s) = det(I - s H_i): q_i = (1 - s h_ii) q_{i-1} - sum_m s^{m+1} h_{i-m,i} (prod of m subdiagonals) q_{i-m-1} */
    for (int m = 0; m <= r; m++) QQ(m, 0) = m == 0 ? DONE : DZERO;
    for (int i = 1; i <= r; i++) {
        for (int m = 0; m <= r; m++) QQ(m, i) = QQ(m, i - 1);
        for (int m = 1; m <= i; m++) QQ(m, i) = csub(QQ(m, i), cm(HH(i - 1, i - 1), QQ(m - 1, i - 1)));
        cdouble sb = DONE;
        for (int m = 1; m < i; m++) {
            sb = cm(sb, HH(i - m, i - m - 1)); cdouble f = cm(HH(i - m - 1, i - 1), sb);
            for (int k = 0; k < i - m; k++) QQ(k + m + 1, i) = csub(QQ(k + m + 1, i), cm(f, QQ(k, i - m - 1)));
        }
    }
    for (int m = 0; m <= r; m++) C[m] = QQ(m, r);
#undef HH
#undef QQ
}
/* q = the n coefficients of x' adj(I - s A) y, A' = H[i0:i0+n, i0:i0+n] (H r x r), with the coefficients of det(I - s A) in W->cd:
 * from a second determinant,
 *
 *     det(I - s (A - kap y x')) = det(I - s A) + kap s x' adj(I - s A) y,
 *
 * kap such that the two matrices are of one size.  (The recursion v_k = A v_{k-1} + C_k y of before loses digits with every step: a
 * fixed start with twelve trend functions or more had its density off by 1e-9 to 1e-6.)  q may be x */
static void adjform(cdouble *q, det_twork *W, int i0, int n, const cdouble *x, const cdouble *y)
{
    int r = W->r; const cdouble *H = W->H0 + i0 + (size_t) i0 * r; cdouble *B = W->Hm, *D = W->cn; double a = 0, ax = 0, ay = 0;
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) a = dmax(a, cabs2(H[i + (size_t) j * r]));
    for (int i = 0; i < n; i++) { ax = dmax(ax, cabs2(x[i])); ay = dmax(ay, cabs2(y[i])); }
    if (n <= 1 || ax == 0 || ay == 0 || a == 0) {
        cdouble acc = DZERO; for (int i = 0; i < n; i++) acc = cadd(acc, cm(x[i], y[i]));
        for (int k = 0; k < n; k++) q[k] = k == 0 ? acc : DZERO;
        return;
    }
    double kap = sqrt(a / (ax * ay));
    for (int j = 0; j < n; j++) { cdouble f = cscale(kap, y[j]); for (int i = 0; i < n; i++) B[i + (size_t) j * n] = csub(H[i + (size_t) j * r], cm(f, x[i])); }
    charcoef(D, B, W->Q, n);
    for (int k = 0; k < n; k++) q[k] = cscale(1 / kap, csub(D[k + 1], W->cd[k + 1]));
}
/* N(s) = (Dv w)' adj(I - s A) w, A = H', and det(I - s A) where one eigenvalue mu of A is far above the others, as it is above the
 * unit root, where it grows like e^{2c}: the recursion of before multiplied by A r - 1 times and kept nothing of the leading
 * coefficients, which the integrand needs at a large s (a level and a trend with a break, c = 9, gamma0 = 6: exp(g0^2 s N/P)
 * overflowed).  The eigenvector z (largest component one) by iteration, and with S = [1 0; z_2 I]
 *
 *     S^{-1} A S = [mu b'; 0 A_2],   det(I - s A) = (1 - s mu) P_2(s),   N = x_1 y_1 P_2 + s x_1 b' v(s) + (1 - s mu) x_2' v(s),
 *
 * x = S' Dv w, y = S^{-1} w, v(s) = adj(I - s A_2) y_2 (adjform).  0 where the iteration does not settle: then no eigenvalue is far
 * above the others and adjform on the whole loses nothing */
static int tree_deflate(det_twork *W, const det_vmodel *M, int l)
{
    int r = W->r, q = 0, n = r - 1, ok = 0; cdouble *H = W->H0, *w = W->w1, *z = W->G, *y = z + r, *x = y + r, *v = x + r, *u = v + r, mu, *c = W->cd;
#define HT(i, j) H[(i) + (size_t) (j) * r]
    for (int i = 0; i < r; i++) z[i] = DONE;
    for (int it = 0; it < 24 && !ok; it++) {
        for (int i = 0; i < r; i++) { cdouble acc = DZERO; for (int j = 0; j < r; j++) acc = cadd(acc, cm(HT(j, i), z[j])); u[i] = acc; }
        q = 0; for (int i = 1; i < r; i++) if (cabs2(u[i]) > cabs2(u[q])) q = i;
        if (cabs2(u[q]) == 0) return 0;
        cdouble iu = cinvs(u[q]); double d = 0;
        for (int i = 0; i < r; i++) { cdouble a = cm(u[i], iu); double e = sqrt(cabs2(csub(a, z[i]))); if (!(e <= d)) d = e; z[i] = a; }
        ok = d <= 1e-15;
    }
    if (!ok) return 0;
    for (int i = 0; i < r; i++) { y[i] = w[i]; x[i] = cscale(M->Dv[i], w[i]); }
    if (q != 0) {                                    /* (the largest component first) */
        for (int j = 0; j < r; j++) { cdouble a = HT(0, j); HT(0, j) = HT(q, j); HT(q, j) = a; }
        for (int i = 0; i < r; i++) { cdouble a = HT(i, 0); HT(i, 0) = HT(i, q); HT(i, q) = a; }
        cdouble a = z[0]; z[0] = z[q]; z[q] = a; a = y[0]; y[0] = y[q]; y[q] = a; a = x[0]; x[0] = x[q]; x[q] = a;
    }
    mu = DZERO; for (int j = 0; j < r; j++) mu = cadd(mu, cm(HT(j, 0), z[j]));      /* (the eigenvalue from the settled vector) */
    for (int i = 1; i < r; i++) { x[0] = cadd(x[0], cm(z[i], x[i])); y[i] = csub(y[i], cm(z[i], y[0])); }
    /* A_2' = H[1:, 1:] - b z_2', its transpose kept as H is; b' = the first row of A, H[1:, 0] */
    cdouble *B = W->Hm;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) B[j + (size_t) i * n] = HT(j + 1, i + 1) = csub(HT(j + 1, i + 1), cm(z[i + 1], HT(j + 1, 0)));
    charcoef(c, B, W->Q, n);
    for (int k = 0; k <= r; k++) W->C[k + (size_t) l * (r + 1)] = csub(k <= n ? c[k] : DZERO, k > 0 ? cm(mu, c[k - 1]) : DZERO);
    for (int i = 0; i < n; i++) u[i] = HT(i + 1, 0);
    adjform(v, W, 1, n, u, y + 1);                   /* b' v(s), then x_2' v(s) */
    adjform(u, W, 1, n, x + 1, y + 1);
    cdouble pb = DZERO, px = DZERO, xy = cm(x[0], y[0]);      /* b' v_{k-1}, x_2' v_{k-1} */
    for (int k = 0; k <= n; k++) {
        cdouble b = k < n ? v[k] : DZERO, a = k < n ? u[k] : DZERO;
        W->Nc[k + (size_t) l * r] = csub(cadd(cadd(cm(xy, c[k]), cm(x[0], pb)), a), cm(mu, px));
        pb = b; px = a;
    }
#undef HT
    return 1;
}
/* the fixed start's part at lane l, from X = M_0^{-1} [L, (t B - b_1/2 E_11) m] (m the mean per unit of J(0)): cf = phi(0)/2 + m'
 * X_{r+1}, and the coefficients of N(s) = w' Dv adj(I - s H') w, w = X_{1:r}' m + L' y, by adjform.  With the start in the denominator (GLS detrending, model_gls_fixed) V has J(0) b' (ell + J(0) y) + J(0)^2 cq more,
 * b = bq: t b/2 in the right-hand side r + 1, and cf + t (cq + b' y + b' m/2 + (Sigma b)' X_{r+1}), w + t X_{1:r}' Sigma b */
static void tree_start(det_twork *W, const det_vmodel *M, int l)
{
    int N = W->N, r = W->r; const cdouble *X = W->Xc; cdouble *w = W->w1, *v = W->v1, acc = DZERO;
    for (int i = 0; i < N; i++) acc = cadd(acc, cm(lcget(&W->m[i], l), X[i + (size_t) r * N]));
    W->cf[l] = cadd(cscale(0.5, W->f0[l]), acc);
    int lin = M->cq != 0; if (M->bq) for (int i = 0; i < N; i++) lin |= M->bq[i] != 0;
    cdouble *sb = W->sb, t = CPX(0, W->tau[l]);
    if (lin) {
        acc = CPX(M->cq, 0);
        for (int i = 0; i < N; i++) {
            sb[i] = DZERO; for (int k = 0; k < N; k++) sb[i] = cadd(sb[i], cscale(M->bq[k], lcget(&W->S[i + (size_t) k * N], l)));
            acc = cadd(acc, cadd(cscale(M->bq[i], caddr(cscale(0.5, lcget(&W->m[i], l)), M->yb[i])), cm(sb[i], X[i + (size_t) r * N])));
        }
        W->cf[l] = cadd(W->cf[l], cm(t, acc));
    }
    for (int j = 0; j < r; j++) {
        acc = DZERO; for (int i = 0; i < N; i++) acc = cadd(acc, caddr(cm(lcget(&W->m[i], l), X[i + (size_t) j * N]), M->Lx[i + (size_t) j * N] * M->yb[i]));
        if (lin) { cdouble s = DZERO; for (int i = 0; i < N; i++) s = cadd(s, cm(sb[i], X[i + (size_t) j * N])); acc = cadd(acc, cm(t, s)); }
        w[j] = acc;
    }
    if (r > 1 && W->up && tree_deflate(W, M, l)) return;
    for (int j = 0; j < r; j++) v[j] = cscale(M->Dv[j], w[j]);
    memcpy(W->cd, W->C + (size_t) l * (r + 1), (size_t) (r + 1) * sizeof(cdouble));
    adjform(W->Nc + (size_t) l * imax(r, 1), W, 0, r, v, w);
}
/* the closing linear algebra of lane l with row exchanges: log D_V = int c + log W + log det M_0, M_0 = I - 2 (t B - b_1/2 E_11)
 * Sigma, and the coefficients of det(I - s H), H = 2 Dv L' Sigma M_0^{-1} L */
static void tree_close1(det_twork *W, const det_vmodel *M, int l)
{
    int N = W->N, r = W->r, fix = M->start == 1, nx = fix ? r + 1 : r, neg = 0;
    cdouble *S = W->Sc, *A = W->Ac, *X = W->Xc, *H = W->Hm, t = CPX(0, W->tau[l]), b1 = lcget(&W->b1, l), ld = DZERO; const double *B = M->B, *Lx = M->Lx;
#define AT(a, i, j) (a)[(i) + (size_t) (j) * N]
    for (int i = 0; i < N * N; i++) S[i] = lcget(&W->S[i], l);
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {
        cdouble acc = DZERO; for (int k = 0; k < N; k++) acc = cadd(acc, cscale(AT(B, i, k), AT(S, k, j)));
        acc = cscale(-2, cm(t, acc)); if (i == 0) acc = cadd(acc, cm(b1, AT(S, 0, j))); if (i == j) acc = caddr(acc, 1);
        AT(A, i, j) = acc;
    }
    for (int j = 0; j < r; j++) for (int i = 0; i < N; i++) AT(X, i, j) = CPX(AT(Lx, i, j), 0);
    if (fix) for (int i = 0; i < N; i++) {
        cdouble acc = DZERO; for (int k = 0; k < N; k++) acc = cadd(acc, cscale(AT(B, i, k), lcget(&W->m[k], l)));
        if (M->bq) acc = caddr(acc, M->bq[i] / 2);
        acc = cm(t, acc); if (i == 0) acc = csub(acc, cscale(0.5, cm(b1, lcget(&W->m[0], l))));
        AT(X, i, r) = acc;
    }
    for (int k = 0; k < N; k++) {
        int pv = k; double am = cabs2(AT(A, k, k)); for (int i = k + 1; i < N; i++) { double a = cabs2(AT(A, i, k)); if (a > am) { am = a; pv = i; } }
        if (pv != k) {
            neg = !neg;
            for (int j = k; j < N; j++) { cdouble u = AT(A, k, j); AT(A, k, j) = AT(A, pv, j); AT(A, pv, j) = u; }
            for (int j = 0; j < nx; j++) { cdouble u = AT(X, k, j); AT(X, k, j) = AT(X, pv, j); AT(X, pv, j) = u; }
        }
        ld = cadd(ld, clog(AT(A, k, k))); cdouble ip = cinv(AT(A, k, k));
        for (int i = k + 1; i < N; i++) {
            cdouble f = cm(AT(A, i, k), ip);
            for (int j = k + 1; j < N; j++) AT(A, i, j) = csub(AT(A, i, j), cm(f, AT(A, k, j)));
            for (int j = 0; j < nx; j++) AT(X, i, j) = csub(AT(X, i, j), cm(f, AT(X, k, j)));
        }
        AT(A, k, k) = ip;
    }
    for (int j = 0; j < nx; j++) for (int i = N - 1; i >= 0; i--) {
        cdouble acc = AT(X, i, j); for (int k = i + 1; k < N; k++) acc = csub(acc, cm(AT(A, i, k), AT(X, k, j)));
        AT(X, i, j) = cm(acc, AT(A, i, i));
    }
    lcset(&W->lD, l, cadd(caddr(cadd(lcget(&W->lw, l), ld), M->C1), CPX(0, neg ? M_PI : 0)));
    for (int j = 0; j < r; j++) {                       /* H = 2 Dv L' (Sigma X) */
        for (int i = 0; i < N; i++) { cdouble acc = DZERO; for (int k = 0; k < N; k++) acc = cadd(acc, cm(AT(S, i, k), AT(X, k, j))); A[i] = acc; }
        for (int i = 0; i < r; i++) { cdouble acc = DZERO; for (int k = 0; k < N; k++) acc = cadd(acc, cscale(AT(Lx, k, i), A[k])); H[i + (size_t) j * r] = cscale(2 * M->Dv[i], acc); }
    }
#undef AT
    if (fix) memcpy(W->H0, H, (size_t) r * r * sizeof(cdouble));
    charcoef(W->C + (size_t) l * (r + 1), H, W->Q, r);
    if (fix) tree_start(W, M, l);
}
/* the same on all lanes at once, by elimination without row exchanges; a lane where a pivot is small beside the column below it goes
 * to tree_close1, which exchanges.  The rows of M_0 where B and E_11 are zero (least squares: the functionals J(a) at the jumps and
 * J(0)) are those of the unit matrix and need no elimination */
static void tree_close(det_twork *W, const det_vmodel *M)
{
    int N = W->N, r = W->r, nx = r, *act = W->act; const double *Lx = M->Lx, *B = M->B; det_lc *S = W->S, *A = W->A, *X = W->X, *Z = W->Z; double pg[TW];
#define AT(a, i, j) (a)[(i) + (size_t) (j) * N]
    for (int i = 0; i < N; i++) { act[i] = i == 0; for (int k = 0; k < N; k++) if (AT(B, i, k) != 0) act[i] = 1; }
    for (int j = 0; j < N; j++) for (int i = 0; i < j; i++) AT(S, j, i) = AT(S, i, j);
    LANES { pg[l] = 1; W->det.re[l] = 1; W->det.im[l] = 0; }
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {      /* M_0 = I - 2 t B Sigma + b_1 E_11 Sigma */
        det_lc a; memset(&a, 0, sizeof a);
        if (act[i]) {
            for (int k = 0; k < N; k++) if (AT(B, i, k) != 0) lc_axpy(&a, AT(B, i, k), &AT(S, k, j));
            LANES { double u = a.re[l], v = a.im[l], f = 2 * W->tau[l]; a.re[l] = f * v; a.im[l] = -f * u; }
            if (i == 0) lc_mac(&a, &W->b1, &AT(S, 0, j));
        }
        if (i == j) LANES a.re[l] += 1;
        AT(A, i, j) = a;
    }
    for (int j = 0; j < r; j++) for (int i = 0; i < N; i++) { det_lc *x = &AT(X, i, j); double e = AT(Lx, i, j); LANES x->re[l] = e; LANES x->im[l] = 0; }
    if (M->start == 1) {                                /* one more right-hand side, (t B - b_1/2 E_11) times the mean (and t bq/2) */
        nx = r + 1;
        for (int i = 0; i < N; i++) {
            det_lc a; memset(&a, 0, sizeof a);
            for (int k = 0; k < N; k++) if (AT(B, i, k) != 0) lc_axpy(&a, AT(B, i, k), &W->m[k]);
            LANES { double u = a.re[l], v = a.im[l], f = W->tau[l]; a.re[l] = -f * v; a.im[l] = f * u; }
            if (M->bq && M->bq[i] != 0) { double b = M->bq[i] / 2; LANES a.im[l] += b * W->tau[l]; }
            if (i == 0) { det_lc h = W->b1; LANES { h.re[l] *= 0.5; h.im[l] *= 0.5; } lc_msc(&a, &h, &W->m[0]); }
            AT(X, i, r) = a;
        }
    }
    for (int k = 0; k < N; k++) {
        if (!act[k]) continue;
        det_lc *pk = &AT(A, k, k); double pm[TW];
        LANES pm[l] = pk->re[l] * pk->re[l] + pk->im[l] * pk->im[l];
        for (int i = k + 1; i < N; i++) if (act[i]) {   /* (the check on the pivot) */
            const det_lc *ai = &AT(A, i, k);
            LANES { double v = pm[l] - 1e-3 * (ai->re[l] * ai->re[l] + ai->im[l] * ai->im[l]); pg[l] = v < pg[l] ? v : pg[l]; }
        }
        lc_rmul(&W->det, pk);                           /* the determinant, and the pivot's reciprocal in its place */
        LANES { double m = 1 / pm[l]; pk->re[l] *= m; pk->im[l] *= -m; }
        for (int i = k + 1; i < N; i++) if (act[i]) {
            det_lc *f = &AT(A, i, k); lc_rmul(f, pk);
            for (int j = 0; j < N; j++) if (j > k || !act[j]) lc_msc(&AT(A, i, j), f, &AT(A, k, j));      /* (the columns of the rows not eliminated, left of k as well) */
            for (int j = 0; j < nx; j++) lc_msc(&AT(X, i, j), f, &AT(X, k, j));
        }
    }
    for (int j = 0; j < nx; j++) for (int i = N - 1; i >= 0; i--) if (act[i]) {
        for (int k = 0; k < N; k++)                     /* (the rows not eliminated: X there is L's, known from the start) */
            if ((k > i || !act[k]) && k != i) lc_msc(&AT(X, i, j), &AT(A, i, k), &AT(X, k, j));
        lc_rmul(&AT(X, i, j), &AT(A, i, i));
    }
    for (int j = 0; j < r; j++) for (int i = 0; i < N; i++) {      /* H = 2 Dv L' (Sigma X), into A (r x r) */
        det_lc a; memset(&a, 0, sizeof a); for (int k = 0; k < N; k++) lc_mac(&a, &AT(S, i, k), &AT(X, k, j));
        AT(Z, i, j) = a;
    }
    for (int j = 0; j < r; j++) for (int i = 0; i < r; i++) {
        det_lc a; memset(&a, 0, sizeof a); for (int k = 0; k < N; k++) if (AT(Lx, k, i) != 0) lc_axpy(&a, 2 * M->Dv[i] * AT(Lx, k, i), &AT(Z, k, j));
        A[i + j * r] = a;
    }
    LANES {
        cdouble *C = W->C + (size_t) l * (r + 1);
        if (!(pg[l] > 0)) { tree_close1(W, M, l); continue; }
        lcset(&W->lD, l, caddr(cadd(lcget(&W->lw, l), clog(lcget(&W->det, l))), M->C1));
        if (nx > r) {
            for (int i = 0; i < r * r; i++) W->H0[i] = W->Hm[i] = lcget(&A[i], l);
            charcoef(C, W->Hm, W->Q, r);
            for (int i = 0; i < N * nx; i++) W->Xc[i] = lcget(&X[i], l);
            tree_start(W, M, l);
        } else if (r == 1) { C[0] = DONE; C[1] = cneg(lcget(&A[0], l)); }
        else if (r == 2) {
            cdouble a = lcget(&A[0], l), c = lcget(&A[1], l), b = lcget(&A[2], l), d = lcget(&A[3], l);
            C[0] = DONE; C[1] = cneg(cadd(a, d)); C[2] = csub(cm(a, d), cm(b, c));
        } else {
            for (int i = 0; i < r * r; i++) W->Hm[i] = lcget(&A[i], l);
            charcoef(C, W->Hm, W->Q, r);
        }
    }
#undef AT
}

/* log D_V(t) (into W->lD) and the coefficients C_0 = 1, ..., C_r of D(s,t)/D_V(t) in s (into W->C) at the points t = i W->tau[l] */
static int tree_eval(det_twork *W, const det_tree *T, double tm)
{
    const det_vmodel *M = T->VM; int p = T->p, N = W->N, ld = T->ld, iz = 1 + M->P->nj, fix = M->start == 1, nq = 0; size_t st = (size_t) ld * (2 + p);
    double x[TW], as[TW], si[TW], cn = M->c[M->np - 1], v0 = M->v0; const double *tau = W->tau;
    det_lc u, v, a, b, iW, e, L, *S = W->S, *Tj = W->pw, *Hj = Tj + p, *Fj = Hj + p, *R1 = Fj + p, *R2 = R1 + p;
    LANES x[l] = -tau[l] * tau[l];
    W->K = 0;
    for (int k = 0; k < T->nr; k++) if (tree_select(W, T, T->roots[k], tm, T->rootj[k])) return 1;
    int K = W->K;
    /* backward: u(a) = M^{-1} u(b), M^{-1} = [M22 -M12; -M21 M11]; the terminal value: that of det_step_sweeps;
     * above the unit root one that vanishes with t, like |t|/c (with the other one W grows like e^c where D_V is e^{-c} + |t|
     * e^c/(2 c^2), so that det M_0 lost the digits of e^{2c}, 1e-7 at c = 10; with none the covariances grow like e^{2c}) */
    LANES {
        double at = 2 * fabs(tau[l]);
        lcset(&W->b1, l, cn > 0 ? cscale(at / (cn + sqrt(cn * cn + at)), CPX(-1, -0.5)) : cm(CPX(-1, -0.5), caddr(csq(CPX(cn * cn, -2 * tau[l])), cn)));
        u.re[l] = 1; u.im[l] = 0; v.re[l] = W->b1.re[l]; v.im[l] = W->b1.im[l]; as[l] = 0;
    }
    for (int k = K - 1; k >= 0; k--) {
        int nd = W->blk[k], d = W->dg[k] = imin(T->deg[nd], tree_deg(2 * tm * T->Vh[nd])); const double *E = T->E + T->off[nd]; det_lc *Mk = W->M4 + 4 * (size_t) k;
        tree_poly(&Mk[0], E, st, d, tau, x); tree_poly(&Mk[1], E + 1, st, d, tau, x); tree_poly(&Mk[2], E + ld, st, d, tau, x); tree_poly(&Mk[3], E + ld + 1, st, d, tau, x);
        lc_lin2(&a, &Mk[3], &u, &Mk[2], &v, -1); lc_lin2(&b, &Mk[0], &v, &Mk[1], &u, -1); u = a; v = b;
        if (k % 8 == 0) lc_rescale(&u, &v, as, si);     /* (a block grows the vector by e^8 at most: a new scale every eighth) */
        W->ps[2 * (size_t) k] = u; W->ps[2 * (size_t) k + 1] = v; memcpy(W->ls + (size_t) k * TW, as, sizeof as);
    }
    const double *ls0 = W->ls; const det_lc *p0 = W->ps;
    LANES {                                             /* the Wronskian is e^{ls0} W; iW = 1/W */
        cdouble Wc = csub(lcget(&p0[0], l), cscale(v0, lcget(&p0[1], l)));
        lcset(&W->lw, l, caddr(clog(Wc), ls0[l])); lcset(&iW, l, cinvs(Wc));
    }
    det_lc ip;                                          /* 1/Psi(0) */
    if (fix) {                                          /* E J(r) = Psi(r)/Psi(0) under the tilt, phi(0) = Psi_2(0)/Psi_1(0) */
        memset(W->m, 0, N * sizeof(det_lc));
        LANES { cdouble q = cinvs(lcget(&p0[0], l)); W->f0[l] = cm(lcget(&p0[1], l), q); lcset(&ip, l, q); lcset(&W->m[0], l, cscale(exp(-ls0[l]), q)); }
    }
    /* forward */
    memset(S, 0, (size_t) N * N * sizeof(det_lc)); memset(Hj, 0, p * sizeof(det_lc));
    LANES { u.re[l] = v0; u.im[l] = 0; v.re[l] = 1; v.im[l] = 0; as[l] = 0; }
#define UP(i, j) S[(i) <= (j) ? (i) + (size_t) (j) * N : (j) + (size_t) (i) * N]
    if (M->start == 2) {
        W->qidx[0] = N - 1; W->q[0] = u; memset(W->qs, 0, TW * sizeof(double)); nq = 1;
        det_lc *s = &UP(N - 1, N - 1); LANES lcset(s, l, cscale(v0, cm(lcget(&p0[0], l), lcget(&iW, l))));      /* J(0) with itself: F(0) Psi(0)/W */
    }
    for (int k = 0; k < K; k++) {
        int nd = W->blk[k], d = W->dg[k]; const double *E = T->E + T->off[nd], *ls = W->ls + (size_t) k * TW; const det_lc *Mk = W->M4 + 4 * (size_t) k, *pk = W->ps + 2 * (size_t) k;
        int newsc = k == 0 || k % 8 == 0 || k % 8 == 1;
        if (W->bj[k] > 0) {                             /* the functional J(a): with the points before, itself, and z so far */
            int ix = W->bj[k]; W->qidx[nq] = ix; W->q[nq] = u; memcpy(W->qs + (size_t) nq * TW, as, sizeof as); nq++;
            LANES {
                cdouble ps = cm(lcget(&pk[0], l), lcget(&iW, l));
                for (int m = 0; m < nq; m++) lcset(&UP(W->qidx[m], ix), l, cscale(exp(W->qs[l + (size_t) m * TW] + ls[l] - ls0[l]), cm(lcget(&W->q[m], l), ps)));
                ps = cscale(exp(as[l] + ls[l] - ls0[l]), ps);
                for (int i = 0; i < p; i++) { det_lc *s = &UP(ix, iz + i); lcset(s, l, cadd(lcget(s, l), cm(lcget(&Hj[i], l), ps))); }
            }
        }
        for (int i = 0; i < p; i++) {
            tree_poly(&R1[i], E + 2 + i, st, d, tau, x); tree_poly(&R2[i], E + ld + 2 + i, st, d, tau, x);
        }
        if (newsc) LANES { double f = exp(as[l] + ls[l] - ls0[l]); e.re[l] = f * iW.re[l]; e.im[l] = f * iW.im[l]; }      /* the factor e^{scales}/W changes with a scale only */
        if (nq > 0 && (newsc || W->bj[k] > 0)) for (int m = 0; m < nq; m++) {      /* (the same for the points before: F there, with its scale and Psi's) */
            const double *qs = W->qs + (size_t) m * TW; det_lc *g = &W->gq[m]; const det_lc *q = &W->q[m];
            LANES { double f = exp(qs[l] + ls[l] - ls0[l]), qr = q->re[l], qi = q->im[l]; g->re[l] = f * (iW.re[l] * qr - iW.im[l] * qi); g->im[l] = f * (iW.re[l] * qi + iW.im[l] * qr); }
        }
        for (int i = 0; i < p; i++) {                   /* T_i = R_i Psi(a), F_i = R_i F(a) */
            lc_lin2(&Fj[i], &R1[i], &u, &R2[i], &v, 1); lc_lin2(&Tj[i], &R1[i], &pk[0], &R2[i], &pk[1], 1);
        }
        if (fix) {
            det_lc g; LANES { double f = exp(ls[l] - ls0[l]); g.re[l] = f * ip.re[l]; g.im[l] = f * ip.im[l]; }
            if (W->bj[k] > 0) { det_lc *m = &W->m[W->bj[k]]; memset(m, 0, sizeof *m); lc_mac(m, &g, &pk[0]); }
            for (int i = 0; i < p; i++) lc_mac(&W->m[iz + i], &g, &Tj[i]);
        }
        for (int m = 0; m < nq; m++) for (int i = 0; i < p; i++) lc_mac(&UP(W->qidx[m], iz + i), &W->gq[m], &Tj[i]);      /* the points before the block with its z */
        for (int i = 0; i < p; i++) lc_rmul(&Tj[i], &e);
        for (int j = 0; j < p; j++) for (int i = 0; i <= j; i++) {
            tree_poly(&L, E + (2 + j) + (size_t) ld * (2 + i), st, d, tau, x);
            lc_sigma(&S[(iz + i) + (size_t) (iz + j) * N], &Tj[i], &Tj[j], &Hj[i], &Hj[j], &Fj[j], &L);
        }
        for (int i = 0; i < p; i++) lc_add(&Hj[i], &Fj[i]);
        lc_lin2(&a, &Mk[0], &u, &Mk[2], &v, 1); lc_lin2(&b, &Mk[1], &u, &Mk[3], &v, 1); u = a; v = b;
        if (k % 8 == 7) { lc_rescale(&u, &v, as, si); for (int i = 0; i < p; i++) lc_scale(&Hj[i], si); }
    }
    LANES {                                             /* the point r = 1: Psi = 1, no tail */
        cdouble w = lcget(&iW, l), e1 = cscale(exp(as[l] - ls0[l]), w);
        for (int m = 0; m < nq; m++) lcset(&UP(0, W->qidx[m]), l, cscale(exp(W->qs[l + (size_t) m * TW] - ls0[l]), cm(lcget(&W->q[m], l), w)));
        lcset(&S[0], l, cm(e1, lcget(&u, l)));
        for (int i = 0; i < p; i++) lcset(&UP(0, iz + i), l, cm(e1, lcget(&Hj[i], l)));
    }
#undef UP
    tree_close(W, M);
    return 0;
}
int det_tree_eval(det_twork *W, det_tree *T, int m)
{
    double tm = 0;
    LANES { if (l >= m) W->tau[l] = W->tau[m - 1]; tm = dmax(tm, fabs(W->tau[l])); }
    if (tm > T->tcap && tree_build(T, 1.5 * tm)) return 1;
    return tree_eval(W, T, tm);
}
