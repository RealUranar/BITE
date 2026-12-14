// Shell-pair data for the McMurchie-Davidson Coulomb kernels (internal header).
//
// ============================================================================================
// What it is
// ============================================================================================
// ShellPairData holds everything about a shell pair (a,b) that does not depend on the other
// index/indices of an integral, computed once and reused: (ab|c) for all auxiliary shells c,
// (ab|cd) for all ket pairs, and (two-centre / one-centre variant) the auxiliary side of (a|b)
// and (ab|c).
//
//  * Primitive pairs: only SIGNIFICANT ones are stored (see "Screening"), in SoA arrays of length
//    nprim: exponent sum p, 1/(2p), centre P, Gaussian-product prefactor Kab = exp(-mu |AB|^2),
//    screening bound, and the original primitive indices.
//  * Hermite -> AO matrix E (the form the fast kernels consume), for primitive pair k:
//        E[(k*nherm + h)*nrows_pad + row]
//    h = box index (md/hermite_box.hpp) of the Hermite triple (t,u,v), t+u+v <= L = la+lb;
//    row = output function pair  ((ka*nfa + fa)*ncontr_b + kb)*nfb + fb, i.e. exactly the
//    row-major [a][b] order of an output block (contraction slowest, angular fastest; fa/fb are
//    spherical components for Angular::Spherical, cartesian ones otherwise). The contraction
//    coefficients of BOTH shells and the cart->sph transformation of BOTH shells are folded in:
//        rho_row(r) = sum_k sum_h E[k][h][row] Lambda_h(r; p_k, P_k)
//    is the product density of output functions (a_fa^ka b_fb^kb) as a sum of Hermite Gaussians.
//    Rows nrows..nrows_pad-1 are zero padding (nrows_pad = multiple of 4, for SIMD tiles).
//  * E1: the raw 1-D Hermite tables of every stored primitive pair (md::hermite_e_1d layout,
//    x table, then y, then z; NO coefficients). The whole Gaussian-product factor Kab sits in the
//    x table (its E_0^{00} = Kab; y and z tables have E_0^{00} = 1), so Ex*Ey*Ez is the usual
//    3-D expansion. For sum-factorised consumers.
//
// One-centre variant (make_one_centre_data): a single shell a (b absent, lb = 0, P = A, p = a,
// Kab = 1, nfb = ncontr_b = 1). E / E1 (expansion of the auxiliary functions themselves) are only
// built on request (with_hermite); the 2c/3c kernels do not need them. In addition the
// one-centre data carries the "degree-group" weights used by the solid-harmonic Hermite kets:
// every function f of shell a with exponent a_k is
//        f = sum_j  wj[j][kc][k] * sum_{h'} Int_j[f][h'] Lambda_{h'}(r; a_k, A),  |h'| = l - 2j,
//        wj[j][kc][k] = coef[kc][k] * (2 a_k)^(-l) * a_k^j,
// with exponent-INDEPENDENT tables Int_j (ket_table()). For spherical shells only j = 0 occurs and
// Int_0 is the cart->sph matrix (r^l Y_lm = S_lm(grad_A) exp(-a r^2) / (2a)^l, Hobson). Hence a
// kernel can sum Hermite integrals over the primitives of such a shell BEFORE applying Int.
//
// ============================================================================================
// Screening (make_shell_pair_data)
// ============================================================================================
//  * Primitives whose coefficients vanish in every contraction (basis-file padding) are dropped.
//  * Primitive pairs with an underflowing Kab are dropped (exact zero contribution).
//  * Primitive pair k is dropped if  bound_k < threshold * max_k' bound_k', where
//        bound_k = wmax_k (pi/p_k)^(3/2) max_{(ca,cb)} prod_{d=x,y,z} sum_t |E_t^{i_d j_d}| (2 p_k)^(t/2)
//    (wmax_k = max_{ka,kb} |coef_a coef_b|; (i_d, j_d) = powers of the cartesian component pair
//    (ca, cb); Kab is inside E): the charge-like size of the primitive pair density, each Hermite
//    component weighted by the largest possible growth of its Coulomb potential derivatives
//    (alpha^(t/2) <= p^(t/2)). The maximum runs over actual component pairs (i+j+k = l is shared
//    between the directions; maximising each direction separately inflates the bound of tight
//    high-l primitives by orders of magnitude and made the relative cut unsafe).
//    Default threshold 1e-20. Measured on adversarial shells (exponents 1e-2..1e6, separations up to
//    15 bohr, tight / diffuse auxiliaries, l <= 4, erf and erfc; tests/unit/test_pair_data.cpp):
//    the screening error is <= 4e-21 of the Cauchy-Schwarz scale sqrt(max(ab|ab) max(c|c)) of every
//    block and below round-off (0 beyond 4x the summation noise) relative to max|block| for all
//    blocks within 1e6 of their Schwarz scale; only far-field remainders (blocks 1e7..1e10 below their
//    Schwarz scale, absolute size ~1e-14) change by up to 6e-14 of their own maximum.
//    threshold = 0 disables this test (every non-zero, non-underflowing pair is kept).
//    bound_k is the s-type estimate wmax_k Kab_k (pi/p_k)^(3/2) when the shell pair has a single
//    candidate primitive pair (no relative screening possible).

// ============================================================================================
// Ownership / lifetime
// ============================================================================================
// All arrays live in the Workspace passed to the builder (pointer-bump arena, no heap allocation
// once the workspace is warm). They stay valid until that workspace is released to a mark taken
// BEFORE the builder call. Typical driver pattern (one pair, many partners):
//     Workspace::Scope s(ws);                         // or a dedicated pair workspace
//     const ShellPairData ab = make_shell_pair_data(a, b, ang, ws);
//     for (c : aux) coulomb_3c(ab, c1[c], omega, ws, out);   // kernels' scopes sit above ab
// ShellPairData is a trivially copyable view; copying it does not copy the arrays.
//
// ============================================================================================
// Intended use by a four-centre kernel (bra pair ab, ket pair cd)
// ============================================================================================
//    (ab|cd)[row_ab][row_cd] = sum_{k in ab, l in cd} 2 pi^(5/2) / (p_k q_l sqrt(p_k + q_l))
//        sum_{h, h'} E_ab[k][h][row_ab] (-1)^{|h'|} E_cd[l][h'][row_cd] R_{h + h'}(alpha_kl, P_k - Q_l)
// with alpha = p q / (p + q), R from md::hermite_r_box / hermite_seeds_scaled at total
// L = L_ab + L_cd (h + h' = componentwise sum, looked up in box(L)), |h'| = t'+u'+v' (ket sign).
// Suggested contraction order: for each bra primitive k, accumulate over ALL ket primitives l
//        W_k[h][row_cd] = sum_l sum_h' sign(h') R_kl[h + h'] E_cd[l][h'][row_cd] * pref_kl
// (the ket Hermite->AO step is then done per (k, l) but contracted over l immediately), and finish
// with one dense product  out[row_ab][row_cd] += sum_{k,h} E_ab[k][h][row_ab] W_k[h][row_cd]
// (rows of both pairs already contracted and spherical: no later transformation). Both pairs are
// built with make_shell_pair_data; the structure needs no change for that use. E1/Px/inv_2p are
// available for kernels that prefer sum-factorised (x, y, z) transforms at high l.
#pragma once

#include <cstddef>

#include "bite/basis.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

/// Default relative primitive-pair screening threshold (see header comment).
inline constexpr double kPairThreshold = 1e-20;

struct ShellPairData {
  // ---- shells -------------------------------------------------------------------------------
  int la = 0, lb = 0;          ///< angular momenta (one-centre: lb = 0)
  int ncontr_a = 1, ncontr_b = 1;
  int nfa = 1, nfb = 1;        ///< functions per contraction (nsph or ncart by ang)
  Angular ang = Angular::Spherical;
  bool one_centre = false;
  double A[3] = {0, 0, 0};
  double B[3] = {0, 0, 0};     ///< one-centre: B = A

  // ---- significant primitive pairs (SoA, length nprim) -------------------------------------
  int nprim = 0;
  const double* p = nullptr;       ///< a + b
  const double* wq = nullptr;      ///< one-centre: wj[0][0][k] / p[k] (J-engine lane scale; null: compute it)
  const double* inv_2p = nullptr;  ///< 1 / (2p)
  const double* Px = nullptr;      ///< centre P (three arrays)
  const double* Py = nullptr;
  const double* Pz = nullptr;
  const double* Kab = nullptr;     ///< exp(-mu |AB|^2), mu = ab/p (one-centre: 1)
  const double* bound = nullptr;   ///< screening bound (see header)
  const int* prim_a = nullptr;     ///< primitive index in shell a
  const int* prim_b = nullptr;     ///< primitive index in shell b (one-centre: 0)
  double bound_max = 0.0;          ///< max over ALL non-zero pairs before screening (0: empty pair)
  /// min / max of bound and p over the nprim kept pairs (coulomb_4c's quartet pre-test), set by the two-centre
  /// builder; valid only while ext_p == p, ext_bound == bound and ext_n == nprim (a copy with other arrays or
  /// another count has them recomputed by the user)
  double ext_bmin = 0.0, ext_bmax = 0.0, ext_pmin = 0.0, ext_pmax = 0.0;
  const double* ext_p = nullptr;
  const double* ext_bound = nullptr;
  int ext_n = -1;

  // ---- Hermite expansion --------------------------------------------------------------------
  int L = 0;              ///< la + lb
  int nherm = 1;          ///< md::nherm(L): Hermite components per primitive pair (box layout)
  int nrows = 1;          ///< ncontr_a * nfa * ncontr_b * nfb
  int nrows_pad = 4;      ///< nrows rounded up to a multiple of 4
  const double* E = nullptr;   ///< [nprim][nherm][nrows_pad], see header
  int e1_size = 1;             ///< md::e_size(la, lb)
  const double* E1 = nullptr;  ///< [nprim][3][e1_size], raw 1-D tables

  // ---- one-centre extras ---------------------------------------------------------------------
  int nj = 0;                  ///< number of Hermite degree groups (sph: 1, cart: l/2 + 1); 0 for pairs
  const double* wj = nullptr;  ///< [nj][ncontr_a][nprim]: coef * (2a)^-l * a^j

  // ---- general contractions (two-centre pairs with ncontr_a * ncontr_b > 1 only; else null) ------
  // E factorises per primitive pair k: E[k][h][((ca*nfa + fa)*ncontr_b + cb)*nfb + fb]
  //   = wc[k][ca*ncontr_b + cb] * Eu[k][h][fa*nfb + fb].
  // The four-centre kernel uses the factors for large classes: its Hermite products then run over the
  // nfa*nfb functions instead of all nrows contracted ones (ncontr_a*ncontr_b times fewer flops).
  int nfp = 0;                 ///< row stride of Eu: nfa*nfb rounded up to a multiple of 4 (0 if absent)
  const double* Eu = nullptr;  ///< [nprim][nherm][nfp], coefficient-free (padding rows zero)
  const double* wc = nullptr;  ///< [nprim][ncontr_a*ncontr_b], coef_a * coef_b

  std::size_t row_dim() const noexcept { return static_cast<std::size_t>(nrows); }
};

/// Builds the pair data of shells (a, b) for output type ang (see header). Arrays come from ws.
/// threshold: relative primitive-pair screening threshold (0 = keep every non-zero pair).
/// with_e = false leaves E, Eu and wc null (primitive arrays, bounds and E1 only): for single-use callers
/// that never read the Hermite -> AO block (make_deriv_pair for an A-only or B-only derivative).
/// Throws std::invalid_argument for l outside [0, 10].
ShellPairData make_shell_pair_data(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws,
                                   double threshold = kPairThreshold, bool with_e = true);

/// One-centre variant for a single (auxiliary) shell (see header). Arrays come from ws.
/// with_hermite = false (default) leaves E and E1 null: the 2c/3c kernels only need the primitive
/// arrays and wj (solid-harmonic Hermite kets), which makes the build very cheap.
ShellPairData make_one_centre_data(const ShellView& a, Angular ang, Workspace& ws, bool with_hermite = false);

/// Single-use helper (ShellView kernels with ONE primitive pair): with E the Hermite -> AO block that
/// make_shell_pair_data stores for that primitive pair (coefficient product `scale`, cart->sph folded in;
/// 1-D tables from oo2p = 1/(2p), PA = P - A, PB = P - B, Gaussian factor K in the x table),
///     acc[row * ldw + c] = sum_h E[h][row] W[h * ldw + c],   row < nfa * nfb, c < ldw, h < nherm(la + lb)
/// (h in box layout; acc OVERWRITTEN). Only the non-zero entries of E are visited (E is never stored).
void pair_block_product(Angular ang, int la, int lb, double oo2p, const double PA[3], const double PB[3], double K,
                        double scale, const double* W, int ldw, double* acc, Workspace& ws);

/// Exponent-independent degree-group tables of a one-centre shell (see header):
///   f = sum_j wj[j] sum_g val[g] Lambda_{(hx,hy,hz)[g]}, entries grouped by Hermite triple h'.
struct KetTable {
  struct Group {      ///< one Hermite triple h' = (hx, hy, hz) of degree l - 2j
    int hx, hy, hz;
    int begin, end;   ///< entries [begin, end) of f / val
  };
  int ngroups[6] = {0, 0, 0, 0, 0, 0};  ///< per j (j <= 5)
  const Group* groups[6] = {};
  const int* f = nullptr;               ///< output function index (m+l or cartesian index)
  const double* val = nullptr;
};
/// Tables for 0 <= l <= 10 (static, built on first use, thread-safe).
const KetTable& ket_table(int l, Angular ang);

}  // namespace bite::kernel
