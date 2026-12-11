// First derivatives of contracted shell blocks with respect to the function centres (internal header).
//
// ============================================================================================
// Methods
// ============================================================================================
// (1) Auxiliary-shell method (overlap, kinetic, nuclear attraction, multipoles, three-centre overlap, and the
//     test-only reference implementation deriv_ref::* of the Coulomb classes). The derivative of an unnormalised cartesian
//     primitive with respect to its centre A is
//         d/dA_x [x_A^i y_A^j z_A^k e^{-a r_A^2}] = 2a x_A^{i+1} y_A^j z_A^k e^{..} - i x_A^{i-1} y_A^j z_A^k e^{..}
//     so the derivative of a contracted cartesian shell s (l, coefficients d_kp) is a fixed combination of
//     two auxiliary contracted cartesian shells on the same centre (DerivShell):
//         s+ : l+1, coefficients 2 a_p d_kp          s- : l-1, coefficients d_kp (absent for l = 0)
//         d/dA_x s_(i,j,k) = s+_(i+1,j,k) - i s-_(i-1,j,k)    (likewise y, z),
//     and the derivative block is assembled from ordinary CARTESIAN blocks of the existing kernels over
//     these auxiliary shells (cart->sph of the original l at the end).
//
// (2) Hermite method (Coulomb classes (a|b), (ab|c), (ab|cd); deriv_fast_*.cpp):
//   * One-centre functions (auxiliary shells, both sides of (a|b)) are solid-harmonic Hermite expansions
//     f = sum wj Int_j[f][h'] Lambda_h'(r; a, C) (pair_data.hpp), and d/dC_x Lambda_h' = Lambda_{h'+e_x}:
//     the centre derivative is exactly a shift of the Hermite index by one. It costs one Hermite order more
//     in the R recursion and a re-indexed gather; no l+-1 shells are formed.
//   * Two-centre pairs (a, b): the product a b of every output function pair is re-expanded per primitive
//     pair in Hermite Gaussians of order <= la + lb + 1 for d/dA_x (and/or d/dB_x) of the product
//     ("derivative bra" E^A / E^B, contraction and cart->sph folded in exactly as in ShellPairData::E).
//     These matrices are built ONCE per pair (make_deriv_pair) and are consumed by the unmodified energy
//     kernels through ShellPairData views whose "rows" are [x][output function pair]: one kernel call
//     gives all three Cartesian directions, reusing one R evaluation for all of them.
//   * Translational invariance: (ab|c): dB = -(dA + dC); (a|b): dB = -dA; (ab|cd) with all four centres:
//     dD = -(dA + dB + dC) (single centres are computed directly). Numerical safety: the derived centre carries the
//     absolute rounding error of the computed ones, |err| <~ 1e-16 (|dA| + |dC|) elementwise; it is never
//     amplified (no division), and the tests compare it against libcint and finite differences at the
//     scale of the block (see tests/ref/test_deriv_fast_*.cpp).
//
// ============================================================================================
// Contract (in addition to the kernel contract of kernels.hpp)
// ============================================================================================
//  * Output layout: derivative components first, as [centre][xyz], then operator components, then the
//    function indices (row-major, last index fastest), e.g. (ab|c): out[centre a,b,c][3][a][b][c].
//  * Centre masks (kDerivA = first shell argument, kDerivB = second, ...): only the selected centres are
//    written, in increasing centre order: out[nsel][3]..., nsel = popcount(mask).
//  * All derivatives are d/d(centre coordinate) (NOT the electron-coordinate gradient of libcint's "ip"
//    integrals, which is -d/dA).
//  * Differentiated shells must have l <= deriv_max_l (= max_angular_momentum - 1: the l+1 auxiliary
//    shell must be supported by the kernels); std::invalid_argument otherwise.
//  * Thread-safe given one Workspace per thread; no heap allocation once the workspace is warm.
#pragma once

#include <cstddef>
#include <span>

#include "bite/basis.hpp"
#include "integrals/kernels.hpp"
#include "integrals/overlap_pair.hpp"
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

/// Highest angular momentum of a differentiated shell.
inline constexpr int deriv_max_l = max_angular_momentum - 1;
/// Highest angular momentum of a twice-differentiated shell (second-derivative entry points; the limit of the
/// Hessian API in bite/hessians.hpp).
inline constexpr int hess_max_l = max_angular_momentum - 2;
/// Component pairs (u, v) of a symmetric 3 x 3 block in the order of every second-derivative kernel's output:
/// xx, xy, xz, yy, yz, zz.
inline constexpr int kHessComp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
/// Inverse of kHessComp: component index of (u, v), symmetric.
inline constexpr int kHessSym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};

/// Centre selection bits (argument order of the kernel).
enum : unsigned { kDerivA = 1u, kDerivB = 2u, kDerivC = 4u, kDerivD = 8u };

/// Number of selected centres.
constexpr int deriv_count(unsigned mask) noexcept {
  int n = 0;
  for (unsigned m = mask; m; m &= m - 1) ++n;
  return n;
}

// ---- auxiliary shells ----------------------------------------------------------------------------

/// A shell and its derivative auxiliaries (see header). The coefficient array of `plus` lives in the
/// Workspace passed to make_deriv_shell (same lifetime rules as pair data); `minus` shares the
/// coefficients of `base`. offset / nfunc fields of the auxiliaries describe cartesian shells.
struct DerivShell {
  ShellView base;
  ShellView plus;
  ShellView minus;   ///< valid only if has_minus (l >= 1)
  bool has_minus = false;
};
/// Throws std::invalid_argument if s.l > deriv_max_l or the view is malformed.
DerivShell make_deriv_shell(const ShellView& s, Workspace& ws);

// ---- ShellView kernels ----------------------------------------------------------------------------

/// d<a|b>                                   out[2][3][a][b]
void overlap_deriv(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out);
/// d<a|-1/2 nabla^2|b>                      out[2][3][a][b]
void kinetic_deriv(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out);
/// Second derivatives with respect to the FIRST centre, d2<a|b>/dA_u dA_v, out[6][a][b] with (u, v) = xx, xy,
/// xz, yy, yz, zz (Gauss-Hermite quadrature of the twice-differentiated 1-D factors, one_body_gh.cpp). The
/// integral depends on A - B only: d2/dB_u dB_v = AA, d2/dA_u dB_v = -AA. l <= hess_max_l, else
/// std::invalid_argument.
void overlap_hess(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out);
/// d2<a|-1/2 nabla^2|b>/dA_u dA_v, out[6][a][b] (as overlap_hess)
void kinetic_hess(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out);
/// d<a|-sum_C q_C/|r-C||b> w.r.t. the two FUNCTION centres     out[2][3][a][b]
void nuclear_deriv(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                   Workspace& ws, double* out);
/// Function centres AND every point-charge position:           out[2 + nq][3][a][b]
///   centre 0 = A, 1 = B, 2 + k = position of charge k (derivative of the -q_k/|r-C_k| term).
/// Translational invariance: A + B + sum_k C_k = 0.
void nuclear_deriv_all(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                       Workspace& ws, double* out);
/// d<a|(x-Ox)^i (y-Oy)^j (z-Oz)^k|b> w.r.t. A and B      out[2][3][ncomp][a][b]  (order 0..4)
/// The origin derivative is -(A + B) (translational invariance).
void multipole_deriv(const ShellView& a, const ShellView& b, const double origin[3], int order, Angular ang,
                     Workspace& ws, double* out);
/// d(a|b)                                   out[2][3][a][b]   (exactly: B = -A)
void coulomb_2c_deriv(const ShellView& a, const ShellView& b, double omega, Angular ang, Workspace& ws,
                      double* out);
/// d(a|b) for prebuilt one-centre data (make_one_centre_data)     out[2][3][a][b]
void coulomb_2c_deriv(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out);
/// d(ab|c)                                  out[nsel][3][a][b][c]
void coulomb_3c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, double omega, Angular ang,
                      unsigned mask, Workspace& ws, double* out);
/// d int a b c                              out[nsel][3][a][b][c]
void overlap_3c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, Angular ang, unsigned mask,
                      Workspace& ws, double* out);
/// d(ab|cd)                                 out[nsel][3][a][b][c][d]
void coulomb_4c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d,
                      double omega, Angular ang, unsigned mask, Workspace& ws, double* out);

// ---- pair-reusing entry points ---------------------------------------------------------------------
// `need` (bits) selects what a derivative pair contains:
enum : unsigned {
  kPairNeedA = 1u,     ///< derivative w.r.t. A
  kPairNeedB = 2u,     ///< derivative w.r.t. B
  kPairNeedBase = 4u,  ///< the plain pair (derivative w.r.t. the other centres of the integral)
  kPairNeedAll = 7u,
  kPairNeedCombined = 8u,  ///< with A|B: build ONLY the combined view dab (no da / db): four-centre drivers
  kPairNoBaseE = 16u       ///< leave base.E / Eu / wc null (base not in `built`): single-use A-only or
                           ///< B-only (ab|c) derivative, which reads only the derivative view
};

/// Coulomb derivative pair (Hermite method). `base` (the ordinary pair data, output Angular) is always
/// built. Derivative views (ShellPairData with L = la+lb+1 and rows [x][row] (3 nrows) or
/// [A x,y,z | B x,y,z][row] (6 nrows); Eu/wc/E1 null) - consumable by the pair-data kernels:
///   need & (A|B) == A      -> da   (dA)
///   need & (A|B) == B      -> db   (dB)
///   need & (A|B) == A|B    -> da, db and dab (dA and dB in one view; da, db are separate arrays);
///                             with kPairNeedCombined only dab
/// `built` holds the need bits actually available (kPairNeedBase is always set).
struct DerivPair {
  Angular ang = Angular::Spherical;
  unsigned built = 0;
  ShellPairData base{};
  ShellPairData da{}, db{}, dab{};
  ShellView a{}, b{};  ///< the shells (views of the caller's basis; not owned)
};
/// Arrays live in ws (lifetime rules of ShellPairData). Throws std::invalid_argument for l outside the
/// supported range of a differentiated shell (only checked for the shells whose derivative is needed).
DerivPair make_deriv_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws);

/// d(ab|c) for a prebuilt pair. mask over (A, B, C); the pair must contain a bra derivative (da, db or
/// dab) if A or B is selected (std::logic_error otherwise). C is always available (Hermite shift).
void coulomb_3c_deriv(const DerivPair& ab, const ShellView& c, double omega, unsigned mask, Workspace& ws,
                      double* out);
/// Same for prebuilt one-centre data of c (make_one_centre_data, same Angular).
void coulomb_3c_deriv(const DerivPair& ab, const ShellPairData& c, double omega, unsigned mask, Workspace& ws,
                      double* out);
/// d(ab|cd) for two prebuilt pairs; mask over (A, B, C, D). Full mask with ab.dab and cd.da (or cd.db):
/// A, B from one (dAB|cd) call, C (or D) from (ab|dC), the last centre by translational invariance. Otherwise
/// every selected centre is computed directly: A/B need ab.da/db/dab, C/D need cd.da/db/dab
/// (std::logic_error otherwise).
void coulomb_4c_deriv(const DerivPair& ab, const DerivPair& cd, double omega, unsigned mask, Workspace& ws,
                      double* out);

/// Density-contracted (ab|c) gradient pieces (RI-J), all centres:
///   g[centre][x] = sum_{rows r, cols f} w[r] cvec[f] d(ab|c)[r][f] / d centre_x,   centres A, B, C
/// with the contracted bra (contract_deriv_bra) of one pair and one density block w. No block is formed.
struct ContractedBra {
  const DerivPair* pair = nullptr;
  const double* DE = nullptr;   ///< [nprim][nherm(L)]     sum_r w[r] E[k][h][r]
  const double* DEA = nullptr;  ///< [nprim][nherm(L+1)][3] sum_r w[r] E^A[k][h'][x*nrows + r]
};
/// w: [nrows] density weights of the pair block (row order of the pair data). The pair needs da (or dab).
ContractedBra contract_deriv_bra(const DerivPair& ab, const double* w, Workspace& ws);
/// Adds the gradient pieces of (ab|c) to g[3][3] (centres A, B, C). cvec: [block_dim(c)] weights.
void coulomb_3c_deriv_contracted(const ContractedBra& ab, const ShellPairData& c, const double* cvec, double omega,
                                 Workspace& ws, double g[3][3]);
/// Density-contracted nuclear attraction gradient of one pair (operator -sum_C q_C/|r-C|):
///   gAB[0|1][x] += sum_r w[r] dV[r]/d(A|B)_x,   gq[3 c + x] += sum_r w[r] dV[r]/dC_x   (every charge c)
/// with the contracted bra of the pair (A derivative). Translational invariance: A + B + sum_c C = 0.
void nuclear_deriv_contracted(const ContractedBra& ab, std::span<const PointCharge> q, Workspace& ws, double gAB[2][3],
                              double* gq);
/// Density-contracted SECOND derivatives of the nuclear attraction of one pair (operator -sum_c q_c/|r-C_c|),
/// Hermite method (nuclear_hess.cpp), w: [nrows] weights in the row order of the pair data, components
/// (u, v) = xx, xy, xz, yy, yz, zz (6) or u row, v column (9):
///   cc[6 c + uv]     = sum_r w[r] d2V[r] / dC_u dC_v          (charge c with itself; always)
///   ac[9 c + 3 u + v]= sum_r w[r] d2V[r] / dA_u dC_v          (only if full)
///   aa[uv]           = sum_r w[r] d2V[r] / dA_u dA_v, summed over all charges   (only if full)
/// OVERWRITTEN (ac, aa only if full). The B blocks follow from translational invariance per charge:
/// A + B + C_c = 0. full = false is enough when A and B move together (both shells on one atom).
/// l <= hess_max_l, else std::invalid_argument.
void nuclear_hess_contracted(const ShellView& a, const ShellView& b, Angular ang, const double* w,
                             std::span<const PointCharge> q, bool full, Workspace& ws, double aa[6], double* ac,
                             double* cc);
/// Nuclear attraction first-derivative BLOCKS of one pair with the charges in groups (nuclear_deriv_atoms),
/// Hermite method, rows in the row order of the pair data (= the [a][b] block):
///   dA[x][r]          = dV[r] / dA_x, V summed over ALL charges                            [3][nrows]
///   dC[(3 g + x)][r]  = sum_{c: group[c] == g} dV[r] / dC_{c,x}                     [ngroup (+ 1)][3][nrows]
///   with_all: one more block g = ngroup, the sum over EVERY charge (independent of the grouping)
/// group[c] in [0, ngroup), or -1: the charge is in no group. OVERWRITTEN. The pair needs da (kPairNeedA).
/// Without with_all, dA is not computed (zeros) and only the charges in groups are evaluated.
/// Translational invariance: dV/dB = -(dA + dC[all]). A block depends only on the charges in its group.
void nuclear_deriv_groups(const DerivPair& ab, std::span<const PointCharge> q, const int* group, int ngroup,
                          bool with_all, Workspace& ws, double* dA, double* dC);

// ---- three-centre overlap (auxiliary-shell method) ----------------------------------------------------
template <class PairT>
struct DerivPairT {
  Angular ang = Angular::Spherical;  ///< OUTPUT type (the stored pair data are cartesian)
  DerivShell a, b;
  unsigned built = 0;
  PairT base{}, ap{}, am{}, bp{}, bm{};  ///< am / bm only valid if a.has_minus / b.has_minus
};
using DerivOverlapPair = DerivPairT<OverlapPairData>;   ///< three-centre overlap (make_overlap_pair_data)
DerivOverlapPair make_deriv_overlap_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need,
                                         Workspace& ws);
/// d int a b c for a prebuilt overlap pair; mask over (A, B, C).
void overlap_3c_deriv(const DerivOverlapPair& ab, const ShellView& c, unsigned mask, Workspace& ws, double* out);

// ---- test-only reference (auxiliary-shell method: the original implementation of the Coulomb derivatives,
//      validated against libcint and finite differences) ---------------------------------------------------
namespace deriv_ref {
using DerivPair = DerivPairT<ShellPairData>;
DerivPair make_deriv_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws);
void coulomb_2c_deriv(const ShellView& a, const ShellView& b, double omega, Angular ang, Workspace& ws, double* out);
void coulomb_3c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, double omega, Angular ang,
                      unsigned mask, Workspace& ws, double* out);
void coulomb_4c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d, double omega,
                      Angular ang, unsigned mask, Workspace& ws, double* out);
}  // namespace deriv_ref

}  // namespace bite::kernel
