// First derivatives of contracted shell blocks with respect to the function centres (internal header).
//
// ============================================================================================
// Method
// ============================================================================================
// The derivative of an unnormalised cartesian primitive with respect to its centre A is
//     d/dA_x [x_A^i y_A^j z_A^k e^{-a r_A^2}] = 2a x_A^{i+1} y_A^j z_A^k e^{..} - i x_A^{i-1} y_A^j z_A^k e^{..}
// so the derivative of a contracted cartesian shell s (l, coefficients d_kp) is a fixed combination of
// two auxiliary contracted cartesian shells on the same centre (DerivShell):
//     s+ : l+1, coefficients 2 a_p d_kp          s- : l-1, coefficients d_kp (absent for l = 0)
//     d/dA_x s_(i,j,k) = s+_(i+1,j,k) - i s-_(i-1,j,k)    (likewise y, z).
// Every derivative block is therefore assembled from ordinary CARTESIAN blocks of the existing
// (validated) kernels over these auxiliary shells; the cart->sph transformation of the ORIGINAL l is
// applied at the end to every index (all indices are carried cartesian until then).
//
// Translational invariance: for translation-invariant operators (overlap, kinetic, Coulomb, three-centre
// overlap) the derivatives with respect to all centres sum to zero. When ALL centres are requested,
// the centre with the highest angular momentum (whose l+1 auxiliary blocks are the most expensive; ties:
// the last such centre) is obtained as minus the sum of the others (in the cartesian blocks, before the
// spherical transformation). The nuclear attraction derivative with respect to a point-charge position
// C is computed the same way per charge: d/dC = -(d/dA + d/dB) of the single-charge block. The
// multipole origin derivative is never formed explicitly: d/dO = -(d/dA + d/dB) (document for users).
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

#include "gtoint/basis.hpp"
#include "integrals/kernels.hpp"
#include "integrals/overlap_pair.hpp"
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace gtoint::kernel {

/// Highest angular momentum of a differentiated shell.
inline constexpr int deriv_max_l = max_angular_momentum - 1;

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
/// d<a|-sum_C q_C/|r-C||b> w.r.t. the two FUNCTION centres     out[2][3][a][b]
void nuclear_deriv(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                   Workspace& ws, double* out);
/// Function centres AND every point-charge position:           out[2 + nq][3][a][b]
///   centre 0 = A, 1 = B, 2 + k = position of charge k (derivative of the -q_k/|r-C_k| term).
/// Translational invariance: A + B + sum_k C_k = 0. About twice the cost of nuclear_deriv (the blocks
/// are formed per charge).
void nuclear_deriv_all(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                       Workspace& ws, double* out);
/// d<a|(x-Ox)^i (y-Oy)^j (z-Oz)^k|b> w.r.t. A and B      out[2][3][ncomp][a][b]  (order 0..4)
/// The origin derivative is -(A + B) (translational invariance).
void multipole_deriv(const ShellView& a, const ShellView& b, const double origin[3], int order, Angular ang,
                     Workspace& ws, double* out);
/// d(a|b)                                   out[2][3][a][b]   (exactly: B = -A)
void coulomb_2c_deriv(const ShellView& a, const ShellView& b, double omega, Angular ang, Workspace& ws,
                      double* out);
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
// A DerivPair holds the CARTESIAN pair data of (a, b) and of the auxiliary pairs (a+-, b), (a, b+-) that
// the derivative kernels need, built once and reused for many third / ket shells (drivers, DerivEngine).
// `need` (bits) selects what is built:
enum : unsigned {
  kPairNeedA = 1u,     ///< (a+, b), (a-, b): derivative w.r.t. A
  kPairNeedB = 2u,     ///< (a, b+), (a, b-): derivative w.r.t. B
  kPairNeedBase = 4u,  ///< (a, b): derivative w.r.t. the other centres of the integral
  kPairNeedAll = 7u
};

template <class PairT>
struct DerivPairT {
  Angular ang = Angular::Spherical;  ///< OUTPUT type (the stored pair data are cartesian)
  DerivShell a, b;
  unsigned built = 0;
  PairT base{}, ap{}, am{}, bp{}, bm{};  ///< am / bm only valid if a.has_minus / b.has_minus
};
using DerivPair = DerivPairT<ShellPairData>;            ///< Coulomb (make_shell_pair_data)
using DerivOverlapPair = DerivPairT<OverlapPairData>;   ///< three-centre overlap (make_overlap_pair_data)

/// Arrays live in ws (lifetime rules of ShellPairData). Throws std::invalid_argument for l outside the
/// supported range of a differentiated shell (only checked for the shells whose derivative is needed).
DerivPair make_deriv_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws);
DerivOverlapPair make_deriv_overlap_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need,
                                         Workspace& ws);

/// d(ab|c) for a prebuilt pair. mask over (A, B, C); the pair must contain what the selected centres
/// need (std::logic_error otherwise; with the full mask the invariance-derived centre needs nothing).
void coulomb_3c_deriv(const DerivPair& ab, const ShellView& c, double omega, unsigned mask, Workspace& ws,
                      double* out);
/// d int a b c for a prebuilt overlap pair; mask over (A, B, C).
void overlap_3c_deriv(const DerivOverlapPair& ab, const ShellView& c, unsigned mask, Workspace& ws, double* out);
/// d(ab|cd) for two prebuilt pairs; mask over (A, B, C, D).
void coulomb_4c_deriv(const DerivPair& ab, const DerivPair& cd, double omega, unsigned mask, Workspace& ws,
                      double* out);

}  // namespace gtoint::kernel
