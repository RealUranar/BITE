// Second centre derivatives of the three-centre Coulomb integral (ab|c) (internal header, S6 pieces 3 and 4).
//
// ============================================================================================
// Second-derivative bra (piece 3)
// ============================================================================================
// For every stored primitive pair k of the ordinary pair data and every output function pair row, the
// derivatives of the product a b are re-expanded in Hermite Gaussians on P_k (as the first-derivative bra of
// deriv_kernels.hpp, one order higher):
//     d^2/dX_x dY_y (a b)_row = sum_{h in box(L + 2)} E^{XY}[k][h][comp * nrows + row] Lambda_h(r; p_k, P_k)
// from the 1-D Hermite tables of (la + 2, lb + 2) and the 1-D rules (f_i = x_A^i e^{-a x_A^2}, d/dA f_i =
// 2a f_{i+1} - i f_{i-1}):
//     A:  2a E^{i+1,j} - i E^{i-1,j}                     B: likewise on j with b
//     AA: 4a^2 E^{i+2,j} - 2a (2i+1) E^{i,j} + i(i-1) E^{i-2,j}          BB: likewise
//     AB: 4ab E^{i+1,j+1} - 2a j E^{i+1,j-1} - 2b i E^{i-1,j+1} + ij E^{i-1,j-1}
// A component xy (x != y) is the product of two first-derivative factors; xx uses the second-derivative
// factor of direction x. Contraction coefficients and cart->sph are folded in as in ShellPairData::E.
// The ket centre needs no new bra: d/dC is a shift of the Hermite index (minus sign, see deriv_kernels.hpp),
// so d^2/dA dC uses E^A with one shift and d^2/dC dC the plain E with two shifts, all against one R
// evaluation of order la + lb + 2 + lc.
// The 1-D factors are summed per (cartesian pair, component) directly into the Hermite box (no index plans):
// the build costs the number of non-zero products and needs no cache, at every l <= hess_max_l.
//
// ============================================================================================
// Contracted form (piece 4, RI-J Hessian)
// ============================================================================================
// sum_rows w[row] E^{..}[k][h][row] is formed BEFORE the Hermite step: w is transformed to cartesian
// components once per (pair, contraction pair) and weighted by the coefficients per primitive pair, then the
// 1-D factor products are summed into DE (box(L)), DEA (box(L+1) x 3) and DEAA (box(L+2) x 6). The ket is
// contracted with its coefficient vector before the gather, so a (pair, aux shell) costs one R box of
// order L + 2 + lc per primitive pair and three short dot products. Only AA, AC and CC are formed; the
// other blocks follow from translational invariance (dB = -(dA + dC)).
#pragma once

#include "integrals/hess_2c.hpp"
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

/// Views of make_hess_pair (bits).
enum : unsigned {
  kHessNeedA = 1u,   ///< da: first derivative w.r.t. A, L + 1, rows [x][row]
  kHessNeedB = 2u,   ///< db
  kHessNeedAA = 4u,  ///< daa: L + 2, rows [comp][row], comp in kHessComp order (6)
  kHessNeedAB = 8u,  ///< dab: L + 2, rows [3 x + y][row] (x on A, y on B; 9)
  kHessNeedBB = 16u, ///< dbb: L + 2, 6 components as daa
  kHessNeedAll = 31u,  ///< the five views above (coulomb_3c_hess)
  kHessNeedD1 = 32u,   ///< d1: L + 1, rows [A x, y, z | B x, y, z][row] (6; four-centre class, hess_4c.hpp)
  kHessNeedD2 = 64u    ///< d2: L + 2, rows [AA (6, kHessComp) | AB (9, 3 x + y) | BB (6)][row] (21; hess_4c.hpp)
};

/// Second-derivative pair: ordinary pair data (with E) and the requested derivative views (Eu / wc / E1 null).
struct HessPair {
  Angular ang = Angular::Spherical;
  unsigned built = 0;
  ShellPairData base{};
  ShellPairData da{}, db{}, daa{}, dab{}, dbb{};
  ShellPairData d1{}, d2{};
  ShellView a{}, b{};
};
/// Arrays live in ws (lifetime rules of ShellPairData). Both shells must have l <= hess_max_l
/// (std::invalid_argument otherwise). Memory per view: nprim x nherm(L + order) x round4(ncomp x nrows) doubles
/// plus one primitive pair's cartesian block as scratch: meant for blocks, not for the contracted path.
HessPair make_hess_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws);

/// Components of the full second-derivative block of (ab|c), out[45][a][b][c]: the centre pairs in the order
/// AA (6, kHessComp), AB (9, 3 x + y), AC (9), BB (6), BC (9), CC (6); offsets below.
inline constexpr int kHess3cNcomp = 45;
enum : int { kH3AA = 0, kH3AB = 6, kH3AC = 15, kH3BB = 24, kH3BC = 30, kH3CC = 39 };

/// Every block of d^2 (ab|c) computed directly (no translational invariance): reference / block form. The pair
/// needs all views (kHessNeedAll); c: one-centre data, same Angular. out[45][a][b][c].
void coulomb_3c_hess(const HessPair& ab, const ShellPairData& c, double omega, Workspace& ws, double* out);

/// Density-contracted second-derivative bra of one pair (see header):
///   DE[k][h]       = sum_r w[r] E[k][h][r]              h in box(L)
///   DEA[k][h][x]   = sum_r w[r] E^A[k][h][x nrows + r]  h in box(L + 1)
///   DEAA[k][h][e]  = sum_r w[r] E^AA[k][h][e nrows + r] h in box(L + 2), e in kHessComp order
struct ContractedHessBra {
  const ShellPairData* base = nullptr;
  const double* DE = nullptr;
  const double* DEA = nullptr;
  const double* DEAA = nullptr;
};
/// base: make_shell_pair_data(a, b, ...) (E not needed); w: [base.nrows] weights in its row order. Arrays in ws.
ContractedHessBra contract_hess_bra(const ShellPairData& base, const ShellView& a, const ShellView& b, const double* w,
                                    Workspace& ws);
/// Adds sum_{r, f} w[r] cvec[f] d^2 (ab|c)[r][f] for the centre pairs AA (aa[6], kHessComp), AC (ac[3 x + y], x on A,
/// y on C) and CC (cc[6]). cvec: [ncontr x nf] of c.
void coulomb_3c_hess_contracted(const ContractedHessBra& cb, const ShellPairData& c, const double* cvec, double omega,
                                Workspace& ws, double aa[6], double ac[9], double cc[6]);

}  // namespace bite::kernel
