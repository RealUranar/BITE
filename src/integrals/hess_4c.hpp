// Second centre derivatives of the four-centre Coulomb integral (ab|cd) (internal header, S6 pieces 14 and 15).
//
// No new integral kernel: the derivative of a pair product is re-expanded in Hermite Gaussians on the pair centre
// (the second-derivative bra of hess_3c.hpp), and the energy kernel coulomb_4c (coulomb_4c.cpp) is linear in both
// expansions, so every second-derivative block is one coulomb_4c call on derivative views of the two pairs:
//     bra-bra  (AA, AB, BB):        coulomb_4c(ab.d2, cd.base)     R of order la + lb + lc + ld + 2
//     ket-ket  (CC, CD, DD):        coulomb_4c(ab.base, cd.d2)
//     bra-ket  (AC, AD, BC, BD):    coulomb_4c(ab.d1, cd.d1)       (the ket sign (-1)^|h'| is that of the kernel)
// with the views of make_hess_pair (kHessNeedD1: [A x,y,z | B x,y,z], kHessNeedD2: [AA | AB | BB]). Accuracy and
// limits are those of the views (hess_3c.hpp; shells l <= hess_max_l) and of coulomb_4c (la + lb + lc + ld + 2 <= 40,
// always true for l <= 8).
//
// The density-contracted driver (coulomb_4c_hessian, src/drivers/jk_hessian.cpp) uses the same calls through
// contract_coulomb_4c_deriv / contract_coulomb_4c_deriv2 (kernels.hpp) with ket views da / daa where one ket centre
// is enough, and translational invariance for the fourth centre.
#pragma once

#include "integrals/hess_3c.hpp"
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

/// Components of the full second-derivative block of (ab|cd), out[78][a][b][c][d]: the centre pairs in the order
/// AA (6, kHessComp), AB (9, 3 x + y, x on the first centre), AC, AD (9 each), BB (6), BC, BD (9), CC (6), CD (9),
/// DD (6). kHess4cOff[X][Y] (X <= Y, centres 0..3) is the offset of a centre pair.
inline constexpr int kHess4cNcomp = 78;
enum : int {
  kH4AA = 0,
  kH4AB = 6,
  kH4AC = 15,
  kH4AD = 24,
  kH4BB = 33,
  kH4BC = 39,
  kH4BD = 48,
  kH4CC = 57,
  kH4CD = 63,
  kH4DD = 72
};
inline constexpr int kHess4cOff[4][4] = {
    {kH4AA, kH4AB, kH4AC, kH4AD}, {-1, kH4BB, kH4BC, kH4BD}, {-1, -1, kH4CC, kH4CD}, {-1, -1, -1, kH4DD}};

/// Every block of d^2 (ab|cd) computed directly (no translational invariance): reference / block form. Both pairs
/// need the views kHessNeedD1 | kHessNeedD2 (std::logic_error otherwise), same Angular. out[78][a][b][c][d].
void coulomb_4c_hess(const HessPair& ab, const HessPair& cd, double omega, Workspace& ws, double* out);

}  // namespace bite::kernel
