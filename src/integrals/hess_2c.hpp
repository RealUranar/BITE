// Second centre derivatives of the two-centre Coulomb integral (a|b) (internal header, piece S6-1).
//
// out[k][a][b] = d^2 (a|b) / dA_x dA_y for the six pairs k = xx, xy, xz, yy, yz, zz (kHessComp order).
// By translational invariance d/dB = -d/dA, hence d^2/dA dB = -out and d^2/dB dB = out: only the AA block
// is returned. One-centre functions are Hermite expansions whose centre derivative is a shift of the
// Hermite index, so the second derivative is the energy kernel with R of order la + lb + 2 and every R
// index shifted by e_x + e_y.
#pragma once

#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

/// Largest l of a twice-differentiated shell (max_angular_momentum - 2, the limit of the Hessian API).
inline constexpr int hess_max_l = max_angular_momentum - 2;

/// Component pairs of a symmetric 3 x 3 block in the order of the kernels' output.
inline constexpr int kHessComp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};

/// d^2 (a|b) / dA dA, out[6][a][b] (a, b: prebuilt one-centre data, make_one_centre_data, same Angular).
void coulomb_2c_hess(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out);

}  // namespace bite::kernel
