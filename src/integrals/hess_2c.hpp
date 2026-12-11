// Second centre derivatives of the two-centre Coulomb integral (a|b) (internal header, piece S6-1).
//
// out[k][a][b] = d^2 (a|b) / dA_x dA_y for the six pairs k = xx, xy, xz, yy, yz, zz (kHessComp order).
// By translational invariance d/dB = -d/dA, hence d^2/dA dB = -out and d^2/dB dB = out: only the AA block
// is returned. One-centre functions are Hermite expansions whose centre derivative is a shift of the
// Hermite index, so the second derivative is the energy kernel with R of order la + lb + 2 and every R
// index shifted by e_x + e_y.
#pragma once

#include "integrals/deriv_kernels.hpp"  // hess_max_l, kHessComp
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

/// d^2 (a|b) / dA dA, out[6][a][b] (a, b: prebuilt one-centre data, make_one_centre_data, same Angular).
void coulomb_2c_hess(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out);

}  // namespace bite::kernel
