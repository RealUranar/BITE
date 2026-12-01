// Fused pnucp shell-pair kernel: W_ab = sum_{d=x,y,z} <d_d a| V |d_d b>, V = -sum_C q_C / |r - R_C|
// (libcint int1e_pnucp; driver: drivers/pnucp.cpp). Internal header.
#pragma once

#include <span>

#include "integrals/kernels.hpp"

namespace bite::kernel {

/// Block of shells a, b (l <= 9 each), layout and Angular as kernel::nuclear. One E table (la+1, lb+1) and one
/// charge-summed Hermite R table (L = la+lb+2) per primitive pair; the derivatives act through the E coefficients.
/// A zero output stride selects a packed block.
void pnucp_pair(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang, Workspace& ws,
                double* out, std::size_t stride = 0);

}  // namespace bite::kernel
