// bite - integrals for relativistic (spin-free X2C-1e) Hamiltonians.
//
//   W[mu][nu] = sum_{x,y,z} < d chi_mu/dx | V | d chi_nu/dx >,   V(r) = - sum_C q_C / |r - R_C|
//
// i.e. (p . V p) with p = -i nabla, the potential, sign and point charges being those of nuclear()
// (so W is the libcint integral int1e_pnucp; see the accuracy note below). Derivatives are with respect
// to the electron coordinate; since both functions are differentiated, the sign convention cancels.
// Output layout [mu][nu], nbf^2 doubles, row-major; W is EXACTLY symmetric (mirror elements are
// bit-identical). Spherical and cartesian bases, any Normalization, general contractions: the functions
// are those of the Basis, exactly as in nuclear().
//
// ALGORITHM. For a cartesian primitive x^i y^j z^k exp(-a r^2),
//   d/dx = i x^(i-1) y^j z^k exp(-a r^2) - 2a x^(i+1) y^j z^k exp(-a r^2),
// so the 1-D Hermite expansion of d_x G_i d_x G_j is a combination of the E coefficients of the pair
// (i+-1, j+-1). Per shell pair and primitive pair one fused kernel (src/integrals/pnucp_kernel.cpp) builds
// one E table up to (la+1, lb+1), the derivative tables from it, and one Hermite R table up to
// la+lb+2 summed over the charges (as nuclear()); no auxiliary l+-1 shells or matrices are formed.
// The contraction is factorised: the z sums depend only on the z powers (ka, kb) and are shared by
// every cartesian pair with those powers; the y and x sums follow per pair. Shell pairs up to
// (la, lb) = (3, 3) run in their own compiled copies with fixed loop bounds, higher l in a generic loop.
// Shell pairs are threaded (ExecOptions::nthreads); the result is bit-identical for every thread count.
// Accuracy (2026-12-11): against the previous four-block path at most 7.8e-14 of sqrt(|W_ii W_jj|)
// for l <= 9 on both shells, spherical and cartesian; against libcint int1e_pnucp 1e-10 of the largest
// element up to la + lb = 8 (beyond that libcint's own nuclear integrals limit the comparison).
//
// LIMITS. Shells with l > 9 need l = 11 intermediates, which the library does not have:
// std::invalid_argument is thrown (the message names the shell). Point charges only (no finite
// nuclei). Memory: per thread a workspace of O((la+lb+3)^3) doubles; no matrix beyond the output.
// Other exceptions: std::bad_alloc; std::invalid_argument for a null `out` with a non-empty tensor.
#pragma once

#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// W[mu][nu] = sum_x <d_x mu| V_nuc |d_x nu>, nbf^2 doubles, exactly symmetric (see above).
void pnucp(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt = {});
std::vector<double> pnucp(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt = {});

}  // namespace bite
