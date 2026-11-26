// gtoint - integrals for relativistic (spin-free X2C-1e) Hamiltonians.
//
//   W[mu][nu] = sum_{x,y,z} < d chi_mu/dx | V | d chi_nu/dx >,   V(r) = - sum_C q_C / |r - R_C|
//
// i.e. (p . V p) with p = -i nabla, the potential, sign and point charges being those of nuclear()
// (so W is the libcint integral int1e_pnucp; see the note on libcint below). Derivatives are with respect
// to the electron coordinate; since both functions are differentiated, the sign convention cancels.
// Output layout [mu][nu], nbf^2 doubles, row-major; W is EXACTLY symmetric (mirror elements are
// bit-identical). Spherical and cartesian bases, any Normalization, general contractions: the functions
// are those of the Basis, exactly as in nuclear().
//
// ALGORITHM. For a cartesian primitive x^i y^j z^k exp(-a r^2),
//   d/dx = i x^(i-1) y^j z^k exp(-a r^2) - 2a x^(i+1) y^j z^k exp(-a r^2),
// so W is a combination of nuclear-attraction integrals over shells of angular momentum l+1 (coefficients
// times 2a) and l-1 (the internal coefficients of the original shells), computed with nuclear(), then
// transformed from cartesian to spherical components. The result therefore inherits the accuracy,
// the thread-count independence (bit-identical for every ExecOptions::nthreads) and the
// handling of charges of nuclear().
//
// LIMITS. Shells with l > 9 need l = 11 intermediates, which the library does not have:
// std::invalid_argument is thrown (the message names the shell). Memory: the nuclear-attraction matrix
// over the auxiliary shells, about (nbf_aux)^2 doubles with nbf_aux of the order of 2-3 nbf for
// small l (all of it in memory at once). ExecOptions::nthreads applies to the nuclear() call; the (cheap) combination is serial.
// Other exceptions: std::bad_alloc; std::invalid_argument for a null `out` with a non-empty tensor.
#pragma once

#include <span>
#include <vector>

#include "gtoint/basis.hpp"
#include "gtoint/drivers.hpp"

namespace gtoint {

/// W[mu][nu] = sum_x <d_x mu| V_nuc |d_x nu>, nbf^2 doubles, exactly symmetric (see above).
void pnucp(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt = {});
std::vector<double> pnucp(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt = {});

}  // namespace gtoint
