// Semi-local ECP integrals over cartesian primitives (internal; method in gtoint/ecp.hpp).
#pragma once

#include <vector>

#include "gtoint/basis.hpp"
#include "gtoint/ecp.hpp"

namespace gtoint::ecpk {

inline constexpr int kMaxLmax = 5;   ///< EcpPotential::lmax limit (projectors l <= 4)
inline constexpr int kMaxShellL = 11;  ///< cartesian l the kernel accepts (basis l <= 10, plus one for derivatives)

/// Real orthonormal spherical harmonics at the unit vector (x, y, z): out[l*l + l + m], l <= L <= 22, m = -l..l.
/// (Phases differ from the library's solid harmonics; only used where the phase cancels.)
void real_ylm(int L, double x, double y, double z, double* out);

struct Scratch {
  std::vector<double> v[12];
};

/// Adds <a|U|b> over the UNNORMALISED cartesian primitives times the internal coefficients of a and b
/// (ShellView fields used: l, nprim, ncontr, center, exps, coefs) to
///     out[(ka*ncart(la) + ca) * (ncontr_b*ncart(lb)) + kb*ncart(lb) + cb].
/// The potential is that of one centre at C (validated by the caller).
void cart_block(const ShellView& a, const ShellView& b, const EcpPotential& pot, const double* C, double* out,
                Scratch& s);

}  // namespace gtoint::ecpk
