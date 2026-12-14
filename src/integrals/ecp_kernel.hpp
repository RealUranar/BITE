// Semi-local ECP integrals over cartesian primitives (internal; method in bite/ecp.hpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "bite/basis.hpp"
#include "bite/ecp.hpp"
#include "integrals/workspace.hpp"

namespace bite::ecpk {

inline constexpr int kMaxLmax = 5;   ///< EcpPotential::lmax limit (projectors l <= 4)
inline constexpr int kMaxShellL = 11;  ///< cartesian l the kernel accepts (basis l <= 10, plus one for derivatives)

/// Real orthonormal spherical harmonics at the unit vector (x, y, z): out[l*l + l + m], l <= L <= 22, m = -l..l.
/// (Phases differ from the library's solid harmonics; only used where the phase cancels.)
void real_ylm(int L, double x, double y, double z, double* out);

/// Key of a cached angular table: frame axis (bit pattern of n = (P - C)/|P - C|), channel l, degree D, number of
/// Gauss-Legendre points in w.
struct AngKey {
  std::uint64_t n[3];
  int l, D, nw;
  bool operator==(const AngKey&) const = default;
};
struct AngKeyHash {
  std::size_t operator()(const AngKey& k) const noexcept {
    std::uint64_t h = 1469598103934665603ull;
    for (std::uint64_t v : {k.n[0], k.n[1], k.n[2], static_cast<std::uint64_t>(k.l * 4096 + k.D * 64 + k.nw)})
      h = (h ^ v) * 1099511628211ull;
    return static_cast<std::size_t>(h ^ (h >> 29));
  }
};

/// Per-thread work space. ang caches the angular tables of the semi-local projections (points and Y_lm values,
/// a pure function of the key, so results do not depend on what is cached); it lives across kernel calls, i.e. is
/// shared between the shell pairs of a row, the shells of one atom and the l+1 / l-1 calls of the gradient.
/// ang_fast: the tables of the last few (frame, l, D) keys by number of w points (pointers into ang, whose elements
/// do not move on rehash; reset whenever ang is cleared), so that the radial nodes of one projection skip the hash
/// lookup.
struct Scratch {
  static constexpr int kAngFastSlots = 4, kAngFastN = 65;  // kAngFastN > the most w points (ecp_kernel.cpp kNw)
  struct AngFast {
    AngKey key{};  // nw = 0
    bool used = false;
    const std::vector<double>* t[kAngFastN] = {};
  };
  std::vector<double> v[16];
  std::vector<double> hv[10];  ///< projections of the l+2 .. l-2 groups of both shells (cart_block_hess)
  kernel::Workspace local;
  std::unordered_map<AngKey, std::vector<double>, AngKeyHash> ang;
  std::size_t ang_doubles = 0;
  AngFast ang_fast[kAngFastSlots];
  unsigned ang_fast_next = 0;
  Scratch() = default;
  Scratch(const Scratch&) = delete;  // ang_fast points into ang
  Scratch& operator=(const Scratch&) = delete;
};

/// Adds <a|U|b> over the UNNORMALISED cartesian primitives times the internal coefficients of a and b
/// (ShellView fields used: l, nprim, ncontr, center, exps, coefs) to
///     out[(ka*ncart(la) + ca) * (ncontr_b*ncart(lb)) + kb*ncart(lb) + cb].
/// The potential is that of one centre at C (validated by the caller).
void cart_block(const ShellView& a, const ShellView& b, const EcpPotential& pot, const double* C, double* out,
                Scratch& s);

/// Also accumulate the block obtained by replacing a (side = 0) or b (side = 1) with lower.
/// The two views of that shell share primitive exponents and centres, and their degrees differ by two.
void cart_block_shifted(const ShellView& a, const ShellView& b, const ShellView& lower, int side, const EcpPotential& pot,
                        const double* C, double* out, double* out_lower, Scratch& s);

/// Both sides of a gradient term at once: out[0] += <a_plus|U|b>, out[1] += <a_minus|U|b> (if a.l > 0),
/// out[2] += <a|U|b_plus>, out[3] += <a|U|b_minus> (if b.l > 0), with a_plus / a_minus the degrees l+1 / l-1 of a
/// (same exponents and centre; likewise for b). Both functions off the ECP centre and a local part that is empty or
/// Gaussian go through one pass per primitive pair and channel (shared radial nodes, one projection pass per shell
/// for its three degrees); otherwise the same as cart_block_shifted / cart_block per side.
void cart_block_deriv(const ShellView& a, const ShellView& b, const ShellView& a_plus, const ShellView& a_minus,
                      const ShellView& b_plus, const ShellView& b_minus, const EcpPotential& pot, const double* C,
                      double* const* out, Scratch& s);

/// Second derivatives (ecp_hessian): the blocks of one shell pair whose combinations give d2/dA dA, d2/dA dB and
/// d2/dB dB of <a|U|b> (centre derivatives; combined by the caller). va[k] / vb[k] (k = 0..4) are the shells of degree
/// l + 2 - k of a / b with the same exponents and centre and the coefficients 4 alpha^2 c, 2 alpha c, 2 alpha c, c, c
/// (a view with l < 0 is absent). Accumulates (out[o] +=) for the bits of mask:
///   1 (AA): out[0] <va0|U|b>, out[1] <va2|U|b>, out[2] <va4|U|b>
///   2 (AB): out[3] <va1|U|vb1>, out[4] <va1|U|vb3>, out[5] <va3|U|vb1>, out[6] <va3|U|vb3>
///   4 (BB): out[7] <a|U|vb0>, out[8] <a|U|vb2>, out[9] <a|U|vb4>
/// (layout of cart_block for the shells named; absent shells are skipped). mask = 7 with both functions off the ECP
/// centre and a local part that is empty or Gaussian: one pass per primitive pair and channel (shared radial nodes,
/// one projection pass per shell for its five degrees, nine value blocks each converged on its own); otherwise
/// cart_block_shifted / cart_block per pair of degrees two apart. Shells l + 2 <= kMaxShellL.
void cart_block_hess(const ShellView& a, const ShellView& b, const ShellView* va, const ShellView* vb, int mask,
                     const EcpPotential& pot, const double* C, double* const* out, Scratch& s);

}  // namespace bite::ecpk
