// McMurchie-Davidson helpers in the "box" layout of Hermite triples (internal header).
//
// Box layout of all Hermite triples (t,u,v) with t+u+v <= L:
//     index = box_off(L, t, u) + v,   v contiguous, then u, then t (all ascending);
//     size nherm(L) (the same count as the tetrahedral herm_index order of md/hermite.hpp).
// Every (t,u) line is a contiguous run of L-t-u+1 values, so shifting a box(Lb) index by a fixed
// (i,j,k) into a larger box(L) maps whole runs onto runs: the inner loops of the Hermite kernels
// are unit-stride.
//
// Hermite Coulomb integrals R_{tuv} (definition and range-separation formulas: md/hermite.hpp) are
// produced here directly in box layout from "seeds" s_n, n = 0..L. The R recursion is linear in
// the seeds and its coefficients do not depend on alpha, so the SUM of the seed sequences of
// several primitive combinations sharing one distance vector P - C yields the sum of their R
// tensors with ONE recursion. The 2c/3c kernels use this to contract primitives before the
// recursion.
#pragma once

#include <cstddef>

#include "md/hermite.hpp"

namespace gtoint::md {

/// Offset of the (t,u) run in box(L) (0 <= t, u; t + u <= L).
constexpr int box_off(int L, int t, int u) noexcept {
  return nherm(L) - nherm(L - t) + u * (L - t + 1) - u * (u - 1) / 2;
}

/// Box index of (t,u,v) in box(L).
constexpr int box_index(int L, int t, int u, int v) noexcept { return box_off(L, t, u) + v; }

/// Largest L supported by the box R recursion (= math::boys_max_m).
inline constexpr int box_max_L = 40;

/// Hermite integrals in box layout: R[box_index(L,t,u,v)] = R^0_{tuv} for the seeds s_0..s_L and
/// the distance vector PC = P - C. R and scratch each hold nherm(L) doubles and must not alias.
/// (Small L dispatch to fully unrolled instantiations.)
void hermite_r_box(int L, const double* seeds, const double* PC, double* R, double* scratch) noexcept;

/// 1-D Hermite expansion coefficients from precomputed pair quantities, md::hermite_e_1d layout
/// (all e_size(la, lb) entries written, zeros included):  E_0^{00} = e00,
///   E_t^{i+1,j} = oo2p E_{t-1}^{ij} + XPA E_t^{ij} + (t+1) E_{t+1}^{ij}   (j likewise with XPB).
/// hermite_e_1d(la, lb, a, b, XAB, E) equals this with oo2p = 1/(2(a+b)), XPA = -(b/p) XAB,
/// XPB = (a/p) XAB, e00 = exp(-ab/p XAB^2).
void hermite_e_1d_from(int la, int lb, double oo2p, double XPA, double XPB, double e00, double* E) noexcept;

/// g[n] = scale * s_n(alpha, R2, omega), n = 0..L: the seeds of md::hermite_r_seeds (omega = 0:
/// (-2 alpha)^n F_n(alpha R2); erf / erfc variants as documented in md/hermite.hpp) times scale.
/// L <= box_max_L.
void hermite_seeds_scaled(int L, double alpha, double R2, double omega, double scale, double* g) noexcept;

/// erfc (omega < 0) seeds of n items at once: g[i*ldg + m] = hermite_seeds_scaled(L, alpha[i], R2[i], omega,
/// scale[i]) bit for bit (math::boys_erfc_batch lanes equal the scalar call), but vectorised across items.
void hermite_seeds_scaled_erfc_batch(int L, std::size_t n, const double* alpha, const double* R2, double omega,
                                     const double* scale, double* g, std::size_t ldg) noexcept;

}  // namespace gtoint::md
