// Short-range (erfc) Boys function, evaluated directly (no 1/r - erf cancellation).
//
//   G_m(T, u) = F_m(T) - u^(m+1/2) F_m(u T) = int_sqrt(u)^1 t^(2m) exp(-T t^2) dt,   0 < u < 1, T >= 0,
//
// u = omega^2 / (rho + omega^2) (rho = reduced exponent), w = 1 - u = rho / (rho + omega^2) passed separately
// so that neither is formed by cancellation. The erfc(|omega| r)/r Hermite seeds are
// s_m = (-2 rho)^m G_m(rho R^2, u) (md::hermite_r_seeds).
//
// Algorithm (per argument and per order m; every candidate is a sum of positive terms or a difference whose
// cancellation is measured, and the candidate with the smaller amplification is taken):
//  (A) F_m(T) - u^(m+1/2) F_m(uT) with the Boys function (math::boys_batch_simd_exact); amplification
//      (1+r)/(1-r), r = u^(m+1/2) F_m(uT) / F_m(T) = mass fraction of [0, sqrt u] (decreasing in m).
//  (B) T >= 1: tails Psi_m(a) = int_a^inf t^2m e^(-T t^2) dt = e^(-a^2 T) psi_m(a),
//      psi_0(a) = sqrt(pi/T)/2 erfcx(a sqrt T), psi_(m+1) = ((2m+1) psi_m + a^(2m+1)) / (2T) (positive terms);
//      G_m = e^(-uT) (psi_m(sqrt u) - e^(-wT) psi_m(1)); amplification (1+f)/(1-f),
//      f = e^(-wT) psi_m(1) / psi_m(sqrt u) = mass fraction of [1, inf) in [sqrt u, inf) (increasing in m).
//      erfcx by a 13-term Taylor table (|x - x0| <= 1/16, x < 12) or a depth-10 continued fraction.
//  (C) both amplifications > 8: 8-point Gauss-Legendre on [sqrt u, 1] (factor e^(-uT) taken out exactly).
//      Then [0, sqrt u] and [1, inf) both hold >= 3.5x the mass of [sqrt u, 1]; for the log-concave
//      integrand that bounds its log-variation on the interval by ~0.25 (and forces sqrt u > 0.69), where
//      8 nodes are exact to rounding.
//  e^(-uT) uses the exact product u*T (fma split): G inherits no eps*uT error from the exponent.
// Order of work per lane (cost): (C) alone when w (T + mmax + 1) < 0.2 (then the integrand varies by < 20 %);
// otherwise (B) first (two erfcx, two exp, no Boys function), then (A) only for lanes where (B) is not accepted
// at every order (their Boys values in one compacted batch), then (C) for orders still without an accepted
// difference. Among accepted candidates the smaller fraction wins (ties: B).
// Cost (single thread, benzene/def2-svp + universal-jkfit, omega = -0.33 vs +0.33): (P|Q) 1.35x, (ab|P)
// 1.3-1.5x, water/def2-tzvp (ab|cd) 1.3x the erf time (omega -5 vs 5: 1.4-1.6x).
// Accuracy (tests/unit/test_boys_erfc.cpp, >= 40-digit reference over m <= 40, T in [0, 1e9],
// u in [1e-300, 1 - 2^-52], 1618 points): max relative error 1.8e-14 (test bound 3e-14).
// Lanes are independent: boys_erfc(...) and every lane of boys_erfc_batch(...) are bit-identical.
// No heap allocation; thread-safe.
#pragma once
#include <cstddef>

namespace bite::math {

/// G[m*ldg + i] = G_m(T[i], u[i]), m = 0..mmax <= boys_max_m, i < n, ldg >= n; w[i] = 1 - u[i].
/// Requires finite T >= 0, 0 <= u < 1 (u = 0 gives F_m(T)), w > 0.
void boys_erfc_batch(int mmax, const double* T, const double* u, const double* w, std::size_t n, double* G,
                     std::size_t ldg) noexcept;

/// Same values with one shared u and w for all points of a primitive pair.
void boys_erfc_batch_fixed(int mmax, const double* T, double u, double w, std::size_t n, double* G,
                           std::size_t ldg) noexcept;

/// G[m] = G_m(T, u), m = 0..mmax (same arithmetic as one lane of boys_erfc_batch).
void boys_erfc(int mmax, double T, double u, double w, double* G) noexcept;

}  // namespace bite::math
