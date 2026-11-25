// Boys function F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt, m = 0..boys_max_m.
//
// Accuracy (measured against 60-digit reference data, tests/unit/test_boys.cpp): relative
// error ~1 ulp on the Taylor-grid branch, <= a few ulp on the large-T upward branch, for every
// m <= mmax <= 40 and every finite T >= 0. F_m(0) = 1/(2m+1) exactly (correctly rounded).
//
// Algorithm (see boys.cpp for details and the justification of the constants):
//  * T < T_sw(mmax) = max(36, 1.25*mmax + 4): nearest point T0 = i/8 of a grid holding
//    F_0..F_49(T0) (correctly rounded, built once in double-double arithmetic); every requested
//    order is a 10-term Taylor series F_m(T0 + d) = sum_k F_{m+k}(T0) (-d)^k / k!, |d| <= 1/16.
//    No recursion, no exp() -- the orders are independent (vectorisable over m).
//  * T >= T_sw(mmax): F_0 = sqrt(pi/(4T)) (erfc(sqrt T) < 1e-17 relative), then upward recursion
//    F_{m+1} = ((2m+1) F_m - exp(-T)) / (2T), which amplifies errors by < 5% there.
//
// Thread-safe: the only state is a constant table built on first use (C++11 magic static).
#pragma once
#include <cstddef>

namespace gtoint::math {

inline constexpr int boys_max_m = 40;

// F[0..mmax] = F_m(T), m = 0..mmax. Requires 0 <= mmax <= boys_max_m and finite T >= 0
// (T = 0, denormal T and arbitrarily large T are all fine).
void boys(int mmax, double T, double* F) noexcept;

// Batch form (structure of arrays): T[0..n) -> F[m*n + i] = F_m(T[i]), m = 0..mmax.
// Results are bit-for-bit identical to boys(mmax, T[i], ...).
void boys_batch(int mmax, const double* T, std::size_t n, double* F) noexcept;

// T at and above which the upward-recursion branch is used for a given mmax (exposed for tests).
constexpr double boys_switch_T(int mmax) noexcept {
  const double t = 1.25 * mmax + 4.0;
  return t > 36.0 ? t : 36.0;
}

namespace detail {
/// Read-only view of the Taylor-grid table, shared with the SIMD kernels (math/boys_simd.cpp)
/// so both use the very same correctly rounded entries:
///   data[i*cols + j] = F_j(i*h),  i < rows,  j < cols = boys_max_m + boys_taylor_terms.
/// Built on first use (thread-safe); the pointer stays valid for the program lifetime.
inline constexpr int boys_taylor_terms = 10;
struct BoysTableView {
  const double* data;
  int rows;
  int cols;
  double h;
};
BoysTableView boys_table_view() noexcept;
}  // namespace detail

}  // namespace gtoint::math
