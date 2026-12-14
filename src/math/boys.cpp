// Boys function F_m(T); see boys.hpp for the contract.
//
// Design notes
// ------------
// Grid branch (T < T_sw(mmax)):
//   Table F_j(T0_i), T0_i = i*h, h = 1/8, j = 0..kCols-1 (= 0..49), i = 0..kPoints-1 (T0 up to
//   54.125 > T_sw(40) = 54). For the nearest grid point, d = T - T0 (exact, |d| <= h/2) and
//       F_m(T) = sum_{k=0}^{9} F_{m+k}(T0) (-d)^k / k!          (d/dT F_m = -F_{m+1})
//   Since F_{m+1} <= F_m, the truncation error is <= (1/16)^10 / 10! < 3e-19 relative and every
//   term k >= 1 is at most 1/16 of the leading one, so the result is the correctly rounded table
//   entry plus a small correction: ~1 ulp total. Orders are computed independently (no
//   recursion chain, no exp) -> cost ~10 FMA per order, vectorisable over m.
//   The table is computed once in double-double arithmetic (series for F_49, which converges
//   with positive terms, then the stable downward recursion), so every entry is correctly
//   rounded (up to ties at the 1e-32 level).
// Large-T branch (T >= T_sw(mmax) = max(36, 1.25*mmax + 4)):
//   F_0 = sqrt(pi/(4T)) * erf(sqrt T) with erf = 1 (erfc(6)/erf(6) = 2e-17, i.e. < 0.1 ulp),
//   then F_{m+1} = ((2m+1) F_m - e^{-T}) / (2T). The relative error of F_m is amplified by
//   prod_k 1/(1 - e^{-T}/((2k+1)F_k)); measured (60-digit reference) this product is <= 1.05
//   for T >= 1.15*mmax + 6 and the erf truncation needs T >= 36 -- hence T_sw. The division
//   by 2T uses a double-double reciprocal (x*rhi + x*rlo) so it is correctly rounded in effect.
#include "math/boys.hpp"

#include <cmath>

namespace bite::math {
namespace {

constexpr double kH = 0.125;      // grid spacing (exact binary)
constexpr double kInvH = 8.0;
constexpr int kTerms = 10;        // Taylor terms k = 0..9
constexpr int kCols = boys_max_m + kTerms;                       // orders 0..49
constexpr int kPoints = static_cast<int>(boys_switch_T(boys_max_m) * kInvH) + 2;  // 434
constexpr double kPiOver4 = 0.78539816339744830962;

static_assert(boys_switch_T(boys_max_m) * kInvH + 0.5 < kPoints - 1, "grid must cover T_sw");

// Multiply-add: a single rounding where the hardware has FMA, plain otherwise (used only where
// the second rounding is harmless).
inline double fmadd(double a, double b, double c) noexcept {
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__aarch64__) || defined(_M_ARM64)
  return std::fma(a, b, c);
#else
  return a * b + c;
#endif
}

// ---- double-double arithmetic (table construction only; needs an exact std::fma) ----------
struct DD {
  double hi, lo;
};
inline DD quick_two_sum(double a, double b) {
  const double s = a + b;
  return {s, b - (s - a)};
}
inline DD two_sum(double a, double b) {
  const double s = a + b;
  const double bb = s - a;
  return {s, (a - (s - bb)) + (b - bb)};
}
inline DD two_prod(double a, double b) {
  const double p = a * b;
  return {p, std::fma(a, b, -p)};
}
inline DD dd_add(DD a, DD b) {
  DD s = two_sum(a.hi, b.hi);
  DD t = two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return quick_two_sum(s.hi, s.lo);
}
inline DD dd_mul(DD a, DD b) {
  DD p = two_prod(a.hi, b.hi);
  p.lo += a.hi * b.lo + a.lo * b.hi;
  return quick_two_sum(p.hi, p.lo);
}
inline DD dd_mul_d(DD a, double b) {
  DD p = two_prod(a.hi, b);
  p.lo += a.lo * b;
  return quick_two_sum(p.hi, p.lo);
}
inline DD dd_div_d(DD a, double b) {
  const double q1 = a.hi / b;
  const DD p = two_prod(q1, b);
  DD s = two_sum(a.hi, -p.hi);
  s.lo -= p.lo;
  s.lo += a.lo;
  const double q2 = (s.hi + s.lo) / b;
  return quick_two_sum(q1, q2);
}

struct Table {
  double v[kPoints][kCols];

  Table() noexcept {
    // e^{-h} by its Taylor series (alternating, |terms| shrink by >= 8x per step).
    DD eh{1.0, 0.0};
    DD term{1.0, 0.0};
    for (int n = 1; n <= 30; ++n) {
      term = dd_div_d(dd_mul_d(term, -kH), static_cast<double>(n));
      eh = dd_add(eh, term);
    }
    constexpr int M = kCols - 1;
    DD e{1.0, 0.0};  // e^{-T0}, T0 = i*h
    DD F[kCols];
    for (int i = 0; i < kPoints; ++i) {
      if (i > 0) e = dd_mul(e, eh);
      const double x = 2.0 * (i * kH);  // 2*T0, exact
      // F_M(T0) = e^{-T0} sum_k x^k / ((2M+1)(2M+3)...(2M+2k+1)), all terms positive.
      DD t = dd_div_d(DD{1.0, 0.0}, 2.0 * M + 1.0);
      DD s = t;
      for (int k = 1; k < 2000; ++k) {
        const double den = 2.0 * M + 2.0 * k + 1.0;
        t = dd_div_d(dd_mul_d(t, x), den);
        s = dd_add(s, t);
        if (den > x && t.hi < 1e-34 * s.hi) break;
      }
      F[M] = dd_mul(e, s);
      for (int m = M - 1; m >= 0; --m)  // downward recursion: positive terms, stable
        F[m] = dd_div_d(dd_add(dd_mul_d(F[m + 1], x), e), 2.0 * m + 1.0);
      for (int m = 0; m < kCols; ++m) v[i][m] = F[m].hi + F[m].lo;
    }
  }
};

const Table& table() noexcept {
  static const Table t;  // thread-safe one-time initialisation
  return t;
}

// Switch points as a table (avoids recomputing the formula per call).
struct Switch {
  double t[boys_max_m + 1];
  constexpr Switch() : t{} {
    for (int m = 0; m <= boys_max_m; ++m) t[m] = boys_switch_T(m);
  }
};
constexpr Switch kSwitch{};

// Core kernel shared by the scalar and the batch entry points (identical arithmetic, so the two
// are bit-for-bit equal). F_m is written to F[m*stride].
inline void boys_one(const Table& tab, int mmax, double T, double* F, std::size_t stride) noexcept {
  if (T < kSwitch.t[mmax] && T >= 0.0) {  // T < 0 (invalid input): the branch below, NaN (no negative row)
    const int i = static_cast<int>(T * kInvH + 0.5);
    const double md = i * kH - T;  // -d, exact (Sterbenz / T0 = 0)
    // p_k = (-d)^k / k!
    const double p1 = md;
    const double p2 = p1 * md * 0.5;
    const double p3 = p2 * md * (1.0 / 3.0);
    const double p4 = p3 * md * 0.25;
    const double p5 = p4 * md * 0.2;
    const double p6 = p5 * md * (1.0 / 6.0);
    const double p7 = p6 * md * (1.0 / 7.0);
    const double p8 = p7 * md * 0.125;
    const double p9 = p8 * md * (1.0 / 9.0);
    const double* r = tab.v[i];
    for (int m = 0; m <= mmax; ++m) {
      double a = p9 * r[m + 9];  // smallest terms first
      a = fmadd(p8, r[m + 8], a);
      a = fmadd(p7, r[m + 7], a);
      a = fmadd(p6, r[m + 6], a);
      a = fmadd(p5, r[m + 5], a);
      a = fmadd(p4, r[m + 4], a);
      a = fmadd(p3, r[m + 3], a);
      a = fmadd(p2, r[m + 2], a);
      a = fmadd(p1, r[m + 1], a);
      F[m * stride] = r[m] + a;
    }
    return;
  }
  double f = std::sqrt(kPiOver4 / T);
  F[0] = f;
  if (mmax == 0) return;
  // For T > 700, e^{-T} < 1e-304 is far below half an ulp of (2m+1) F_m; only whether it is nonzero
  // matters (it decides the rounding of exact ties in fmadd(2m+1, f, -e)). std::exp's behaviour for
  // subnormal results differs between C runtimes (the debug UCRT returns 0, release a denormal), so use
  // the same stand-in as boys_simd.cpp: DBL_MIN while e^{-T} > 0 (T <= 1075 ln2), else 0.
  const double e = T > 700.0 ? (T > 745.13321910194110842 ? 0.0 : 2.2250738585072014e-308) : std::exp(-T);
  const double rhi = 0.5 / T;                       // 1/(2T) rounded
  const double rlo = std::fma(-rhi, T, 0.5) / T;    // its residual: 1/(2T) = rhi + rlo
  for (int m = 0; m < mmax; ++m) {
    const double x = fmadd(2.0 * m + 1.0, f, -e);
    f = fmadd(x, rhi, x * rlo);
    F[(m + 1) * stride] = f;
  }
}

}  // namespace

detail::BoysTableView detail::boys_table_view() noexcept {
  static_assert(detail::boys_taylor_terms == kTerms, "table layout shared with boys_simd.cpp");
  const Table& t = table();
  return BoysTableView{&t.v[0][0], kPoints, kCols, kH};
}

void boys(int mmax, double T, double* F) noexcept { boys_one(table(), mmax, T, F, 1); }

void boys_batch(int mmax, const double* T, std::size_t n, double* F) noexcept {
  // Plain loop over the shared kernel; a SIMD version (gather from the table rows, masked
  // large-T branch) can replace this without changing the interface.
  const Table& tab = table();
  for (std::size_t i = 0; i < n; ++i) boys_one(tab, mmax, T[i], F + i, n);
}

}  // namespace bite::math
