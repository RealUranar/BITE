// exp(-x) for x >= 0 on simd::vd lanes (internal header; overlap-type kernels).
//
// Range reduction  -x = k ln2 + r,  k = round(-x / ln2), |r| <= ln2/2, with the two-part (Cody-Waite)
// ln2 = ln2_hi + ln2_lo (ln2_hi has 32 significant bits, so k ln2_hi is exact for |k| < 2^21);
// exp(r) by its degree-13 Taylor polynomial (truncation error < 4e-18 relative), Estrin scheme;
// scaling by 2^k as 2^(k/2) 2^(k - k/2) so that results down to the subnormal range are formed
// without overflow of the exponent field. Accuracy: max observed 2 ulp against std::exp over [0, 708]
// (tests/unit/test_overlap_3c_accuracy.cpp); x > 745.2 gives 0 (the true value underflows), x is clamped at 1400 (result 0).
// Portable: only simd.hpp primitives (scalar for simd::width == 1).
#pragma once

#include "math/simd.hpp"

namespace gtoint::kernel {

inline simd::vd exp_neg(simd::vd x) noexcept {
  using simd::vd;
  constexpr double kInvLn2 = 1.44269504088896338700;
  constexpr double kLn2Hi = 6.93147180369123816490e-01;  // 0x3FE62E42FEE00000
  constexpr double kLn2Lo = 1.90821492927058770002e-10;
  const vd y = -simd::min(x, simd::set1(1400.0));
  const double magic = 6755399441055744.0;  // 1.5 * 2^52: x + magic rounds to an integer
  const vd kd = (y * simd::set1(kInvLn2) + simd::set1(magic)) - simd::set1(magic);
  const vd r = (y - kd * simd::set1(kLn2Hi)) - kd * simd::set1(kLn2Lo);
  // Taylor polynomial sum_{n=0}^{13} r^n / n!, Estrin scheme (short dependency chain):
  //   q_i = c_{2i} + c_{2i+1} r,  then pairs with r^2, r^4, r^8
  const auto C = [](double v) { return simd::set1(v); };
  const vd r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
  const vd q0 = simd::fmadd(r, C(1.0), C(1.0));
  const vd q1 = simd::fmadd(r, C(1.0 / 6.0), C(0.5));
  const vd q2 = simd::fmadd(r, C(1.0 / 120.0), C(1.0 / 24.0));
  const vd q3 = simd::fmadd(r, C(1.0 / 5040.0), C(1.0 / 720.0));
  const vd q4 = simd::fmadd(r, C(1.0 / 362880.0), C(1.0 / 40320.0));
  const vd q5 = simd::fmadd(r, C(1.0 / 39916800.0), C(1.0 / 3628800.0));
  const vd q6 = simd::fmadd(r, C(1.0 / 6227020800.0), C(1.0 / 479001600.0));
  const vd s0 = simd::fmadd(q1, r2, q0);  // degree 3
  const vd s1 = simd::fmadd(q3, r2, q2);  // r^4 (..)
  const vd s2 = simd::fmadd(q5, r2, q4);  // r^8 (..)
  const vd s3 = q6;                       // r^12 (..)
  const vd p = simd::fmadd(simd::fmadd(s3, r4, s2), r8, simd::fmadd(s1, r4, s0));
  const simd::vi k = simd::to_int(kd);  // -2020 <= k <= 0
  const simd::vi k1 = k >> 1;           // arithmetic shift: floor(k / 2)
  const simd::vi k2 = k - k1;
  return p * simd::pow2i(k1) * simd::pow2i(k2);
}

}  // namespace gtoint::kernel
