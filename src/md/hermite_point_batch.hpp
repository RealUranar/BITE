// Hermite Coulomb integrals of one primitive pair against many points, scaled and in box layout (internal header;
// used by drivers/point_potential.cpp).
//
//   R[box_index(L,t,u,v)*ldr + i] = scale * R_tuv(alpha, P - r_i),   r_i = (rx[i], ry[i], rz[i]),  i < n
//
// The Boys values of the whole batch are evaluated together, and scale is folded into the seeds.
// omega > 0 attenuates alpha and scale, and omega < 0 uses the direct short-range Boys function.
// Inputs rx, ry, rz must be readable and finite up to hermite_lanes_padded(n); R rows need ldr >= that, and lanes
// up to n rounded up to the SIMD width are written. Thread-safe, no allocation.
#pragma once

#include <cstddef>

#include "core/isa.hpp"
#include "md/hermite.hpp"
#include "md/hermite_scaled_batch.hpp"

namespace bite::md {

/// Scratch doubles for hermite_r_point_box(L, n, ...).
constexpr std::size_t hermite_r_point_box_scratch(int L, std::size_t n) noexcept {
  return hermite_r_batch_scaled_scratch(L, n);
}

/// See header. 0 <= L <= 40, alpha > 0.
BITE_ISA_BEGIN  // AVX2 copy in the inline namespace avx2 (core/isa.hpp)
void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, double omega, const double* P, const double* rx,
                         const double* ry, const double* rz, double* R, std::size_t ldr, double* scratch) noexcept;
BITE_ISA_END

/// alpha |P - r_i|^2 from which on hermite_r_point_box_far may be used for L <= 8
constexpr double kHermiteFarT = 45.0;

BITE_ISA_BEGIN
/// The same integrals without attenuation for points with alpha |P - r_i|^2 >= kHermiteFarT, where they are those of
/// (pi / alpha)^(3/2) * charge / |P - r_i| (charge = scale alpha / (2 pi)): no Boys function, no exponential. The terms left out are
/// of order exp(-45) (2 T)^m / (2m - 1)!! relative to order m: 1e-19 (m = 0) to 6e-11 (m = 8).
void hermite_r_point_box_far(int L, std::size_t n, double alpha, double scale, const double* P, const double* rx, const double* ry,
                             const double* rz, double* R, std::size_t ldr, double* scratch) noexcept;
BITE_ISA_END

#if defined(__clang__) || defined(__GNUC__)
#define BITE_HERMITE_FLOAT 1
/// alpha |P - r|^2 from which on they are the point-charge ones to single precision. What is left out relative to order m,
/// exp(-T) (2 T)^m / (2m - 1)!!, is at most 1e-6 (m <= 4 at 25, m <= 8 at 32).
constexpr double hermite_far_float(int L) noexcept { return L <= 4 ? 25.0 : 32.0; }
BITE_ISA_BEGIN
/// hermite_r_point_box without attenuation in single precision, 8 points at a time (n a multiple of 8, L <= 8): the
/// point-charge formula from hermite_far_float(L) on, below it F_L from a table (5 Taylor terms) and downward recursion. P and the points from
/// an origin near the points, so that the differences keep their digits. Error below 1e-5 (L <= 6), 3e-5 (L <= 8) of the size of an order there.
/// scale2 != 0: plus the integrals of exponent alpha2 and scale2.
void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, const float* P, const float* rx, const float* ry,
                         const float* rz, float* R, std::size_t ldr, double alpha2 = 1.0, double scale2 = 0.0) noexcept;
BITE_ISA_END
#else
#define BITE_HERMITE_FLOAT 0
#endif

}  // namespace bite::md
