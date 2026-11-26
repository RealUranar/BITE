// Box-layout Hermite Coulomb integrals; see hermite_box.hpp.
#include "md/hermite_box.hpp"

#include <cmath>
#include <utility>

#include "math/boys.hpp"
#include "math/boys_erfc.hpp"

namespace gtoint::md {
namespace {

static_assert(box_max_L <= math::boys_max_m);
static_assert(box_off(1, 0, 1) == 2 && box_off(1, 1, 0) == 3 && box_off(2, 1, 0) == 6 && box_off(2, 2, 0) == 9);

inline double fmadd(double a, double b, double c) noexcept {
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__aarch64__) || defined(_M_ARM64)
  return std::fma(a, b, c);
#else
  return a * b + c;
#endif
}

// One stage of the m-chain: dst = R^m on box(Lm) from src = R^{m+1} on box(Lm-1).
//   R^m_{t+1,u,v} = t R^{m+1}_{t-1,u,v} + X R^{m+1}_{t,u,v}   (likewise u with Y, v with Z)
// LM is the compile-time Lm (or -1 for the runtime variant, then `lm` is used).
template <int LM>
inline void r_stage(int lm, const double* __restrict src, double* __restrict dst, double seed, double X, double Y,
                    double Z) noexcept {
  const int Lm = LM >= 0 ? LM : lm;
  dst[0] = seed;
  if (Lm < 1) return;
  // t = 0, u = 0: v line
  dst[1] = Z * src[0];
  for (int v = 2; v <= Lm; ++v) dst[v] = fmadd(Z, src[v - 1], (v - 1) * src[v - 2]);
  // t = 0, u >= 1
  {
    double* d = dst + box_off(Lm, 0, 1);
    const double* s1 = src;  // (0, 0) of box(Lm-1)
    for (int v = 0; v < Lm; ++v) d[v] = Y * s1[v];
  }
  for (int u = 2; u <= Lm; ++u) {
    double* d = dst + box_off(Lm, 0, u);
    const double* s1 = src + box_off(Lm - 1, 0, u - 1);
    const double* s2 = src + box_off(Lm - 1, 0, u - 2);
    const double c = u - 1;
    const int n = Lm - u + 1;
    for (int v = 0; v < n; ++v) d[v] = fmadd(Y, s1[v], c * s2[v]);
  }
  // t = 1
  for (int u = 0; u <= Lm - 1; ++u) {
    double* d = dst + box_off(Lm, 1, u);
    const double* s1 = src + box_off(Lm - 1, 0, u);
    const int n = Lm - 1 - u + 1;
    for (int v = 0; v < n; ++v) d[v] = X * s1[v];
  }
  // t >= 2
  for (int t = 2; t <= Lm; ++t) {
    const double c = t - 1;
    for (int u = 0; u <= Lm - t; ++u) {
      double* d = dst + box_off(Lm, t, u);
      const double* s1 = src + box_off(Lm - 1, t - 1, u);
      const double* s2 = src + box_off(Lm - 1, t - 2, u);
      const int n = Lm - t - u + 1;
      for (int v = 0; v < n; ++v) d[v] = fmadd(X, s1[v], c * s2[v]);
    }
  }
}

// Fully unrolled recursion for a compile-time L: stages m = L .. 0 (Lm = L - m), stage m lands in R
// when m is even.
template <int L, int... M>
inline void r_box_fixed_impl(std::integer_sequence<int, M...>, const double* seeds, double X, double Y, double Z,
                             double* R, double* S) noexcept {
  // M runs 0..L; stage index m = L - M (descending)
  (r_stage<M>(M, ((L - M) % 2 == 0) ? S : R, ((L - M) % 2 == 0) ? R : S, seeds[L - M], X, Y, Z), ...);
}

template <int L>
void r_box_fixed(const double* seeds, const double* PC, double* R, double* S) noexcept {
  r_box_fixed_impl<L>(std::make_integer_sequence<int, L + 1>{}, seeds, PC[0], PC[1], PC[2], R, S);
}

using RFixed = void (*)(const double*, const double*, double*, double*) noexcept;
constexpr int kFixedMax = 16;
template <int... I>
constexpr auto make_fixed_table(std::integer_sequence<int, I...>) {
  struct T {
    RFixed f[sizeof...(I)];
  };
  return T{{&r_box_fixed<I>...}};
}
constexpr auto kFixed = make_fixed_table(std::make_integer_sequence<int, kFixedMax + 1>{});

}  // namespace

void hermite_r_box(int L, const double* seeds, const double* PC, double* R, double* scratch) noexcept {
  if (L <= kFixedMax) {
    kFixed.f[L](seeds, PC, R, scratch);
    return;
  }
  const double X = PC[0], Y = PC[1], Z = PC[2];
  for (int m = L; m >= 0; --m) {
    double* dst = (m % 2 == 0) ? R : scratch;
    const double* src = (m % 2 == 0) ? scratch : R;
    r_stage<-1>(L - m, src, dst, seeds[m], X, Y, Z);
  }
}

void hermite_e_1d_from(int la, int lb, double oo2p, double XPA, double XPB, double e00, double* E) noexcept {
  const int L = la + lb;
  const int ld = L + 1;
  auto at = [&](int i, int j) noexcept { return E + (i * (lb + 1) + j) * ld; };
  {
    double* d = at(0, 0);
    d[0] = e00;
    for (int t = 1; t <= L; ++t) d[t] = 0.0;
  }
  for (int i = 0; i < la; ++i) {  // raise i with j = 0
    const double* s = at(i, 0);
    double* d = at(i + 1, 0);
    // s[t] == 0 for t > i
    for (int t = 0; t <= i + 1; ++t) {
      double v = 0.0;
      if (t >= 1) v += oo2p * s[t - 1];
      if (t <= i) v += XPA * s[t];
      if (t + 1 <= i) v += (t + 1) * s[t + 1];
      d[t] = v;
    }
    for (int t = i + 2; t <= L; ++t) d[t] = 0.0;
  }
  for (int i = 0; i <= la; ++i)  // raise j for every i
    for (int j = 0; j < lb; ++j) {
      const double* s = at(i, j);
      double* d = at(i, j + 1);
      const int tmax = i + j + 1;  // s[t] == 0 for t >= tmax, s has L+1 >= tmax+1 entries
      d[0] = XPB * s[0] + (tmax >= 2 ? s[1] : 0.0);
      for (int t = 1; t <= tmax; ++t) {
        double v = oo2p * s[t - 1];
        if (t < tmax) v += XPB * s[t];
        if (t + 1 < tmax) v += (t + 1) * s[t + 1];
        d[t] = v;
      }
      for (int t = tmax + 1; t <= L; ++t) d[t] = 0.0;
    }
}

void hermite_seeds_scaled(int L, double alpha, double R2, double omega, double scale, double* g) noexcept {
  double F[math::boys_max_m + 1];
  if (omega == 0.0) {
    math::boys(L, alpha * R2, F);
    const double m2a = -2.0 * alpha;
    double f = scale;
    for (int n = 0; n <= L; ++n) {
      g[n] = f * F[n];
      f *= m2a;
    }
    return;
  }
  const double w2 = omega * omega;
  const double theta2 = w2 / (alpha + w2);
  if (omega < 0.0) {  // erfc: direct short-range Boys function (no 1/r - erf cancellation)
    math::boys_erfc(L, alpha * R2, theta2, alpha / (alpha + w2), F);
    const double m2a = -2.0 * alpha;
    double f = scale;
    for (int n = 0; n <= L; ++n) {
      g[n] = f * F[n];
      f *= m2a;
    }
    return;
  }
  const double theta = std::sqrt(theta2);
  const double alpha_s = alpha * theta2;
  math::boys(L, alpha_s * R2, F);
  const double m2a = -2.0 * alpha_s;
  double f = theta * scale;
  for (int n = 0; n <= L; ++n) {
    g[n] = f * F[n];
    f *= m2a;
  }
}

void hermite_seeds_scaled_erfc_batch(int L, std::size_t n, const double* alpha, const double* R2, double omega,
                                     const double* scale, double* g, std::size_t ldg) noexcept {
  constexpr std::size_t kChunk = 64;
  double T[kChunk], U[kChunk], Wc[kChunk];
  double G[(math::boys_max_m + 1) * kChunk];
  const double w2 = omega * omega;
  for (std::size_t i0 = 0; i0 < n; i0 += kChunk) {
    const std::size_t r = n - i0 < kChunk ? n - i0 : kChunk;
    for (std::size_t i = 0; i < r; ++i) {  // the operations of hermite_seeds_scaled, lane for lane
      const double a = alpha[i0 + i];
      T[i] = a * R2[i0 + i];
      U[i] = w2 / (a + w2);
      Wc[i] = a / (a + w2);
    }
    math::boys_erfc_batch(L, T, U, Wc, r, G, r);
    for (std::size_t i = 0; i < r; ++i) {
      const double m2a = -2.0 * alpha[i0 + i];
      double f = scale[i0 + i];
      double* gi = g + (i0 + i) * ldg;
      for (int m = 0; m <= L; ++m) {
        gi[m] = f * G[static_cast<std::size_t>(m) * r + i];
        f *= m2a;
      }
    }
  }
}

}  // namespace gtoint::md
