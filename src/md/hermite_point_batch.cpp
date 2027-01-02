// Scaled Hermite integrals of one primitive pair against many points in box layout; see hermite_point_batch.hpp.
// The recursion (level / propagate_t / propagate_rt) is a copy of md/hermite_scaled_batch.cpp (internal there); only
// the seeds (common alpha and scale, PC formed here) and the sink (row box_index instead of herm_index) differ.
#include "md/hermite_point_batch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "core/isa.hpp"
#include "math/boys.hpp"
#include "math/boys_erfc.hpp"
#include "math/boys_simd.hpp"
#include "math/simd.hpp"
#include "md/hermite_box.hpp"

namespace bite::md {

namespace {

using simd::set1;
using simd::vd;

constexpr int W = simd::width;
constexpr int kLanes = 8;  // lanes of a full block
constexpr int kMaxNV = kLanes / W;
static_assert(kLanes % W == 0);
constexpr int kMaxFixedL = 8;  // L <= kMaxFixedL: fully unrolled recursion

constexpr std::size_t sz(int v) noexcept { return static_cast<std::size_t>(v); }

// tab[herm_index(t,u,v)] = box_index(L,t,u,v)
template <int L>
constexpr std::array<int, nherm(L)> herm_to_box() {
  std::array<int, nherm(L)> t{};
  for (int a = 0; a <= L; ++a)
    for (int b = 0; b <= L - a; ++b)
      for (int c = 0; c <= L - a - b; ++c) t[sz(herm_index(a, b, c))] = box_index(L, a, b, c);
  return t;
}

const int* herm_to_box_rt(int L) {
  static const auto tab = [] {
    std::array<std::vector<int>, box_max_L + 1> t;
    for (int l = 0; l <= box_max_L; ++l) {
      t[sz(l)].resize(sz(nherm(l)));
      for (int a = 0; a <= l; ++a)
        for (int b = 0; b <= l - a; ++b)
          for (int c = 0; c <= l - a - b; ++c) t[sz(l)][sz(herm_index(a, b, c))] = box_index(l, a, b, c);
    }
    return t;
  }();
  return tab[sz(L)].data();
}

// The recursion for doubles (vd) and, for far points, for 8 floats (vf): broadcast, unaligned load and store
template <class V>
struct VecOf {
  using scalar = double;
  static constexpr int n = W;
};
#if BITE_HERMITE_FLOAT
typedef float vf __attribute__((vector_size(32)));
template <>
struct VecOf<vf> {
  using scalar = float;
  static constexpr int n = 8;
};
#endif
template <class V>
using scalar = typename VecOf<V>::scalar;
template <class V>
constexpr int lanes = VecOf<V>::n;
template <class V>
BITE_SIMD_INLINE V bc(double x) noexcept {
  return V{} + static_cast<scalar<V>>(x);
}
template <class V>
BITE_SIMD_INLINE V ld(const scalar<V>* p) noexcept {
  V r;
  std::memcpy(&r, p, sizeof(V));
  return r;
}
template <class V>
BITE_SIMD_INLINE void st_(scalar<V>* p, V v) noexcept {
  std::memcpy(p, &v, sizeof(V));
}

// One level N >= 1 of a recursion stage (md/hermite_batch.cpp): out(h, j, value) for all entries of level N.
template <class V, int NV, class Out>
BITE_SIMD_INLINE void level(int N, const scalar<V>* src, const V* X, const V* Y, const V* Z, Out& out) noexcept {
  constexpr int CH = NV * lanes<V>;
  const scalar<V>* A = src + sz(nherm(N - 2)) * CH;  // level N-1
  const scalar<V>* B = src + sz(nherm(N - 3)) * CH;  // level N-2 (used only for N >= 2)
  const int oD = nherm(N - 1);                    // first entry of level N
  int k = 0;
  for (int t = N; t >= 2; --t) {
    const V c = bc<V>(static_cast<double>(t - 1));
    for (int e = 0; e <= N - t; ++e, ++k)
      for (int j = 0; j < NV; ++j)
        out(oD + k, j, X[j] * ld<V>(A + k * CH + j * lanes<V>) + c * ld<V>(B + k * CH + j * lanes<V>));
  }
  for (; k < N * (N + 1) / 2; ++k)
    for (int j = 0; j < NV; ++j) out(oD + k, j, X[j] * ld<V>(A + k * CH + j * lanes<V>));
  const scalar<V>* Ay = A + sz((N - 1) * N / 2) * CH;
  const scalar<V>* By = B + sz(N >= 2 ? (N - 2) * (N - 1) / 2 : 0) * CH;
  for (int v = 0; v < N; ++v, ++k) {
    const int u = N - v;
    if (u >= 2) {
      const V c = bc<V>(static_cast<double>(u - 1));
      for (int j = 0; j < NV; ++j)
        out(oD + k, j, Y[j] * ld<V>(Ay + v * CH + j * lanes<V>) + c * ld<V>(By + v * CH + j * lanes<V>));
    } else {
      for (int j = 0; j < NV; ++j) out(oD + k, j, Y[j] * ld<V>(Ay + v * CH + j * lanes<V>));
    }
  }
  if (N >= 2) {
    const V c = bc<V>(static_cast<double>(N - 1));
    for (int j = 0; j < NV; ++j)
      out(oD + k, j, Z[j] * ld<V>(Ay + (N - 1) * CH + j * lanes<V>) + c * ld<V>(By + (N - 2) * CH + j * lanes<V>));
  } else {
    for (int j = 0; j < NV; ++j) out(oD + k, j, Z[j] * ld<V>(Ay + (N - 1) * CH + j * lanes<V>));
  }
}

template <class V, int NV, int N, class Out>
BITE_SIMD_INLINE void level_t(const scalar<V>* src, const V* X, const V* Y, const V* Z, Out& out) noexcept {
  level<V, NV>(N, src, X, Y, Z, out);
}

// Full stage recursion of one block for a compile-time L.
template <class V, int NV, int L, class Sink>
BITE_SIMD_INLINE void propagate_t(const scalar<V>* seeds, const V* X, const V* Y, const V* Z, scalar<V>* buf0,
                                    scalar<V>* buf1, Sink& sink) noexcept {
  static constexpr int CH = NV * lanes<V>;
  [&]<int... M>(std::integer_sequence<int, M...>) BITE_LAMBDA_INLINE {
    (
        [&]() BITE_LAMBDA_INLINE {
          constexpr int m = L - M;  // L, L-1, ..., 0
          const scalar<V>* src = (m & 1) ? buf0 : buf1;
          scalar<V>* dst = (m & 1) ? buf1 : buf0;
          const scalar<V>* sm = seeds + m * CH;
          if constexpr (m == 0) {
            for (int j = 0; j < NV; ++j) sink(0, j, ld<V>(sm + j * lanes<V>));
            [&]<int... K>(std::integer_sequence<int, K...>) BITE_LAMBDA_INLINE {
              (level_t<V, NV, K + 1>(src, X, Y, Z, sink), ...);
            }(std::make_integer_sequence<int, L>{});
          } else {
            auto st = [dst](int h, int j, V v) noexcept BITE_LAMBDA_INLINE {
              st_(dst + sz(h) * CH + j * lanes<V>, v);
            };
            for (int j = 0; j < NV; ++j) st(0, j, ld<V>(sm + j * lanes<V>));
            [&]<int... K>(std::integer_sequence<int, K...>) BITE_LAMBDA_INLINE {
              (level_t<V, NV, K + 1>(src, X, Y, Z, st), ...);
            }(std::make_integer_sequence<int, L - m>{});
          }
        }(),
        ...);
  }(std::make_integer_sequence<int, L + 1>{});
}

// Runtime-L recursion of one block.
template <class V, int NV, class Sink>
void propagate_rt(int L, const scalar<V>* seeds, const V* X, const V* Y, const V* Z, scalar<V>* buf0, scalar<V>* buf1,
                  Sink& sink) noexcept {
  constexpr int CH = NV * lanes<V>;
  for (int m = L; m >= 0; --m) {
    const scalar<V>* src = (m & 1) ? buf0 : buf1;  // stage m+1 is in buf[(m+1) & 1]
    scalar<V>* dst = (m & 1) ? buf1 : buf0;
    const scalar<V>* sm = seeds + m * CH;
    if (m == 0) {
      for (int j = 0; j < NV; ++j) sink(0, j, ld<V>(sm + j * lanes<V>));
      for (int N = 1; N <= L; ++N) level<V, NV>(N, src, X, Y, Z, sink);
    } else {
      auto st = [dst](int h, int j, V v) noexcept { st_(dst + sz(h) * CH + j * lanes<V>, v); };
      for (int j = 0; j < NV; ++j) st(0, j, ld<V>(sm + j * lanes<V>));
      for (int N = 1; N <= L - m; ++N) level<V, NV>(N, src, X, Y, Z, st);
    }
  }
}

struct Args {
  std::size_t ldf;  // row stride of F
  double alpha, scale, Px, Py, Pz;
  const double *rx, *ry, *rz, *F;
  double* R;
  std::size_t ldr;
  double *buf0, *buf1;
};

// One block of NV vectors starting at lane i0. LF = compile-time L (or -1: runtime L). Far: seeds of a point charge
// `scale`, (-1)^m (2m - 1)!! / r^(2m + 1), instead of those from the Boys values F.
template <int NV, int LF, bool Far = false>
void block(int L, std::size_t i0, const Args& a) noexcept {
  constexpr int CH = NV * W;
  constexpr int LS = LF >= 0 ? LF : 40;
  double seeds[(LS + 1) * CH];
  vd X[NV], Y[NV], Z[NV];
  const vd m2a = set1(-2.0) * set1(a.alpha);
  for (int j = 0; j < NV; ++j) {
    const std::size_t i = i0 + sz(j * W);
    X[j] = set1(a.Px) - simd::load(a.rx + i);
    Y[j] = set1(a.Py) - simd::load(a.ry + i);
    Z[j] = set1(a.Pz) - simd::load(a.rz + i);
    if constexpr (Far) {
      const vd inv = set1(1.0) / (X[j] * X[j] + Y[j] * Y[j] + Z[j] * Z[j]);
      vd s = set1(a.scale) * simd::sqrt(inv);
      for (int m = 0; m <= (LF >= 0 ? LF : L); ++m) {
        simd::store(seeds + m * CH + j * W, s);
        s = s * inv * set1(-(2.0 * m + 1.0));
      }
      continue;
    }
    vd f = set1(a.scale);
    for (int m = 0; m <= (LF >= 0 ? LF : L); ++m) {
      simd::store(seeds + m * CH + j * W, f * simd::load(a.F + sz(m) * a.ldf + i));
      f = f * m2a;
    }
  }
  double* Ri = a.R + i0;
  const std::size_t ldr = a.ldr;
  if constexpr (LF >= 0) {
    static constexpr auto tab = herm_to_box<LF>();
    auto sink = [Ri, ldr](int h, int j, vd v) noexcept { simd::store(Ri + sz(tab[sz(h)]) * ldr + sz(j * W), v); };
    propagate_t<vd, NV, LF>(seeds, X, Y, Z, a.buf0, a.buf1, sink);
  } else {
    const int* tab = herm_to_box_rt(L);
    auto sink = [Ri, ldr, tab](int h, int j, vd v) noexcept { simd::store(Ri + sz(tab[h]) * ldr + sz(j * W), v); };
    propagate_rt<vd, NV>(L, seeds, X, Y, Z, a.buf0, a.buf1, sink);
  }
}

template <int LF, bool Far = false>
void run_blocks(int L, std::size_t nw, const Args& a) noexcept {  // nw: lanes rounded up to W
  std::size_t i0 = 0;
  for (; i0 + kLanes <= nw; i0 += kLanes) block<kMaxNV, LF, Far>(L, i0, a);
  const int rest = static_cast<int>((nw - i0) / sz(W));  // remaining vectors (< kMaxNV)
  if (rest == 0) return;
  [&]<int... V>(std::integer_sequence<int, V...>) {
    ((V + 1 == rest ? block<V + 1, LF, Far>(L, i0, a) : void()), ...);
  }(std::make_integer_sequence<int, kMaxNV - 1>{});
}

}  // namespace

#if BITE_ISA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copies (core/isa.hpp)
void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, double omega, const double* P, const double* rx,
                         const double* ry, const double* rz, double* R, std::size_t ldr, double* scratch) noexcept;
void hermite_r_point_box_far(int L, std::size_t n, double alpha, double scale, const double* P, const double* rx, const double* ry,
                             const double* rz, double* R, std::size_t ldr, double* scratch) noexcept;
#if BITE_HERMITE_FLOAT
void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, const float* P, const float* rx, const float* ry,
                         const float* rz, float* R, std::size_t ldr, double alpha2, double scale2) noexcept;
#endif
}  // namespace avx2
#endif
BITE_ISA_BEGIN
void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, double omega, const double* P, const double* rx,
                         const double* ry, const double* rz, double* R, std::size_t ldr, double* scratch) noexcept {
  BITE_ISA_TRY_AVX2(hermite_r_point_box(L, n, alpha, scale, omega, P, rx, ry, rz, R, ldr, scratch));
  if (n == 0) return;
  const std::size_t np = hermite_lanes_padded(n);
  const std::size_t nw = (n + sz(W) - 1) / sz(W) * sz(W);
  double u = 0.0, w = 1.0;
  if (omega != 0.0) {
    const double ratio = std::abs(omega) / std::sqrt(alpha);
    if (ratio > 1.0) {
      const double r = 1.0 / ratio, s = r * r;
      u = 1.0 / (1.0 + s);
      w = s / (1.0 + s);
    } else {
      const double s = ratio * ratio;
      u = s / (1.0 + s);
      w = 1.0 / (1.0 + s);
    }
    if (omega > 0.0) {
      alpha *= u;
      scale *= std::sqrt(u);
    }
  }
  double* T = scratch;
  double* F = T + np;
  double* buf0 = F + sz(L + 1) * np;
  const Args a{np, alpha, scale, P[0], P[1], P[2], rx, ry, rz, F, R, ldr, buf0, buf0 + sz(nherm(L)) * kLanes};
  for (std::size_t i = 0; i < nw; i += sz(W)) {
    const vd x = set1(P[0]) - simd::load(rx + i), y = set1(P[1]) - simd::load(ry + i),
             z = set1(P[2]) - simd::load(rz + i);
    simd::store(T + i, set1(alpha) * (x * x + y * y + z * z));
  }
  if (omega < 0.0 && u > 0.0) {
    if (w == 0.0) {
      for (int h = 0; h < nherm(L); ++h) std::fill_n(R + sz(h) * ldr, nw, 0.0);
      return;
    }
    math::boys_erfc_batch_fixed(L, T, u, w, nw, F, np);
  } else {
    math::boys_batch_simd(L, T, nw, F, np);
  }
  if (L <= kMaxFixedL) {
    [&]<int... K>(std::integer_sequence<int, K...>) {
      ((K == L ? run_blocks<K>(L, nw, a) : void()), ...);
    }(std::make_integer_sequence<int, kMaxFixedL + 1>{});
    return;
  }
  run_blocks<-1>(L, nw, a);
}

void hermite_r_point_box_far(int L, std::size_t n, double alpha, double scale, const double* P, const double* rx, const double* ry,
                             const double* rz, double* R, std::size_t ldr, double* scratch) noexcept {
  BITE_ISA_TRY_AVX2(hermite_r_point_box_far(L, n, alpha, scale, P, rx, ry, rz, R, ldr, scratch));
  if (n == 0) return;
  const std::size_t nw = (n + sz(W) - 1) / sz(W) * sz(W);
  const double c = scale * 0.5 * std::sqrt(3.14159265358979323846 / alpha);  // scale F_0 = c / r
  const Args a{0, alpha, c, P[0], P[1], P[2], rx, ry, rz, nullptr, R, ldr, scratch, scratch + sz(nherm(L)) * kLanes};
  if (L <= kMaxFixedL) {
    [&]<int... K>(std::integer_sequence<int, K...>) {
      ((K == L ? run_blocks<K, true>(L, nw, a) : void()), ...);
    }(std::make_integer_sequence<int, kMaxFixedL + 1>{});
    return;
  }
  run_blocks<-1, true>(L, nw, a);
}
BITE_ISA_END

#if BITE_HERMITE_FLOAT
namespace {
typedef std::int32_t vfi __attribute__((vector_size(32)));

// F_L .. F_(L+4) and exp(-T) at T = i / 8 up to hermite_far_float, one load of 8 floats per row
template <int L>
struct BoysTableF {
  static constexpr int rows = static_cast<int>(hermite_far_float(L) * 8.0) + 1;
  alignas(32) float v[rows][8];
  BoysTableF() noexcept {
    for (int i = 0; i < rows; ++i) {
      double F[L + 5];
      math::boys(L + 4, i * 0.125, F);
      for (int m = 0; m < 5; ++m) v[i][m] = static_cast<float>(F[L + m]);
      v[i][5] = static_cast<float>(std::exp(-i * 0.125));
      v[i][6] = v[i][7] = 0.0f;
    }
  }
};

// c[k][l] = row[l][k], k < 6
BITE_SIMD_INLINE void columns(const float* const* row, vf* c) noexcept {
#if BITE_SIMD_HAS_BUILTIN(__builtin_shufflevector)
  vf r[8], a[8], b[8];
  for (int l = 0; l < 8; ++l) r[l] = ld<vf>(row[l]);
  for (int i = 0; i < 4; ++i) {
    a[2 * i] = __builtin_shufflevector(r[2 * i], r[2 * i + 1], 0, 8, 1, 9, 4, 12, 5, 13);
    a[2 * i + 1] = __builtin_shufflevector(r[2 * i], r[2 * i + 1], 2, 10, 3, 11, 6, 14, 7, 15);
  }
  for (int i = 0; i < 2; ++i) {
    b[4 * i] = __builtin_shufflevector(a[4 * i], a[4 * i + 2], 0, 1, 8, 9, 4, 5, 12, 13);
    b[4 * i + 1] = __builtin_shufflevector(a[4 * i], a[4 * i + 2], 2, 3, 10, 11, 6, 7, 14, 15);
    b[4 * i + 2] = __builtin_shufflevector(a[4 * i + 1], a[4 * i + 3], 0, 1, 8, 9, 4, 5, 12, 13);
    b[4 * i + 3] = __builtin_shufflevector(a[4 * i + 1], a[4 * i + 3], 2, 3, 10, 11, 6, 7, 14, 15);
  }
  for (int k = 0; k < 4; ++k) c[k] = __builtin_shufflevector(b[k], b[4 + k], 0, 1, 2, 3, 8, 9, 10, 11);
  for (int k = 0; k < 2; ++k) c[4 + k] = __builtin_shufflevector(b[k], b[4 + k], 4, 5, 6, 7, 12, 13, 14, 15);
#else
  for (int k = 0; k < 6; ++k)
    for (int l = 0; l < 8; ++l) c[k][l] = row[l][k];
#endif
}

template <int L, int Terms>
void box_f(std::size_t n, const float* alpha, const float* scale, const float* c, const float* P, const float* rx, const float* ry, const float* rz,
           float* R, std::size_t ldr) noexcept {
  static const BoysTableF<L> table;  // thread-safe one-time initialisation
  static constexpr auto tab = herm_to_box<L>();
  constexpr float kT = static_cast<float>(hermite_far_float(L));
  float seeds[(L + 1) * 8], buf[2][nherm(L) * 8], fac[Terms][L + 1];  // fac[k][m] = scale_k (-2 alpha_k)^m
  for (int k = 0; k < Terms; ++k) {
    fac[k][0] = scale[k];
    for (int m = 1; m <= L; ++m) fac[k][m] = -2.0f * alpha[k] * fac[k][m - 1];
  }
  for (std::size_t i = 0; i < n; i += 8) {
    const vf X[1] = {bc<vf>(P[0]) - ld<vf>(rx + i)}, Y[1] = {bc<vf>(P[1]) - ld<vf>(ry + i)}, Z[1] = {bc<vf>(P[2]) - ld<vf>(rz + i)};
    const vf r2 = X[0] * X[0] + Y[0] * Y[0] + Z[0] * Z[0], inv = 1.0f / r2;
#if BITE_SIMD_HAS_BUILTIN(__builtin_elementwise_sqrt)
    const vf ri = __builtin_elementwise_sqrt(inv);
#else
    vf ri;
    for (int l = 0; l < 8; ++l) ri[l] = std::sqrt(inv[l]);
#endif
    for (int term = 0; term < Terms; ++term) {
      const vf T = r2 * alpha[term];
      float one[(L + 1) * 8];
      float* const sd = term == 0 ? seeds : one;
      vf s = ri * c[term];
      for (int m = 0; m <= L; ++m) {
        st_(sd + m * 8, s);
        s = s * inv * -(2.0f * static_cast<float>(m) + 1.0f);
      }
      const vfi near = T < kT;
      std::int64_t any[4];
      std::memcpy(any, &near, sizeof any);
      if (any[0] | any[1] | any[2] | any[3]) {
        const vf Tn = (vf)((vfi)T & near);  // 0 in the far lanes (and for NaN), which keep their seeds
        const vfi k = __builtin_convertvector(Tn * 8.0f + 0.5f, vfi);
        const float* row[8];
        for (int l = 0; l < 8; ++l) row[l] = table.v[k[l]];
        vf col[6];
        columns(row, col);
        const vf x = __builtin_convertvector(k, vf) * 0.125f - Tn, h2 = x * 0.5f, h3 = x * (1.0f / 3.0f), h4 = x * 0.25f;  // x = T_k - T
        vf f = col[0] + x * (col[1] + h2 * (col[2] + h3 * (col[3] + h4 * col[4])));
        const vf e = col[5] * (1.0f + x * (1.0f + h2 * (1.0f + h3 * (1.0f + h4))));
        for (int m = L; m >= 0; --m) {
          const vfi a = (vfi)(f * fac[term][m]), b = (vfi)ld<vf>(sd + m * 8);
          st_(sd + m * 8, (vf)((near & a) | (~near & b)));
          if (m) f = (T * f * 2.0f + e) * (1.0f / (2.0f * static_cast<float>(m) - 1.0f));
        }
      }
      for (int m = 0; term > 0 && m <= L; ++m) st_(seeds + m * 8, ld<vf>(seeds + m * 8) + ld<vf>(one + m * 8));
    }
    float* Ri = R + i;
    auto sink = [Ri, ldr](int h, int, vf v) noexcept { st_(Ri + sz(tab[sz(h)]) * ldr, v); };
    propagate_t<vf, 1, L>(seeds, X, Y, Z, buf[0], buf[1], sink);
  }
}
}  // namespace

BITE_ISA_BEGIN
void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, const float* P, const float* rx, const float* ry,
                         const float* rz, float* R, std::size_t ldr, double alpha2, double scale2) noexcept {
  BITE_ISA_TRY_AVX2(hermite_r_point_box(L, n, alpha, scale, P, rx, ry, rz, R, ldr, alpha2, scale2));
  const float a[2] = {static_cast<float>(alpha), static_cast<float>(alpha2)}, f[2] = {static_cast<float>(scale), static_cast<float>(scale2)},
              c[2] = {static_cast<float>(scale * 0.5 * std::sqrt(3.14159265358979323846 / alpha)),
                      static_cast<float>(scale2 * 0.5 * std::sqrt(3.14159265358979323846 / alpha2))};
  [&]<int... K>(std::integer_sequence<int, K...>) {
    ((K == L ? scale2 == 0.0 ? box_f<K, 1>(n, a, f, c, P, rx, ry, rz, R, ldr) : box_f<K, 2>(n, a, f, c, P, rx, ry, rz, R, ldr) : void()), ...);
  }(std::make_integer_sequence<int, kMaxFixedL + 1>{});
}
BITE_ISA_END
#endif

}  // namespace bite::md
