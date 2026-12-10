// Scaled Hermite integrals of one primitive pair against many points in box layout; see hermite_point_batch.hpp.
// The recursion (level / propagate_t / propagate_rt) is a copy of md/hermite_scaled_batch.cpp (internal there); only
// the seeds (common alpha and scale, PC formed here) and the sink (row box_index instead of herm_index) differ.
#include "md/hermite_point_batch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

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

// One level N >= 1 of a recursion stage (md/hermite_batch.cpp): out(h, j, value) for all entries of level N.
template <int NV, class Out>
BITE_SIMD_INLINE void level(int N, const double* src, const vd* X, const vd* Y, const vd* Z, Out& out) noexcept {
  constexpr int CH = NV * W;
  const double* A = src + sz(nherm(N - 2)) * CH;  // level N-1
  const double* B = src + sz(nherm(N - 3)) * CH;  // level N-2 (used only for N >= 2)
  const int oD = nherm(N - 1);                    // first entry of level N
  int k = 0;
  for (int t = N; t >= 2; --t) {
    const vd c = set1(static_cast<double>(t - 1));
    for (int e = 0; e <= N - t; ++e, ++k)
      for (int j = 0; j < NV; ++j)
        out(oD + k, j, X[j] * simd::load(A + k * CH + j * W) + c * simd::load(B + k * CH + j * W));
  }
  for (; k < N * (N + 1) / 2; ++k)
    for (int j = 0; j < NV; ++j) out(oD + k, j, X[j] * simd::load(A + k * CH + j * W));
  const double* Ay = A + sz((N - 1) * N / 2) * CH;
  const double* By = B + sz(N >= 2 ? (N - 2) * (N - 1) / 2 : 0) * CH;
  for (int v = 0; v < N; ++v, ++k) {
    const int u = N - v;
    if (u >= 2) {
      const vd c = set1(static_cast<double>(u - 1));
      for (int j = 0; j < NV; ++j)
        out(oD + k, j, Y[j] * simd::load(Ay + v * CH + j * W) + c * simd::load(By + v * CH + j * W));
    } else {
      for (int j = 0; j < NV; ++j) out(oD + k, j, Y[j] * simd::load(Ay + v * CH + j * W));
    }
  }
  if (N >= 2) {
    const vd c = set1(static_cast<double>(N - 1));
    for (int j = 0; j < NV; ++j)
      out(oD + k, j, Z[j] * simd::load(Ay + (N - 1) * CH + j * W) + c * simd::load(By + (N - 2) * CH + j * W));
  } else {
    for (int j = 0; j < NV; ++j) out(oD + k, j, Z[j] * simd::load(Ay + (N - 1) * CH + j * W));
  }
}

template <int NV, int N, class Out>
BITE_SIMD_INLINE void level_t(const double* src, const vd* X, const vd* Y, const vd* Z, Out& out) noexcept {
  level<NV>(N, src, X, Y, Z, out);
}

// Full stage recursion of one block for a compile-time L.
template <int NV, int L, class Sink>
BITE_SIMD_INLINE void propagate_t(const double* seeds, const vd* X, const vd* Y, const vd* Z, double* buf0,
                                    double* buf1, Sink& sink) noexcept {
  static constexpr int CH = NV * W;
  [&]<int... M>(std::integer_sequence<int, M...>) BITE_LAMBDA_INLINE {
    (
        [&]() BITE_LAMBDA_INLINE {
          constexpr int m = L - M;  // L, L-1, ..., 0
          const double* src = (m & 1) ? buf0 : buf1;
          double* dst = (m & 1) ? buf1 : buf0;
          const double* sm = seeds + m * CH;
          if constexpr (m == 0) {
            for (int j = 0; j < NV; ++j) sink(0, j, simd::load(sm + j * W));
            [&]<int... K>(std::integer_sequence<int, K...>) BITE_LAMBDA_INLINE {
              (level_t<NV, K + 1>(src, X, Y, Z, sink), ...);
            }(std::make_integer_sequence<int, L>{});
          } else {
            auto st = [dst](int h, int j, vd v) noexcept BITE_LAMBDA_INLINE {
              simd::store(dst + sz(h) * CH + j * W, v);
            };
            for (int j = 0; j < NV; ++j) st(0, j, simd::load(sm + j * W));
            [&]<int... K>(std::integer_sequence<int, K...>) BITE_LAMBDA_INLINE {
              (level_t<NV, K + 1>(src, X, Y, Z, st), ...);
            }(std::make_integer_sequence<int, L - m>{});
          }
        }(),
        ...);
  }(std::make_integer_sequence<int, L + 1>{});
}

// Runtime-L recursion of one block.
template <int NV, class Sink>
void propagate_rt(int L, const double* seeds, const vd* X, const vd* Y, const vd* Z, double* buf0, double* buf1,
                  Sink& sink) noexcept {
  constexpr int CH = NV * W;
  for (int m = L; m >= 0; --m) {
    const double* src = (m & 1) ? buf0 : buf1;  // stage m+1 is in buf[(m+1) & 1]
    double* dst = (m & 1) ? buf1 : buf0;
    const double* sm = seeds + m * CH;
    if (m == 0) {
      for (int j = 0; j < NV; ++j) sink(0, j, simd::load(sm + j * W));
      for (int N = 1; N <= L; ++N) level<NV>(N, src, X, Y, Z, sink);
    } else {
      auto st = [dst](int h, int j, vd v) noexcept { simd::store(dst + sz(h) * CH + j * W, v); };
      for (int j = 0; j < NV; ++j) st(0, j, simd::load(sm + j * W));
      for (int N = 1; N <= L - m; ++N) level<NV>(N, src, X, Y, Z, st);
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

// One block of NV vectors starting at lane i0. LF = compile-time L (or -1: runtime L).
template <int NV, int LF>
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
    propagate_t<NV, LF>(seeds, X, Y, Z, a.buf0, a.buf1, sink);
  } else {
    const int* tab = herm_to_box_rt(L);
    auto sink = [Ri, ldr, tab](int h, int j, vd v) noexcept { simd::store(Ri + sz(tab[h]) * ldr + sz(j * W), v); };
    propagate_rt<NV>(L, seeds, X, Y, Z, a.buf0, a.buf1, sink);
  }
}

template <int LF>
void run_blocks(int L, std::size_t nw, const Args& a) noexcept {  // nw: lanes rounded up to W
  std::size_t i0 = 0;
  for (; i0 + kLanes <= nw; i0 += kLanes) block<kMaxNV, LF>(L, i0, a);
  const int rest = static_cast<int>((nw - i0) / sz(W));  // remaining vectors (< kMaxNV)
  if (rest == 0) return;
  [&]<int... V>(std::integer_sequence<int, V...>) {
    ((V + 1 == rest ? block<V + 1, LF>(L, i0, a) : void()), ...);
  }(std::make_integer_sequence<int, kMaxNV - 1>{});
}

}  // namespace

void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, double omega, const double* P, const double* rx,
                         const double* ry, const double* rz, double* R, std::size_t ldr, double* scratch) noexcept {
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

}  // namespace bite::md
