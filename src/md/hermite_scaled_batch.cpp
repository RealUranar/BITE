// Batched, prescaled Hermite Coulomb integrals; see hermite_scaled_batch.hpp for the contract.
// The stage recursion is that of md/hermite_batch.cpp (hermite_r_from_seeds per lane). Blocks hold NV
// vectors of W lanes: 8 lanes normally, as few vectors as needed for the last block. Every vector
// operation is lane-wise, so a lane's result does not depend on the block it is computed in.
#include "md/hermite_scaled_batch.hpp"

#include <cstdint>
#include <cstring>
#include <utility>

#include "math/boys.hpp"
#include "math/boys_simd.hpp"
#include "math/simd.hpp"

namespace bite::md {

namespace {

using simd::set1;
using simd::vd;

constexpr int W = simd::width;
constexpr int kLanes = 8;  // lanes of a full block
constexpr int kMaxNV = kLanes / W;
static_assert(kLanes % W == 0);
constexpr int kMaxFixedL = 8;  // L <= kMaxFixedL: fully unrolled recursion

inline std::size_t sz(int v) noexcept { return static_cast<std::size_t>(v); }

// One level N >= 1 of a recursion stage (see md/hermite_batch.cpp): out(h, j, value) for all
// entries of level N; src holds the previous stage (levels <= N-1) as [h][CH lanes], CH = NV*W.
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

// Compile-time variant of level() (all loop bounds constant: fully unrolled straight-line code).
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
  const double *alpha, *PCx, *PCy, *PCz, *scale, *F;
  const std::int64_t* inv;  // nullptr: F[m*ldf + lane]; else the Boys values of lane i are F[m*ldf + inv[i]]
  double* R;
  std::size_t ldr;
  double *buf0, *buf1;
  int m0;  // Boys order of seed 0 (F holds the orders m0..m0+L)
};

// One block of NV vectors starting at lane i0. LF = compile-time L (or -1: runtime L).
template <int NV, int LF>
void block(int L, std::size_t i0, const Args& a) noexcept {
  constexpr int CH = NV * W;
  constexpr int LS = LF >= 0 ? LF : 40;
  double seeds[(LS + 1) * CH];
  vd X[NV], Y[NV], Z[NV];
  for (int j = 0; j < NV; ++j) {
    const std::size_t i = i0 + sz(j * W);
    X[j] = simd::load(a.PCx + i);
    Y[j] = simd::load(a.PCy + i);
    Z[j] = simd::load(a.PCz + i);
    vd f = simd::load(a.scale + i);
    const vd m2a = set1(-2.0) * simd::load(a.alpha + i);
    for (int m = 0; m < a.m0; ++m) f = f * m2a;  // scale (-2 alpha)^m0, the same product sequence as seed m0
    if (a.inv) {
      simd::vi iv;
      std::memcpy(&iv, a.inv + i, sizeof iv);
      for (int m = 0; m <= (LF >= 0 ? LF : L); ++m) {
        simd::store(seeds + m * CH + j * W, f * simd::gather(a.F + sz(m) * a.ldf, iv));
        f = f * m2a;
      }
    } else {
      for (int m = 0; m <= (LF >= 0 ? LF : L); ++m) {
        simd::store(seeds + m * CH + j * W, f * simd::load(a.F + sz(m) * a.ldf + i));
        f = f * m2a;
      }
    }
  }
  double* Ri = a.R + i0;
  const std::size_t ldr = a.ldr;
  auto sink = [Ri, ldr](int h, int j, vd v) noexcept { simd::store(Ri + sz(h) * ldr + sz(j * W), v); };
  if constexpr (LF >= 0)
    propagate_t<NV, LF>(seeds, X, Y, Z, a.buf0, a.buf1, sink);
  else
    propagate_rt<NV>(L, seeds, X, Y, Z, a.buf0, a.buf1, sink);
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

// Boys values of the lanes i < nw as math::boys_batch_simd(L, T, nw, F, np); returns nullptr. If more than one
// group of the batch (kBoysGroup lanes, the vectors boys_batch_simd handles together) mixes grid lanes (T < T_sw)
// and large-T lanes, the lanes are evaluated grid first (large-T lanes in reverse order) instead (Tp, Fp, inv in `extra`: (L + 3) * np doubles):
// the value of lane i is then Fp[m*np + inv[i]] (returned: inv; Fp = extra + np). Every lane's value is the same
// as in natural order.
constexpr std::size_t kBoysGroup = 16;
// orders m0..m0+L into rows 0..L
inline void boys_rows(int m0, int L, const double* T, std::size_t n, double* F, std::size_t ldf) noexcept {
  if (m0 == 0)
    math::boys_batch_simd(L, T, n, F, ldf);
  else
    math::boys_batch_simd_range(m0, m0 + L, T, n, F, ldf);
}
const std::int64_t* boys_partitioned(int m0, int L, const double* T, std::size_t nw, double* F, std::size_t np,
                                     double* extra) noexcept {
  const double tsw = math::boys_switch_T(m0 + L);
  double* Tp = extra;
  double* Fp = Tp + np;
  auto* inv = reinterpret_cast<std::int64_t*>(Fp + sz(L + 1) * np);
  // one pass: grid lanes from the front, large-T lanes from the back; count the groups that mix the branches
  std::size_t a = 0, b = nw, mixed = 0;
  for (std::size_t i0 = 0; i0 < nw; i0 += kBoysGroup) {
    const std::size_t i1 = i0 + kBoysGroup < nw ? i0 + kBoysGroup : nw, a0 = a;
    for (std::size_t i = i0; i < i1; ++i) {
      const bool g = T[i] < tsw;
      const std::size_t p = g ? a : b - 1;
      Tp[p] = T[i];
      inv[i] = static_cast<std::int64_t>(p);
      a += g ? 1 : 0;
      b -= g ? 0 : 1;
    }
    mixed += (a != a0 && a - a0 != i1 - i0) ? 1 : 0;
  }
  if (mixed < 2) {
    boys_rows(m0, L, T, nw, F, np);
    return nullptr;
  }
  boys_rows(m0, L, Tp, nw, Fp, np);
  return inv;
}

void r_batch_scaled(int L, int m0, std::size_t n, const double* alpha, const double* PCx, const double* PCy,
                    const double* PCz, const double* scale, double* R, std::size_t ldr, double* scratch,
                    bool sorted) noexcept {
  if (n == 0) return;
  const std::size_t np = hermite_lanes_padded(n);
  const std::size_t nw = (n + sz(W) - 1) / sz(W) * sz(W);
  double* T = scratch;
  double* F = T + np;
  Args a{np, alpha, PCx, PCy, PCz, scale, F, nullptr, R, ldr, F + sz(L + 1) * np, F + sz(L + 1) * np + sz(nherm(L)) * kLanes, m0};
  for (std::size_t i = 0; i < nw; i += sz(W)) {
    const vd x = simd::load(PCx + i), y = simd::load(PCy + i), z = simd::load(PCz + i);
    simd::store(T + i, simd::load(alpha + i) * (x * x + y * y + z * z));
  }
  if (sorted) {
    double* extra = F + sz(L + 1) * np + 2 * kLanes * sz(nherm(L));
    a.inv = boys_partitioned(m0, L, T, nw, F, np, extra);
    if (a.inv) a.F = extra + np;
  } else
    boys_rows(m0, L, T, nw, F, np);
  if (L <= kMaxFixedL) {
    [&]<int... K>(std::integer_sequence<int, K...>) {
      ((K == L ? run_blocks<K>(L, nw, a) : void()), ...);
    }(std::make_integer_sequence<int, kMaxFixedL + 1>{});
    return;
  }
  run_blocks<-1>(L, nw, a);
}

}  // namespace

void hermite_r_batch_scaled(int L, std::size_t n, const double* alpha, const double* PCx, const double* PCy,
                            const double* PCz, const double* scale, double* R, std::size_t ldr,
                            double* scratch) noexcept {
  r_batch_scaled(L, 0, n, alpha, PCx, PCy, PCz, scale, R, ldr, scratch, false);
}

void hermite_r_batch_scaled_sorted(int L, std::size_t n, const double* alpha, const double* PCx, const double* PCy,
                                   const double* PCz, const double* scale, double* R, std::size_t ldr,
                                   double* scratch) noexcept {
  r_batch_scaled(L, 0, n, alpha, PCx, PCy, PCz, scale, R, ldr, scratch, true);
}

void hermite_r_batch_scaled_sorted_m0(int L, int m0, std::size_t n, const double* alpha, const double* PCx,
                                      const double* PCy, const double* PCz, const double* scale, double* R,
                                      std::size_t ldr, double* scratch) noexcept {
  r_batch_scaled(L, m0, n, alpha, PCx, PCy, PCz, scale, R, ldr, scratch, true);
}

}  // namespace bite::md
