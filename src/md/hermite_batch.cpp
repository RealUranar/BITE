// Batched Hermite Coulomb integrals; see hermite_batch.hpp for the contract.
#include "md/hermite_batch.hpp"

#include <cmath>
#include <cstring>
#include <type_traits>

#include "math/boys.hpp"
#include "math/boys_erfc.hpp"
#include "math/boys_simd.hpp"
#include "math/simd.hpp"

namespace gtoint::md {

namespace {

using simd::set1;
using simd::vd;

constexpr int W = simd::width;
constexpr int kLanes = hermite_batch_lanes;
static_assert(kLanes % W == 0, "block must be a whole number of vectors");
constexpr int kMaxNV = kLanes / W;
constexpr int kMaxM = math::boys_max_m;

inline std::size_t sz(int v) noexcept { return static_cast<std::size_t>(v); }

// Per-block lane inputs (padding lanes: alpha = valid, PC = 0, w = 0).
struct BlockIn {
  double alpha[kLanes];
  double x[kLanes], y[kLanes], z[kLanes];
};

// seeds[n*CH + lane], n = 0..L: the scalar hermite_r_seeds, operation for operation.
template <int NV>
void block_seeds(int L, const BlockIn& in, double omega, double* seeds) noexcept {
  constexpr int CH = NV * W;
  vd R2[NV], al[NV];
  for (int j = 0; j < NV; ++j) {
    const vd x = simd::load(in.x + j * W), y = simd::load(in.y + j * W), z = simd::load(in.z + j * W);
    R2[j] = x * x + y * y + z * z;
    al[j] = simd::load(in.alpha + j * W);
  }
  double T[CH];
  double F[(kMaxM + 1) * CH];
  auto add = [&](const vd* a, const vd* scale, bool overwrite) noexcept {
    for (int j = 0; j < NV; ++j) simd::store(T + j * W, a[j] * R2[j]);
    math::boys_batch_simd_exact(L, T, CH, F, CH);
    for (int j = 0; j < NV; ++j) {
      vd f = scale[j];
      const vd m2a = set1(-2.0) * a[j];
      for (int n = 0; n <= L; ++n) {
        double* s = seeds + n * CH + j * W;
        const vd v = f * simd::load(F + n * CH + j * W);
        simd::store(s, overwrite ? v : simd::load(s) + v);
        f = f * m2a;
      }
    }
  };
  vd one[NV];
  for (int j = 0; j < NV; ++j) one[j] = set1(1.0);
  if (omega == 0.0) {
    add(al, one, true);
    return;
  }
  const double w2 = omega * omega;
  if (omega < 0.0) {  // erfc: direct short-range Boys function, lane for lane as hermite_r_seeds
    double U[CH], Wc[CH];
    for (int j = 0; j < NV; ++j) {
      simd::store(T + j * W, al[j] * R2[j]);
      simd::store(U + j * W, set1(w2) / (al[j] + set1(w2)));
      simd::store(Wc + j * W, al[j] / (al[j] + set1(w2)));
    }
    math::boys_erfc_batch(L, T, U, Wc, CH, F, CH);
    for (int j = 0; j < NV; ++j) {
      vd f = set1(1.0);
      const vd m2a = set1(-2.0) * al[j];
      for (int n = 0; n <= L; ++n) {
        simd::store(seeds + n * CH + j * W, f * simd::load(F + n * CH + j * W));
        f = f * m2a;
      }
    }
    return;
  }
  vd theta[NV], alpha_s[NV];
  for (int j = 0; j < NV; ++j) {
    const vd theta2 = set1(w2) / (al[j] + set1(w2));
    theta[j] = simd::sqrt(theta2);
    alpha_s[j] = al[j] * theta2;
  }
  add(alpha_s, theta, true);
}

// One level N >= 1 of a recursion stage: out(h, j, value) for all entries of level N.
// src holds the previous stage (levels <= N-1) as [h][CH lanes]. Per lane this is exactly
// hermite_r_from_seeds: val = X*src[t-1] (+ (t-1)*src[t-2]), likewise for u (Y) and v (Z).
template <int NV, class Out>
GTOINT_SIMD_INLINE void level(int N, const double* src, const vd* X, const vd* Y, const vd* Z, Out& out) noexcept {
  constexpr int CH = NV * W;
  const double* A = src + sz(nherm(N - 2)) * CH;  // level N-1
  const double* B = src + sz(nherm(N - 3)) * CH;  // level N-2 (used only for N >= 2)
  const int oD = nherm(N - 1);                    // first entry of level N
  int k = 0;
  // t >= 2: entry k of level N <- entry k of levels N-1 and N-2, coefficient t-1 per run
  for (int t = N; t >= 2; --t) {
    const vd c = set1(static_cast<double>(t - 1));
    for (int e = 0; e <= N - t; ++e, ++k)
      for (int j = 0; j < NV; ++j)
        out(oD + k, j, X[j] * simd::load(A + k * CH + j * W) + c * simd::load(B + k * CH + j * W));
  }
  // t = 1
  for (; k < N * (N + 1) / 2; ++k)
    for (int j = 0; j < NV; ++j) out(oD + k, j, X[j] * simd::load(A + k * CH + j * W));
  // t = 0, u >= 1: entries (0, N-v, v), v = 0..N-1
  const double* Ay = A + sz((N - 1) * N / 2) * CH;                     // (0, N-1-v, v) of level N-1
  const double* By = B + sz(N >= 2 ? (N - 2) * (N - 1) / 2 : 0) * CH;  // (0, N-2-v, v) of level N-2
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
  // (0, 0, N)
  if (N >= 2) {
    const vd c = set1(static_cast<double>(N - 1));
    for (int j = 0; j < NV; ++j)
      out(oD + k, j, Z[j] * simd::load(Ay + (N - 1) * CH + j * W) + c * simd::load(By + (N - 2) * CH + j * W));
  } else {
    for (int j = 0; j < NV; ++j) out(oD + k, j, Z[j] * simd::load(Ay + (N - 1) * CH + j * W));
  }
}

// Full stage recursion for one block; the final stage (m = 0) goes to sink(h, j, value).
template <int NV, class Sink>
void block_propagate(int L, const double* seeds, const BlockIn& in, double* buf0, double* buf1, Sink& sink) noexcept {
  constexpr int CH = NV * W;
  vd X[NV], Y[NV], Z[NV];
  for (int j = 0; j < NV; ++j) {
    X[j] = simd::load(in.x + j * W);
    Y[j] = simd::load(in.y + j * W);
    Z[j] = simd::load(in.z + j * W);
  }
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

// Calls f(std::integral_constant<int, nv>) for 1 <= nv <= kMaxNV.
template <class Fn>
void with_nv(int nv, Fn&& f) {
  switch (nv) {
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 2: if constexpr (kMaxNV >= 2) f(std::integral_constant<int, 2>{}); break;
    case 3: if constexpr (kMaxNV >= 3) f(std::integral_constant<int, 3>{}); break;
    case 4: if constexpr (kMaxNV >= 4) f(std::integral_constant<int, 4>{}); break;
    case 5: if constexpr (kMaxNV >= 5) f(std::integral_constant<int, 5>{}); break;
    case 6: if constexpr (kMaxNV >= 6) f(std::integral_constant<int, 6>{}); break;
    case 7: if constexpr (kMaxNV >= 7) f(std::integral_constant<int, 7>{}); break;
    case 8: if constexpr (kMaxNV >= 8) f(std::integral_constant<int, 8>{}); break;
    default: break;
  }
}

// Shared block loop of the storing variants. fill(in, i0, r) fills lanes 0..r-1 (and pads).
template <class Fill>
void batch_store(int L, std::size_t n, double omega, double* R, std::size_t ldr, double* scratch, Fill&& fill) noexcept {
  double* buf0 = scratch;
  double* buf1 = scratch + sz(nherm(L)) * kLanes;
  for (std::size_t i0 = 0; i0 < n; i0 += kLanes) {
    const int r = static_cast<int>(n - i0 < static_cast<std::size_t>(kLanes) ? n - i0 : kLanes);
    BlockIn in;
    fill(in, i0, r);
    with_nv((r + W - 1) / W, [&](auto ic) noexcept {
      constexpr int NV = decltype(ic)::value;
      double seeds[(kMaxM + 1) * NV * W];
      block_seeds<NV>(L, in, omega, seeds);
      const bool full = (r == NV * W);
      auto sink = [&](int h, int j, vd v) noexcept {
        double* p = R + sz(h) * ldr + i0 + sz(j * W);
        if (full) {
          simd::store(p, v);
        } else {
          for (int l = 0; l < W; ++l)
            if (j * W + l < r) p[l] = simd::lane(v, l);
        }
      };
      block_propagate<NV>(L, seeds, in, buf0, buf1, sink);
    });
  }
}

}  // namespace

void hermite_r_batch(int L, std::size_t n, const double* alpha, const double* PCx, const double* PCy,
                     const double* PCz, double omega, double* R, std::size_t ldr, double* scratch) noexcept {
  batch_store(L, n, omega, R, ldr, scratch, [&](BlockIn& in, std::size_t i0, int r) noexcept {
    for (int l = 0; l < kLanes; ++l) {
      const bool ok = l < r;
      in.alpha[l] = ok ? alpha[i0 + sz(l)] : 1.0;
      in.x[l] = ok ? PCx[i0 + sz(l)] : 0.0;
      in.y[l] = ok ? PCy[i0 + sz(l)] : 0.0;
      in.z[l] = ok ? PCz[i0 + sz(l)] : 0.0;
    }
  });
}

void hermite_r_batch_common_alpha(int L, std::size_t n, double alpha, const double* PCx, const double* PCy,
                                  const double* PCz, double omega, double* R, std::size_t ldr,
                                  double* scratch) noexcept {
  batch_store(L, n, omega, R, ldr, scratch, [&](BlockIn& in, std::size_t i0, int r) noexcept {
    for (int l = 0; l < kLanes; ++l) {
      const bool ok = l < r;
      in.alpha[l] = alpha;
      in.x[l] = ok ? PCx[i0 + sz(l)] : 0.0;
      in.y[l] = ok ? PCy[i0 + sz(l)] : 0.0;
      in.z[l] = ok ? PCz[i0 + sz(l)] : 0.0;
    }
  });
}

void hermite_r_batch_sum(int L, double alpha, const double* P, std::size_t n, const double* Cx, const double* Cy,
                         const double* Cz, const double* w, double omega, double* Rsum, double* scratch) noexcept {
  const int nh = nherm(L);
  double* buf0 = scratch;
  double* buf1 = scratch + sz(nh) * kLanes;
  double* acc = scratch + 2 * sz(nh) * kLanes;  // acc[h*kLanes + lane]
  std::memset(acc, 0, sz(nh) * kLanes * sizeof(double));
  for (std::size_t i0 = 0; i0 < n; i0 += kLanes) {
    const int r = static_cast<int>(n - i0 < static_cast<std::size_t>(kLanes) ? n - i0 : kLanes);
    BlockIn in;
    double wl[kLanes];
    for (int l = 0; l < kLanes; ++l) {
      const bool ok = l < r;
      const std::size_t i = i0 + sz(ok ? l : 0);
      in.alpha[l] = alpha;
      in.x[l] = ok ? P[0] - Cx[i] : 0.0;
      in.y[l] = ok ? P[1] - Cy[i] : 0.0;
      in.z[l] = ok ? P[2] - Cz[i] : 0.0;
      wl[l] = ok ? w[i] : 0.0;
    }
    with_nv((r + W - 1) / W, [&](auto ic) noexcept {
      constexpr int NV = decltype(ic)::value;
      double seeds[(kMaxM + 1) * NV * W];
      block_seeds<NV>(L, in, omega, seeds);
      vd wv[NV];
      for (int j = 0; j < NV; ++j) wv[j] = simd::load(wl + j * W);
      auto sink = [&](int h, int j, vd v) noexcept {
        double* a = acc + sz(h) * kLanes + sz(j * W);
        simd::store(a, simd::fmadd(wv[j], v, simd::load(a)));
      };
      block_propagate<NV>(L, seeds, in, buf0, buf1, sink);
    });
  }
  for (int h = 0; h < nh; ++h) {
    const double* a = acc + sz(h) * kLanes;
    double s = 0.0;
    for (int l = 0; l < kLanes; ++l) s += a[l];
    Rsum[h] = s;
  }
}

}  // namespace gtoint::md
