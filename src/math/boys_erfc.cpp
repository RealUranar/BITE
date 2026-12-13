// Short-range (erfc) Boys function; see boys_erfc.hpp for the method and accuracy.
#include "math/boys_erfc.hpp"

#include <cmath>
#include <cstring>

#include "integrals/simd_exp.hpp"
#include "math/boys.hpp"
#include "math/boys_simd.hpp"
#include "math/simd.hpp"

namespace bite::math {

namespace {

#include "math/boys_erfc_table.inc"

using simd::set1;
using simd::vd;
using simd::vmask;

constexpr int W = simd::width;
constexpr int kChunk = 16;  // lanes per Boys call
static_assert(kChunk % W == 0, "chunk must be a whole number of vectors");
constexpr int kMaxM = boys_max_m;
constexpr double kFracMax = 7.0 / 9.0;  // accept a difference while (1+r)/(1-r) < 8
constexpr double kTailMinT = 1.0;       // tails (B) only for T >= 1 (no overflow, see header)
constexpr double kErfcxSwitch = 12.0;
// (C) directly, without trying (B) and (A), when the integrand's log-variation on [sqrt u, 1],
// <= w (m + T) for all m <= mmax, is below 0.2 (u -> 1, e.g. |omega|^2 >> rho): 8 nodes are exact there.
constexpr double kDirectQuadrature = 0.2;   // table below, continued fraction above
constexpr double kSqrtPiOver2 = 0.88622692545275801365;
constexpr double kInvSqrtPi = 0.56418958354775628695;

// 8-point Gauss-Legendre on [0, 1]: nodes y_k = (1 + x_k)/2, weights w_k/2.
constexpr double kGlY[8] = {0.01985507175123188416, 0.10166676129318663020, 0.23723379504183550709,
                            0.40828267875217509753, 0.59171732124782490247, 0.76276620495816449291,
                            0.89833323870681336980, 0.98014492824876811584};
constexpr double kGlW[8] = {0.05061426814518812957, 0.11119051722668723527, 0.15685332293894364367,
                            0.18134189168918099149, 0.18134189168918099149, 0.15685332293894364367,
                            0.11119051722668723527, 0.05061426814518812957};

BITE_SIMD_INLINE vd exp_neg(vd x) noexcept { return kernel::exp_neg(x); }

// erfcx(x) = exp(x^2) erfc(x), x >= 0. A NaN x (from a NaN input, e.g. a NaN point of point_potential) gives NaN:
// min(c, x) returns c when the compare fails, so the table index stays in range (min(x, c) kept the NaN, and its
// index was garbage: an out-of-range gather and a crash), and the big branch below returns NaN for that lane.
// Identical to min(x, c) for every other x.
BITE_SIMD_INLINE vd erfcx(vd x) noexcept {
  const vd xt = simd::min(set1(kErfcxSwitch), x);
  const vd fi = simd::floor(xt * set1(1.0 / kErfcxH) + set1(0.5));
  const vd d = xt - fi * set1(kErfcxH);
  const simd::vi row = simd::to_int(fi) * simd::set1i(kErfcxTerms);
  vd v = simd::gather(kErfcxTable + (kErfcxTerms - 1), row);
  for (int k = kErfcxTerms - 2; k >= 0; --k) v = simd::fmadd(v, d, simd::gather(kErfcxTable + k, row));
  const vmask big = simd::mask_not(simd::lt(x, set1(kErfcxSwitch)));
  if (simd::any(big)) {
    const vd xc = simd::max(x, set1(kErfcxSwitch));
    vd f = xc;
    for (int n = 10; n >= 1; --n) f = xc + set1(0.5 * n) / f;
    v = simd::select(big, set1(kInvSqrtPi) / f, v);
  }
  return v;
}

// exp(-u T) with the exact product u T = p + lo (|lo| <= ulp(p)/2): exp(-p) (1 - lo).
BITE_SIMD_INLINE vd exp_neg_product(vd u, vd T) noexcept {
  const vd p = u * T;
  const vd lo = simd::fma_exact(u, T, set1(0.0) - p);
  return exp_neg(p) * (set1(1.0) - lo);
}

// (B) for one vector of W lanes: G rows (stride ld) and the mass fractions f (2 where invalid, T < 1).
void tails_vector(int mmax, vd T, vd u, vd w, double* G, double* fr, std::size_t ld) noexcept {
  const vmask tail_ok = simd::mask_not(simd::lt(T, set1(kTailMinT)));
  if (!simd::any(tail_ok)) {
    for (int m = 0; m <= mmax; ++m) {
      simd::store(G + m * ld, set1(0.0));
      simd::store(fr + m * ld, set1(2.0));
    }
    return;
  }
  const vd s = simd::sqrt(u);
  const vd eu = exp_neg_product(u, T);
  const vd Ts = simd::max(T, set1(kTailMinT));
  const vd rt = simd::sqrt(Ts);
  const vd pre = set1(kSqrtPiOver2) / rt;
  vd psi = pre * erfcx(s * rt);
  vd phi = pre * erfcx(rt);
  const vd h = set1(0.5) / Ts;
  const vd etau = exp_neg(Ts * w);
  vd sp = s;
  for (int m = 0; m <= mmax; ++m) {
    const vd q = etau * phi;
    const vd f = q / psi;
    simd::store(G + m * ld, eu * (psi - q));
    // invalid lanes and NaN -> 2 (never accepted)
    simd::store(fr + m * ld, simd::select(tail_ok & simd::lt(f, set1(2.0)), f, set1(2.0)));
    const vd c = set1(2.0 * m + 1.0);
    psi = (c * psi + sp) * h;
    phi = (c * phi + set1(1.0)) * h;
    sp = sp * u;
  }
}

// (C) for one vector: replaces G[m] where fr[m] >= kFracMax.
void quadrature_vector(int mmax, vd T, vd u, vd w, double* G, const double* fr, std::size_t ld) noexcept {
  vd acc[kMaxM + 1];
  for (int m = 0; m <= mmax; ++m) acc[m] = set1(0.0);
  const vd s = simd::sqrt(u);
  const vd len = w / (set1(1.0) + s);  // 1 - sqrt(u) without cancellation
  for (int k = 0; k < 8; ++k) {
    const vd d = len * set1(kGlY[k]);
    const vd t = s + d;
    vd v = (set1(kGlW[k]) * len) * exp_neg(T * d * (t + s));
    const vd t2 = t * t;
    for (int m = 0; m <= mmax; ++m) {
      acc[m] = acc[m] + v;
      v = v * t2;
    }
  }
  const vd eu = exp_neg_product(u, T);
  for (int m = 0; m <= mmax; ++m) {
    const vmask use = simd::mask_not(simd::lt(simd::load(fr + m * ld), set1(kFracMax)));
    simd::store(G + m * ld, simd::select(use, eu * acc[m], simd::load(G + m * ld)));
  }
}

// Per chunk of lanes: (B) first (cheap, no Boys function); (A) only for the lanes where (B) is not accepted
// at every order, with their Boys values computed in one compacted batch; (C) for vectors that still have an
// order without an accepted difference. Every choice depends on the lane's own values only, so a lane gives
// the same bits whatever its neighbours are (boys_erfc == one lane of boys_erfc_batch).
template <bool Fixed>
void erfc_batch(int mmax, const double* T, const double* u, const double* w, double u0, double w0,
                 std::size_t n, double* G, std::size_t ldg) noexcept {
  alignas(64) double Ta[kChunk], ua[kChunk], wa[kChunk];
  alignas(64) double Gl[(kMaxM + 1) * kChunk], fr[(kMaxM + 1) * kChunk];
  alignas(64) double arg[2 * kChunk];
  alignas(64) double F[(kMaxM + 1) * 2 * kChunk];
  int idx[kChunk];
  bool cdir[kChunk];
  constexpr std::size_t ld = kChunk;
  for (std::size_t i0 = 0; i0 < n; i0 += kChunk) {
    const int r = static_cast<int>(n - i0 < static_cast<std::size_t>(kChunk) ? n - i0 : kChunk);
    const int rp = (r + W - 1) / W * W;
    for (int l = 0; l < rp; ++l) {  // padding lanes: T = 0, u = 0, w = 1 (branch A, exact)
      const bool ok = l < r;
      Ta[l] = ok ? T[i0 + static_cast<std::size_t>(l)] : 0.0;
      if constexpr (!Fixed) {
        ua[l] = ok ? u[i0 + static_cast<std::size_t>(l)] : 0.0;
        wa[l] = ok ? w[i0 + static_cast<std::size_t>(l)] : 1.0;
      }
    }
    for (int l = 0; l < rp; ++l)
      cdir[l] = l < r && (Fixed ? w0 : wa[l]) * (Ta[l] + mmax + 1.0) < kDirectQuadrature;
    // (B)
    for (int j = 0; j < rp; j += W) {
      bool all_direct = true;
      for (int l = j; l < j + W; ++l) all_direct = all_direct && (cdir[l] || l >= r);
      if (!all_direct)
        tails_vector(mmax, simd::load(Ta + j), Fixed ? set1(u0) : simd::load(ua + j),
                     Fixed ? set1(w0) : simd::load(wa + j), Gl + j, fr + j, ld);
      for (int l = j; l < j + W; ++l)
        if (all_direct || cdir[l])
          for (int m = 0; m <= mmax; ++m) fr[m * ld + l] = 2.0;
    }
    // lanes that need (A)
    int na = 0;
    for (int l = 0; l < r; ++l) {  // padding lanes are never needed
      if (cdir[l]) continue;
      bool need = false;
      for (int m = 0; m <= mmax && !need; ++m) need = !(fr[m * ld + l] < kFracMax);
      if (need) idx[na++] = l;
    }
    if (na > 0) {
      const int nap = (na + W - 1) / W * W;
      for (int i = 0; i < nap; ++i) {
        const int l = i < na ? idx[i] : -1;
        arg[i] = l >= 0 ? Ta[l] : 0.0;
        arg[nap + i] = l >= 0 ? (Fixed ? u0 : ua[l]) * Ta[l] : 0.0;
      }
      const std::size_t ldf = static_cast<std::size_t>(2 * nap);
      boys_batch_simd_exact(mmax, arg, ldf, F, ldf);
      for (int i = 0; i < na; ++i) {  // (A), per lane: the smaller accepted fraction wins (ties: B)
        const int l = idx[i];
        const double ul = Fixed ? u0 : ua[l];
        double p = std::sqrt(ul);
        for (int m = 0; m <= mmax; ++m) {
          const double f1 = F[static_cast<std::size_t>(m) * ldf + static_cast<std::size_t>(i)];
          const double t2 = p * F[static_cast<std::size_t>(m) * ldf + static_cast<std::size_t>(nap + i)];
          const double ra = t2 / f1;
          if (ra < kFracMax && ra < fr[m * ld + l]) {
            Gl[m * ld + l] = f1 - t2;
            fr[m * ld + l] = ra;
          }
          p = p * ul;
        }
      }
    }
    // (C)
    for (int j = 0; j < rp; j += W) {
      bool needC = false;
      for (int l = j; l < j + W && l < r && !needC; ++l)
        for (int m = 0; m <= mmax && !needC; ++m) needC = !(fr[m * ld + l] < kFracMax);
      if (needC)
        quadrature_vector(mmax, simd::load(Ta + j), Fixed ? set1(u0) : simd::load(ua + j),
                          Fixed ? set1(w0) : simd::load(wa + j), Gl + j, fr + j, ld);
    }
    for (int m = 0; m <= mmax; ++m)
      std::memcpy(G + static_cast<std::size_t>(m) * ldg + i0, Gl + m * ld, static_cast<std::size_t>(r) * sizeof(double));
  }
}

}  // namespace

void boys_erfc_batch(int mmax, const double* T, const double* u, const double* w, std::size_t n, double* G,
                     std::size_t ldg) noexcept {
  erfc_batch<false>(mmax, T, u, w, 0.0, 0.0, n, G, ldg);
}

void boys_erfc_batch_fixed(int mmax, const double* T, double u, double w, std::size_t n, double* G,
                           std::size_t ldg) noexcept {
  erfc_batch<true>(mmax, T, nullptr, nullptr, u, w, n, G, ldg);
}

void boys_erfc(int mmax, double T, double u, double w, double* G) noexcept {
  boys_erfc_batch(mmax, &T, &u, &w, 1, G, 1);
}

}  // namespace bite::math
