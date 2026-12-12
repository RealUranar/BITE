// Semi-local ECP integrals over cartesian primitives. Method (see bite/ecp.hpp):
//
// Spherical coordinates about the ECP centre C: r = C + r u. For a Gaussian exp(-a |r - P|^2) with P' = P - C,
// d = |P'| and w = 1 - u.n (n = P'/d):
//     |r u - P'|^2 = (r - d)^2 + 2 d r w,
// so  exp(-a |r - P|^2) = exp(-a (r - d)^2) exp(-x w),  x = 2 a d r.
// Angular integrals are done in a frame (e1, e2, n): u = X e1 + Y e2 + (1 - w) n with X = s cos(phi),
// Y = s sin(phi), s^2 = w (2 - w), and the vector r u - P' = r X e1 + r Y e2 + ((r - d) - r w) n is formed from
// these small pieces directly: cartesian polynomials of the function are evaluated WITHOUT expanding them about C
// (that expansion cancels catastrophically for tight, high-l functions away from C).
// After the phi integration (trapezoid rule with D+1 points, exact for the trigonometric degree D of the
// polynomial factors) the integrand is exp(-x w) g(w) with g a polynomial of degree <= D in w on [0, 2]:
//   x >= D + 25: Gauss-Laguerre with D/2+1 points (exact on [0, inf); the part beyond w = 2 is below e^-17 of the
//                integral for any polynomial of degree D),
//   else:        64-point Gauss-Legendre on [0, 2] (relative error <= 4e-14 for x <= 50, degrees <= 23).
//
// Semi-local channel l: <a| sum_m |lm> U <lm| b> = int r^2 U(r) sum_m Pa_cm(r) Pb_cm(r) dr with the projections
//   Pa_cm(r) = int Y_lm(u) chi_a(C + r u) dOmega   (D = l_a + l),
// local part: int r^2 U_L(r) int chi_a chi_b dOmega dr with the product Gaussian (exponent q = a + b, centre Q)
// in the angular integral (D = l_a + l_b). The factors exp(-a (r - d)^2) go into the radial envelope (radial()).
#include "integrals/ecp_kernel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "integrals/kernels.hpp"
#include "integrals/simd_exp.hpp"
#include "math/simd.hpp"

namespace bite::ecpk {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxDeg = 2 * kMaxShellL;  // trigonometric / polynomial degree of the local part, la = lb = 11
constexpr int kRadLevels = 6;            // radial rules of 32 .. 1024 points
constexpr int kNw = 64;                  // most Gauss-Legendre points in w (x < D + 25)
// Convergence of the radial rules (RELATIVE + ABSOLUTE): two successive rules must agree to
//     kRadTol * (largest sum of absolute contributions)  +  kAbsTol / max|c_a c_b|
// where c_a c_b runs over the internal coefficient products of the primitive pair, so that kAbsTol is an absolute
// error in the final (normalised) matrix element per primitive pair and radial function. The absolute part is what
// makes negligible integrals converge: their values (and the reference of the relative test) are rounding noise or
// denormal numbers, e.g. a tight function of one atom with a diffuse one on the ECP atom, exp(E0) ~ 1e-316.
// Rounding noise of the angular sums sits at a few 1e-15 of the relative scale. The test is only as good as the
// rules are smooth in the number of points: until I54 a node's offsets r - r0 (envelope) and r - d (projections) were
// formed by cancellation, so every rule carried rounding noise of eps r sqrt(2 p) of the absolute contributions
// (above kRadTol for tight functions a few bohr from C) and two noisy rules could agree within kRadTol by chance
// (measured, AKL007 2026-12-11, 600 random cases of the p52 families against fixed 4096-point rules of the same
// evaluation: 1144 accepted integrals with errors of 1 to 100 times the tolerance, all below the rounding floor
// kRadRound). They are now formed without cancellation (Node): none of those integrals has an error above the
// tolerance, 104 lie between 0.1 and 1 times it (formerly 3945).
constexpr double kRadTol = 1e-13;
constexpr double kAbsTol = 1e-15;
// Rounding floor of a radial rule (used only at the last, 1024-point level of a single term, when kRadTol fails): a
// node r carries the rounding error eps r, which the integrand amplifies by its logarithmic derivative: 2 p |r - r0|
// for the envelope, about M sqrt(2 p) for the polynomial of degree M in (r - d) (|r - d| ~ 1/sqrt(2 p) where the
// envelope lives). Hence the floor, relative to the largest absolute contribution,
//     kRadRound * eps * (sum_i w_i |f_i| r_i (2 p |r_i - r0| + M sqrt(2 p))) / (sum_i w_i |f_i|).
// It exceeds kRadTol for a tight function far from the ECP centre (p >~ 1e6 at a few bohr): e.g. p = 2e7 at 4 bohr
// leaves changes of 1e-13 to 1.3e-12 between successive rules, however many points. Measured (AKL007, 2026-12-11;
// 2460 changes 256 -> 512 and 512 -> 1024 points; s to f functions, exponents 1e4 to 1e9 at 1.5 to 20 bohr): every
// change is <= 0.125 of eps times the weighted condition number, so kRadRound = 0.5 leaves a factor 4. Both of the
// last two changes must lie below the floor: a rule that is still converging (truncation error) leaves a large first
// change, and once that is below the floor the 1024-point value is far more accurate than the floor.
// Since I54 the offsets of the nodes are formed without cancellation (Node), and the error of a node is about
// eps (|mid - r0| + |r - r0|) instead of eps r: the floor above (still with eps r) is an upper bound, and no case of
// the I52 property test (192 cases) or of 3000 random cases (p52 families A to C, which threw 628 times before I52)
// needs it any more: all converge by kRadTol. Kept as a safety net.
constexpr double kRadRound = 0.5;

void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(static_cast<std::size_t>(n), 0.0);
  w.assign(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), pp = 1.0;
    for (int it = 0; it < 100; ++it) {
      double p0 = 1.0, p1 = 0.0;
      for (int k = 1; k <= n; ++k) {
        const double p2 = p1;
        p1 = p0;
        p0 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p2) / k;
      }
      pp = n * (z * p0 - p1) / (z * z - 1.0);
      const double dz = p0 / pp;
      z -= dz;
      if (std::abs(dz) < 1e-15) break;
    }
    double p0 = 1.0, p1 = 0.0;  // derivative at the final node for the weight
    for (int k = 1; k <= n; ++k) {
      const double p2 = p1;
      p1 = p0;
      p0 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p2) / k;
    }
    pp = n * (z * p0 - p1) / (z * z - 1.0);
    const double wt = 2.0 / ((1.0 - z * z) * pp * pp);
    x[static_cast<std::size_t>(i)] = -z;
    x[static_cast<std::size_t>(n - 1 - i)] = z;
    w[static_cast<std::size_t>(i)] = wt;
    w[static_cast<std::size_t>(n - 1 - i)] = wt;
  }
}

// Gauss-Laguerre (weight e^-t on [0, inf)), Newton iteration as in Numerical Recipes' gaulag.
void gauss_laguerre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(static_cast<std::size_t>(n), 0.0);
  w.assign(static_cast<std::size_t>(n), 0.0);
  double z = 0.0;
  for (int i = 0; i < n; ++i) {
    if (i == 0) z = 3.0 / (1.0 + 2.4 * n);
    else if (i == 1) z += 15.0 / (1.0 + 2.5 * n);
    else {
      const double ai = i - 1;
      z += (1.0 + 2.55 * ai) / (1.9 * ai) * (z - x[static_cast<std::size_t>(i - 2)]);
    }
    double p1 = 1.0, p2 = 0.0, pp = 1.0;
    for (int it = 0; it < 100; ++it) {
      p1 = 1.0;
      p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0 - z) * p2 - (j - 1.0) * p3) / j;
      }
      pp = (n * p1 - n * p2) / z;
      const double dz = p1 / pp;
      z -= dz;
      if (std::abs(dz) <= 1e-15 * z) break;
    }
    p1 = 1.0;
    p2 = 0.0;
    for (int j = 1; j <= n; ++j) {
      const double p3 = p2;
      p2 = p1;
      p1 = ((2.0 * j - 1.0 - z) * p2 - (j - 1.0) * p3) / j;
    }
    pp = (n * p1 - n * p2) / z;
    x[static_cast<std::size_t>(i)] = z;
    w[static_cast<std::size_t>(i)] = -1.0 / (pp * n * p2);
  }
}

struct Tables {
  std::vector<double> rx[kRadLevels], rw[kRadLevels];  // radial Gauss-Legendre, 32 << k points on [-1, 1]
  std::vector<double> wx[kNw + 1], ww[kNw + 1];        // n-point Gauss-Legendre on [0, 2]
  std::vector<double> lx[kMaxDeg / 2 + 2], lw[kMaxDeg / 2 + 2];  // Gauss-Laguerre, n points
  std::vector<double> cph[kMaxDeg + 2], sph[kMaxDeg + 2];        // cos, sin of 2 pi j / n
  Tables() {
    for (int k = 0; k < kRadLevels; ++k) gauss_legendre(32 << k, rx[k], rw[k]);
    for (int n = 1; n <= kNw; ++n) {
      gauss_legendre(n, wx[n], ww[n]);
      for (double& v : wx[n]) v += 1.0;
    }
    for (int n = 1; n <= kMaxDeg / 2 + 1; ++n) gauss_laguerre(n, lx[n], lw[n]);
    for (int n = 1; n <= kMaxDeg + 1; ++n)
      for (int j = 0; j < n; ++j) {
        cph[n].push_back(std::cos(2.0 * kPi * j / n));
        sph[n].push_back(std::sin(2.0 * kPi * j / n));
      }
  }
};

const Tables& tables() {
  static const Tables t;
  return t;
}

struct YlmNorms {  // sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!), times sqrt(2) for m > 0
  double v[kMaxDeg + 1][kMaxDeg + 1] = {};
  YlmNorms() {
    for (int l = 0; l <= kMaxDeg; ++l)
      for (int m = 0; m <= l; ++m) {
        double rr = (2.0 * l + 1.0) / (4.0 * kPi);
        for (int k = l - m + 1; k <= l + m; ++k) rr /= k;
        v[l][m] = m == 0 ? std::sqrt(rr) : std::sqrt(2.0) * std::sqrt(rr);
      }
  }
};

template <class T>
BITE_SIMD_INLINE T splat(double v) noexcept {
  if constexpr (std::is_same_v<T, double>) return v;
  else return simd::set1(v);
}

// real_ylm (declared in ecp_kernel.hpp) for T = double or simd::vd: the same operations in every lane.
template <class T>
void real_ylm_t(int L, T x, T y, T z, T* out) {
  static const YlmNorms N;
  T cm[kMaxDeg + 1], sm[kMaxDeg + 1];
  cm[0] = splat<T>(1.0);
  sm[0] = splat<T>(0.0);
  for (int m = 0; m < L; ++m) {
    cm[m + 1] = x * cm[m] - y * sm[m];
    sm[m + 1] = x * sm[m] + y * cm[m];
  }
  double qmm = 1.0;  // (2m-1)!!
  for (int m = 0; m <= L; ++m) {
    if (m > 0) qmm *= 2.0 * m - 1.0;
    T q2 = splat<T>(0.0), q1 = splat<T>(0.0);
    for (int l = m; l <= L; ++l) {
      T q;
      if (l == m) q = splat<T>(qmm);
      else if (l == m + 1) q = splat<T>(2.0 * m + 1.0) * z * splat<T>(qmm);
      else q = (splat<T>(2.0 * l - 1.0) * z * q1 - splat<T>(l + m - 1.0) * q2) / splat<T>(static_cast<double>(l - m));
      q2 = q1;
      q1 = q;
      const T nq = splat<T>(N.v[l][m]) * q;
      const std::size_t c = static_cast<std::size_t>(l * l + l);
      if (m == 0) {
        out[c] = nq;
      } else {
        out[c + static_cast<std::size_t>(m)] = nq * cm[m];
        out[c - static_cast<std::size_t>(m)] = nq * sm[m];
      }
    }
  }
}

double norm3(const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// Orthonormal frame (e1, e2, n) with n = v/|v| (or z for v = 0).
struct Frame {
  double e1[3], e2[3], n[3];
  void set(const double* v, double d) {
    if (d > 0.0)
      for (int k = 0; k < 3; ++k) n[k] = v[k] / d;
    else {
      n[0] = n[1] = 0.0;
      n[2] = 1.0;
    }
    double t[3] = {0.0, 0.0, 0.0};
    t[std::abs(n[2]) < 0.9 ? 2 : 0] = 1.0;
    e1[0] = t[1] * n[2] - t[2] * n[1];
    e1[1] = t[2] * n[0] - t[0] * n[2];
    e1[2] = t[0] * n[1] - t[1] * n[0];
    const double s = norm3(e1);
    for (int k = 0; k < 3; ++k) e1[k] /= s;
    e2[0] = n[1] * e1[2] - n[2] * e1[1];
    e2[1] = n[2] * e1[0] - n[0] * e1[2];
    e2[2] = n[0] * e1[1] - n[1] * e1[0];
  }
};

// Points (X, Y, w) and weights of the rule for  int dOmega exp(-x w) h(u)  with h of degree <= D (see top).
struct SphereRule {
  std::vector<double> X, Y, W, wt;
  void build(int D, double x) {
    const Tables& T = tables();
    const int np = D + 1;
    X.clear();
    Y.clear();
    W.clear();
    wt.clear();
    const double dphi = 2.0 * kPi / np;
    auto add = [&](double w, double weight) {
      const double s = std::sqrt(std::max(0.0, w * (2.0 - w)));
      for (int j = 0; j < np; ++j) {
        X.push_back(s * T.cph[np][static_cast<std::size_t>(j)]);
        Y.push_back(s * T.sph[np][static_cast<std::size_t>(j)]);
        W.push_back(w);
        wt.push_back(weight * dphi);
      }
    };
    if (x >= D + 25.0) {
      const int n = D / 2 + 1;
      for (int i = 0; i < n; ++i) add(T.lx[n][static_cast<std::size_t>(i)] / x, T.lw[n][static_cast<std::size_t>(i)] / x);
    } else {
      // exact for g; the extra 8 + 1.2 x points resolve exp(-x w) (measured: 6 + 0.75 x suffice for 5e-15)
      const int n = std::min(kNw, D / 2 + 1 + static_cast<int>(std::ceil(8.0 + 1.2 * x)));
      for (int i = 0; i < n; ++i) {
        const double w = T.wx[n][static_cast<std::size_t>(i)];
        add(w, T.ww[n][static_cast<std::size_t>(i)] * std::exp(-x * w));
      }
    }
  }
};

// Values of the cartesian monomials of degree l at v: out[c], cartesian order.
void monomials(int l, const double* v, double* out) {
  double px[kMaxShellL + 1], py[kMaxShellL + 1], pz[kMaxShellL + 1];
  px[0] = py[0] = pz[0] = 1.0;
  for (int i = 1; i <= l; ++i) {
    px[i] = px[i - 1] * v[0];
    py[i] = py[i - 1] * v[1];
    pz[i] = pz[i - 1] * v[2];
  }
  int c = 0;
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j) out[c++] = px[i] * py[j] * pz[l - i - j];
}

// Vectorize over angular components. Each lane keeps the original order of quadrature contributions.
template <bool cached_abs>
void add_angular_point(double f, const double* y, const double* ya, int n, double* out, double* abs_out) noexcept {
  const double fa = std::abs(f);
  int i = 0;
  if constexpr (simd::width > 1) {
    const auto weight = simd::set1(f), abs_weight = simd::set1(fa);
    for (; i + simd::width <= n; i += simd::width) {
      const auto x = weight * simd::load(y + i);
      const auto ax = cached_abs ? abs_weight * simd::load(ya + i)
                                 : simd::as_vd(simd::as_vi(x) & simd::set1i(0x7fffffffffffffffLL));
      simd::store(out + i, simd::load(out + i) + x);
      simd::store(abs_out + i, simd::load(abs_out + i) + ax);
    }
  }
  for (; i < n; ++i) {
    const double x = f * y[i];
    out[i] += x;
    abs_out[i] += cached_abs ? fa * ya[i] : std::abs(x);
  }
}

// One side of a semi-local channel: P[c*nm + m] = int Y_lm(u) poly_c(r u - P') exp(-x w) dOmega, and
// P[(nc + c)*nm + m] the same with the absolute value of every quadrature contribution (scale of the rounding
// error, also for projections that vanish by symmetry).
void project(int lsh, double d, const Frame& F, double r, double alpha, int l, SphereRule& rule, double* P) {
  const int nc = ncart(lsh), nm = 2 * l + 1;
  rule.build(lsh + l, 2.0 * alpha * d * r);
  std::fill(P, P + 2 * nc * nm, 0.0);
  double* Pabs = P + nc * nm;
  const double rho = r - d;
  double Y[kMaxLmax * kMaxLmax], mono[(kMaxShellL + 1) * (kMaxShellL + 2) / 2];
  for (std::size_t g = 0; g < rule.wt.size(); ++g) {
    const double X = rule.X[g], Yv = rule.Y[g], w = rule.W[g], z = rho - r * w;
    double u[3], v[3];
    for (int k = 0; k < 3; ++k) {
      u[k] = X * F.e1[k] + Yv * F.e2[k] + (1.0 - w) * F.n[k];
      v[k] = r * X * F.e1[k] + r * Yv * F.e2[k] + z * F.n[k];
    }
    real_ylm(l, u[0], u[1], u[2], Y);
    monomials(lsh, v, mono);
    const double* y = Y + l * l;
    for (int c = 0; c < nc; ++c) {
      const double f = rule.wt[g] * mono[c];
      for (int m = 0; m < nm; ++m) {
        P[c * nm + m] += f * y[m];
        Pabs[c * nm + m] += std::abs(f * y[m]);
      }
    }
  }
}

// project() with the angular part cached: in the Gauss-Legendre branch (x < D + 25) the points u (and Y_lm(u))
// depend only on the frame, l, D and the number n of w points, not on r or the exponent; the table is built once per
// key and kept in s.ang. Same points and weights as project(); the sums over the points run in SIMD lanes (issue #27),
// so the result differs from project() by rounding only. The Gauss-Laguerre branch (w = t/x) builds a table of the
// same layout per call.
constexpr std::size_t kAngCacheMax = std::size_t{1} << 23;  // doubles (64 MiB per thread); cleared when exceeded

// Table layout for G points, Gp = G rounded up to the SIMD width, nmp = 2l+1 rounded up to even: rows X, Y, w
// (Gp each), then nmp rows Y_lm and nmp rows |Y_lm| (point g of row m at m * Gp + g). Padding entries are 0.
constexpr std::size_t pad_points(std::size_t G) {
  return (G + static_cast<std::size_t>(simd::width) - 1) / static_cast<std::size_t>(simd::width) *
         static_cast<std::size_t>(simd::width);
}
constexpr std::size_t pad_even(std::size_t n) { return (n + 1) & ~std::size_t{1}; }

void set_point(double* t, std::size_t Gp, std::size_t nmp, std::size_t g, const Frame& F, int l, double X, double Yv,
               double w) {
  double u[3], Y[kMaxLmax * kMaxLmax];
  for (int k = 0; k < 3; ++k) u[k] = X * F.e1[k] + Yv * F.e2[k] + (1.0 - w) * F.n[k];
  real_ylm(l, u[0], u[1], u[2], Y);
  t[g] = X;
  t[Gp + g] = Yv;
  t[2 * Gp + g] = w;
  for (int m = 0; m < 2 * l + 1; ++m) {
    t[(3 + static_cast<std::size_t>(m)) * Gp + g] = Y[l * l + m];
    t[(3 + nmp + static_cast<std::size_t>(m)) * Gp + g] = std::abs(Y[l * l + m]);
  }
}

static_assert(kNw < Scratch::kAngFastN);
const std::vector<double>& ang_table(Scratch& s, const Frame& F, int l, int D, int n) {
  AngKey key{{std::bit_cast<std::uint64_t>(F.n[0]), std::bit_cast<std::uint64_t>(F.n[1]),
              std::bit_cast<std::uint64_t>(F.n[2])},
             l, D, 0};
  Scratch::AngFast* slot = nullptr;  // the (frame, l, D) of this projection among the recent ones
  for (Scratch::AngFast& f : s.ang_fast)
    if (f.used && f.key == key) {
      slot = &f;
      break;
    }
  if (slot && slot->t[n]) return *slot->t[n];
  const auto remember = [&](const std::vector<double>& t) -> const std::vector<double>& {
    if (!slot) {
      slot = &s.ang_fast[s.ang_fast_next++ % Scratch::kAngFastSlots];
      slot->key = key;
      slot->used = true;
      std::fill(std::begin(slot->t), std::end(slot->t), nullptr);
    }
    slot->t[n] = &t;
    return t;
  };
  key.nw = n;
  if (auto it = s.ang.find(key); it != s.ang.end()) {
    key.nw = 0;
    return remember(it->second);
  }
  const Tables& T = tables();
  const int np = D + 1;
  const std::size_t Gp = pad_points(static_cast<std::size_t>(n) * np), nmp = pad_even(2 * static_cast<std::size_t>(l) + 1);
  std::vector<double> t((3 + 2 * nmp) * Gp, 0.0);
  for (int i = 0; i < n; ++i) {
    const double w = T.wx[n][static_cast<std::size_t>(i)];
    const double sq = std::sqrt(std::max(0.0, w * (2.0 - w)));
    for (int j = 0; j < np; ++j)
      set_point(t.data(), Gp, nmp, static_cast<std::size_t>(i) * np + j, F, l,
                sq * T.cph[np][static_cast<std::size_t>(j)], sq * T.sph[np][static_cast<std::size_t>(j)], w);
  }
  if (s.ang_doubles + t.size() > kAngCacheMax) {
    s.ang.clear();
    s.ang_doubles = 0;
    for (Scratch::AngFast& f : s.ang_fast) f.used = false;  // their pointers are gone
    slot = nullptr;
  }
  s.ang_doubles += t.size();
  const std::vector<double>& stored = s.ang.emplace(key, std::move(t)).first->second;
  key.nw = 0;
  return remember(stored);
}

BITE_SIMD_INLINE simd::vd vabs(simd::vd x) noexcept {
  return simd::as_vd(simd::as_vi(x) & simd::set1i(0x7fffffffffffffffLL));
}

// Cartesian monomials of degree l of the SIMD lanes (px, py, pz: powers 0..l), times wt, into rows of dst (stride ld);
// l is a compile-time constant so that the powers stay in registers.
template <int l>
BITE_SIMD_INLINE void monomial_rows_t(const simd::vd* px, const simd::vd* py, const simd::vd* pz, simd::vd wt, double* dst,
                                      std::size_t ld) noexcept {
  if constexpr (l >= 0) {
    std::size_t c = 0;
    for (int i = l; i >= 0; --i)
      for (int j = l - i; j >= 0; --j, ++c) simd::store(dst + c * ld, wt * (px[i] * py[j] * pz[l - i - j]));
  }
}

// Weighted monomials of one block of points (project_points): degree L into rows 0.., and, if O1 / O2 / O3 / O4 > 0,
// degrees L - O1 into rows off1.., L - O2 into rows off2.., ... (row stride kMonoBlk). O3, O4: the l+2 .. l-2 groups
// of a second derivative (cart_block_hess).
constexpr std::size_t kMonoBlk = 64;
struct MonoArgs {
  const double *tX, *tY, *tW, *wt;
  double r, rho;
  const Frame* F;
  double* Fb;
  std::size_t off1, off2, g0, nb, off3 = 0, off4 = 0;
};
template <int L, int O1, int O2, int O3 = 0, int O4 = 0>
void monomial_block(const MonoArgs& q) {
  using simd::vd;
  constexpr std::size_t W = static_cast<std::size_t>(simd::width);
  const vd vr = simd::set1(q.r), vrho = simd::set1(q.rho);
  vd e1[3], e2[3], en[3];
  for (int k = 0; k < 3; ++k) {
    e1[k] = simd::set1(q.F->e1[k]);
    e2[k] = simd::set1(q.F->e2[k]);
    en[k] = simd::set1(q.F->n[k]);
  }
  for (std::size_t gg = 0; gg < q.nb; gg += W) {
    const std::size_t g = q.g0 + gg;
    const vd rX = vr * simd::load(q.tX + g), rY = vr * simd::load(q.tY + g), z = vrho - vr * simd::load(q.tW + g);
    vd px[L + 1], py[L + 1], pz[L + 1];
    px[0] = py[0] = pz[0] = simd::set1(1.0);
    const vd v0 = rX * e1[0] + rY * e2[0] + z * en[0], v1 = rX * e1[1] + rY * e2[1] + z * en[1],
             v2 = rX * e1[2] + rY * e2[2] + z * en[2];
    for (int i = 1; i <= L; ++i) {
      px[i] = px[i - 1] * v0;
      py[i] = py[i - 1] * v1;
      pz[i] = pz[i - 1] * v2;
    }
    const vd w = simd::load(q.wt + g);
    monomial_rows_t<L>(px, py, pz, w, q.Fb + gg, kMonoBlk);
    if constexpr (O1 > 0) monomial_rows_t<L - O1>(px, py, pz, w, q.Fb + q.off1 * kMonoBlk + gg, kMonoBlk);
    if constexpr (O2 > 0) monomial_rows_t<L - O2>(px, py, pz, w, q.Fb + q.off2 * kMonoBlk + gg, kMonoBlk);
    if constexpr (O3 > 0) monomial_rows_t<L - O3>(px, py, pz, w, q.Fb + q.off3 * kMonoBlk + gg, kMonoBlk);
    if constexpr (O4 > 0) monomial_rows_t<L - O4>(px, py, pz, w, q.Fb + q.off4 * kMonoBlk + gg, kMonoBlk);
  }
}
using MonoFn = void (*)(const MonoArgs&);
template <int O1, int O2, int O3, int O4, std::size_t... Ls>
constexpr std::array<MonoFn, sizeof...(Ls)> mono_table(std::index_sequence<Ls...>) {
  return {&monomial_block<static_cast<int>(Ls), O1, O2, O3, O4>...};
}
template <int O1, int O2, int O3 = 0, int O4 = 0>
inline constexpr std::array<MonoFn, kMaxShellL + 1> kMonoTable =
    mono_table<O1, O2, O3, O4>(std::make_index_sequence<static_cast<std::size_t>(kMaxShellL) + 1>{});

// The most rows of a projection pass (five groups of degrees kMaxShellL .. kMaxShellL - 4, padded to even).
constexpr std::size_t kMaxRows = [] {
  std::size_t n = 0;
  for (int k = 0; k < 5; ++k) n += static_cast<std::size_t>((kMaxShellL - k + 1) * (kMaxShellL - k + 2) / 2);
  return (n + 1) & ~std::size_t{1};
}();

// Entry q: (v_q[0] + v_q[1]) + (v_q[2] + v_q[3]) (SIMD width 4), the sum of the four lanes of v_q with the operations
// of the load4_transpose reduction in project_points.
struct Quad {
  double v[4];
};
#if BITE_SIMD_WIDTH == 4
BITE_SIMD_INLINE Quad reduce4(simd::vd r0, simd::vd r1, simd::vd r2, simd::vd r3) noexcept {
  const simd::vd t0 = BITE_SHUF4(r0, r1, 0, 4, 2, 6), t1 = BITE_SHUF4(r0, r1, 1, 5, 3, 7);
  const simd::vd t2 = BITE_SHUF4(r2, r3, 0, 4, 2, 6), t3 = BITE_SHUF4(r2, r3, 1, 5, 3, 7);
  Quad q;
  simd::store(q.v, (BITE_SHUF4(t0, t2, 0, 1, 4, 5) + BITE_SHUF4(t1, t3, 0, 1, 4, 5)) +
                       (BITE_SHUF4(t0, t2, 2, 3, 6, 7) + BITE_SHUF4(t1, t3, 2, 3, 6, 7)));
  return q;
}
#else
Quad reduce4(simd::vd, simd::vd, simd::vd, simd::vd) noexcept { return {}; }  // not used (project_points: direct)
#endif

// Rows of the monomial groups of one projection pass: group k (degree deg[k], deg[0] the largest) has ncart(deg[k])
// rows from off[k]; the total is padded to an even count (2 x 2 register blocks). The sums of one row do not depend on
// the other rows or the layout, so the groups can be combined freely.
template <int NG>
struct RowGroups {
  std::size_t off[NG], n[NG], rows = 0;
  explicit RowGroups(const int* deg) {
    std::size_t tot = 0;
    for (int k = 0; k < NG; ++k) {
      off[k] = tot;
      n[k] = static_cast<std::size_t>(ncart(deg[k]));
      tot += n[k];
    }
    rows = pad_even(tot);
  }
  std::size_t used() const { return off[NG - 1] + n[NG - 1]; }
};

// P_k[c*nm + m] = sum_g wt_g poly_c(v_g) Y_lm(g), P_k[(nc + c)*nm + m] the same with absolute values, for the points g
// of table t (layout above) with v_g = r X e1 + r Y e2 + (rho - r w) n and the cartesian components c of degree deg[k]
// (NG groups, deg[0] the largest, all from the powers of one v_g).
// Points are processed in blocks of kBlk: first the weighted monomials of the block (rows of F, vectorised over the
// points), then the sums over the points with 2 x 2 (component, m) register blocks.
// Bit k of transposed: P_k in the transposed layout instead ([m][c], rows of nc rounded up to the SIMD width, zero
// padding; values, then absolute values; see scaled_transposed), ready for add_projection_product as the b side.
template <int NG>
void project_points(const int* deg, const Frame& Fr, double r, double rho, int l, const double* t, std::size_t Gp,
                    std::vector<double>& buf, double* const* P, unsigned transposed) {
  using simd::vd;
  constexpr std::size_t W = static_cast<std::size_t>(simd::width), kBlk = 64;
  static_assert(kBlk % W == 0);
  const int lsh = deg[0];
  const std::size_t nm = 2 * static_cast<std::size_t>(l) + 1, nmp = pad_even(nm);
  const RowGroups<NG> grp(deg);
  const std::size_t rows = grp.rows;
  // buf: weights (Gp), F block (rows x kBlk), accumulators (2 x rows x nmp vectors: values, absolute values)
  const double* wt = buf.data();
  double* Fb = buf.data() + Gp;
  double* acc = Fb + rows * kBlk;
  if (rows > grp.used()) std::fill(Fb + grp.used() * kBlk, Fb + rows * kBlk, 0.0);  // padding row stays 0
  const double *ty = t + 3 * Gp, *tya = t + (3 + nmp) * Gp;
  static_assert(kBlk == kMonoBlk);
  // monomials with the degrees fixed at compile time: deg = {lsh}, {lsh, lsh - 2}, {lsh, lsh - 1}, {lsh, lsh - 1, lsh - 2},
  // and for second derivatives {lsh, .., lsh - 3}, {lsh, .., lsh - 4}
  int o[4] = {0, 0, 0, 0};
  std::size_t goff[4] = {0, 0, 0, 0};
  for (int k = 1; k < NG && k <= 4; ++k) {
    o[k - 1] = lsh - deg[k];
    goff[k - 1] = grp.off[k];
  }
  MonoFn mono = nullptr;
  if (lsh < 0 || lsh > kMaxShellL) throw std::logic_error("bite::ecp: projection degree out of range");
  if (NG == 1) mono = kMonoTable<0, 0>[static_cast<std::size_t>(lsh)];
  else if (NG == 2 && o[0] == 2) mono = kMonoTable<2, 0>[static_cast<std::size_t>(lsh)];
  else if (NG == 2 && o[0] == 1) mono = kMonoTable<1, 0>[static_cast<std::size_t>(lsh)];
  else if (NG == 3 && o[0] == 1 && o[1] == 2) mono = kMonoTable<1, 2>[static_cast<std::size_t>(lsh)];
  else if (NG == 4 && o[0] == 1 && o[1] == 2 && o[2] == 3) mono = kMonoTable<1, 2, 3>[static_cast<std::size_t>(lsh)];
  else if (NG == 5 && o[0] == 1 && o[1] == 2 && o[2] == 3 && o[3] == 4)
    mono = kMonoTable<1, 2, 3, 4>[static_cast<std::size_t>(lsh)];
  else throw std::logic_error("bite::ecp: unsupported projection degree groups");
  MonoArgs q{t, t + Gp, t + 2 * Gp, wt, r, rho, &Fr, Fb, goff[0], goff[1], 0, 0, goff[2], goff[3]};
  // direct (SIMD width 4): the sums of the last block of points are reduced in registers (reduce4: the operations of the
  // load4_transpose reduction below) and written to P at once, without the accumulator / sums round trip. Row c writes
  // its value of m to dv[c][m * ms[c]] and its absolute value to da[c][m * ms[c]] (the layout of its group).
  constexpr bool direct = simd::width == 4;
  double* dv[kMaxRows];
  double* da[kMaxRows];
  std::size_t ms[kMaxRows];
  double sink[2] = {};  // the padding row
  if constexpr (direct) {
    for (int k = 0; k < NG; ++k) {
      const std::size_t n = grp.n[k];
      double* dst = P[k];
      if (transposed & (1u << k)) {
        const std::size_t np = (n + W - 1) / W * W;
        for (std::size_t c = 0; c < n; ++c) {
          dv[grp.off[k] + c] = dst + c;
          da[grp.off[k] + c] = dst + nm * np + c;
          ms[grp.off[k] + c] = np;
        }
        for (std::size_t m = 0; m < 2 * nm; ++m) std::fill(dst + m * np + n, dst + (m + 1) * np, 0.0);
      } else {
        for (std::size_t c = 0; c < n; ++c) {
          dv[grp.off[k] + c] = dst + c * nm;
          da[grp.off[k] + c] = dst + (n + c) * nm;
          ms[grp.off[k] + c] = 1;
        }
      }
    }
    for (std::size_t c = grp.used(); c < rows; ++c) {
      dv[c] = sink;
      da[c] = sink + 1;
      ms[c] = 0;
    }
  }
  for (std::size_t g0 = 0; g0 < Gp; g0 += kBlk) {
    const bool last = direct && g0 + kBlk >= Gp;
    const std::size_t nb = std::min(kBlk, Gp - g0);
    q.g0 = g0;
    q.nb = nb;
    mono(q);
    for (std::size_t c = 0; c < rows; c += 2) {
      const double* f0 = Fb + c * kBlk;
      const double* f1 = f0 + kBlk;
      for (std::size_t m = 0; m < nmp; m += 2) {
        double* a = acc + (c * nmp + m) * W;  // [c][m], [c][m+1] adjacent; row c+1 at + nmp * W
        double* b = a + rows * nmp * W;       // absolute values
        const vd zero = simd::set1(0.0);
        const bool first = g0 == 0;
        if (m + 1 == nm) {  // last m of an odd count: its padding partner is not summed (its sums stay 0, unused)
          vd a00 = first ? zero : simd::load(a), a10 = first ? zero : simd::load(a + nmp * W);
          vd b00 = first ? zero : simd::load(b), b10 = first ? zero : simd::load(b + nmp * W);
          const double *y0 = ty + m * Gp + g0, *ya0 = tya + m * Gp + g0;
          for (std::size_t gg = 0; gg < nb; gg += W) {
            const vd x0 = simd::load(f0 + gg), x1 = simd::load(f1 + gg);
            const vd ax0 = vabs(x0), ax1 = vabs(x1);
            const vd u0 = simd::load(y0 + gg), au0 = simd::load(ya0 + gg);
            a00 = simd::fmadd(x0, u0, a00);
            a10 = simd::fmadd(x1, u0, a10);
            b00 = simd::fmadd(ax0, au0, b00);
            b10 = simd::fmadd(ax1, au0, b10);
          }
          if (last) {
            const Quad s = reduce4(a00, a10, b00, b10);  // (c, m), (c + 1, m), then their absolute values
            dv[c][m * ms[c]] = s.v[0];
            dv[c + 1][m * ms[c + 1]] = s.v[1];
            da[c][m * ms[c]] = s.v[2];
            da[c + 1][m * ms[c + 1]] = s.v[3];
            continue;
          }
          simd::store(a, a00);
          simd::store(a + nmp * W, a10);
          simd::store(b, b00);
          simd::store(b + nmp * W, b10);
          if (first) {
            simd::store(a + W, zero);
            simd::store(a + nmp * W + W, zero);
            simd::store(b + W, zero);
            simd::store(b + nmp * W + W, zero);
          }
          continue;
        }
        vd a00 = first ? zero : simd::load(a), a01 = first ? zero : simd::load(a + W);
        vd a10 = first ? zero : simd::load(a + nmp * W), a11 = first ? zero : simd::load(a + nmp * W + W);
        vd b00 = first ? zero : simd::load(b), b01 = first ? zero : simd::load(b + W);
        vd b10 = first ? zero : simd::load(b + nmp * W), b11 = first ? zero : simd::load(b + nmp * W + W);
        const double *y0 = ty + m * Gp + g0, *y1 = y0 + Gp, *ya0 = tya + m * Gp + g0, *ya1 = ya0 + Gp;
        for (std::size_t gg = 0; gg < nb; gg += W) {
          const vd x0 = simd::load(f0 + gg), x1 = simd::load(f1 + gg);
          const vd ax0 = vabs(x0), ax1 = vabs(x1);
          const vd u0 = simd::load(y0 + gg), u1 = simd::load(y1 + gg);
          const vd au0 = simd::load(ya0 + gg), au1 = simd::load(ya1 + gg);
          a00 = simd::fmadd(x0, u0, a00);
          a01 = simd::fmadd(x0, u1, a01);
          a10 = simd::fmadd(x1, u0, a10);
          a11 = simd::fmadd(x1, u1, a11);
          b00 = simd::fmadd(ax0, au0, b00);
          b01 = simd::fmadd(ax0, au1, b01);
          b10 = simd::fmadd(ax1, au0, b10);
          b11 = simd::fmadd(ax1, au1, b11);
        }
        if (last) {
          const Quad sv = reduce4(a00, a01, a10, a11), sa = reduce4(b00, b01, b10, b11);  // (c, m), (c, m+1), (c+1, m), ..
          double *v0 = dv[c] + m * ms[c], *v1 = dv[c + 1] + m * ms[c + 1];
          double *w0 = da[c] + m * ms[c], *w1 = da[c + 1] + m * ms[c + 1];
          v0[0] = sv.v[0];
          v0[ms[c]] = sv.v[1];
          v1[0] = sv.v[2];
          v1[ms[c + 1]] = sv.v[3];
          w0[0] = sa.v[0];
          w0[ms[c]] = sa.v[1];
          w1[0] = sa.v[2];
          w1[ms[c + 1]] = sa.v[3];
          continue;
        }
        simd::store(a, a00);
        simd::store(a + W, a01);
        simd::store(a + nmp * W, a10);
        simd::store(a + nmp * W + W, a11);
        simd::store(b, b00);
        simd::store(b + W, b01);
        simd::store(b + nmp * W, b10);
        simd::store(b + nmp * W + W, b11);
      }
    }
  }
  if constexpr (direct) return;
  const std::size_t nacc = 2 * rows * nmp;  // values, then absolute values; a multiple of 4
  double* sums = acc + nacc * W;
  if constexpr (simd::width == 4) {
    for (std::size_t q = 0; q < nacc; q += 4) {
      const double* rp[4] = {acc + q * W, acc + (q + 1) * W, acc + (q + 2) * W, acc + (q + 3) * W};
      vd o[4];
      simd::load4_transpose(rp, o);
      simd::store(sums + q, (o[0] + o[1]) + (o[2] + o[3]));
    }
  } else {
    for (std::size_t q = 0; q < nacc; ++q) sums[q] = simd::hsum(simd::load(acc + q * W));
  }
  const auto out = [&](std::size_t row0, std::size_t n, double* dst) {
    for (std::size_t c = 0; c < n; ++c)
      for (std::size_t m = 0; m < nm; ++m) {
        const std::size_t k = (row0 + c) * nmp + m;
        dst[c * nm + m] = sums[k];
        dst[(n + c) * nm + m] = sums[rows * nmp + k];
      }
  };
  const auto out_transposed = [&](std::size_t row0, std::size_t n, double* dst) {  // see scaled_transposed
    const std::size_t np = (n + W - 1) / W * W;
    for (std::size_t m = 0; m < nm; ++m) {
      double* row = dst + m * np;
      double* arow = dst + (nm + m) * np;
      for (std::size_t c = 0; c < n; ++c) {
        const std::size_t k = (row0 + c) * nmp + m;
        row[c] = sums[k];
        arow[c] = sums[rows * nmp + k];
      }
      for (std::size_t c = n; c < np; ++c) row[c] = arow[c] = 0.0;
    }
  };
  for (int k = 0; k < NG; ++k) {
    if (transposed & (1u << k)) out_transposed(grp.off[k], grp.n[k], P[k]);
    else out(grp.off[k], grp.n[k], P[k]);
  }
}

// shortcut: the projections of a primitive are recomputed for every primitive pair and channel (the radial nodes
// differ per pair); the Gauss-Laguerre branch evaluates Y_lm at every radial node; the local part with powers other
// than 2 (numerical branch of cart_block_impl) builds its angular rule per node and sums with add_angular_point.
// Groups of degrees deg[0] > deg[1] > ... of one shell (NG of them) in one pass, on the rule of degree deg[0] + l.
// rho = r - d, formed by the caller without cancellation (Node::offset).
template <int NG>
void project_groups(const int* deg, double d, const Frame& F, double r, double rho, double alpha, int l, Scratch& s,
                    double* const* P, unsigned transposed = 0) {
  const Tables& T = tables();
  const int D = deg[0] + l, np = D + 1;
  const double x = 2.0 * alpha * d * r, dphi = 2.0 * kPi / np;
  const std::size_t nmp = pad_even(2 * static_cast<std::size_t>(l) + 1);
  const std::size_t rows = RowGroups<NG>(deg).rows;
  std::vector<double>& buf = s.v[6];
  const auto size_buf = [&](std::size_t Gp) {
    const std::size_t need = Gp + rows * 64 + 2 * rows * nmp * (static_cast<std::size_t>(simd::width) + 1);
    if (buf.size() < need) buf.resize(need);
  };
  if (x >= D + 25.0) {
    const int n = D / 2 + 1;
    const std::size_t G = static_cast<std::size_t>(n) * np, Gp = pad_points(G);
    std::vector<double>& t = s.v[11];
    if (t.size() < (3 + 2 * nmp) * Gp) t.resize((3 + 2 * nmp) * Gp);
    size_buf(Gp);
    double *tX = t.data(), *tY = tX + Gp, *tW = tY + Gp;
    for (int i = 0; i < n; ++i) {
      const double w = T.lx[n][static_cast<std::size_t>(i)] / x, wt = T.lw[n][static_cast<std::size_t>(i)] / x * dphi;
      const double sq = std::sqrt(std::max(0.0, w * (2.0 - w)));
      for (int j = 0; j < np; ++j) {
        const std::size_t g = static_cast<std::size_t>(i) * np + j;
        tX[g] = sq * T.cph[np][static_cast<std::size_t>(j)];
        tY[g] = sq * T.sph[np][static_cast<std::size_t>(j)];
        tW[g] = w;
        buf[g] = wt;
      }
    }
    for (std::size_t g = G; g < Gp; ++g) tX[g] = tY[g] = tW[g] = buf[g] = 0.0;
    // Y_lm(u) of the points in SIMD lanes (the operations of set_point / real_ylm)
    const std::size_t nm = 2 * static_cast<std::size_t>(l) + 1;
    for (std::size_t g = 0; g < Gp; g += static_cast<std::size_t>(simd::width)) {
      const simd::vd X = simd::load(tX + g), Yv = simd::load(tY + g), w1 = simd::set1(1.0) - simd::load(tW + g);
      simd::vd u[3], Yl[kMaxLmax * kMaxLmax];
      for (int k = 0; k < 3; ++k)
        u[k] = X * simd::set1(F.e1[k]) + Yv * simd::set1(F.e2[k]) + w1 * simd::set1(F.n[k]);
      real_ylm_t<simd::vd>(l, u[0], u[1], u[2], Yl);
      for (std::size_t m = 0; m < nmp; ++m) {
        const simd::vd y = m < nm ? Yl[static_cast<std::size_t>(l * l) + m] : simd::set1(0.0);
        simd::store(t.data() + (3 + m) * Gp + g, y);
        simd::store(t.data() + (3 + nmp + m) * Gp + g, vabs(y));
      }
    }
    project_points<NG>(deg, F, r, rho, l, t.data(), Gp, buf, P, transposed);
  } else {
    const int n = std::min(kNw, D / 2 + 1 + static_cast<int>(std::ceil(8.0 + 1.2 * x)));
    const std::vector<double>& t = ang_table(s, F, l, D, n);
    const std::size_t G = static_cast<std::size_t>(n) * np, Gp = pad_points(G);
    size_buf(Gp);
    double* wv = buf.data();
    double e[kNw + simd::width] = {};  // exp(-x w_i), SIMD exp (2 ulp)
    for (int i = 0; i < n; ++i) e[i] = x * T.wx[n][static_cast<std::size_t>(i)];
    for (int i = 0; i < n; i += simd::width) simd::store(e + i, kernel::exp_neg(simd::load(e + i)));
    for (int i = 0; i < n; ++i) {
      const double wt = T.ww[n][static_cast<std::size_t>(i)] * e[i] * dphi;
      for (int j = 0; j < np; ++j) wv[static_cast<std::size_t>(i) * np + j] = wt;
    }
    std::fill(wv + G, wv + Gp, 0.0);
    project_points<NG>(deg, F, r, rho, l, t.data(), Gp, buf, P, transposed);
  }
}

// One shell (lowered: also degree lsh - 2 into lower); transposed: both outputs in the transposed layout of
// scaled_transposed (the b side of add_projection_product).
template <bool lowered = false>
void project_cached(int lsh, double d, const Frame& F, double r, double rho, double alpha, int l, Scratch& s,
                    double* P, double* lower = nullptr, bool transposed = false) {
  if constexpr (lowered) {
    const int deg[2] = {lsh, lsh - 2};
    double* const out[2] = {P, lower};
    project_groups<2>(deg, d, F, r, rho, alpha, l, s, out, transposed ? 3u : 0u);
  } else {
    const int deg[1] = {lsh};
    double* const out[1] = {P};
    project_groups<1>(deg, d, F, r, rho, alpha, l, s, out, transposed ? 1u : 0u);
  }
}

// A radial node r = mid + h of a rule on [mid - half, mid + half] (h = half x_i). Offsets from a point c near the
// node (an envelope centre, a shell's distance from the ECP centre) are formed as (mid - c) + h, with a rounding
// error of eps (|mid - c| + |r - c|), instead of r - c with eps r: for a tight function a few bohr from the ECP
// centre (exponent p, envelope width 1/sqrt(p) << r) the integrand amplifies the error of r - c by p |r - c| (the
// envelope) and by M / |r - c| (the polynomial), so r - c made every rule noisy at eps r sqrt(2 p) of the absolute
// contributions (I54: up to 1e-12, while successive rules agreed by chance to the 1e-13 test).
struct Node {
  double r, mid, h;
  double offset(double c) const { return (mid - c) + h; }
};

// One term c r^npow exp(E0 - p (r - r0)^2) of a radial weight (ECP term times the Gaussian factors of a, b).
struct RTerm {
  double p, r0, E0, coef;
  int npow;
};

// The rounding floor of one radial rule relative to the absolute contributions (kRadRound): nodes rr, |f| fa and
// weights W of nx nodes. Out of line: only the last level of a single term needs it, and the template radial() stays
// as small as before (its callers' eval lambdas are inlined into it).
[[gnu::noinline, gnu::cold]] double rounding_floor(const RTerm* terms, std::size_t nt, int M, const double* rr,
                                                   const double* fa, const double* W, std::size_t nx) {
  double swa = 0.0, swk = 0.0;
  for (std::size_t i = 0; i < nx; ++i) {
    if (fa[i] == 0.0) continue;
    double fk = 0.0;  // |f| times the condition number of the node
    for (std::size_t k = 0; k < nt; ++k) {
      const RTerm& t = terms[k];
      if (t.E0 < -1000.0 || t.coef == 0.0) continue;
      const double d = rr[i] - t.r0;
      const double e =
          std::abs(t.coef) * std::exp(t.E0 - t.p * d * d) * (t.npow > 0 ? std::pow(rr[i], t.npow) : 1.0);
      fk += e * rr[i] * (2.0 * t.p * std::abs(d) + M * std::sqrt(2.0 * t.p));
    }
    swa += W[i] * fa[i];
    swk += W[i] * fk;
  }
  return swa > 0.0 ? kRadRound * std::numeric_limits<double>::epsilon() * (swk / swa) : 0.0;
}

// Radial integral over [0, inf) of  sum_t c_t r^npow_t exp(E0_t - p_t (r - r0_t)^2) v(r)  for a vector v of nval
// values; eval(node, f, fa, acc, absacc) adds f v(r) to acc and fa times a bound of |v(r)| to absacc (fa >= |f|),
// r = node.r, offsets r - c as node.offset(c). M
// bounds the polynomial degree of v. The interval is the union of the intervals where r^(M+npow) exp(-p (r-r0)^2)
// exceeds exp(-60) of its maximum; Gauss-Legendre rules of 32, 64, ... (at most 32 << (levels-1)) points until two
// agree to kRadTol of the largest absolute contribution plus atol (plateau: at the last level also if the last two
// changes are within the rounding floor, see kRadRound). Negligible integrals are skipped (zeros)
// before any evaluation: |v(r)| <= 4 pi (r + dext)^M (see the callers), so
//     |res| <= B = sum_t |c_t| hi^npow_t exp(E0_t) sqrt(pi/p_t) 4 pi (hi + dext)^M,
// and B <= atol / 100 gives zeros (atol: the smallest of the segments). The values are split into nseg <= kMaxSeg
// segments (values [end of the previous segment, end)), each tested with its own absolute tolerance; lower = k > 0: v
// also has parts of degrees M - 2, .., M - 2 k (lowered shells: k = 1 for a gradient, 2 for a second derivative; every
// M - 2 k + npow >= 0). res (nval) is overwritten. Returns false if not converged (*last: the last relative
// change, *rfloor: the rounding floor of the last level if plateau). plateau is a template parameter so that the
// common instantiation (one grid for all terms, plateau false) compiles to the plain convergence test.
struct Seg {
  std::size_t end;
  double atol;
};
constexpr int kMaxSeg = 9;  // the nine value blocks of cart_block_hess
template <bool plateau, class Eval>
bool radial(const RTerm* terms, std::size_t nt, int M, int lower, double dext, std::size_t nval, double* res,
            int levels, const Seg* seg, int nseg, std::vector<double>& prev, std::vector<double>& cur,
            std::vector<double>& absv, double* last, double* rfloor, Eval&& eval) {
  std::fill(res, res + nval, 0.0);
  const double Tcut = 60.0;
  double lo = 0.0, hi = 0.0;
  bool any = false;
  for (std::size_t k = 0; k < nt; ++k) {
    const RTerm& t = terms[k];
    if (t.E0 < -1000.0 || t.coef == 0.0) continue;  // the whole envelope underflows: exact zero
    const auto include_degree = [&](int degree) {
      const int Mt = degree + t.npow;
      const double p = t.p, r0 = t.r0;
      const double rmax = std::max(0.0, 0.5 * (r0 + std::sqrt(r0 * r0 + 2.0 * Mt / p)));
      const double l0 = std::max(0.0, r0 - std::sqrt((Tcut + 0.5 * Mt) / p));
      const double step = std::sqrt(Tcut / p);
      auto g = [&](double r) {
        double v = -p * ((r - r0) * (r - r0) - (rmax - r0) * (rmax - r0));
        if (Mt > 0) v += Mt * std::log(r / rmax);
        return v;
      };
      double h = std::max(rmax, l0) + step;
      while (g(h) > -Tcut) h += step;
      lo = any ? std::min(lo, l0) : l0;
      hi = any ? std::max(hi, h) : h;
      any = true;
    };
    include_degree(M);
    for (int k = 1; k <= lower; ++k) include_degree(M - 2 * k);
  }
  if (!any) return true;
  {
    double B = 0.0;
    for (std::size_t k = 0; k < nt; ++k) {
      const RTerm& t = terms[k];
      if (t.E0 < -1000.0 || t.coef == 0.0) continue;
      B += std::abs(t.coef) * std::pow(hi, t.npow) * std::exp(t.E0) * std::sqrt(kPi / t.p);
    }
    const double rbound = hi + dext;
    const int degree = lower > 0 && rbound < 1.0 ? M - 2 * lower : M;
    B *= 4.0 * kPi * std::pow(rbound, degree);
    double atol = seg[0].atol;
    for (int k = 1; k < nseg; ++k) atol = std::min(atol, seg[k].atol);
    if (B <= 0.01 * atol) return true;  // negligible: exact zeros
  }
  const double mid = 0.5 * (hi + lo), half = 0.5 * (hi - lo);
  const Tables& T = tables();
  prev.assign(nval, 0.0);
  double dprev[kMaxSeg] = {};  // change of the previous level per segment (nseg <= kMaxSeg)
  for (int lev = 0; lev < levels; ++lev) {
    const bool floor_level = plateau && lev == levels - 1;
    cur.assign(nval, 0.0);
    absv.assign(nval, 0.0);
    const std::vector<double>& X = T.rx[lev];
    const std::vector<double>& W = T.rw[lev];
    // radial weights of all nodes first, in SIMD lanes (exp by kernel::exp_neg, 2 ulp)
    const std::size_t nx = X.size();  // 32 << lev, a multiple of the SIMD width
    double rr[32 << (kRadLevels - 1)], ff[32 << (kRadLevels - 1)], fa[32 << (kRadLevels - 1)];
    for (std::size_t i = 0; i < nx; i += static_cast<std::size_t>(simd::width)) {
      const simd::vd h = simd::set1(half) * simd::load(X.data() + i), r = simd::set1(mid) + h;
      simd::vd f = simd::set1(0.0), af = simd::set1(0.0);
      for (std::size_t k = 0; k < nt; ++k) {
        const RTerm& t = terms[k];
        if (t.E0 < -1000.0 || t.coef == 0.0) continue;
        const simd::vd d = simd::set1(mid - t.r0) + h;  // r - r0 without cancellation (Node)
        // exp(E0 - p d^2) = exp(-(p d^2 - E0)), E0 <= 0
        simd::vd e = simd::set1(t.coef) * kernel::exp_neg(simd::set1(t.p) * d * d - simd::set1(t.E0));
        if (t.npow == 1) e = e * r;
        else if (t.npow == 2) e = e * (r * r);
        f = f + e;
        af = af + vabs(e);
      }
      simd::store(rr + i, r);
      simd::store(ff + i, f);
      simd::store(fa + i, af);
    }
    for (std::size_t i = 0; i < nx; ++i) {
      if (fa[i] == 0.0) continue;
      eval(Node{rr[i], mid, half * X[i]}, half * W[i] * ff[i], half * W[i] * fa[i], cur.data(), absv.data());
    }
    double floor_rel = 0.0;  // rounding floor relative to the absolute contributions (floor_level only)
    if (floor_level) *rfloor = floor_rel = rounding_floor(terms, nt, M, rr, fa, W.data(), nx);
    if (lev > 0) {
      *last = 0.0;
      const auto converged = [&](int k, std::size_t begin, std::size_t end, double atol) {
        double dmax = 0.0, amax = 0.0;
        for (std::size_t e = begin; e < end; ++e) {
          dmax = std::max(dmax, std::abs(cur[e] - prev[e]));
          amax = std::max(amax, absv[e]);
        }
        const double dlast = dprev[k];
        dprev[k] = dmax;
        if (amax > 0.0) *last = std::max(*last, dmax / amax);
        if (dmax <= kRadTol * amax + atol) return true;
        return floor_level && std::max(dmax, dlast) <= floor_rel * amax + atol;  // rounding plateau
      };
      bool ok = true;  // plateau: every segment is tested (each keeps its change for the plateau test)
      for (int k = 0; k < nseg && (ok || plateau); ++k)
        ok = converged(k, k > 0 ? seg[k - 1].end : 0, seg[k].end, seg[k].atol) && ok;
      if (ok) {
        std::copy(cur.begin(), cur.end(), res);
        return true;
      }
    }
    prev.swap(cur);
  }
  return false;
}

// All terms of one radial function on one grid (up to 256 points); terms whose envelopes differ too much for that
// fall back to one grid per term (up to 1024 points, where a change at the rounding floor is accepted: radial(),
// kRadRound). res is overwritten; std::runtime_error if that fails too.
template <class Eval>
void radial_sum(const std::vector<RTerm>& terms, int M, int lower, double dext, std::size_t nval, const Seg* seg,
                int nseg, double* res, std::vector<double>& tmp, std::vector<double>* buf, Eval&& eval) {
  double last = 0.0, rfloor = 0.0;
  if (radial<false>(terms.data(), terms.size(), M, lower, dext, nval, res, 4, seg, nseg, buf[0], buf[1], buf[2], &last,
                    &rfloor, eval))
    return;
  Seg at[kMaxSeg];  // the per-term errors add up
  for (int k = 0; k < nseg; ++k) at[k] = {seg[k].end, seg[k].atol / static_cast<double>(terms.size())};
  std::fill(res, res + nval, 0.0);
  tmp.resize(nval);
  for (const RTerm& t : terms) {
    if (!radial<true>(&t, 1, M, lower, dext, nval, tmp.data(), kRadLevels, at, nseg, buf[0], buf[1], buf[2], &last,
                      &rfloor, eval)) {
      char msg[240];
      std::snprintf(msg, sizeof msg,
                    "bite::ecp: radial quadrature did not converge with 1024 points (p = %.6g, r0 = %.6g, M = %d, "
                    "last relative change %.3g, tolerance %.3g, rounding floor %.3g)",
                    t.p, t.r0, M, last, kRadTol, rfloor);
      throw std::runtime_error(msg);
    }
    for (std::size_t e = 0; e < nval; ++e) res[e] += tmp[e];
  }
}

// One tolerance for all values; split > 0: two segments [0, split), [split, nval) (a shell and its lowered shell).
template <class Eval>
void radial_sum(const std::vector<RTerm>& terms, int M, double dext, std::size_t nval, double atol, double* res,
                std::vector<double>& tmp, std::vector<double>* buf, Eval&& eval, std::size_t split = 0) {
  const Seg seg[2] = {{split ? split : nval, atol}, {nval, atol}};
  radial_sum(terms, M, split != 0, dext, nval, seg, split ? 2 : 1, res, tmp, buf, eval);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
void real_ylm(int L, double x, double y, double z, double* out) { real_ylm_t<double>(L, x, y, z, out); }

// ---------------------------------------------------------------------------------------------------------------
// The semi-local projections use the cached angular tables (project_cached).
namespace {
// A local term with radial power 2 is an unnormalised s Gaussian. Its matrix elements
// are three-centre overlaps, including the raised and lowered shells of a gradient.
void local_gaussian(const ShellView& a, const ShellView& b, const ShellView& potential, double* out,
                    kernel::Workspace& ws) {
  const std::size_t na = static_cast<std::size_t>(a.ncontr) * ncart(a.l);
  const std::size_t nb = static_cast<std::size_t>(b.ncontr) * ncart(b.l);
  kernel::Workspace::Scope scope(ws);
  double* block = ws.alloc(na * nb);
  kernel::overlap_3c(a, b, potential, Angular::Cartesian, ws, block);
  for (std::size_t i = 0; i < na * nb; ++i) out[i] += block[i];
}

// The transposed layout of a projection (the b side of add_projection_product): [m][c] rows of nc rounded up to the
// SIMD width (pad_points, zero padding), values then absolute values, 2 nm pad_points(nc) doubles. project_points
// writes it directly (its transposed mask); scaled_transposed: rl times a projection o (layout of project_points).
void scaled_transposed(const double* o, std::size_t nc, std::size_t nm, double rl, double* dst) {
  const std::size_t ncp = pad_points(nc);
  for (std::size_t m = 0; m < nm; ++m) {
    double* row = dst + m * ncp;
    double* arow = dst + (nm + m) * ncp;
    for (std::size_t c = 0; c < nc; ++c) {
      row[c] = rl * o[c * nm + m];
      arow[c] = rl * o[(nc + c) * nm + m];
    }
    for (std::size_t c = nc; c < ncp; ++c) row[c] = arow[c] = 0.0;
  }
}

// dst[ca*nb + cb] += f sum_m pa[ca][m] pb[cb][m], adst the same with the absolute versions and fa; pt from
// the transposed layout. SIMD lanes over cb; per element the same operations in the same order.
void add_projection_product(const double* pa_val, const double* pt, std::size_t na_sz, std::size_t nb_sz,
                            std::size_t nm, double f, double fa, double* acc, double* absacc) {
  constexpr std::size_t W = static_cast<std::size_t>(simd::width);
  const std::size_t nbp = (nb_sz + W - 1) / W * W;
  const simd::vd vf = simd::set1(f), vfa = simd::set1(fa);
  for (std::size_t ca = 0; ca < na_sz; ++ca) {
    double* dst = acc + ca * nb_sz;
    double* adst = absacc + ca * nb_sz;
    for (std::size_t cb = 0; cb < nbp; cb += W) {
      simd::vd v = simd::set1(0.0), va = simd::set1(0.0);
      for (std::size_t m = 0; m < nm; ++m) {
        v = v + simd::set1(pa_val[ca * nm + m]) * simd::load(pt + m * nbp + cb);
        va = va + simd::set1(pa_val[(na_sz + ca) * nm + m]) * simd::load(pt + (nm + m) * nbp + cb);
      }
      if (cb + W <= nb_sz) {
        simd::store(dst + cb, simd::load(dst + cb) + vf * v);
        simd::store(adst + cb, simd::load(adst + cb) + vfa * va);
      } else {
        double tv[W], tva[W];
        simd::store(tv, v);
        simd::store(tva, va);
        for (std::size_t k = 0; cb + k < nb_sz; ++k) {
          dst[cb + k] += f * tv[k];
          adst[cb + k] += fa * tva[k];
        }
      }
    }
  }
}

// Internal coefficients times the primitive-pair values (pa, pb) of a block into dst (layout of cart_block).
void accumulate_pair(const ShellView& sa, const ShellView& sb, int pa, int pb, const double* values, double* dst) {
  const int nca = ncart(sa.l), ncb = ncart(sb.l);
  const std::size_t stride = static_cast<std::size_t>(sb.ncontr) * ncb;
  for (int ka = 0; ka < sa.ncontr; ++ka) {
    const double cfa = sa.coefs[ka * sa.nprim + pa];
    if (cfa == 0.0) continue;
    for (int kb = 0; kb < sb.ncontr; ++kb) {
      const double cf = cfa * sb.coefs[kb * sb.nprim + pb];
      if (cf == 0.0) continue;
      for (int ca = 0; ca < nca; ++ca) {
        double* o = dst + (static_cast<std::size_t>(ka) * nca + ca) * stride + static_cast<std::size_t>(kb) * ncb;
        const double* g = values + static_cast<std::size_t>(ca) * ncb;
        for (int cb = 0; cb < ncb; ++cb) o[cb] += cf * g[cb];
      }
    }
  }
}

// Whether the local part goes through local_gaussian (all powers 2, overlap_3c limits) for shells of degrees la, lb.
bool gaussian_local_part(const ShellView& a, const ShellView& b, int la, int lb, const EcpPotential& pot) {
  const std::size_t pair_count = static_cast<std::size_t>(a.nprim) * b.nprim;
  const std::size_t pair_stride = (pair_count + 7) & ~std::size_t{7};
  const std::size_t max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
  return !pot.local.empty() && la <= max_angular_momentum && lb <= max_angular_momentum && pair_stride > 0 &&
         pot.local.size() <= max_int / pair_stride &&
         static_cast<std::size_t>(a.ncontr) <= max_int / static_cast<std::size_t>(b.ncontr) &&
         std::all_of(pot.local.begin(), pot.local.end(), [](const EcpTerm& t) { return t.power == 2; });
}

// A gradient can integrate degrees l+1 and l-1 of one shell with the same primitive exponents and centres.
template <int side = -1>
void cart_block_impl(const ShellView& a, const ShellView& b, const EcpPotential& pot, const double* C, double* out,
                     Scratch& s, const ShellView* lower = nullptr, double* out_lower = nullptr) {
  const int la = a.l, lb = b.l, na = ncart(la), nb = ncart(lb);
  if (la > kMaxShellL || lb > kMaxShellL) throw std::invalid_argument("bite::ecp: shell l too large");
  constexpr bool fused = side >= 0;
  const int nla = side == 0 ? ncart(la - 2) : na, nlb = side == 1 ? ncart(lb - 2) : nb;
  const std::size_t nab = static_cast<std::size_t>(na) * static_cast<std::size_t>(nb);
  const std::size_t nval = fused ? nab + static_cast<std::size_t>(nla) * nlb : nab;
  const std::size_t split = fused ? nab : 0;
  const bool gaussian_local = gaussian_local_part(a, b, la, lb, pot);
  if (gaussian_local) {
    kernel::Workspace::Scope scope(s.local);
    const std::size_t n = pot.local.size();
    double* exponents = s.local.alloc(n);
    double* coefficients = s.local.alloc(n);
    for (std::size_t k = 0; k < n; ++k) {
      exponents[k] = pot.local[k].exponent;
      coefficients[k] = pot.local[k].coefficient;
    }
    const ShellView potential{0, static_cast<int>(n), 1, -1, C, exponents, coefficients, 0, 1, 1};
    local_gaussian(a, b, potential, out, s.local);
    if constexpr (fused)
      local_gaussian(side == 0 ? *lower : a, side == 1 ? *lower : b, potential, out_lower, s.local);
    if (std::all_of(pot.semilocal.begin(), pot.semilocal.end(), [](const auto& terms) { return terms.empty(); }))
      return;
  }
  double Ap[3], Bp[3], AB[3];
  for (int d = 0; d < 3; ++d) {
    Ap[d] = a.center[d] - C[d];
    Bp[d] = b.center[d] - C[d];
    AB[d] = a.center[d] - b.center[d];
  }
  const double dA = norm3(Ap), dB = norm3(Bp), ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  Frame FA, FB;
  FA.set(Ap, dA);
  FB.set(Bp, dB);
  const int L = pot.lmax;

  std::vector<double>& G = s.v[0];  // sum over terms for one primitive pair, [ca][cb]
  std::vector<double>& R = s.v[1];  // one radial integral
  std::vector<double>& Pa = s.v[2];
  std::vector<double>& Pb = s.v[3];
  std::vector<double>& Pl = s.v[5];
  G.assign(nval, 0.0);
  R.assign(nval, 0.0);
  SphereRule rule;
  std::vector<RTerm> rt;
  // A function centred ON the ECP centre has the projection r^l_shell P(1) (the angular integrand is r^l times a
  // fixed polynomial of u): computed once per channel instead of at every radial node.
  std::vector<std::vector<double>> one_a(static_cast<std::size_t>(L)), one_b(static_cast<std::size_t>(L));
  std::vector<std::vector<double>> one_lower(fused && (side == 0 ? dA : dB) == 0.0 ? static_cast<std::size_t>(L) : 0);
  for (int l = 0; l < L; ++l) {
    if (pot.semilocal[static_cast<std::size_t>(l)].empty()) continue;
    const std::size_t nm = static_cast<std::size_t>(2 * l + 1);
    if (dA == 0.0) {
      one_a[static_cast<std::size_t>(l)].resize(2 * static_cast<std::size_t>(na) * nm);
      project(la, 0.0, FA, 1.0, 1.0, l, rule, one_a[static_cast<std::size_t>(l)].data());
    }
    if (dB == 0.0) {
      one_b[static_cast<std::size_t>(l)].resize(2 * static_cast<std::size_t>(nb) * nm);
      project(lb, 0.0, FB, 1.0, 1.0, l, rule, one_b[static_cast<std::size_t>(l)].data());
    }
    if (!one_lower.empty()) {
      auto& p = one_lower[static_cast<std::size_t>(l)];
      p.resize(2 * static_cast<std::size_t>(side == 0 ? nla : nlb) * nm);
      project(lower->l, 0.0, side == 0 ? FA : FB, 1.0, 1.0, l, rule, p.data());
    }
  }
  constexpr int maxcart = (kMaxShellL + 1) * (kMaxShellL + 2) / 2;
  double mono_a[maxcart], mono_b[maxcart], mono_lower[fused ? maxcart : 1];

  for (int pa = 0; pa < a.nprim; ++pa)
    for (int pb = 0; pb < b.nprim; ++pb) {
      const double al = a.exps[pa], be = b.exps[pb];
      double cmax = 0.0;  // largest coefficient product of this primitive pair: sets the absolute tolerance
      const auto weight_bound = [&](const ShellView& sa, const ShellView& sb) {
        for (int ka = 0; ka < sa.ncontr; ++ka)
          for (int kb = 0; kb < sb.ncontr; ++kb)
            cmax = std::max(cmax, std::abs(sa.coefs[ka * sa.nprim + pa] * sb.coefs[kb * sb.nprim + pb]));
      };
      weight_bound(a, b);
      if constexpr (fused) weight_bound(side == 0 ? *lower : a, side == 1 ? *lower : b);
      if (cmax == 0.0) continue;
      const double atol = kAbsTol / cmax;
      std::fill(G.begin(), G.end(), 0.0);

      // ---- local part: product Gaussian exp(-q |r - Q|^2) exp(-mu |A - B|^2)
      if (!gaussian_local && !pot.local.empty()) {
        const double q = al + be, mu = al * be / q;
        double Qp[3], QA[3], QB[3];
        for (int d = 0; d < 3; ++d) {
          Qp[d] = (al * Ap[d] + be * Bp[d]) / q;
          QA[d] = -be * AB[d] / q;  // Q - A
          QB[d] = al * AB[d] / q;   // Q - B
        }
        const double dQ = norm3(Qp);
        Frame FQ;
        FQ.set(Qp, dQ);
        std::vector<double>& nd = s.v[4];  // angular integral at one radial node, then its absolute version
        nd.assign(2 * nval, 0.0);
        auto eval = [&](const Node& node, double f, double fa, double* acc, double* absacc) {
          const double r = node.r;
          rule.build(la + lb, 2.0 * q * dQ * r);
          std::fill(nd.begin(), nd.end(), 0.0);
          const double rho = node.offset(dQ);
          for (std::size_t g = 0; g < rule.wt.size(); ++g) {
            const double X = rule.X[g], Y = rule.Y[g], z = rho - r * rule.W[g];
            double va[3], vb[3];
            for (int k = 0; k < 3; ++k) {
              const double sk = r * X * FQ.e1[k] + r * Y * FQ.e2[k] + z * FQ.n[k];  // r u - Q'
              va[k] = sk + QA[k];
              vb[k] = sk + QB[k];
            }
            monomials(la, va, mono_a);
            monomials(lb, vb, mono_b);
            const auto add_product = [&](const double* ma, const double* mb, int nca, int ncb, std::size_t off) {
              for (int ca = 0; ca < nca; ++ca) {
                const double x = rule.wt[g] * ma[ca];
                double* dst = nd.data() + off + static_cast<std::size_t>(ca) * ncb;
                add_angular_point<false>(x, mb, nullptr, ncb, dst, dst + nval);
              }
            };
            add_product(mono_a, mono_b, na, nb, 0);
            if constexpr (fused) {
              monomials(lower->l, side == 0 ? va : vb, mono_lower);
              add_product(side == 0 ? mono_lower : mono_a, side == 1 ? mono_lower : mono_b, nla, nlb, nab);
            }
          }
          for (std::size_t e = 0; e < nval; ++e) {
            acc[e] += f * nd[e];
            absacc[e] += fa * nd[nval + e];
          }
        };
        rt.clear();
        for (const EcpTerm& t : pot.local) {
          const double p = t.exponent + q;
          rt.push_back({p, q * dQ / p, -t.exponent * q * dQ * dQ / p - mu * ab2, t.coefficient, t.power});
        }
        // |v(r)| <= 4 pi |r u - A|^la |r u - B|^lb, |r u - A| <= r + dQ + |Q - A|
        const double dext = dQ + std::max(norm3(QA), norm3(QB));
        radial_sum(rt, la + lb, dext, nval, atol, R.data(), s.v[7], &s.v[8], eval, split);
        for (std::size_t e = 0; e < nval; ++e) G[e] += R[e];
      }

      // ---- semi-local channels
      for (int l = 0; l < L; ++l) {
        const std::vector<EcpTerm>& terms = pot.semilocal[static_cast<std::size_t>(l)];
        if (terms.empty()) continue;
        const std::size_t nm = static_cast<std::size_t>(2 * l + 1);
        const std::size_t nam = static_cast<std::size_t>(na) * nm, nbm = static_cast<std::size_t>(nb) * nm;
        const std::size_t nlm = static_cast<std::size_t>(side == 0 ? nla : nlb) * nm;
        // b (and the lower shell of b) in the transposed layout (scaled_transposed), a (and its lower shell) as projected
        Pa.assign(2 * nam, 0.0);
        Pb.assign(2 * nm * pad_points(static_cast<std::size_t>(nb)), 0.0);
        if constexpr (fused) Pl.resize(side == 1 ? 2 * nm * pad_points(static_cast<std::size_t>(nlb)) : 2 * nlm);
        auto eval = [&](const Node& node, double f, double fa, double* acc, double* absacc) {
          const double r = node.r;
          if (dA == 0.0) {
            const double rl = std::pow(r, la);
            const std::vector<double>& o = one_a[static_cast<std::size_t>(l)];
            for (std::size_t i = 0; i < 2 * nam; ++i) Pa[i] = rl * o[i];
          } else {
            project_cached<side == 0>(la, dA, FA, r, node.offset(dA), al, l, s, Pa.data(), Pl.data());
          }
          if (dB == 0.0) {
            scaled_transposed(one_b[static_cast<std::size_t>(l)].data(), static_cast<std::size_t>(nb), nm,
                              std::pow(r, lb), Pb.data());
          } else {
            project_cached<side == 1>(lb, dB, FB, r, node.offset(dB), be, l, s, Pb.data(), Pl.data(), true);
          }
          const auto add_product = [&](const double* pa_val, const double* pt, int nca, int ncb, std::size_t off) {
            add_projection_product(pa_val, pt, static_cast<std::size_t>(nca), static_cast<std::size_t>(ncb), nm, f, fa,
                                   acc + off, absacc + off);
          };
          add_product(Pa.data(), Pb.data(), na, nb, 0);
          if constexpr (fused) {
            if (!one_lower.empty()) {
              const double rl = std::pow(r, lower->l);
              const auto& o = one_lower[static_cast<std::size_t>(l)];
              if (side == 1) scaled_transposed(o.data(), static_cast<std::size_t>(nlb), nm, rl, Pl.data());
              else for (std::size_t i = 0; i < 2 * nlm; ++i) Pl[i] = rl * o[i];
            }
            add_product(side == 0 ? Pl.data() : Pa.data(), side == 1 ? Pl.data() : Pb.data(), nla, nlb, nab);
          }
        };
        rt.clear();
        for (const EcpTerm& t : terms) {
          const double p = t.exponent + al + be;
          rt.push_back({p, (al * dA + be * dB) / p,
                        -(t.exponent * (al * dA * dA + be * dB * dB) + al * be * (dA - dB) * (dA - dB)) / p,
                        t.coefficient, t.power});
        }
        // |sum_m Pa_m Pb_m| <= 4 pi max|chi_a| max|chi_b| on the sphere, |r u - A| <= r + dA
        radial_sum(rt, la + lb, std::max(dA, dB), nval, atol, R.data(), s.v[7], &s.v[8], eval, split);
        for (std::size_t e = 0; e < nval; ++e) G[e] += R[e];
      }

      // ---- contraction
      const auto accumulate = [&](const ShellView& sa, const ShellView& sb, int nca, int ncb, const double* values,
                                  double* dst) {
        const std::size_t stride = static_cast<std::size_t>(sb.ncontr) * ncb;
        for (int ka = 0; ka < sa.ncontr; ++ka) {
          const double cfa = sa.coefs[ka * sa.nprim + pa];
          if (cfa == 0.0) continue;
          for (int kb = 0; kb < sb.ncontr; ++kb) {
            const double cf = cfa * sb.coefs[kb * sb.nprim + pb];
            if (cf == 0.0) continue;
            for (int ca = 0; ca < nca; ++ca) {
              double* o = dst + (static_cast<std::size_t>(ka) * nca + ca) * stride + static_cast<std::size_t>(kb) * ncb;
              const double* g = values + static_cast<std::size_t>(ca) * ncb;
              for (int cb = 0; cb < ncb; ++cb) o[cb] += cf * g[cb];
            }
          }
        }
      };
      accumulate(a, b, na, nb, G.data(), out);
      if constexpr (fused)
        accumulate(side == 0 ? *lower : a, side == 1 ? *lower : b, nla, nlb, G.data() + nab, out_lower);
    }
}

// Both sides of a gradient in one pass (cart_block_deriv): per primitive pair and channel one radial integral whose
// values are the four blocks [a+ b][a- b][a b+][a b-], and per radial node one projection pass per shell for its
// degrees l+1, l, l-1 (one set of points, weights and monomial powers, on the rule of degree l+1 + channel).
// Requires both functions off the ECP centre and the local part empty or Gaussian (checked by the caller).
void cart_block_deriv_impl(const ShellView& a, const ShellView& b, const ShellView& ap, const ShellView& am,
                           const ShellView& bp, const ShellView& bm, const EcpPotential& pot, const double* C,
                           double* const* out, Scratch& s) {
  const int la = a.l, lb = b.l;
  const int na = ncart(la), nb = ncart(lb), nap = ncart(la + 1), nbp = ncart(lb + 1);
  const int nam = la > 0 ? ncart(la - 1) : 0, nbm = lb > 0 ? ncart(lb - 1) : 0;
  const std::size_t e0 = static_cast<std::size_t>(nap) * nb, e1 = e0 + static_cast<std::size_t>(nam) * nb,
                    e2 = e1 + static_cast<std::size_t>(na) * nbp, nval = e2 + static_cast<std::size_t>(na) * nbm;
  if (!pot.local.empty()) {
    kernel::Workspace::Scope scope(s.local);
    const std::size_t n = pot.local.size();
    double* exponents = s.local.alloc(n);
    double* coefficients = s.local.alloc(n);
    for (std::size_t k = 0; k < n; ++k) {
      exponents[k] = pot.local[k].exponent;
      coefficients[k] = pot.local[k].coefficient;
    }
    const ShellView potential{0, static_cast<int>(n), 1, -1, C, exponents, coefficients, 0, 1, 1};
    local_gaussian(ap, b, potential, out[0], s.local);
    if (la > 0) local_gaussian(am, b, potential, out[1], s.local);
    local_gaussian(a, bp, potential, out[2], s.local);
    if (lb > 0) local_gaussian(a, bm, potential, out[3], s.local);
    if (std::all_of(pot.semilocal.begin(), pot.semilocal.end(), [](const auto& terms) { return terms.empty(); }))
      return;
  }
  double Ap[3], Bp[3];
  for (int d = 0; d < 3; ++d) {
    Ap[d] = a.center[d] - C[d];
    Bp[d] = b.center[d] - C[d];
  }
  const double dA = norm3(Ap), dB = norm3(Bp);
  Frame FA, FB;
  FA.set(Ap, dA);
  FB.set(Bp, dB);
  const int L = pot.lmax;
  std::vector<double>& G = s.v[0];
  std::vector<double>& R = s.v[1];
  // projections of a (degrees la+1, la, la-1) and b; s.v[6] and s.v[11] belong to project_groups
  std::vector<double>&Vap = s.v[2], &Va = s.v[3], &Vam = s.v[5], &Vbp = s.v[12], &Vb = s.v[13], &Vbm = s.v[14];
  G.assign(nval, 0.0);
  R.assign(nval, 0.0);
  std::vector<RTerm> rt;
  constexpr double kInf = std::numeric_limits<double>::infinity();
  for (int pa = 0; pa < a.nprim; ++pa)
    for (int pb = 0; pb < b.nprim; ++pb) {
      const double al = a.exps[pa], be = b.exps[pb];
      // largest coefficient products per side: the absolute tolerances of that side's blocks (as two calls would)
      double cm[2] = {0.0, 0.0};
      const auto weight_bound = [&](const ShellView& sa, const ShellView& sb, double& c) {
        for (int ka = 0; ka < sa.ncontr; ++ka)
          for (int kb = 0; kb < sb.ncontr; ++kb) c = std::max(c, std::abs(sa.coefs[ka * sa.nprim + pa] * sb.coefs[kb * sb.nprim + pb]));
      };
      weight_bound(ap, b, cm[0]);
      if (la > 0) weight_bound(am, b, cm[0]);
      weight_bound(a, bp, cm[1]);
      if (lb > 0) weight_bound(a, bm, cm[1]);
      if (cm[0] == 0.0 && cm[1] == 0.0) continue;
      const double at0 = cm[0] > 0.0 ? kAbsTol / cm[0] : kInf, at1 = cm[1] > 0.0 ? kAbsTol / cm[1] : kInf;
      const Seg seg[4] = {{e0, at0}, {e1, at0}, {e2, at1}, {nval, at1}};
      std::fill(G.begin(), G.end(), 0.0);
      for (int l = 0; l < L; ++l) {
        const std::vector<EcpTerm>& terms = pot.semilocal[static_cast<std::size_t>(l)];
        if (terms.empty()) continue;
        const std::size_t nm = static_cast<std::size_t>(2 * l + 1);
        Vap.resize(2 * static_cast<std::size_t>(nap) * nm);
        Va.resize(2 * static_cast<std::size_t>(na) * nm);
        Vam.resize(2 * nm * static_cast<std::size_t>(std::max(nam, 1)));
        // b side in the transposed layout (scaled_transposed; project_groups writes it so)
        Vbp.resize(2 * nm * pad_points(static_cast<std::size_t>(nbp)));
        Vb.resize(2 * nm * pad_points(static_cast<std::size_t>(nb)));
        Vbm.resize(2 * nm * pad_points(static_cast<std::size_t>(std::max(nbm, 1))));
        auto eval = [&](const Node& node, double f, double fa, double* acc, double* absacc) {
          const double r = node.r;
          const auto project3 = [&](int lsh, double d, const Frame& F, double alpha, double* P1, double* P0,
                                    double* Pm, unsigned tr) {
            const double rho = node.offset(d);
            if (lsh > 0) {
              const int deg[3] = {lsh + 1, lsh, lsh - 1};
              double* const o[3] = {P1, P0, Pm};
              project_groups<3>(deg, d, F, r, rho, alpha, l, s, o, tr);
            } else {
              const int deg[2] = {1, 0};
              double* const o[2] = {P1, P0};
              project_groups<2>(deg, d, F, r, rho, alpha, l, s, o, tr);
            }
          };
          project3(la, dA, FA, al, Vap.data(), Va.data(), Vam.data(), 0u);
          project3(lb, dB, FB, be, Vbp.data(), Vb.data(), Vbm.data(), 7u);
          add_projection_product(Vap.data(), Vb.data(), static_cast<std::size_t>(nap), static_cast<std::size_t>(nb), nm, f, fa, acc, absacc);
          if (la > 0) add_projection_product(Vam.data(), Vb.data(), static_cast<std::size_t>(nam), static_cast<std::size_t>(nb), nm, f, fa, acc + e0, absacc + e0);
          add_projection_product(Va.data(), Vbp.data(), static_cast<std::size_t>(na), static_cast<std::size_t>(nbp), nm, f, fa, acc + e1, absacc + e1);
          if (lb > 0)
            add_projection_product(Va.data(), Vbm.data(), static_cast<std::size_t>(na), static_cast<std::size_t>(nbm), nm, f, fa, acc + e2, absacc + e2);
        };
        rt.clear();
        for (const EcpTerm& t : terms) {
          const double p = t.exponent + al + be;
          rt.push_back({p, (al * dA + be * dB) / p,
                        -(t.exponent * (al * dA * dA + be * dB * dB) + al * be * (dA - dB) * (dA - dB)) / p,
                        t.coefficient, t.power});
        }
        radial_sum(rt, la + lb + 1, la > 0 || lb > 0, std::max(dA, dB), nval, seg, 4, R.data(), s.v[7], &s.v[8], eval);
        for (std::size_t e = 0; e < nval; ++e) G[e] += R[e];
      }
      accumulate_pair(ap, b, pa, pb, G.data(), out[0]);
      if (la > 0) accumulate_pair(am, b, pa, pb, G.data() + e0, out[1]);
      accumulate_pair(a, bp, pa, pb, G.data() + e1, out[2]);
      if (lb > 0) accumulate_pair(a, bm, pa, pb, G.data() + e2, out[3]);
    }
}

// Second derivatives in one pass (cart_block_hess): per primitive pair and channel one radial integral whose values
// are the nine primitive blocks of degrees (shell group k of a has degree la + 2 - k, of b lb + 2 - k)
//     V0 (la+2, lb)  V1 (la, lb)  V2 (la-2, lb)  V3 (la+1, lb+1)  V4 (la+1, lb-1)  V5 (la-1, lb+1)  V6 (la-1, lb-1)
//     V7 (la, lb+2)  V8 (la, lb-2)                                     (blocks with a negative degree are empty)
// each a segment of its own in the convergence test, and per radial node one projection pass per shell for its degrees
// l+2 .. l-2 (one set of points, weights and monomial powers, on the rule of degree l+2 + channel). V1 is accumulated
// twice, with the views of the a0 and b0 outputs. Requires both functions off the ECP centre and the local part empty
// or Gaussian (checked by the caller).
constexpr int kHessGa[9] = {0, 2, 4, 1, 1, 3, 3, 2, 2};  // group of a of value block V
constexpr int kHessGb[9] = {2, 2, 2, 1, 3, 1, 3, 0, 4};  // group of b
constexpr int kHessOut[9] = {0, 1, 2, 3, 4, 5, 6, 7, 9};  // output of V (V1 also goes to output 8)
void cart_block_hess_impl(const ShellView& a, const ShellView& b, const ShellView* va, const ShellView* vb,
                          const EcpPotential& pot, const double* C, double* const* out, Scratch& s) {
  const int la = a.l, lb = b.l;
  const auto nc = [](int l) { return l >= 0 ? ncart(l) : 0; };
  // views of output o: A side (a group) and B side (b group); group 2 of the other side is the original shell
  const ShellView* oa[10] = {&va[0], &va[2], &va[4], &va[1], &va[1], &va[3], &va[3], &a, &a, &a};
  const ShellView* ob[10] = {&b, &b, &b, &vb[1], &vb[3], &vb[1], &vb[3], &vb[0], &vb[2], &vb[4]};
  bool present[10];
  for (int o = 0; o < 10; ++o) present[o] = oa[o]->l >= 0 && ob[o]->l >= 0;
  std::size_t off[10];
  off[0] = 0;
  for (int v = 0; v < 9; ++v)
    off[v + 1] = off[v] + static_cast<std::size_t>(nc(la + 2 - kHessGa[v])) * static_cast<std::size_t>(nc(lb + 2 - kHessGb[v]));
  const std::size_t nval = off[9];
  if (!pot.local.empty()) {
    kernel::Workspace::Scope scope(s.local);
    const std::size_t n = pot.local.size();
    double* exponents = s.local.alloc(n);
    double* coefficients = s.local.alloc(n);
    for (std::size_t k = 0; k < n; ++k) {
      exponents[k] = pot.local[k].exponent;
      coefficients[k] = pot.local[k].coefficient;
    }
    const ShellView potential{0, static_cast<int>(n), 1, -1, C, exponents, coefficients, 0, 1, 1};
    for (int o = 0; o < 10; ++o)
      if (present[o]) local_gaussian(*oa[o], *ob[o], potential, out[o], s.local);
    if (std::all_of(pot.semilocal.begin(), pot.semilocal.end(), [](const auto& terms) { return terms.empty(); }))
      return;
  }
  double Ap[3], Bp[3];
  for (int d = 0; d < 3; ++d) {
    Ap[d] = a.center[d] - C[d];
    Bp[d] = b.center[d] - C[d];
  }
  const double dA = norm3(Ap), dB = norm3(Bp);
  Frame FA, FB;
  FA.set(Ap, dA);
  FB.set(Bp, dB);
  const int L = pot.lmax;
  const int nga = std::min(5, la + 3), ngb = std::min(5, lb + 3);
  // the lowest degree present: la + lb - 2 (V2, V6 or V8) if la + lb >= 2, else la + lb (V1)
  const int lower = la + lb >= 2 ? 2 : 1;
  std::vector<double>& G = s.v[0];
  std::vector<double>& R = s.v[1];
  G.assign(nval, 0.0);
  R.assign(nval, 0.0);
  std::vector<RTerm> rt;
  constexpr double kInf = std::numeric_limits<double>::infinity();
  for (int pa = 0; pa < a.nprim; ++pa)
    for (int pb = 0; pb < b.nprim; ++pb) {
      const double al = a.exps[pa], be = b.exps[pb];
      // largest coefficient products of the AA, AB and BB outputs: the absolute tolerances of their blocks
      double cm[3] = {0.0, 0.0, 0.0};
      for (int o = 0; o < 10; ++o) {
        if (!present[o]) continue;
        const ShellView &sa = *oa[o], &sb = *ob[o];
        double& c = cm[o < 3 ? 0 : o < 7 ? 1 : 2];
        for (int ka = 0; ka < sa.ncontr; ++ka)
          for (int kb = 0; kb < sb.ncontr; ++kb)
            c = std::max(c, std::abs(sa.coefs[ka * sa.nprim + pa] * sb.coefs[kb * sb.nprim + pb]));
      }
      if (cm[0] == 0.0 && cm[1] == 0.0 && cm[2] == 0.0) continue;
      const double atA = cm[0] > 0.0 ? kAbsTol / cm[0] : kInf, atAB = cm[1] > 0.0 ? kAbsTol / cm[1] : kInf,
                   atB = cm[2] > 0.0 ? kAbsTol / cm[2] : kInf;
      const double vtol[9] = {atA, std::min(atA, atB), atA, atAB, atAB, atAB, atAB, atB, atB};
      Seg seg[9];
      for (int v = 0; v < 9; ++v) seg[v] = {off[v + 1], vtol[v]};
      std::fill(G.begin(), G.end(), 0.0);
      for (int l = 0; l < L; ++l) {
        const std::vector<EcpTerm>& terms = pot.semilocal[static_cast<std::size_t>(l)];
        if (terms.empty()) continue;
        const std::size_t nm = static_cast<std::size_t>(2 * l + 1);
        double* Pa[5] = {};
        double* Pb[5] = {};
        for (int k = 0; k < 5; ++k) {
          s.hv[k].resize(2 * nm * static_cast<std::size_t>(std::max(nc(la + 2 - k), 1)));
          s.hv[5 + k].resize(2 * nm * pad_points(static_cast<std::size_t>(std::max(nc(lb + 2 - k), 1))));  // transposed
          Pa[k] = s.hv[k].data();
          Pb[k] = s.hv[5 + k].data();
        }
        auto eval = [&](const Node& node, double f, double fa, double* acc, double* absacc) {
          const double r = node.r;
          const auto project = [&](int lsh, int ng, double d, const Frame& F, double alpha, double* const* P,
                                   unsigned tr) {
            const int deg[5] = {lsh + 2, lsh + 1, lsh, lsh - 1, lsh - 2};
            const double rho = node.offset(d);  // r - d without cancellation (Node)
            if (ng == 5) project_groups<5>(deg, d, F, r, rho, alpha, l, s, P, tr);
            else if (ng == 4) project_groups<4>(deg, d, F, r, rho, alpha, l, s, P, tr);
            else project_groups<3>(deg, d, F, r, rho, alpha, l, s, P, tr);
          };
          project(la, nga, dA, FA, al, Pa, 0u);
          project(lb, ngb, dB, FB, be, Pb, 31u);  // b side in the transposed layout
          for (int gb = 0; gb < ngb; ++gb) {  // per group of b: every value block that uses it
            const std::size_t nbs = static_cast<std::size_t>(nc(lb + 2 - gb));
            for (int v = 0; v < 9; ++v) {
              if (kHessGb[v] != gb || kHessGa[v] >= nga) continue;
              const std::size_t nas = static_cast<std::size_t>(nc(la + 2 - kHessGa[v]));
              add_projection_product(Pa[kHessGa[v]], Pb[gb], nas, nbs, nm, f, fa, acc + off[v], absacc + off[v]);
            }
          }
        };
        rt.clear();
        for (const EcpTerm& t : terms) {
          const double p = t.exponent + al + be;
          rt.push_back({p, (al * dA + be * dB) / p,
                        -(t.exponent * (al * dA * dA + be * dB * dB) + al * be * (dA - dB) * (dA - dB)) / p,
                        t.coefficient, t.power});
        }
        radial_sum(rt, la + lb + 2, lower, std::max(dA, dB), nval, seg, 9, R.data(), s.v[7], &s.v[8], eval);
        for (std::size_t e = 0; e < nval; ++e) G[e] += R[e];
      }
      for (int v = 0; v < 9; ++v) {
        const int o = kHessOut[v];
        if (!present[o]) continue;
        accumulate_pair(*oa[o], *ob[o], pa, pb, G.data() + off[v], out[o]);
        if (v == 1) accumulate_pair(*oa[8], *ob[8], pa, pb, G.data() + off[v], out[8]);
      }
    }
}
}  // namespace

void cart_block(const ShellView& a, const ShellView& b, const EcpPotential& pot, const double* C, double* out,
                Scratch& s) {
  cart_block_impl(a, b, pot, C, out, s);
}

void cart_block_shifted(const ShellView& a, const ShellView& b, const ShellView& lower, int side, const EcpPotential& pot,
                        const double* C, double* out, double* out_lower, Scratch& s) {
  if (side == 0)
    cart_block_impl<0>(a, b, pot, C, out, s, &lower, out_lower);
  else
    cart_block_impl<1>(a, b, pot, C, out, s, &lower, out_lower);
}

void cart_block_deriv(const ShellView& a, const ShellView& b, const ShellView& a_plus, const ShellView& a_minus,
                      const ShellView& b_plus, const ShellView& b_minus, const EcpPotential& pot, const double* C,
                      double* const* out, Scratch& s) {
  double Ap[3], Bp[3];
  for (int d = 0; d < 3; ++d) {
    Ap[d] = a.center[d] - C[d];
    Bp[d] = b.center[d] - C[d];
  }
  const bool off_centre = norm3(Ap) > 0.0 && norm3(Bp) > 0.0;
  const bool local_ok = pot.local.empty() || (gaussian_local_part(a_plus, b, a.l + 1, b.l, pot) &&
                                              gaussian_local_part(a, b_plus, a.l, b.l + 1, pot));
  if (off_centre && local_ok && a.l + 1 <= kMaxShellL && b.l + 1 <= kMaxShellL) {
    cart_block_deriv_impl(a, b, a_plus, a_minus, b_plus, b_minus, pot, C, out, s);
    return;
  }
  // one call per side (the on-centre projections and the numerical local part live there)
  if (a.l > 0) cart_block_shifted(a_plus, b, a_minus, 0, pot, C, out[0], out[1], s);
  else cart_block(a_plus, b, pot, C, out[0], s);
  if (b.l > 0) cart_block_shifted(a, b_plus, b_minus, 1, pot, C, out[2], out[3], s);
  else cart_block(a, b_plus, pot, C, out[2], s);
}

void cart_block_hess(const ShellView& a, const ShellView& b, const ShellView* va, const ShellView* vb, int mask,
                     const EcpPotential& pot, const double* C, double* const* out, Scratch& s) {
  const int la = a.l, lb = b.l;
  if (la + 2 > kMaxShellL || lb + 2 > kMaxShellL) throw std::invalid_argument("bite::ecp: shell l too large");
  double Ap[3], Bp[3];
  for (int d = 0; d < 3; ++d) {
    Ap[d] = a.center[d] - C[d];
    Bp[d] = b.center[d] - C[d];
  }
  if (mask == 7 && norm3(Ap) > 0.0 && norm3(Bp) > 0.0 &&
      (pot.local.empty() ||
       (gaussian_local_part(va[0], b, la + 2, lb, pot) && gaussian_local_part(a, vb[0], la, lb + 2, pot)))) {
    cart_block_hess_impl(a, b, va, vb, pot, C, out, s);
    return;
  }
  // one call per pair of degrees two apart (the on-centre projections and the numerical local part live there)
  const auto pair = [&](const ShellView& x, const ShellView& y, const ShellView& lower, int side, double* o,
                        double* o_lower) {
    if (lower.l >= 0) cart_block_shifted(x, y, lower, side, pot, C, o, o_lower, s);
    else cart_block(x, y, pot, C, o, s);
  };
  if (mask & 1) {
    pair(va[0], b, va[2], 0, out[0], out[1]);
    if (la >= 2) cart_block(va[4], b, pot, C, out[2], s);
  }
  if (mask & 2) {
    pair(va[1], vb[1], vb[3], 1, out[3], out[4]);
    if (la >= 1) pair(va[3], vb[1], vb[3], 1, out[5], out[6]);
  }
  if (mask & 4) {
    pair(a, vb[0], vb[2], 1, out[7], out[8]);
    if (lb >= 2) cart_block(a, vb[4], pot, C, out[9], s);
  }
}

}  // namespace bite::ecpk
