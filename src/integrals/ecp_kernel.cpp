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
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "integrals/kernels.hpp"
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
// Rounding noise of the angular sums sits at a few 1e-15 of the relative scale.
constexpr double kRadTol = 1e-13;
constexpr double kAbsTol = 1e-15;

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
// depend only on the frame, l, D and the number n of w points, not on r or the exponent; the table (per point X, Y,
// Y_lm, |Y_lm|) is built once per key and kept in s.ang. Same points, weights and summation order as project():
// the result is bit-identical (|f y| = |f| |y| exactly). The Gauss-Laguerre branch (w = t/x) is evaluated directly.
constexpr std::size_t kAngCacheMax = std::size_t{1} << 23;  // doubles (64 MiB per thread); cleared when exceeded

const std::vector<double>& ang_table(Scratch& s, const Frame& F, int l, int D, int n) {
  AngKey key{{std::bit_cast<std::uint64_t>(F.n[0]), std::bit_cast<std::uint64_t>(F.n[1]),
              std::bit_cast<std::uint64_t>(F.n[2])},
             l, D, n};
  if (auto it = s.ang.find(key); it != s.ang.end()) return it->second;
  const Tables& T = tables();
  const int np = D + 1, nm = 2 * l + 1;
  const std::size_t stride = 2 + 2 * static_cast<std::size_t>(nm);
  std::vector<double> t(static_cast<std::size_t>(n) * static_cast<std::size_t>(np) * stride);
  double Y[kMaxLmax * kMaxLmax];
  double* o = t.data();
  for (int i = 0; i < n; ++i) {
    const double w = T.wx[n][static_cast<std::size_t>(i)];
    const double sq = std::sqrt(std::max(0.0, w * (2.0 - w)));
    for (int j = 0; j < np; ++j, o += stride) {
      const double X = sq * T.cph[np][static_cast<std::size_t>(j)], Yv = sq * T.sph[np][static_cast<std::size_t>(j)];
      double u[3];
      for (int k = 0; k < 3; ++k) u[k] = X * F.e1[k] + Yv * F.e2[k] + (1.0 - w) * F.n[k];
      real_ylm(l, u[0], u[1], u[2], Y);
      o[0] = X;
      o[1] = Yv;
      for (int m = 0; m < nm; ++m) {
        o[2 + m] = Y[l * l + m];
        o[2 + nm + m] = std::abs(Y[l * l + m]);
      }
    }
  }
  if (s.ang_doubles + t.size() > kAngCacheMax) {
    s.ang.clear();
    s.ang_doubles = 0;
  }
  s.ang_doubles += t.size();
  return s.ang.emplace(key, std::move(t)).first->second;
}

template <bool lowered = false>
void project_cached(int lsh, double d, const Frame& F, double r, double alpha, int l, Scratch& s, double* P,
                    double* lower = nullptr) {
  const Tables& T = tables();
  const int nc = ncart(lsh), nm = 2 * l + 1, D = lsh + l, np = D + 1;
  const double x = 2.0 * alpha * d * r, dphi = 2.0 * kPi / np, rho = r - d;
  std::fill(P, P + 2 * nc * nm, 0.0);
  double* Pabs = P + nc * nm;
  const int nl = lowered ? ncart(lsh - 2) : 0;
  if constexpr (lowered) std::fill(lower, lower + 2 * nl * nm, 0.0);
  double mono[(kMaxShellL + 1) * (kMaxShellL + 2) / 2];
  auto point = [&](double X, double Yv, double w, double wt, const double* y, const double* ya) {
    const double z = rho - r * w;
    double v[3];
    for (int k = 0; k < 3; ++k) v[k] = r * X * F.e1[k] + r * Yv * F.e2[k] + z * F.n[k];
    monomials(lsh, v, mono);
    for (int c = 0; c < nc; ++c) {
      add_angular_point<true>(wt * mono[c], y, ya, nm, P + c * nm, Pabs + c * nm);
    }
    if constexpr (lowered) {
      monomials(lsh - 2, v, mono);
      for (int c = 0; c < nl; ++c)
        add_angular_point<true>(wt * mono[c], y, ya, nm, lower + c * nm, lower + (nl + c) * nm);
    }
  };
  if (x >= D + 25.0) {
    const int n = D / 2 + 1;
    double Y[kMaxLmax * kMaxLmax], ya[2 * kMaxLmax - 1];
    for (int i = 0; i < n; ++i) {
      const double w = T.lx[n][static_cast<std::size_t>(i)] / x, wt = T.lw[n][static_cast<std::size_t>(i)] / x * dphi;
      const double sq = std::sqrt(std::max(0.0, w * (2.0 - w)));
      for (int j = 0; j < np; ++j) {
        const double X = sq * T.cph[np][static_cast<std::size_t>(j)], Yv = sq * T.sph[np][static_cast<std::size_t>(j)];
        double u[3];
        for (int k = 0; k < 3; ++k) u[k] = X * F.e1[k] + Yv * F.e2[k] + (1.0 - w) * F.n[k];
        real_ylm(l, u[0], u[1], u[2], Y);
        for (int m = 0; m < nm; ++m) ya[m] = std::abs(Y[l * l + m]);
        point(X, Yv, w, wt, Y + l * l, ya);
      }
    }
  } else {
    const int n = std::min(kNw, D / 2 + 1 + static_cast<int>(std::ceil(8.0 + 1.2 * x)));
    const std::vector<double>& t = ang_table(s, F, l, D, n);
    const std::size_t stride = 2 + 2 * static_cast<std::size_t>(nm);
    const double* e = t.data();
    for (int i = 0; i < n; ++i) {
      const double w = T.wx[n][static_cast<std::size_t>(i)];
      const double wt = T.ww[n][static_cast<std::size_t>(i)] * std::exp(-x * w) * dphi;
      for (int j = 0; j < np; ++j, e += stride) point(e[0], e[1], w, wt, e + 2, e + 2 + nm);
    }
  }
}

// One term c r^npow exp(E0 - p (r - r0)^2) of a radial weight (ECP term times the Gaussian factors of a, b).
struct RTerm {
  double p, r0, E0, coef;
  int npow;
};

// Radial integral over [0, inf) of  sum_t c_t r^npow_t exp(E0_t - p_t (r - r0_t)^2) v(r)  for a vector v of nval
// values; eval(r, f, fa, acc, absacc) adds f v(r) to acc and fa times a bound of |v(r)| to absacc (fa >= |f|). M
// bounds the polynomial degree of v. The interval is the union of the intervals where r^(M+npow) exp(-p (r-r0)^2)
// exceeds exp(-60) of its maximum; Gauss-Legendre rules of 32, 64, ... (at most 32 << (levels-1)) points until two
// agree to kRadTol of the largest absolute contribution plus atol. Negligible integrals are skipped (zeros) before
// any evaluation: |v(r)| <= 4 pi (r + dext)^M (see the callers), so
//     |res| <= B = sum_t |c_t| hi^npow_t exp(E0_t) sqrt(pi/p_t) 4 pi (hi + dext)^M,
// and B <= atol / 100 gives zeros. res (nval) is overwritten. Returns false if not converged (*last: the last
// relative change).
template <class Eval>
bool radial(const RTerm* terms, std::size_t nt, int M, double dext, std::size_t nval, double* res, int levels,
            double atol, std::vector<double>& prev, std::vector<double>& cur, std::vector<double>& absv, double* last,
            std::size_t split, Eval&& eval) {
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
    if (split) include_degree(M - 2);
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
    const int degree = split && rbound < 1.0 ? M - 2 : M;
    B *= 4.0 * kPi * std::pow(rbound, degree);
    if (B <= 0.01 * atol) return true;  // negligible: exact zeros
  }
  const double mid = 0.5 * (hi + lo), half = 0.5 * (hi - lo);
  const Tables& T = tables();
  prev.assign(nval, 0.0);
  for (int lev = 0; lev < levels; ++lev) {
    cur.assign(nval, 0.0);
    absv.assign(nval, 0.0);
    const std::vector<double>& X = T.rx[lev];
    const std::vector<double>& W = T.rw[lev];
    for (std::size_t i = 0; i < X.size(); ++i) {
      const double r = mid + half * X[i];
      double f = 0.0, fa = 0.0;
      for (std::size_t k = 0; k < nt; ++k) {
        const RTerm& t = terms[k];
        if (t.E0 < -1000.0 || t.coef == 0.0) continue;
        double e = t.coef * std::exp(t.E0 - t.p * (r - t.r0) * (r - t.r0));
        if (t.npow == 1) e *= r;
        else if (t.npow == 2) e *= r * r;
        f += e;
        fa += std::abs(e);
      }
      if (fa == 0.0) continue;
      eval(r, half * W[i] * f, half * W[i] * fa, cur.data(), absv.data());
    }
    if (lev > 0) {
      *last = 0.0;
      const auto converged = [&](std::size_t begin, std::size_t end) {
        double dmax = 0.0, amax = 0.0;
        for (std::size_t e = begin; e < end; ++e) {
          dmax = std::max(dmax, std::abs(cur[e] - prev[e]));
          amax = std::max(amax, absv[e]);
        }
        if (amax > 0.0) *last = std::max(*last, dmax / amax);
        return dmax <= kRadTol * amax + atol;
      };
      if (converged(0, split ? split : nval) && (!split || converged(split, nval))) {
        std::copy(cur.begin(), cur.end(), res);
        return true;
      }
    }
    prev.swap(cur);
  }
  return false;
}

// All terms of one radial function on one grid (up to 256 points); terms whose envelopes differ too much for that
// fall back to one grid per term (up to 1024 points). res is overwritten; std::runtime_error if that fails too.
template <class Eval>
void radial_sum(const std::vector<RTerm>& terms, int M, double dext, std::size_t nval, double atol, double* res,
                std::vector<double>& tmp, std::vector<double>* buf, Eval&& eval, std::size_t split = 0) {
  double last = 0.0;
  if (radial(terms.data(), terms.size(), M, dext, nval, res, 4, atol, buf[0], buf[1], buf[2], &last, split, eval)) return;
  const double at = atol / static_cast<double>(terms.size());  // the per-term errors add up
  std::fill(res, res + nval, 0.0);
  tmp.resize(nval);
  for (const RTerm& t : terms) {
    if (!radial(&t, 1, M, dext, nval, tmp.data(), kRadLevels, at, buf[0], buf[1], buf[2], &last, split, eval)) {
      char msg[200];
      std::snprintf(msg, sizeof msg,
                    "bite::ecp: radial quadrature did not converge with 1024 points (p = %.6g, r0 = %.6g, M = %d, "
                    "last relative change %.3g)",
                    t.p, t.r0, M, last);
      throw std::runtime_error(msg);
    }
    for (std::size_t e = 0; e < nval; ++e) res[e] += tmp[e];
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
void real_ylm(int L, double x, double y, double z, double* out) {
  double cm[kMaxDeg + 1], sm[kMaxDeg + 1];
  cm[0] = 1.0;
  sm[0] = 0.0;
  for (int m = 0; m < L; ++m) {
    cm[m + 1] = x * cm[m] - y * sm[m];
    sm[m + 1] = x * sm[m] + y * cm[m];
  }
  struct Norms {  // sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!), times sqrt(2) for m > 0
    double v[kMaxDeg + 1][kMaxDeg + 1] = {};
    Norms() {
      for (int l = 0; l <= kMaxDeg; ++l)
        for (int m = 0; m <= l; ++m) {
          double rr = (2.0 * l + 1.0) / (4.0 * kPi);
          for (int k = l - m + 1; k <= l + m; ++k) rr /= k;
          v[l][m] = m == 0 ? std::sqrt(rr) : std::sqrt(2.0) * std::sqrt(rr);
        }
    }
  };
  static const Norms N;
  double qmm = 1.0;  // (2m-1)!!
  for (int m = 0; m <= L; ++m) {
    if (m > 0) qmm *= 2.0 * m - 1.0;
    double q2 = 0.0, q1 = 0.0;
    for (int l = m; l <= L; ++l) {
      double q;
      if (l == m) q = qmm;
      else if (l == m + 1) q = (2.0 * m + 1.0) * z * qmm;
      else q = ((2.0 * l - 1.0) * z * q1 - (l + m - 1.0) * q2) / (l - m);
      q2 = q1;
      q1 = q;
      const double nq = N.v[l][m] * q;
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
  const std::size_t pair_count = static_cast<std::size_t>(a.nprim) * b.nprim;
  const std::size_t pair_stride = (pair_count + 7) & ~std::size_t{7};
  const std::size_t max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
  const bool gaussian_local = !pot.local.empty() && la <= max_angular_momentum && lb <= max_angular_momentum &&
                              pair_stride > 0 && pot.local.size() <= max_int / pair_stride &&
                              static_cast<std::size_t>(a.ncontr) <= max_int / static_cast<std::size_t>(b.ncontr) &&
                              std::all_of(pot.local.begin(), pot.local.end(),
                                          [](const EcpTerm& t) { return t.power == 2; });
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
        auto eval = [&](double r, double f, double fa, double* acc, double* absacc) {
          rule.build(la + lb, 2.0 * q * dQ * r);
          std::fill(nd.begin(), nd.end(), 0.0);
          const double rho = r - dQ;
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
        Pa.assign(2 * nam, 0.0);
        Pb.assign(2 * nbm, 0.0);
        if constexpr (fused) Pl.resize(2 * nlm);
        auto eval = [&](double r, double f, double fa, double* acc, double* absacc) {
          if (dA == 0.0) {
            const double rl = std::pow(r, la);
            const std::vector<double>& o = one_a[static_cast<std::size_t>(l)];
            for (std::size_t i = 0; i < 2 * nam; ++i) Pa[i] = rl * o[i];
          } else {
            project_cached<side == 0>(la, dA, FA, r, al, l, s, Pa.data(), Pl.data());
          }
          if (dB == 0.0) {
            const double rl = std::pow(r, lb);
            const std::vector<double>& o = one_b[static_cast<std::size_t>(l)];
            for (std::size_t i = 0; i < 2 * nbm; ++i) Pb[i] = rl * o[i];
          } else {
            project_cached<side == 1>(lb, dB, FB, r, be, l, s, Pb.data(), Pl.data());
          }
          const auto add_projection_product = [&](const double* pa_val, const double* pb_val, int nca, int ncb,
                                                  std::size_t off) {
            const std::size_t na_sz = static_cast<std::size_t>(nca), nb_sz = static_cast<std::size_t>(ncb);
            for (std::size_t ca = 0; ca < na_sz; ++ca)
              for (std::size_t cb = 0; cb < nb_sz; ++cb) {
                double v = 0.0, va = 0.0;
                for (std::size_t m = 0; m < nm; ++m) {
                  v += pa_val[ca * nm + m] * pb_val[cb * nm + m];
                  va += pa_val[(na_sz + ca) * nm + m] * pb_val[(nb_sz + cb) * nm + m];
                }
                acc[off + ca * nb_sz + cb] += f * v;
                absacc[off + ca * nb_sz + cb] += fa * va;
              }
          };
          add_projection_product(Pa.data(), Pb.data(), na, nb, 0);
          if constexpr (fused) {
            if (!one_lower.empty()) {
              const double rl = std::pow(r, lower->l);
              const auto& o = one_lower[static_cast<std::size_t>(l)];
              for (std::size_t i = 0; i < 2 * nlm; ++i) Pl[i] = rl * o[i];
            }
            add_projection_product(side == 0 ? Pl.data() : Pa.data(), side == 1 ? Pl.data() : Pb.data(), nla, nlb, nab);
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

}  // namespace bite::ecpk
