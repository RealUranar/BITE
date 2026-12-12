// Basis-function values on grid points (bite/grid.hpp), no external reference:
//  * quadrature of chi_mu chi_nu and of -1/2 chi_mu lap(chi_nu) on a uniform grid reproduces overlap() and
//    kinetic() (the trapezoid rule is exact to rounding for Gaussians at this spacing): checks values,
//    normalisation, function order, cart->sph and the second derivatives against the integral code;
//  * finite differences in the grid point: gradient from values, second derivatives from the gradient;
//  * shell subsets are columns of the full result; nothing exceeds the threshold outside ao_shell_radii;
//  * deriv 3: five-point differences of deriv 2 (every parent of each mixed component: symmetry), closed forms
//    for single s / p / d primitives, orders 0..2 bit-identical prefixes of order 3, 1 vs 8 threads bit-identical.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include "common/portable_random.hpp"
#include <stdexcept>
#include <vector>

#include "common/random_shells.hpp"
#include "bite/drivers.hpp"
#include "bite/grid.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

Basis smooth_basis(Angular ang) {
  // exponents 0.4 .. 2.5 so that a grid of spacing 0.2 in [-9, 9]^3 integrates every product exactly
  std::vector<Shell> sh;
  sh.push_back({0, {0.3, -0.2, 0.5}, {2.5, 0.9, 0.4}, {0.3, 0.5, 0.4, -0.2, 0.1, 0.9}, 2, 0});
  sh.push_back({1, {-0.6, 0.4, 0.1}, {1.7, 0.5}, {0.6, 0.5}, 1, 1});
  sh.push_back({2, {0.2, 0.7, -0.8}, {1.1, 0.45}, {0.7, 0.4}, 1, 2});
  sh.push_back({3, {-0.3, -0.5, 0.6}, {0.8}, {1.0}, 1, 3});
  return Basis(std::move(sh), ang);
}

}  // namespace

TEST_CASE("AO shell selection uses the bounding box and keeps touching spheres") {
  const Basis basis({{0, {0.0, 0.0, 0.0}, {1.0}, {1.0}},
                     {0, {2.0, 0.0, 0.0}, {1.0}, {1.0}},
                     {0, {2.0, 2.0, 2.0}, {1.0}, {1.0}},
                     {0, {20.0, 0.0, 0.0}, {1.0}, {1.0}}}, Angular::Cartesian);
  const std::vector<double> points{-1.0, -1.0, -1.0, 1.0, 1.0, 1.0};
  std::vector<double> radii{0.0, 1.0, 1.5, std::numeric_limits<double>::infinity()};
  const std::vector<std::size_t> expected{0, 1, 3};
  CHECK(ao_shells_in_block(basis, radii, points) == expected);
  CHECK(ao_shells_in_block(basis, radii, {}).empty());
  CHECK_THROWS_AS((void)ao_shells_in_block(basis, {}, points), std::invalid_argument);
  CHECK_THROWS_AS((void)ao_shells_in_block(basis, radii, std::span(points).first(4)), std::invalid_argument);
  const std::vector<double> invalid_point{0.0, std::numeric_limits<double>::infinity(), 0.0};
  CHECK_THROWS_AS((void)ao_shells_in_block(basis, radii, invalid_point), std::invalid_argument);
  radii[2] = -1.0;
  CHECK_THROWS_AS((void)ao_shells_in_block(basis, radii, points), std::invalid_argument);
  radii[2] = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS((void)ao_shells_in_block(basis, radii, points), std::invalid_argument);
}

TEST_CASE("AOShellPairBounds: bounds every AO pair over the block") {
  const std::vector<double> points = {-1.0, -0.5, 0.1, 0.2, 0.7, -0.9, 1.0, 0.5, -0.2, -0.1, 0.3, 0.5};
  for (Angular ang : {Angular::Cartesian, Angular::Spherical}) {
    const Basis basis = smooth_basis(ang);
    const AOShellPairBounds screen(basis);
    REQUIRE(screen.size() == 10);
    std::vector<double> bounds(screen.size()), point_bounds(screen.size());
    screen.evaluate(points, bounds);
    std::vector<double> ao(points.size() / 3 * basis.nbf());
    ao_values(basis, points.size() / 3, points.data(), 0, ao.data());
    for (std::size_t g = 0; g < points.size() / 3; ++g) {
      screen.evaluate(std::span<const double>(points).subspan(3 * g, 3), point_bounds);
      std::size_t q = 0;
      for (std::size_t i = 0; i < basis.nshell(); ++i)
        for (std::size_t j = 0; j <= i; ++j, ++q) {
          const ShellView a = basis.shell(i), b = basis.shell(j);
          const double* row = ao.data() + g * basis.nbf();
          CHECK(point_bounds[q] <= bounds[q]);
          for (int u = 0; u < a.nfunc; ++u)
            for (int v = 0; v < b.nfunc; ++v)
              CHECK(std::abs(row[a.offset + static_cast<std::size_t>(u)] *
                             row[b.offset + static_cast<std::size_t>(v)]) <= point_bounds[q] * (1.0 + 1e-13));
        }
    }

    screen.evaluate({}, bounds);
    CHECK(std::all_of(bounds.begin(), bounds.end(), [](double x) { return x == 0.0; }));
    CHECK_THROWS_AS(screen.evaluate(std::span<const double>(points).first(2), bounds), std::invalid_argument);
    CHECK_THROWS_AS(screen.evaluate(points, {}), std::invalid_argument);
    const double nonfinite[] = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
    CHECK_THROWS_AS(screen.evaluate(nonfinite, bounds), std::invalid_argument);
  }
}

TEST_CASE("AOShellPairBounds: separated s shells and a box face") {
  const AOShellPairBounds screen(Basis({{0, {-2.0, 0.0, 0.0}, {1.0}, {2.0}},
                                       {0, {2.0, 0.0, 0.0}, {1.0}, {3.0}}},
                                      Angular::Cartesian, Normalization::Raw));
  const double points[] = {-1.0, 1.0, 0.0, 1.0, 2.0, 0.0};
  double bounds[3];
  screen.evaluate(points, bounds);
  CHECK(bounds[0] == doctest::Approx(4.0 * std::exp(-4.0)));
  CHECK(bounds[1] == doctest::Approx(6.0 * std::exp(-10.0)));
  CHECK(bounds[2] == doctest::Approx(9.0 * std::exp(-4.0)));
}

TEST_CASE("AOShellPairBounds: distant and zero shells can be screened") {
  const AOShellPairBounds screen(Basis({{0, {-100.0, 0.0, 0.0}, {1.0}, {1.0}},
                                       {0, {100.0, 0.0, 0.0}, {1.0}, {1.0}},
                                       {0, {}, {1.0}, {0.0}}},
                                      Angular::Cartesian, Normalization::Raw));
  const double pts[] = {-100.0, 0.0, 0.0, 100.0, 0.0, 0.0};
  double bounds[6];
  screen.evaluate(pts, bounds);
  CHECK(bounds[0] == doctest::Approx(1.0));
  CHECK(bounds[1] > 0.0);
  CHECK(bounds[1] < 1e-14);
  CHECK(bounds[2] == doctest::Approx(1.0));
  for (int q = 3; q < 6; ++q) CHECK(bounds[q] == 0.0);
}

TEST_CASE("ao_values: grid quadrature reproduces overlap and kinetic") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = smooth_basis(ang);
    const std::size_t n = b.nbf();
    const double h = 0.2;
    const int m = 91;  // points per axis, -9 .. 9
    std::vector<double> S(n * n, 0.0), T(n * n, 0.0), pts(3 * static_cast<std::size_t>(m) * m), ao;
    const std::size_t np = static_cast<std::size_t>(m) * m;
    ao.resize(10 * np * n);
    for (int iz = 0; iz < m; ++iz) {
      for (int iy = 0; iy < m; ++iy)
        for (int ix = 0; ix < m; ++ix) {
          double* p = &pts[3 * (static_cast<std::size_t>(iy) * m + ix)];
          p[0] = -9.0 + h * ix;
          p[1] = -9.0 + h * iy;
          p[2] = -9.0 + h * iz;
        }
      ao_values(b, np, pts.data(), 2, ao.data());
      const double* v = ao.data();
      const double *xx = v + 4 * np * n, *yy = v + 7 * np * n, *zz = v + 9 * np * n;
      for (std::size_t g = 0; g < np; ++g)
        for (std::size_t i = 0; i < n; ++i) {
          const double vi = v[g * n + i];
          for (std::size_t j = 0; j < n; ++j) {
            S[i * n + j] += vi * v[g * n + j];
            T[i * n + j] += vi * (xx[g * n + j] + yy[g * n + j] + zz[g * n + j]);
          }
        }
    }
    const std::vector<double> Sref = overlap(b), Tref = kinetic(b);
    double es = 0.0, et = 0.0;
    for (std::size_t i = 0; i < n * n; ++i) {
      es = std::max(es, std::abs(S[i] * h * h * h - Sref[i]));
      et = std::max(et, std::abs(-0.5 * T[i] * h * h * h - Tref[i]));
    }
    CAPTURE(static_cast<int>(ang));
    CHECK(es < 1e-11);
    CHECK(et < 1e-10);
  }
}

TEST_CASE("ao_values: finite differences, subsets, deriv levels") {
  std::mt19937_64 rng(20261126);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, {{0, 3, 2}, {1, 2, 1}, {2, 3, 2}, {4, 2, 1}, {6, 1, 1}}, ang);
    const std::size_t n = b.nbf(), np = 7;
    bite::testing::uniform_real_distribution<double> u(-2.5, 2.5);
    std::vector<double> pts(3 * np);
    for (double& x : pts) x = u(rng);
    std::vector<double> a2(10 * np * n), a1(4 * np * n), a0(np * n);
    ao_values(b, np, pts.data(), 2, a2.data());
    ao_values(b, np, pts.data(), 1, a1.data());
    ao_values(b, np, pts.data(), 0, a0.data());
    // lower derivative levels are prefixes of the higher ones
    CHECK(std::equal(a1.begin(), a1.end(), a2.begin()));
    CHECK(std::equal(a0.begin(), a0.end(), a2.begin()));

    // central differences of level 1 give components 1..3 (from values) and 4..9 (from the gradient)
    const double h = 1e-4;
    const int second[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
    std::vector<double> pp(pts), pm(pts), fp(4 * np * n), fm(4 * np * n);
    for (int d = 0; d < 3; ++d) {
      pp = pts;
      pm = pts;
      for (std::size_t g = 0; g < np; ++g) { pp[3 * g + d] += h; pm[3 * g + d] -= h; }
      ao_values(b, np, pp.data(), 1, fp.data());
      ao_values(b, np, pm.data(), 1, fm.data());
      for (int c = 0; c < 4; ++c) {
        const int target = c == 0 ? 1 + d : second[c - 1][d];
        double err = 0.0, scale = 0.0;
        for (std::size_t i = 0; i < np * n; ++i) {
          const double an = a2[static_cast<std::size_t>(target) * np * n + i];
          err = std::max(err, std::abs((fp[c * np * n + i] - fm[c * np * n + i]) / (2 * h) - an));
          scale = std::max(scale, std::abs(an));
        }
        CAPTURE(d);
        CAPTURE(c);
        CHECK(err < 1e-4 * (1.0 + scale));
      }
    }

    // subset: columns of the full result, in list order
    const std::vector<std::size_t> list = {3, 0, 4};
    const std::size_t ns = ao_nbf(b, list);
    REQUIRE(ns == static_cast<std::size_t>(b.shell(3).nfunc + b.shell(0).nfunc + b.shell(4).nfunc));
    std::vector<double> sub(10 * np * ns);
    ao_values(b, list, np, pts.data(), 2, sub.data());
    bool same = true;
    for (int c = 0; c < 10; ++c)
      for (std::size_t g = 0; g < np; ++g) {
        std::size_t col = 0;
        for (std::size_t s : list) {
          const ShellView sv = b.shell(s);
          for (int f = 0; f < sv.nfunc; ++f, ++col)
            same = same && sub[(c * np + g) * ns + col] == a2[(c * np + g) * n + sv.offset + f];
        }
      }
    CHECK(same);
    CHECK_THROWS_AS(ao_values(b, np, pts.data(), 4, a2.data()), std::invalid_argument);
    CHECK_THROWS_AS(ao_values(b, np, pts.data(), -1, a2.data()), std::invalid_argument);
    CHECK_THROWS_AS(ao_nbf(b, std::vector<std::size_t>{99}), std::out_of_range);
  }
}

TEST_CASE("ao_values: a point's values do not depend on the block it is evaluated in") {
  // the routine is vectorised over points (tail batches padded): every point alone, and every block size,
  // must give bit-identical rows
  std::mt19937_64 rng(99);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, {{0, 4, 2}, {1, 3, 1}, {3, 2, 2}, {5, 1, 1}}, ang);
    const std::size_t n = b.nbf(), np = 11;
    bite::testing::uniform_real_distribution<double> u(-3.0, 3.0);
    std::vector<double> pts(3 * np);
    for (double& x : pts) x = u(rng);
    std::vector<double> all(10 * np * n);
    ao_values(b, np, pts.data(), 2, all.data());
    bool same = true;
    for (std::size_t first = 0; first < np; ++first)
      for (std::size_t cnt = 1; first + cnt <= np; cnt += 2) {
        std::vector<double> part(10 * cnt * n);
        ao_values(b, cnt, pts.data() + 3 * first, 2, part.data());
        for (int c = 0; c < 10; ++c)
          for (std::size_t g = 0; g < cnt; ++g)
            for (std::size_t i = 0; i < n; ++i)
              same = same && part[(c * cnt + g) * n + i] == all[(c * np + first + g) * n + i];
      }
    CHECK(same);
  }
}

TEST_CASE("ao_shell_radii: values are below the threshold outside the radius") {
  std::mt19937_64 rng(7);
  bite::testing::normal_distribution<double> n01(0.0, 1.0);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, {{0, 3, 2}, {1, 2, 1}, {3, 3, 2}, {5, 2, 1}}, ang);
    for (double thr : {1e-6, 1e-12}) {
      const std::vector<double> rad = ao_shell_radii(b, thr);
      for (std::size_t s = 0; s < b.nshell(); ++s) {
        const ShellView sv = b.shell(s);
        REQUIRE(rad[s] > 0.0);
        const std::vector<std::size_t> one = {s};
        std::vector<double> v(static_cast<std::size_t>(sv.nfunc));
        double outside = 0.0, inside = 0.0;
        for (int t = 0; t < 400; ++t) {
          double d[3] = {n01(rng), n01(rng), n01(rng)};
          const double nrm = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
          for (double f : {1.0001, 0.5}) {
            const double p[3] = {sv.center[0] + f * rad[s] * d[0] / nrm, sv.center[1] + f * rad[s] * d[1] / nrm,
                                 sv.center[2] + f * rad[s] * d[2] / nrm};
            ao_values(b, one, 1, p, 0, v.data());
            for (double x : v) (f > 1.0 ? outside : inside) = std::max(f > 1.0 ? outside : inside, std::abs(x));
          }
        }
        CAPTURE(s);
        CHECK(outside < thr);
        CHECK(inside > thr);  // the radius is not uselessly large
      }
    }
  }
}

TEST_CASE("ao_shell_radii: deriv = 0 unchanged, deriv bounds values and derivatives") {
  std::mt19937_64 rng(11);
  bite::testing::normal_distribution<double> n01(0.0, 1.0);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, {{0, 3, 2}, {1, 2, 2}, {2, 3, 2}, {3, 3, 2}, {4, 2, 3}}, ang);
    for (double thr : {1e-6, 1e-12}) {
      const std::vector<double> r0 = ao_shell_radii(b, thr, 0), rdef = ao_shell_radii(b, thr);
      CHECK(r0 == rdef);
      // the value-only formula of before the deriv argument (same operations)
      for (std::size_t s = 0; s < b.nshell(); ++s) {
        const ShellView sh = b.shell(s);
        std::vector<double> cm(static_cast<std::size_t>(sh.nprim), 0.0);
        for (int p = 0; p < sh.nprim; ++p)
          for (int k = 0; k < sh.ncontr; ++k) cm[p] = std::max(cm[p], std::abs(sh.coefs[k * sh.nprim + p]));
        const double an = ang == Angular::Spherical ? std::sqrt((2 * sh.l + 1) / 12.566370614359172954) : 1.0;
        const auto bound = [&](double r) {
          double v = 0.0;
          for (int p = 0; p < sh.nprim; ++p) v += cm[p] * std::exp(-sh.exps[p] * r * r);
          return an * std::pow(r, sh.l) * v;
        };
        CHECK(bound(r0[s]) < thr);  // the old bisection ended on the side below threshold
        CHECK(bound(r0[s] * (1.0 - 1e-9)) >= thr);
      }
      std::vector<double> prev = r0;
      for (int deriv = 1; deriv <= 3; ++deriv) {
        const std::vector<double> rad = ao_shell_radii(b, thr, deriv);
        const int nc = ao_ncomp(deriv);
        for (std::size_t s = 0; s < b.nshell(); ++s) {
          CAPTURE(s);
          CAPTURE(deriv);
          CHECK(rad[s] >= prev[s]);
          const ShellView sv = b.shell(s);
          const std::vector<std::size_t> one = {s};
          std::vector<double> v(static_cast<std::size_t>(nc * sv.nfunc));
          double outside = 0.0;
          for (int t = 0; t < 400; ++t) {
            double d[3] = {n01(rng), n01(rng), n01(rng)};
            const double nrm = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            for (double f : {1.0001, 1.3}) {
              const double p[3] = {sv.center[0] + f * rad[s] * d[0] / nrm, sv.center[1] + f * rad[s] * d[1] / nrm,
                                   sv.center[2] + f * rad[s] * d[2] / nrm};
              ao_values(b, one, 1, p, deriv, v.data());
              for (double x : v) outside = std::max(outside, std::abs(x));
            }
          }
          CHECK(outside < thr);
        }
        prev = rad;
      }
    }
  }
  CHECK_THROWS_AS(ao_shell_radii(random_basis(rng, {{0, 1, 1}}, Angular::Spherical), 1e-6, 4), std::invalid_argument);
  // a threshold the bound never drops under would search outward forever
  for (double bad : {0.0, -1e-6, std::numeric_limits<double>::quiet_NaN()})
    CHECK_THROWS_AS(ao_shell_radii(random_basis(rng, {{0, 1, 1}}, Angular::Spherical), bad), std::invalid_argument);
}

// ---- deriv 3 ----------------------------------------------------------------------------------------------
namespace {

/// Derivative orders along x, y, z of output component c (0..19), the layout of bite/grid.hpp.
constexpr int kAx[20][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {2, 0, 0}, {1, 1, 0}, {1, 0, 1},
                            {0, 2, 0}, {0, 1, 1}, {0, 0, 2}, {3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0},
                            {1, 1, 1}, {1, 0, 2}, {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3}};

int comp_of(int ox, int oy, int oz) {
  for (int c = 0; c < 20; ++c)
    if (kAx[c][0] == ox && kAx[c][1] == oy && kAx[c][2] == oz) return c;
  return -1;
}

/// d^o/dx^o [x^i exp(-a x^2)], o = 0..3, closed form (written out by hand):
///   o = 3: (i(i-1)(i-2) x^(i-3) - 6 a i^2 x^(i-1) + 12 a^2 (i+1) x^(i+1) - 8 a^3 x^(i+3)) exp(-a x^2).
double gauss1d(int i, double a, double x, int o) {
  const double e = std::exp(-a * x * x);
  const auto pw = [&](int n) { return n < 0 ? 0.0 : std::pow(x, n); };
  switch (o) {
    case 0: return pw(i) * e;
    case 1: return (i * pw(i - 1) - 2 * a * pw(i + 1)) * e;
    case 2: return (i * (i - 1.0) * pw(i - 2) - 2 * a * (2 * i + 1.0) * pw(i) + 4 * a * a * pw(i + 2)) * e;
    default:
      return (i * (i - 1.0) * (i - 2.0) * pw(i - 3) - 6 * a * i * i * pw(i - 1) + 12 * a * a * (i + 1.0) * pw(i + 1) -
              8 * a * a * a * pw(i + 3)) * e;
  }
}

}  // namespace

TEST_CASE("ao_values deriv 3: closed form for single s, p and d primitives, cartesian and spherical") {
  // Raw normalisation, one primitive: chi = N P(x, y, z) exp(-a r^2) with P a monomial (cartesian, N = 1) or a real
  // solid harmonic (spherical, m = -l..l; p: y, z, x; d: xy, yz, 2z^2 - x^2 - y^2, xz, x^2 - y^2; N fitted from the
  // values). Every component of every function: |ours - closed form| <= 1e-13 max |closed form| over the points.
  double overall = 0.0;
  const double a = 0.83;
  const std::array<double, 3> ctr{0.3, -0.4, 0.2};
  std::mt19937_64 rng(31);
  bite::testing::uniform_real_distribution<double> u(-1.6, 1.6);
  std::vector<double> pts;
  for (int g = 0; g < 12; ++g)
    for (int d = 0; d < 3; ++d) pts.push_back(ctr[d] + u(rng));
  for (int d = 0; d < 3; ++d) pts.push_back(ctr[d]);  // on the centre
  const std::size_t np = pts.size() / 3;
  using Poly = std::vector<std::array<double, 4>>;  // terms c x^i y^j z^k as {c, i, j, k}
  for (Angular ang : {Angular::Cartesian, Angular::Spherical})
    for (int l = 0; l <= 2; ++l) {
      std::vector<Poly> poly;
      if (ang == Angular::Cartesian || l == 0) {
        for (int i = l; i >= 0; --i)
          for (int j = l - i; j >= 0; --j) poly.push_back(Poly{{1.0, double(i), double(j), double(l - i - j)}});
      } else if (l == 2) {
        poly = {Poly{{1.0, 1.0, 1.0, 0.0}}, Poly{{1.0, 0.0, 1.0, 1.0}},
                Poly{{2.0, 0.0, 0.0, 2.0}, {-1.0, 2.0, 0.0, 0.0}, {-1.0, 0.0, 2.0, 0.0}}, Poly{{1.0, 1.0, 0.0, 1.0}},
                Poly{{1.0, 2.0, 0.0, 0.0}, {-1.0, 0.0, 2.0, 0.0}}};
      } else if (l == 1) {  // m = -1, 0, 1: y, z, x
        poly = {Poly{{1.0, 0.0, 1.0, 0.0}}, Poly{{1.0, 0.0, 0.0, 1.0}}, Poly{{1.0, 1.0, 0.0, 0.0}}};
      }
      const Basis b({Shell{l, ctr, {a}, {1.0}, 1, 0}}, ang, Normalization::Raw);
      const std::size_t nf = b.nbf();
      REQUIRE(nf == poly.size());
      std::vector<double> ours(20 * np * nf);
      ao_values(b, np, pts.data(), 3, ours.data());
      for (std::size_t f = 0; f < nf; ++f) {
        std::vector<double> ref(20 * np);
        for (std::size_t g = 0; g < np; ++g) {
          const double x = pts[3 * g] - ctr[0], y = pts[3 * g + 1] - ctr[1], z = pts[3 * g + 2] - ctr[2];
          for (int c = 0; c < 20; ++c) {
            double v = 0.0;
            for (const auto& m : poly[f])
              v += m[0] * gauss1d(int(m[1]), a, x, kAx[c][0]) * gauss1d(int(m[2]), a, y, kAx[c][1]) *
                   gauss1d(int(m[3]), a, z, kAx[c][2]);
            ref[c * np + g] = v;
          }
        }
        double num = 0.0, den = 0.0;
        for (std::size_t g = 0; g < np; ++g) {
          num += ours[g * nf + f] * ref[g];
          den += ref[g] * ref[g];
        }
        const double k = num / den;
        CAPTURE(l);
        CAPTURE(f);
        CAPTURE(static_cast<int>(ang));
        if (ang == Angular::Cartesian) CHECK(k == doctest::Approx(1.0).epsilon(1e-14));
        double worst = 0.0;
        for (int c = 0; c < 20; ++c) {
          double mx = 0.0, d = 0.0;
          for (std::size_t g = 0; g < np; ++g) {
            mx = std::max(mx, std::abs(k * ref[c * np + g]));
            d = std::max(d, std::abs(ours[(c * np + g) * nf + f] - k * ref[c * np + g]));
          }
          REQUIRE(mx > 0.0);
          worst = std::max(worst, d / mx);
        }
        CHECK(worst < 1e-13);
        overall = std::max(overall, worst);
      }
      if (ang == Angular::Cartesian && l == 0)  // s by hand: d_xxx, d_xxy, d_xyz of exp(-a r^2)
        for (std::size_t g = 0; g < np; ++g) {
          const double x = pts[3 * g] - ctr[0], y = pts[3 * g + 1] - ctr[1], z = pts[3 * g + 2] - ctr[2];
          const double e = std::exp(-a * (x * x + y * y + z * z));
          CHECK(ours[10 * np + g] == doctest::Approx((12 * a * a * x - 8 * a * a * a * x * x * x) * e).epsilon(1e-13));
          CHECK(ours[11 * np + g] == doctest::Approx((4 * a * a * y - 8 * a * a * a * x * x * y) * e).epsilon(1e-13));
          CHECK(ours[14 * np + g] == doctest::Approx(-8 * a * a * a * x * y * z * e).epsilon(1e-13));
        }
    }
  MESSAGE("s, p, d single primitives: max |ours - closed form| / max |closed form| per component = " << overall);
}

TEST_CASE("ao_values deriv 3: five-point differences of deriv 2, mixed-component symmetry, prefixes, subsets") {
  // Analytic third derivatives against (-f(+2h) + 8 f(+h) - 8 f(-h) + f(-2h)) / 12h of the second derivatives,
  // h = 5e-4, 2.5e-4 and 1e-4 (at h = 1e-3 the h^4 truncation error reached 9e-9 with exponents up to 60).
  // Criterion: |FD - analytic| <= 1e-8 max |analytic| of that component over all points and functions. Every (second-derivative component, direction) pair is checked, so each mixed third derivative is
  // compared with the difference of each of its parents (xxy: d_y xx and d_x xy; xyz: d_z xy, d_y xz, d_x yz).
  // l = 7, 8 run the runtime-l path, l <= 6 the compiled one.
  std::mt19937_64 rng(20261212);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(
        rng, {{0, 3, 2}, {1, 2, 1}, {2, 3, 2}, {3, 2, 1}, {4, 2, 1}, {5, 1, 1}, {6, 1, 1}, {7, 2, 1}, {8, 1, 1}}, ang);
    const std::size_t n = b.nbf(), np = 9, pl = np * n;
    bite::testing::uniform_real_distribution<double> u(-2.5, 2.5);
    std::vector<double> pts(3 * np);
    for (double& x : pts) x = u(rng);
    std::vector<double> a3(20 * pl), a2(10 * pl), a1(4 * pl), a0(pl);
    ao_values(b, np, pts.data(), 3, a3.data());
    ao_values(b, np, pts.data(), 2, a2.data());
    ao_values(b, np, pts.data(), 1, a1.data());
    ao_values(b, np, pts.data(), 0, a0.data());
    // orders 0..2 are bit-identical prefixes of order 3
    CHECK(std::memcmp(a3.data(), a2.data(), a2.size() * sizeof(double)) == 0);
    CHECK(std::memcmp(a3.data(), a1.data(), a1.size() * sizeof(double)) == 0);
    CHECK(std::memcmp(a3.data(), a0.data(), a0.size() * sizeof(double)) == 0);

    for (double h : {5e-4, 2.5e-4, 1e-4}) {
      std::vector<double> f[4], q;
      for (auto& v : f) v.resize(10 * pl);
      double worst = 0.0;
      for (int d = 0; d < 3; ++d) {
        const double step[4] = {2 * h, h, -h, -2 * h};
        for (int s = 0; s < 4; ++s) {
          q = pts;
          for (std::size_t g = 0; g < np; ++g) q[3 * g + d] += step[s];
          ao_values(b, np, q.data(), 2, f[s].data());
        }
        for (int c = 4; c < 10; ++c) {
          int o[3] = {kAx[c][0], kAx[c][1], kAx[c][2]};
          ++o[d];
          const int t = comp_of(o[0], o[1], o[2]);
          REQUIRE(t >= 10);
          double err = 0.0, scale = 0.0;
          for (std::size_t i = 0; i < pl; ++i) {
            const std::size_t k = static_cast<std::size_t>(c) * pl + i;
            const double fd = (-f[0][k] + 8.0 * f[1][k] - 8.0 * f[2][k] + f[3][k]) / (12.0 * h);
            const double an = a3[static_cast<std::size_t>(t) * pl + i];
            err = std::max(err, std::abs(fd - an));
            scale = std::max(scale, std::abs(an));
          }
          CAPTURE(h);
          CAPTURE(d);
          CAPTURE(c);
          REQUIRE(scale > 0.0);
          CHECK(err <= 1e-8 * scale);
          worst = std::max(worst, err / scale);
        }
      }
      MESSAGE(std::string(ang == Angular::Spherical ? "sph" : "cart") << " h " << h
              << ": max |FD - analytic| / max |analytic| over the third derivatives = " << worst);
    }

    // subset at deriv 3: columns of the full result, in list order (repeat included)
    const std::vector<std::size_t> list = {8, 0, 3, 0, 7};
    const std::size_t ns = ao_nbf(b, list);
    std::vector<double> sub(20 * np * ns);
    ao_values(b, list, np, pts.data(), 3, sub.data());
    bool same = true;
    for (int c = 0; c < 20; ++c)
      for (std::size_t g = 0; g < np; ++g) {
        std::size_t col = 0;
        for (std::size_t s : list) {
          const ShellView sv = b.shell(s);
          for (int fn = 0; fn < sv.nfunc; ++fn, ++col)
            same = same && std::memcmp(&sub[(c * np + g) * ns + col], &a3[(c * np + g) * n + sv.offset + fn],
                                       sizeof(double)) == 0;
        }
      }
    CHECK(same);
  }
}

TEST_CASE("ao_values: blocks evaluated from 1 and from 8 threads are bit-identical, deriv 0..3") {
  std::mt19937_64 rng(4242);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, {{0, 4, 2}, {1, 3, 1}, {2, 2, 2}, {3, 2, 1}, {5, 1, 1}, {7, 1, 1}}, ang, 3.0);
    const std::size_t n = b.nbf(), nblk = 48, bp = 29;  // 29 points: tail batches
    bite::testing::uniform_real_distribution<double> u(-4.0, 4.0);
    std::vector<double> pts(3 * nblk * bp);
    for (double& x : pts) x = u(rng);
    for (int deriv = 0; deriv <= 3; ++deriv) {
      const std::size_t sz = static_cast<std::size_t>(ao_ncomp(deriv)) * bp * n;
      std::vector<double> serial(nblk * sz);
      for (std::size_t k = 0; k < nblk; ++k) ao_values(b, bp, pts.data() + 3 * bp * k, deriv, serial.data() + k * sz);
      for (int nt : {1, 8}) {
        std::vector<double> out(nblk * sz, -1.0);
#if BITE_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
        for (long k = 0; k < static_cast<long>(nblk); ++k)
          ao_values(b, bp, pts.data() + 3 * bp * static_cast<std::size_t>(k), deriv,
                    out.data() + static_cast<std::size_t>(k) * sz);
        (void)nt;
        CAPTURE(deriv);
        CAPTURE(nt);
        CHECK(std::memcmp(out.data(), serial.data(), out.size() * sizeof(double)) == 0);
      }
    }
  }
}
