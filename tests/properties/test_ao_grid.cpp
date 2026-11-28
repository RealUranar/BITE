// Basis-function values on grid points (bite/grid.hpp), no external reference:
//  * quadrature of chi_mu chi_nu and of -1/2 chi_mu lap(chi_nu) on a uniform grid reproduces overlap() and
//    kinetic() (the trapezoid rule is exact to rounding for Gaussians at this spacing): checks values,
//    normalisation, function order, cart->sph and the second derivatives against the integral code;
//  * finite differences in the grid point: gradient from values, second derivatives from the gradient;
//  * shell subsets are columns of the full result; nothing exceeds the threshold outside ao_shell_radii.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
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
    std::uniform_real_distribution<double> u(-2.5, 2.5);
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
    CHECK_THROWS_AS(ao_values(b, np, pts.data(), 3, a2.data()), std::invalid_argument);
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
    std::uniform_real_distribution<double> u(-3.0, 3.0);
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

namespace bite::drv {
void ao_values_v0(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
                  int deriv, double* out);
}

TEST_CASE("ao_values: batch-buffered stores equal the old per-shell stores bit for bit") {
  // the new path stores a batch through a [comp][column] buffer with 4 x 4 transposes: column counts of every
  // residue mod 4, tail batches, a big call before small ones (buffer reuse), both angular kinds, every deriv.
  // shortcut: compares against drv::ao_values_v0; delete this case together with ao_values_v0
  std::mt19937_64 rng(4242);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = random_basis(rng, {{0, 3, 2}, {1, 2, 1}, {2, 2, 2}, {3, 1, 1}, {4, 2, 1}}, ang);
    std::uniform_real_distribution<double> u(-2.5, 2.5);
    std::vector<double> pts(3 * 37);
    for (double& x : pts) x = u(rng);
    std::vector<std::vector<std::size_t>> lists;
    for (std::size_t s0 = 0; s0 < b.nshell(); ++s0) lists.push_back({s0});
    std::vector<std::size_t> all(b.nshell()), rev;
    for (std::size_t s = 0; s < b.nshell(); ++s) all[s] = s;
    rev.assign(all.rbegin(), all.rend());
    lists.insert(lists.begin(), all);  // largest first
    lists.push_back(rev);
    lists.push_back({0, 2, 2, b.nshell() - 1});
    std::vector<int> residues(4, 0);
    bool same = true;
    for (const auto& L : lists)
      for (std::size_t np : {std::size_t{37}, std::size_t{1}, std::size_t{4}, std::size_t{6}})
        for (int d = 0; d <= 2; ++d) {
          const std::size_t nb = ao_nbf(b, L), sz = ao_ncomp(d) * np * nb;
          residues[nb % 4] = 1;
          std::vector<double> a(sz, -1.0), o(sz, -2.0);
          ao_values(b, L, np, pts.data(), d, a.data());
          drv::ao_values_v0(b, L, np, pts.data(), d, o.data());
          for (std::size_t i = 0; i < sz; ++i) same = same && a[i] == o[i];
        }
    CHECK(same);
    CHECK(residues[0] + residues[1] + residues[2] + residues[3] >= 3);
  }
}

TEST_CASE("ao_shell_radii: values are below the threshold outside the radius") {
  std::mt19937_64 rng(7);
  std::normal_distribution<double> n01(0.0, 1.0);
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
