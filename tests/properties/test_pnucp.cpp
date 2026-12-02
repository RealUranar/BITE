// pnucp properties (no libcint): exact symmetry, thread-count independence, translation and rotation
// invariance, and an independent finite-difference check that does not use the pnucp assembly:
//   W_mu_nu = sum_x d^2/(dA_x dB_x) <mu|V|nu>   (mu on centre A, nu on centre B; the two electron-coordinate
//   derivatives each carry a minus sign relative to the centre derivatives, which cancel).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/geometry.hpp"
#include "bite/drivers.hpp"
#include "bite/relativistic.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

std::vector<PointCharge> charges3(std::mt19937_64& rng) {
  bite::testing::uniform_real_distribution<double> uq(0.5, 3.0);
  std::vector<PointCharge> q;
  for (int i = 0; i < 3; ++i) q.push_back({uq(rng), random_vec(rng, 2.5)});
  return q;
}

std::vector<Shell> shells_for(std::mt19937_64& rng, const std::vector<int>& ls) {
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  std::vector<Shell> v;
  for (int l : ls) v.push_back(random_shell(rng, {l, unp(rng), unc(rng)}));
  return v;
}

double trace_dw(const std::vector<double>& D, const std::vector<double>& W) {
  double t = 0.0;
  for (std::size_t i = 0; i < D.size(); ++i) t += D[i] * W[i];  // both symmetric: Tr(D W) = sum D_ij W_ij
  return t;
}

double maxabs(const std::vector<double>& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

}  // namespace

TEST_CASE("pnucp: exact symmetry, bit-identical for every thread count, l = 0 .. 5") {
  std::mt19937_64 rng(11);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b(shells_for(rng, {0, 1, 2, 3, 4, 5, 2}), ang);
    const auto q = charges3(rng);
    const std::vector<double> w1 = pnucp(b, q, ExecOptions{.nthreads = 1});
    const std::size_t n = b.nbf();
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) CHECK(w1[i * n + j] == w1[j * n + i]);
    for (int nt : {2, 3, 8}) CHECK(pnucp(b, q, ExecOptions{.nthreads = nt}) == w1);
    std::vector<double> out(n * n, 123.0);
    pnucp(b, q, out.data(), ExecOptions{.nthreads = 4});
    CHECK(out == w1);
    pnucp(b, {}, out.data(), ExecOptions{.nthreads = 4});
    CHECK(out == std::vector<double>(n * n, 0.0));
  }
}

TEST_CASE("pnucp: l > 9 throws std::invalid_argument") {
  std::mt19937_64 rng(5);
  const Basis b(shells_for(rng, {10}), Angular::Spherical);
  const PointCharge q{1.0, {0, 0, 0}};
  CHECK_THROWS_AS(pnucp(b, std::span<const PointCharge>(&q, 1)), std::invalid_argument);
}

TEST_CASE("pnucp: translation invariance (elementwise, 1e-11 max|W|) and rotation invariance of Tr(D W)") {
  std::mt19937_64 rng(23);
  const std::vector<int> ls = {0, 1, 2, 3, 4};
  const std::vector<Shell> sh = shells_for(rng, ls);
  const auto q = charges3(rng);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::vector<double> w = pnucp(Basis(sh, ang), q);
    const Vec3 t = random_vec(rng, 3.0);
    const std::vector<double> wt = pnucp(Basis(transformed(sh, identity3(), t), ang), transformed(q, identity3(), t));
    double d = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) d = std::max(d, std::abs(w[i] - wt[i]));
    INFO("translation, max|dW| = " << d << ", max|W| = " << maxabs(w));
    CHECK(d <= 1e-11 * maxabs(w));
  }
  // rotation, spherical basis (the orthogonal mixing of the components cancels in Tr(D W) for D = S or T,
  // which transform like W): relative 1e-11
  for (int rep = 0; rep < 3; ++rep) {
    const Mat3 R = random_rotation(rng);
    const Basis b0(sh, Angular::Spherical);
    const Basis b1(transformed(sh, R, Vec3{0, 0, 0}), Angular::Spherical);
    const auto q1 = transformed(q, R, Vec3{0, 0, 0});
    const std::vector<double> w0 = pnucp(b0, q), w1 = pnucp(b1, q1);
    for (int which = 0; which < 2; ++which) {
      const std::vector<double> d0 = which == 0 ? overlap(b0) : kinetic(b0);
      const std::vector<double> d1 = which == 0 ? overlap(b1) : kinetic(b1);
      const double t0 = trace_dw(d0, w0), t1 = trace_dw(d1, w1);
      INFO("rotation, D = " << (which == 0 ? "S" : "T") << ": " << t0 << " vs " << t1);
      CHECK(std::abs(t0 - t1) <= 1e-11 * std::abs(t0));
    }
  }
}

TEST_CASE("pnucp: central finite differences of nuclear() blocks on two centres (relative 1e-5 of max|W|)") {
  // h = 5e-4 bohr: truncation measured ~1e-6 relative at h = 1e-3 (scales as h^2), round-off ~ 1e-16 / h^2 ~ 4e-10
  std::mt19937_64 rng(77);
  const double h = 5e-4;
  const std::vector<std::vector<int>> pairs = {{0, 0}, {1, 0}, {1, 2}, {2, 2}, {3, 1}, {3, 3}};
  for (const auto& ls : pairs)
    for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
      const std::vector<Shell> sh = shells_for(rng, ls);
      const auto q = charges3(rng);
      const std::vector<double> w = pnucp(Basis(sh, ang), q);
      const std::size_t na = static_cast<std::size_t>(Basis(sh, ang).shell(0).nfunc);
      const std::size_t nb = static_cast<std::size_t>(Basis(sh, ang).shell(1).nfunc);
      const std::size_t n = na + nb;
      // block [A rows][B columns] of the nuclear matrix with centres displaced
      auto nuc_ab = [&](int dir, double sa, double sb) {
        std::vector<Shell> s2 = sh;
        s2[0].center[static_cast<std::size_t>(dir)] += sa * h;
        s2[1].center[static_cast<std::size_t>(dir)] += sb * h;
        return nuclear(Basis(s2, ang), q);
      };
      std::vector<double> fd(na * nb, 0.0);
      for (int dir = 0; dir < 3; ++dir) {
        const auto pp = nuc_ab(dir, 1, 1), pm = nuc_ab(dir, 1, -1), mp = nuc_ab(dir, -1, 1), mm = nuc_ab(dir, -1, -1);
        for (std::size_t i = 0; i < na; ++i)
          for (std::size_t j = 0; j < nb; ++j) {
            const std::size_t k = i * n + na + j;
            fd[i * nb + j] += (pp[k] - pm[k] - mp[k] + mm[k]) / (4.0 * h * h);
          }
      }
      double worst = 0.0, scale = 0.0;
      for (std::size_t i = 0; i < na; ++i)
        for (std::size_t j = 0; j < nb; ++j) {
          worst = std::max(worst, std::abs(fd[i * nb + j] - w[i * n + na + j]));
          scale = std::max(scale, std::abs(w[i * n + na + j]));
        }
      INFO("l = " << ls[0] << "," << ls[1] << (ang == Angular::Spherical ? " sph" : " cart") << ": max|fd - W| = "
                  << worst << ", max|W| = " << scale);
      CHECK(worst <= 1e-5 * scale);
    }
}
