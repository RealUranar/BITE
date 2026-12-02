// pnucp for l = 7, 8, 9 (the supported maximum; auxiliary shells reach l = 10), no libcint. Same methods as
// test_pnucp.cpp on single uncontracted / lightly contracted shells on two or three centres:
//   exact symmetry and bit-identical results for every thread count, translation invariance, and central finite
//   differences W_mn = sum_x d^2/(dA_x dB_x) <m|V|n> of nuclear() blocks (independent of the pnucp assembly).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include "common/portable_random.hpp"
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

}  // namespace

TEST_CASE("pnucp: high-l Cartesian elements against 50-digit nuclear differences") {
  const std::vector<PointCharge> charges = {{2.0, {0.375, -0.25, 0.625}}, {-0.75, {-0.75, 0.5, 0.25}}};
  struct Element {
    std::size_t row, col;
    double value;
  };
  const auto compare = [&](std::vector<Shell> shells, std::initializer_list<Element> elements) {
    const Basis basis(std::move(shells), Angular::Cartesian, Normalization::Raw);
    const auto w = pnucp(basis, charges);
    const std::size_t offset = basis.offset(1);
    for (const auto& e : elements) {
      CAPTURE(basis.shell(0).l);
      CAPTURE(basis.shell(1).l);
      CAPTURE(e.row);
      CAPTURE(e.col);
      CHECK(std::abs(w[e.row * basis.nbf() + offset + e.col] - e.value) < 1e-11 * std::abs(e.value));
    }
  };
  // tests/stress/hp_ref.py, class pnucp. Both nuclear-attraction basis centres are displaced independently
  // by 1e-12 bohr in 50-digit decimal arithmetic. Inputs below are exactly representable in binary.
  compare({{6, {0.25, -0.5, 0.125}, {0.75, 1.25}, {1.0, -0.25, 0.5, 0.875}, 2},
           {6, {-0.5, 0.25, 0.375}, {0.875}, {0.75}}},
          {{0, 0, -3.96823067505135428e+0}, {3, 12, 2.81917450138200160e-2},
           {21, 27, 1.55996287950653519e+0}, {27, 20, -3.04669243527148669e+0},
           {28, 15, -1.02369899675998279e+0}, {33, 2, -2.22864744568570082e-1},
           {45, 14, -6.59831102540648509e-2}, {55, 27, -1.03373700590670856e+1}});
  compare({{9, {-0.5, -0.125, 0.5}, {1.5}, {1.0}},
           {8, {0.125, 0.5, -0.25}, {1.25}, {1.0}}},
          {{0, 0, 2.57823845044944289e-1}, {2, 18, -4.55548083157076435e-2},
           {7, 40, -1.13757749901069161e-2}, {22, 27, -2.56272443243563023e-3},
           {36, 37, 1.58580633319442815e-1}, {47, 8, -7.00160056616771848e-4},
           {54, 44, -3.59328234550857422e-1}});
}

TEST_CASE("pnucp l = 7, 8, 9: exact symmetry, bit-identical for 1, 2, 3, 8 threads, translation invariance") {
  std::mt19937_64 rng(901);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    // three centres; l = 0 and 2 shells check the mixed low/high combinations
    const std::vector<Shell> sh = {random_shell(rng, 7, 2, 1), random_shell(rng, 9, 1, 1), random_shell(rng, 8, 1, 2),
                                   random_shell(rng, 0, 1, 1), random_shell(rng, 2, 2, 1)};
    const auto q = charges3(rng);
    const Basis b(sh, ang);
    const std::vector<double> w1 = pnucp(b, q, ExecOptions{.nthreads = 1});
    const std::size_t n = b.nbf();
    double scale = 0.0;
    for (double x : w1) scale = std::max(scale, std::abs(x));
    CHECK(std::isfinite(scale));
    CHECK(scale > 0.0);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) CHECK(w1[i * n + j] == w1[j * n + i]);
    for (int nt : {2, 3, 8}) CHECK(pnucp(b, q, ExecOptions{.nthreads = nt}) == w1);

    const Vec3 t = {0.37, -0.52, 0.81};
    const std::vector<double> wt = pnucp(Basis(transformed(sh, identity3(), t), ang), transformed(q, identity3(), t));
    double worst = 0.0;
    for (std::size_t i = 0; i < w1.size(); ++i) worst = std::max(worst, std::abs(w1[i] - wt[i]));
    INFO((ang == Angular::Spherical ? "sph" : "cart") << ": translation max|dW| = " << worst << ", max|W| = " << scale);
    CHECK(worst <= 1e-10 * scale);
  }
}

TEST_CASE("pnucp l = 7, 8, 9: central finite differences of nuclear() blocks on two centres (relative 5e-5 of max|W|)") {
  std::mt19937_64 rng(902);
  const double h = 5e-4;
  const std::vector<std::vector<int>> pairs = {{7, 7}, {9, 0}, {8, 9}, {9, 9}, {7, 2}};
  for (const auto& ls : pairs)
    for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
      const std::vector<Shell> sh = {random_shell(rng, ls[0], 1, 1), random_shell(rng, ls[1], 2, 1)};
      const auto q = charges3(rng);
      const Basis b0(sh, ang);
      const std::vector<double> w = pnucp(b0, q);
      const std::size_t na = static_cast<std::size_t>(b0.shell(0).nfunc);
      const std::size_t nb = static_cast<std::size_t>(b0.shell(1).nfunc);
      const std::size_t n = na + nb;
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
      CHECK(worst <= 5e-5 * scale);  // measured up to 6e-6 (l = 9,9 sph): h^2 truncation grows with l
    }
}
