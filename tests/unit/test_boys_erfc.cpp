// Direct short-range (erfc) Boys function G_m(T,u) = F_m(T) - u^(m+1/2) F_m(uT) against the >= 40-digit
// reference tests/unit/data/boys_erfc_ref.txt (tests/stress/erfc_boys_ref.py data), and the erfc Hermite
// seeds built from it.
#include "doctest.h"
#include "math/boys.hpp"
#include "math/boys_erfc.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include "common/portable_random.hpp"
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

struct ErfcRef {
  double T, u;
  double G[41];
};

std::vector<ErfcRef> load_ref() {
  const std::string path = std::string(BITE_SOURCE_DIR) + "/tests/unit/data/boys_erfc_ref.txt";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), "missing " << path);
  std::vector<ErfcRef> v;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    // strtod, not operator>>: libc++ sets failbit on the subnormal values of this file (macOS, 2026-11-30)
    const char* p = line.c_str();
    auto next = [&p] {
      char* end = nullptr;
      const double v = std::strtod(p, &end);
      REQUIRE(end != p);
      p = end;
      return v;
    };
    ErfcRef r{};
    r.T = next();
    r.u = next();
    for (double& g : r.G) g = next();
    v.push_back(r);
  }
  return v;
}

// relative error; reference values below 1e-290 (subnormal territory) are compared absolutely
double rel_err(double got, double ref) {
  const double d = std::fabs(got - ref);
  return ref > 1e-290 ? d / ref : (d > 1e-300 ? d / 1e-290 : 0.0);
}

}  // namespace

TEST_CASE("boys_erfc: accuracy against the high-precision reference, every m <= mmax <= 40") {
  const auto ref = load_ref();
  REQUIRE(ref.size() > 1500);
  // 1/r - erf (the previous evaluation) on the same data, for the record: relative errors up to 1 and beyond
  double worst = 0.0, worst_old = 0.0;
  for (int mmax : {0, 1, 4, 9, 17, 28, 40}) {
    for (const auto& r : ref) {
      const double w = 1.0 - r.u;
      double G[41];
      bite::math::boys_erfc(mmax, r.T, r.u, w, G);
      for (int m = 0; m <= mmax; ++m) {
        const double e = rel_err(G[m], r.G[m]);
        if (e > worst) worst = e;
        CHECK_MESSAGE(e < 3e-14, "T=" << r.T << " u=" << r.u << " m=" << m << " got " << G[m] << " ref " << r.G[m]);
      }
      if (mmax == 40) {
        double F1[41], F2[41];
        bite::math::boys(40, r.T, F1);
        bite::math::boys(40, r.u * r.T, F2);
        double p = std::sqrt(r.u);
        for (int m = 0; m <= 40; ++m, p *= r.u) worst_old = std::max(worst_old, rel_err(F1[m] - p * F2[m], r.G[m]));
      }
    }
  }
  MESSAGE("boys_erfc max relative error " << worst << " (1/r - erf: " << worst_old << ")");
  CHECK(worst_old > 1e-6);  // the scan does contain the cancelling regimes
}

TEST_CASE("boys_erfc: batch lanes are bit-identical to the scalar call (mixed regimes in every vector)") {
  const auto ref = load_ref();
  std::vector<std::size_t> idx(ref.size());
  std::iota(idx.begin(), idx.end(), std::size_t{0});
  std::mt19937_64 rng(7);
  bite::testing::shuffle(idx.begin(), idx.end(), rng);
  for (int mmax : {0, 5, 13, 40}) {
    for (std::size_t n : {std::size_t{1}, std::size_t{3}, std::size_t{16}, std::size_t{37}, ref.size()}) {
      std::vector<double> T(n), u(n), w(n);
      for (std::size_t i = 0; i < n; ++i) {
        T[i] = ref[idx[i]].T;
        u[i] = ref[idx[i]].u;
        w[i] = 1.0 - u[i];
      }
      const std::size_t ldg = n + 5;
      std::vector<double> Gb((mmax + 1) * ldg, -7.0);
      bite::math::boys_erfc_batch(mmax, T.data(), u.data(), w.data(), n, Gb.data(), ldg);
      for (std::size_t i = 0; i < n; ++i) {
        double g[41];
        bite::math::boys_erfc(mmax, T[i], u[i], w[i], g);
        for (int m = 0; m <= mmax; ++m) REQUIRE(std::memcmp(&g[m], &Gb[m * ldg + i], sizeof(double)) == 0);
      }
      for (int m = 0; m <= mmax; ++m)
        for (std::size_t i = n; i < ldg; ++i) REQUIRE(Gb[m * ldg + i] == -7.0);  // padding untouched
    }
  }
}

TEST_CASE("boys_erfc: fixed-window batches agree bit for bit with lane-specific windows") {
  const std::vector<double> T{0.0, 0.12, 0.25, 0.5, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 6.0,
                              10.0, 15.0, 40.0, 80.0, 150.0, 400.0, 1e4};
  const std::size_t ldg = T.size() + 2;
  for (const auto& [u, w] : {std::pair{0.0, 1.0}, std::pair{0.25, 0.75}, std::pair{0.8, 0.2},
                            std::pair{1.0, 1e-20}}) {
    const std::vector<double> uu(T.size(), u), ww(T.size(), w);
    for (int mmax : {0, 5, 40}) {
      std::vector<double> expected((mmax + 1) * ldg, -7.0), actual(expected);
      bite::math::boys_erfc_batch(mmax, T.data(), uu.data(), ww.data(), T.size(), expected.data(), ldg);
      bite::math::boys_erfc_batch_fixed(mmax, T.data(), u, w, T.size(), actual.data(), ldg);
      CHECK(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(double)) == 0);
    }
  }
}

TEST_CASE("boys_erfc: limits u -> 0 (plain Boys) and T = 0 (closed form)") {
  double G[41], F[41];
  bite::math::boys(40, 3.7, F);
  bite::math::boys_erfc(40, 3.7, 0.0, 1.0, G);
  for (int m = 0; m <= 40; ++m) CHECK(G[m] == F[m]);
  for (double u : {1e-8, 0.3, 0.9, 1.0 - 1e-10}) {
    bite::math::boys_erfc(40, 0.0, u, 1.0 - u, G);
    const double s = std::sqrt(u);
    for (int m = 0; m <= 40; ++m) {
      // (1 - s^(2m+1)) / (2m+1) = (1 - s) sum_{k<=2m} s^k / (2m+1): no cancellation
      double sum = 0.0, p = 1.0;
      for (int k = 0; k <= 2 * m; ++k, p *= s) sum += p;
      const double exact = (1.0 - u) / (1.0 + s) * sum / (2 * m + 1);
      CHECK(std::fabs(G[m] - exact) <= 1e-14 * exact);
    }
  }
}

TEST_CASE("erfc Hermite seeds: direct values, scalar == batch, erf + erfc = 1/r") {
  using namespace bite::md;
  std::mt19937_64 rng(11);
  bite::testing::uniform_real_distribution<double> U(0.0, 1.0);
  const int L = 8;
  const std::size_t n = 29;
  for (double omega : {-0.3, -5.0, -1000.0}) {
    std::vector<double> alpha(n), x(n), y(n), z(n);
    for (std::size_t i = 0; i < n; ++i) {
      alpha[i] = std::pow(10.0, -2.0 + 6.0 * U(rng));
      x[i] = (U(rng) - 0.5) * 20.0;
      y[i] = (U(rng) - 0.5) * 2.0;
      z[i] = i % 5 == 0 ? 0.0 : (U(rng) - 0.5) * 0.1;
    }
    const std::size_t ldr = 32;
    std::vector<double> Rb(nherm(L) * ldr), scratch(hermite_r_batch_scratch_size(L));
    hermite_r_batch(L, n, alpha.data(), x.data(), y.data(), z.data(), omega, Rb.data(), ldr, scratch.data());
    std::vector<double> R(nherm(L)), Rs(nherm(L)), Rf(nherm(L)), Re(nherm(L));
    for (std::size_t i = 0; i < n; ++i) {
      const double pc[3] = {x[i], y[i], z[i]};
      hermite_r(L, alpha[i], pc, omega, R.data(), Rs.data());
      for (int h = 0; h < nherm(L); ++h) REQUIRE(std::memcmp(&R[h], &Rb[h * ldr + i], sizeof(double)) == 0);
      // erfc seeds = full seeds - erf seeds up to the rounding of the larger (full) seed
      double sf[L + 1], se[L + 1], sc[L + 1];
      const double R2 = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
      hermite_r_seeds(L, alpha[i], R2, 0.0, sf);
      hermite_r_seeds(L, alpha[i], R2, -omega, se);
      hermite_r_seeds(L, alpha[i], R2, omega, sc);
      for (int m = 0; m <= L; ++m) CHECK(std::fabs(sc[m] - (sf[m] - se[m])) <= 1e-14 * std::fabs(sf[m]) + 1e-300);
      // the erfc seeds alternate in sign like the 1/r ones (G_m > 0)
      for (int m = 0; m <= L; ++m) CHECK((m % 2 == 0 ? sc[m] >= 0.0 : sc[m] <= 0.0));
    }
  }
}
