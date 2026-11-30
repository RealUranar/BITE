#include "doctest.h"
#include "math/cart2sph.hpp"

#include <cmath>
#include <cstddef>
#include <map>
#include <random>
#include "common/portable_random.hpp"
#include <tuple>
#include <vector>

using namespace bite::math;

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

struct Mono { int i, j, k; };

std::vector<Mono> cart_list(int l) {
  std::vector<Mono> v;
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j) v.push_back({i, j, l - i - j});
  return v;
}

int cart_index(int l, int i, int j) {  // k implied
  int idx = 0;
  for (int a = l; a > i; --a) idx += l - a + 1;
  return idx + (l - i - j);
}

// Integral over the real line of x^a exp(-beta x^2).
double gauss1d(int a, double beta) {
  if (a % 2) return 0.0;
  return std::tgamma(0.5 * (a + 1)) / std::pow(beta, 0.5 * (a + 1));
}

// Independent closed forms of r^l Y_lm for l <= 4, m = -l..l
double ref_solid(int l, int m, double x, double y, double z) {
  const double r2 = x * x + y * y + z * z;
  switch (l) {
    case 0: return 0.5 / std::sqrt(kPi);
    case 1: {
      const double c = std::sqrt(3.0 / (4 * kPi));
      return c * (m == -1 ? y : m == 0 ? z : x);
    }
    case 2:
      switch (m) {
        case -2: return std::sqrt(15.0 / (4 * kPi)) * x * y;
        case -1: return std::sqrt(15.0 / (4 * kPi)) * y * z;
        case 0: return std::sqrt(5.0 / (16 * kPi)) * (3 * z * z - r2);
        case 1: return std::sqrt(15.0 / (4 * kPi)) * x * z;
        default: return std::sqrt(15.0 / (16 * kPi)) * (x * x - y * y);
      }
    case 3:
      switch (m) {
        case -3: return std::sqrt(35.0 / (32 * kPi)) * y * (3 * x * x - y * y);
        case -2: return std::sqrt(105.0 / (4 * kPi)) * x * y * z;
        case -1: return std::sqrt(21.0 / (32 * kPi)) * y * (5 * z * z - r2);
        case 0: return 0.25 * std::sqrt(7.0 / kPi) * z * (5 * z * z - 3 * r2);
        case 1: return std::sqrt(21.0 / (32 * kPi)) * x * (5 * z * z - r2);
        case 2: return std::sqrt(105.0 / (16 * kPi)) * (x * x - y * y) * z;
        default: return std::sqrt(35.0 / (32 * kPi)) * x * (x * x - 3 * y * y);
      }
    default:
      switch (m) {
        case -4: return 0.75 * std::sqrt(35.0 / kPi) * x * y * (x * x - y * y);
        case -3: return 0.75 * std::sqrt(35.0 / (2 * kPi)) * y * z * (3 * x * x - y * y);
        case -2: return 0.75 * std::sqrt(5.0 / kPi) * x * y * (7 * z * z - r2);
        case -1: return 0.75 * std::sqrt(5.0 / (2 * kPi)) * y * z * (7 * z * z - 3 * r2);
        case 0: return 3.0 / 16.0 / std::sqrt(kPi) * (35 * z * z * z * z - 30 * z * z * r2 + 3 * r2 * r2);
        case 1: return 0.75 * std::sqrt(5.0 / (2 * kPi)) * x * z * (7 * z * z - 3 * r2);
        case 2: return 0.375 * std::sqrt(5.0 / kPi) * (x * x - y * y) * (7 * z * z - r2);
        case 3: return 0.75 * std::sqrt(35.0 / (2 * kPi)) * x * z * (x * x - 3 * y * y);
        default: return 3.0 / 16.0 * std::sqrt(35.0 / kPi) * (x * x * x * x - 6 * x * x * y * y + y * y * y * y);
      }
  }
}

}  // namespace

TEST_CASE("cart2sph: metadata and bad l") {
  CHECK(cart2sph_max_l == 10);
  CHECK(cart2sph_matrix(-1) == nullptr);
  CHECK(cart2sph_matrix(cart2sph_max_l + 1) == nullptr);
  CHECK(cart2sph_sparse(cart2sph_max_l + 1) == nullptr);
  for (int l = 0; l <= cart2sph_max_l; ++l) {
    const double* C = cart2sph_matrix(l);
    const Cart2SphRow* rows = cart2sph_sparse(l);
    REQUIRE(C != nullptr);
    REQUIRE(rows != nullptr);
    for (int m = 0; m < nsph(l); ++m) {
      int nz = 0;
      for (int c = 0; c < ncart(l); ++c) nz += (C[m * ncart(l) + c] != 0.0);
      CHECK(rows[m].count == nz);
      REQUIRE(nz >= 1);
      for (int k = 0; k < rows[m].count; ++k)
        CHECK(rows[m].val[k] == C[m * ncart(l) + rows[m].idx[k]]);
    }
  }
}

TEST_CASE("cart2sph: orthonormality via Gaussian overlap") {
  const double alpha = 0.7, beta = 2 * alpha;
  for (int l = 0; l <= cart2sph_max_l; ++l) {
    const auto cl = cart_list(l);
    const int nc = ncart(l), ns = nsph(l);
    std::vector<double> G(static_cast<std::size_t>(nc) * nc);
    for (int a = 0; a < nc; ++a)
      for (int b = 0; b < nc; ++b)
        G[a * nc + b] = gauss1d(cl[a].i + cl[b].i, beta) * gauss1d(cl[a].j + cl[b].j, beta) *
                        gauss1d(cl[a].k + cl[b].k, beta);
    const double n2 = std::tgamma(l + 1.5) / (2.0 * std::pow(beta, l + 1.5));
    const double* C = cart2sph_matrix(l);
    double worst = 0;
    for (int m = 0; m < ns; ++m)
      for (int n = 0; n < ns; ++n) {
        double s = 0;
        for (int a = 0; a < nc; ++a) {
          double t = 0;
          for (int b = 0; b < nc; ++b) t += G[a * nc + b] * C[n * nc + b];
          s += C[m * nc + a] * t;
        }
        worst = std::fmax(worst, std::fabs(s - (m == n ? n2 : 0.0)) / n2);
      }
    INFO("l = " << l);
    CHECK(worst < 1e-13);
  }
}

TEST_CASE("cart2sph: hand-written entries l = 0..3") {
  const double tol = 1e-15;
  {
    CHECK(cart2sph_matrix(0)[0] == doctest::Approx(0.5 / std::sqrt(kPi)).epsilon(tol));
  }
  {
    const double c = std::sqrt(3.0 / (4 * kPi));
    const double* C = cart2sph_matrix(1);  // monomials x y z; rows y z x
    const double e[9] = {0, c, 0, 0, 0, c, c, 0, 0};
    for (int q = 0; q < 9; ++q) CHECK(C[q] == doctest::Approx(e[q]).epsilon(tol));
  }
  {
    const double* C = cart2sph_matrix(2);  // xx xy xz yy yz zz
    const double a = std::sqrt(15.0 / (4 * kPi)), b = std::sqrt(5.0 / (16 * kPi)), d = std::sqrt(15.0 / (16 * kPi));
    const double e[30] = {0, a, 0, 0, 0, 0,        //
                          0, 0, 0, 0, a, 0,        //
                          -b, 0, 0, -b, 0, 2 * b,  //
                          0, 0, a, 0, 0, 0,        //
                          d, 0, 0, -d, 0, 0};
    for (int q = 0; q < 30; ++q) CHECK(C[q] == doctest::Approx(e[q]).epsilon(tol));
  }
  {
    const double* C = cart2sph_matrix(3);
    const int nc = 10;
    auto at = [&](int m, int i, int j) { return C[(m + 3) * nc + cart_index(3, i, j)]; };
    const double s35 = std::sqrt(35.0 / (32 * kPi)), s105 = std::sqrt(105.0 / (4 * kPi));
    const double k7 = 0.25 * std::sqrt(7.0 / kPi), s21 = std::sqrt(21.0 / (32 * kPi));
    const double s105b = std::sqrt(105.0 / (16 * kPi));
    CHECK(at(-3, 2, 1) == doctest::Approx(3 * s35).epsilon(tol));
    CHECK(at(-3, 0, 3) == doctest::Approx(-s35).epsilon(tol));
    CHECK(at(-2, 1, 1) == doctest::Approx(s105).epsilon(tol));
    CHECK(at(-1, 2, 1) == doctest::Approx(-s21).epsilon(tol));     // xxy
    CHECK(at(-1, 0, 3) == doctest::Approx(-s21).epsilon(tol));     // yyy
    CHECK(at(-1, 0, 1) == doctest::Approx(4 * s21).epsilon(tol));  // yzz
    CHECK(at(0, 0, 0) == doctest::Approx(2 * k7).epsilon(tol));    // zzz
    CHECK(at(0, 2, 0) == doctest::Approx(-3 * k7).epsilon(tol));   // xxz
    CHECK(at(0, 0, 2) == doctest::Approx(-3 * k7).epsilon(tol));   // yyz
    CHECK(at(1, 3, 0) == doctest::Approx(-s21).epsilon(tol));      // xxx
    CHECK(at(1, 1, 2) == doctest::Approx(-s21).epsilon(tol));      // xyy
    CHECK(at(1, 1, 0) == doctest::Approx(4 * s21).epsilon(tol));   // xzz
    CHECK(at(2, 2, 0) == doctest::Approx(s105b).epsilon(tol));     // xxz
    CHECK(at(2, 0, 2) == doctest::Approx(-s105b).epsilon(tol));    // yyz
    CHECK(at(3, 3, 0) == doctest::Approx(s35).epsilon(tol));
    CHECK(at(3, 1, 2) == doctest::Approx(-3 * s35).epsilon(tol));
    CHECK(at(3, 1, 1) == 0.0);
  }
}

TEST_CASE("cart2sph: every S_lm is harmonic") {
  for (int l = 2; l <= cart2sph_max_l; ++l) {
    const double* C = cart2sph_matrix(l);
    const auto cl = cart_list(l);
    for (int m = 0; m < nsph(l); ++m) {
      std::map<std::tuple<int, int, int>, double> lap;
      double cmax = 0;
      for (int c = 0; c < ncart(l); ++c) {
        const double v = C[m * ncart(l) + c];
        cmax = std::fmax(cmax, std::fabs(v));
        const int i = cl[c].i, j = cl[c].j, k = cl[c].k;
        if (i >= 2) lap[{i - 2, j, k}] += v * i * (i - 1);
        if (j >= 2) lap[{i, j - 2, k}] += v * j * (j - 1);
        if (k >= 2) lap[{i, j, k - 2}] += v * k * (k - 1);
      }
      for (const auto& kv : lap) {
        INFO("l=" << l << " m=" << m - l);
        CHECK(std::fabs(kv.second) < 1e-12 * cmax * l * l);
      }
    }
  }
}

TEST_CASE("cart2sph: point evaluation vs closed forms l <= 4") {
  std::mt19937_64 rng(12345);
  bite::testing::uniform_real_distribution<double> u(-1.5, 1.5);
  for (int rep = 0; rep < 20; ++rep) {
    const double x = u(rng), y = u(rng), z = u(rng);
    for (int l = 0; l <= 4; ++l) {
      const auto cl = cart_list(l);
      const double* C = cart2sph_matrix(l);
      for (int m = -l; m <= l; ++m) {
        double v = 0;
        for (int c = 0; c < ncart(l); ++c)
          v += C[(m + l) * ncart(l) + c] * std::pow(x, cl[c].i) * std::pow(y, cl[c].j) * std::pow(z, cl[c].k);
        const double r = ref_solid(l, m, x, y, z);
        INFO("l=" << l << " m=" << m);
        CHECK(std::fabs(v - r) < 1e-13 * (1.0 + std::fabs(r)));
      }
    }
  }
}

TEST_CASE("cart2sph: transform vs naive loops") {
  std::mt19937_64 rng(777);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  const std::size_t outers[] = {1, 3, 4};
  const std::size_t inners[] = {1, 2, 7, 13};
  for (int l = 0; l <= cart2sph_max_l; ++l) {
    const std::size_t nc = ncart(l), ns = nsph(l);
    const double* C = cart2sph_matrix(l);
    for (std::size_t no : outers)
      for (std::size_t ni : inners) {
        std::vector<double> in(no * nc * ni), out(no * ns * ni, -99.0), ref(no * ns * ni, 0.0);
        for (auto& v : in) v = u(rng);
        for (std::size_t o = 0; o < no; ++o)
          for (std::size_t m = 0; m < ns; ++m)
            for (std::size_t c = 0; c < nc; ++c)
              for (std::size_t i = 0; i < ni; ++i)
                ref[(o * ns + m) * ni + i] += C[m * nc + c] * in[(o * nc + c) * ni + i];
        cart2sph_transform(l, no, ni, in.data(), out.data());
        double err = 0;
        for (std::size_t q = 0; q < out.size(); ++q) err = std::fmax(err, std::fabs(out[q] - ref[q]));
        INFO("l=" << l << " no=" << no << " ni=" << ni);
        CHECK(err < 1e-12);
      }
    {  // last-index variant
      const std::size_t no = 5;
      std::vector<double> in(no * nc), out(no * ns), ref(no * ns, 0.0);
      for (auto& v : in) v = u(rng);
      for (std::size_t o = 0; o < no; ++o)
        for (std::size_t m = 0; m < ns; ++m)
          for (std::size_t c = 0; c < nc; ++c) ref[o * ns + m] += C[m * nc + c] * in[o * nc + c];
      cart2sph_transform_last(l, no, in.data(), out.data());
      double err = 0;
      for (std::size_t q = 0; q < out.size(); ++q) err = std::fmax(err, std::fabs(out[q] - ref[q]));
      INFO("last l=" << l);
      CHECK(err < 1e-12);
    }
  }
}

TEST_CASE("cart2sph: two-index block") {
  std::mt19937_64 rng(4242);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int la = 0; la <= 5; ++la)
    for (int lb = 0; lb <= 5; ++lb) {
      const std::size_t na = ncart(la), nb = ncart(lb), sa = nsph(la), sb = nsph(lb);
      std::vector<double> in(na * nb), out(sa * sb), ref(sa * sb, 0.0), scratch(cart2sph_block_scratch_size(la, lb));
      for (auto& v : in) v = u(rng);
      const double* A = cart2sph_matrix(la);
      const double* B = cart2sph_matrix(lb);
      for (std::size_t p = 0; p < sa; ++p)
        for (std::size_t q = 0; q < sb; ++q)
          for (std::size_t c = 0; c < na; ++c)
            for (std::size_t d = 0; d < nb; ++d) ref[p * sb + q] += A[p * na + c] * B[q * nb + d] * in[c * nb + d];
      cart2sph_block(la, lb, in.data(), out.data(), scratch.data());
      double err = 0;
      for (std::size_t q = 0; q < out.size(); ++q) err = std::fmax(err, std::fabs(out[q] - ref[q]));
      INFO("la=" << la << " lb=" << lb);
      CHECK(err < 1e-12);
    }
}
