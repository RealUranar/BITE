// DensityFitter::b_tensor_packed / b_tensor_pairs (batched: integrals transformed while in cache), the Q slices
// of b_tensor_pairs:
//   * against T X with T = coulomb_3c_packed and X = inverse_root() in plain loops (Cholesky and eigen path)
//   * Q slices equal the columns of the full output exactly
//   * identical bits at 1 and 4 threads (given the same X)
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include "common/portable_random.hpp"
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"
#include "bite/config.hpp"

using namespace bite;
using namespace bite::testing;

namespace bite::drv {  // the previous transformation (src/drivers/density_fit.cpp)
void b_tensor_packed_v1(const DensityFitter& df, const Basis& orb, double* out);
}  // namespace bite::drv

namespace {

bool same_bits(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

double max_abs_of(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::fabs(x));
  return m;
}

double max_diff(const Vec& a, const Vec& b) {
  REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

FitOptions fit_opts(int nt, FitOptions::Solver s) {
  FitOptions fo;
  fo.exec.nthreads = nt;
  fo.solver = s;
  return fo;
}

// T X in plain loops, T: nrow x m, X: m x m
Vec times_root(const Vec& T, std::span<const double> X, std::size_t nrow, std::size_t m) {
  Vec B(nrow * m, 0.0);
  for (std::size_t r = 0; r < nrow; ++r)
    for (std::size_t P = 0; P < m; ++P) {
      const double t = T[r * m + P];
      for (std::size_t Q = 0; Q < m; ++Q) B[r * m + Q] += t * X[P * m + Q];
    }
  return B;
}

struct Sys {
  std::vector<Atom> at = testing::alkane(2);  // ethane: naux > 300
  Basis orb = load_basis(at, "def2-svp"), aux = load_basis(at, "def2-universal-jkfit");
};

}  // namespace

TEST_CASE("b_tensor: batched transform equals T X (Cholesky and eigen path), packed and pair blocks") {
  const Sys s;
  const std::size_t n = s.orb.nbf(), m = s.aux.nbf(), np = n * (n + 1) / 2;
  for (FitOptions::Solver solver : {FitOptions::Solver::Cholesky, FitOptions::Solver::Eigen}) {
    const DensityFitter fit(s.aux, fit_opts(2, solver));
    const Vec T = coulomb_3c_packed(s.orb, s.aux, fit.options().exec);
    const Vec ref = times_root(T, fit.inverse_root(), np, m);
    const Vec B = fit.b_tensor_packed(s.orb);
    REQUIRE(B.size() == np * m);
    CHECK(max_diff(B, ref) <= 1e-12 * max_abs_of(ref));
    // pair blocks vs the packed rows
    const std::vector<ShellPair> pairs = {{3, 1}, {0, 0}, {5, 5}, {4, 2}, {5, 0}};
    Vec Bp(pair_blocks_size(s.orb, s.aux, pairs));
    fit.b_tensor_pairs(s.orb, pairs, Bp.data());
    std::size_t k = 0;
    double err = 0.0;
    for (const ShellPair& pr : pairs) {
      const ShellView si = s.orb.shell(pr.i), sj = s.orb.shell(pr.j);
      for (int a = 0; a < si.nfunc; ++a)
        for (int b = 0; b < sj.nfunc; ++b) {
          const std::size_t mu = si.offset + static_cast<std::size_t>(a), nu = sj.offset + static_cast<std::size_t>(b);
          const double* row = &B[packed_pair_index(std::max(mu, nu), std::min(mu, nu)) * m];
          for (std::size_t P = 0; P < m; ++P, ++k) err = std::max(err, std::fabs(Bp[k] - row[P]));
        }
    }
    CHECK(k == Bp.size());
    CHECK(err <= 1e-12 * max_abs_of(B));
  }
}

TEST_CASE("apply_inverse_root: zero rows are skipped and stay exact zeros, the rest equals T X") {
  const Sys s;
  const std::size_t m = s.aux.nbf(), nrow = 300;
  // rows 0..69 nonzero (one consecutive block, in place), then every third row nonzero (gathered blocks),
  // rows 250.. zero
  auto nonzero = [](std::size_t r) { return r < 70 || (r < 250 && r % 3 == 0); };
  std::mt19937_64 rng(3);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec T(nrow * m, 0.0);
  for (std::size_t r = 0; r < nrow; ++r)
    if (nonzero(r))
      for (std::size_t P = 0; P < m; ++P) T[r * m + P] = u(rng);
  for (FitOptions::Solver solver : {FitOptions::Solver::Cholesky, FitOptions::Solver::Eigen}) {
    const DensityFitter f1(s.aux, fit_opts(1, solver)), f4(s.aux, fit_opts(4, solver));
    const Vec ref = times_root(T, f1.inverse_root(), nrow, m);
    Vec B1 = T, B4 = T;
    f1.apply_inverse_root(nrow, B1.data());
    f4.apply_inverse_root(nrow, B4.data());
    CHECK(max_diff(B1, ref) <= 1e-12 * max_abs_of(ref));
    bool zeros = true;
    for (std::size_t r = 0; r < nrow; ++r)
      if (!nonzero(r))
        for (std::size_t Q = 0; Q < m; ++Q) zeros = zeros && B1[r * m + Q] == 0.0 && !std::signbit(B1[r * m + Q]);
    CHECK(zeros);
    const std::span<const double> X1 = f1.inverse_root(), X4 = f4.inverse_root();
    if (std::memcmp(X1.data(), X4.data(), X1.size() * sizeof(double)) == 0) CHECK(same_bits(B1, B4));
  }
}

TEST_CASE("b_tensor_pairs: Q slices are exactly the columns of the full-range batched output") {
  const Sys s;
  const std::size_t m = s.aux.nbf();
  for (FitOptions::Solver solver : {FitOptions::Solver::Cholesky, FitOptions::Solver::Eigen}) {
    const DensityFitter fit(s.aux, fit_opts(3, solver));
    const std::vector<ShellPair> pairs = coulomb_3c_significant_pairs(s.orb, s.aux, fit.options().exec);
    const std::size_t rows = pair_blocks_size(s.orb, s.aux, pairs) / m;
    Vec full(rows * m);
    fit.b_tensor_pairs(s.orb, pairs, 0, m, full.data());
    Vec two(rows * m);  // the default overload makes two passes: equal to rounding, not to the bit
    fit.b_tensor_pairs(s.orb, pairs, two.data());
    CHECK(max_diff(full, two) <= 1e-12 * max_abs_of(two));
    REQUIRE(m > 256);
    for (const auto& range : {std::pair<std::size_t, std::size_t>{0, m}, {0, 1}, {5, 200}, {128, 256},
                              {127, 129}, {m - 1, m}, {m - 70, m}, {7, 7}}) {
      const auto q0 = range.first, q1 = range.second;
      Vec sl(rows * (q1 - q0), -1.0);
      fit.b_tensor_pairs(s.orb, pairs, q0, q1, sl.data());
      bool ok = true;
      for (std::size_t r = 0; r < rows && ok; ++r)
        ok = q1 == q0 || std::memcmp(&sl[r * (q1 - q0)], &full[r * m + q0], (q1 - q0) * sizeof(double)) == 0;
      CHECK_MESSAGE(ok, "slice [" << q0 << ", " << q1 << ")");
    }
    Vec dummy(1);
    CHECK_THROWS_AS(fit.b_tensor_pairs(s.orb, pairs, 5, 4, dummy.data()), std::invalid_argument);
    CHECK_THROWS_AS(fit.b_tensor_pairs(s.orb, pairs, 0, m + 1, dummy.data()), std::invalid_argument);
  }
}

TEST_CASE("large Cholesky Q slices match the full batched transform across tile boundaries") {
  if (!BITE_HAVE_MKL) return;
  const Basis orb = load_basis(h2(), "sto-3g"), aux = load_basis(alkane(10), "def2-universal-jkfit");
  const std::size_t naux = aux.nbf();
  REQUIRE(naux >= 768);
  const DensityFitter fit(aux, fit_opts(2, FitOptions::Solver::Cholesky));
  const std::vector<ShellPair> pairs = {{0, 0}, {1, 0}, {1, 1}};
  const std::size_t rows = pair_blocks_size(orb, aux, pairs) / naux;
  Vec full(rows * naux), reference(full.size());
  fit.b_tensor_pairs(orb, pairs, 0, naux, full.data());
  fit.b_tensor_pairs(orb, pairs, reference.data());
  CHECK(max_diff(full, reference) <= 1e-12 * max_abs_of(reference));
  for (auto [q0, q1] : {std::pair<std::size_t, std::size_t>{0, 1}, {255, 257}, {259, 260}, {naux - 1, naux}}) {
    const std::size_t width = q1 - q0;
    Vec slice(rows * width);
    fit.b_tensor_pairs(orb, pairs, q0, q1, slice.data());
    CAPTURE(q0);
    CAPTURE(q1);
    for (std::size_t r = 0; r < rows; ++r)
      CHECK(std::memcmp(slice.data() + r * width, full.data() + r * naux + q0, width * sizeof(double)) == 0);
  }
}

TEST_CASE("b_tensor: identical bits at 1 and 4 threads") {
  const Sys s;
  const DensityFitter f1(s.aux, fit_opts(1, FitOptions::Solver::Auto)), f4(s.aux, fit_opts(4, FitOptions::Solver::Auto));
  // X comes from LAPACK and may differ in the last bits between thread counts: the batched code is bit-identical
  // given X, so with a different X only closeness is required (and said)
  const std::span<const double> X1 = f1.inverse_root(), X4 = f4.inverse_root();
  const bool same_x = std::memcmp(X1.data(), X4.data(), X1.size() * sizeof(double)) == 0;
  if (!same_x) MESSAGE("inverse roots differ in the last bits between 1 and 4 threads: comparing to rounding only");
  auto check = [&](const Vec& a, const Vec& b) {
    if (same_x) CHECK(same_bits(a, b));
    else CHECK(max_diff(a, b) <= 1e-9 * max_abs_of(a));
  };
  check(f1.b_tensor_packed(s.orb), f4.b_tensor_packed(s.orb));
  const std::vector<ShellPair> pairs = coulomb_3c_significant_pairs(s.orb, s.aux, f1.options().exec);
  Vec p1(pair_blocks_size(s.orb, s.aux, pairs)), p4(p1.size());
  f1.b_tensor_pairs(s.orb, pairs, 3, 200, p1.data());
  f4.b_tensor_pairs(s.orb, pairs, 3, 200, p4.data());
  check(p1, p4);
}

TEST_CASE("eigen B transforms skip the dropped modes and preserve their zero columns") {
  const Basis orb = load_basis(h2(), "sto-3g");
  std::vector<Shell> basis_shells{
      {0, {0.0, 0.0, 0.0}, {1.0}, {1.0}}, {0, {0.0, 0.0, 0.0}, {1.0}, {1.0}},
      {0, {0.0, 0.0, 1.4}, {0.5}, {1.0}}};
  const Basis aux(basis_shells, Angular::Spherical);
  const DensityFitter fit(aux, fit_opts(2, FitOptions::Solver::Eigen));
  const std::size_t naux = fit.naux(), n0 = fit.info().ndropped;
  REQUIRE(n0 == 1);
  const Vec T = coulomb_3c_packed(orb, aux);
  const Vec expected = times_root(T, fit.inverse_root(), T.size() / naux, naux);
  const Vec packed = fit.b_tensor_packed(orb);
  CHECK(max_diff(packed, expected) <= 1e-13 * max_abs_of(expected));
  const std::vector<ShellPair> pairs{{0, 0}, {1, 0}, {1, 1}};
  Vec full(packed.size()), slice(packed.size() / naux);
  fit.b_tensor_pairs(orb, pairs, 0, naux, full.data());
  fit.b_tensor_pairs(orb, pairs, 0, n0, slice.data());
  CHECK(max_diff(full, expected) <= 1e-13 * max_abs_of(expected));
  for (double v : slice) CHECK(v == 0.0);

  // Force the gather/scatter path with nonzero rows separated by exactly zero input rows.
  Vec mixed{2.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.4, 0.1, 0.9};
  const Vec mixed_expected = times_root(mixed, fit.inverse_root(), mixed.size() / naux, naux);
  fit.apply_inverse_root(mixed.size() / naux, mixed.data());
  CHECK(max_diff(mixed, mixed_expected) <= 1e-13 * max_abs_of(mixed_expected));

  basis_shells.front().coefficients = {0.0};
  const Basis zero_aux({basis_shells.front()}, Angular::Spherical, Normalization::Raw);
  const DensityFitter zero_fit(zero_aux, fit_opts(1, FitOptions::Solver::Eigen));
  CHECK(zero_fit.info().ndropped == zero_fit.naux());
  double value = 2.0;
  zero_fit.apply_inverse_root(1, &value);
  CHECK(value == 0.0);
}

TEST_CASE("fixed metric threading reproduces the inverse root, B tensor and fit coefficients") {
  const Sys s;
  const Vec D = core_density(s.orb, s.at);
  for (const auto solver : {FitOptions::Solver::Cholesky, FitOptions::Solver::Eigen}) {
    const DensityFitter f1(s.aux, fit_opts(1, solver));
    const DensityFitter f4(s.aux, fit_opts(4, solver), 1);
    CHECK(f4.options().exec.nthreads == 4);
    const auto x1 = f1.inverse_root(), x4 = f4.inverse_root();
    REQUIRE(x1.size() == x4.size());
    CHECK(std::memcmp(x1.data(), x4.data(), x1.size_bytes()) == 0);
    CHECK(same_bits(f1.b_tensor_packed(s.orb), f4.b_tensor_packed(s.orb)));
    CHECK(same_bits(f1.fit(s.orb, D), f4.fit(s.orb, D)));
  }
  CHECK_THROWS_AS(DensityFitter(s.aux, {}, -1), std::invalid_argument);
}

TEST_CASE("b_tensor: packed transform agrees with the 64-row dtrmm version (v1)") {
  const Sys s;
  for (FitOptions::Solver solver : {FitOptions::Solver::Cholesky, FitOptions::Solver::Eigen}) {
    const DensityFitter fit(s.aux, fit_opts(2, solver));
    const Vec B = fit.b_tensor_packed(s.orb);
    Vec V(B.size());
    drv::b_tensor_packed_v1(fit, s.orb, V.data());
    const double rel = max_diff(B, V) / max_abs_of(B);
    MESSAGE("packed: max |new - v1| / max |new| = " << rel);
    CHECK(rel <= 1e-12);
  }
}
