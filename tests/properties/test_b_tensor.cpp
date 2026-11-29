// DensityFitter::b_tensor_packed / b_tensor_pairs (batched: integrals transformed while in cache), the Q slices
// of b_tensor_pairs and half_transform_pairs:
//   * against T X with T = coulomb_3c_packed and X = inverse_root() in plain loops (Cholesky and eigen path)
//   * Q slices equal the columns of the full output exactly
//   * half_transform_pairs against an explicit contraction of the full B, pair list in scrambled order
//   * identical bits at 1 and 4 threads (given the same X)
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"

using namespace bite;
using namespace bite::testing;

namespace bite::drv {  // the previous transformation (src/drivers/density_fit.cpp)
void b_tensor_packed_v1(const DensityFitter& df, const Basis& orb, double* out);
void b_tensor_pairs_v1(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, double* out);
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
  std::vector<Atom> at = testing::alkane(2);  // ethane: naux > 300, several column tiles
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
  std::uniform_real_distribution<double> u(-1.0, 1.0);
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
    for (auto [q0, q1] : {std::pair<std::size_t, std::size_t>{0, m}, {0, 1}, {5, 200}, {128, 256}, {127, 129}, {m - 1, m}, {m - 70, m}, {7, 7}}) {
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

TEST_CASE("half_transform_pairs equals the explicit contraction of the full B") {
  const Sys s;
  const std::size_t n = s.orb.nbf(), m = s.aux.nbf(), nvec = 5;
  const DensityFitter fit(s.aux, fit_opts(3, FitOptions::Solver::Auto));
  std::vector<ShellPair> pairs = coulomb_3c_significant_pairs(s.orb, s.aux, fit.options().exec);
  // scrambled order, one repeat (adds again)
  std::mt19937_64 rng(11);
  std::shuffle(pairs.begin(), pairs.end(), rng);
  pairs.push_back(pairs.front());
  const Vec B = fit.b_tensor_packed(s.orb);  // symmetric full tensor through the packed rows
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec C(n * nvec);
  for (double& x : C) x = u(rng);
  Vec Zref(n * nvec * m, 0.0), Z(n * nvec * m, 0.0);
  for (const ShellPair& pr : pairs) {
    const ShellView si = s.orb.shell(pr.i), sj = s.orb.shell(pr.j);
    for (int a = 0; a < si.nfunc; ++a)
      for (int b = 0; b < sj.nfunc; ++b) {
        const std::size_t mu = si.offset + static_cast<std::size_t>(a), nu = sj.offset + static_cast<std::size_t>(b);
        const double* row = &B[packed_pair_index(std::max(mu, nu), std::min(mu, nu)) * m];
        for (std::size_t i = 0; i < nvec; ++i)
          for (std::size_t Q = 0; Q < m; ++Q) {
            Zref[(mu * nvec + i) * m + Q] += C[nu * nvec + i] * row[Q];
            if (pr.i != pr.j) Zref[(nu * nvec + i) * m + Q] += C[mu * nvec + i] * row[Q];
          }
      }
  }
  fit.half_transform_pairs(s.orb, pairs, nvec, C.data(), Z.data());
  CHECK(max_diff(Z, Zref) <= 1e-11 * max_abs_of(Zref));
  // accumulates: a second call doubles
  fit.half_transform_pairs(s.orb, pairs, nvec, C.data(), Z.data());
  for (double& x : Zref) x *= 2.0;
  CHECK(max_diff(Z, Zref) <= 1e-11 * max_abs_of(Zref));
}

TEST_CASE("b_tensor and half_transform_pairs: identical bits at 1 and 4 threads") {
  const Sys s;
  const std::size_t n = s.orb.nbf(), m = s.aux.nbf(), nvec = 4;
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
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec C(n * nvec);
  for (double& x : C) x = u(rng);
  Vec Z1(n * nvec * m, 0.0), Z4(n * nvec * m, 0.0);
  f1.half_transform_pairs(s.orb, pairs, nvec, C.data(), Z1.data());
  f4.half_transform_pairs(s.orb, pairs, nvec, C.data(), Z4.data());
  check(Z1, Z4);
}

TEST_CASE("b_tensor: tiled triangular product agrees with the 64-row dtrmm version (v1), packed and pairs") {
  const Sys s;
  for (FitOptions::Solver solver : {FitOptions::Solver::Cholesky, FitOptions::Solver::Eigen}) {
    const DensityFitter fit(s.aux, fit_opts(2, solver));
    const Vec B = fit.b_tensor_packed(s.orb);
    Vec V(B.size());
    drv::b_tensor_packed_v1(fit, s.orb, V.data());
    const double rel = max_diff(B, V) / max_abs_of(B);
    MESSAGE("packed: max |new - v1| / max |new| = " << rel);
    CHECK(rel <= 1e-12);
    const std::vector<ShellPair> pairs = coulomb_3c_significant_pairs(s.orb, s.aux, fit.options().exec);
    Vec P(pair_blocks_size(s.orb, s.aux, pairs)), PV(P.size());
    fit.b_tensor_pairs(s.orb, pairs, P.data());
    drv::b_tensor_pairs_v1(fit, s.orb, pairs, PV.data());
    const double relp = max_diff(P, PV) / max_abs_of(P);
    MESSAGE("pairs: max |new - v1| / max |new| = " << relp);
    CHECK(relp <= 1e-12);
  }
}
