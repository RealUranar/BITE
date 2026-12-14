// drivers/linalg: the plain C++ fallback (called directly, also in MKL builds) and the dispatching front
// end (MKL when available) on random SPD / symmetric / general matrices; failure reporting.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include "common/portable_random.hpp"
#include <vector>

#include "drivers/deriv_detail.hpp"
#include "drivers/linalg.hpp"

using namespace bite;

namespace {

using Vec = std::vector<double>;

Vec random_matrix(int m, int n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec a(static_cast<std::size_t>(m) * static_cast<std::size_t>(n));
  for (double& x : a) x = u(rng);
  return a;
}

/// SPD matrix with prescribed condition ~ cond: Q diag(geometric spectrum) Q^T
Vec spd(int n, double cond, unsigned seed) {
  Vec A = random_matrix(n, n, seed), Q(A.size()), w(static_cast<std::size_t>(n));
  // symmetric random -> eigenvectors as an orthogonal matrix
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < i; ++j) A[static_cast<std::size_t>(j * n + i)] = A[static_cast<std::size_t>(i * n + j)];
  Q = A;
  la::fallback::eigh(n, Q.data(), w.data());
  Vec S(A.size(), 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0.0;
      for (int k = 0; k < n; ++k) {
        const double lam = n > 1 ? std::pow(cond, -static_cast<double>(k) / (n - 1)) : 1.0;
        s += Q[static_cast<std::size_t>(i * n + k)] * lam * Q[static_cast<std::size_t>(j * n + k)];
      }
      S[static_cast<std::size_t>(i * n + j)] = s;
    }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < i; ++j) S[static_cast<std::size_t>(j * n + i)] = S[static_cast<std::size_t>(i * n + j)];
  return S;
}

double naive(bool ta, bool tb, const Vec& A, int lda, const Vec& B, int ldb, int i, int j, int k) {
  double s = 0.0;
  for (int p = 0; p < k; ++p) {
    const double a = ta ? A[static_cast<std::size_t>(p * lda + i)] : A[static_cast<std::size_t>(i * lda + p)];
    const double b = tb ? B[static_cast<std::size_t>(j * ldb + p)] : B[static_cast<std::size_t>(p * ldb + j)];
    s += a * b;
  }
  return s;
}

void check_cholesky(bool use_fallback) {
  for (int n : {1, 2, 7, 64, 300}) {
    const Vec A = spd(n, 1e6, 11u + static_cast<unsigned>(n));
    Vec L = A;
    const int info = use_fallback ? la::fallback::cholesky(n, L.data()) : la::cholesky(n, L.data(), 1);
    REQUIRE(info == 0);
    double err = 0.0, amax = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        if (j > i) CHECK(L[static_cast<std::size_t>(i * n + j)] == 0.0);
        double s = 0.0;
        for (int k = 0; k <= std::min(i, j); ++k) s += L[static_cast<std::size_t>(i * n + k)] * L[static_cast<std::size_t>(j * n + k)];
        err = std::max(err, std::fabs(s - A[static_cast<std::size_t>(i * n + j)]));
        amax = std::max(amax, std::fabs(A[static_cast<std::size_t>(i * n + j)]));
      }
    CHECK(err <= 1e-13 * amax);
    // solve with 3 right-hand sides
    const int nrhs = 3;
    const Vec X0 = random_matrix(nrhs, n, 5u);
    Vec B(static_cast<std::size_t>(nrhs * n), 0.0);
    for (int r = 0; r < nrhs; ++r)
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) B[static_cast<std::size_t>(r * n + i)] += A[static_cast<std::size_t>(i * n + j)] * X0[static_cast<std::size_t>(r * n + j)];
    if (use_fallback)
      la::fallback::cholesky_solve(n, nrhs, L.data(), B.data());
    else
      la::cholesky_solve(n, nrhs, L.data(), B.data(), 1);
    double xe = 0.0;
    for (std::size_t i = 0; i < B.size(); ++i) xe = std::max(xe, std::fabs(B[i] - X0[i]));
    INFO("n=" << n << " solve error " << xe);
    CHECK(xe <= 1e-8);  // condition 1e6
    // condition estimate within a factor 10 of the exact 2-norm-based value (1e6 up to norm equivalence)
    const double c = use_fallback ? la::fallback::cholesky_condition(n, L.data(), la::norm1(n, A.data()))
                                  : la::cholesky_condition(n, L.data(), la::norm1(n, A.data()), 1);
    INFO("n=" << n << " cond estimate " << c);
    if (n > 1) {
      CHECK(c >= 1e5);
      CHECK(c <= 1e6 * n);
    }
  }
}

void check_failure(bool use_fallback) {
  // indefinite in the 3rd leading minor
  const int n = 4;
  Vec A = {4, 2, 0, 0,  //
           2, 5, 3, 0,  //
           0, 3, 1, 0,  //
           0, 0, 0, 1};
  const int info = use_fallback ? la::fallback::cholesky(n, A.data()) : la::cholesky(n, A.data(), 1);
  CHECK(info == 3);
  Vec Z(9, 0.0);  // singular
  CHECK((use_fallback ? la::fallback::cholesky(3, Z.data()) : la::cholesky(3, Z.data(), 1)) == 1);
  Vec N = {1.0, 0.0, 0.0, std::nan("")};
  CHECK((use_fallback ? la::fallback::cholesky(2, N.data()) : la::cholesky(2, N.data(), 1)) == 2);
}

void check_eigh(bool use_fallback) {
  for (int n : {1, 2, 3, 10, 120}) {
    Vec A = random_matrix(n, n, 99u + static_cast<unsigned>(n));
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < i; ++j) A[static_cast<std::size_t>(j * n + i)] = A[static_cast<std::size_t>(i * n + j)];
    if (n == 10) {  // degenerate eigenvalues
      std::fill(A.begin(), A.end(), 0.0);
      for (int i = 0; i < n; ++i) A[static_cast<std::size_t>(i * n + i)] = i < 5 ? 2.0 : -1.0;
    }
    Vec V = A, w(static_cast<std::size_t>(n));
    const int info = use_fallback ? la::fallback::eigh(n, V.data(), w.data()) : la::eigh(n, V.data(), w.data(), 1);
    REQUIRE(info == 0);
    for (int k = 1; k < n; ++k) CHECK(w[static_cast<std::size_t>(k - 1)] <= w[static_cast<std::size_t>(k)]);
    double rec = 0.0, orth = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        double s = 0.0, o = 0.0;
        for (int k = 0; k < n; ++k) {
          s += V[static_cast<std::size_t>(i * n + k)] * w[static_cast<std::size_t>(k)] * V[static_cast<std::size_t>(j * n + k)];
          o += V[static_cast<std::size_t>(k * n + i)] * V[static_cast<std::size_t>(k * n + j)];
        }
        rec = std::max(rec, std::fabs(s - A[static_cast<std::size_t>(i * n + j)]));
        orth = std::max(orth, std::fabs(o - (i == j ? 1.0 : 0.0)));
      }
    INFO("n=" << n << " reconstruction " << rec << " orthogonality " << orth);
    CHECK(rec <= 1e-12 * n);
    CHECK(orth <= 1e-12 * n);
  }
}

void check_blas(bool use_fallback) {
  const int m = 37, n = 29, k = 300;
  for (int ta = 0; ta < 2; ++ta)
    for (int tb = 0; tb < 2; ++tb) {
      const int lda = ta ? m + 3 : k + 1, ldb = tb ? k + 2 : n + 5, ldc = n + 1;
      const Vec A = random_matrix(ta ? k : m, lda, 1u), B = random_matrix(tb ? n : k, ldb, 2u);
      Vec C = random_matrix(m, ldc, 3u), C0 = C;
      if (use_fallback)
        la::fallback::gemm(ta, tb, m, n, k, 0.7, A.data(), lda, B.data(), ldb, -0.3, C.data(), ldc);
      else
        la::gemm(ta, tb, m, n, k, 0.7, A.data(), lda, B.data(), ldb, -0.3, C.data(), ldc, 1);
      double e = 0.0;
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
          e = std::max(e, std::fabs(C[static_cast<std::size_t>(i * ldc + j)] -
                                    (0.7 * naive(ta, tb, A, lda, B, ldb, i, j, k) - 0.3 * C0[static_cast<std::size_t>(i * ldc + j)])));
      CHECK(e <= 1e-12);
    }
  for (int t = 0; t < 2; ++t) {
    const Vec A = random_matrix(m, n + 2, 4u), x = random_matrix(1, t ? m : n, 5u);
    Vec y = random_matrix(1, t ? n : m, 6u), y0 = y;
    if (use_fallback)
      la::fallback::gemv(t, m, n, 1.5, A.data(), n + 2, x.data(), 0.5, y.data());
    else
      la::gemv(t, m, n, 1.5, A.data(), n + 2, x.data(), 0.5, y.data(), 1);
    double e = 0.0;
    for (int i = 0; i < (t ? n : m); ++i) {
      double s = 0.0;
      for (int j = 0; j < (t ? m : n); ++j)
        s += (t ? A[static_cast<std::size_t>(j * (n + 2) + i)] : A[static_cast<std::size_t>(i * (n + 2) + j)]) * x[static_cast<std::size_t>(j)];
      e = std::max(e, std::fabs(y[static_cast<std::size_t>(i)] - (1.5 * s + 0.5 * y0[static_cast<std::size_t>(i)])));
    }
    CHECK(e <= 1e-12);
  }
  // beta = 0 ignores NaN in C
  Vec A = {1, 2, 3, 4}, B = {1, 0, 0, 1}, C = {std::nan(""), std::nan(""), std::nan(""), std::nan("")};
  if (use_fallback)
    la::fallback::gemm(false, false, 2, 2, 2, 1.0, A.data(), 2, B.data(), 2, 0.0, C.data(), 2);
  else
    la::gemm(false, false, 2, 2, 2, 1.0, A.data(), 2, B.data(), 2, 0.0, C.data(), 2, 1);
  CHECK(C == A);
}

}  // namespace

TEST_CASE("linalg fallback: Cholesky, solve, condition estimate") { check_cholesky(true); }
TEST_CASE("linalg fallback: Cholesky failure report") { check_failure(true); }
TEST_CASE("linalg fallback: symmetric eigen-decomposition") { check_eigh(true); }
TEST_CASE("linalg fallback: gemm / gemv") { check_blas(true); }

TEST_CASE("linalg front end (MKL when available)") {
  INFO("MKL: " << la::have_mkl());
  check_cholesky(false);
  check_failure(false);
  check_eigh(false);
  check_blas(false);
}

TEST_CASE("linalg: fallback and front end agree") {
  const int n = 80;
  const Vec A = spd(n, 1e3, 7u);
  Vec L1 = A, L2 = A;
  REQUIRE(la::fallback::cholesky(n, L1.data()) == 0);
  REQUIRE(la::cholesky(n, L2.data(), 1) == 0);
  double d = 0.0;
  for (std::size_t i = 0; i < L1.size(); ++i) d = std::max(d, std::fabs(L1[i] - L2[i]));
  CHECK(d <= 1e-13);
  Vec V1 = A, V2 = A, w1(n), w2(n);
  REQUIRE(la::fallback::eigh(n, V1.data(), w1.data()) == 0);
  REQUIRE(la::eigh(n, V2.data(), w2.data(), 1) == 0);
  for (int k = 0; k < n; ++k) CHECK(std::fabs(w1[static_cast<std::size_t>(k)] - w2[static_cast<std::size_t>(k)]) <= 1e-13);
}

TEST_CASE("linalg: invert_lower times the factor is the identity (fallback and front end)") {
  for (int n : {1, 9, 70, 133}) {
    const std::size_t un = static_cast<std::size_t>(n);
    Vec L = spd(n, 1e4, 31u + static_cast<unsigned>(n));
    REQUIRE(la::fallback::cholesky(n, L.data()) == 0);
    for (int which = 0; which < 2; ++which) {
      Vec Y = L;
      REQUIRE((which == 0 ? la::fallback::invert_lower(n, Y.data()) : la::invert_lower(n, Y.data(), 1)) == 0);
      double d = 0.0;
      for (std::size_t i = 0; i < un; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
          double s = 0.0;
          for (std::size_t k = j; k <= i; ++k) s += L[i * un + k] * Y[k * un + j];
          d = std::max(d, std::fabs(s - (i == j ? 1.0 : 0.0)));
        }
      CAPTURE(n);
      CAPTURE(which);
      CHECK(d <= 1e-11);
    }
  }
  Vec Z = {1.0, 0.0, 2.0, 0.0};  // zero diagonal element
  CHECK(la::fallback::invert_lower(2, Z.data()) == 2);
}

TEST_CASE("linalg: trmm_right_upper equals the general product with the upper triangle") {
  for (int n : {1, 7, 64, 131, 769}) {
    const int m = 37;
    const std::size_t un = static_cast<std::size_t>(n);
    Vec U = random_matrix(n, n, 21u + static_cast<unsigned>(n)), Uz = U;
    for (std::size_t i = 0; i < un; ++i)
      for (std::size_t j = 0; j < i; ++j) Uz[i * un + j] = 0.0;  // U keeps junk below the diagonal: must not be read
    const Vec B = random_matrix(m, n, 5u);
    Vec ref(B.size());
    la::fallback::gemm(false, false, m, n, n, 1.0, B.data(), n, Uz.data(), n, 0.0, ref.data(), n);
    Vec b1 = B, b2 = B, b3 = B;
    la::fallback::trmm_right_upper(m, n, U.data(), b1.data());
    la::trmm_right_upper(m, n, U.data(), b2.data(), 1);
    la::trmm_right_upper_tiled(m, n, U.data(), b3.data(), 256, 1);
    double d1 = 0.0, d2 = 0.0, d3 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      d1 = std::max(d1, std::fabs(b1[i] - ref[i]));
      d2 = std::max(d2, std::fabs(b2[i] - ref[i]));
      d3 = std::max(d3, std::fabs(b3[i] - ref[i]));
    }
    CAPTURE(n);
    CHECK(d1 <= 1e-13 * n);
    CHECK(d2 <= 1e-13 * n);
    CHECK(d3 <= 1e-13 * n);
  }
}

TEST_CASE("linalg: fixed-tile Cholesky and inverse transpose are correct and have the same bits for every thread count") {
  // 600 = two full 256 tiles and a ragged one
  for (int n : {5, 300, 600}) {
    const std::size_t un = static_cast<std::size_t>(n);
    const Vec A = spd(n, 1e6, 77u + static_cast<unsigned>(n));
    Vec L = A;
    REQUIRE(la::cholesky_fixed_tiles(n, L.data(), 1) == 0);
    double amax = 0.0, res = 0.0;
    std::size_t nonzero = 0;  // strict upper triangle of L, then strict lower triangle of X
    for (double v : A) amax = std::max(amax, std::fabs(v));
    for (std::size_t i = 0; i < un; ++i)
      for (std::size_t j = 0; j < un; ++j) {
        if (j > i) nonzero += L[i * un + j] != 0.0;
        if (j > i) continue;
        double s = 0.0;
        for (std::size_t k = 0; k <= j; ++k) s += L[i * un + k] * L[j * un + k];
        res = std::max(res, std::fabs(s - A[i * un + j]));
      }
    CAPTURE(n);
    CHECK(res <= 1e-13 * amax);
    CHECK(nonzero == 0);
    Vec X(un * un, -1.0);
    REQUIRE(la::inverse_transpose_lower_fixed(n, L.data(), X.data(), 1) == 0);
    double d = 0.0;  // L^T X = I
    for (std::size_t i = 0; i < un; ++i)
      for (std::size_t j = 0; j < un; ++j) {
        if (j < i) nonzero += X[i * un + j] != 0.0;
        double s = 0.0;
        for (std::size_t k = i; k <= j; ++k) s += L[k * un + i] * X[k * un + j];
        d = std::max(d, std::fabs(s - (i == j ? 1.0 : 0.0)));
      }
    CHECK(d <= 1e-10);
    CHECK(nonzero == 0);
    for (int nt : {2, 3, 8}) {
      Vec Lt = A, Xt(un * un, -1.0);
      REQUIRE(la::cholesky_fixed_tiles(n, Lt.data(), nt) == 0);
      REQUIRE(la::inverse_transpose_lower_fixed(n, Lt.data(), Xt.data(), nt) == 0);
      CAPTURE(nt);
      CHECK(std::memcmp(Lt.data(), L.data(), un * un * sizeof(double)) == 0);
      CHECK(std::memcmp(Xt.data(), X.data(), un * un * sizeof(double)) == 0);
    }
  }
  // failure reports as la::cholesky: leading minor of order 501 (third tile), the small cases in one tile
  Vec A = spd(600, 1e3, 5u);
  A[500 * 600 + 500] = -1.0;
  Vec F = A;
  CHECK(la::cholesky_fixed_tiles(600, A.data(), 4) == 501);
  CHECK(la::fallback::cholesky(600, F.data()) == 501);
  Vec S = {4, 2, 0, 0, 2, 5, 3, 0, 0, 3, 1, 0, 0, 0, 0, 1};
  CHECK(la::cholesky_fixed_tiles(4, S.data(), 2) == 3);
  Vec N = spd(300, 10.0, 6u);
  N[280 * 300 + 280] = std::nan("");
  CHECK(la::cholesky_fixed_tiles(300, N.data(), 2) == 281);
  // NaN off the diagonal tiles: same argument error as la::cholesky (LAPACKE NaN check) where LAPACKE is used
  Vec P = spd(600, 10.0, 7u), Q = P;
  P[599 * 600 + 3] = std::nan("");
  Q[599 * 600 + 3] = std::nan("");
  if (la::have_mkl()) {
    CHECK_THROWS_AS(la::cholesky(600, Q.data(), 1), std::invalid_argument);
    CHECK_THROWS_AS(la::cholesky_fixed_tiles(600, P.data(), 4), std::invalid_argument);
  } else {
    bool threw_ref = false, threw_fixed = false;
    int r_ref = 0, r_fixed = 0;
    try { r_ref = la::cholesky(600, Q.data(), 1); } catch (const std::invalid_argument&) { threw_ref = true; }
    try { r_fixed = la::cholesky_fixed_tiles(600, P.data(), 4); } catch (const std::invalid_argument&) { threw_fixed = true; }
    CHECK(threw_ref == threw_fixed);
    if (!threw_ref) CHECK((r_ref == 0) == (r_fixed == 0));
  }
  const Vec Z = {1.0, 0.0, 2.0, 0.0};  // zero diagonal element
  Vec XZ(4);
  CHECK(la::inverse_transpose_lower_fixed(2, Z.data(), XZ.data(), 2) == 2);
}

TEST_CASE("linalg: blas_int converts or throws, never wraps; ri_jk_gradient checks its BLAS sizes up front") {
  constexpr std::size_t imax = static_cast<std::size_t>(std::numeric_limits<int>::max());
  CHECK(la::blas_int(std::size_t{0}, "n") == 0);
  CHECK(la::blas_int(imax, "n") == std::numeric_limits<int>::max());
  CHECK_THROWS_AS(la::blas_int(imax + 1, "n"), std::length_error);
  CHECK(la::blas_int(46340, 46340, "n^2") == 46340 * 46340);
  CHECK(la::blas_int(imax, 1, "n") == std::numeric_limits<int>::max());
  CHECK(la::blas_int(0, std::numeric_limits<std::size_t>::max(), "0 x huge") == 0);
  CHECK_THROWS_AS(la::blas_int(46341, 46341, "n^2"), std::length_error);
  // a product that would wrap to a small positive int (2^32 + 2^16 -> 2^16) or overflow size_t is refused
  CHECK_THROWS_AS(la::blas_int(std::size_t{1} << 16, (std::size_t{1} << 16) + 1, "wrap"), std::length_error);
  CHECK_THROWS_AS(la::blas_int(std::size_t{1} << 40, std::size_t{1} << 40, "overflow"), std::length_error);
  try {
    la::blas_int(std::size_t{100000}, std::size_t{30000}, "bite::x: nbf * naux");
    FAIL("no exception");
  } catch (const std::length_error& e) {
    const std::string m = e.what();
    CHECK(m.find("bite::x: nbf * naux") != std::string::npos);
    CHECK(m.find("100000 x 30000") != std::string::npos);
    CHECK(m.find("32-bit BLAS") != std::string::npos);
  }
  // ri_jk_gradient: nbf * naux (row stride of H), nbf^2 (rank^2), nk * nbf (combined rank); nothing is allocated
  CHECK_NOTHROW(detail::ri_jk_check_blas_sizes(1000, 5000, 4));
  CHECK_NOTHROW(detail::ri_jk_check_blas_sizes(100000, 30000, 0));  // no K term: the K part does not run
  CHECK_THROWS_AS(detail::ri_jk_check_blas_sizes(100000, 30000, 1), std::length_error);   // 3e9 > 2^31 - 1
  CHECK_THROWS_AS(detail::ri_jk_check_blas_sizes(65536, 65537, 1), std::length_error);    // 2^32 + 2^16 would wrap
  CHECK_THROWS_AS(detail::ri_jk_check_blas_sizes(50000, 10, 1), std::length_error);       // nbf^2 > 2^31 - 1
  CHECK_THROWS_AS(detail::ri_jk_check_blas_sizes(1000, 10, 3000000), std::length_error);  // nk * nbf
  try {
    detail::ri_jk_check_blas_sizes(100000, 30000, 1);
    FAIL("no exception");
  } catch (const std::length_error& e) {
    CHECK(std::string(e.what()).find("ri_jk_gradient: nbf * naux") != std::string::npos);
  }
}
