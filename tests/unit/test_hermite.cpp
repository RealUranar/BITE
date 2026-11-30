// Unit tests of the McMurchie-Davidson building blocks (md/hermite.hpp) and the Workspace arena.
// No libcint: everything is checked against closed forms, pointwise identities and finite
// differences.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include "common/portable_random.hpp"
#include <vector>

#include "integrals/workspace.hpp"
#include "math/boys.hpp"
#include "md/hermite.hpp"

using namespace bite;

namespace {

using Vec = std::vector<double>;

double dfact_odd(int n) {  // (2n-1)!!
  double r = 1.0;
  for (int k = 1; k <= n; ++k) r *= (2 * k - 1);
  return r;
}

// Lambda_t(x; p, P), t = 0..tmax
void hermite_gaussians(int tmax, double p, double xP, double* lam) {
  lam[0] = std::exp(-p * xP * xP);
  if (tmax >= 1) lam[1] = 2.0 * p * xP * lam[0];
  for (int t = 1; t < tmax; ++t) lam[t + 1] = 2.0 * p * xP * lam[t] - 2.0 * p * t * lam[t - 1];
}

Vec r_table(int L, double alpha, const double PC[3], double omega = 0.0) {
  Vec R(static_cast<std::size_t>(md::nherm(L))), s(R.size());
  md::hermite_r(L, alpha, PC, omega, R.data(), s.data());
  return R;
}

}  // namespace

TEST_CASE("hermite: index helpers") {
  int h = 0;
  for (int N = 0; N <= 12; ++N)
    for (int t = N; t >= 0; --t)
      for (int u = N - t; u >= 0; --u, ++h) CHECK(md::herm_index(t, u, N - t - u) == h);
  CHECK(h == md::nherm(12));
}

TEST_CASE("hermite: E coefficients reproduce the Gaussian product pointwise") {
  std::mt19937_64 rng(2024);
  bite::testing::uniform_real_distribution<double> ulog(std::log(0.05), std::log(80.0));
  bite::testing::uniform_real_distribution<double> ux(-1.5, 1.5);
  bite::testing::uniform_real_distribution<double> u01(-1.0, 1.0);
  double worst = 0.0;
  for (int la = 0; la <= 8; ++la)
    for (int lb = 0; lb <= 8; ++lb)
      for (int variant = 0; variant < 4; ++variant) {
        // variant 0/1: general; 2: coincident centres; 3: one-centre (b = 0)
        const double a = std::exp(ulog(rng));
        const double b = (variant == 3) ? 0.0 : std::exp(ulog(rng));
        const double A = ux(rng);
        const double B = (variant == 2) ? A : ux(rng);
        const int lbe = (variant == 3) ? (lb % 3) : lb;  // b = 0 mostly used with lb = 0
        Vec E(md::e_size(la, lbe));
        md::hermite_e_1d(la, lbe, a, b, A - B, E.data());
        const double p = a + b, P = (a * A + b * B) / p;
        Vec lam(static_cast<std::size_t>(la + lbe + 1));
        for (int k = 0; k < 5; ++k) {
          const double x = P + 2.0 * u01(rng) / std::sqrt(p);
          hermite_gaussians(la + lbe, p, x - P, lam.data());
          for (int i = 0; i <= la; ++i)
            for (int j = 0; j <= lbe; ++j) {
              double sum = 0.0, scale = 0.0;
              for (int t = 0; t <= la + lbe; ++t) {
                const double v = E[md::e_index(la, lbe, i, j, t)] * lam[static_cast<std::size_t>(t)];
                if (t > i + j) CHECK(E[md::e_index(la, lbe, i, j, t)] == 0.0);
                sum += v;
                scale += std::abs(v);
              }
              const double direct = std::pow(x - A, i) * std::pow(x - B, j) *
                                    std::exp(-a * (x - A) * (x - A) - b * (x - B) * (x - B));
              const double err = std::abs(sum - direct) / (scale + std::abs(direct) + 1e-300);
              worst = std::max(worst, err);
              if (err > 1e-12) {
                CAPTURE(la); CAPTURE(lbe); CAPTURE(i); CAPTURE(j); CAPTURE(variant);
                CHECK(err <= 1e-12);
              }
            }
        }
      }
  MESSAGE("worst relative pointwise error: " << worst);
}

TEST_CASE("hermite: E closed forms") {
  const double a = 0.7, b = 1.9, X = 0.83, p = a + b, mu = a * b / p;
  Vec E(md::e_size(2, 1));
  md::hermite_e_1d(2, 1, a, b, X, E.data());
  const double E00 = std::exp(-mu * X * X), XPA = -b / p * X, XPB = a / p * X;
  CHECK(E[md::e_index(2, 1, 0, 0, 0)] == doctest::Approx(E00).epsilon(1e-15));
  CHECK(E[md::e_index(2, 1, 1, 0, 0)] == doctest::Approx(XPA * E00).epsilon(1e-15));
  CHECK(E[md::e_index(2, 1, 1, 0, 1)] == doctest::Approx(E00 / (2 * p)).epsilon(1e-15));
  CHECK(E[md::e_index(2, 1, 0, 1, 0)] == doctest::Approx(XPB * E00).epsilon(1e-15));
  CHECK(E[md::e_index(2, 1, 2, 0, 0)] == doctest::Approx((XPA * XPA + 1 / (2 * p)) * E00).epsilon(1e-14));
  CHECK(E[md::e_index(2, 1, 1, 1, 0)] == doctest::Approx((XPA * XPB + 1 / (2 * p)) * E00).epsilon(1e-14));
  // one-centre: E_0^{00} = 1 and the expansion of x_A^2: E_0 = 1/(2a), E_2 = 1/(4a^2)
  Vec E1(md::e_size(2, 0));
  md::hermite_e_1d(2, 0, a, 0.0, 0.0, E1.data());
  CHECK(E1[md::e_index(2, 0, 0, 0, 0)] == 1.0);
  CHECK(E1[md::e_index(2, 0, 2, 0, 0)] == doctest::Approx(1 / (2 * a)).epsilon(1e-15));
  CHECK(E1[md::e_index(2, 0, 2, 0, 1)] == 0.0);
  CHECK(E1[md::e_index(2, 0, 2, 0, 2)] == doctest::Approx(1 / (4 * a * a)).epsilon(1e-15));
  // 3-D entry point equals three 1-D calls
  const double A[3] = {0.1, -0.4, 1.2}, B[3] = {-0.3, 0.5, 1.2};
  Vec E3(3 * md::e_size(3, 2)), Ez(md::e_size(3, 2));
  md::hermite_e_3d(3, 2, a, b, A, B, E3.data());
  md::hermite_e_1d(3, 2, a, b, A[2] - B[2], Ez.data());
  for (std::size_t i = 0; i < Ez.size(); ++i) CHECK(E3[2 * Ez.size() + i] == Ez[i]);
}

TEST_CASE("hermite: R_000 = F_0 and low-order closed forms") {
  const double alpha = 0.9;
  const double PC[3] = {0.4, -0.7, 1.1};
  const double R2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
  double F[8];
  math::boys(7, alpha * R2, F);
  const Vec R = r_table(4, alpha, PC);
  const double X = PC[0], Y = PC[1], Z = PC[2], a2 = -2 * alpha;
  auto r = [&](int t, int u, int v) { return R[static_cast<std::size_t>(md::herm_index(t, u, v))]; };
  CHECK(r(0, 0, 0) == doctest::Approx(F[0]).epsilon(1e-15));
  CHECK(r(1, 0, 0) == doctest::Approx(X * a2 * F[1]).epsilon(1e-14));
  CHECK(r(0, 1, 0) == doctest::Approx(Y * a2 * F[1]).epsilon(1e-14));
  CHECK(r(0, 0, 1) == doctest::Approx(Z * a2 * F[1]).epsilon(1e-14));
  CHECK(r(2, 0, 0) == doctest::Approx(a2 * F[1] + X * X * a2 * a2 * F[2]).epsilon(1e-14));
  CHECK(r(1, 1, 0) == doctest::Approx(X * Y * a2 * a2 * F[2]).epsilon(1e-14));
  CHECK(r(1, 1, 1) == doctest::Approx(X * Y * Z * a2 * a2 * a2 * F[3]).epsilon(1e-14));
  CHECK(r(3, 0, 0) == doctest::Approx(3 * X * a2 * a2 * F[2] + X * X * X * a2 * a2 * a2 * F[3]).epsilon(1e-13));
}

TEST_CASE("hermite: R against central finite differences") {
  const int L = 7;
  const double alpha = 0.65, h = 1e-4;
  const double PC[3] = {0.35, -0.55, 0.8};
  const Vec R = r_table(L, alpha, PC);
  double worst = 0.0;
  for (int N = 0; N < L; ++N)
    for (int t = N; t >= 0; --t)
      for (int u = N - t; u >= 0; --u) {
        const int v = N - t - u;
        for (int d = 0; d < 3; ++d) {
          double pp[3] = {PC[0], PC[1], PC[2]}, pm[3] = {PC[0], PC[1], PC[2]};
          pp[d] += h;
          pm[d] -= h;
          const Vec Rp = r_table(N, alpha, pp), Rm = r_table(N, alpha, pm);
          const std::size_t i0 = static_cast<std::size_t>(md::herm_index(t, u, v));
          const double fd = (Rp[i0] - Rm[i0]) / (2 * h);
          const int tt = t + (d == 0), uu = u + (d == 1), vv = v + (d == 2);
          const double an = R[static_cast<std::size_t>(md::herm_index(tt, uu, vv))];
          const double err = std::abs(fd - an) / (std::abs(an) + 1e-3);
          worst = std::max(worst, err);
          CAPTURE(tt); CAPTURE(uu); CAPTURE(vv);
          CHECK(err < 2e-6);
        }
      }
  MESSAGE("worst finite-difference deviation: " << worst);
}

TEST_CASE("hermite: R symmetry under sign flips and at zero distance") {
  const int L = 12;
  const double alpha = 1.3;
  const double PC[3] = {0.21, -0.43, 0.67};
  const Vec R = r_table(L, alpha, PC);
  for (int flip = 1; flip < 8; ++flip) {
    const double q[3] = {(flip & 1) ? -PC[0] : PC[0], (flip & 2) ? -PC[1] : PC[1], (flip & 4) ? -PC[2] : PC[2]};
    const Vec Rf = r_table(L, alpha, q);
    for (int N = 0; N <= L; ++N)
      for (int t = N; t >= 0; --t)
        for (int u = N - t; u >= 0; --u) {
          const int v = N - t - u;
          int sgn = 1;
          if ((flip & 1) && (t & 1)) sgn = -sgn;
          if ((flip & 2) && (u & 1)) sgn = -sgn;
          if ((flip & 4) && (v & 1)) sgn = -sgn;
          const std::size_t i = static_cast<std::size_t>(md::herm_index(t, u, v));
          CHECK(Rf[i] == doctest::Approx(sgn * R[i]).epsilon(1e-13).scale(1e-300));
        }
  }
  const double zero[3] = {0, 0, 0};
  const Vec R0 = r_table(L, alpha, zero);
  for (int N = 0; N <= L; ++N)
    for (int t = N; t >= 0; --t)
      for (int u = N - t; u >= 0; --u) {
        const int v = N - t - u;
        const std::size_t i = static_cast<std::size_t>(md::herm_index(t, u, v));
        if ((t | u | v) & 1) {
          CHECK(R0[i] == 0.0);
        } else {
          const int n = N / 2;
          const double ref = std::pow(-2 * alpha, n) * dfact_odd(t / 2) * dfact_odd(u / 2) * dfact_odd(v / 2) /
                             (2 * n + 1);
          CHECK(R0[i] == doctest::Approx(ref).epsilon(1e-13));
        }
      }
}

TEST_CASE("hermite: range-separated R (erf closed form, erf + erfc = full)") {
  const int L = 10;
  const double PC[3] = {0.9, -0.3, 1.7};
  const double R = std::sqrt(PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2]);
  for (double alpha : {0.05, 0.8, 30.0})
    for (double omega : {0.1, 0.4, 2.5, 50.0}) {
      const Vec full = r_table(L, alpha, PC, 0.0), erf = r_table(L, alpha, PC, omega),
                erfc = r_table(L, alpha, PC, -omega);
      // R^erf_000 = theta F_0(alpha theta^2 R^2) = sqrt(pi)/(2 sqrt(alpha) R) erf(sqrt(alpha w^2/(alpha+w^2)) R)
      const double ref = std::sqrt(md::pi) / (2 * std::sqrt(alpha) * R) *
                         std::erf(std::sqrt(alpha * omega * omega / (alpha + omega * omega)) * R);
      CHECK(erf[0] == doctest::Approx(ref).epsilon(1e-14));
      // erfc is evaluated directly (math::boys_erfc), not as full - erf, so the three tables are independent
      // and the identity holds to the sum of their own rounding errors (each ~1e-13 of its largest entry
      // after the L = 10 recursion), not to that of the full table alone.
      double scale = 0.0, scale_erf = 0.0, scale_erfc = 0.0;
      for (std::size_t i = 0; i < full.size(); ++i) {
        scale = std::max(scale, std::abs(full[i]));
        scale_erf = std::max(scale_erf, std::abs(erf[i]));
        scale_erfc = std::max(scale_erfc, std::abs(erfc[i]));
      }
      const double tol = 1e-13 * (scale + scale_erf + scale_erfc);
      for (std::size_t i = 0; i < full.size(); ++i) CHECK(std::abs(erf[i] + erfc[i] - full[i]) <= tol);
    }
  // omega -> infinity recovers the full kernel
  const Vec full = r_table(6, 0.7, PC, 0.0), big = r_table(6, 0.7, PC, 1e8);
  for (std::size_t i = 0; i < full.size(); ++i) CHECK(big[i] == doctest::Approx(full[i]).epsilon(1e-12));
}

TEST_CASE("hermite: pair expansion and contraction with R") {
  const int la = 2, lb = 1, lc = 2;
  const double A[3] = {0.1, 0.2, -0.3}, B[3] = {-0.5, 0.4, 0.2}, C[3] = {0.7, -0.6, 0.9};
  const double a = 0.8, b = 1.4, c = 0.6, p = a + b, q = c;
  Vec Eab(3 * md::e_size(la, lb)), Ec(3 * md::e_size(lc, 0));
  md::hermite_e_3d(la, lb, a, b, A, B, Eab.data());
  md::hermite_e_3d(lc, 0, c, 0.0, C, C, Ec.data());
  const int nab = 6 * 3, nc = 6, Lab = la + lb, L = Lab + lc;
  Vec bra(static_cast<std::size_t>(nab * md::nherm(Lab))), ket(static_cast<std::size_t>(nc * md::nherm(lc)));
  md::hermite_pair_expand(la, lb, Eab.data(), false, bra.data());
  md::hermite_pair_expand(lc, 0, Ec.data(), true, ket.data());
  double P[3];
  for (int d = 0; d < 3; ++d) P[d] = (a * A[d] + b * B[d]) / p;
  const double PQ[3] = {P[0] - C[0], P[1] - C[1], P[2] - C[2]};
  const Vec R = r_table(L, p * q / (p + q), PQ);
  Vec W(static_cast<std::size_t>(nc * md::nherm(Lab))), out(static_cast<std::size_t>(nab * nc));
  md::hermite_contract_r(nab, Lab, bra.data(), nc, lc, ket.data(), R.data(), W.data(), out.data());
  // brute force
  for (int i = 0; i < nab; ++i)
    for (int k = 0; k < nc; ++k) {
      double acc = 0.0;
      for (int N = 0; N <= Lab; ++N)
        for (int t = N; t >= 0; --t)
          for (int u = N - t; u >= 0; --u)
            for (int N2 = 0; N2 <= lc; ++N2)
              for (int t2 = N2; t2 >= 0; --t2)
                for (int u2 = N2 - t2; u2 >= 0; --u2) {
                  const int v = N - t - u, v2 = N2 - t2 - u2;
                  acc += bra[static_cast<std::size_t>(i * md::nherm(Lab) + md::herm_index(t, u, v))] *
                         ket[static_cast<std::size_t>(k * md::nherm(lc) + md::herm_index(t2, u2, v2))] *
                         R[static_cast<std::size_t>(md::herm_index(t + t2, u + u2, v + v2))];
                }
      CHECK(out[static_cast<std::size_t>(i * nc + k)] == doctest::Approx(acc).epsilon(1e-13));
    }
  // hermite_contract_e3_r == dense expansion . R
  Vec direct(static_cast<std::size_t>(nab));
  md::hermite_contract_e3_r(la, lb, Eab.data(), R.data(), direct.data());
  for (int i = 0; i < nab; ++i) {
    double acc = 0.0;
    for (int h = 0; h < md::nherm(Lab); ++h)
      acc += bra[static_cast<std::size_t>(i * md::nherm(Lab) + h)] * R[static_cast<std::size_t>(h)];
    CHECK(direct[static_cast<std::size_t>(i)] == doctest::Approx(acc).epsilon(1e-13));
  }
}

TEST_CASE("workspace: mark/release, alignment, growth keeps pointers valid") {
  kernel::Workspace ws;
  const auto m0 = ws.mark();
  double* a = ws.alloc(10);
  CHECK(reinterpret_cast<std::uintptr_t>(a) % 64 == 0);
  a[0] = 1.0;
  a[9] = 2.0;
  double* big = ws.alloc(1 << 20);  // forces a new block
  big[0] = 3.0;
  CHECK(a[0] == 1.0);
  CHECK(a[9] == 2.0);
  {
    kernel::Workspace::Scope s(ws);
    double* z = ws.alloc_zero(100);
    CHECK(z[99] == 0.0);
  }
  ws.release(m0);
  const std::size_t cap = ws.capacity();
  CHECK(cap >= (1u << 20));
  // after consolidation a request of the same total size needs no further growth
  ws.alloc(10);
  ws.alloc(1 << 20);
  ws.release(m0);
  CHECK(ws.capacity() == cap);
}
