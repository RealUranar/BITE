// Batched point potentials (bite/point_potential.hpp):
//  * point_potential[g] == -nuclear(basis, {unit charge at r_g}) for omega = 0; for omega > 0 the erf potential of
//    a point equals the 1/r potential of a unit-charge Gaussian exp(-w^2 r^2) (w^2/pi)^{3/2}, i.e. coulomb_3c with a
//    one-shell auxiliary basis (Raw normalisation); erfc = 1/r - erf. Random shells l <= 5 (and one l = 7, 10
//    case), general contraction, spherical and cartesian, points on shell centres included.
//  * contract_point_potential == dense contraction of point_potential with F.
//  * screened (default) vs Screening::off(): within the documented bounds (threshold, nbf * threshold).
//  * nthreads 1 and 4 bit-identical.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/point_potential.hpp"

namespace bite::drv {  // the previous path (src/drivers/point_potential.cpp)
void point_potential_v0(const Basis& basis, std::size_t npts, const double* points, double* out, const ExecOptions& opt);
void contract_point_potential_v0(const Basis& basis, std::size_t npts, const double* points, const double* F, double* G,
                                 const ExecOptions& opt);
void point_potential_v1(const Basis& basis, std::size_t npts, const double* points, double* out, const ExecOptions& opt);
void contract_point_potential_v1(const Basis& basis, std::size_t npts, const double* points, const double* F, double* G,
                                 const ExecOptions& opt);
}  // namespace bite::drv

using namespace bite;
using namespace bite::testing;

namespace {

constexpr double kPi = 3.14159265358979323846;

ExecOptions with(double omega, bool screen = false, int nthreads = 0) {
  ExecOptions o;
  o.omega = omega;
  o.nthreads = nthreads;
  if (!screen) o.screening = Screening::off();
  return o;
}

/// Shell centres plus nrand random points in [-box, box]^3.
Vec make_points(const Basis& b, std::size_t nrand, std::uint64_t seed, double box) {
  Vec p;
  for (std::size_t s = 0; s < b.nshell(); ++s)
    for (int d = 0; d < 3; ++d) p.push_back(b.shell(s).center[d]);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-box, box);
  for (std::size_t i = 0; i < 3 * nrand; ++i) p.push_back(u(rng));
  return p;
}

/// Reference A[mu][nu] for one point and omega (see file header).
Vec reference(const Basis& b, const double* r, double omega) {
  const std::array<double, 3> c{r[0], r[1], r[2]};
  const PointCharge q[1] = {{-1.0, c}};
  const Vec coul = nuclear(b, q);
  if (omega == 0.0) return coul;
  const double a = omega * omega;
  double coef = std::pow(a / kPi, 1.5);
  if (b.angular() == Angular::Spherical) coef *= std::sqrt(4.0 * kPi);  // Raw spherical s = Y_00 exp(-a r^2)
  const Basis g({Shell{0, c, {a}, {coef}, 1, -1}}, b.angular(), Normalization::Raw);
  Vec erf = coulomb_3c(b, g, with(0.0));
  if (omega < 0.0)
    for (std::size_t k = 0; k < erf.size(); ++k) erf[k] = coul[k] - erf[k];
  return erf;
}

// coul_scale: error relative to max|1/r potential| instead of max|ref| (the erfc reference is a difference of two
// tensors; at l = 10 its cancellation alone reaches ~1e-12 of the smaller erfc result).
void check_against_reference(const Basis& b, const Vec& pts, double omega, bool coul_scale = false) {
  const std::size_t n = b.nbf(), np = pts.size() / 3;
  const Vec A = point_potential(b, pts, with(omega));
  REQUIRE(A.size() == np * n * n);
  for (std::size_t g = 0; g < np; ++g) {
    const Vec ref = reference(b, &pts[3 * g], omega);
    const Vec got(A.begin() + static_cast<std::ptrdiff_t>(g * n * n), A.begin() + static_cast<std::ptrdiff_t>((g + 1) * n * n));
    double e = rel_err(got, ref);
    if (coul_scale) e *= max_abs(ref) / max_abs(reference(b, &pts[3 * g], 0.0));
    INFO("point " << g << " omega " << omega << " rel err " << e);
    CHECK(e < 1e-12);
  }
}

Vec random_f(std::size_t rows, std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec F(rows * n);
  for (double& x : F) x = u(rng);
  return F;
}

}  // namespace

TEST_CASE("point_potential equals the unit-charge nuclear potential (l <= 5, general contraction, erf / erfc)") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::mt19937_64 rng(ang == Angular::Spherical ? 11 : 12);
    const Basis b = random_basis(rng, {{0, 3, 1}, {1, 2, 2}, {2, 2, 1}, {3, 2, 2}, {4, 1, 1}, {5, 2, 1}}, ang);
    const Vec pts = make_points(b, 5, 7, 3.0);
    for (double omega : {0.0, 0.4, -0.4}) check_against_reference(b, pts, omega);
  }
}

TEST_CASE("point_potential at high angular momentum (l = 7, 10)") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::mt19937_64 rng(21);
    const Basis b = random_basis(rng, {{10, 1, 1}, {7, 2, 1}, {1, 1, 1}}, ang);
    const Vec pts = make_points(b, 2, 8, 2.0);
    check_against_reference(b, pts, 0.0);
    check_against_reference(b, pts, 0.4);
    check_against_reference(b, pts, -0.4, true);
  }
}

TEST_CASE("contract_point_potential equals the dense contraction") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::mt19937_64 rng(31);
    const Basis b = random_basis(rng, {{0, 2, 1}, {1, 2, 1}, {2, 2, 2}, {3, 1, 1}, {4, 2, 1}}, ang);
    const std::size_t n = b.nbf();
    const Vec pts = make_points(b, 150, 9, 3.0);  // > one point block
    const std::size_t np = pts.size() / 3;
    const Vec F = random_f(np, n, 5);
    for (double omega : {0.0, 0.4, -0.4}) {
      const Vec A = point_potential(b, pts, with(omega));
      Vec ref(np * n, 0.0);
      for (std::size_t g = 0; g < np; ++g)
        for (std::size_t mu = 0; mu < n; ++mu) {
          double s = 0.0;
          for (std::size_t nu = 0; nu < n; ++nu) s += A[(g * n + mu) * n + nu] * F[g * n + nu];
          ref[g * n + mu] = s;
        }
      const Vec G = contract_point_potential(b, pts, F, with(omega));
      INFO("omega " << omega);
      CHECK(rel_err(G, ref) < 1e-12);
    }
  }
}

TEST_CASE("point potential screening stays within the documented bound") {
  const Basis b = load_basis(water_dimer_far(), "def2-svp");
  const std::size_t n = b.nbf();
  // points scattered around the shell centres, F decaying with the distance from each function's centre
  Vec pts;
  std::mt19937_64 rng(41);
  std::uniform_real_distribution<double> u(-2.5, 2.5);
  for (int rep = 0; rep < 8; ++rep)
    for (std::size_t s = 0; s < b.nshell(); ++s)
      for (int d = 0; d < 3; ++d) pts.push_back(b.shell(s).center[d] + u(rng));
  const std::size_t np = pts.size() / 3;
  Vec F = random_f(np, n, 6);
  for (std::size_t g = 0; g < np; ++g)
    for (std::size_t s = 0; s < b.nshell(); ++s) {
      const ShellView v = b.shell(s);
      const double r2 = std::pow(pts[3 * g] - v.center[0], 2) + std::pow(pts[3 * g + 1] - v.center[1], 2) +
                        std::pow(pts[3 * g + 2] - v.center[2], 2);
      for (int f = 0; f < v.nfunc; ++f) F[g * n + v.offset + static_cast<std::size_t>(f)] *= std::exp(-r2);
    }
  for (double omega : {0.0, 0.4, -0.4})
    for (double tau : {1e-14, 1e-8}) {
      ExecOptions scr = with(omega, true);
      scr.screening.threshold = tau;
      const Vec A0 = point_potential(b, pts, with(omega)), A1 = point_potential(b, pts, scr);
      double da = 0.0;
      for (std::size_t k = 0; k < A0.size(); ++k) da = std::max(da, std::fabs(A0[k] - A1[k]));
      const Vec G0 = contract_point_potential(b, pts, F, with(omega)), G1 = contract_point_potential(b, pts, F, scr);
      double dg = 0.0;
      for (std::size_t k = 0; k < G0.size(); ++k) dg = std::max(dg, std::fabs(G0[k] - G1[k]));
      INFO("omega " << omega << " tau " << tau << " max|dA| " << da << " max|dG| " << dg);
      CHECK(da < tau * (1.0 + 1e-12));
      CHECK(dg < static_cast<double>(n) * tau * (1.0 + 1e-12));
      if (tau == 1e-8) CHECK(dg > 0.0);  // screening actually skipped something
    }
}

TEST_CASE("point potentials are bit-identical for 1, 2, 3 and 8 threads") {
  const Basis b = load_basis(ammonia(), "def2-svp");
  const std::size_t n = b.nbf();
  Vec pts;
  std::mt19937_64 rng(51);
  std::uniform_real_distribution<double> u(-4.0, 4.0);
  for (int i = 0; i < 3 * 600; ++i) pts.push_back(u(rng));
  const std::size_t np = pts.size() / 3;
  const Vec F = random_f(np, n, 7);
  for (double omega : {0.0, -0.4}) {
    const Vec G1 = contract_point_potential(b, pts, F, with(omega, true, 1));
    const std::span<const double> few(pts.data(), 3 * 200);
    const Vec A1 = point_potential(b, few, with(omega, true, 1));
    for (int nt : {2, 3, 8}) {
      CHECK(bit_equal(G1, contract_point_potential(b, pts, F, with(omega, true, nt))));
      CHECK(bit_equal(A1, point_potential(b, few, with(omega, true, nt))));
    }
  }
}

TEST_CASE("point potentials agree with the previous path (v0) to 1e-12 of the largest element") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::mt19937_64 rng(ang == Angular::Spherical ? 61 : 62);
    const Basis b = random_basis(rng, {{0, 3, 1}, {1, 2, 2}, {2, 2, 1}, {3, 2, 2}, {4, 1, 1}, {5, 1, 1}}, ang);
    const std::size_t n = b.nbf();
    const Vec pts = make_points(b, 200, 13, 4.0);  // > one point block, some far from everything (screened)
    const std::size_t np = pts.size() / 3;
    const Vec F = random_f(np, n, 17);
    for (double omega : {0.0, 0.4, -0.4})
      for (bool screen : {false, true})
        for (int nt : {1, 4}) {
          const ExecOptions o = with(omega, screen, nt);
          INFO("omega " << omega << " screen " << screen << " threads " << nt);
          Vec G0(np * n), A0(np * n * n);
          drv::contract_point_potential_v0(b, np, pts.data(), F.data(), G0.data(), o);
          CHECK(max_abs(G0) > 0.0);
          CHECK(rel_err(contract_point_potential(b, pts, F, o), G0) < 1e-12);
          drv::point_potential_v0(b, np, pts.data(), A0.data(), o);
          CHECK(rel_err(point_potential(b, pts, o), A0) < 1e-12);
        }
  }
}

TEST_CASE("point potentials agree with the previous R step (v1) to 1e-12 of the largest element") {
  // l up to 7 (L = 14: the runtime-L recursion of md::hermite_r_point_box), more than one point block
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::mt19937_64 rng(ang == Angular::Spherical ? 71 : 72);
    const Basis b = random_basis(rng, {{0, 3, 1}, {1, 2, 2}, {2, 2, 1}, {3, 2, 2}, {5, 1, 1}, {7, 1, 1}}, ang);
    const std::size_t n = b.nbf();
    const Vec pts = make_points(b, 300, 23, 4.0);
    const std::size_t np = pts.size() / 3;
    const Vec F = random_f(np, n, 27);
    double worst = 0.0;
    for (double omega : {0.0, 0.4})
      for (bool screen : {false, true}) {
        const ExecOptions o = with(omega, screen, 4);
        INFO("omega " << omega << " screen " << screen);
        Vec G1(np * n), A1(np * n * n);
        drv::contract_point_potential_v1(b, np, pts.data(), F.data(), G1.data(), o);
        drv::point_potential_v1(b, np, pts.data(), A1.data(), o);
        const double eg = rel_err(contract_point_potential(b, pts, F, o), G1), ea = rel_err(point_potential(b, pts, o), A1);
        CHECK(eg < 1e-12);
        CHECK(ea < 1e-12);
        worst = std::max({worst, eg, ea});
      }
    MESSAGE("new vs v1: max relative error " << worst);
  }
}
