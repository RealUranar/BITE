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
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include "common/portable_random.hpp"
#include <vector>

#include "common/contracted.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/grid.hpp"
#include "bite/point_potential.hpp"
#include "drivers/parallel.hpp"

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
  bite::testing::uniform_real_distribution<double> u(-box, box);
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
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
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

TEST_CASE("point_potential: attenuated s pair at its centre for extreme omega") {
  const Basis basis({{0, {}, {1.0}, {1.0}}}, Angular::Cartesian, Normalization::Raw);
  const Vec points{0.0, 0.0, 0.0};
  const double coulomb = point_potential(basis, points, with(0.0))[0];
  for (double omega : {1e-10, 0.4, 1e10, max_abs_omega}) {
    const double denom = std::hypot(omega, std::sqrt(2.0));
    const double theta = omega / denom;
    const double w = (std::sqrt(2.0) / denom) * (std::sqrt(2.0) / denom);
    const double erf = point_potential(basis, points, with(omega))[0];
    const double erfc = point_potential(basis, points, with(-omega))[0];
    const double erf_ref = coulomb * theta, erfc_ref = coulomb * w / (1.0 + theta);
    CAPTURE(omega);
    CHECK(std::abs(erf - erf_ref) <= 1e-14 * erf_ref);
    CHECK(std::abs(erfc - erfc_ref) <= 1e-14 * erfc_ref + 8.0 * std::numeric_limits<double>::denorm_min());
  }
  // above max_abs_omega: rejected like every Coulomb class (1e155 was computed correctly here, but gave zeros in
  // the two- to four-centre kernels)
  CHECK_THROWS_AS((void)point_potential(basis, points, with(1e155)), std::invalid_argument);
  CHECK_THROWS_AS((void)point_potential(basis, points, with(-1e155)), std::invalid_argument);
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
  bite::testing::uniform_real_distribution<double> u(-2.5, 2.5);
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
  bite::testing::uniform_real_distribution<double> u(-4.0, 4.0);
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

TEST_CASE("COSX assembly with moving grid points and changing weights matches finite differences") {
  const auto atoms = h2();
  const auto set = load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data/basis/sto-3g.gbs");
  const std::size_t owner[] = {0, 1, 0};
  const Vec offsets{0.35, 0.17, 0.10, -0.15, 0.75, 0.1, 0.30, -0.33, -0.40};
  const Vec density{0.6, -0.15, -0.15, 0.9};
  constexpr std::size_t np = 3, n = 2;
  for (const double omega : {0.0, -0.35}) {
    const ExecOptions opt{.nthreads = 1, .omega = omega, .screening = Screening::off()};
    auto evaluate = [&](const std::vector<Atom>& geometry, Vec* grad) {
      const Basis basis = make_basis(geometry, set, Angular::Spherical);
      REQUIRE(basis.nbf() == n);
      REQUIRE(basis.nshell() == n);
      Vec pts(offsets), weight(np), chi(4 * np * n), F(np * n, 0.0), weighted(np * n);
      for (std::size_t g = 0; g < np; ++g) {
        for (std::size_t x = 0; x < 3; ++x) pts[3 * g + x] += geometry[owner[g]].position[x];
        weight[g] = (g == 0 ? -0.15 : 0.35) + 0.05 * geometry[owner[g]].position[0];
      }
      ao_values(basis, np, pts.data(), grad ? 1 : 0, chi.data());
      for (std::size_t g = 0; g < np; ++g)
        for (std::size_t mu = 0; mu < n; ++mu) {
          for (std::size_t nu = 0; nu < n; ++nu) F[g * n + mu] += density[mu * n + nu] * chi[g * n + nu];
          weighted[g * n + mu] = weight[g] * F[g * n + mu];
        }
      const Vec G = contract_point_potential(basis, pts, F, opt);
      double energy = 0.0;
      for (std::size_t g = 0; g < np; ++g)
        for (std::size_t mu = 0; mu < n; ++mu) energy += weighted[g * n + mu] * G[g * n + mu];
      if (!grad) return energy;
      Vec point_gradient(3 * np);
      contract_point_potential_gradient(basis, pts, weighted, F, *grad, point_gradient, opt);
      for (std::size_t g = 0; g < np; ++g) {
        const auto host = owner[g];
        for (std::size_t x = 0; x < 3; ++x) (*grad)[3 * host + x] += point_gradient[3 * g + x];
        for (std::size_t mu = 0; mu < n; ++mu) {
          (*grad)[3 * host] += 0.05 * F[g * n + mu] * G[g * n + mu];
          for (std::size_t nu = 0; nu < n; ++nu)
            for (std::size_t x = 0; x < 3; ++x) {
              const double response = 2.0 * weight[g] * density[mu * n + nu] * G[g * n + mu] *
                                      chi[((x + 1) * np + g) * n + nu];
              (*grad)[3 * host + x] += response;
              (*grad)[3 * static_cast<std::size_t>(basis.shell(nu).atom) + x] -= response;
            }
        }
      }
      return energy;
    };
    Vec grad(6);
    evaluate(atoms, &grad);
    constexpr double h = 2e-5;
    for (std::size_t a = 0; a < atoms.size(); ++a)
      for (std::size_t x = 0; x < 3; ++x) {
        auto plus = atoms, minus = atoms;
        plus[a].position[x] += h;
        minus[a].position[x] -= h;
        const double fd = (evaluate(plus, nullptr) - evaluate(minus, nullptr)) / (2 * h);
        CHECK(std::abs(grad[3 * a + x] - fd) < 3e-10);
      }
  }
}

TEST_CASE("COSX point-potential gradient validates the block and handles an empty basis") {
  const Basis empty({}, Angular::Cartesian);
  const Vec points{0.1, 0.2, 0.3};
  Vec atoms(6, 1.0), grid(3, 1.0);
  contract_point_potential_gradient(empty, points, {}, {}, atoms, grid);
  CHECK(atoms == Vec(6, 0.0));
  CHECK(grid == Vec(3, 0.0));
  CHECK_THROWS_AS(contract_point_potential_gradient(empty, points, {}, {}, atoms, {}), std::invalid_argument);
  const Basis untagged({{0, {}, {1.0}, {1.0}}}, Angular::Cartesian);
  CHECK_THROWS_AS(contract_point_potential_gradient(untagged, points, Vec{1.0}, Vec{1.0}, atoms, grid),
                  std::invalid_argument);
}

TEST_CASE("density-contracted point Hessian handles empty bases and antisymmetric densities") {
  const Vec points{0.25, 0.5, 0.75};
  const Vec zero(6, 0.0);
  const Basis empty({}, Angular::Cartesian);
  CHECK(contract_point_potential_hessian(empty, points, {}) == zero);
  const Basis basis({{1, {}, {0.8}, {1.0}}}, Angular::Cartesian);
  const Vec antisymmetric{0.0, 0.25, -0.5, -0.25, 0.0, 1.0, 0.5, -1.0, 0.0};
  CHECK(contract_point_potential_hessian(basis, points, antisymmetric) == zero);
}

TEST_CASE("PointPotentialPlan: bit-identical to the calls without a plan (values, gradient, omega, threads)") {
  const std::vector<Atom> atoms = ammonia();
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = load_basis(atoms, "def2-svp", ang);
    const std::size_t n = b.nbf();
    const PointPotentialPlan plan(b, /*with_gradient=*/true, with(0.0, true, 3));
    CHECK(plan.has_gradient());
    CHECK(plan.memory_bytes() > 0);
    CHECK(plan.basis().nbf() == n);
    Vec pts;
    std::mt19937_64 rng(61);
    bite::testing::uniform_real_distribution<double> u(-4.0, 4.0);
    for (int i = 0; i < 3 * 300; ++i) pts.push_back(u(rng));  // > two point blocks
    const Vec F = random_f(pts.size() / 3, n, 8), F2 = random_f(pts.size() / 3, n, 9);
    for (double omega : {0.0, 0.4, -0.4})
      for (bool screen : {true, false})
        for (int nt : {1, 3}) {
          const ExecOptions o = with(omega, screen, nt);
          CAPTURE(omega);
          CAPTURE(screen);
          CAPTURE(nt);
          for (std::size_t np : {std::size_t{1}, std::size_t{8}, std::size_t{300}}) {
            const std::span<const double> p(pts.data(), 3 * np);
            const std::span<const double> f(F.data(), np * n), f2(F2.data(), np * n);
            CHECK(bit_equal(contract_point_potential(b, p, f, o), contract_point_potential(plan, p, f, o)));
            if (np <= 8) CHECK(bit_equal(point_potential(b, p, o), point_potential(plan, p, o)));
            Vec ga(3 * atoms.size()), gp(3 * np), ha(3 * atoms.size()), hp(3 * np);
            contract_point_potential_gradient(b, p, f, f2, ga, gp, o);
            contract_point_potential_gradient(plan, p, f, f2, ha, hp, o);
            CHECK(bit_equal(ga, ha));
            CHECK(bit_equal(gp, hp));
          }
        }
  }
}

TEST_CASE("PointPotentialPlan: one plan used by several threads at once") {
  const Basis b = load_basis(ammonia(), "def2-svp");
  const std::size_t n = b.nbf();
  const PointPotentialPlan plan(b);
  constexpr int kThreads = 6;
  std::vector<Vec> pts(kThreads), F(kThreads), ref(kThreads), got(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    std::mt19937_64 rng(70 + static_cast<std::uint64_t>(t));
    bite::testing::uniform_real_distribution<double> u(-3.0, 3.0);
    for (int i = 0; i < 3 * (5 + 40 * t); ++i) pts[t].push_back(u(rng));
    F[t] = random_f(pts[t].size() / 3, n, 80 + static_cast<std::uint64_t>(t));
    ref[t] = contract_point_potential(b, pts[t], F[t], with(t % 2 ? -0.3 : 0.0, true, 1));
  }
  std::vector<std::thread> pool;
  for (int t = 0; t < kThreads; ++t)
    pool.emplace_back([&, t] {
      for (int rep = 0; rep < 3; ++rep)
        got[t] = contract_point_potential(plan, pts[t], F[t], with(t % 2 ? -0.3 : 0.0, true, 1 + t % 2));
    });
  for (auto& th : pool) th.join();
  for (int t = 0; t < kThreads; ++t) CHECK(bit_equal(ref[t], got[t]));
}

TEST_CASE("PointPotentialPlan: argument checks, empty basis, move") {
  const Vec points{0.1, 0.2, 0.3};
  const Basis empty({}, Angular::Cartesian);
  const PointPotentialPlan pe(empty, true);
  CHECK(point_potential(pe, points).empty());
  Vec atoms(3, 1.0), grid(3, 1.0);
  contract_point_potential_gradient(pe, points, {}, {}, atoms, grid);
  CHECK(atoms == Vec(3, 0.0));
  CHECK(grid == Vec(3, 0.0));
  const Basis b = load_basis(h2(), "sto-3g");
  PointPotentialPlan values_only(b);
  CHECK_FALSE(values_only.has_gradient());
  Vec ga(6), gp(3);
  const Vec f(b.nbf(), 0.5);
  CHECK_THROWS_AS(contract_point_potential_gradient(values_only, points, f, f, ga, gp), std::invalid_argument);
  CHECK_THROWS_AS(contract_point_potential(values_only, Vec{0.1, 0.2}, Vec{}), std::invalid_argument);
  const PointPotentialPlan moved(std::move(values_only));
  CHECK(bit_equal(point_potential(moved, points), point_potential(b, points)));
  std::mt19937_64 rng(91);
  const Basis high = random_basis(rng, {{10, 1, 1}}, Angular::Spherical);
  CHECK_NOTHROW((PointPotentialPlan{high}));
  CHECK_THROWS_AS((PointPotentialPlan{high, true}), std::invalid_argument);
}

TEST_CASE("PointPotentialPlan: a moved-from plan is empty and refuses every call") {
  const Basis b = load_basis(h2(), "sto-3g");
  const Vec points{0.1, 0.2, 0.3};
  const Vec f(b.nbf(), 0.5);
  PointPotentialPlan plan(b, true);
  CHECK(plan.valid());
  CHECK(static_cast<bool>(plan));
  PointPotentialPlan other(std::move(plan));
  CHECK(other.valid());
  CHECK_FALSE(plan.valid());  // NOLINT(bugprone-use-after-move): tested on purpose
  CHECK_FALSE(static_cast<bool>(plan));
  CHECK_FALSE(plan.has_gradient());
  CHECK(plan.memory_bytes() == 0);
  CHECK_THROWS_AS((void)plan.basis(), std::invalid_argument);
  Vec out(b.nbf() * b.nbf()), G(b.nbf()), ga(6), gp(3);
  CHECK_THROWS_AS(point_potential(plan, 1, points.data(), out.data()), std::invalid_argument);
  CHECK_THROWS_AS(point_potential(plan, points), std::invalid_argument);
  CHECK_THROWS_AS(contract_point_potential(plan, 1, points.data(), f.data(), G.data()), std::invalid_argument);
  CHECK_THROWS_AS(contract_point_potential(plan, points, f), std::invalid_argument);
  CHECK_THROWS_AS(contract_point_potential_gradient(plan, points, f, f, ga, gp), std::invalid_argument);
  plan = std::move(other);  // a moved-from plan can be assigned again
  CHECK(plan.valid());
  CHECK(bit_equal(point_potential(plan, points), point_potential(b, points)));
}

TEST_CASE("PointPotentialPlan budget_bytes: bit-identical to the unlimited plan at every limit, 1 and 8 threads") {
  const std::vector<Atom> atoms = ammonia();
  std::vector<std::pair<Basis, std::size_t>> cases;  // basis, natom
  cases.emplace_back(load_basis(atoms, "def2-svp", Angular::Spherical), atoms.size());
  cases.emplace_back(load_basis(atoms, "def2-svp", Angular::Cartesian), atoms.size());
  cases.emplace_back(hessian_test_basis(Angular::Spherical), 4);  // general contractions, l <= 8
  for (const auto& [b, natom] : cases) {
    const std::size_t n = b.nbf();
    Vec pts;
    std::mt19937_64 rng(62);
    bite::testing::uniform_real_distribution<double> u(-4.0, 4.0);
    for (int i = 0; i < 3 * 140; ++i) pts.push_back(u(rng));  // two point blocks
    const std::size_t npts = pts.size() / 3;
    const Vec F = random_f(npts, n, 8), F2 = random_f(npts, n, 9);
    const PointPotentialPlan full(b, /*with_gradient=*/true);
    const PointPotentialPlan none(b, true, {}, 0);
    CHECK(full.cached_pairs() == full.num_pairs());
    CHECK(none.cached_pairs() == 0);
    CHECK(none.memory_bytes() < full.memory_bytes());
    // pair data and views of every pair, held per pair as under any finite budget
    const PointPotentialPlan big(b, true, {}, ~std::size_t{0} - 1);
    CHECK(big.cached_pairs() == big.num_pairs());
    const std::size_t data = big.memory_bytes() - none.memory_bytes();
    std::vector<std::size_t> limits{0, 1000, data / 8, data / 2, data - 1, data, ~std::size_t{0}};
    std::size_t prev_cached = 0;
    for (std::size_t limit : limits) {
      CAPTURE(limit);
      for (int nt : {1, 8}) {
        CAPTURE(nt);
        const PointPotentialPlan plan(b, true, with(0.0, true, nt), limit);
        // the prefix and its size do not depend on the build threads, memory never exceeds the limit
        CHECK(plan.num_pairs() == full.num_pairs());
        CHECK(plan.memory_bytes() - none.memory_bytes() <= limit);
        if (limit < data) CHECK(plan.cached_pairs() < full.cached_pairs());
        else CHECK(plan.cached_pairs() == full.num_pairs());
        if (nt == 1) {
          CHECK(plan.cached_pairs() >= prev_cached);  // monotone in the limit
          prev_cached = plan.cached_pairs();
        }
        for (double omega : {0.0, 0.4})
          for (bool screen : {true, false}) {
            const ExecOptions o = with(omega, screen, nt);
            CHECK(bit_equal(contract_point_potential(full, pts, F, o), contract_point_potential(plan, pts, F, o)));
            const std::span<const double> p1(pts.data(), 3 * 3);
            CHECK(bit_equal(point_potential(full, p1, o), point_potential(plan, p1, o)));
            Vec ga(3 * natom), gp(3 * npts), ha(3 * natom), hp(3 * npts);
            contract_point_potential_gradient(full, pts, F, F2, ga, gp, o);
            contract_point_potential_gradient(plan, pts, F, F2, ha, hp, o);
            CHECK(bit_equal(ga, ha));
            CHECK(bit_equal(gp, hp));
          }
      }
    }
  }
}

TEST_CASE("PointPotentialPlan budget_bytes: partial plan equals the calls without a plan, many pair-data chunks") {
  const std::vector<Atom> atoms = ammonia();
  const Basis b = load_basis(atoms, "def2-svp", Angular::Spherical);
  struct ChunkReset {
    ~ChunkReset() { drv::set_point_potential_chunk_doubles(0); }
  } chunk_reset;
  drv::set_point_potential_chunk_doubles(4096);
  const PointPotentialPlan full(b), none(b, false, {}, 0);
  const PointPotentialPlan big(b, false, {}, ~std::size_t{0} - 1);
  const PointPotentialPlan half(b, false, {}, (big.memory_bytes() - none.memory_bytes()) / 2);
  CHECK(half.cached_pairs() > 0);
  CHECK(half.cached_pairs() < half.num_pairs());
  const Vec pts{0.3, -0.2, 0.9, 1.5, 0.4, -1.1};
  const Vec F = random_f(2, b.nbf(), 3);
  for (int nt : {1, 8}) {
    const ExecOptions o = with(0.0, true, nt);
    CHECK(bit_equal(contract_point_potential(b, pts, F, o), contract_point_potential(half, pts, F, o)));
    CHECK(bit_equal(point_potential(b, pts, o), point_potential(half, pts, o)));
  }
}

TEST_CASE("PointPotentialPlan: memory_bytes and results do not depend on the build threads or the OpenMP team (i74)") {
  // An unlimited plan used to build its pair data into one growing arena per build thread, filled in the order the
  // threads happened to take the pairs: memory_bytes() changed with opt.nthreads and, for one thread count, with the
  // schedule (a thread that got no pair under load kept an empty arena: 159152 instead of 290224 bytes for water /
  // def2-SVP with 2 threads, flaky in test_capi). A team smaller than asked for (a nested region here; OMP_DYNAMIC
  // or a thread limit in production) reproduces that schedule deterministically.
  struct Case {
    Basis b;
    bool gradient;
  };
  std::vector<Case> cases;
  cases.push_back({load_basis(water(), "def2-svp"), false});
  cases.push_back({load_basis(ammonia(), "def2-svp", Angular::Spherical), true});
  cases.push_back({load_basis(ammonia(), "def2-svp", Angular::Cartesian), false});
  cases.push_back({hessian_test_basis(Angular::Spherical), false});  // general contractions, l <= 8
  for (const Case& c : cases) {
    const std::size_t n = c.b.nbf();
    CAPTURE(n);
    const Vec pts{0.3, -0.2, 0.9, 1.5, 0.4, -1.1, -2.0, 1.0, 0.4};
    const std::size_t npts = pts.size() / 3;
    const Vec F = random_f(npts, n, 74), F2 = random_f(npts, n, 75);
    const PointPotentialPlan ref(c.b, c.gradient, with(0.0, false, 1));
    const auto same_plan = [&](const PointPotentialPlan& plan) {
      CHECK(plan.memory_bytes() == ref.memory_bytes());
      CHECK(plan.cached_pairs() == ref.cached_pairs());
      for (int nt : {1, 3}) {
        const ExecOptions o = with(0.0, true, nt);
        CHECK(bit_equal(point_potential(plan, pts, o), point_potential(ref, pts, o)));
        CHECK(bit_equal(contract_point_potential(plan, pts, F, o), contract_point_potential(ref, pts, F, o)));
        if (c.gradient) {
          const std::size_t na = 3 * ammonia().size();
          Vec ga(na), gp(3 * npts), ha(na), hp(3 * npts);
          contract_point_potential_gradient(ref, pts, F, F2, ga, gp, o);
          contract_point_potential_gradient(plan, pts, F, F2, ha, hp, o);
          CHECK(bit_equal(ga, ha));
          CHECK(bit_equal(gp, hp));
        }
      }
    };
    for (int nt : {2, 3, 8, 32}) {
      CAPTURE(nt);
      same_plan(PointPotentialPlan(c.b, c.gradient, with(0.0, false, nt)));
    }
    // asked for 2 build threads, granted a team of 1 (nested region, nesting off) or of 2 (nesting on)
    std::vector<std::size_t> bytes(2, 0);
#if BITE_HAVE_OPENMP
#pragma omp parallel for num_threads(2) schedule(static, 1)
#endif
    for (int t = 0; t < 2; ++t) {
      const PointPotentialPlan plan(c.b, c.gradient, with(0.0, false, 2));
      bytes[static_cast<std::size_t>(t)] = plan.memory_bytes();
    }
    CHECK(bytes[0] == ref.memory_bytes());
    CHECK(bytes[1] == ref.memory_bytes());
  }
}
