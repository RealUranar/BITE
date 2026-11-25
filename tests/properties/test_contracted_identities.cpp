// Algebraic identities of the density-contracted drivers (no external reference needed):
//   * Tr(D J[c]) == c^T gamma[D]            (the two three-index contractions are adjoint), both metrics
//   * linearity of gamma in D and of J in c
//   * Tr(D1 J[D2]) == Tr(D2 J[D1]), Tr(D1 K[D2]) == Tr(D2 K[D1])   (symmetric bilinear forms)
//   * Tr(D J[D]) >= 0 for every symmetric D, Tr(D K[D]) >= 0 for a positive semidefinite D
//   * gamma / J on random high-l shells (cartesian and spherical) vs the dense coulomb_3c / overlap_3c tensor
//   * rotation of the molecule leaves Tr(D J[D]) and Tr(D K[D]) for the core density invariant (s, p, d
//     functions transform among themselves)
#include <doctest.h>

#include <cmath>
#include <random>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "gtoint/gtoint.hpp"

using namespace gtoint;
using namespace gtoint::testing;

namespace {

ExecOptions exact() {
  ExecOptions o;
  o.screening = Screening::off();
  return o;
}

Vec psd_density(const Basis& b, std::uint64_t seed, std::size_t nocc) {
  const std::size_t n = b.nbf();
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec C(n * nocc);
  for (double& x : C) x = u(rng);
  Vec D(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t k = 0; k < nocc; ++k) D[i * n + j] += C[i * nocc + k] * C[j * nocc + k];
  return D;
}

}  // namespace

TEST_CASE("contracted identities: adjointness and linearity of the three-index contractions") {
  const auto at = ammonia();
  const Basis orb = load_basis(at, "def2-tzvp"), aux = load_basis(at, "def2-universal-jkfit");
  const std::size_t n = orb.nbf(), m = aux.nbf();
  const Vec D1 = random_density(orb, 1), D2 = random_density(orb, 2);
  Vec c1(m), c2(m);
  for (std::size_t P = 0; P < m; ++P) {
    c1[P] = std::sin(1.3 * static_cast<double>(P));
    c2[P] = std::cos(0.7 * static_cast<double>(P));
  }
  for (FitMetric met : {FitMetric::Coulomb, FitMetric::Overlap})
    for (double omega : {0.0, 0.4, -0.4}) {
      if (met == FitMetric::Overlap && omega != 0.0) continue;
      ExecOptions o = exact();
      o.omega = omega;
      const Vec g1 = contract_3c_density(orb, aux, met, D1, o);
      const Vec J1 = contract_3c_coefficients(orb, aux, met, c1, o);
      double a = 0.0, b = 0.0;
      for (std::size_t P = 0; P < m; ++P) a += c1[P] * g1[P];
      b = trace_product(D1.data(), J1.data(), n * n);
      INFO("omega " << omega);
      CHECK(std::fabs(a - b) <= 1e-12 * std::max(std::fabs(a), 1.0));
      Vec Ds(n * n), cs(m);
      for (std::size_t i = 0; i < n * n; ++i) Ds[i] = 2.0 * D1[i] - 0.5 * D2[i];
      for (std::size_t P = 0; P < m; ++P) cs[P] = 2.0 * c1[P] - 0.5 * c2[P];
      const Vec g2 = contract_3c_density(orb, aux, met, D2, o), gs = contract_3c_density(orb, aux, met, Ds, o);
      const Vec J2 = contract_3c_coefficients(orb, aux, met, c2, o), Js = contract_3c_coefficients(orb, aux, met, cs, o);
      Vec gl(m), Jl(n * n);
      for (std::size_t P = 0; P < m; ++P) gl[P] = 2.0 * g1[P] - 0.5 * g2[P];
      for (std::size_t i = 0; i < n * n; ++i) Jl[i] = 2.0 * J1[i] - 0.5 * J2[i];
      CHECK(rel_err(gs, gl) <= 1e-13);
      CHECK(rel_err(Js, Jl) <= 1e-13);
    }
}

TEST_CASE("contracted identities: J / K bilinear symmetry and positivity") {
  const auto at = water_dimer_far();
  const Basis orb = load_basis(at, "def2-svp");
  const std::size_t n = orb.nbf(), n2 = n * n;
  const Vec D1 = random_density(orb, 11), D2 = random_density(orb, 12);
  Vec D12 = D1;
  D12.insert(D12.end(), D2.begin(), D2.end());
  const JKResult x = build_jk(orb, D12);
  const double j12 = trace_product(D1.data(), x.J.data() + n2, n2), j21 = trace_product(D2.data(), x.J.data(), n2);
  const double k12 = trace_product(D1.data(), x.K.data() + n2, n2), k21 = trace_product(D2.data(), x.K.data(), n2);
  CHECK(std::fabs(j12 - j21) <= 1e-12 * std::max(1.0, std::fabs(j12)));
  CHECK(std::fabs(k12 - k21) <= 1e-12 * std::max(1.0, std::fabs(k12)));
  CHECK(trace_product(D1.data(), x.J.data(), n2) >= 0.0);
  CHECK(trace_product(D2.data(), x.J.data() + n2, n2) >= 0.0);
  const Vec P = psd_density(orb, 5, 6);
  const JKResult y = build_jk(orb, P);
  CHECK(trace_product(P.data(), y.K.data(), n2) >= 0.0);
  // erf / erfc split: J(1/r) == J(erf) + J(erfc), same for K
  ExecOptions lr, sr;
  lr.omega = 0.35;
  sr.omega = -0.35;
  const JKResult a = build_jk(orb, D1, true, true, lr), b = build_jk(orb, D1, true, true, sr), f = build_jk(orb, D1);
  Vec js(n2), ks(n2);
  for (std::size_t i = 0; i < n2; ++i) {
    js[i] = a.J[i] + b.J[i];
    ks[i] = a.K[i] + b.K[i];
  }
  CHECK(rel_err(js, f.J) <= 1e-12);
  CHECK(rel_err(ks, f.K) <= 1e-12);
}

TEST_CASE("contracted identities: random high-l shells vs dense tensors") {
  std::mt19937_64 rng(2026);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = random_basis(rng, {{0, 3, 1}, {1, 2, 2}, {2, 2, 1}, {3, 1, 1}, {4, 2, 1}}, ang, 1.5);
    const Basis aux = random_basis(rng, {{0, 2, 1}, {2, 1, 1}, {3, 2, 1}, {5, 1, 1}, {6, 1, 1}}, ang, 1.5);
    const std::size_t n = orb.nbf(), m = aux.nbf();
    const Vec D = random_density(orb, 3);
    Vec c(m);
    for (std::size_t P = 0; P < m; ++P) c[P] = std::sin(0.9 * static_cast<double>(P) + 0.1);
    for (FitMetric met : {FitMetric::Coulomb, FitMetric::Overlap}) {
      const Vec T = met == FitMetric::Coulomb ? coulomb_3c(orb, aux, exact()) : overlap_3c(orb, aux, exact());
      Vec g(m, 0.0), J(n * n, 0.0);
      for (std::size_t ab = 0; ab < n * n; ++ab)
        for (std::size_t P = 0; P < m; ++P) {
          g[P] += D[ab] * T[ab * m + P];
          J[ab] += c[P] * T[ab * m + P];
        }
      INFO((ang == Angular::Spherical ? "spherical" : "cartesian") << (met == FitMetric::Coulomb ? " coulomb" : " overlap"));
      CHECK(rel_err(contract_3c_density(orb, aux, met, D, exact()), g) <= 1e-11);
      CHECK(rel_err(contract_3c_coefficients(orb, aux, met, c, exact()), J) <= 1e-11);
      // default screening
      CHECK(rel_err(contract_3c_density(orb, aux, met, D), g) <= 1e-12);
      CHECK(rel_err(contract_3c_coefficients(orb, aux, met, c), J) <= 1e-12);
    }
    // J/K on the random basis vs dense (ab|cd)
    Vec Jr, Kr;
    reference_jk(orb, 1, D.data(), Jr, Kr);
    const JKResult x = build_jk(orb, D, true, true, exact());
    CHECK(rel_err(x.J, Jr) <= 1e-11);
    CHECK(rel_err(x.K, Kr) <= 1e-11);
  }
}

TEST_CASE("contracted identities: rotation invariance of the Coulomb / exchange energies") {
  auto at = water();
  const Basis orb = load_basis(at, "def2-tzvp");
  const Vec D = core_density(orb, at);
  const JKResult x = build_jk(orb, D);
  const std::size_t n2 = orb.nbf() * orb.nbf();
  const double ej = trace_product(D.data(), x.J.data(), n2), ek = trace_product(D.data(), x.K.data(), n2);
  // rotate by 37 degrees about (1, 1, 1) / sqrt(3)
  const double t = 37.0 * std::acos(-1.0) / 180.0, c = std::cos(t), s = std::sin(t), u = 1.0 / std::sqrt(3.0);
  const double R[3][3] = {{c + u * u * (1 - c), u * u * (1 - c) - u * s, u * u * (1 - c) + u * s},
                          {u * u * (1 - c) + u * s, c + u * u * (1 - c), u * u * (1 - c) - u * s},
                          {u * u * (1 - c) - u * s, u * u * (1 - c) + u * s, c + u * u * (1 - c)}};
  for (Atom& a : at) {
    const auto p = a.position;
    for (int i = 0; i < 3; ++i) a.position[static_cast<std::size_t>(i)] = R[i][0] * p[0] + R[i][1] * p[1] + R[i][2] * p[2];
  }
  const Basis orb2 = load_basis(at, "def2-tzvp");
  const Vec D2 = core_density(orb2, at);
  const JKResult y = build_jk(orb2, D2);
  CHECK(trace_product(D2.data(), y.J.data(), n2) == doctest::Approx(ej).epsilon(1e-10));
  CHECK(trace_product(D2.data(), y.K.data(), n2) == doctest::Approx(ek).epsilon(1e-10));
}
